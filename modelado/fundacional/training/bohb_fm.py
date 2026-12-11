#!/usr/bin/env python3
"""BOHB del foundation model sobre fold_0."""
import argparse
import csv
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import optuna

RAIZ_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ_REPO / "00_pipeline" / "lib"))
import vuelco_bohb as vb

CODE = RAIZ_REPO / "02_foundation_model"
IMAGEN = "petermcgor/nnssl-classification"
CKPT_MAE = ("/workspace/models/BaseMAETrainerExtendedHealth__nnsslPlans__onemmiso/"
            "fold_all/checkpoint_best.pth")
SSL = "/opt/SSL3D_classification"
INTERNA = vb.INTERNA

MODALIDADES = {   # data_cfg, nº de canales
    "t1ce": "gtr_sri24_c1",
    "flair": "gtr_sri24_flair",
    "ambas": "gtr_sri24_c3",
}
BATCH_EFECTIVO = 96
MAX_EPOCAS = 100
HB_MIN_EPOCAS = 25
# VRAM necesaria para arrancar, en MiB
VRAM_MIB = {8: 30000, 16: 36000}
ESPERA_VRAM_S = 6 * 3600
FALLOS_MAX = 5
SEMILLA = 42   # = SEMILLA de bohb_img.py
FUSION_DIM = 111
FUSION_LR = 1e-3
FOLD_REENTRENO = vb.K_INTERNO
RECETA = "homog_20261118"

_contenedor_activo = None
_proceso_activo = None


# GPU / docker
def _sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def vram_libre_mib():
    r = _sh(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
    return int(r.stdout.split()[0])


def vram_usada_mib():
    r = _sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(r.stdout.split()[0])


def gpu_de_contenedor(nombre):
    """{pid: MiB} de los procesos GPU del contenedor (vacío si no hay ninguno)."""
    top = _sh(["docker", "top", nombre, "-eo", "pid"])
    if top.returncode != 0:
        return {}
    pids = {t for t in top.stdout.split() if t.isdigit()}
    apps = _sh(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits"])
    uso = {}
    for linea in apps.stdout.splitlines():
        pid, _, mib = linea.partition(",")
        if pid.strip() in pids:
            uso[pid.strip()] = int(mib) if mib.strip().isdigit() else -1
    return uso


def existe_contenedor(nombre):
    return bool(_sh(["docker", "ps", "-aq", "--filter", f"name=^/{nombre}$"]).stdout.strip())


def pid_en_gpu(pids):
    apps = _sh(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    return set(apps.stdout.split()) & set(pids)


def matar_contenedor(nombre, proc, motivo, evidencia=None):
    """docker kill y comprobación: contenedor desaparecido y sus PID fuera de la GPU."""
    antes = gpu_de_contenedor(nombre)
    usada_antes = vram_usada_mib()
    _sh(["docker", "kill", nombre])
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
    limite = time.time() + 120
    while time.time() < limite and (existe_contenedor(nombre) or pid_en_gpu(antes)):
        time.sleep(2)
    vivo, en_gpu = existe_contenedor(nombre), pid_en_gpu(antes)
    time.sleep(3)
    registro = {
        "motivo": motivo, "contenedor": nombre, "pids_gpu_antes": antes,
        "vram_usada_antes_mib": usada_antes, "vram_usada_despues_mib": vram_usada_mib(),
        "contenedor_sigue": vivo, "pids_siguen_en_gpu": sorted(en_gpu),
    }
    if evidencia:
        Path(evidencia).write_text(json.dumps(registro, indent=1) + "\n")
    print(f"[bohb] {motivo}: docker kill {nombre} -> {registro}", flush=True)
    if vivo or en_gpu:
        raise RuntimeError(f"el contenedor {nombre} no se liberó: {registro}")
    return registro


def _al_recibir_senal(signum, _frame):
    if _contenedor_activo and _proceso_activo:
        try:
            matar_contenedor(_contenedor_activo, _proceso_activo, f"señal {signum}")
        except RuntimeError as e:
            print(e, flush=True)
    sys.exit(128 + signum)


def espera_vram(necesaria):
    limite = time.time() + ESPERA_VRAM_S
    while True:
        libre = vram_libre_mib()
        if libre >= necesaria:
            return libre
        if time.time() > limite:
            raise SystemExit(f"{ESPERA_VRAM_S/3600:.0f} h sin {necesaria} MiB libres "
                             f"(hay {libre}). El estudio se puede reanudar.")
        print(f"[bohb] VRAM libre {libre} < {necesaria} MiB; espero", flush=True)
        time.sleep(60)


def crear_overlay(destino, raiz_datos, splits, heldout):
    """Árbol con los mismos datos (symlinks) y otro splits_final/heldout_test."""
    destino.mkdir(parents=True, exist_ok=True)
    for nombre in ("nnUNetResEncUNetLPlans_3d_fullres", "masks160", "labelsTr.json"):
        enlace = destino / nombre
        if not enlace.is_symlink():
            enlace.symlink_to(raiz_datos / nombre)
    (destino / "splits_final.json").write_text(json.dumps(splits) + "\n")
    (destino / "heldout_test.json").write_text(json.dumps(heldout) + "\n")


def comprobar_particion(particion, raiz_datos):
    """La partición es el fold_0 del espacio restringido a la cohorte común: lo único"""
    can = json.loads((raiz_datos / "splits_final.json").read_text())[0]
    held = json.loads((raiz_datos / "heldout_test.json").read_text())[0]["test"]
    comun = set(vb.COHORTE.read_text().split())
    if (set(can["train"]) | set(can["val"])) & comun != set(particion["train_val"]):
        raise SystemExit("train+val interno != splits_final.json[0] ∩ cohorte común")
    if set(held) & comun != set(particion["test"]):
        raise SystemExit("test apartado != heldout_test.json[0] ∩ cohorte común")


def pesos_clase(train, etiquetas):
    y = [etiquetas[i][1] for i in train]
    n, n1 = len(y), sum(y)
    n0 = n - n1
    if not n0 or not n1:
        raise SystemExit("clase vacía en un train interno")
    return f"[{n/(2*n0):.6f},{n/(2*n1):.6f}]"


def montajes(gtr_data, data_cfg_extra, fusion=False):
    pares = [
        (gtr_data, gtr_data), (RAIZ_REPO, RAIZ_REPO),
        (CODE / "models/resenc_maskedavg.py", f"{SSL}/models/resenc.py"),
        (CODE / "datasets/gtr_t1ce.py", f"{SSL}/datasets/gtr_t1ce.py"),
        (CODE / "datasets/gtr_multimodal.py", f"{SSL}/datasets/gtr_multimodal.py"),
        (CODE / "datasets/_mask_mixin.py", f"{SSL}/datasets/_mask_mixin.py"),
        (CODE / "sitecustomize.py", f"{SSL}/sitecustomize.py"),
        (CODE / "framework/base_model.py", f"{SSL}/base_model.py"),
        (CODE / "training/callback_jsonl.py", f"{SSL}/callback_jsonl.py"),
        (CODE / f"cli_configs/data/{data_cfg_extra}.yaml",
         f"{SSL}/cli_configs/data/{data_cfg_extra}.yaml"),
    ]
    if fusion:
        pares += [(CODE / "models/resenc_fusion.py", f"{SSL}/models/resenc_fusion.py"),
                  (CODE / "datasets/gtr_fusion.py", f"{SSL}/datasets/gtr_fusion.py"),
                  (CODE / "datasets/_emb_tabular.py", f"{SSL}/datasets/_emb_tabular.py")]
    return [a for o, d in pares for a in ("-v", f"{o}:{d}")]


def docker_base(nombre, gtr_data, data_cfg, fusion=False):
    return ["docker", "run", "--rm", "--pull", "never", "--name", nombre, "--gpus", "all",
            "--shm-size=8g",
            *montajes(gtr_data, data_cfg, fusion), "-e", "HOME=/tmp", "-e", "WANDB_MODE=offline",
            "-e", f"GTR_SEED={SEMILLA}",
            "-e", f"GTR_DATA={gtr_data}", "-e", f"PYTHONPATH={SSL}", "-w", SSL, IMAGEN]


def overrides_fusion(npz, fusion_fold=None):
    ov = ["model._target_=models.resenc_fusion.ResEncoder_Classifier",
          f"+model.fusion_emb_dim={FUSION_DIM}", f"+model.fusion_lr={FUSION_LR!r}",
          "+model.fusion_norm_entrada=false",
          "data.module._target_=datasets.gtr_fusion.GTRFusionDataModule",
          f"+data.module.fusion_emb={npz}", "+data.module.fusion_barajado=false"]
    if fusion_fold is not None:
        ov.append(f"+data.module.fusion_fold={fusion_fold}")
    return ov


def overrides_comunes(data_cfg, overlay, fold, p, pesos, exp_dir, epocas):
    return [
        "model=resenc", f"data={data_cfg}", "env=cluster", "trainer.benchmark=false",
        "model.pretrained=True", f"model.chpt_path={CKPT_MAE}",
        f"model.finetune_method=partial:{p['capas_descongeladas']}",
        "model.pool_mode=masked_avg",
        f"model.lr={p['lr']!r}", f"model.weight_decay={p['weight_decay']!r}",
        f"model.label_smoothing={p['label_smoothing']!r}",
        f"model.warmstart={p['warmstart']}", f"model.class_weights={pesos}",
        f"data.module.data_root_dir={overlay}",
        f"exp_dir={exp_dir}/", f"output_subdir={exp_dir}/config",
        "data.cv.k=1", f"data.module.fold={fold}",
        f"data.module.batch_size={p['bs']}", "data.module.num_workers=6",
        f"trainer.max_epochs={epocas}",
        f"trainer.accumulate_grad_batches={BATCH_EFECTIVO // p['bs']}",
        "trainer.strategy=auto",
    ]


def lee_nuevas(ruta, pos):
    """Líneas completas añadidas desde `pos`; una línea a medio escribir se deja."""
    if not ruta.exists():
        return [], pos
    with open(ruta, "rb") as f:
        f.seek(pos)
        datos = f.read()
    fin = datos.rfind(b"\n")
    if fin < 0:
        return [], pos
    filas = [json.loads(x) for x in datos[:fin].splitlines() if x.strip()]
    return filas, pos + fin + 1


def ejecuta(nombre, cmd, log, al_sondear, sondeo):
    """Lanza `cmd` y llama a al_sondear(proc) hasta que termina. Devuelve el rc."""
    global _contenedor_activo, _proceso_activo
    _sh(["docker", "rm", "-f", nombre])
    with open(log, "w") as flog:
        proc = subprocess.Popen(cmd, stdout=flog, stderr=subprocess.STDOUT)
    _contenedor_activo, _proceso_activo = nombre, proc
    try:
        while True:
            rc = proc.poll()
            al_sondear(proc)
            if rc is not None:
                return rc
            time.sleep(sondeo)
    finally:
        _contenedor_activo, _proceso_activo = None, None


def entrena_subfold(trial, s, p, ctx, previos):
    d = ctx["dir"] / f"trial_{trial.number:04d}" / f"sub_{s}"
    d.mkdir(parents=True, exist_ok=True)
    jsonl = d / "metrics.jsonl"
    jsonl.unlink(missing_ok=True)
    nombre = f"fmB_{ctx['frente']}_{ctx['nombre']}_t{trial.number:04d}_s{s}"
    pesos = pesos_clase(ctx["particion"]["subfolds"][s]["train"], ctx["etiquetas"])
    ov = overrides_comunes(ctx["data_cfg"], ctx["overlay_interna"], s, p, pesos, d,
                           ctx["max_epocas"])
    ov += ["trainer.enable_checkpointing=false",
           "+trainer.callbacks.jsonl._target_=callback_jsonl.EpochJSONL",
           f"+trainer.callbacks.jsonl.path={jsonl}", *ctx["extra"]]
    if ctx["fusion"]:
        ov += overrides_fusion(ctx["fusion"])
    cmd = docker_base(nombre, ctx["gtr_data"], ctx["data_cfg"], bool(ctx["fusion"])) + [
        "python3", "main.py", *ov]

    estado = {"pos": 0, "mejor": float("-inf"), "ep": None, "smi": 0, "filas": []}

    def sondea(proc):
        estado["smi"] = max(estado["smi"], sum(gpu_de_contenedor(nombre).values()))
        nuevas, estado["pos"] = lee_nuevas(jsonl, estado["pos"])
        for fila in nuevas:
            estado["filas"].append(fila)
            if fila["val_auroc"] > estado["mejor"]:
                estado["mejor"], estado["ep"] = fila["val_auroc"], fila["epoch"]
            if estado["ep"] is None:   # todo NaN hasta ahora
                continue
            valor = (sum(previos) + estado["mejor"]) / (s + 1)
            trial.report(valor, s * ctx["max_epocas"] + fila["epoch"])
            if trial.should_prune():
                matar_contenedor(nombre, proc, f"poda trial {trial.number} subfold {s}",
                                 d / "poda.json")
                raise optuna.TrialPruned(f"subfold {s}, época {fila['epoch']}")

    rc = ejecuta(nombre, cmd, d / "train.log", sondea, ctx["sondeo"])
    if rc != 0 or estado["ep"] is None:
        raise RuntimeError(f"subfold {s}: rc={rc}, épocas leídas={len(estado['filas'])} "
                           f"(ver {d/'train.log'})")
    return {"auroc": estado["mejor"], "epoca": estado["ep"], "vram_smi_mib": estado["smi"],
            "vram_torch": {k: estado["filas"][-1].get(k) for k in
                           ("vram_pico_reservada_gb", "vram_pico_asignada_gb")}}


def muestrea(trial):
    return {
        "lr": trial.suggest_float("lr", 3e-6, 1e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.3, step=0.05),
        "warmstart": trial.suggest_categorical("warmstart", [5, 10, 20]),
        "capas_descongeladas": trial.suggest_categorical("capas_descongeladas", [1, 2]),
        "bs": trial.suggest_categorical("bs", [8, 16]),
    }


def corre_trial(estudio, ctx):
    libre = vram_libre_mib()
    if ctx["smoke"] or libre < VRAM_MIB[16]:
        estudio.enqueue_trial({"bs": 8}, skip_if_exists=False)
    trial = estudio.ask()
    p = muestrea(trial)
    trial.set_user_attr("vram_libre_al_lanzar_mib", libre)
    print(f"[bohb] trial {trial.number}: {p} (VRAM libre {libre} MiB)", flush=True)
    resultados = []
    try:
        for s in range(vb.K_INTERNO):
            espera_vram(VRAM_MIB[p["bs"]])
            r = entrena_subfold(trial, s, p, ctx, [x["auroc"] for x in resultados])
            resultados.append(r)
            print(f"[bohb]   t{trial.number} s{s}: AUROC {r['auroc']:.4f} ep {r['epoca']}",
                  flush=True)
    except optuna.TrialPruned as e:
        trial.set_user_attr("subfolds_completos", len(resultados))
        estudio.tell(trial, state=optuna.trial.TrialState.PRUNED)
        print(f"[bohb] trial {trial.number} PODADO ({e})", flush=True)
        return "PRUNED"
    except Exception as e:
        trial.set_user_attr("error", str(e)[:500])
        estudio.tell(trial, state=optuna.trial.TrialState.FAIL)
        print(f"[bohb] trial {trial.number} FAIL: {e}", flush=True)
        if "no se liberó" in str(e):
            raise
        return "FAIL"
    except BaseException:
        estudio.tell(trial, state=optuna.trial.TrialState.FAIL)
        raise
    trial.set_user_attr("subfolds", resultados)
    trial.set_user_attr("mejores_epocas", [r["epoca"] for r in resultados])
    score = statistics.fmean(r["auroc"] for r in resultados)
    estudio.tell(trial, score)
    print(f"[bohb] trial {trial.number} COMPLETE score={score:.4f}", flush=True)
    return "COMPLETE"


# reentreno, test y guardado
def reentrena(p, epocas, ctx):
    d = ctx["dir"] / "reentreno"
    run_id = "final"
    ckpt_dir = d / "runs" / ctx["data_cfg"] / "checkpoints" / run_id
    ckpt = ckpt_dir / "0" / "best-final.ckpt"
    if (d / ".COMPLETO").exists() and ckpt.exists():
        print("[bohb] reentreno ya hecho", flush=True)
        return d, run_id, ckpt
    pesos = pesos_clase(ctx["particion"]["train_val"], ctx["etiquetas"])
    d.mkdir(parents=True, exist_ok=True)
    espera_vram(VRAM_MIB[p["bs"]])
    ov = overrides_comunes(ctx["data_cfg"], ctx["overlay_reentreno"], 0, p, pesos,
                           d / "runs", epocas)
    ov = [o for o in ov if not o.startswith("output_subdir=")]
    ov += [f"output_subdir={ckpt_dir}",
           f"model.T_max={ctx['max_epocas']}",   # misma curva de LR que en la CV interna
           "trainer.enable_checkpointing=true", "+trainer.limit_val_batches=0",
           "trainer.callbacks.early_stopping=null",
           "trainer.callbacks.checkpoint.monitor=null",
           "trainer.callbacks.checkpoint.save_last=false",
           "trainer.callbacks.checkpoint.filename=best-final",
           *[x for x in ctx["extra"] if "limit_val" not in x]]
    if ctx["fusion"]:
        ov += overrides_fusion(ctx["fusion"], FOLD_REENTRENO)
    nombre = f"fmB_{ctx['nombre']}_reentreno"
    cmd = docker_base(nombre, ctx["gtr_data"], ctx["data_cfg"], bool(ctx["fusion"])) + [
        "python3", "main.py", *ov]
    rc = ejecuta(nombre, cmd, d / "train.log", lambda _p: None, ctx["sondeo"])
    if rc != 0 or not ckpt.exists():
        raise SystemExit(f"reentreno rc={rc}, ckpt={ckpt.exists()} (ver {d/'train.log'})")
    (d / ".COMPLETO").write_text(f"epocas={epocas} rc=0\n")
    return d, run_id, ckpt


def evalua_test(d_reentreno, run_id, ctx):
    salida = ctx["dir"] / "test"
    if (salida / ".EVALUADO").exists():
        if not (salida / "predictions.csv").exists():
            raise SystemExit(f"{salida} tiene .EVALUADO sin predictions.csv")
        print(f"[bohb] test ya evaluado en {salida}: se reutiliza, no se repite", flush=True)
        return salida
    salida.mkdir(parents=True, exist_ok=True)
    nombre = f"fmB_{ctx['nombre']}_test"
    cmd = docker_base(nombre, ctx["gtr_data"], ctx["data_cfg"], bool(ctx["fusion"])) + [
        "python3", str(CODE / "evaluation/eval_heldout.py"), "--run-id", run_id,
        "--root", str(d_reentreno), "--runs-subdir", ctx["data_cfg"], "--folds", "0",
        "--out", str(salida)]
    rc = ejecuta(nombre, cmd, salida / "eval.log", lambda _p: None, ctx["sondeo"])
    if rc != 0 or not (salida / "predictions.csv").exists():
        raise SystemExit(f"evaluación rc={rc} (ver {salida/'eval.log'})")
    (salida / ".EVALUADO").write_text("evaluación única del test apartado\n")
    return salida


def imagen_id():
    return _sh(["docker", "image", "inspect", IMAGEN, "--format", "{{.Id}}"]).stdout.strip()


def commit_repo():
    return _sh(["git", "-C", str(RAIZ_REPO), "rev-parse", "HEAD"]).stdout.strip()


def cierre(estudio, ctx):
    completos = [t for t in estudio.get_trials(deepcopy=False)
                 if t.state == optuna.trial.TrialState.COMPLETE]
    if not completos:
        raise SystemExit("ningún trial COMPLETE: no hay nada que reentrenar")
    mejor = estudio.best_trial
    epocas = vb.epocas_reentreno(mejor.user_attrs["mejores_epocas"])
    p = dict(mejor.params)
    print(f"[bohb] mejor trial {mejor.number} score={mejor.value:.4f} {p}; "
          f"reentreno de {epocas} épocas", flush=True)
    d, run_id, ckpt = reentrena(p, epocas, ctx)
    eval_dir = evalua_test(d, run_id, ctx)

    oof = ctx["oof_dir"] / f"oof_{ctx['frente']}_{ctx['modalidad']}_sri24.csv"
    oof.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, str(CODE / "evaluation/make_oof.py"),
                        "--predictions", str(eval_dir / "predictions.csv"),
                        "--brazo", "foundation_model" if not ctx["fusion"] else "fusion_fm",
                        "--config", f"bohb:{ctx['nombre']}@sri24",
                        "--entrada-es", "gtr", "--evento", "no_gtr", "--espacio", "sri24",
                        "--splits", str(ctx["gtr_data"] / "cv_splits_5fold_444.json"),
                        "--un-fold", "0", "--cohorte-ids", str(vb.COHORTE),
                        "--out", str(oof)])
    if r.returncode:
        raise SystemExit("make_oof falló")

    destino = ctx["validacion"]
    destino.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, destino / "modelo.ckpt")
    shutil.copy2(oof, destino / oof.name)
    metrica = json.loads((eval_dir / "metrics_aggregate.json").read_text())
    vb.guardar_modelo_huca(destino, ["modelo.ckpt", oof.name], {
        "frente": ctx["frente"], "modalidad": ctx["modalidad"], "data_cfg": ctx["data_cfg"],
        "semilla": SEMILLA,
        "fusion": None if not ctx["fusion"] else {
            "npz": str(ctx["fusion"]), "npz_sha256": vb.sha256_fichero(ctx["fusion"]),
            "dim": FUSION_DIM, "fusion_lr": FUSION_LR, "norm_entrada": False,
            "clave_reentreno": FOLD_REENTRENO},
        "espacio": "sri24", "hiperparametros": p, "trial": mejor.number,
        "score_cv_interna": mejor.value, "mejores_epocas": mejor.user_attrs["mejores_epocas"],
        "epocas_reentreno": epocas, "T_max": ctx["max_epocas"],
        "batch_efectivo": BATCH_EFECTIVO, "n_train": len(ctx["particion"]["train_val"]),
        "n_test": len(ctx["particion"]["test"]),
        "auroc_test_apartado": metrica["aggregate"]["pooled"]["auroc"],
        "imagen_docker": imagen_id(), "commit": commit_repo(),
        "particion_sha256": vb.sha256_fichero(INTERNA), "smoke": ctx["smoke"],
    })
    if ctx["smoke"]:
        (destino / ".SMOKE").write_text("smoke: NO APTO para HUCA ni para el análisis\n")

    filas = [{"trial": t.number, "estado": t.state.name, "score": t.value, **t.params,
              "ultimo_paso": t.last_step} for t in estudio.get_trials(deepcopy=False)]
    with open(ctx["dir"] / "resumen_trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for x in filas for k in x}))
        w.writeheader()
        w.writerows(filas)
    print(f"[bohb] {ctx['nombre']}: test apartado AUROC="
          f"{metrica['aggregate']['pooled']['auroc']:.4f}; modelo en {destino}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modalidad", required=True, choices=MODALIDADES)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-trials", type=int, default=None, help="solo con --smoke")
    ap.add_argument("--fusion", default=None,
                    help="carril C: .npz de vuelco_fusion_tabular.py (111 features crudas)")
    a = ap.parse_args()

    gtr_data = Path(os.environ["GTR_DATA"]).resolve()
    arbol = "vuelco_smoke" if a.smoke else "vuelco"
    frente = "fusion_fm" if a.fusion else "fm"
    nombre = f"{a.modalidad}_sri24"
    salida = gtr_data / arbol / frente / nombre
    fusion = None
    if a.fusion:
        fusion = Path(a.fusion).resolve()
        meta = json.loads(fusion.with_suffix(".json").read_text())
        if meta["sha256"] != vb.sha256_fichero(fusion) or meta["dim"] != FUSION_DIM:
            raise SystemExit(f"{fusion}: sha256 o dim distintos de su .json")
        if meta["particion_sha256"] != vb.sha256_fichero(INTERNA):
            raise SystemExit("el .npz de fusión es de otra partición")
        if meta.get("anatomia") != vb.ANATOMIA_FUSION:
            raise SystemExit(f"el .npz de fusión es de anatomía {meta.get('anatomia')!r}, "
                             f"no {vb.ANATOMIA_FUSION!r}")
    salida.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        (salida / ".SMOKE").write_text("smoke: fuera del árbol canónico\n")
    elif (salida / ".SMOKE").exists():
        raise SystemExit(f"{salida} lleva .SMOKE")
    if a.n_trials and not a.smoke:
        raise SystemExit("--n-trials solo con --smoke: 20 trials es el pre-registro")

    signal.signal(signal.SIGTERM, _al_recibir_senal)
    signal.signal(signal.SIGHUP, _al_recibir_senal)
    signal.signal(signal.SIGINT, _al_recibir_senal)

    raiz_datos = gtr_data / "preprocessed" / "sri24_t1ce_flair_t1_t2_1mm"
    particion = vb.cargar_particion(INTERNA, gtr_data / "cv_splits_5fold_444.json")
    comprobar_particion(particion, raiz_datos)
    overlay_interna = salida / "overlay_interna"
    overlay_reentreno = salida / "overlay_reentreno"
    crear_overlay(overlay_interna, raiz_datos, particion["subfolds"], [{"test": []}] * 3)
    crear_overlay(overlay_reentreno, raiz_datos,
                  [{"train": particion["train_val"], "val": []}],
                  [{"test": particion["test"]}])

    max_epocas = 3 if a.smoke else MAX_EPOCAS
    n_trials = (a.n_trials or 2) if a.smoke else vb.N_TRIALS
    ctx = {
        "dir": salida, "nombre": nombre, "modalidad": a.modalidad, "smoke": a.smoke,
        "frente": frente, "fusion": fusion,
        "gtr_data": gtr_data, "data_cfg": MODALIDADES[a.modalidad], "particion": particion,
        "etiquetas": json.loads((raiz_datos / "labelsTr.json").read_text()),
        "overlay_interna": overlay_interna, "overlay_reentreno": overlay_reentreno,
        "max_epocas": max_epocas, "sondeo": 3 if a.smoke else 10,
        "extra": ["+trainer.limit_train_batches=12", "+trainer.limit_val_batches=8"]
                 if a.smoke else [],
        "oof_dir": gtr_data / arbol / "oof",
        "validacion": gtr_data / (arbol if a.smoke else "") / "validacion_externa"
                      / f"{frente}_{a.modalidad}",
    }
    if vb.producto_completo(ctx["validacion"], ["modelo.ckpt"],
                            f"oof_{frente}_{a.modalidad}_sri24.csv", len(particion["test"])):
        print(f"[bohb] {nombre}: producto completo en {ctx['validacion']}; nada que hacer",
              flush=True)
        return
    estudio = vb.crear_estudio(
        nombre, salida / "estudio.db", HB_MIN_EPOCAS, vb.K_INTERNO * max_epocas, smoke=a.smoke,
        firma_estudio=vb.firma(RECETA, fusion=None if fusion is None
                               else vb.sha256_fichero(fusion)))
    seguidos = 0
    while vb.n_validos(estudio) < n_trials:
        resultado = corre_trial(estudio, ctx)
        seguidos = seguidos + 1 if resultado == "FAIL" else 0
        if seguidos >= FALLOS_MAX:
            raise SystemExit(f"{FALLOS_MAX} trials seguidos en FAIL: paro")
    cierre(estudio, ctx)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""BOHB de la CNN y el ViT sobre fold_0."""
import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

os.environ["GATE_SPACE"] = "sri24"
RAIZ_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ_REPO / "00_pipeline" / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import optuna
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import gate as G
import vuelco_bohb as vb
from src.engine import _forward, _unpack, cosine_warmstart, evaluate, train_model
from src.losses import build_criterion
from src.models.registry import build_model
from src.utils import get_device, seed_everything

FRENTES = {"cnn": "simple3dcnn", "vit": "vit3d"}
MODALIDADES = {"t1ce": ("t1ce",), "flair": ("flair",), "ambas": ("t1ce", "flair")}
MAX_EPOCAS = 100   # = FM (bohb_fm.MAX_EPOCAS)
PATIENCE = 30
HB_MIN_EPOCAS = 25
SEMILLA = 42
INTERNA = vb.INTERNA
POOLS_PERMITIDOS = ["max", "gem"]   # sin avg (GAP refutado) ni masked_avg
WARMSTART = [5, 10, 20]   # = FM
AUG = "bgv2"
FUSION_DIM = 111
FUSION_LR = 1e-3
FOLD_REENTRENO = vb.K_INTERNO
SD_MIN_TEST = 0.02
RECETA = "homog_20261118"


def muestrea(trial, frente):
    p = {
        "lr": trial.suggest_float("lr", 1e-5, 5e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.3, step=0.05),
        "warmstart": trial.suggest_categorical("warmstart", WARMSTART),
        "batch_size": trial.suggest_categorical("batch_size", [2, 4]),
    }
    if frente == "cnn":
        p["pool"] = trial.suggest_categorical("pool", POOLS_PERMITIDOS)
    else:
        p["dropout"] = trial.suggest_categorical("dropout", [0.1, 0.2, 0.4])
    return p


def pos_weight(ctx, ids_train):
    """n_neg/n_pos del train que se va a ajustar (positiva = GTR, la etiqueta del gate)."""
    y = ctx["df"].loc[ctx["df"]["ID"].isin(ids_train), "gtr_label"].astype(int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n0 or not n1:
        raise SystemExit("clase vacía en un train")
    return n0 / n1


def model_cfg(ctx, p):
    return {"pool_mode": p["pool"]} if ctx["frente"] == "cnn" else {"dropout": p["dropout"]}


def construye(ctx, p, ids_train):
    base, usa_coords = build_model(FRENTES[ctx["frente"]], in_channels=len(ctx["mods"]),
                                   use_coords=False, model_cfg=model_cfg(ctx, p),
                                   device=torch.device("cpu"))
    if ctx["fusion"] is None:
        modelo = base.to(ctx["device"])
        grupos = [{"params": [q for q in modelo.parameters() if q.requires_grad]}]
    else:
        from src.models.fusion import FusionCNN, FusionViT
        Fus = FusionCNN if ctx["frente"] == "cnn" else FusionViT
        modelo, usa_coords = Fus(base, FUSION_DIM, norm_entrada=False).to(ctx["device"]), True
        fus = {id(q) for q in modelo.params_fusion()}
        grupos = [{"params": [q for q in modelo.parameters() if q.requires_grad and id(q) not in fus]},
                  {"params": modelo.params_fusion(), "lr": FUSION_LR}]
    crit = build_criterion("bce_smooth", pos_weight=pos_weight(ctx, ids_train),
                           smoothing=p["label_smoothing"], device=ctx["device"])
    opt = optim.AdamW(grupos, lr=p["lr"], weight_decay=p["weight_decay"])
    sched = cosine_warmstart(opt, MAX_EPOCAS, p["warmstart"])
    return modelo, usa_coords, crit, opt, sched


class ConTabular(Dataset):
    """El 2.º elemento del lote (centroide, no usado: use_coords=False) pasa a ser el"""

    def __init__(self, base, emb, fold, rol):
        self.base, self.emb, self.fold, self.rol = base, emb, fold, rol
        self.ids = base.df["ID"].tolist()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        v = torch.from_numpy(self.emb.vector(self.ids[i], self.fold, self.rol).copy())
        return (s[0], v) + tuple(s[2:])


def cargador(ctx, ids, fase, es_train, bs, clave=None, rol=None):
    d = ctx["df"][ctx["df"]["ID"].isin(ids)].copy()
    if len(d) != len(set(ids)):
        raise SystemExit(f"{len(set(ids)) - len(d)} IDs de la partición sin imagen")
    ld = G._loader(d, "gtr_label", list(ctx["mods"]), fase, es_train, bs, aug_policy=AUG)
    if ctx["fusion"] is None:
        return ld
    return DataLoader(ConTabular(ld.dataset, ctx["fusion"], clave, rol), batch_size=bs,
                      shuffle=es_train, num_workers=ld.num_workers)


def verifica_espejo(ctx, n_pac=8, n_rep=10):
    """Lado L-R del tumor tras la augmentation REAL de entrenamiento (mismo BraTSDataset,"""
    import numpy as np
    tr = ctx["particion"]["subfolds"][0]["train"]
    ds = G._loader(ctx["df"][ctx["df"]["ID"].isin(tr)].copy(), "gtr_label", list(ctx["mods"]),
                   "train", True, 1, return_mask=True, aug_policy=AUG).dataset
    from src.data.aug_bgv2 import MIRROR_AXES
    import nibabel as nib
    casos, cambios, movidos = [], 0, 0
    for i in range(len(ds)):
        m0 = nib.load(ds.df.loc[i, "mask_path"]).get_fdata() > 0
        x = np.nonzero(m0)[0]
        mitad = m0.shape[0] / 2
        if not len(x) or not (x.max() < mitad - 15 or x.min() > mitad + 15):
            continue
        lado = x.mean() > mitad
        for _ in range(n_rep):
            m = ds[i][3].numpy() > 0
            xm = np.nonzero(m)[0]
            cambios += int(len(xm) > 0 and (xm.mean() > mitad) != lado)
            movidos += int(len(xm) > 0 and abs(np.nonzero(m)[1].mean() - np.nonzero(m0)[1].mean()) > 10)
        casos.append(ds.df.loc[i, "ID"])
        if len(casos) == n_pac:
            break
    r = {"mirror_axes": list(MIRROR_AXES), "pacientes": casos, "sorteos": len(casos) * n_rep,
         "cambios_de_lado_LR": cambios, "movidos_AP_mas_10vox": movidos}
    print(f"[bohb] espejo en el dataset real de entrenamiento: {r}", flush=True)
    if cambios or len(casos) < n_pac:
        raise SystemExit(f"verificación del espejo: {r}")
    return r


def libera():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def entrena_subfold(trial, s, p, ctx, previos):
    sf = ctx["particion"]["subfolds"][s]
    tr, va = sf["train"], sf["val"]
    if ctx["smoke"]:
        tr, va = tr[:12], va[:16]
    seed_everything(SEMILLA)
    modelo, usa_coords, crit, opt, sched = construye(ctx, p, tr)
    est = {"mejor": float("-inf"), "ep": None}

    def al_final(epoca, auc):
        if auc == auc and auc > est["mejor"]:
            est["mejor"], est["ep"] = auc, epoca
        if est["ep"] is None:
            return
        trial.report((sum(previos) + est["mejor"]) / (s + 1), s * MAX_EPOCAS + epoca)
        if trial.should_prune():
            raise optuna.TrialPruned(f"subfold {s}, época {epoca}")

    try:
        train_model(modelo, cargador(ctx, tr, "train", True, p["batch_size"], s, "train"),
                    cargador(ctx, va, "val", False, p["batch_size"], s, "val"), crit, opt,
                    ctx["device"], usa_coords, num_epochs=ctx["max_epocas"], patience=PATIENCE,
                    ckpt_path=None, select_by="val_auc", al_final_epoca=al_final,
                    scheduler=sched)
    finally:
        del modelo, opt
        libera()
    if est["ep"] is None:
        raise RuntimeError(f"subfold {s}: Val/AUROC siempre NaN")
    return {"auroc": est["mejor"], "epoca": est["ep"]}


def objetivo(ctx):
    def corre(trial):
        p = muestrea(trial, ctx["frente"])
        print(f"[bohb] trial {trial.number}: {p}", flush=True)
        res = []
        for s in range(vb.K_INTERNO):
            r = entrena_subfold(trial, s, p, ctx, [x["auroc"] for x in res])
            res.append(r)
        trial.set_user_attr("subfolds", res)
        trial.set_user_attr("mejores_epocas", [r["epoca"] for r in res])
        return statistics.fmean(r["auroc"] for r in res)
    return corre


def reentrena(p, epocas, ctx):
    ids = ctx["particion"]["train_val"][:24] if ctx["smoke"] else ctx["particion"]["train_val"]
    seed_everything(SEMILLA)
    modelo, usa_coords, crit, opt, sched = construye(ctx, p, ids)
    cargador_tr = cargador(ctx, ids, "train", True, p["batch_size"], FOLD_REENTRENO, "train")
    lrs = []
    for e in range(epocas):
        lrs.append(opt.param_groups[0]["lr"])
        print(f"[bohb] reentreno época {e + 1}/{epocas} lr={lrs[-1]:.3e} "
              f"(coseno, warmstart {p['warmstart']}, T_max {MAX_EPOCAS})", flush=True)
        modelo.train()
        for lote in cargador_tr:
            img, coords, y, masc = _unpack(lote, ctx["device"])
            opt.zero_grad()
            perdida = crit(_forward(modelo, img, coords, usa_coords, masc), y)
            perdida.backward()
            opt.step()
        sched.step()
    ctx["lrs_reentreno"] = lrs
    return modelo, usa_coords, crit


def evalua_test(modelo, usa_coords, crit, p, ctx):
    salida = ctx["dir"] / "test"
    if (salida / ".EVALUADO").exists():
        if not (salida / "predictions.csv").exists():
            raise SystemExit(f"{salida} tiene .EVALUADO sin predictions.csv")
        print("[bohb] test ya evaluado: se reutiliza, no se repite", flush=True)
        return salida
    salida.mkdir(parents=True, exist_ok=True)
    cargador_te = cargador(ctx, ctx["particion"]["test"], "val", False, p["batch_size"],
                           FOLD_REENTRENO, "test")
    r = evaluate(modelo, cargador_te, ctx["device"], usa_coords, criterion=crit, desc="test")
    ids = cargador_te.dataset.ids if ctx["fusion"] is not None else \
        cargador_te.dataset.df["ID"].tolist()
    vb.escribe_predicciones(salida / "predictions.csv", ids, r["probs"], r["labels"])
    (salida / "metrics.json").write_text(json.dumps(r["metrics"], indent=1) + "\n")
    (salida / ".EVALUADO").write_text("evaluación única del test apartado\n")
    return salida


def cierre(estudio, ctx):
    mejor = estudio.best_trial
    p = dict(mejor.params)
    epocas = vb.epocas_reentreno(mejor.user_attrs["mejores_epocas"])
    print(f"[bohb] mejor trial {mejor.number} score={mejor.value:.4f} {p}; "
          f"reentreno de {epocas} épocas", flush=True)
    modelo, usa_coords, crit = reentrena(p, epocas, ctx)
    eval_dir = evalua_test(modelo, usa_coords, crit, p, ctx)

    nombre_oof = f"oof_{ctx['tag']}_{ctx['modalidad']}_sri24.csv"
    oof = ctx["oof_dir"] / nombre_oof
    vb.make_oof(eval_dir / "predictions.csv", ctx["tag"], f"bohb:{ctx['nombre']}@sri24", "gtr",
                ctx["gtr_data"] / "cv_splits_5fold_444.json", oof)
    destino = ctx["validacion"]
    destino.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), destino / "modelo.pth")
    (destino / nombre_oof).write_bytes(oof.read_bytes())
    met = json.loads((eval_dir / "metrics.json").read_text())
    import pandas as pd
    sd_test = float(pd.read_csv(eval_dir / "predictions.csv")["prob"].std())
    print(f"[bohb] sd(y_prob) en test = {sd_test:.4f} (umbral de colapso {SD_MIN_TEST})", flush=True)
    commit = subprocess.run(["git", "-C", str(RAIZ_REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False).stdout.strip()
    vb.guardar_modelo_huca(destino, ["modelo.pth", nombre_oof], {
        "frente": ctx["tag"], "arquitectura": FRENTES[ctx["frente"]],
        "modalidad": ctx["modalidad"], "espacio": "sri24", "hiperparametros": p,
        "in_channels": len(ctx["mods"]), "canales": list(ctx["mods"]),
        "model_cfg": model_cfg(ctx, p), "use_coords": False,
        "receta": {"optimizador": "AdamW", "perdida": "BCE con label smoothing + pos_weight",
                   "scheduler": f"coseno + warmstart por época, T_max={MAX_EPOCAS}",
                   "max_epocas": MAX_EPOCAS, "patience": PATIENCE,
                   "augmentation": "bgv2 = política del FM, mirror_axes=(1, 2)",
                   "semilla": SEMILLA},
        "fusion": None if ctx["fusion"] is None else {
            "npz": str(ctx["fusion_path"]), "npz_sha256": vb.sha256_fichero(ctx["fusion_path"]),
            "dim": FUSION_DIM, "fusion_lr": FUSION_LR, "norm_entrada": False,
            "inyeccion": "antes del pooling global" if ctx["frente"] == "cnn"
                         else "CLS tras self.norm, antes de mlp_head",
            "clave_reentreno": FOLD_REENTRENO},
        "balanceo": f"BCE pos_weight=n_neg/n_pos del train = "
                    f"{pos_weight(ctx, ctx['particion']['train_val']):.6f}",
        "entrada": "espacio B propio sri24_input: t1ce/flair del pipeline nativo "
                   "(hucalike/derivatives) llevados a SRI24 por un afín T1→SRI24 de 12 DOF y "
                   "recortados a la caja fija 160×192×160, RAS 1 mm, eje 0 = L-R; tumor = "
                   "nnU-Net BAMF nativo por el mismo afín; manifiesto "
                   "hucalike/tables/sri24_manifest.csv vía gate.load_cohort. Z-score de "
                   "vóxeles > 0 en BraTSDataset. NO es el preproc de UPenn. "
                   "Salida = sigmoid(logit) = P(GTR)",
        "trial": mejor.number, "score_cv_interna": mejor.value,
        "mejores_epocas": mejor.user_attrs["mejores_epocas"], "epocas_reentreno": epocas,
        "n_train": len(ctx["particion"]["train_val"]), "n_test": len(ctx["particion"]["test"]),
        "auroc_test_apartado": met["auroc"], "commit": commit,
        "sd_prob_test": sd_test, "lr_reentreno_por_epoca": ctx.get("lrs_reentreno"),
        "verificacion_espejo": ctx.get("espejo"),
        "particion_sha256": vb.sha256_fichero(INTERNA), "smoke": ctx["smoke"],
    })
    if ctx["smoke"]:
        (destino / ".SMOKE").write_text("smoke: NO APTO para HUCA ni para el análisis\n")
    if sd_test < SD_MIN_TEST:
        (destino / "COLAPSO").write_text(f"sd(y_prob) test = {sd_test:.5f} < {SD_MIN_TEST}\n")
        raise SystemExit(f"{ctx['nombre']}: COLAPSO, sd(y_prob) en test = {sd_test:.5f} "
                         f"< {SD_MIN_TEST} (salida casi constante). Marcado COLAPSO, rc=1: esta combinación "
                         f"no es apta; vuelco_img.sh lo registra y sigue con las demás")
    print(f"[bohb] {ctx['nombre']}: test apartado AUROC={met['auroc']:.4f}; modelo en {destino}",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frente", required=True, choices=FRENTES)
    ap.add_argument("--modalidad", required=True, choices=MODALIDADES)
    ap.add_argument("--fusion", default=None,
                    help="carril C: .npz de vuelco_fusion_tabular.py (111 features crudas)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-epocas", type=int, default=2)
    a = ap.parse_args()

    gtr_data = Path(os.environ["GTR_DATA"]).resolve()
    arbol = "vuelco_smoke" if a.smoke else "vuelco"
    tag = f"fusion_{a.frente}" if a.fusion else a.frente
    nombre = f"{tag}_{a.modalidad}_sri24"
    salida = gtr_data / arbol / "img" / nombre
    salida.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        (salida / ".SMOKE").write_text("smoke: fuera del árbol canónico\n")
    elif (salida / ".SMOKE").exists():
        raise SystemExit(f"{salida} lleva .SMOKE")

    fusion, fusion_path = None, None
    if a.fusion:
        fusion_path = Path(a.fusion).resolve()
        meta = json.loads(fusion_path.with_suffix(".json").read_text())
        if meta["sha256"] != vb.sha256_fichero(fusion_path) or meta["dim"] != FUSION_DIM:
            raise SystemExit(f"{fusion_path}: sha256 o dim distintos de su .json")
        if meta["particion_sha256"] != vb.sha256_fichero(INTERNA):
            raise SystemExit("el .npz de fusión es de otra partición")
        if meta.get("anatomia") != vb.ANATOMIA_FUSION:
            raise SystemExit(f"el .npz de fusión es de anatomía {meta.get('anatomia')!r}, "
                             f"no {vb.ANATOMIA_FUSION!r}")
        fusion = G._carga_fusion(fusion_path, False)["emb"]

    particion = vb.cargar_particion(INTERNA, gtr_data / "cv_splits_5fold_444.json")
    df = G.load_cohort()[0]
    vb.exige_cohorte(df["ID"], nombre)
    max_epocas = a.smoke_epocas if a.smoke else MAX_EPOCAS
    ctx = {
        "frente": a.frente, "tag": tag, "modalidad": a.modalidad, "mods": MODALIDADES[a.modalidad],
        "dir": salida, "nombre": nombre, "smoke": a.smoke, "gtr_data": gtr_data,
        "particion": particion, "max_epocas": max_epocas, "device": get_device(),
        "df": df, "oof_dir": gtr_data / arbol / "oof",
        "fusion": fusion, "fusion_path": fusion_path,
        "validacion": gtr_data / (arbol if a.smoke else "") / "validacion_externa"
                      / f"{tag}_{a.modalidad}",
    }
    if vb.producto_completo(ctx["validacion"], ["modelo.pth"],
                            f"oof_{tag}_{a.modalidad}_sri24.csv", len(particion["test"])):
        print(f"[bohb] {nombre}: producto completo; nada que hacer", flush=True)
        return
    ctx["espejo"] = verifica_espejo(ctx)
    estudio = vb.crear_estudio(
        nombre, salida / "estudio.db", HB_MIN_EPOCAS, vb.K_INTERNO * MAX_EPOCAS, smoke=a.smoke,
        firma_estudio=vb.firma(RECETA, fusion=None if fusion_path is None
                               else vb.sha256_fichero(fusion_path)))
    vb.corre_estudio(estudio, 2 if a.smoke else vb.N_TRIALS, objetivo(ctx))
    cierre(estudio, ctx)


if __name__ == "__main__":
    main()

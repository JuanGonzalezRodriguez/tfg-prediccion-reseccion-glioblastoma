import csv
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

import optuna

CONFIG = Path(__file__).resolve().parents[1] / "config"
INTERNA = CONFIG / "vuelco_fold0_interna3_comun.json"
COHORTE = CONFIG / "vuelco_cohorte_comun.txt"

N_TRIALS = 20
ANATOMIA_FUSION = "atlas"
K_INTERNO = 3
SEMILLA_TPE = 42
HB_FACTOR = 3
N_STARTUP_TPE = 8
ESTADOS_VALIDOS = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


def sha256_fichero(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_particion(json_interna, cv_splits):
    """Lee la CV interna fijada y comprueba que sale del cv_splits de esta máquina."""
    p = json.loads(Path(json_interna).read_text())
    real = sha256_fichero(cv_splits)
    if real != p["cv_splits_sha256"]:
        raise SystemExit(f"{cv_splits} no es la partición fijada: sha256 {real[:12]} "
                         f"!= {p['cv_splits_sha256'][:12]}")
    if p["fold_externo"] != "fold_0" or len(p["subfolds"]) != K_INTERNO:
        raise SystemExit("la partición interna no es fold_0 con k=3")
    if "cohorte_comun_sha256" in p:
        if sha256_fichero(COHORTE) != p["cohorte_comun_sha256"]:
            raise SystemExit(f"{COHORTE.name} no es la cohorte de {Path(json_interna).name}")
        ids = [x for x in COHORTE.read_text().split() if x]
        if sorted(p["train_val"] + p["test"]) != ids or len(ids) != p["cohorte_comun_n"]:
            raise SystemExit("train+val+test != cohorte común")
    prohibidos = set(p["test"])
    for s in p["subfolds"]:
        if prohibidos & (set(s["train"]) | set(s["val"])):
            raise SystemExit("FUGA: un ID del test apartado está en un subfold interno")
    return p


class PodaSmoke(optuna.pruners.BasePruner):

    def __init__(self, trial_a_podar=1, desde_paso=1):
        self.trial_a_podar = trial_a_podar
        self.desde_paso = desde_paso

    def prune(self, study, trial):
        paso = trial.last_step
        return trial.number == self.trial_a_podar and paso is not None and paso >= self.desde_paso


def firma(receta, **extra):
    """Firma de un estudio: receta + partición. Un estudio con otra firma no se reanuda."""
    return json.dumps({"receta": receta, "particion_sha256": sha256_fichero(INTERNA), **extra},
                      sort_keys=True)


def crear_estudio(nombre, ruta_db, min_resource, max_resource, smoke=False, firma_estudio=None,
                  poda=True):
    """TPE multivariante + Hyperband (BOHB) o, con poda=False, TPE sin poda. Reanudable."""
    sampler = optuna.samplers.TPESampler(
        multivariate=True, seed=SEMILLA_TPE, n_startup_trials=N_STARTUP_TPE)
    if not poda:
        pruner = optuna.pruners.NopPruner()
    else:
        pruner = (PodaSmoke() if smoke else optuna.pruners.HyperbandPruner(
            min_resource=min_resource, max_resource=max_resource, reduction_factor=HB_FACTOR))
    estudio = optuna.create_study(
        study_name=nombre, storage=f"sqlite:///{ruta_db}", direction="maximize",
        sampler=sampler, pruner=pruner, load_if_exists=True)
    if firma_estudio is not None:
        previa = estudio.user_attrs.get("firma")
        if estudio.get_trials(deepcopy=False) and previa != firma_estudio:
            raise SystemExit(f"{ruta_db} es de otra receta/partición (firma {previa!r}). "
                             f"Archívalo en vuelco/_obsoletos_*/ antes de relanzar.")
        estudio.set_user_attr("firma", firma_estudio)
    # un trial en RUNNING al arrancar es de una ejecución cortada
    for t in estudio.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        estudio.tell(t.number, state=optuna.trial.TrialState.FAIL)
        print(f"[bohb] trial {t.number} cortado en una ejecución previa: FAIL", flush=True)
    return estudio


def n_validos(estudio):
    return len(estudio.get_trials(deepcopy=False, states=ESTADOS_VALIDOS))


def epocas_reentreno(mejores_epocas):
    """Nº de épocas del reentreno: mediana de las mejores épocas de la CV interna."""
    return int(statistics.median_low(mejores_epocas)) + 1


def producto_completo(destino, ficheros, oof, n_filas):
    """Sentinela = producto: ficheros presentes, sha256 correctos y OOF íntegro."""
    destino = Path(destino)
    sumas = destino / "SHA256SUMS"
    faltan = [f for f in [*ficheros, oof, "hiperparametros.json"] if not (destino / f).exists()]
    if faltan or not sumas.exists():
        return False
    hp = json.loads((destino / "hiperparametros.json").read_text())
    if hp.get("particion_sha256") != sha256_fichero(INTERNA):
        raise SystemExit(f"{destino} es de otra partición ({str(hp.get('particion_sha256'))[:12]}): "
                         f"archívalo en vuelco/_obsoletos_*/ antes de relanzar")
    with open(destino / oof) as f:
        if sum(1 for _ in csv.DictReader(f)) != n_filas:
            return False
    for linea in sumas.read_text().splitlines():
        esperado, nombre = linea.split("  ", 1)
        if sha256_fichero(destino / nombre) != esperado:
            return False
    return True


def corre_estudio(estudio, n_trials, objetivo, fallos_max=5):
    """Bucle ask/tell hasta n_trials válidos; un FAIL no gasta presupuesto."""
    seguidos = 0
    while n_validos(estudio) < n_trials:
        trial = estudio.ask()
        try:
            score = objetivo(trial)
        except optuna.TrialPruned:
            estudio.tell(trial, state=optuna.trial.TrialState.PRUNED)
            print(f"[bohb] trial {trial.number} PODADO", flush=True)
            seguidos = 0
        except Exception as e:
            trial.set_user_attr("error", str(e)[:500])
            estudio.tell(trial, state=optuna.trial.TrialState.FAIL)
            print(f"[bohb] trial {trial.number} FAIL: {e}", flush=True)
            seguidos += 1
            if seguidos >= fallos_max:
                raise SystemExit(f"{fallos_max} trials seguidos en FAIL: paro")
        else:
            estudio.tell(trial, score)
            print(f"[bohb] trial {trial.number} COMPLETE score={score:.4f}", flush=True)
            seguidos = 0


def escribe_predicciones(ruta, ids, probs, labels):
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "id", "prob", "pred", "label"])
        for cid, prob, y in zip(ids, probs, labels):
            w.writerow([0, cid, repr(float(prob)), int(prob >= 0.5), int(y)])


def exige_cohorte(ids_frente, nombre):
    """Todos los de la cohorte común tienen que estar en el frente (si no, el n cambia)."""
    faltan = sorted(set(x for x in COHORTE.read_text().split() if x) - set(ids_frente))
    if faltan:
        raise SystemExit(f"{nombre}: {len(faltan)} de la cohorte común sin datos: {faltan[:5]}")


def make_oof(predicciones, brazo, config, entrada, cv_splits, salida, cohorte_ids=COHORTE):
    """Llama a make_oof.py con --un-fold 0; espacio sri24 y evento no_gtr fijos."""
    script = Path(__file__).resolve().parents[2] / "02_foundation_model/evaluation/make_oof.py"
    cmd = [sys.executable, str(script), "--predictions", str(predicciones), "--brazo", brazo,
           "--config", config, "--entrada-es", entrada, "--evento", "no_gtr",
           "--espacio", "sri24", "--splits", str(cv_splits), "--un-fold", "0",
           "--out", str(salida)]
    if cohorte_ids:
        cmd += ["--cohorte-ids", str(cohorte_ids)]
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    if subprocess.run(cmd, check=False).returncode:
        raise SystemExit("make_oof falló")


def guardar_modelo_huca(destino, ficheros, hiperparametros):
    """Copia hecha por el llamante; aquí el JSON y el sha256 de todo lo guardado."""
    destino = Path(destino)
    (destino / "hiperparametros.json").write_text(
        json.dumps(hiperparametros, indent=1, sort_keys=True) + "\n")
    lineas = [f"{sha256_fichero(destino / f)}  {f}\n"
              for f in [*ficheros, "hiperparametros.json"]]
    (destino / "SHA256SUMS").write_text("".join(lineas))

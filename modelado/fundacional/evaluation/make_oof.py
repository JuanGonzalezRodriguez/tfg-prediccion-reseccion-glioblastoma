#!/usr/bin/env python3
"""predicciones OOF por paciente, en el formato del stacking (Bloque 9)."""
import argparse
import csv
import json
import re
import sys
from collections import Counter

COLUMNAS = ["paciente_id", "fold", "y_prob", "y_true", "brazo", "config", "evento", "espacio"]
ESPACIOS = ("upenn", "cls", "sri24")


def _fold(v):
    """El indice de fold llega como 0..4 (eval_heldout) o como 'fold_0' (gate.py)."""
    v = str(v).strip()
    m = re.fullmatch(r"(?:fold[_-]?)?(\d+)", v)
    if not m:
        sys.exit(f"[ERROR] indice de fold no reconocido: {v!r}")
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="predictions.csv de eval_heldout.py")
    ap.add_argument("--brazo", required=True, help="foundation_model | cnn_propia")
    ap.add_argument("--config", required=True, help="etiqueta de la configuracion")
    ap.add_argument("--splits", required=True, help="cv_splits_5fold_444.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--col-id", default="id")
    ap.add_argument("--col-prob", default="prob")
    ap.add_argument("--col-label", default="label")
    ap.add_argument("--col-fold", default="fold")
    ap.add_argument("--evento", choices=["no_gtr", "gtr"], default="no_gtr",
                    help="Suceso que representa y_prob en la SALIDA. Por defecto "
                         "'no_gtr', que es el del Bloque 7 (ver docstring).")
    ap.add_argument("--espacio", required=True, choices=ESPACIOS,
                    help="OBLIGATORIO: espacio de imagen de las predicciones (ver "
                         "ESPACIOS). Sin default a proposito: un default 'upenn' "
                         "etiquetaria mal en silencio a cualquier brazo nuevo que se "
                         "olvidara de pasarlo.")
    ap.add_argument("--permitir-incompleto", action="store_true",
                    help="SOLO para el --smoke del lanzador: degrada a aviso el "
                         "requisito de cubrir los 444 (un smoke entrena 1 fold, no "
                         "puede cubrirlos). NO relaja nada mas: pertenencia a la "
                         "cohorte, fold correcto y probabilidades-no-clases siguen "
                         "abortando, que son las comprobaciones anti-fuga. El fichero "
                         "resultante lleva la marca 'PARCIAL' en la columna config y "
                         "no debe entrar en el Bloque 9.")
    ap.add_argument("--entrada-es", choices=["gtr", "no_gtr"], default="gtr",
                    help="Suceso que representa la columna de probabilidad de "
                         "ENTRADA. eval_heldout.py da P(clase 1) = P(GTR).")
    ap.add_argument("--un-fold", type=int, default=None,
                    help="Vuelco: la cohorte esperada es SOLO el test de ese "
                         "fold. Exige cubrirlo entero y no lleva marca PARCIAL.")
    ap.add_argument("--cohorte-ids", default=None,
                    help="Con --un-fold: fichero con un ID por línea. La cohorte esperada "
                         "es la intersección con el brazo (p. ej. 86 de 89 en FastSurfer).")
    a = ap.parse_args()
    if a.un_fold is not None and a.permitir_incompleto:
        sys.exit("[ERROR] --un-fold y --permitir-incompleto son excluyentes")
    invertir = a.entrada_es != a.evento
    config = a.config + (":PARCIAL" if a.permitir_incompleto else "")

    folds = json.load(open(a.splits))["folds"]
    fold_de = {}
    for k, f in folds.items():
        idx = int(k.split("_")[1])
        for cid in f["test"]:
            fold_de[cid] = idx
    cohorte = set(fold_de)
    if a.un_fold is not None:
        cohorte = {c for c, k in fold_de.items() if k == a.un_fold}
    if a.cohorte_ids:
        if a.un_fold is None:
            sys.exit("[ERROR] --cohorte-ids exige --un-fold")
        cohorte &= {x.strip() for x in open(a.cohorte_ids) if x.strip()}
    n_cohorte = len(cohorte)

    filas, errores = [], []
    vistos = Counter()
    for r in csv.DictReader(open(a.predictions)):
        cid = r[a.col_id].strip()
        fold = _fold(r[a.col_fold])
        prob = float(r[a.col_prob])
        y = int(float(r[a.col_label]))
        vistos[cid] += 1
        if cid not in cohorte:
            errores.append(f"{cid}: NO esta en la cohorte esperada de {n_cohorte} "
                           f"(¿cohorte 503 o fold equivocado?)")
            continue
        if fold != fold_de[cid]:
            errores.append(f"{cid}: predicho en el fold {fold}, pero en "
                           f"cv_splits_5fold_444 su test es el fold {fold_de[cid]}")
        if not 0.0 <= prob <= 1.0:
            errores.append(f"{cid}: y_prob={prob} fuera de [0,1]")
        if invertir:
            prob, y = 1.0 - prob, 1 - y
        filas.append(dict(paciente_id=cid, fold=fold, y_prob=prob, y_true=y,
                          brazo=a.brazo, config=config, evento=a.evento,
                          espacio=a.espacio))

    repes = [c for c, n in vistos.items() if n > 1]
    if repes:
        errores.append(f"{len(repes)} pacientes repetidos (p.ej. {repes[:5]})")
    faltan = cohorte - set(vistos)
    if faltan:
        msg = f"faltan {len(faltan)} de los {n_cohorte} (p.ej. {sorted(faltan)[:5]})"
        if a.permitir_incompleto:
            print(f"[make_oof]  PARCIAL: {msg}. Permitido por "
                  f"--permitir-incompleto (smoke); NO es un OOF valido para el "
                  f"Bloque 9.", file=sys.stderr)
        else:
            errores.append(msg)

    # probabilidades, no clases duras
    probs = {f["y_prob"] for f in filas}
    if probs and probs <= {0.0, 1.0}:
        errores.append("y_prob solo toma valores 0/1: son CLASES DURAS, no "
                       "probabilidades — el AUROC no seria recuperable")

    if errores:
        print(f"[make_oof] {len(errores)} problemas; NO se escribe nada:", file=sys.stderr)
        for e in errores[:15]:
            print("   -", e, file=sys.stderr)
        sys.exit(1)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(sorted(filas, key=lambda r: r["paciente_id"]))

    pos = sum(r["y_true"] for r in filas)
    print(f"[make_oof] {len(filas)} pacientes, cada uno una vez, en su fold de "
          f"cv_splits_5fold_444 · evento='{a.evento}' · espacio='{a.espacio}' · "
          f"{pos} pos / {len(filas)-pos} neg"
          + (f" (INVERTIDO desde '{a.entrada_es}')" if invertir else ""))
    print(f"[make_oof] y_prob en [{min(f['y_prob'] for f in filas):.4f}, "
          f"{max(f['y_prob'] for f in filas):.4f}] · {len(probs)} valores distintos")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

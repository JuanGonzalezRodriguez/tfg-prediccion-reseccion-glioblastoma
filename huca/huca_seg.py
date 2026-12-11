"""HUCA — nnU-Net BAMF sobre los 7 de HUCA."""
import argparse, json, os, sys, time

GTR_DATA = os.environ.get("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
HUCA = os.environ.get("COHORT_ROOT", f"{GTR_DATA}/huca")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{REPO}/seg_native")
import seg_native as sn

ESPACIOS = {
    "nativo": {
        "canal": lambda pid, k: f"{HUCA}/derivatives/seg_input/{pid}/{pid}_{k:04d}.nii.gz",
        "shape": None, "axcodes": ("R", "A", "S"), "reorienta": True,
        "out": f"{HUCA}/seg", "work": f"{HUCA}/seg_work/nativo",
        "qc": f"{HUCA}/results/qc/qc_seg_nativo.csv", "logs": f"{HUCA}/logs/seg_nativo",
    },
    "sri24": {
        "canal": lambda pid, k: f"{HUCA}/derivatives/sri24_input/{pid}/{pid}_{k:04d}.nii.gz",
        "shape": (240, 240, 155), "axcodes": ("L", "P", "S"), "reorienta": False,
        "out": f"{HUCA}/seg_sri24", "work": f"{HUCA}/seg_work/sri24",
        "qc": f"{HUCA}/results/qc/qc_seg_sri24.csv", "logs": f"{HUCA}/logs/seg_sri24",
    },
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, choices=list(ESPACIOS))
    ap.add_argument("--timeout", type=int, default=7200, help="s por paciente (CPU)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    sn.ROOT = GTR_DATA
    sn.ESP = ESPACIOS[a.space]; sn.OUT = sn.ESP["out"]
    sn.COHORTE_CSV = f"{HUCA}/tables/cohort_final.csv"
    os.makedirs(sn.OUT, exist_ok=True)

    g = dict(json.load(open(f"{GTR_DATA}/bakeoff/ganador.json")))
    g["dsc_ET_A"] = g.get("ranking", {}).get("nnunet", g["dsc_ET_A"])
    g["ganador"] = "nnunet"
    g["motivo"] = "override de produccion: nnunet por trazabilidad de pesos (HUCA, = UPENN)"
    folds = "0 1 2 3 4"

    COH = sn.cohorte()
    assert len(COH) == 7 and all(p.startswith("HUCA-") for p in COH), COH
    ids = COH if a.force else [p for p in COH if not sn.sentinela_valida(p, g)]
    sn.log(f"HUCA espacio={a.space} device={os.environ.get('NNUNET_DEVICE', 'cuda')} "
           f"hilos={os.environ.get('NNUNET_CPU_THREADS', '-')} a procesar={len(ids)}/{len(COH)}")
    malos = [(p, e) for p in ids for e in [sn.assert_entrada(p)] if e]
    for p, e in malos:
        sn.log(f"  ABORTA ITEM {p}: {e}")
    ids = [p for p in ids if p not in {x[0] for x in malos}]
    t0 = time.time()
    if ids:
        sn.corre_nnunet(ids, folds, a.timeout, g)
    dt = time.time() - t0
    sn.log(f"{len(ids)} pacientes en {dt:.0f}s ({dt / max(1, len(ids)):.0f}s/pac)")
    os.makedirs(sn.ESP["logs"], exist_ok=True)
    with open(f"{sn.ESP['logs']}/tiempos.jsonl", "a") as fh:
        fh.write(json.dumps({"ts": time.strftime("%F %T"), "space": a.space, "n": len(ids),
                             "segundos": round(dt, 1), "device": os.environ.get("NNUNET_DEVICE", "cuda"),
                             "hilos": os.environ.get("NNUNET_CPU_THREADS")}) + "\n")
    sn.qc(COH)
    sn.cierra_etapa(COH, g)
    if malos or not os.path.exists(f"{sn.ESP['logs']}/DONE"):
        sys.exit(1)

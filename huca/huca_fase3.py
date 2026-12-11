#!/usr/bin/env python3
import hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
G = Path(os.environ["GTR_DATA"]).resolve()
H, OUT, VE = G / "huca", G / "huca/fase3", G / "validacion_externa"
PRED = OUT / "pred"
NPZ_UP = G / "vuelco/fusion/tabular_crudas_atlas_vuelco.npz"
NPZ_HU = OUT / "tabular_crudas_atlas_huca.npz"
MODS = ("t1ce", "flair", "ambas")
TAB = ["baseline", "anat_en_atlas", "anat_atlas", "anat_tabpfn_atlas"] + \
      [f"radiomica_{m}_{s}" for m in ("en", "xgb", "tabpfn") for s in MODS]
IMG = [f"{p}{f}_{m}" for p in ("", "fusion_") for f in ("cnn", "vit") for m in MODS]
IDS = [l.strip() for l in open(H / "cohort_ids.txt") if l.strip()]
assert len(IDS) == 7


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_ok(d):
    return subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=d).returncode == 0


def oof_de(d, n): return pd.read_csv(d / f"oof_{n}_sri24.csv").set_index("paciente_id")


def guarda(n, p):
    s = pd.Series(p, index=IDS) if not isinstance(p, pd.Series) else p.loc[IDS]
    assert np.isfinite(s).all() and s.between(0, 1).all()
    PRED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ID": IDS, "p_no_gtr": s.to_numpy()}).to_csv(PRED / f"{n}.csv", index=False)


def cierra(sub, ver):
    (OUT / f"verif_{sub}.json").write_text(json.dumps(ver, indent=1) + "\n")
    malos = [k for k, v in ver.items() if not v["ok"]]
    print(f"[{sub}] {len(ver) - len(malos)}/{len(ver)} OK {malos or ''}")
    sys.exit(1 if malos else 0)


def tablas_upenn(hp):
    coh = pd.read_csv(G / "hucalike/tables/cohort_final.csv")[["ID", "Age_at_scan_years", "Gender"]]
    con = lambda t: pd.read_csv(G / t).merge(coh, on="ID", validate="one_to_one")
    if hp["tipo"] == "rad":
        r = pd.read_parquet(G / "features7/radiomica_sri24_444.parquet")
        return con(hp["tabla_clinica"]).merge(r, on="ID", validate="one_to_one")
    return con(hp.get("tabla") or f"features6/out/anat_{hp['anat']}.csv")


def tabla_huca(hp):
    coh = pd.read_csv(H / "tables/cohort_final.csv")[["ID", "Age_at_scan_years", "Gender"]]
    if hp["combo"].startswith("anat"):
        return pd.read_csv(H / "features/anat_nnunet_sri24_atlas.csv").merge(coh, on="ID", validate="one_to_one")
    t = pd.read_csv(H / "features/clinicas_nnunet_huca.csv").merge(coh, on="ID", validate="one_to_one")
    if hp["tipo"] == "rad":
        t = t.merge(pd.read_parquet(H / "features/radiomica_sri24_huca.parquet"), on="ID", validate="one_to_one")
    return t


def tabular():
    import importlib.util, joblib
    ver, sens = {}, []
    for n in TAB:
        d = VE / n
        hp = json.loads((d / "hiperparametros.json").read_text())
        spec = importlib.util.spec_from_file_location("vuelco_pipeline", d / "vuelco_pipeline.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        sys.modules["vuelco_pipeline"] = m
        pipe = joblib.load(d / "modelo.joblib")
        o = oof_de(d, n)
        p = pipe.predict_proba(tablas_upenn(hp).set_index("ID").loc[o.index].reset_index())
        dm = float(np.abs(p - o["y_prob"].to_numpy()).max())
        v = {"sha256_modelo": sha(d / "modelo.joblib"), "sha_ok": sha_ok(d), "n_test": len(o), "dmax_oof": dm}
        v["ok"] = bool(v["sha_ok"] and len(o) == 86 and dm < 1e-6)
        if v["ok"]:
            t = tabla_huca(hp).set_index("ID").loc[IDS].reset_index()
            guarda(n, pipe.predict_proba(t))
            # sensibilidad: HUCA-024 es el único hombre y el único no-GTR
            s = t.copy(); s.loc[s["ID"] == "HUCA-024", "Gender"] = "F"
            q = pd.Series(pipe.predict_proba(s), index=IDS)
            sens.append({"modelo": n, "p024_F": q["HUCA-024"], "rango024_F": int((q > q["HUCA-024"]).sum() + 1)})
        ver[n] = v; print(n, v, flush=True)
    pd.DataFrame(sens).to_csv(OUT / "sensibilidad_sexo_024.csv", index=False)
    cierra("tabular", ver)


# npz de fusión
def fusion():
    sys.path.insert(0, str(REPO / "modelado9"))
    import joblib
    import vuelco_fusion_tabular as V
    BT, vb = V.BT, V.vb
    D = BT.carga_anat(BT.COMBOS["anat_en_atlas"], G)
    part = vb.cargar_particion(vb.INTERNA, G / "cv_splits_5fold_444.json")
    pos = {c: i for i, c in enumerate(D["ids"])}
    tr = part["train_val"]; assert len(tr) == 350
    med, mu, sd = V.ajusta(D["X"][[pos[c] for c in tr]])
    up = np.load(NPZ_UP, allow_pickle=True)
    fila = {(str(a), int(f)): i for i, (a, f) in enumerate(zip(up["paciente_id"], up["fold"]))}
    todos = tr + part["test"]
    ref = up["emb"][[fila[(c, V.FOLD_REENTRENO)] for c in todos]]
    rec = V.aplica(D["X"][[pos[c] for c in todos]], med, mu, sd)
    assert np.array_equal(rec, ref), "el scaler no reproduce el npz de UPENN bit a bit"
    cols = [str(c) for c in D["cols"]]
    assert cols == [str(c) for c in up["columnas"]] and len(cols) == 111
    sys.path.insert(0, str(VE / "anat_en_atlas"))
    pipe = joblib.load(VE / "anat_en_atlas/modelo.joblib")
    assert pipe.columnas_modelo == cols
    hp = json.loads((VE / "anat_en_atlas/hiperparametros.json").read_text())
    Xu = pipe._crudo_b3m3(tablas_upenn(hp).set_index("ID").loc[todos].reset_index())
    assert np.array_equal(V.aplica(Xu, med, mu, sd), ref), "el camino crudo de HUCA no da el npz en UPENN"
    Xh = pipe._crudo_b3m3(tabla_huca(hp).set_index("ID").loc[IDS].reset_index())
    xc = pd.read_csv(H / "features/X_crudo_atlas_111.csv").set_index("ID").loc[IDS]
    assert list(xc.columns) == cols and np.allclose(Xh, xc.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)
    eh = V.aplica(Xh, med, mu, sd); assert eh.shape == (7, 111) and np.isfinite(eh).all()
    OUT.mkdir(parents=True, exist_ok=True)
    sc = VE / "scaler_fusion_atlas"; sc.mkdir(exist_ok=True)
    fs = sc / "scaler_fusion_atlas_clave3.npz"
    np.savez(fs, mediana=med, media=mu, sd=sd, columnas=np.array(cols))
    (sc / "scaler_fusion_atlas_clave3.json").write_text(json.dumps({
        "sha256": sha(fs), "ajustado_en": "train+val de fold_0 (clave 3)", "n_train": 350, "columnas": cols,
        "npz_upenn": NPZ_UP.name, "npz_upenn_sha256": sha(NPZ_UP), "reproduce_npz_bit_a_bit": True,
        "filas_comprobadas": len(todos)}, indent=1) + "\n")
    np.savez(NPZ_HU, emb=eh, paciente_id=np.array(IDS), fold=np.full(7, V.FOLD_REENTRENO, np.int64),
             rol=np.array(["test"] * 7), columnas=np.array(cols))
    z = np.abs(eh)
    NPZ_HU.with_suffix(".json").write_text(json.dumps({
        "sha256": sha(NPZ_HU), "anatomia": "atlas", "dim": 111, "ids": IDS, "clave": 3, "rol": "test",
        "scaler_sha256": sha(fs), "z_max_abs_por_paciente": dict(zip(IDS, z.max(1).round(2).tolist())),
        "n_columnas_z_mayor_4": dict(zip(IDS, (z > 4).sum(1).tolist())),
        "nan_imputados": int(np.isnan(Xh).sum())}, indent=1) + "\n")
    print((NPZ_HU.with_suffix(".json")).read_text())


# CNN / ViT
def img():
    os.environ["GATE_SPACE"] = "sri24"
    R = REPO / "01_custom_models"; sys.path[:0] = [str(R / "scripts"), str(R)]
    import torch
    import bohb_img as B
    from torch.utils.data import DataLoader
    from src.models.fusion import FusionCNN, FusionViT
    dev = B.get_device()
    part = B.vb.cargar_particion(B.INTERNA, G / "cv_splits_5fold_444.json")
    df_up = B.G.load_cohort()[0]
    df_hu = pd.read_csv(H / "tables/sri24_manifest.csv")
    assert sorted(df_hu["ID"]) == sorted(IDS) and (df_hu["cls_ready"] == 1).all()
    emb_up = B.G._carga_fusion(NPZ_UP, False)["emb"]; emb_hu = B.G._carga_fusion(NPZ_HU, False)["emb"]
    ver = {}
    for n in IMG:
        d = VE / n; h = json.loads((d / "hiperparametros.json").read_text()); fus = h["fusion"] is not None
        mod, _ = B.build_model(h["arquitectura"], in_channels=h["in_channels"], use_coords=False,
                               model_cfg=h["model_cfg"], device=torch.device("cpu"))
        if fus:
            assert h["fusion"]["npz_sha256"] == sha(NPZ_UP)
            mod = (FusionCNN if "cnn" in n else FusionViT)(mod, 111, norm_entrada=False)
        mod.load_state_dict(torch.load(d / "modelo.pth", map_location="cpu", weights_only=True))
        mod = mod.to(dev).eval()

        def predice(df, col, emb):
            ld = B.G._loader(df.copy(), col, list(h["canales"]), "val", False, 1, num_workers=4, aug_policy=B.AUG)
            ids = ld.dataset.df["ID"].tolist()
            if fus:
                ld = DataLoader(B.ConTabular(ld.dataset, emb, 3, "test"), batch_size=1, shuffle=False, num_workers=4)
            ev = B.evaluate(mod, ld, dev, fus, desc=n)
            return 1.0 - pd.Series(np.asarray(ev["probs"], float), index=ids)   # P(GTR) -> P(no-GTR)

        o = oof_de(d, n); assert set(o["evento"]) == {"no_gtr"}
        p = predice(df_up[df_up["ID"].isin(part["test"])], "gtr_label", emb_up).loc[o.index]
        v = {"sha256_modelo": sha(d / "modelo.pth"), "sha_ok": sha_ok(d), "n_test": len(o),
             "dmax_oof": float((p - o["y_prob"]).abs().max()),
             "dmax_sin_voltear": float(((1 - p) - o["y_prob"]).abs().max()), "colapso": (d / "COLAPSO").exists()}
        v["ok"] = bool(v["sha_ok"] and len(o) == 86 and v["dmax_oof"] < 1e-4)
        if v["ok"]:
            guarda(n, predice(df_hu, "gtr_binary", emb_hu))
        ver[n] = v; print(n, v, flush=True)
    cierra("img", ver)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"tabular": tabular, "fusion": fusion, "img": img}[sys.argv[1]]()

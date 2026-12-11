"""embedding tabular de TabPFN por (paciente, fold) para la fusión"""
from pathlib import Path

import numpy as np

SEMILLA_BARAJADO = 42


class EmbTabular:
    def __init__(self, npz_path, barajado=False, semilla=SEMILLA_BARAJADO):
        self.path = Path(npz_path)
        d = np.load(self.path, allow_pickle=True)
        self.emb = d["emb"].astype(np.float32)
        pid = [str(p) for p in d["paciente_id"]]
        fold = [int(f) for f in d["fold"]]
        rol = [str(r) for r in d["rol"]]
        self.dim = int(self.emb.shape[1])
        self.barajado = bool(barajado)
        self._fila = {(p, f): i for i, (p, f) in enumerate(zip(pid, fold))}
        self._rol = {(p, f): r for p, f, r in zip(pid, fold, rol)}
        if len(self._fila) != len(pid):
            raise ValueError(f"{self.path.name}: (paciente, fold) duplicados")
        if not np.isfinite(self.emb).all():
            raise ValueError(f"{self.path.name}: el embedding tiene NaN/inf")
        self._origen = {}
        if self.barajado:
            rng = np.random.default_rng(semilla)
            for f in sorted(set(fold)):
                for r in ("train", "val", "test"):
                    claves = sorted(k for k in self._fila if k[1] == f and self._rol[k] == r)
                    filas = [self._fila[k] for k in claves]
                    perm = rng.permutation(len(filas))
                    for k, j in zip(claves, perm):
                        self._origen[k] = filas[j]
        else:
            self._origen = dict(self._fila)

    def vector(self, paciente, fold, rol=None):
        k = (str(paciente), int(fold))
        if k not in self._fila:
            raise KeyError(f"sin embedding para {k} en {self.path.name}")
        if rol is not None and self._rol[k] != rol:
            raise ValueError(f"{k}: se pide como {rol!r} pero en el embedding es "
                             f"{self._rol[k]!r} (¿splits distintos de cv_splits_5fold_444?)")
        return self.emb[self._origen[k]]

    def fraccion_fija(self, fold):
        """Fracción de pacientes del fold que conservan SU vector (≈1/n con barajado)."""
        ks = [k for k in self._fila if k[1] == int(fold)]
        return float(np.mean([self._origen[k] == self._fila[k] for k in ks]))

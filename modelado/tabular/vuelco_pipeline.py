import numpy as np
import pandas as pd

VERSION = 2


class PipelineTabular:
    def __init__(self, combo, tipo, modelo, columnas_entrada, columnas_modelo,
                 estimador, imputacion, lados=None, anat_cols=None, seleccion=None,
                 sexo=False, rad_cols=None):
        self.version = VERSION
        self.combo, self.tipo, self.modelo = combo, tipo, modelo
        self.columnas_entrada = list(columnas_entrada)   # lo que hay que darle
        self.columnas_modelo = list(columnas_modelo)   # lo que ve el estimador, en orden
        self.estimador = estimador
        self.imputacion = np.asarray(imputacion, float)   # mediana del train, por columna
        self.lados = lados   # categorías dummy (drop_first)
        self.anat_cols = anat_cols or []
        self.seleccion = seleccion   # rad: índices sobre rad_cols
        self.sexo = sexo   # v2: columna sexo_M tras los lados
        self.rad_cols = rad_cols   # v2 rad: radiómica cruda (sin b3)

    def _crudo_b3m3(self, df):
        v = df["vol_WT_ml"].to_numpy(float)
        partes = [v, np.log(v + 1.0), np.cbrt(v), df["Age_at_scan_years"].to_numpy(float)]
        lado = df["tumor_side"].astype(object)
        partes += [(lado == c).to_numpy(float) for c in self.lados]
        if getattr(self, "sexo", False):
            g = df["Gender"].astype(object).map(
                lambda v: str(v).strip().upper() if isinstance(v, str) else v)
            partes.append(np.where(g == "M", 1.0, np.where(g == "F", 0.0, np.nan)))
        X = np.stack(partes, 1)
        if self.anat_cols:
            X = np.hstack([X, df[self.anat_cols].to_numpy(float)])
        return X

    def transforma(self, df):
        faltan = [c for c in self.columnas_entrada if c not in df.columns]
        if faltan:
            raise KeyError(f"faltan {len(faltan)} columnas de entrada, p. ej. {faltan[:5]}")
        if self.tipo in ("b3", "m3"):
            X = self._crudo_b3m3(df)
        elif getattr(self, "rad_cols", None) is not None:   # v2: b3 + radiómica
            X = np.hstack([self._crudo_b3m3(df),
                           df[self.rad_cols].to_numpy(np.float64)[:, self.seleccion]])
        else:   # v1: solo radiómica
            X = df[self.columnas_entrada].to_numpy(np.float64)[:, self.seleccion]
        X = np.where(np.isnan(X), self.imputacion, X)
        assert X.shape[1] == len(self.columnas_modelo)
        return X

    def predict_proba(self, df):
        return self.estimador.predict_proba(self.transforma(df))[:, 1]

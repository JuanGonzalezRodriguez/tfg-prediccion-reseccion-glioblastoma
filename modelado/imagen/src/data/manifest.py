"""Carga y validación del manifest del dataset -> df_validos."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# Constantes de columnas (defaults del proyecto)
ID_COLUMN = "ID"
TARGET_COLUMN = "GTR_over90percent"
REQUIRED_PATH_COLUMNS = [
    "t1_path",
    "t1ce_path",
    "t2_path",
    "flair_path",
    "adc_path",
    "mask_path",
]
LABEL_MAP = {"Y": 1, "N": 0}
VALID_LABELS = list(LABEL_MAP.keys())


def load_valid_manifest(
    manifest_path: str | Path,
    target_column: str = TARGET_COLUMN,
    id_column: str = ID_COLUMN,
    required_path_columns: list[str] | None = None,
    logger=None,
) -> pd.DataFrame:
    """Carga el manifest, filtra filas con etiqueta válida (Y/N) y se queda solo"""
    if required_path_columns is None:
        required_path_columns = REQUIRED_PATH_COLUMNS

    def _log(msg: str) -> None:
        (logger.info if logger else print)(msg)

    # 1. Cargar el manifest
    df = pd.read_csv(manifest_path)

    # 2. Filtrar filas con etiqueta válida
    df = df[df[target_column].isin(VALID_LABELS)].copy()

    # 3. Descartar filas con rutas vacías/NaN
    for col in required_path_columns:
        df = df[df[col].notna() & (df[col].astype(str).str.len() > 0)]

    # 4. Verificar que TODAS las rutas existan en disco
    def all_files_exist(row) -> bool:
        return all(os.path.exists(row[col]) for col in required_path_columns)

    df_validos = df[df.apply(all_files_exist, axis=1)].copy()

    # 5. Comprobaciones de seguridad
    if df_validos.empty:
        raise ValueError(
            "No se encontraron pacientes válidos. Revisa las rutas del manifest."
        )
    if df_validos[target_column].nunique() < 2:
        raise ValueError(
            f"'{target_column}' no tiene suficientes clases para estratificar."
        )

    _log(f"Total pacientes en manifest (con etiqueta válida): {len(df)}")
    _log(f"Pacientes válidos con rutas existentes: {len(df_validos)}")
    _log("-" * 30)

    return df_validos
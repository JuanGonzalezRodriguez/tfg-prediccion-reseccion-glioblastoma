"""Creación y carga de splits 5-fold estratificados (StratifiedKFold)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.manifest import ID_COLUMN, TARGET_COLUMN, LABEL_MAP


def create_folds(
    df_validos: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    id_column: str = ID_COLUMN,
    n_splits: int = 5,
    val_size: float = 0.2,
    seed: int = 123,
    label_map: dict | None = None,
    save_path: str | Path | None = None,
    logger=None,
) -> dict:
    """Genera un diccionario de folds {fold_i: {train: [...], val: [...], test: [...]}}"""
    if label_map is None:
        label_map = LABEL_MAP

    def _log(msg: str) -> None:
        (logger.info if logger else print)(msg)

    y = df_validos[target_column].map(label_map).astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    folds_data: dict = {}
    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(df_validos, y)):
        train_val_df = df_validos.iloc[train_val_idx]
        test_df = df_validos.iloc[test_idx]

        y_train_val = train_val_df[target_column].map(label_map).astype(int)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size,
            stratify=y_train_val,
            random_state=seed,
        )

        folds_data[f"fold_{fold_idx}"] = {
            "train": train_df[id_column].tolist(),
            "val": val_df[id_column].tolist(),
            "test": test_df[id_column].tolist(),
        }

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(folds_data, f, indent=2)
        _log(f"Guardados {len(folds_data)} folds en {save_path}")

    return folds_data


def load_folds(json_path: str | Path, logger=None) -> dict:
    """Carga los splits predefinidos desde un JSON."""
    json_path = Path(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        folds_data = json.load(f)
    if isinstance(folds_data, dict) and "folds" in folds_data:
        folds_data = folds_data["folds"]
    (logger.info if logger else print)(
        f"Cargados {len(folds_data)} folds desde {json_path}"
    )
    return folds_data


def build_fold_dataframes(
    df_validos: pd.DataFrame,
    fold_splits: dict,
    id_column: str = ID_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A partir de un fold ({'train': [...], 'val': [...], 'test': [...]}) construye"""
    train_df = df_validos[df_validos[id_column].isin(fold_splits["train"])].copy()
    val_df = df_validos[df_validos[id_column].isin(fold_splits["val"])].copy()
    test_df = df_validos[df_validos[id_column].isin(fold_splits["test"])].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    return train_df, val_df, test_df
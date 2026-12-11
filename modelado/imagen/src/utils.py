"""Utilidades compartidas por todo el proyecto:"""

from __future__ import annotations

import json
import random
import logging
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Fija las semillas de random, numpy y torch para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Devuelve cuda si hay GPU disponible, si no cpu."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str | Path) -> Path:
    """Crea el directorio (y padres) si no existe y devuelve un Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logger(
    name: str = "gtr",
    log_dir: str | Path = "outputs",
    log_file: str = "train.log",
    level: int = logging.INFO,
) -> logging.Logger:
    """Crea un logger que escribe a la vez en consola y en <log_dir>/<log_file>."""
    log_dir = ensure_dir(log_dir)
    log_path = log_dir / log_file

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Evita handlers duplicados si la función se llama más de una vez
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger


def _json_default(obj):
    """Permite serializar tipos numpy comunes (matrices de confusión, floats, etc.)."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Tipo no serializable a JSON: {type(obj)}")


def save_json(data: dict, path: str | Path) -> None:
    """Guarda un diccionario como JSON legible, tolerando tipos numpy."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)
"""Funciones puras de preprocesamiento y aumentos sobre volúmenes 3D."""

from __future__ import annotations

import os

import numpy as np
import nibabel as nib

from src.data.manifest import ID_COLUMN


def z_normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Z-normalization de un volumen MRI 3D, ignorando el fondo (vóxeles <= 0)"""
    brain_mask = volume > 0
    if not brain_mask.any():
        return volume

    brain_pixels = volume[brain_mask]
    mean = np.mean(brain_pixels)
    std = np.std(brain_pixels)

    normalized_volume = np.zeros_like(volume, dtype=np.float32)
    normalized_volume[brain_mask] = (volume[brain_mask] - mean) / (std + 1e-8)
    return normalized_volume


def add_gaussian_noise(
    volume: np.ndarray, prob: float = 0.2, mean: float = 0.0, std: float = 0.1
) -> np.ndarray:
    """Añade ruido gaussiano al volumen con probabilidad 'prob' (solo en train)."""
    if np.random.rand() < prob:
        noise = np.random.normal(loc=mean, scale=std, size=volume.shape)
        noisy_volume = volume + noise
        return noisy_volume.astype(volume.dtype)
    return volume


def apply_spatial_augmentations(volume_stacked: np.ndarray, prob: float = 0.5) -> np.ndarray:
    """Aumentos espaciales anatómicamente coherentes. Forma esperada: (C, Z, Y, X)."""
    aug_vol = volume_stacked.copy()

    if np.random.rand() < prob:   # volteo izquierda-derecha (eje X)
        aug_vol = np.flip(aug_vol, axis=3)

    if np.random.rand() < prob:   # rotación en plano axial
        k = np.random.randint(1, 4)
        aug_vol = np.rot90(aug_vol, k=k, axes=(2, 3))

    if np.random.rand() < prob:   # traslación aleatoria
        shift_z = np.random.randint(-5, 6)
        shift_y = np.random.randint(-5, 6)
        shift_x = np.random.randint(-5, 6)
        aug_vol = np.roll(aug_vol, shift=(shift_z, shift_y, shift_x), axis=(1, 2, 3))

    return aug_vol.copy()


def apply_spatial_augmentations2(volume_stacked: np.ndarray, prob: float = 0.5) -> np.ndarray:
    """Aumentos espaciales que PRESERVAN LA LATERALIDAD. Forma (C, Z, Y, X)."""
    aug_vol = volume_stacked.copy()

    if np.random.rand() < prob:
        shift_z = np.random.randint(-5, 6)
        shift_y = np.random.randint(-5, 6)
        shift_x = np.random.randint(-5, 6)
        aug_vol = np.roll(aug_vol, shift=(shift_z, shift_y, shift_x), axis=(1, 2, 3))

    return aug_vol.copy()


def filter_tumor_mask(mask_data: np.ndarray, region: str = "enhancing_tumor") -> np.ndarray:
    """Aísla una sub-región de la máscara. Si la máscara ya es binaria, la devuelve"""
    if np.nanmax(mask_data) <= 1 and np.nanmin(mask_data) >= 0:
        return (mask_data > 0).astype(int)

    regions = {
        "enhancing_tumor": [4],
        "tumor_core": [1, 4],
        "edema": [2],
        "whole_tumor": [1, 2, 4],
    }
    if region not in regions:
        raise ValueError(f"Región '{region}' no reconocida.")

    return np.isin(mask_data, regions[region]).astype(int)


def extract_centered_patch(volume: np.ndarray, mask: np.ndarray, target_shape):
    """Recorta un parche de tamaño target_shape centrado en el centroide del tumor,"""
    coords = np.argwhere(mask > 0)
    vol_shape = np.array(volume.shape)

    center = vol_shape // 2 if coords.size == 0 else coords.mean(axis=0).astype(int)
    normalized_center = (center / vol_shape).astype(np.float32)

    half_shape = np.array(target_shape) // 2
    start = center - half_shape
    end = start + np.array(target_shape)

    start_safe = np.maximum(start, 0)
    end_safe = np.minimum(end, vol_shape)

    patch = volume[start_safe[0]:end_safe[0],
                   start_safe[1]:end_safe[1],
                   start_safe[2]:end_safe[2]]

    if np.any(start < 0) or np.any(end > vol_shape):
        padded_patch = np.zeros(target_shape, dtype=volume.dtype)
        pad_start = start_safe - start
        pad_end = pad_start + (end_safe - start_safe)
        padded_patch[pad_start[0]:pad_end[0],
                     pad_start[1]:pad_end[1],
                     pad_start[2]:pad_end[2]] = patch
        return padded_patch, normalized_center

    return patch, normalized_center


def extract_centered_patch2(volume: np.ndarray, mask: np.ndarray, target_shape) -> np.ndarray:
    """Calcula y devuelve SOLO el centroide normalizado del tumor (no recorta)."""
    coords = np.argwhere(mask > 0)
    vol_shape = np.array(volume.shape)
    center = vol_shape // 2 if coords.size == 0 else coords.mean(axis=0).astype(int)
    normalized_center = (center / vol_shape).astype(np.float32)
    return normalized_center


def calculate_optimal_target_shape(
    df, mask_col: str = "mask_path", id_col: str = ID_COLUMN,
    percentile: int = 95, logger=None,
):
    """Calcula el tamaño de parche que cubre el 'percentile'% de los tumores,"""
    def _log(msg: str) -> None:
        (logger.info if logger else print)(msg)

    _log(f"Calculando el percentil {percentile} para {len(df)} pacientes...")
    tumor_shapes = []

    for _, row in df.iterrows():
        path = row[mask_col]
        if not os.path.exists(path):
            _log(f"Advertencia: máscara no encontrada para {row[id_col]} en {path}")
            continue

        mask = nib.load(path).get_fdata()
        coords = np.argwhere(mask > 0)
        if coords.size > 0:
            shape = coords.max(axis=0) - coords.min(axis=0) + 1
            tumor_shapes.append(shape)

    if not tumor_shapes:
        raise ValueError("No se encontraron tumores en las máscaras proporcionadas.")

    tumor_shapes = np.array(tumor_shapes)
    optimal_shape = np.percentile(tumor_shapes, percentile, axis=0)
    optimal_shape_even = np.ceil(optimal_shape / 2) * 2
    return tuple(optimal_shape_even.astype(int))
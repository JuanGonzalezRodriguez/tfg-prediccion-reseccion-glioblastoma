"""Dataset de PyTorch para volúmenes multimodales (CNN y ViT)."""

from __future__ import annotations

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset

from src.data.manifest import ID_COLUMN, TARGET_COLUMN
from src.data.preprocessing import (
    z_normalize_volume,
    add_gaussian_noise,
    apply_spatial_augmentations2,
    filter_tumor_mask,
    extract_centered_patch2,
)


class BraTSDataset(Dataset):
    def __init__(
        self,
        df,
        phase: str = "train",
        modalities=("t1ce",),
        target_shape=(128, 128, 128),
        tumor_region: str = "whole_tumor",
        id_column: str = ID_COLUMN,
        target_column: str = TARGET_COLUMN,
        base_dir=None,
        return_mask: bool = False,
        aug_policy: str = "bgv2",
    ):
        self.df = df.reset_index(drop=True)
        self.phase = phase
        self.modalities = list(modalities)
        self.target_shape = target_shape
        self.tumor_region = tumor_region
        self.id_column = id_column
        self.target_column = target_column
        self.base_dir = base_dir
        self.return_mask = bool(return_mask)
        if aug_policy not in ("bgv2", "legacy"):
            raise ValueError(f"aug_policy={aug_policy!r}: 'bgv2' o 'legacy'")
        self.aug_policy = aug_policy
        self._aug = None   # AugFM perezoso (se crea en el worker)

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _parse_label(value) -> int:
        if isinstance(value, str):
            value = value.strip().upper()
            if value in ["Y", "YES", "1", "TRUE", "T"]:
                return 1
            if value in ["N", "NO", "0", "FALSE", "F"]:
                return 0
        return int(value)

    def __getitem__(self, idx):
        row = self.df.loc[idx]
        label = self._parse_label(row[self.target_column])

        # Máscara filtrada para calcular el centroide
        mask_original = nib.load(row["mask_path"]).get_fdata()
        mask_filtered = filter_tumor_mask(mask_original, region=self.tumor_region)

        channels = []
        centroide_paciente = None

        for mod in self.modalities:
            path_col = f"{mod}_path"
            if path_col not in row:
                raise KeyError(f"Columna '{path_col}' no encontrada en el manifest.")

            vol = nib.load(row[path_col]).get_fdata()

            # A. Normalización (Z-Score para estructurales; ADC se deja tal cual)
            if mod.lower() != "adc":
                vol = z_normalize_volume(vol)

            centroide = extract_centered_patch2(vol, mask_filtered, self.target_shape)
            if centroide_paciente is None:
                centroide_paciente = centroide

            # C. Ruido gaussiano (solo en train, política legacy)
            if self.phase == "train" and self.aug_policy == "legacy":
                vol = add_gaussian_noise(vol, prob=0.2, mean=0.0, std=0.1)

            channels.append(vol)

        image_tensor = np.stack(channels, axis=0).astype(np.float32, copy=False)
        mask_out = mask_filtered > 0

        # D. Aumentos (solo en train)
        if self.phase == "train" and self.aug_policy == "legacy":
            image_tensor = apply_spatial_augmentations2(image_tensor, prob=0.5)
        elif self.phase == "train":
            if self._aug is None:
                from src.data.aug_bgv2 import AugFM
                self._aug = AugFM(image_tensor.shape[1:])
            # la máscara (si se devuelve) recibe la MISMA transformación espacial
            image_tensor, m = self._aug(image_tensor, mask_out if self.return_mask else None)
            if m is not None:
                mask_out = m > 0

        salida = (
            torch.tensor(image_tensor, dtype=torch.float32),
            torch.tensor(centroide_paciente, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )
        if self.return_mask:
            salida = salida + (torch.tensor(mask_out, dtype=torch.uint8),)
        return salida
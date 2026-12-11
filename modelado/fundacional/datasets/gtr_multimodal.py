import json
from pathlib import Path

import numpy as np

import torch
from torch.utils.data import Dataset

from ._mask_mixin import MascaraMixin
from .base_datamodule import BaseDataModule
from .blosc2io import Blosc2IO


class GTRMultimodalData(MascaraMixin, Dataset):
    """UPENN-GBM GTR>90% — AGNÓSTICO al número de canales, formato nnU-Net (.b2nd)."""

    def __init__(self, root, split, fold, transform=None, usar_mascara=True, channels=None):
        super().__init__()
        self.channels = None if channels is None else [int(c) for c in channels]
        self.img_dir = Path(root) / "nnUNetResEncUNetLPlans_3d_fullres"
        label_file = Path(root) / "labelsTr.json"
        split_file = Path(root) / "splits_final.json"

        with open(split_file) as f:
            self.img_files = json.load(f)[fold]["train" if split == "train" else "val"]

        with open(label_file) as f:
            labels = json.load(f)
        self.labels = [labels[i][1] for i in self.img_files]

        self.transform = transform
        self._init_mascaras(root, usar_mascara)

    def __getitem__(self, idx):
        # img[...] materializa TODOS los canales del .b2nd: (N, 160, 160, 160).
        img, _ = Blosc2IO.load(self.img_dir / (self.img_files[idx] + ".b2nd"), mode="r")
        if self.channels is not None:
            img = np.asarray(img[...])[self.channels]

        return self._aplica(img, self.img_files[idx]), self.labels[idx]

    def __len__(self):
        return len(self.img_files)


class GTRMultimodalDataModule(BaseDataModule):
    def __init__(self, channels=None, **params):
        # `channels` llega de data.module.channels del config (null = todos).
        super(GTRMultimodalDataModule, self).__init__(**params)
        self.channels = channels

    def setup(self, stage: str):
        self.train_dataset = GTRMultimodalData(
            self.data_path,
            split="train",
            transform=self.train_transforms,
            fold=self.fold,
            channels=self.channels,
        )
        self.val_dataset = GTRMultimodalData(
            self.data_path,
            split="val",
            transform=self.test_transforms,
            fold=self.fold,
            channels=self.channels,
        )

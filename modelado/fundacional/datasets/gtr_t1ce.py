import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ._mask_mixin import MascaraMixin
from .base_datamodule import BaseDataModule
from .blosc2io import Blosc2IO


class GTRT1ceData(MascaraMixin, Dataset):
    def __init__(self, root, split, fold, transform=None, usar_mascara=True):
        super().__init__()
        """
        UPENN-GBM GTR>90% — t1ce mono-canal, formato nnU-Net (.b2nd).
        Calcado del patrón `abide` (datasets/abide.py).
        """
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

        img, _ = Blosc2IO.load(self.img_dir / (self.img_files[idx] + ".b2nd"), mode="r")

        return self._aplica(img, self.img_files[idx]), self.labels[idx]

    def __len__(self):
        return len(self.img_files)


class GTRT1ceDataModule(BaseDataModule):
    def __init__(self, **params):
        super(GTRT1ceDataModule, self).__init__(**params)

    def setup(self, stage: str):

        self.train_dataset = GTRT1ceData(
            self.data_path,
            split="train",
            transform=self.train_transforms,
            fold=self.fold,
        )
        self.val_dataset = GTRT1ceData(
            self.data_path,
            split="val",
            transform=self.test_transforms,
            fold=self.fold,
        )

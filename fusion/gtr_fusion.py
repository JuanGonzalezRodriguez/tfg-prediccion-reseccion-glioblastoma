import torch

from ._emb_tabular import EmbTabular
from .gtr_multimodal import GTRMultimodalData, GTRMultimodalDataModule


def canal_embedding(vec, forma_espacial):
    c = torch.zeros((1, *forma_espacial), dtype=torch.float32)
    v = torch.as_tensor(vec, dtype=torch.float32)
    if v.numel() > c.numel():
        raise ValueError(f"embedding de {v.numel()} > {c.numel()} vóxeles del canal")
    c.view(-1)[: v.numel()] = v
    return c


class GTRFusionData(GTRMultimodalData):
    def __init__(self, root, split, fold, transform=None, usar_mascara=True, channels=None,
                 emb=None, fusion_fold=None):
        super().__init__(root, split, fold, transform=transform,
                         usar_mascara=usar_mascara, channels=channels)
        if emb is None:
            raise ValueError("GTRFusionData sin embedding: usa GTRMultimodalData")
        self.emb = emb
        self.fold_k = int(fold) if fusion_fold is None else int(fusion_fold)
        self.rol = "train" if split == "train" else "val"

    def __getitem__(self, idx):
        x, y = super().__getitem__(idx)
        v = self.emb.vector(self.img_files[idx], self.fold_k, self.rol)
        return torch.cat([x, canal_embedding(v, x.shape[1:]).to(x.dtype)], dim=0), y


class GTRFusionDataModule(GTRMultimodalDataModule):
    def __init__(self, fusion_emb=None, fusion_barajado=False, fusion_fold=None, **params):
        super().__init__(**params)
        if not fusion_emb:
            raise ValueError("data.module.fusion_emb no definido (ruta al .npz tabular)")
        self.emb = EmbTabular(fusion_emb, barajado=bool(fusion_barajado))
        self.fusion_fold = None if fusion_fold is None else int(fusion_fold)
        clave = self.fold if self.fusion_fold is None else self.fusion_fold
        print(f"[gtr_fusion] tabular {fusion_emb} dim={self.emb.dim} "
              f"barajado={self.emb.barajado} (clave de fold {clave}: "
              f"{self.emb.fraccion_fija(clave):.3f} conservan su vector)", flush=True)

    def setup(self, stage: str):
        kw = dict(fold=self.fold, channels=self.channels, emb=self.emb,
                  fusion_fold=self.fusion_fold)
        self.train_dataset = GTRFusionData(self.data_path, split="train",
                                           transform=self.train_transforms, **kw)
        self.val_dataset = GTRFusionData(self.data_path, split="val",
                                         transform=self.test_transforms, **kw)

"""carga de la máscara de tumor para `masked_avg` (Bloque 8, 3B)."""
from pathlib import Path

import numpy as np
import torch

MASK_SUBDIR = "masks160"


class MascaraMixin:
    """Requiere que el Dataset defina self.img_dir y self.img_files."""

    def _init_mascaras(self, root, usar_mascara=True):
        self.usar_mascara = usar_mascara
        self.mask_dir = Path(root) / MASK_SUBDIR
        if not usar_mascara:
            return
        if not self.mask_dir.is_dir():
            raise FileNotFoundError(
                f"no existe {self.mask_dir}. masked_avg necesita las mascaras "
                f"precomputadas: preprocessing/make_mask160.py --cohort <cohort_final.csv> "
                f"--out {self.mask_dir}")
        faltan = [i for i in self.img_files if not (self.mask_dir / f"{i}.npz").exists()]
        if faltan:
            raise FileNotFoundError(
                f"faltan {len(faltan)} mascaras en {self.mask_dir} (p.ej. {faltan[:3]}). "
                f"Sin mascara, masked_avg degeneraria a avg EN SILENCIO.")

    def _carga_mascara(self, cid, shape_espacial):
        d = np.load(self.mask_dir / f"{cid}.npz")
        m = np.unpackbits(d["m"])[: int(np.prod(d["shape"]))].reshape(tuple(d["shape"]))
        if tuple(m.shape) != tuple(shape_espacial):
            raise ValueError(f"{cid}: mascara {m.shape} != imagen {tuple(shape_espacial)}")
        return torch.from_numpy(m.astype(np.float32))[None]   # (1, D, H, W)

    def _aplica(self, img, cid):
        """Devuelve el tensor (C_imagen [+1 de mascara], D, H, W)."""
        img = torch.from_numpy(np.asarray(img[...]))
        if not self.usar_mascara:
            return self.transform(**{"image": img})["image"] if self.transform else img

        mask = self._carga_mascara(cid, img.shape[1:])
        if self.transform:
            out = self.transform(**{"image": img, "segmentation": mask})
            img, mask = out["image"], out["segmentation"]
        return torch.cat([img, mask.to(img.dtype)], dim=0)

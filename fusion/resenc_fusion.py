"""ResEncoder del FM con FUSIÓN INTERMEDIA tabular."""
import torch
from torch import nn

from models.resenc import (ResEncoder, masked_avg_pool, BaseModel,   # = resenc_maskedavg
                           ClassificationHead)

print("[resenc_fusion] MODULO PROPIO CARGADO — fusión FiLM tabular antes de masked_avg",
      flush=True)


class FiLMTabular(nn.Module):
    """Réplica EXACTA de 01_custom_models/src/models/fusion.py::FiLMTabular."""

    def __init__(self, emb_dim, n_canales, oculta=64, dropout=0.2, norm_entrada=False):
        super().__init__()
        self.n_canales = n_canales
        capas = [nn.LayerNorm(emb_dim)] if norm_entrada else []
        self.mlp = nn.Sequential(
            *capas,
            nn.Linear(emb_dim, oculta), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(oculta, 2 * n_canales))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, fmap, emb):
        gb = self.mlp(emb)
        g, b = gb[:, :self.n_canales], gb[:, self.n_canales:]
        forma = (fmap.shape[0], self.n_canales) + (1,) * (fmap.dim() - 2)
        return (1 + g).view(forma) * fmap + b.view(forma)


class ResEncoderFusion(ResEncoder):
    def __init__(self, **hp):
        super().__init__(**hp)
        if self.pool_mode != "masked_avg":
            raise ValueError("la fusión del Bloque E hereda masked_avg de D")
        self.emb_dim = int(hp["fusion_emb_dim"])
        self.film = FiLMTabular(self.emb_dim, 320,
                                norm_entrada=bool(hp.get("fusion_norm_entrada", True)))

    def forward(self, x):
        n = self.in_ch
        if x.shape[1] != n + 2:
            raise RuntimeError(
                f"fusión: se esperaban {n + 2} canales (imagen {n} + máscara + embedding) "
                f"y llegaron {x.shape[1]}. ¿dataset gtr_fusion montado y elegido?")
        img, mask = x[:, :n], x[:, n:n + 1]
        emb = x[:, n + 1].flatten(1)[:, : self.emb_dim]
        fmap = self.film(self.res_unet.encoder(img), emb)
        out, nfb = masked_avg_pool(fmap, mask)
        self.masked_avg_fallbacks += nfb
        self._assert_no_es_gap(fmap, out)
        return out


class ResEncoder_Classifier(BaseModel):
    def __init__(self, **hypparams):
        super().__init__(**hypparams)
        self.encoder = ResEncoderFusion(**hypparams)
        self.cls_head = ClassificationHead(
            320, hypparams["num_classes"],
            dropout=hypparams["classification_head_dropout"],
            patch_aggregation_method=hypparams["token_aggregation_method"])
        self.fusion_lr = float(hypparams.get("fusion_lr", 1e-3))

    def forward(self, x):
        return self.cls_head(self.encoder(x))

    def configure_optimizers(self):
        """Los de D + un grupo propio para el FiLM con fusion_lr (y su entrada en el"""
        out = super().configure_optimizers()
        if isinstance(out, tuple):
            (opt,), (sch,) = out
        else:
            (opt,), sch = out, None
        film = list(self.encoder.film.parameters())
        ids = {id(p) for p in film}
        for g in opt.param_groups:
            g["params"] = [p for p in g["params"] if id(p) not in ids]
        ratio = 1.0
        if sch is not None and sch.base_lrs and sch.base_lrs[0]:
            ratio = opt.param_groups[0]["lr"] / sch.base_lrs[0]   # warmstart en curso
        opt.add_param_group({"params": film, "lr": self.fusion_lr * ratio,
                             "initial_lr": self.fusion_lr,
                             "weight_decay": opt.param_groups[0].get("weight_decay", 0.0)})
        if sch is not None:
            sch.base_lrs.append(self.fusion_lr)
            if hasattr(sch, "_last_lr"):
                sch._last_lr.append(self.fusion_lr * ratio)
        n = sum(p.numel() for p in film)
        print(f"[resenc_fusion] grupo FiLM: {n} params, lr={self.fusion_lr} "
              f"(resto: lr={self.lr})", flush=True)
        return out

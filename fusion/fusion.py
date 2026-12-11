"""Fusión INTERMEDIA imagen + vector tabular."""
from __future__ import annotations

import torch
import torch.nn as nn


class FiLMTabular(nn.Module):
    """emb (B, E) -> (gamma, beta) (B, C). MLP pequeño, última capa a cero."""

    def __init__(self, emb_dim: int, n_canales: int, oculta: int = 64, dropout: float = 0.2,
                 norm_entrada: bool = False):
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


class FusionCNN(nn.Module):
    """Simple3DCNN de D (mismo pooling, misma fc) + FiLM tabular antes del pooling."""

    def __init__(self, base: nn.Module, emb_dim: int, oculta: int = 64, dropout: float = 0.2,
                 norm_entrada: bool = False):
        super().__init__()
        if getattr(base, "use_coords", False):
            raise ValueError("la CNN base de la fusión va SIN coords (como en D)")
        self.base = base
        n_c = base.fc.in_features
        self.film = FiLMTabular(emb_dim, n_c, oculta, dropout, norm_entrada)
        self.global_pool = base.global_pool   # para el contador de fallback del gate

    def forward(self, x, emb, mask=None):
        f = self.film(self.base.features(x), emb)
        return self.base.fc(self.base.global_pool(f, mask=mask))

    def params_fusion(self):
        return list(self.film.parameters())


class FusionViT(nn.Module):
    """VisionTransformer3D + FiLM tabular sobre el token CLS."""

    def __init__(self, base: nn.Module, emb_dim: int, oculta: int = 64, dropout: float = 0.2,
                 norm_entrada: bool = False):
        super().__init__()
        if getattr(base, "use_coords", False):
            raise ValueError("el ViT base de la fusión va SIN coords")
        self.base = base
        self.film = FiLMTabular(emb_dim, base.norm.normalized_shape[0], oculta, dropout,
                                norm_entrada)

    def forward(self, x, emb, mask=None):
        return self.base.mlp_head(self.film(self.base.cls_features(x), emb))

    def params_fusion(self):
        return list(self.film.parameters())

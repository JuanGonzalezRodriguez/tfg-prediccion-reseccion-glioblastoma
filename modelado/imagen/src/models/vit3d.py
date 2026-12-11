"""Vision Transformer 3D propio (imagen; la rama del centroide es OPCIONAL: use_coords)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding3D(nn.Module):
    """Trocea el volumen en parches 3D no solapados mediante una conv con stride=kernel."""

    def __init__(self, in_channels: int = 2, patch_size: int = 32, embed_dim: int = 256):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)   # (B, embed_dim, Z, Y, X)
        x = x.flatten(2)   # (B, embed_dim, num_parches)
        x = x.transpose(1, 2)   # (B, num_parches, embed_dim)
        return x


class VisionTransformer3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        patch_size: int = 32,
        embed_dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        num_classes: int = 1,
        num_coords: int = 3,
        max_patches: int = 2000,
        use_coords: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.use_coords = bool(use_coords)
        self.patch_embed = PatchEmbedding3D(in_channels, patch_size, embed_dim)

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, max_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        n_coord_feats = 16 if self.use_coords else 0
        if self.use_coords:
            self.coord_fc = nn.Linear(num_coords, n_coord_feats)
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(embed_dim + n_coord_feats, num_classes),
        )

    def cls_features(self, x):
        """Token CLS tras el transformer y el LayerNorm final (B, embed_dim): lo que"""
        B = x.shape[0]
        x = self.patch_embed(x)
        num_patches = x.shape[1]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed[:, : num_patches + 1, :]
        x = self.pos_drop(x)
        x = self.transformer(x)
        return self.norm(x[:, 0])

    def forward(self, x, coords=None):
        B = x.shape[0]

        x = self.patch_embed(x)
        num_patches = x.shape[1]

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed[:, : num_patches + 1, :]
        x = self.pos_drop(x)

        x = self.transformer(x)

        cls_out = self.norm(x[:, 0])
        if not self.use_coords:
            return self.mlp_head(cls_out)
        if coords is None:
            raise ValueError("VisionTransformer3D(use_coords=True) necesita coords")
        c = F.relu(self.coord_fc(coords))
        fused = torch.cat((cls_out, c), dim=1)
        return self.mlp_head(fused)
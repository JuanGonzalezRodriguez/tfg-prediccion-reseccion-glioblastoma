"""CNNs 3D propias: Simple3DCNN e Improved3DCNN (usan imagen + centroide)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialPool(nn.Module):
    """Agregación espacial del mapa de features: (B, C, D, H, W) -> (B, C)."""

    MODOS = ("avg", "max", "gem", "masked_avg")

    def __init__(self, mode: str = "max", p_init: float = 3.0, eps: float = 1e-6):
        super().__init__()
        if mode not in self.MODOS:
            raise ValueError(f"pool_mode '{mode}' no válido; usa uno de {self.MODOS}")
        self.mode = mode
        self.eps = eps
        if mode == "gem":
            self.p = nn.Parameter(torch.tensor(float(p_init)))
        self.n_fallback = 0   # veces que masked_avg tuvo que caer a avg

    def extra_repr(self):
        return f"mode={self.mode}"

    def forward(self, x, mask=None):
        if self.mode == "avg":
            return x.mean(dim=(2, 3, 4))
        if self.mode == "max":
            return x.amax(dim=(2, 3, 4))
        if self.mode == "gem":
            p = self.p.clamp(min=1.0)   # p<1 no es una media generalizada útil
            return x.clamp(min=self.eps).pow(p).mean(dim=(2, 3, 4)).pow(1.0 / p)

        if mask is None:
            raise ValueError("pool_mode='masked_avg' requiere la máscara de tumor "
                             "(el loader debe devolverla: return_mask=True)")
        if mask.dim() == 4:   # (B, D, H, W) -> (B, 1, D, H, W)
            mask = mask.unsqueeze(1)
        m = (F.adaptive_max_pool3d(mask.float(), x.shape[2:]) > 0).to(x.dtype)
        n = m.sum(dim=(2, 3, 4))   # (B, 1)
        vacia = (n.squeeze(1) == 0)
        masked = (x * m).sum(dim=(2, 3, 4)) / n.clamp(min=1.0)   # (B, C)
        if vacia.any():
            self.n_fallback += int(vacia.sum().item())
            masked = torch.where(vacia.unsqueeze(1), x.mean(dim=(2, 3, 4)), masked)
        return masked


class Simple3DCNN(nn.Module):
    """CNN 3D simple. Normalización = GroupNorm (independiente del batch: con"""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, num_coords: int = 3,
                 use_coords: bool = True, pool_mode: str = "max", gem_p: float = 3.0):
        super().__init__()
        self.use_coords = bool(use_coords)
        self.pool_mode = pool_mode   # max (defecto) | gem | avg | masked_avg

        # Bloque 1
        self.conv1 = nn.Conv3d(in_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.GroupNorm(8, 16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bloque 2
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.GroupNorm(8, 32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bloque 3
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.GroupNorm(8, 64)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bloque 4
        self.conv4 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.GroupNorm(8, 128)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.global_pool = SpatialPool(pool_mode, p_init=gem_p)
        # Late fusion: 128 (imagen) + num_coords SOLO si use_coords
        fc_in = 128 + (num_coords if self.use_coords else 0)
        self.fc = nn.Linear(fc_in, num_classes)

    def features(self, x):
        """Mapa de features ANTES de la agregación espacial (para diagnósticos)."""
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        return self.pool4(self.relu4(self.bn4(self.conv4(x))))

    def forward(self, x, coords=None, mask=None):
        x = self.global_pool(self.features(x), mask=mask)
        if self.use_coords:   # rama del centroide (desactivable)
            x = torch.cat((x, coords), dim=1)
        return self.fc(x)


class Improved3DCNN(nn.Module):
    """Como Simple3DCNN pero con un bloque más (mapa 7x7x4 = 196 celdas con"""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, num_coords: int = 3,
                 use_coords: bool = True, pool_mode: str = "max", gem_p: float = 3.0):
        super().__init__()
        self.use_coords = bool(use_coords)
        self.pool_mode = pool_mode

        # Bloque 1 (GroupNorm en lugar de BatchNorm)
        self.conv1 = nn.Conv3d(in_channels, 16, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, 16)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bloque 2
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, 32)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bloque 3
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.norm3 = nn.GroupNorm(8, 64)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bloque 4
        self.conv4 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.norm4 = nn.GroupNorm(8, 128)
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bloque 5 (suaviza el paso de 8x8x8 a 1x1x1)
        self.conv5 = nn.Conv3d(128, 256, kernel_size=3, padding=1)
        self.norm5 = nn.GroupNorm(16, 256)
        self.pool5 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.global_pool = SpatialPool(pool_mode, p_init=gem_p)

        # Rama de coordenadas (solo si use_coords)
        self.coord_fc = nn.Linear(num_coords, 16) if self.use_coords else None

        fc_in = 256 + (16 if self.use_coords else 0)
        self.fc1 = nn.Linear(fc_in, 64)
        self.dropout = nn.Dropout(p=0.4)
        self.fc2 = nn.Linear(64, num_classes)

    def features(self, x):
        """Mapa de features ANTES de la agregación espacial (para diagnósticos)."""
        x = self.pool1(F.relu(self.norm1(self.conv1(x))))
        x = self.pool2(F.relu(self.norm2(self.conv2(x))))
        x = self.pool3(F.relu(self.norm3(self.conv3(x))))
        x = self.pool4(F.relu(self.norm4(self.conv4(x))))
        return self.pool5(F.relu(self.norm5(self.conv5(x))))

    def forward(self, x, coords=None, mask=None):
        x = self.global_pool(self.features(x), mask=mask)
        if self.use_coords:
            x = torch.cat((x, F.relu(self.coord_fc(coords))), dim=1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
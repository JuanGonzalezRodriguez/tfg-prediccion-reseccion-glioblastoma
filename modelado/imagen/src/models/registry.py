"""Registro central de modelos: build_model(name) -> (modelo, uses_coords)."""

from __future__ import annotations

import torch.nn as nn

from src.models.cnn3d import Simple3DCNN, Improved3DCNN
from src.models.vit3d import VisionTransformer3D

# Modelos que reciben (images, coords) en el forward
_COORD_MODELS = {"simple3dcnn", "improved3dcnn", "vit3d"}

# Alias -> nombre canónico
_ALIASES = {
    "simple_cnn": "simple3dcnn",
    "improved_cnn": "improved3dcnn",
    "vit": "vit3d",
    "densenet": "densenet121",
    "seresnet": "seresnet50",
    "swin": "swinunetr",
    "resnet50": "medicalnet_resnet50",
    "medicalnet": "medicalnet_resnet50",
}


def _canonical(name: str) -> str:
    name = name.lower().strip()
    return _ALIASES.get(name, name)


def build_model(
    name: str,
    in_channels: int,
    num_classes: int = 1,
    model_cfg: dict | None = None,
    use_coords: bool | None = None,
    device=None,
    logger=None,
) -> tuple[nn.Module, bool]:
    """Construye un modelo por nombre y devuelve (modelo, uses_coords)."""
    name = _canonical(name)
    cfg = dict(model_cfg or {})
    cfg.pop("use_coords", None)

    coord_default = name in _COORD_MODELS
    coords_on = coord_default if use_coords is None else bool(use_coords)

    if name == "simple3dcnn":
        model = Simple3DCNN(in_channels=in_channels, num_classes=num_classes,
                            use_coords=coords_on, **cfg)
    elif name == "improved3dcnn":
        model = Improved3DCNN(in_channels=in_channels, num_classes=num_classes,
                              use_coords=coords_on, **cfg)
    elif name == "vit3d":
        model = VisionTransformer3D(in_channels=in_channels, num_classes=num_classes,
                                    use_coords=coords_on, **cfg)
    elif name == "densenet121":
        from src.models.monai_models import build_densenet121
        model = build_densenet121(in_channels=in_channels, num_classes=num_classes)
    elif name == "seresnet50":
        from src.models.monai_models import build_seresnet50
        model = build_seresnet50(in_channels=in_channels, num_classes=num_classes)
    elif name == "swinunetr":
        from src.models.monai_models import build_swinunetr
        model = build_swinunetr(in_channels=in_channels, num_classes=num_classes, **cfg)
    elif name == "medicalnet_resnet50":
        from src.models.medicalnet import build_medicalnet_resnet50
        model = build_medicalnet_resnet50(
            in_channels=in_channels, num_classes=num_classes, logger=logger, **cfg
        )
    else:
        raise ValueError(f"Modelo '{name}' no reconocido.")

    uses_coords = coords_on and name in _COORD_MODELS

    if device is not None:
        model = model.to(device)

    (logger.info if logger else print)(
        f"Modelo '{name}' construido | in_channels={in_channels} | uses_coords={uses_coords}"
        f" (default del registro={coord_default})"
    )
    return model, uses_coords
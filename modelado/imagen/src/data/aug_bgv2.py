"""Augmentation de CNN/ViT = la del foundation model, vía batchgeneratorsv2."""
from __future__ import annotations

import numpy as np

ROTACION_FM = 0.523599   # gtr_sri24_c1.yaml: rotation_for_DA
MIRROR_AXES = (1, 2)
EJE_LR = 0


def get_training_transforms(patch_size, rotation_for_DA=ROTACION_FM, mirror_axes=MIRROR_AXES):
    """Misma composición y parámetros que la del FM (do_dummy_2d_data_aug=False)."""
    if EJE_LR in tuple(mirror_axes):
        raise ValueError(f"mirror_axes={mirror_axes} incluye el eje {EJE_LR} = L-R: "
                         "rompería la lateralidad")
    from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
    from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
    from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
    from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
    from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
    from batchgeneratorsv2.transforms.utils.random import RandomTransform

    t = [
        SpatialTransform(tuple(patch_size), patch_center_dist_from_border=0, random_crop=False,
                         p_elastic_deform=0, p_rotation=0.2, rotation=rotation_for_DA,
                         p_scaling=0.2, scaling=(0.7, 1.4), p_synchronize_scaling_across_axes=1,
                         bg_style_seg_sampling=False),
        RandomTransform(GaussianNoiseTransform(noise_variance=(0, 0.1), p_per_channel=1,
                                               synchronize_channels=True), apply_probability=0.1),
        RandomTransform(GaussianBlurTransform(blur_sigma=(0.5, 1.0), synchronize_channels=False,
                                              synchronize_axes=False, p_per_channel=0.5,
                                              benchmark=True), apply_probability=0.2),
        RandomTransform(MultiplicativeBrightnessTransform(
            multiplier_range=BGContrast((0.75, 1.25)), synchronize_channels=False,
            p_per_channel=1), apply_probability=0.15),
        RandomTransform(ContrastTransform(contrast_range=BGContrast((0.75, 1.25)),
                                          preserve_range=True, synchronize_channels=False,
                                          p_per_channel=1), apply_probability=0.15),
        RandomTransform(SimulateLowResolutionTransform(
            scale=(0.5, 1), synchronize_channels=False, synchronize_axes=True, ignore_axes=None,
            allowed_channels=None, p_per_channel=0.5), apply_probability=0.25),
        RandomTransform(GammaTransform(gamma=BGContrast((0.7, 1.5)), p_invert_image=1,
                                       synchronize_channels=False, p_per_channel=1,
                                       p_retain_stats=1), apply_probability=0.1),
        RandomTransform(GammaTransform(gamma=BGContrast((0.7, 1.5)), p_invert_image=0,
                                       synchronize_channels=False, p_per_channel=1,
                                       p_retain_stats=1), apply_probability=0.3),
        MirrorTransform(allowed_axes=tuple(mirror_axes)),
    ]
    return ComposeTransforms(t)


class AugFM:
    """Envoltorio perezoso: el Compose se crea en el worker que lo usa (picklable)."""

    def __init__(self, patch_size):
        self.patch_size = tuple(int(s) for s in patch_size)
        self._t = None

    def __call__(self, image: np.ndarray, mask: np.ndarray | None = None):
        import torch
        if self._t is None:
            self._t = get_training_transforms(self.patch_size)
        d = {"image": torch.as_tensor(np.ascontiguousarray(image), dtype=torch.float32)}
        if mask is not None:
            d["segmentation"] = torch.as_tensor(np.ascontiguousarray(mask)[None], dtype=torch.int16)
        out = self._t(**d)
        img = out["image"].numpy()
        return img, (out["segmentation"][0].numpy() if mask is not None else None)

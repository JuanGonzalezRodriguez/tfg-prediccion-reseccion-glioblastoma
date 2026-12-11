"""Fábrica de DataLoaders sobre BraTSDataset."""

from __future__ import annotations

from torch.utils.data import DataLoader

from src.data.dataset import BraTSDataset
from src.data.manifest import ID_COLUMN, TARGET_COLUMN


def create_brats_dataloader(
    df,
    phase: str,
    modalities,
    target_shape,
    tumor_region: str,
    batch_size: int = 4,
    num_workers: int = 2,
    is_train: bool = False,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    return_mask: bool = False,
    aug_policy: str = "bgv2",
) -> DataLoader:
    """Crea un BraTSDataset y lo envuelve en un DataLoader (shuffle solo en train)."""
    dataset = BraTSDataset(
        df=df,
        phase=phase,
        modalities=modalities,
        target_shape=target_shape,
        tumor_region=tumor_region,
        id_column=id_column,
        target_column=target_column,
        return_mask=return_mask,
        aug_policy=aug_policy,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
    )
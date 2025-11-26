"""Dataset utilities for CREMA-D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from .config import AppConfig
from .utils import set_seed


@dataclass
class CremadSample:
    relative_path: Path
    label: str
    actor_id: Optional[str] = None
    modality: Optional[str] = None

    def absolute_path(self, root: Path) -> Path:
        return root / self.relative_path


class CremadDataset(Dataset[CremadSample]):
    """Simple Dataset wrapper around the CSV index generated from CREMA-D."""

    def __init__(
        self,
        config: AppConfig,
        transform: Optional[Callable[[CremadSample], Dict[str, torch.Tensor]]] = None,
        modality: str = "audio",
    ) -> None:
        self.config = config
        self.transform = transform
        self.modality = modality
        self.samples = self._load_index(config.data.index_csv)

        if not self.samples:
            raise RuntimeError(
                "Index CSV appears empty. Run 'python -m scripts.prepare_index' first to "
                "create data/cremad_index.csv."
            )

    @staticmethod
    def _load_index(index_path: Path) -> List[CremadSample]:
        if not index_path.exists():
            raise FileNotFoundError(
                f"Index file '{index_path}' not found. Generate it with scripts/prepare_index.py."
            )
        frame = pd.read_csv(index_path)
        required_columns = {"relative_path", "label"}
        missing = required_columns - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required columns in index CSV: {missing}")

        samples = []
        for row in frame.itertuples():
            samples.append(
                CremadSample(
                    relative_path=Path(getattr(row, "relative_path")),
                    label=str(getattr(row, "label")),
                    actor_id=getattr(row, "actor_id", None),
                    modality=getattr(row, "modality", None),
                )
            )
        return samples

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        if not self.transform:
            raise RuntimeError(
                "No transform configured. Provide a feature extraction transform via src.features."
            )
        return self.transform(sample)


def build_dataloaders(
    config: AppConfig,
    dataset: CremadDataset,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Split the dataset following ratios defined in the config and return dataloaders."""

    ratios = config.training
    total = len(dataset)
    set_seed(ratios.random_seed)

    train_len = int(total * ratios.train_ratio)
    val_len = int(total * ratios.val_ratio)
    test_len = total - train_len - val_len
    splits = random_split(dataset, [train_len, val_len, test_len])

    def _loader(subset: Dataset[CremadSample], shuffle: bool) -> DataLoader:
        return DataLoader(
            subset,
            batch_size=ratios.batch_size,
            num_workers=ratios.num_workers,
            shuffle=shuffle,
        )

    return _loader(splits[0], True), _loader(splits[1], False), _loader(splits[2], False)


__all__ = ["CremadDataset", "CremadSample", "build_dataloaders"]

"""Generic utilities shared across the project."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch
import pandas as pd


@dataclass
class LabelEncoder:
    """Minimal label encoder that keeps string<->index mappings stable."""

    classes_: List[str] = field(default_factory=list)
    _to_index: Dict[str, int] = field(init=False, default_factory=dict)

    def fit(self, labels: Iterable[str]) -> None:
        for label in labels:
            if label not in self._to_index:
                self._to_index[label] = len(self.classes_)
                self.classes_.append(label)

    def encode(self, label: str) -> int:
        if not self._to_index:
            self.fit([label])
        if label not in self._to_index:
            self.fit([label])
        return self._to_index[label]

    def decode(self, index: int) -> str:
        return self.classes_[index]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_label_encoder(index_path: Path) -> LabelEncoder:
    frame = pd.read_csv(index_path)
    encoder = LabelEncoder()
    encoder.fit(frame["label"].tolist())
    return encoder

"""Evaluation entrypoint for trained checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch import nn

from .config import AppConfig, load_config
from .dataset import CremadDataset, build_dataloaders
from .features import AudioFeatureExtractor
from .models import build_audio_model
from .utils import load_label_encoder, set_seed


def evaluate(checkpoint: Path | None = None, config: AppConfig | None = None) -> Tuple[float, float]:
    cfg = config or load_config()
    set_seed(cfg.training.random_seed)

    checkpoint_path = Path(checkpoint) if checkpoint else (cfg.project_root / "models" / "audio_cnn.pt")
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint '{checkpoint_path}' not found. Train a model first via python -m src.train."
        )

    label_encoder = load_label_encoder(cfg.data.index_csv)
    feature_extractor = AudioFeatureExtractor(config=cfg, label_encoder=label_encoder)
    dataset = CremadDataset(config=cfg, transform=feature_extractor)
    _, _, test_loader = build_dataloaders(cfg, dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_audio_model(num_classes=len(label_encoder.classes_)).to(device)

    checkpoint_data = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint_data["state_dict"])

    criterion = nn.CrossEntropyLoss()
    loss, acc = _evaluate(model, test_loader, criterion, device)
    print(f"Evaluation | loss={loss:.4f} acc={acc:.3f}")
    return loss, acc


def _evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            labels = batch["label"].to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            total_loss += loss.item() * inputs.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += inputs.size(0)
    return total_loss / total_samples, total_correct / total_samples


if __name__ == "__main__":
    evaluate()

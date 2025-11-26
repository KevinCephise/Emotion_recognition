"""Training loop entrypoint."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn, optim
from tqdm import tqdm

from .config import AppConfig, load_config
from .dataset import CremadDataset, build_dataloaders
from .features import AudioFeatureExtractor
from .models import build_audio_model
from .utils import load_label_encoder, set_seed


def _train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in tqdm(loader, desc="Train", leave=False):
        inputs = batch["input"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        predictions = logits.argmax(dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += inputs.size(0)
    return total_loss / total_samples, total_correct / total_samples


def _evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    desc: str,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            inputs = batch["input"].to(device)
            labels = batch["label"].to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            total_loss += loss.item() * inputs.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += inputs.size(0)
    return total_loss / total_samples, total_correct / total_samples


def train(config: AppConfig | None = None, epochs: int = 10) -> None:
    cfg = config or load_config()
    set_seed(cfg.training.random_seed)

    label_encoder = load_label_encoder(cfg.data.index_csv)
    feature_extractor = AudioFeatureExtractor(config=cfg, label_encoder=label_encoder)
    dataset = CremadDataset(config=cfg, transform=feature_extractor)
    train_loader, val_loader, test_loader = build_dataloaders(cfg, dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_audio_model(num_classes=len(label_encoder.classes_)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_val_acc = 0.0
    best_state: dict | None = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device, desc="Val")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.3f} | best_val={best_val_acc:.3f}"
        )

    models_dir = cfg.project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / "audio_cnn.pt"
    torch.save({"state_dict": best_state or model.state_dict(), "classes": label_encoder.classes_}, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    test_loss, test_acc = _evaluate(model, test_loader, criterion, device, desc="Test")
    print(f"Test | loss={test_loss:.4f} acc={test_acc:.3f}")


if __name__ == "__main__":
    train()

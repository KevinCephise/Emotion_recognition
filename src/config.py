"""Configuration helpers for the Emotion Recognition project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# Default locations relative to the project root
DEFAULT_CONFIG_PATH = Path("config.yaml")
EXAMPLE_CONFIG_PATH = Path("config.example.yaml")


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file '{path}' is missing. Copy"
            " config.example.yaml into config.yaml and adapt paths."
        )
    with path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    if not isinstance(content, dict):
        raise ValueError(f"Configuration file '{path}' must define a mapping at the top level.")
    return content


def _ensure_section(cfg: Dict[str, Any], section: str) -> Dict[str, Any]:
    value = cfg.get(section, {})
    if not isinstance(value, dict):
        raise ValueError(f"Section '{section}' in config must be a mapping.")
    return value


@dataclass
class CremadSettings:
    root_dir: Path
    audio_dir: str
    video_dir: str
    sentence_csv: Optional[str] = None
    demographics_csv: Optional[str] = None

    @property
    def audio_path(self) -> Path:
        return self.root_dir / self.audio_dir

    @property
    def video_path(self) -> Path:
        return self.root_dir / self.video_dir

    def resolve_file(self, relative_name: Optional[str]) -> Optional[Path]:
        if relative_name is None:
            return None
        return self.root_dir / relative_name


def _default_index_path() -> Path:
    return Path("data") / "cremad_index.csv"


@dataclass
class DataSettings:
    index_csv: Path = _default_index_path()


@dataclass
class TrainingSettings:
    random_seed: int = 42
    batch_size: int = 32
    num_workers: int = 4
    sample_rate: int = 16_000
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1


@dataclass
class AppConfig:
    cremad: CremadSettings
    data: DataSettings
    training: TrainingSettings
    raw: Dict[str, Any]

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[1]


def load_config(path: Optional[Path | str] = None) -> AppConfig:
    """Load YAML configuration into strongly-typed dataclasses."""

    candidate_path: Path
    if path is not None:
        candidate_path = Path(path)
    else:
        candidate_path = DEFAULT_CONFIG_PATH

    if not candidate_path.exists():
        # Provide a clearer error that suggests copying the example
        sample = EXAMPLE_CONFIG_PATH.resolve()
        raise FileNotFoundError(
            f"'{candidate_path}' not found. Copy '{sample.name}' to '{candidate_path}' "
            "and customize the paths."
        )

    raw = _load_yaml(candidate_path)

    cremad_section = _ensure_section(raw, "cremad")
    data_section = _ensure_section(raw, "data")
    training_section = _ensure_section(raw, "training")

    cremad = CremadSettings(
        root_dir=Path(cremad_section.get("root_dir", "../CREMA-D")).expanduser().resolve(),
        audio_dir=cremad_section.get("audio_dir", "AudioWAV"),
        video_dir=cremad_section.get("video_dir", "VideoFlash"),
        sentence_csv=cremad_section.get("sentence_csv"),
        demographics_csv=cremad_section.get("demographics_csv"),
    )

    data = DataSettings(index_csv=Path(data_section.get("index_csv", _default_index_path())))

    training = TrainingSettings(
        random_seed=int(training_section.get("random_seed", 42)),
        batch_size=int(training_section.get("batch_size", 32)),
        num_workers=int(training_section.get("num_workers", 4)),
        sample_rate=int(training_section.get("sample_rate", 16_000)),
        train_ratio=float(training_section.get("train_ratio", 0.8)),
        val_ratio=float(training_section.get("val_ratio", 0.1)),
        test_ratio=float(training_section.get("test_ratio", 0.1)),
    )

    return AppConfig(cremad=cremad, data=data, training=training, raw=raw)

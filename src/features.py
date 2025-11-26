"""Feature extraction helpers (audio/video)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import librosa
import torch

from .config import AppConfig
from .dataset import CremadSample
from .utils import LabelEncoder


@dataclass
class AudioFeatureExtractor:
    config: AppConfig
    label_encoder: LabelEncoder
    n_mfcc: int = 40

    def __call__(self, sample: CremadSample) -> Dict[str, torch.Tensor]:
        audio_path = self.config.cremad.root_dir / sample.relative_path
        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file '{audio_path}' is missing. Verify CREMA-D root path in config.yaml."
            )
        waveform, sr = librosa.load(audio_path, sr=self.config.training.sample_rate, mono=True)
        mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=self.n_mfcc)
        features = torch.tensor(mfcc, dtype=torch.float32)
        label_tensor = torch.tensor(self.label_encoder.encode(sample.label), dtype=torch.long)
        return {
            "input": features,
            "label": label_tensor,
            "path": sample.relative_path.as_posix(),
        }


@dataclass
class VideoFeatureExtractor:
    config: AppConfig
    label_encoder: LabelEncoder
    frames_per_clip: int = 16

    def __call__(self, sample: CremadSample) -> Dict[str, torch.Tensor]:
        # Placeholder for Mediapipe video landmark extraction.
        video_path = self.config.cremad.root_dir / sample.relative_path
        if not video_path.exists():
            raise FileNotFoundError(
                f"Video file '{video_path}' is missing. Verify CREMA-D root path in config.yaml."
            )
        tensor = torch.zeros(self.frames_per_clip, 128, dtype=torch.float32)
        label_tensor = torch.tensor(self.label_encoder.encode(sample.label), dtype=torch.long)
        return {
            "input": tensor,
            "label": label_tensor,
            "path": video_path.as_posix(),
        }


__all__ = ["AudioFeatureExtractor", "VideoFeatureExtractor"]

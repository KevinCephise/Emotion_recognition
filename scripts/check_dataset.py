"""Quick checks to ensure CREMA-D is reachable from the repo."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.config import load_config


def count_files(path: Path, suffix: str) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.rglob(f"*{suffix}"))


def sample_files(path: Path, limit: int = 5, suffix: str = "") -> list[str]:
    if not path.exists():
        return []
    files = sorted(path.rglob(f"*{suffix}"))
    return [f.relative_to(path).as_posix() for f in files[:limit]]


def summarize_labels(index_csv: Path) -> Counter:
    if not index_csv.exists():
        return Counter()
    import pandas as pd

    frame = pd.read_csv(index_csv)
    return Counter(frame["label"].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CREMA-D availability.")
    parser.add_argument("--suffix", default=".wav", help="File suffix to count (default: .wav)")
    args = parser.parse_args()

    config = load_config()
    audio_dir = config.cremad.audio_path
    video_dir = config.cremad.video_path

    print(f"CREMA-D root : {config.cremad.root_dir}")
    print(f"Audio dir     : {audio_dir}")
    print(f"Video dir     : {video_dir}")

    audio_count = count_files(audio_dir, args.suffix)
    video_count = count_files(video_dir, ".mp4")
    print(f"Audio files   : {audio_count}")
    print(f"Video files   : {video_count}")

    print("\nSample audio files:")
    for sample in sample_files(audio_dir, suffix=args.suffix):
        print(f"  - {sample}")

    label_summary = summarize_labels(config.data.index_csv)
    if label_summary:
        print("\nLabel distribution from index CSV:")
        for label, count in sorted(label_summary.items()):
            print(f"  {label:<8} : {count}")
    else:
        print("\nIndex CSV not found or empty. Run python -m scripts.prepare_index.")


if __name__ == "__main__":
    main()

"""Generate a CSV index referencing CREMA-D files without copying data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from src.config import load_config

EMOTION_MAP = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def parse_filename(path: Path) -> Dict[str, str]:
    parts = path.stem.split("_")
    actor = parts[0] if parts else ""
    sentence = parts[1] if len(parts) > 1 else ""
    label_code = parts[2] if len(parts) > 2 else ""
    intensity = parts[3] if len(parts) > 3 else ""
    label = EMOTION_MAP.get(label_code, label_code or "unknown")
    return {
        "actor_id": actor,
        "sentence": sentence,
        "intensity": intensity,
        "label": label,
    }


def collect_entries(base_dir: Path, root_dir: Path, modality: str, extensions: Iterable[str]) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    for extension in extensions:
        for file_path in sorted(base_dir.rglob(f"*{extension}")):
            parsed = parse_filename(file_path)
            relative = file_path.relative_to(root_dir).as_posix()
            entry = {
                "relative_path": relative,
                "label": parsed["label"],
                "actor_id": parsed["actor_id"],
                "sentence": parsed["sentence"],
                "intensity": parsed["intensity"],
                "modality": modality,
            }
            entries.append(entry)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CREMA-D index CSV.")
    parser.add_argument("--include-video", action="store_true", help="Include video files in the index.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing index CSV (default: append new entries).",
    )
    args = parser.parse_args()

    config = load_config()
    rows: List[Dict[str, str]] = []

    if config.cremad.audio_path.exists():
        rows.extend(collect_entries(config.cremad.audio_path, config.cremad.root_dir, "audio", [".wav"]))
    else:
        print(f"Audio directory {config.cremad.audio_path} not found. Skipping audio index.")

    if args.include_video and config.cremad.video_path.exists():
        rows.extend(collect_entries(config.cremad.video_path, config.cremad.root_dir, "video", [".mp4", ".mov"]))
    elif args.include_video:
        print(f"Video directory {config.cremad.video_path} not found. Skipping video index.")

    if not rows:
        raise RuntimeError("No files found. Verify CREMA-D paths in config.yaml.")

    index_path = config.data.index_csv
    index_path.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(rows)
    if index_path.exists() and not args.overwrite:
        existing = pd.read_csv(index_path)
        frame = pd.concat([existing, frame], ignore_index=True).drop_duplicates(subset=["relative_path"])

    frame.to_csv(index_path, index=False)
    print(f"Wrote {len(frame)} entries to {index_path}")


if __name__ == "__main__":
    main()

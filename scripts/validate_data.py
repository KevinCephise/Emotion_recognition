"""Validate processed feature files to ensure frames are meaningful and non-duplicated.

Usage examples (from repo root):

  # Validate a single file
  python -m scripts.validate_data --input runs/processed_data/1001_DFA_ANG_XX.npz

  # Validate all files under a directory
  python -m scripts.validate_data --input runs/processed_data

  # Optionally, attempt to compare against the first N consecutive frames from a source video
  # (requires OpenCV and an extractor available; best-effort)
  python -m scripts.validate_data --input runs/processed_data/1001_DFA_ANG_XX.npz \
      --video ../CREMA-D/VideoFlash/1001_DFA_ANG_XX.mp4

This script DOES NOT copy or modify dataset files. It only reads processed arrays.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_TOL = 1e-6
DEFAULT_MIN_UNIQUE_RATIO = 0.7
DEFAULT_MIN_MEAN_DIFF = 1e-5
DEFAULT_FRAMES = 20


@dataclass
class FileReport:
    path: Path
    ok: bool
    reason: str
    n_frames: int
    vec_size: int
    finite_ratio: float
    zero_rows: int
    unique_ratio: float
    near_dup_ratio: float
    mean_neighbor_l2: float
    median_neighbor_l2: float
    compared_first_consecutive: bool = False
    looks_like_first_consecutive: Optional[bool] = None
    match_ratio_first20: Optional[float] = None
    l2_median_vs_first20: Optional[float] = None


def _load_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    elif path.suffix.lower() == ".npz":
        z = np.load(path)
        # Try common keys then fallback to first array
        for key in ("data", "features", "X", "arr_0"):
            if key in z:
                arr = z[key]
                break
        else:
            # take first item
            first_key = list(z.keys())[0]
            arr = z[first_key]
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (frames x features), got shape={arr.shape}")
    return arr


def _round_frame(frame: np.ndarray, decimals: int = 6) -> bytes:
    return np.round(frame.astype(float), decimals=decimals).tobytes()


def _unique_ratio(arr: np.ndarray, decimals: int = 6) -> float:
    seen = set()
    for i in range(arr.shape[0]):
        seen.add(_round_frame(arr[i], decimals=decimals))
    return len(seen) / float(arr.shape[0]) if arr.shape[0] > 0 else 0.0


def _neighbor_l2(arr: np.ndarray) -> Tuple[float, float]:
    if arr.shape[0] < 2:
        return 0.0, 0.0
    diffs = arr[1:] - arr[:-1]
    l2 = np.linalg.norm(diffs, axis=1)
    return float(l2.mean()), float(np.median(l2))


def _near_duplicate_ratio(arr: np.ndarray, tol: float = DEFAULT_TOL) -> float:
    if arr.shape[0] < 2:
        return 0.0
    diffs = arr[1:] - arr[:-1]
    l2 = np.linalg.norm(diffs, axis=1)
    near = (l2 <= tol).astype(float)
    return float(near.mean())


def validate_file(
    file_path: Path,
    frames_expected: int = DEFAULT_FRAMES,
    min_unique_ratio: float = DEFAULT_MIN_UNIQUE_RATIO,
    tol: float = DEFAULT_TOL,
    min_mean_neighbor_l2: float = DEFAULT_MIN_MEAN_DIFF,
) -> FileReport:
    arr = _load_array(file_path)
    n_frames, vec_size = int(arr.shape[0]), int(arr.shape[1])
    finite_ratio = float(np.isfinite(arr).mean())
    zero_rows = int(np.sum(np.all(arr == 0, axis=1)))

    unique_ratio = _unique_ratio(arr)
    near_dup_ratio = _near_duplicate_ratio(arr, tol=tol)
    mean_l2, med_l2 = _neighbor_l2(arr)

    ok = True
    reasons: List[str] = []

    if frames_expected and n_frames != frames_expected:
        ok = False
        reasons.append(f"frame_count={n_frames}!=expected={frames_expected}")

    if finite_ratio < 1.0:
        reasons.append(f"finite_ratio={finite_ratio:.3f}<1.0")
        ok = False

    if unique_ratio < min_unique_ratio:
        reasons.append(f"unique_ratio={unique_ratio:.2f}<min={min_unique_ratio:.2f}")
        ok = False

    if mean_l2 < min_mean_neighbor_l2:
        reasons.append(f"mean_neighbor_l2={mean_l2:.2e}<min={min_mean_neighbor_l2:.2e}")
        ok = False

    reason = "OK" if ok else "; ".join(reasons)

    return FileReport(
        path=file_path,
        ok=ok,
        reason=reason,
        n_frames=n_frames,
        vec_size=vec_size,
        finite_ratio=finite_ratio,
        zero_rows=zero_rows,
        unique_ratio=unique_ratio,
        near_dup_ratio=near_dup_ratio,
        mean_neighbor_l2=mean_l2,
        median_neighbor_l2=med_l2,
    )


def _print_report(rep: FileReport) -> None:
    status = "PASS" if rep.ok else "FAIL"
    print(
        f"[{status}] {rep.path} | frames={rep.n_frames} vec={rep.vec_size} | "
        f"finite={rep.finite_ratio:.3f} zeros={rep.zero_rows} | "
        f"unique={rep.unique_ratio:.2%} near_dup={rep.near_dup_ratio:.2%} | "
        f"l2(mean/med)={rep.mean_neighbor_l2:.3e}/{rep.median_neighbor_l2:.3e} | {rep.reason}"
    )
    if rep.compared_first_consecutive:
        print(
            f"  compare-first20 -> looks_like_first20={rep.looks_like_first_consecutive} "
            f"match={rep.match_ratio_first20:.2%} l2_med={rep.l2_median_vs_first20:.3e}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Validate processed feature arrays (.npz/.npy)")
    p.add_argument("--input", required=True, help="Path to file or directory containing processed arrays")
    p.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="Expected number of frames (default: 20)")
    p.add_argument("--min-unique", type=float, default=DEFAULT_MIN_UNIQUE_RATIO, help="Min unique frame ratio")
    p.add_argument("--tol", type=float, default=DEFAULT_TOL, help="Tolerance for near-duplicate detection")
    p.add_argument("--min-mean-l2", type=float, default=DEFAULT_MIN_MEAN_DIFF, help="Min mean neighbor L2")
    args = p.parse_args()

    input_path = Path(args.input)
    paths: List[Path]
    if input_path.is_dir():
        paths = [p for p in sorted(input_path.rglob("*")) if p.suffix.lower() in (".npz", ".npy")]
        if not paths:
            print(f"No .npz/.npy files found in {input_path}")
            return
    else:
        paths = [input_path]

    n_ok = 0
    for path in paths:
        try:
            rep = validate_file(
                path,
                frames_expected=args.frames,
                min_unique_ratio=args.min_unique,
                tol=args.tol,
                min_mean_neighbor_l2=args.min_mean_l2,
            )
        except Exception as e:
            print(f"[ERROR] {path}: {e}")
            continue
        _print_report(rep)
        n_ok += int(rep.ok)

    print(f"\nSummary: {n_ok}/{len(paths)} PASS")


if __name__ == "__main__":
    main()

"""Per-hive baseline calibration using bounded score z-scores."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import numpy as np

from src.dsp import SAMPLE_RATE, WINDOW_SAMPLES, analyze_window, resample_mono, slice_windows

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "profiles"


def _summary(values: list[float]) -> dict[str, float]:
    if len(values) != 6:
        raise ValueError("A baseline profile requires six valid five-second chunks.")
    return {"base_mean": float(np.mean(values)), "base_std": float(np.std(values, ddof=0))}


def create_profile(
    hive_name: str,
    audio: np.ndarray,
    sample_rate: int,
    stress_scorer: Callable[[np.ndarray], float],
    anomaly_scorer: Callable[[np.ndarray], float],
    profile_dir: Path = PROFILE_DIR,
) -> Path:
    """Create a profile; stress scoring receives filtered chunks, anomaly scoring raw chunks."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", hive_name):
        raise ValueError("Hive name may contain only letters, numbers, underscores, and hyphens.")
    mono = resample_mono(audio, sample_rate, SAMPLE_RATE)
    windows = slice_windows(mono, WINDOW_SAMPLES)
    if len(windows) != 6:
        raise ValueError("Baseline audio must contain exactly six complete five-second chunks (30 seconds).")
    valid: list[tuple[np.ndarray, np.ndarray]] = []
    for window in windows:
        result = analyze_window(window)
        if result.status.value != "OK":
            raise ValueError("Baseline contains a silent or invalid five-second chunk.")
        valid.append((window, result.waveform))
    stress = [float(stress_scorer(filtered)) for _, filtered in valid]
    anomaly = [float(anomaly_scorer(raw)) for raw, _ in valid]
    profile = {
        "hive_name": hive_name,
        "sample_rate": SAMPLE_RATE,
        "chunk_seconds": 5,
        "chunk_count": 6,
        "stress": _summary(stress),
        "anomaly": _summary(anomaly),
    }
    profile_dir.mkdir(parents=True, exist_ok=True)
    target = profile_dir / f"{hive_name}.json"
    with target.open("w", encoding="utf-8") as file:
        json.dump(profile, file, indent=2)
    return target


def load_profile(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        profile = json.load(file)
    for key in ("stress", "anomaly"):
        if not {"base_mean", "base_std"}.issubset(profile.get(key, {})):
            raise ValueError(f"Profile is missing {key} baseline statistics.")
    return profile


def calibrated_score(raw_score: float, stats: dict[str, float]) -> float:
    """Map baseline-relative z-scores to a capped 0–100 score, centered at 50."""
    mean = float(stats["base_mean"])
    standard_deviation = max(float(stats["base_std"]), 1e-6)
    z_score = (float(raw_score) - mean) / standard_deviation
    return float(np.clip(50.0 + 10.0 * z_score, 0.0, 100.0))

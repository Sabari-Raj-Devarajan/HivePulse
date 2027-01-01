"""Timed tabular baselines with deterministic manifest-keyed feature caching."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dsp import SAMPLE_RATE, VigorProxyScaler, analyze_window, band_power_log10, load_audio
from src.features import extract_mfcc_stats
from src.prepare_data import MANIFEST_PATH, ROOT

SPLITS = ("train", "val", "test")
LABELS = ("queen_present", "queen_absent")
SUMMARY_FEATURES = ("rms_input", "rms_filtered", "log10_band_power_100_600")


def _log(message: str) -> None:
    print(message, flush=True)


def _load_config() -> dict[str, Any]:
    with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_rows(manifest: Path = MANIFEST_PATH) -> dict[str, list[dict[str, str]]]:
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}. Run python -m src.prepare_data first.")
    rows_by_split: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    sources: dict[str, set[str]] = {}
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"path", "source_id", "category", "label", "split", "start_seconds"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
        for row in reader:
            sources.setdefault(row["source_id"], set()).add(row["split"])
            if (
                row["category"] in LABELS
                and row["label"] == row["category"]
                and row["split"] in rows_by_split
            ):
                rows_by_split[row["split"]].append(row)
    leaked = [source for source, splits in sources.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"Manifest contains source_id leakage across splits ({len(leaked)} sources).")
    if not any(rows_by_split.values()):
        raise ValueError("Manifest has no labeled queen-presence examples.")
    return rows_by_split


def _stratified_limit(rows: list[dict[str, str]], limit: int | None, seed: int) -> list[dict[str, str]]:
    if limit is None or limit >= len(rows):
        return rows
    if limit <= 0:
        raise ValueError("Sample limits must be positive.")
    by_label: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_label.setdefault(row["label"], []).append(index)
    total = sum(len(indices) for indices in by_label.values())
    quotas = {label: int(limit * len(indices) / total) for label, indices in by_label.items()}
    remainder = limit - sum(quotas.values())
    for label in sorted(by_label, key=lambda item: limit * len(by_label[item]) / total - quotas[item], reverse=True):
        if remainder <= 0:
            break
        if quotas[label] < len(by_label[label]):
            quotas[label] += 1
            remainder -= 1
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for label, indices in by_label.items():
        shuffled = rng.permutation(indices)
        chosen.extend(shuffled[: quotas[label]].tolist())
    return [rows[index] for index in sorted(chosen)]


def _cache_key(manifest: Path, config: dict, rows_by_split: dict[str, list[dict[str, str]]]) -> str:
    digest = hashlib.sha256(manifest.read_bytes())
    digest.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for split in SPLITS:
        for row in rows_by_split[split]:
            digest.update(f"{split}\0{row['path']}\0{row['start_seconds']}\0{row['label']}\n".encode("utf-8"))
    return digest.hexdigest()[:20]


def _extract(rows_by_split: dict[str, list[dict[str, str]]], config: dict) -> dict[str, np.ndarray]:
    audio_config = config["audio"]
    feature_config = config["features"]
    sample_rate = int(audio_config["sample_rate"])
    window_samples = int(round(sample_rate * float(audio_config["window_seconds"])))
    features: list[np.ndarray] = []
    labels: list[str] = []
    splits: list[str] = []
    sources: list[str] = []
    total = sum(map(len, rows_by_split.values()))
    current_path: str | None = None
    audio: np.ndarray | None = None
    seen = 0
    for split in SPLITS:
        for row in rows_by_split[split]:
            if row["path"] != current_path:
                audio = load_audio(row["path"], sample_rate)
                current_path = row["path"]
            if audio is None:
                raise RuntimeError(f"Audio load failed for {row['path']}")
            start = int(round(float(row["start_seconds"]) * sample_rate))
            window = audio[start : start + window_samples]
            seen += 1
            if window.size == window_samples:
                analyzed = analyze_window(
                    window,
                    sample_rate=sample_rate,
                    silence_threshold=float(audio_config["silence_rms_threshold"]),
                    low_hz=float(audio_config["bandpass_low_hz"]),
                    high_hz=float(audio_config["bandpass_high_hz"]),
                )
                if analyzed.status.value == "OK":
                    mfcc = extract_mfcc_stats(
                        analyzed.waveform,
                        sample_rate=sample_rate,
                        n_mfcc=int(feature_config["n_mfcc"]),
                        n_fft=int(feature_config["n_fft"]),
                        hop_length=int(feature_config["hop_length"]),
                    )
                    summary = np.asarray(
                        [
                            analyzed.rms,
                            float(np.sqrt(np.mean(np.square(analyzed.waveform, dtype=np.float64)))),
                            band_power_log10(analyzed.waveform, sample_rate),
                        ],
                        dtype=np.float32,
                    )
                    features.append(np.concatenate((mfcc, summary)))
                    labels.append(row["label"])
                    splits.append(split)
                    sources.append(row["source_id"])
            if seen % 250 == 0 or seen == total:
                _log(f"  extracted {seen}/{total} manifest windows")
    if not features:
        raise ValueError("No valid audio windows remained after the silence/invalid gate.")
    return {
        "features": np.vstack(features).astype(np.float32),
        "labels": np.asarray(labels),
        "splits": np.asarray(splits),
        "source_ids": np.asarray(sources),
    }


def _load_or_extract(
    rows_by_split: dict[str, list[dict[str, str]]],
    config: dict,
    manifest: Path,
) -> tuple[dict[str, np.ndarray], Path, bool, float]:
    key = _cache_key(manifest, config, rows_by_split)
    cache_dir = ROOT / "data" / "interim" / "features_baseline"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{key}.npz"
    started = time.perf_counter()
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as archive:
            result = {name: archive[name] for name in ("features", "labels", "splits", "source_ids")}
        return result, cache_path, True, time.perf_counter() - started

    result = _extract(rows_by_split, config)
    temporary = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    temporary.replace(cache_path)
    return result, cache_path, False, time.perf_counter() - started


def _metrics(model, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    predicted = model.predict(x)
    return {
        "sample_count": int(y.size),
        "class_counts": dict(Counter(y.tolist())),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=LABELS).tolist(),
        "labels": list(LABELS),
    }


def _directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def train(
    manifest: Path = MANIFEST_PATH,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    config = _load_config()
    seed = int(config["data"]["random_seed"])
    rows = load_rows(manifest)
    if smoke:
        max_train_samples = max_train_samples or 500
        max_eval_samples = max_eval_samples or 256
    selected = {
        split: _stratified_limit(
            rows[split],
            max_train_samples if split == "train" else max_eval_samples,
            seed + index,
        )
        for index, split in enumerate(SPLITS)
    }
    _log(
        f"Selected rows: {', '.join(f'{split}={len(selected[split])}' for split in SPLITS)}"
        + (" (smoke)" if smoke else "")
    )
    extraction_started = time.perf_counter()
    dataset, cache_path, cache_hit, cache_seconds = _load_or_extract(selected, config, manifest)
    extraction_seconds = time.perf_counter() - extraction_started
    _log(
        f"[time] feature extraction/cache: {extraction_seconds:.3f}s "
        f"(cache {'hit' if cache_hit else 'miss'}; cache operation {cache_seconds:.3f}s)"
    )

    split_masks = {name: dataset["splits"] == name for name in SPLITS}
    x_train = dataset["features"][split_masks["train"]]
    y_train = dataset["labels"][split_masks["train"]]
    if set(y_train.tolist()) != set(LABELS):
        raise ValueError("Selected training data must include both queen_present and queen_absent labels.")
    output_dir = ROOT / "outputs"
    checkpoint_dir = ROOT / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    estimators = 25 if smoke else 200
    models = {
        "svc": make_pipeline(
            StandardScaler(),
            SVC(probability=True, class_weight="balanced", random_state=seed),
        ),
        "random_forest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(
                n_estimators=estimators,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    }
    report: dict[str, Any] = {
        "manifest": str(manifest.resolve()),
        "manifest_rows": sum(map(len, rows.values())),
        "selected_rows": {split: len(selected[split]) for split in SPLITS},
        "valid_feature_rows": int(dataset["features"].shape[0]),
        "feature_count": int(dataset["features"].shape[1]),
        "features": {
            "mfcc_mean_std_count": int(config["features"]["n_mfcc"]) * 2,
            "summary": list(SUMMARY_FEATURES),
        },
        "cache_path": str(cache_path.resolve()),
        "cache_hit": cache_hit,
        "smoke": smoke,
        "class_weight": "balanced",
        "train_class_counts": dict(Counter(y_train.tolist())),
        "timings_seconds": {"feature_extraction": extraction_seconds},
        "models": {},
    }

    for name, model in models.items():
        fit_started = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_started
        report["timings_seconds"][f"{name}_fit"] = fit_seconds
        _log(f"[time] {name} fit: {fit_seconds:.3f}s")
        joblib.dump(model, checkpoint_dir / f"baseline_{name}.joblib")
        metrics = {}
        for split in ("val", "test"):
            mask = split_masks[split]
            if not np.any(mask):
                metrics[split] = {"status": "no examples"}
                continue
            metrics[split] = _metrics(model, dataset["features"][mask], dataset["labels"][mask])
        report["models"][name] = metrics

    healthy = x_train[y_train == "queen_present"]
    if healthy.shape[0] < 2:
        raise ValueError("IsolationForest requires at least two queen-present training vectors.")
    drift = IsolationForest(contamination="auto", random_state=seed, n_jobs=-1)
    drift_started = time.perf_counter()
    drift.fit(healthy)
    drift_seconds = time.perf_counter() - drift_started
    report["timings_seconds"]["isolation_forest_fit"] = drift_seconds
    _log(f"[time] IsolationForest fit: {drift_seconds:.3f}s")
    joblib.dump(drift, checkpoint_dir / "isolation_forest.joblib")
    vigor = VigorProxyScaler().fit(x_train[:, -1])
    joblib.dump(vigor, checkpoint_dir / "vigor_proxy_scaler.joblib")
    for split in ("val", "test"):
        mask = split_masks[split]
        if np.any(mask):
            report.setdefault("isolation_forest", {})[split] = {
                "sample_count": int(mask.sum()),
                "anomaly_rate": float(np.mean(drift.predict(dataset["features"][mask]) < 0)),
            }

    report["disk_usage_bytes"] = {
        "checkpoints": _directory_size(checkpoint_dir),
    }
    report["disk_usage_mib"] = {
        name: round(size / (1024**2), 3) for name, size in report["disk_usage_bytes"].items()
    }
    report_path = output_dir / "baseline_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["disk_usage_bytes"]["outputs"] = _directory_size(output_dir)
    report["disk_usage_mib"]["outputs"] = round(
        report["disk_usage_bytes"]["outputs"] / (1024**2), 3
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"[time] feature extraction total: {extraction_seconds:.3f}s")
    _log(f"[disk] checkpoints={report['disk_usage_mib']['checkpoints']:.3f} MiB")
    _log(f"[disk] outputs={report['disk_usage_mib']['outputs']:.3f} MiB")
    _log(f"Metrics saved to {report_path}")
    _log(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args.manifest, args.max_train_samples, args.max_eval_samples, args.smoke)


if __name__ == "__main__":
    main()

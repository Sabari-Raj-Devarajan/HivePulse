"""Evaluate saved HivePulse checkpoints on manifest and noise-stress audio."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src.dsp import analyze_window, band_power_log10, load_audio, slice_windows
from src.features import extract_feature_pair
from src.prepare_data import MANIFEST_PATH, ROOT
from src.train_baseline import (
    LABELS,
    SPLITS,
    _cache_key as baseline_cache_key,
    _extract as extract_baseline,
    _load_config,
    _stratified_limit,
    load_rows,
)
from src.train_hybrid import HiveHybrid, _cache_key as hybrid_cache_key, _selected_rows

LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}
BASELINE_MODELS = ("svc", "random_forest")


def _sample_indices(labels: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit >= labels.size:
        return np.arange(labels.size, dtype=np.int64)
    if limit <= 0:
        raise ValueError("--max-samples must be positive.")
    groups = {label: np.flatnonzero(labels == label) for label in np.unique(labels)}
    quotas = {label: int(limit * indices.size / labels.size) for label, indices in groups.items()}
    remainder = limit - sum(quotas.values())
    order = sorted(
        groups,
        key=lambda label: limit * groups[label].size / labels.size - quotas[label],
        reverse=True,
    )
    for label in order:
        if remainder == 0:
            break
        if quotas[label] < groups[label].size:
            quotas[label] += 1
            remainder -= 1
    rng = np.random.default_rng(seed)
    selected = [
        rng.permutation(groups[label])[: quotas[label]]
        for label in groups
        if quotas[label]
    ]
    return np.sort(np.concatenate(selected)) if selected else np.empty(0, dtype=np.int64)


def _binary_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    if actual.size == 0:
        return {
            "sample_count": 0,
            "positive_label": LABELS[1],
            "accuracy": None,
            "macro_f1": None,
            "balanced_accuracy": None,
            "confusion_matrix": [[0, 0], [0, 0]],
            "false_positive_rate": None,
            "false_negative_rate": None,
        }
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    true_negative, false_positive = (int(value) for value in matrix[0])
    false_negative, true_positive = (int(value) for value in matrix[1])
    negative_count = true_negative + false_positive
    positive_count = false_negative + true_positive
    return {
        "sample_count": int(actual.size),
        "positive_label": LABELS[1],
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=[0, 1], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "confusion_matrix": matrix.tolist(),
        "false_positive_rate": (
            false_positive / negative_count if negative_count else None
        ),
        "false_negative_rate": (
            false_negative / positive_count if positive_count else None
        ),
    }


def _timing(seconds: float, count: int) -> dict[str, float | None]:
    return {
        "wall_clock_seconds": seconds,
        "milliseconds_per_inferred_sample": (
            seconds * 1000.0 / count if count else None
        ),
    }


def _load_baseline_data(
    manifest: Path,
    rows_by_split: dict[str, list[dict[str, str]]],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], bool, Path]:
    cache_path = (
        ROOT
        / "data"
        / "interim"
        / "features_baseline"
        / f"{baseline_cache_key(manifest, config, rows_by_split)}.npz"
    )
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as archive:
            data = {
                name: archive[name]
                for name in ("features", "labels", "splits", "source_ids")
            }
        return data, True, cache_path
    return extract_baseline(rows_by_split, config), False, cache_path


def _load_hybrid_data(
    manifest: Path,
    rows_by_split: dict[str, list[dict[str, str]]],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray] | None, Path]:
    ordered_rows, _ = _selected_rows(manifest, None, None, int(config["data"]["random_seed"]))
    cache_dir = (
        ROOT
        / "data"
        / "interim"
        / "features_hybrid"
        / hybrid_cache_key(manifest, config, ordered_rows)
    )
    paths = {name: cache_dir / f"{name}.npy" for name in ("mel", "mfcc", "targets", "splits", "valid")}
    metadata_path = cache_dir / "metadata.json"
    if not metadata_path.is_file() or not all(path.is_file() for path in paths.values()):
        return None, cache_dir
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("rows") != len(ordered_rows) or metadata.get("manifest") != str(manifest.resolve()):
        return None, cache_dir
    data = {
        name: np.load(path, mmap_mode="r", allow_pickle=False)
        for name, path in paths.items()
    }
    return data, cache_dir


def _load_models() -> tuple[dict[str, Any], HiveHybrid]:
    checkpoint_dir = ROOT / "checkpoints"
    baseline = {
        name: joblib.load(checkpoint_dir / f"baseline_{name}.joblib")
        for name in BASELINE_MODELS
    }
    checkpoint_path = checkpoint_dir / "hybrid_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    hybrid = HiveHybrid(
        mfcc_features=int(checkpoint["mfcc_features"]),
        dropout=float(checkpoint["dropout"]),
        n_mels=int(checkpoint["n_mels"]),
        mel_frames=int(checkpoint["mel_frames"]),
    ).cpu()
    hybrid.load_state_dict(checkpoint["model_state_dict"], strict=True)
    hybrid.eval()
    return baseline, hybrid


def _hybrid_predict(
    model: HiveHybrid,
    mfcc: np.ndarray,
    mel: np.ndarray,
) -> np.ndarray:
    with torch.inference_mode():
        probabilities = model(
            torch.from_numpy(np.asarray(mel, dtype=np.float32).copy()).unsqueeze(1),
            torch.from_numpy(np.asarray(mfcc, dtype=np.float32).copy()),
        ).cpu().numpy().reshape(-1)
    return (probabilities >= 0.5).astype(np.int64)


def _evaluate_clean(
    split: str,
    max_samples: int | None,
    seed: int,
    baseline_models: dict[str, Any],
    hybrid_model: HiveHybrid,
    baseline_data: dict[str, np.ndarray],
    baseline_cache_hit: bool,
    baseline_cache_path: Path,
    hybrid_data: dict[str, np.ndarray] | None,
    hybrid_cache_path: Path,
    manifest_rows: dict[str, list[dict[str, str]]],
    config: dict[str, Any],
) -> dict[str, Any]:
    split_mask = baseline_data["splits"] == split
    baseline_indices = np.flatnonzero(split_mask)
    baseline_labels = np.asarray(
        [LABEL_TO_ID[str(label)] for label in baseline_data["labels"][baseline_indices]],
        dtype=np.int64,
    )
    selected = _sample_indices(baseline_labels, max_samples, seed)
    baseline_indices = baseline_indices[selected]
    baseline_labels = baseline_labels[selected]
    baseline_features = baseline_data["features"][baseline_indices]
    model_results: dict[str, Any] = {}

    for name, model in baseline_models.items():
        started = time.perf_counter()
        predictions = np.asarray(
            [LABEL_TO_ID[str(label)] for label in model.predict(baseline_features)],
            dtype=np.int64,
        )
        elapsed = time.perf_counter() - started
        result = _binary_metrics(baseline_labels, predictions)
        result["sample_counts"] = {
            "manifest_rows_in_split": len(manifest_rows[split]),
            "valid_windows_available": int(split_mask.sum()),
            "evaluated_labeled_windows": int(baseline_labels.size),
            "unlabeled_windows": 0,
        }
        result["inference_timing"] = _timing(elapsed, int(baseline_labels.size))
        model_results[name] = result

    feature_config = config["features"]
    if hybrid_data is not None:
        split_index = SPLITS.index(split)
        valid_mask = np.asarray(hybrid_data["valid"], dtype=bool)
        hybrid_indices = np.flatnonzero(
            valid_mask & (np.asarray(hybrid_data["splits"]) == split_index)
        )
        hybrid_labels = np.asarray(hybrid_data["targets"][hybrid_indices], dtype=np.int64)
        selection = _sample_indices(hybrid_labels, max_samples, seed)
        hybrid_indices = hybrid_indices[selection]
        hybrid_labels = hybrid_labels[selection]
        started = time.perf_counter()
        predictions: list[np.ndarray] = []
        batch_size = int(config["hybrid"]["batch_size"])
        for begin in range(0, hybrid_indices.size, batch_size):
            batch = hybrid_indices[begin : begin + batch_size]
            predictions.append(
                _hybrid_predict(
                    hybrid_model,
                    np.asarray(hybrid_data["mfcc"][batch]),
                    np.asarray(hybrid_data["mel"][batch]),
                )
            )
        predicted = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.int64)
        elapsed = time.perf_counter() - started
        valid_available = int(valid_mask[np.asarray(hybrid_data["splits"]) == split_index].sum())
    else:
        selected_rows = _stratified_limit(
            manifest_rows[split],
            max_samples,
            seed + SPLITS.index(split),
        )
        extracted = list(_iter_manifest_features(selected_rows, config))
        hybrid_labels = np.asarray(
            [LABEL_TO_ID[label] for _, _, _, label in extracted],
            dtype=np.int64,
        )
        mfcc = np.stack([item[1] for item in extracted]) if extracted else np.empty((0, int(feature_config["n_mfcc"]) * 2), dtype=np.float32)
        mel = np.stack([item[2] for item in extracted]) if extracted else np.empty((0, int(feature_config["n_mels"]), int(feature_config["mel_frames"])), dtype=np.float32)
        started = time.perf_counter()
        predictions = [
            _hybrid_predict(hybrid_model, mfcc[begin : begin + int(config["hybrid"]["batch_size"])], mel[begin : begin + int(config["hybrid"]["batch_size"])])
            for begin in range(0, hybrid_labels.size, int(config["hybrid"]["batch_size"]))
        ]
        predicted = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.int64)
        elapsed = time.perf_counter() - started
        valid_available = int(hybrid_labels.size)

    hybrid_result = _binary_metrics(hybrid_labels, predicted)
    hybrid_result["sample_counts"] = {
        "manifest_rows_in_split": len(manifest_rows[split]),
        "valid_windows_available": valid_available,
        "evaluated_labeled_windows": int(hybrid_labels.size),
        "unlabeled_windows": 0,
    }
    hybrid_result["inference_timing"] = _timing(elapsed, int(hybrid_labels.size))
    model_results["hybrid"] = hybrid_result

    return {
        "split": split,
        "label_order": [{"id": 0, "name": LABELS[0]}, {"id": 1, "name": LABELS[1]}],
        "feature_cache": {
            "baseline_used": baseline_cache_hit,
            "baseline_path": str(baseline_cache_path),
            "hybrid_used": hybrid_data is not None,
            "hybrid_path": str(hybrid_cache_path),
        },
        "models": model_results,
    }


def _iter_manifest_features(
    rows: list[dict[str, str]],
    config: dict[str, Any],
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    audio_config = config["audio"]
    feature_config = config["features"]
    sample_rate = int(audio_config["sample_rate"])
    window_samples = int(round(sample_rate * float(audio_config["window_seconds"])))
    current_path: str | None = None
    audio: np.ndarray | None = None
    for row in rows:
        if row["path"] != current_path:
            audio = load_audio(row["path"], sample_rate)
            current_path = row["path"]
        if audio is None:
            raise RuntimeError(f"Audio load failed for {row['path']}")
        start = int(round(float(row["start_seconds"]) * sample_rate))
        window = audio[start : start + window_samples]
        if window.size != window_samples:
            continue
        analyzed = analyze_window(
            window,
            sample_rate=sample_rate,
            silence_threshold=float(audio_config["silence_rms_threshold"]),
            low_hz=float(audio_config["bandpass_low_hz"]),
            high_hz=float(audio_config["bandpass_high_hz"]),
        )
        if analyzed.status.value != "OK":
            continue
        mfcc, mel = extract_feature_pair(
            analyzed.waveform,
            sample_rate=sample_rate,
            n_mfcc=int(feature_config["n_mfcc"]),
            n_mels=int(feature_config["n_mels"]),
            frames=int(feature_config["mel_frames"]),
            n_fft=int(feature_config["n_fft"]),
            hop_length=int(feature_config["hop_length"]),
        )
        filtered_rms = float(np.sqrt(np.mean(np.square(analyzed.waveform, dtype=np.float64))))
        baseline = np.concatenate(
            (
                mfcc,
                np.asarray(
                    [analyzed.rms, filtered_rms, band_power_log10(analyzed.waveform, sample_rate)],
                    dtype=np.float32,
                ),
            )
        )
        yield baseline, mfcc, mel, row["label"]


def _noise_source_labels(
    manifest_rows: dict[str, list[dict[str, str]]],
) -> dict[str, set[str]]:
    labels: dict[str, set[str]] = defaultdict(set)
    for row in manifest_rows["test"]:
        labels[row["source_id"].rsplit("/", 1)[-1]].add(row["label"])
    return labels


def _noise_label(
    path: Path,
    source_labels: dict[str, set[str]],
) -> tuple[int | None, str]:
    match = re.match(r"^(.*)_\d+$", path.stem)
    if not match:
        return None, "filename_has_no_generated_index_suffix"
    candidates = source_labels.get(match.group(1), set())
    if len(candidates) != 1:
        return None, "no_unique_test_source_id_match" if not candidates else "ambiguous_test_source_id_match"
    return LABEL_TO_ID[next(iter(candidates))], "manifest_test_source_id"


def _ordered_noise_files(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    groups: dict[int | None, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["label_id"]].append(record)
    for group in groups.values():
        rng.shuffle(group)
    order = [label for label in (0, 1, None) if groups[label]]
    result: list[dict[str, Any]] = []
    while any(groups[label] for label in order):
        for label in order:
            if groups[label]:
                result.append(groups[label].pop())
    return result


def _evaluate_noise(
    noise_dir: Path,
    max_samples: int | None,
    seed: int,
    config: dict[str, Any],
    source_labels: dict[str, set[str]],
    baseline_models: dict[str, Any],
    hybrid_model: HiveHybrid,
) -> dict[str, Any]:
    files = sorted(path for path in noise_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"No WAV files found under noise directory: {noise_dir}")
    records: list[dict[str, Any]] = []
    unmatched: list[dict[str, str]] = []
    for path in files:
        label_id, reason = _noise_label(path, source_labels)
        relative = str(path.resolve())
        record = {"path": path, "label_id": label_id, "label_source": reason}
        records.append(record)
        if label_id is None:
            unmatched.append({"path": relative, "reason": reason})

    audio_config = config["audio"]
    feature_config = config["features"]
    sample_rate = int(audio_config["sample_rate"])
    window_samples = int(round(sample_rate * float(audio_config["window_seconds"])))
    batch_size = int(config["hybrid"]["batch_size"])
    batch_baseline: list[np.ndarray] = []
    batch_mfcc: list[np.ndarray] = []
    batch_mel: list[np.ndarray] = []
    batch_labels: list[int] = []
    actual: list[int] = []
    predictions: dict[str, list[int]] = {name: [] for name in (*BASELINE_MODELS, "hybrid")}
    inference_seconds = {name: 0.0 for name in predictions}
    stats = {
        "selected_files": 0,
        "attempted_windows": 0,
        "valid_windows": 0,
        "invalid_silent_windows": 0,
        "files_without_complete_windows": 0,
        "labeled_valid_windows": 0,
        "unlabeled_valid_windows": 0,
    }
    preparation_seconds = 0.0

    def run_batch() -> None:
        if not batch_baseline:
            return
        x = np.stack(batch_baseline)
        y = np.asarray(batch_labels, dtype=np.int64)
        for name, model in baseline_models.items():
            started = time.perf_counter()
            batch_prediction = np.asarray(
                [LABEL_TO_ID[str(label)] for label in model.predict(x)],
                dtype=np.int64,
            )
            inference_seconds[name] += time.perf_counter() - started
            predictions[name].extend(batch_prediction.tolist())
        started = time.perf_counter()
        hybrid_prediction = _hybrid_predict(
            hybrid_model,
            np.stack(batch_mfcc),
            np.stack(batch_mel),
        )
        inference_seconds["hybrid"] += time.perf_counter() - started
        predictions["hybrid"].extend(hybrid_prediction.tolist())
        actual.extend(y.tolist())
        batch_baseline.clear()
        batch_mfcc.clear()
        batch_mel.clear()
        batch_labels.clear()

    ordered = _ordered_noise_files(records, seed)
    for record in ordered:
        if max_samples is not None and stats["attempted_windows"] >= max_samples:
            break
        stats["selected_files"] += 1
        audio_started = time.perf_counter()
        audio = load_audio(record["path"], sample_rate)
        windows = slice_windows(audio, window_samples)
        preparation_seconds += time.perf_counter() - audio_started
        if not windows:
            stats["files_without_complete_windows"] += 1
            continue
        for window in windows:
            if max_samples is not None and stats["attempted_windows"] >= max_samples:
                break
            stats["attempted_windows"] += 1
            feature_started = time.perf_counter()
            analyzed = analyze_window(
                window,
                sample_rate=sample_rate,
                silence_threshold=float(audio_config["silence_rms_threshold"]),
                low_hz=float(audio_config["bandpass_low_hz"]),
                high_hz=float(audio_config["bandpass_high_hz"]),
            )
            if analyzed.status.value != "OK":
                stats["invalid_silent_windows"] += 1
                preparation_seconds += time.perf_counter() - feature_started
                continue
            mfcc, mel = extract_feature_pair(
                analyzed.waveform,
                sample_rate=sample_rate,
                n_mfcc=int(feature_config["n_mfcc"]),
                n_mels=int(feature_config["n_mels"]),
                frames=int(feature_config["mel_frames"]),
                n_fft=int(feature_config["n_fft"]),
                hop_length=int(feature_config["hop_length"]),
            )
            filtered_rms = float(np.sqrt(np.mean(np.square(analyzed.waveform, dtype=np.float64))))
            baseline_features = np.concatenate(
                (
                    mfcc,
                    np.asarray(
                        [analyzed.rms, filtered_rms, band_power_log10(analyzed.waveform, sample_rate)],
                        dtype=np.float32,
                    ),
                )
            )
            preparation_seconds += time.perf_counter() - feature_started
            batch_baseline.append(baseline_features)
            batch_mfcc.append(mfcc)
            batch_mel.append(mel)
            label_id = record["label_id"]
            batch_labels.append(-1 if label_id is None else label_id)
            stats["valid_windows"] += 1
            if label_id is None:
                stats["unlabeled_valid_windows"] += 1
            else:
                stats["labeled_valid_windows"] += 1
            if len(batch_baseline) >= batch_size:
                run_batch()
    run_batch()

    actual_array = np.asarray(actual, dtype=np.int64)
    model_results: dict[str, Any] = {}
    for name, predicted_values in predictions.items():
        predicted_array = np.asarray(predicted_values, dtype=np.int64)
        labeled_mask = actual_array >= 0
        result = _binary_metrics(actual_array[labeled_mask], predicted_array[labeled_mask])
        result["sample_counts"] = {
            "valid_windows_inferred": int(predicted_array.size),
            "evaluated_labeled_windows": int(labeled_mask.sum()),
            "unlabeled_windows": int(predicted_array.size - labeled_mask.sum()),
        }
        result["predicted_counts_all_windows"] = {
            ID_TO_LABEL[label_id]: int(np.sum(predicted_array == label_id))
            for label_id in (0, 1)
        }
        result["inference_timing"] = _timing(
            inference_seconds[name],
            int(predicted_array.size),
        )
        model_results[name] = result

    return {
        "directory": str(noise_dir.resolve()),
        "snr_db": (
            int(match.group(1))
            if (match := re.search(r"snr_(\d+)$", noise_dir.name))
            else None
        ),
        "file_count": len(files),
        "mapped_file_count": sum(record["label_id"] is not None for record in records),
        "unmatched_file_count": len(unmatched),
        "unmatched_or_unlabeled_files": unmatched,
        "label_mapping": {
            "sidecar_csv_found": any(noise_dir.rglob("*.csv")),
            "method": "strip generated trailing _<index> and require one matching test-split manifest source_id basename",
            "unmatched_policy": "retain predictions without ground-truth metrics; never infer a class",
        },
        "sample_counts": stats,
        "feature_extraction_wall_clock_seconds": preparation_seconds,
        "models": model_results,
    }


def evaluate(
    manifest: Path = MANIFEST_PATH,
    split: str = "test",
    noise_dir: Path | None = ROOT / "data" / "interim" / "noise_eval" / "snr_15",
    max_samples: int | None = None,
    output: Path = ROOT / "outputs" / "noise_eval_metrics.json",
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(f"--split must be one of: {', '.join(SPLITS)}")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("--max-samples must be positive.")
    config = _load_config()
    rows_by_split = load_rows(manifest)
    baseline_data, baseline_cache_hit, baseline_cache_path = _load_baseline_data(
        manifest, rows_by_split, config
    )
    hybrid_data, hybrid_cache_path = _load_hybrid_data(manifest, rows_by_split, config)
    baseline_models, hybrid_model = _load_models()
    seed = int(config["data"]["random_seed"])

    report: dict[str, Any] = {
        "device": "cpu",
        "manifest": str(manifest.resolve()),
        "max_samples_per_evaluation": max_samples,
        "label_order": [{"id": 0, "name": LABELS[0]}, {"id": 1, "name": LABELS[1]}],
        "rate_positive_label": LABELS[1],
        "checkpoints": {
            "svc": str((ROOT / "checkpoints" / "baseline_svc.joblib").resolve()),
            "random_forest": str((ROOT / "checkpoints" / "baseline_random_forest.joblib").resolve()),
            "hybrid": str((ROOT / "checkpoints" / "hybrid_best.pt").resolve()),
        },
        "evaluations": {
            "clean": _evaluate_clean(
                split,
                max_samples,
                seed,
                baseline_models,
                hybrid_model,
                baseline_data,
                baseline_cache_hit,
                baseline_cache_path,
                hybrid_data,
                hybrid_cache_path,
                rows_by_split,
                config,
            )
        },
    }
    if noise_dir is not None:
        if not noise_dir.is_dir():
            raise FileNotFoundError(f"Noise directory not found: {noise_dir}")
        report["evaluations"]["noise_stress"] = _evaluate_noise(
            noise_dir,
            max_samples,
            seed,
            config,
            _noise_source_labels(rows_by_split),
            baseline_models,
            hybrid_model,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Evaluation metrics saved to {output.resolve()}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument(
        "--noise-dir",
        type=Path,
        default=ROOT / "data" / "interim" / "noise_eval" / "snr_15",
    )
    parser.add_argument("--skip-noise", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "noise_eval_metrics.json",
    )
    args = parser.parse_args()
    evaluate(
        manifest=args.manifest,
        split=args.split,
        noise_dir=None if args.skip_noise else args.noise_dir,
        max_samples=args.max_samples,
        output=args.output,
    )


if __name__ == "__main__":
    main()

"""Train tabular queen-presence baselines and an Isolation Forest drift scorer."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dsp import SAMPLE_RATE, VigorProxyScaler, analyze_window, band_power_log10, load_audio
from src.features import extract_mfcc_stats
from src.prepare_data import MANIFEST_PATH, ROOT


def load_rows(manifest: Path = MANIFEST_PATH) -> dict[str, list[dict[str, str]]]:
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}. Run python -m src.prepare_data first.")
    result: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    with manifest.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["category"] in {"queen_present", "queen_absent"} and row["split"] in result:
                result[row["split"]].append(row)
    return result


def extract_rows(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vectors: list[np.ndarray] = []
    labels: list[str] = []
    vigor_values: list[float] = []
    for row in rows:
        audio = load_audio(row["path"])
        start = int(float(row["start_seconds"]) * SAMPLE_RATE)
        window = audio[start : start + int(5 * SAMPLE_RATE)]
        if window.size != int(5 * SAMPLE_RATE):
            continue
        analyzed = analyze_window(window)
        if analyzed.status.value != "OK":
            continue
        vectors.append(extract_mfcc_stats(analyzed.waveform))
        labels.append(row["label"])
        vigor_values.append(band_power_log10(analyzed.waveform))
    if not vectors:
        raise ValueError("No valid queen-presence training examples; inspect the manifest and audio.")
    return np.vstack(vectors), np.asarray(labels), np.asarray(vigor_values)


def _metrics(model, x: np.ndarray, y: np.ndarray) -> dict:
    predictions = model.predict(x)
    labels = sorted(set(y) | set(predictions))
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=labels).tolist(),
        "labels": labels,
    }


def train() -> dict:
    rows = load_rows()
    x_train, y_train, vigor_train = extract_rows(rows["train"])
    vigor_scaler = VigorProxyScaler().fit(vigor_train)
    root = ROOT
    (root / "checkpoints").mkdir(exist_ok=True)
    (root / "outputs").mkdir(exist_ok=True)

    candidates = {
        "svc": make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=42)),
        "random_forest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
        ),
    }
    report: dict = {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        joblib.dump(model, root / "checkpoints" / f"baseline_{name}.joblib")
        report[name] = {}
        for split_name in ("train", "val", "test"):
            if not rows[split_name]:
                report[name][split_name] = {"status": "no examples"}
                continue
            x_split, y_split, _ = extract_rows(rows[split_name])
            report[name][split_name] = _metrics(model, x_split, y_split)

    healthy = x_train[y_train == "queen_present"]
    if healthy.shape[0] < 2:
        raise ValueError("At least two queen-present training windows are needed for IsolationForest.")
    drift_model = IsolationForest(contamination="auto", random_state=42)
    drift_model.fit(healthy)
    joblib.dump(drift_model, root / "checkpoints" / "isolation_forest.joblib")
    joblib.dump(vigor_scaler, root / "checkpoints" / "vigor_proxy_scaler.joblib")
    with (root / "outputs" / "baseline_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    train()

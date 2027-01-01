"""Cached 2D-CNN/MLP training; default 25 epochs are never implied by a smoke run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.dsp import analyze_window, load_audio
from src.features import extract_feature_pair
from src.prepare_data import MANIFEST_PATH, ROOT
from src.train_baseline import SPLITS, _stratified_limit, load_rows


def _log(message: str) -> None:
    print(message, flush=True)


class HiveHybrid(nn.Module):
    def __init__(
        self,
        mfcc_features: int = 40,
        dropout: float = 0.35,
        n_mels: int = 128,
        mel_frames: int = 128,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.mel_frames = mel_frames
        self.conv_blocks = nn.Sequential(
            nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2)),
            nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2)),
            nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2)),
            nn.Sequential(nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2)),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.mfcc_branch = nn.Sequential(nn.Linear(mfcc_features, 64), nn.ReLU())
        self.classifier = nn.Sequential(
            nn.Linear(96 * 4 * 4 + 64, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, mel: torch.Tensor, mfcc: torch.Tensor) -> torch.Tensor:
        convolution = self.pool(self.conv_blocks(mel)).flatten(1)
        tabular = self.mfcc_branch(mfcc)
        return self.classifier(torch.cat((convolution, tabular), dim=1))


class CachedDataset(Dataset):
    def __init__(self, cache: dict[str, np.ndarray], indices: np.ndarray) -> None:
        self.mel = cache["mel"]
        self.mfcc = cache["mfcc"]
        self.targets = cache["targets"]
        self.indices = indices

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        mel = torch.from_numpy(np.array(self.mel[index], dtype=np.float32, copy=True)).unsqueeze(0)
        mfcc = torch.from_numpy(np.array(self.mfcc[index], dtype=np.float32, copy=True))
        target = torch.tensor([float(self.targets[index])], dtype=torch.float32)
        return mel, mfcc, target


def _selected_rows(
    manifest: Path,
    max_train_samples: int | None,
    max_eval_samples: int | None,
    seed: int,
) -> tuple[list[dict[str, str]], np.ndarray]:
    grouped = load_rows(manifest)
    selected = {
        split: _stratified_limit(
            grouped[split],
            max_train_samples if split == "train" else max_eval_samples,
            seed + index,
        )
        for index, split in enumerate(SPLITS)
    }
    rows = [row for split in SPLITS for row in selected[split]]
    split_ids = np.concatenate(
        [np.full(len(selected[split]), index, dtype=np.uint8) for index, split in enumerate(SPLITS)]
    )
    return rows, split_ids


def _cache_key(manifest: Path, config: dict, rows: list[dict[str, str]]) -> str:
    digest = hashlib.sha256(manifest.read_bytes())
    digest.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for row in rows:
        digest.update(f"{row['split']}\0{row['path']}\0{row['start_seconds']}\0{row['label']}\n".encode("utf-8"))
    return digest.hexdigest()[:20]


def _load_or_extract_features(
    manifest: Path,
    rows: list[dict[str, str]],
    split_ids: np.ndarray,
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], Path, bool, float]:
    audio_config = config["audio"]
    feature_config = config["features"]
    n_mels = int(feature_config["n_mels"])
    mel_frames = int(feature_config["mel_frames"])
    n_mfcc = int(feature_config["n_mfcc"])
    key = _cache_key(manifest, config, rows)
    cache_dir = ROOT / "data" / "interim" / "features_hybrid" / key
    cache_dir.mkdir(parents=True, exist_ok=True)
    final = {name: cache_dir / f"{name}.npy" for name in ("mel", "mfcc", "targets", "splits", "valid")}
    metadata_path = cache_dir / "metadata.json"
    started = time.perf_counter()
    if metadata_path.is_file() and all(path.is_file() for path in final.values()):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("rows") == len(rows) and metadata.get("manifest") == str(manifest.resolve()):
            cache = {name: np.load(path, mmap_mode="r", allow_pickle=False) for name, path in final.items()}
            return cache, cache_dir, True, time.perf_counter() - started

    shapes = {
        "mel": (len(rows), n_mels, mel_frames),
        "mfcc": (len(rows), n_mfcc * 2),
        "targets": (len(rows),),
        "splits": (len(rows),),
        "valid": (len(rows),),
    }
    temporary = {name: cache_dir / f"{name}.tmp.npy" for name in final}
    arrays = {
        "mel": np.lib.format.open_memmap(temporary["mel"], mode="w+", dtype=np.float32, shape=shapes["mel"]),
        "mfcc": np.lib.format.open_memmap(temporary["mfcc"], mode="w+", dtype=np.float32, shape=shapes["mfcc"]),
        "targets": np.lib.format.open_memmap(temporary["targets"], mode="w+", dtype=np.int8, shape=shapes["targets"]),
        "splits": np.lib.format.open_memmap(temporary["splits"], mode="w+", dtype=np.uint8, shape=shapes["splits"]),
        "valid": np.lib.format.open_memmap(temporary["valid"], mode="w+", dtype=np.bool_, shape=shapes["valid"]),
    }
    sample_rate = int(audio_config["sample_rate"])
    window_samples = int(round(sample_rate * float(audio_config["window_seconds"])))
    current_path: str | None = None
    audio = None
    for index, row in enumerate(rows):
        if row["path"] != current_path:
            audio = load_audio(row["path"], sample_rate)
            current_path = row["path"]
        start = int(round(float(row["start_seconds"]) * sample_rate))
        window = audio[start : start + window_samples]
        arrays["targets"][index] = int(row["label"] == "queen_absent")
        arrays["splits"][index] = split_ids[index]
        arrays["valid"][index] = False
        if window.size == window_samples:
            analyzed = analyze_window(
                window,
                sample_rate=sample_rate,
                silence_threshold=float(audio_config["silence_rms_threshold"]),
                low_hz=float(audio_config["bandpass_low_hz"]),
                high_hz=float(audio_config["bandpass_high_hz"]),
            )
            if analyzed.status.value == "OK":
                mfcc, mel = extract_feature_pair(
                    analyzed.waveform,
                    sample_rate=sample_rate,
                    n_mfcc=n_mfcc,
                    n_mels=n_mels,
                    frames=mel_frames,
                    n_fft=int(feature_config["n_fft"]),
                    hop_length=int(feature_config["hop_length"]),
                )
                arrays["mfcc"][index] = mfcc
                arrays["mel"][index] = mel
                arrays["valid"][index] = True
        if (index + 1) % 250 == 0 or index + 1 == len(rows):
            _log(f"  cached hybrid features {index + 1}/{len(rows)}")
    for array in arrays.values():
        array.flush()
    del array
    arrays.clear()
    for name in final:
        os.replace(temporary[name], final[name])
    metadata_path.write_text(
        json.dumps({"rows": len(rows), "manifest": str(manifest.resolve()), "cache_key": key}, indent=2),
        encoding="utf-8",
    )
    cache = {name: np.load(path, mmap_mode="r", allow_pickle=False) for name, path in final.items()}
    return cache, cache_dir, False, time.perf_counter() - started


def _metrics(model: HiveHybrid, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    actual: list[int] = []
    predicted: list[int] = []
    with torch.no_grad():
        for mel, mfcc, target in loader:
            probabilities = model(mel.to(device), mfcc.to(device)).cpu().numpy().reshape(-1)
            actual.extend(target.numpy().reshape(-1).astype(int).tolist())
            predicted.extend((probabilities >= 0.5).astype(int).tolist())
    if not actual:
        raise ValueError("Evaluation split has no valid windows.")
    return {
        "sample_count": len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "labels": ["queen_present", "queen_absent"],
    }


def train(
    manifest: Path = MANIFEST_PATH,
    epochs: int | None = None,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> dict[str, Any]:
    with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    model_config = config["hybrid"]
    audio_config = config["audio"]
    feature_config = config["features"]
    seed = int(config["data"]["random_seed"])
    torch.manual_seed(seed)
    selected_epochs = int(model_config["epochs"] if epochs is None else epochs)
    if selected_epochs <= 0:
        raise ValueError("--epochs must be positive.")
    rows, split_ids = _selected_rows(manifest, max_train_samples, max_eval_samples, seed)
    _log(f"Preparing cached hybrid features for {len(rows)} selected windows")
    cache, cache_dir, cache_hit, feature_seconds = _load_or_extract_features(
        manifest, rows, split_ids, config
    )
    _log(
        f"[time] hybrid feature extraction/cache: {feature_seconds:.3f}s "
        f"(cache {'hit' if cache_hit else 'miss'})"
    )
    valid = np.asarray(cache["valid"], dtype=bool)
    split_values = np.asarray(cache["splits"])
    indices = {
        split: np.flatnonzero(valid & (split_values == index))
        for index, split in enumerate(SPLITS)
    }
    if indices["train"].size == 0 or indices["val"].size == 0:
        raise ValueError("Hybrid training needs valid train and validation rows.")
    train_targets = np.asarray(cache["targets"][indices["train"]], dtype=np.int64)
    positive = int(np.sum(train_targets == 1))
    negative = int(np.sum(train_targets == 0))
    if positive == 0 or negative == 0:
        raise ValueError("Hybrid training requires both queen-present and queen-absent samples.")
    pos_weight = negative / positive

    datasets = {split: CachedDataset(cache, selected) for split, selected in indices.items() if selected.size}
    batch_size = int(model_config["batch_size"])
    loaders = {
        split: DataLoader(dataset, batch_size=batch_size, shuffle=split == "train", num_workers=0)
        for split, dataset in datasets.items()
    }
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    _log(f"Device: {device}" + (" (CUDA unavailable; explicitly using CPU)" if not cuda_available else ""))
    model = HiveHybrid(
        mfcc_features=2 * int(feature_config["n_mfcc"]),
        dropout=float(model_config["dropout"]),
        n_mels=int(feature_config["n_mels"]),
        mel_frames=int(feature_config["mel_frames"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(model_config["learning_rate"]))
    checkpoint = ROOT / "checkpoints" / "hybrid_best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    training_started = time.perf_counter()

    for epoch in range(selected_epochs):
        epoch_started = time.perf_counter()
        model.train()
        loss_total = 0.0
        for mel, mfcc, target in loaders["train"]:
            mel, mfcc, target = mel.to(device), mfcc.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            probability = model(mel, mfcc)
            weights = torch.where(target > 0.5, pos_weight, 1.0)
            loss = (nn.functional.binary_cross_entropy(probability, target, reduction="none") * weights).mean()
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item()) * len(target)
        train_loss = loss_total / len(datasets["train"])

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for mel, mfcc, target in loaders["val"]:
                mel, mfcc, target = mel.to(device), mfcc.to(device), target.to(device)
                probability = model(mel, mfcc)
                weights = torch.where(target > 0.5, pos_weight, 1.0)
                loss = (
                    nn.functional.binary_cross_entropy(probability, target, reduction="none") * weights
                ).mean()
                validation_loss += float(loss.item()) * len(target)
        validation_loss /= len(datasets["val"])
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mfcc_features": 2 * int(feature_config["n_mfcc"]),
                    "n_mels": int(feature_config["n_mels"]),
                    "mel_frames": int(feature_config["mel_frames"]),
                    "dropout": float(model_config["dropout"]),
                    "positive_label": "queen_absent",
                    "validation_loss": best_loss,
                    "device": str(device),
                },
                checkpoint,
            )
        _log(
            f"[time] epoch {epoch + 1}/{selected_epochs}: {time.perf_counter() - epoch_started:.3f}s "
            f"(train_loss={train_loss:.5f}, val_loss={validation_loss:.5f})"
        )

    training_seconds = time.perf_counter() - training_started
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    test_metrics = _metrics(model, loaders.get("test", loaders["val"]), device)
    report = {
        "manifest": str(manifest.resolve()),
        "epochs": selected_epochs,
        "device": str(device),
        "cache_path": str(cache_dir.resolve()),
        "cache_hit": cache_hit,
        "feature_extraction_seconds": feature_seconds,
        "training_seconds": training_seconds,
        "train_samples": int(indices["train"].size),
        "validation_samples": int(indices["val"].size),
        "test": test_metrics,
        "best_validation_loss": best_loss,
        "checkpoint": str(checkpoint.resolve()),
        "config": {
            "batch_size": batch_size,
            "learning_rate": float(model_config["learning_rate"]),
            "dropout": float(model_config["dropout"]),
            "n_mels": int(feature_config["n_mels"]),
            "mel_frames": int(feature_config["mel_frames"]),
            "sample_rate": int(audio_config["sample_rate"]),
        },
    }
    output = ROOT / "outputs" / "hybrid_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"[time] hybrid training total: {training_seconds:.3f}s")
    _log(f"Hybrid metrics saved to {output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    args = parser.parse_args()
    train(args.manifest, args.epochs, args.max_train_samples, args.max_eval_samples)


if __name__ == "__main__":
    main()

"""Train a two-branch 2D-CNN/MLP queen-presence classifier."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.dsp import SAMPLE_RATE, analyze_window, load_audio
from src.features import extract_feature_pair
from src.prepare_data import MANIFEST_PATH, ROOT
from src.train_baseline import load_rows


class HiveHybrid(nn.Module):
    def __init__(self, mfcc_features: int = 40, dropout: float = 0.35) -> None:
        super().__init__()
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


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.examples: list[tuple[np.ndarray, np.ndarray, float]] = []
        for row in rows:
            audio = load_audio(row["path"])
            start = int(float(row["start_seconds"]) * SAMPLE_RATE)
            window = audio[start : start + 5 * SAMPLE_RATE]
            if window.size != 5 * SAMPLE_RATE:
                continue
            analyzed = analyze_window(window)
            if analyzed.status.value != "OK":
                continue
            mfcc, mel = extract_feature_pair(analyzed.waveform)
            self.examples.append((mel[None, :, :], mfcc, float(row["label"] == "queen_absent")))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mel, mfcc, target = self.examples[index]
        return (
            torch.from_numpy(mel),
            torch.from_numpy(mfcc),
            torch.tensor([target], dtype=torch.float32),
        )


def evaluate(model: HiveHybrid, loader: DataLoader, device: torch.device) -> tuple[float, dict]:
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    with torch.no_grad():
        for mel, mfcc, target in loader:
            probabilities = model(mel.to(device), mfcc.to(device)).cpu().numpy().reshape(-1)
            targets.extend(target.numpy().reshape(-1).astype(int).tolist())
            predictions.extend((probabilities >= 0.5).astype(int).tolist())
    if not targets:
        raise ValueError("The requested evaluation split has no valid audio windows.")
    report = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
        "labels": ["queen_present", "queen_absent"],
    }
    return report["macro_f1"], report


def train() -> dict:
    config_path = ROOT / "configs" / "config.yaml"
    import yaml

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)["hybrid"]
    rows = load_rows(MANIFEST_PATH)
    datasets = {name: ManifestDataset(rows[name]) for name in ("train", "val", "test")}
    if len(datasets["train"]) == 0 or len(datasets["val"]) == 0:
        raise ValueError("Hybrid training requires valid train and validation windows.")
    loaders = {
        name: DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=name == "train")
        for name, dataset in datasets.items()
        if len(dataset) > 0
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HiveHybrid(dropout=float(config["dropout"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    loss_fn = nn.BCELoss()
    checkpoint = ROOT / "checkpoints" / "hybrid_best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for _ in range(int(config["epochs"])):
        model.train()
        for mel, mfcc, target in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(mel.to(device), mfcc.to(device))
            loss = loss_fn(prediction, target.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for mel, mfcc, target in loaders["val"]:
                validation_loss += float(
                    loss_fn(model(mel.to(device), mfcc.to(device)), target.to(device)).item()
                ) * len(target)
        validation_loss /= len(datasets["val"])
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mfcc_features": 40,
                    "dropout": float(config["dropout"]),
                    "positive_label": "queen_absent",
                    "validation_loss": best_loss,
                },
                checkpoint,
            )

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    _, report = evaluate(model, loaders.get("test", loaders["val"]), device)
    print(report)
    return report


if __name__ == "__main__":
    train()

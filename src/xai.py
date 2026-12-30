"""Grad-CAM visualization for the hybrid model's final convolutional block."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import cm
from matplotlib import pyplot as plt

from src.train_hybrid import HiveHybrid


def grad_cam(model: HiveHybrid, mel: np.ndarray, mfcc: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
    model = model.to(device)
    model.eval()
    captured: dict[str, torch.Tensor] = {}
    layer = model.conv_blocks[-1]

    def capture(_module, _inputs, output):
        captured["activation"] = output
        output.register_hook(lambda gradient: captured.__setitem__("gradient", gradient))

    handle = layer.register_forward_hook(capture)
    mel_tensor = torch.as_tensor(mel, dtype=torch.float32, device=device).reshape(1, 1, 128, 128)
    mfcc_tensor = torch.as_tensor(mfcc, dtype=torch.float32, device=device).reshape(1, -1)
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            score = model(mel_tensor, mfcc_tensor)[0, 0]
            score.backward()
        activation = captured["activation"]
        gradient = captured["gradient"]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(heatmap, size=(128, 128), mode="bilinear", align_corners=False)[0, 0]
        heatmap = heatmap.detach().cpu().numpy()
        maximum = float(heatmap.max())
        if maximum > 0:
            heatmap /= maximum
    finally:
        handle.remove()
    return heatmap


def grad_cam_overlay(mel: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    base = np.asarray(mel, dtype=np.float32)
    overlay = cm.get_cmap("jet")(np.asarray(heatmap, dtype=np.float32))[..., :3]
    blended = (1.0 - alpha) * base[..., None] + alpha * overlay
    return np.clip(blended, 0.0, 1.0)


def save_grad_cam_overlay(
    mel: np.ndarray,
    heatmap: np.ndarray,
    destination: str,
) -> None:
    image = grad_cam_overlay(mel, heatmap)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.imshow(image, origin="lower", aspect="auto")
    axis.set(title="Grad-CAM over normalized log-Mel spectrogram", xlabel="Time frame", ylabel="Mel bin")
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)

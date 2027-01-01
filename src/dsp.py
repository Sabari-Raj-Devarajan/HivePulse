"""Audio loading, windowing, filtering, and colony-vigor proxy utilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import gcd
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf
from scipy.integrate import trapezoid
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 5.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
SILENCE_RMS_THRESHOLD = 1e-4


class AudioStatus(str, Enum):
    OK = "OK"
    SILENT_INVALID = "SILENT_INVALID"


@dataclass(frozen=True)
class WindowAnalysis:
    status: AudioStatus
    waveform: np.ndarray
    rms: float


def load_audio(path: str | Path | BinaryIO, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load audio as mono float32 at the requested sample rate."""
    try:
        signal, source_rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        signal, _ = librosa.load(path, sr=sample_rate, mono=True)
        return np.asarray(signal, dtype=np.float32)
    mono = signal.mean(axis=1, dtype=np.float32)
    return resample_mono(mono, int(source_rate), sample_rate)


def resample_mono(signal: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if signal.ndim != 1:
        raise ValueError("Audio must be a mono vector or a samples-by-channels array.")
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    if source_rate == target_rate:
        return signal
    divisor = gcd(source_rate, target_rate)
    return resample_poly(signal, target_rate // divisor, source_rate // divisor).astype(np.float32)


def slice_windows(
    signal: np.ndarray,
    window_samples: int = WINDOW_SAMPLES,
    pad_final: bool = False,
) -> list[np.ndarray]:
    """Slice a signal into fixed-size windows, dropping the tail unless requested."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("Expected mono audio.")
    if window_samples <= 0:
        raise ValueError("window_samples must be positive.")
    windows = [
        signal[start : start + window_samples]
        for start in range(0, len(signal) - window_samples + 1, window_samples)
    ]
    remainder = len(signal) % window_samples
    if pad_final and remainder:
        tail = signal[len(signal) - remainder :]
        windows.append(np.pad(tail, (0, window_samples - remainder)).astype(np.float32))
    return windows


def analyze_window(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    silence_threshold: float = SILENCE_RMS_THRESHOLD,
    low_hz: float = 100.0,
    high_hz: float = 600.0,
) -> WindowAnalysis:
    """Reject invalid/silent windows, then apply the required Butterworth band-pass."""
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        return WindowAnalysis(AudioStatus.SILENT_INVALID, np.zeros(0, dtype=np.float32), 0.0)
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if not np.isfinite(rms) or rms < silence_threshold:
        return WindowAnalysis(AudioStatus.SILENT_INVALID, samples, rms)
    if low_hz <= 0 or high_hz <= low_hz or sample_rate <= 2 * high_hz:
        raise ValueError("Band-pass cutoffs must satisfy 0 < low < high < Nyquist.")
    sos = butter(4, (low_hz, high_hz), btype="bandpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, samples).astype(np.float32)
    return WindowAnalysis(AudioStatus.OK, filtered, rms)


def band_power_log10(waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Return log10 Welch power integrated over 100–600 Hz."""
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Expected a non-empty mono waveform.")
    frequencies, density = welch(samples, fs=sample_rate, nperseg=min(4096, samples.size))
    band = (frequencies >= 100) & (frequencies <= 600)
    if not band.any():
        raise ValueError("The sampled signal has no Welch bins in the requested band.")
    power = float(trapezoid(density[band], frequencies[band]))
    return float(np.log10(max(power, np.finfo(np.float64).tiny)))


@dataclass
class VigorProxyScaler:
    """Train-set percentile scaling for the spectral vigor proxy (not a bee count)."""

    lower: float | None = None
    upper: float | None = None

    def fit(self, log_band_powers: np.ndarray) -> "VigorProxyScaler":
        values = np.asarray(log_band_powers, dtype=np.float64).reshape(-1)
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError("Cannot fit the vigor proxy scaler without valid training values.")
        self.lower, self.upper = (float(x) for x in np.percentile(values, [5, 95]))
        return self

    def transform(self, log_band_powers: np.ndarray | float) -> np.ndarray:
        if self.lower is None or self.upper is None:
            raise RuntimeError("Fit the vigor proxy scaler on training data first.")
        values = np.asarray(log_band_powers, dtype=np.float64)
        span = self.upper - self.lower
        if span <= np.finfo(np.float64).eps:
            return np.full(values.shape, 50.0, dtype=np.float64)
        return np.clip((values - self.lower) / span * 100.0, 0.0, 100.0)


def add_white_noise_at_snr(signal: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Mix reproducible white noise at the requested signal-to-noise ratio."""
    samples = np.asarray(signal, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Signal must be a non-empty finite mono waveform.")
    signal_power = float(np.mean(np.square(samples, dtype=np.float64)))
    if signal_power <= 0:
        raise ValueError("Cannot add SNR-scaled noise to a silent signal.")
    noise = np.random.default_rng(seed).standard_normal(samples.size)
    noise_power = float(np.mean(noise**2))
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = noise * np.sqrt(target_noise_power / noise_power)
    return (samples + noise).astype(np.float32)


def write_audio(path: str | Path, signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, np.asarray(signal, dtype=np.float32), sample_rate)

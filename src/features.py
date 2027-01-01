"""MFCC tabular and fixed-size normalized log-Mel feature extraction."""

from __future__ import annotations

import numpy as np
import librosa
from scipy.ndimage import zoom

from src.dsp import SAMPLE_RATE, WINDOW_SAMPLES

N_MFCC = 20
N_MELS = 128
MEL_FRAMES = 128
N_FFT = 1024
HOP_LENGTH = 512


def _validate_waveform(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    signal = np.asarray(waveform, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Features require a non-empty mono waveform.")
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, received {sample_rate} Hz.")
    if signal.size != WINDOW_SAMPLES:
        raise ValueError(f"Expected a five-second window ({WINDOW_SAMPLES} samples).")
    return signal


def extract_mfcc_stats(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    signal = _validate_waveform(waveform, sample_rate)
    coefficients = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return np.concatenate((coefficients.mean(axis=1), coefficients.std(axis=1))).astype(np.float32)


def extract_log_mel(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    frames: int = MEL_FRAMES,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    signal = _validate_waveform(waveform, sample_rate)
    mel_power = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max)
    if log_mel.shape[1] != frames:
        log_mel = zoom(log_mel, (1.0, frames / log_mel.shape[1]), order=1)
        log_mel = log_mel[:, :frames]
    minimum = float(log_mel.min())
    span = float(log_mel.max() - minimum)
    normalized = (log_mel - minimum) / span if span > 1e-8 else np.zeros_like(log_mel)
    return normalized.astype(np.float32)


def extract_feature_pair(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_mels: int = N_MELS,
    frames: int = MEL_FRAMES,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    mfcc = extract_mfcc_stats(waveform, sample_rate, n_mfcc, n_fft, hop_length)
    mel = extract_log_mel(waveform, sample_rate, n_mels, frames, n_fft, hop_length)
    return mfcc, mel

"""Streamlit single-screen HivePulse demonstration."""

from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
import streamlit as st
import torch

from src.calibration import calibrated_score, create_profile, load_profile
from src.dsp import SAMPLE_RATE, WINDOW_SAMPLES, analyze_window, band_power_log10, resample_mono, slice_windows
from src.features import extract_feature_pair, extract_mfcc_stats
from src.prepare_data import ROOT
from src.train_hybrid import HiveHybrid
from src.xai import grad_cam, grad_cam_overlay


def _load_hybrid() -> tuple[HiveHybrid | None, str]:
    checkpoint = ROOT / "checkpoints" / "hybrid_best.pt"
    if not checkpoint.is_file():
        return None, "Hybrid model checkpoint is not trained."
    try:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = HiveHybrid(mfcc_features=int(data.get("mfcc_features", 40)), dropout=float(data.get("dropout", 0.35)))
        model.load_state_dict(data["model_state_dict"])
        model.eval()
        return model, ""
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return None, f"Could not load hybrid checkpoint: {error}"


def _read_uploaded_audio(upload) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(io.BytesIO(upload.getvalue()), dtype="float32", always_2d=False)
    return resample_mono(audio, int(sample_rate)), SAMPLE_RATE


def _anomaly_feature_vector(input_rms: float, filtered: np.ndarray, mfcc: np.ndarray) -> np.ndarray:
    filtered_rms = float(np.sqrt(np.mean(np.square(filtered, dtype=np.float64))))
    summary = np.asarray(
        [input_rms, filtered_rms, band_power_log10(filtered)],
        dtype=np.float32,
    )
    return np.concatenate((mfcc, summary)).astype(np.float32, copy=False)


def _score_window(
    model: HiveHybrid | None,
    window: np.ndarray,
) -> tuple[float | None, float | None, np.ndarray, np.ndarray, np.ndarray]:
    analyzed = analyze_window(window)
    if analyzed.status.value != "OK":
        raise ValueError("SILENT_INVALID")
    mfcc, mel = extract_feature_pair(analyzed.waveform)
    stress = None
    if model is not None:
        with torch.no_grad():
            stress = float(model(torch.from_numpy(mel[None, None]), torch.from_numpy(mfcc[None]))[0, 0])
    vigor_raw = band_power_log10(analyzed.waveform)
    anomaly_features = _anomaly_feature_vector(analyzed.rms, analyzed.waveform, mfcc)
    return stress, vigor_raw, mfcc, mel, anomaly_features


def _anomaly_score(vector: np.ndarray, detector) -> tuple[float | None, bool | None]:
    if detector is None:
        return None, None
    features = np.asarray(vector, dtype=np.float32)
    if features.ndim != 1:
        raise ValueError(f"IsolationForest needs one 1D feature vector; received shape {features.shape}.")
    expected = getattr(detector, "n_features_in_", None)
    if expected is not None and features.size != int(expected):
        raise ValueError(
            f"IsolationForest expects {int(expected)} features but the app supplied {features.size}. "
            "Build the vector with 40 MFCC mean/std values plus input RMS, filtered RMS, "
            "and log10 Welch band power (100-600 Hz)."
        )
    if not np.isfinite(features).all():
        raise ValueError("IsolationForest features must all be finite.")
    batch = features.reshape(1, -1)
    score = float(-detector.score_samples(batch)[0])
    return score, bool(detector.predict(batch)[0] < 0)


def _demo_options() -> tuple[list[tuple[str, bytes]], list[tuple[str, bytes]]]:
    clips: list[tuple[str, bytes]] = []
    directory = ROOT / "demo_clips"
    for path in sorted(directory.glob("*.wav")):
        clips.append((path.name, path.read_bytes()))
    if clips:
        return clips, []
    count = 30 * SAMPLE_RATE
    silence = np.zeros(count, dtype=np.float32)
    noisy = np.random.default_rng(42).normal(0, 0.03, count).astype(np.float32)
    fallbacks = []
    for name, signal in (("Generated silent test (30s)", silence), ("Generated noisy test (30s)", noisy)):
        buffer = io.BytesIO()
        sf.write(buffer, signal, SAMPLE_RATE, format="WAV")
        fallbacks.append((name, buffer.getvalue()))
    return [], fallbacks


def main() -> None:
    st.set_page_config(page_title="HivePulse", layout="wide")
    st.title("HivePulse | Beehive audio monitor")
    st.caption("Experimental acoustic indicators; the vigor value is a spectral proxy, not a bee count.")
    model, model_message = _load_hybrid()
    if model_message:
        st.info(model_message)
    detector_path = ROOT / "checkpoints" / "isolation_forest.joblib"
    detector = joblib.load(detector_path) if detector_path.is_file() else None

    uploaded = st.file_uploader("Upload a WAV recording", type=["wav"])
    microphone = st.audio_input("Record hive audio")
    clips, fallbacks = _demo_options()
    choices = clips or fallbacks
    selected_demo = st.selectbox("Or load a demo clip", ["None"] + [name for name, _ in choices])

    profile_paths = sorted((ROOT / "profiles").glob("*.json"))
    profile_names = {path.stem: path for path in profile_paths}
    selected_profile = st.selectbox("Hive baseline profile", ["None"] + list(profile_names))
    profile_upload = st.file_uploader("Or upload a baseline profile JSON", type=["json"])
    baseline_audio = st.file_uploader("Create profile from a 30-second WAV baseline (optional)", type=["wav"], key="baseline")
    hive_name = st.text_input("Hive name for new profile", value="hive_1")

    audio_upload = uploaded or microphone
    if selected_demo != "None":
        audio_bytes = dict(choices)[selected_demo]
    elif audio_upload is not None:
        audio_bytes = audio_upload.getvalue()
    else:
        st.info("Upload or record a WAV to view its analysis.")
        return

    try:
        audio, rate = _read_uploaded_audio(io.BytesIO(audio_bytes))
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not decode the audio: {error}")
        return
    if audio.size < WINDOW_SAMPLES:
        st.warning("Recording is shorter than one complete five-second analysis window.")
        return

    windows = slice_windows(audio, WINDOW_SAMPLES)
    valid: list[tuple[float | None, float, np.ndarray, np.ndarray, np.ndarray]] = []
    for window in windows:
        try:
            stress, vigor_raw, mfcc, mel, anomaly_features = _score_window(model, window)
            valid.append((stress, vigor_raw, mfcc, mel, anomaly_features))
        except ValueError as error:
            if str(error) == "SILENT_INVALID":
                st.warning("SILENT_INVALID: one or more five-second windows are silent or invalid.")
                continue
            raise
    if not valid:
        st.error("No valid five-second audio windows were available.")
        return

    raw_stress = None if model is None else float(np.mean([item[0] for item in valid if item[0] is not None]) * 100)
    anomaly_results = [_anomaly_score(item[4], detector) for item in valid]
    anomaly_scores = [score for score, _ in anomaly_results if score is not None]
    raw_anomaly = None if not anomaly_scores else float(np.mean(anomaly_scores))
    anomaly_flags = [flag for _, flag in anomaly_results if flag is not None]
    anomaly_flag = None if not anomaly_flags else any(anomaly_flags)
    vigor_scaler_path = ROOT / "checkpoints" / "vigor_proxy_scaler.joblib"
    if vigor_scaler_path.is_file():
        vigor_scaler = joblib.load(vigor_scaler_path)
        vigor = float(np.mean(vigor_scaler.transform([item[1] for item in valid])))
    else:
        vigor = float("nan")

    profile = None
    if profile_upload is not None:
        try:
            profile = json.loads(profile_upload.getvalue())
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            st.error(f"Invalid profile JSON: {error}")
    elif selected_profile != "None":
        profile = load_profile(profile_names[selected_profile])

    baseline_stress = baseline_anomaly = None
    if baseline_audio is not None:
        try:
            baseline_signal, _ = _read_uploaded_audio(baseline_audio)
            if model is None or detector is None:
                st.warning("Train the hybrid model and Isolation Forest before creating a score profile.")
            else:
                def stress_scorer(window: np.ndarray) -> float:
                    mfcc, mel = extract_feature_pair(window)
                    with torch.no_grad():
                        return float(
                            model(torch.from_numpy(mel[None, None]), torch.from_numpy(mfcc[None]))[0, 0]
                        )

                def anomaly_scorer(window: np.ndarray) -> float:
                    analyzed = analyze_window(window)
                    if analyzed.status.value != "OK":
                        raise ValueError("Baseline contains a silent or invalid five-second chunk.")
                    mfcc = extract_mfcc_stats(analyzed.waveform)
                    vector = _anomaly_feature_vector(analyzed.rms, analyzed.waveform, mfcc)
                    score, _ = _anomaly_score(vector, detector)
                    if score is None:
                        raise RuntimeError("IsolationForest is unavailable while creating the profile.")
                    return score

                saved = create_profile(
                    hive_name,
                    baseline_signal,
                    SAMPLE_RATE,
                    stress_scorer,
                    anomaly_scorer,
                )
                profile = load_profile(saved)
                st.success(f"Saved baseline profile: {saved.name}")
        except (ValueError, OSError) as error:
            st.error(f"Could not create baseline profile: {error}")

    calibrated_stress = (
        None if raw_stress is None or profile is None else calibrated_score(raw_stress / 100, profile["stress"])
    )
    calibrated_anomaly = (
        None if raw_anomaly is None or profile is None else calibrated_score(raw_anomaly, profile["anomaly"])
    )
    health = "model unavailable" if raw_stress is None else (
        "needs review" if raw_stress >= 60 or anomaly_flag else "healthy-like audio"
    )
    columns = st.columns(5)
    columns[0].metric("Health status", health)
    columns[1].metric("Raw stress score", "Unavailable" if raw_stress is None else f"{raw_stress:.1f}/100")
    columns[2].metric("Calibrated stress", "No profile" if calibrated_stress is None else f"{calibrated_stress:.1f}/100")
    columns[3].metric("Anomaly drift", "Unavailable" if anomaly_flag is None else ("Flagged" if anomaly_flag else "Not flagged"))
    columns[4].metric("Vigor proxy", "Unavailable" if not np.isfinite(vigor) else f"{vigor:.1f}/100")
    if calibrated_anomaly is not None:
        st.caption(f"Baseline-calibrated anomaly score: {calibrated_anomaly:.1f}/100")

    show_cam = st.toggle("Show Grad-CAM overlay", value=False)
    if show_cam:
        if model is None:
            st.info("Train the hybrid model to enable Grad-CAM.")
        else:
            heatmap = grad_cam(model, valid[0][3], valid[0][2])
            st.image(grad_cam_overlay(valid[0][3], heatmap), caption="Grad-CAM over normalized log-Mel")


if __name__ == "__main__":
    main()

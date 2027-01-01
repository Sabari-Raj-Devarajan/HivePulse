"""Create recording-level splits and a five-second window manifest."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from src.dsp import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    add_white_noise_at_snr,
    load_audio,
    slice_windows,
    write_audio,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
MANIFEST_PATH = ROOT / "data" / "splits" / "manifest.csv"
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
BUCKETS = {
    "queen_present": "queen_present",
    "queen_absent": "queen_absent",
    "QueenBee Present": "queen_present",
    "QueenBee Absent": "queen_absent",
    "gate_bee": "gate_bee",
    "gate_nobee": "gate_nobee",
    "noise_eval": "noise_eval",
}


@dataclass(frozen=True)
class SourceSegment:
    source_id: str
    path: Path
    category: str
    start_seconds: float = 0.0
    end_seconds: float | None = None
    snr_db: float | None = None


def _load_config() -> dict:
    with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def discover_sources() -> list[SourceSegment]:
    sources: list[SourceSegment] = []
    for folder, category in BUCKETS.items():
        directory = RAW_DIR / folder
        if not directory.exists():
            continue
        for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS):
            relative = path.relative_to(directory).with_suffix("").as_posix()
            source_stem = re.sub(r"_chunk\d+$", "", relative, flags=re.IGNORECASE)
            source_id = f"{category}/{source_stem}"
            sources.append(SourceSegment(source_id, path, category))
    return sources


def load_tobee_intervals(annotation_csv: Path, audio_dir: Path) -> list[SourceSegment]:
    segments: list[SourceSegment] = []
    with annotation_csv.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        expected = {"recording", "start_seconds", "end_seconds", "label"}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            raise ValueError(f"To-Bee CSV must contain columns: {', '.join(sorted(expected))}")
        for row in reader:
            label = row["label"].strip().lower()
            if label not in {"bee", "nobee"}:
                raise ValueError(f"Unsupported To-Bee interval label: {label}")
            path = audio_dir / row["recording"]
            if not path.is_file():
                raise FileNotFoundError(f"To-Bee recording not found: {path}")
            start = float(row["start_seconds"])
            end = float(row["end_seconds"])
            if start < 0 or end <= start:
                raise ValueError(f"Invalid To-Bee interval: {row}")
            segments.append(
                SourceSegment(
                    f"tobee/{path.resolve()}",
                    path,
                    "gate_bee" if label == "bee" else "gate_nobee",
                    start,
                    end,
                )
            )
    return segments


def split_sources(
    sources: list[SourceSegment],
    seed: int,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> dict[str, str]:
    """Assign each complete recording source to exactly one split."""
    if train_fraction <= 0 or validation_fraction < 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Split fractions must be positive and leave a non-empty test fraction.")
    rng = np.random.default_rng(seed)
    assignments: dict[str, str] = {}
    source_ids = sorted({item.source_id for item in sources if item.category != "noise_eval"})
    rng.shuffle(source_ids)
    train_count = int(np.floor(len(source_ids) * train_fraction))
    val_count = int(np.floor(len(source_ids) * validation_fraction))
    for index, source_id in enumerate(source_ids):
        if index < train_count:
            assignments[source_id] = "train"
        elif index < train_count + val_count:
            assignments[source_id] = "val"
        else:
            assignments[source_id] = "test"
    for item in sources:
        if item.category == "noise_eval":
            assignments[item.source_id] = "test"
    return assignments


def _synthesize_noise(
    sources: list[SourceSegment],
    assignments: dict[str, str],
    seed: int,
) -> list[SourceSegment]:
    generated: list[SourceSegment] = []
    eligible = [
        source
        for source in sources
        if source.category in {"queen_present", "queen_absent"}
        and assignments.get(source.source_id) == "test"
    ]
    for index, source in enumerate(eligible):
        signal = load_audio(source.path)
        for snr in (5, 15):
            mixed = add_white_noise_at_snr(signal, snr, seed + index)
            target = INTERIM_DIR / "noise_eval" / f"snr_{snr}" / f"{Path(source.source_id).stem}_{index}.wav"
            write_audio(target, mixed)
            generated.append(
                SourceSegment(
                    f"synthetic_noise/snr_{snr}/{source.source_id}",
                    target,
                    "noise_eval",
                    snr_db=float(snr),
                )
            )
    return generated


def build_manifest(
    sources: list[SourceSegment],
    assignments: dict[str, str],
    manifest_path: Path = MANIFEST_PATH,
) -> int:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "source_id", "category", "label", "split", "start_seconds", "duration_seconds", "snr_db"]
    row_count = 0
    cached_path: Path | None = None
    cached_audio: np.ndarray | None = None
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for source in sources:
            if source.path != cached_path:
                cached_audio = load_audio(source.path)
                cached_path = source.path
            audio = cached_audio
            if audio is None:
                raise RuntimeError(f"Audio cache was not populated for {source.path}")
            begin = int(source.start_seconds * SAMPLE_RATE)
            finish = len(audio) if source.end_seconds is None else min(len(audio), int(source.end_seconds * SAMPLE_RATE))
            if begin >= finish:
                continue
            segment = audio[begin:finish]
            for index, window in enumerate(slice_windows(segment, WINDOW_SAMPLES)):
                absolute_start = source.start_seconds + index * 5.0
                label = source.category if source.category in {"queen_present", "queen_absent"} else ""
                writer.writerow(
                    {
                        "path": str(source.path.resolve()),
                        "source_id": source.source_id,
                        "category": source.category,
                        "label": label,
                        "split": assignments[source.source_id],
                        "start_seconds": f"{absolute_start:.3f}",
                        "duration_seconds": "5.0",
                        "snr_db": "" if source.snr_db is None else source.snr_db,
                    }
                )
                row_count += 1
    return row_count


def prepare(
    tobee_csv: Path | None = None,
    tobee_audio_dir: Path | None = None,
    make_noise_stress: bool = False,
) -> int:
    config = _load_config()
    sources = discover_sources()
    if tobee_csv is not None:
        if tobee_audio_dir is None:
            raise ValueError("--tobee-audio-dir is required with --tobee-csv.")
        sources.extend(load_tobee_intervals(tobee_csv, tobee_audio_dir))
    assignments = split_sources(
        sources,
        int(config["data"]["random_seed"]),
        float(config["data"]["train_fraction"]),
        float(config["data"]["validation_fraction"]),
    )
    if make_noise_stress:
        synthetic = _synthesize_noise(sources, assignments, int(config["data"]["random_seed"]))
        sources.extend(synthetic)
        assignments.update({item.source_id: "test" for item in synthetic})
    return build_manifest(sources, assignments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tobee-csv", type=Path)
    parser.add_argument("--tobee-audio-dir", type=Path)
    parser.add_argument("--make-noise-stress", action="store_true")
    args = parser.parse_args()
    count = prepare(args.tobee_csv, args.tobee_audio_dir, args.make_noise_stress)
    print(f"Wrote {count} five-second windows to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()

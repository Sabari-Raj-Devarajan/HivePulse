import csv
import io
import re
import wave
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "raw" / "noise_eval"
BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
CATEGORIES = ("wind", "rain", "vacuum_cleaner", "engine")


def download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "HivePulse noise evaluation setup"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def read_metadata() -> tuple[list[dict[str, str]], dict[str, str]]:
    metadata_bytes = download(f"{BASE_URL}/meta/esc50.csv")
    rows = list(csv.DictReader(io.StringIO(metadata_bytes.decode("utf-8-sig"))))

    license_text = download(f"{BASE_URL}/LICENSE").decode("utf-8")
    licenses = {}
    for line in license_text.splitlines():
        match = re.match(r"\s*-\s*\[([^\]]+)\]:.*\[(CC0|CC-BY(?:-NC)?|CC-Sampling\+)\]\s*$", line, re.I)
        if match:
            licenses[Path(match.group(1)).stem] = match.group(2).upper()
    return rows, licenses


def choose_clips(rows: list[dict[str, str]], licenses: dict[str, str]) -> list[str]:
    selected = []
    for category in CATEGORIES:
        seen_sources = set()
        category_files = []
        for row in rows:
            if row["category"] != category or row["src_file"] in seen_sources:
                continue
            seen_sources.add(row["src_file"])
            filename = row["filename"]
            license_stem = "-".join(Path(filename).stem.split("-")[:-1])
            if licenses.get(license_stem) == "CC0":
                category_files.append(filename)
                if len(category_files) == 4:
                    break
        if len(category_files) != 4:
            raise RuntimeError(f"Expected four distinct-source CC0 clips for {category}, found {len(category_files)}.")
        selected.extend(category_files)
    return selected


def validate_wav(path: Path) -> None:
    with wave.open(str(path), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
        if not 4.9 <= duration <= 5.1:
            raise ValueError(f"Expected a five-second ESC-50 clip, got {duration:.3f}s: {path.name}")


def collect() -> list[str]:
    rows, licenses = read_metadata()
    filenames = choose_clips(rows, licenses)
    DESTINATION.mkdir(parents=True, exist_ok=True)

    saved = []
    for filename in filenames:
        destination = DESTINATION / filename
        if not destination.exists():
            contents = download(f"{BASE_URL}/audio/{filename}")
            temporary = destination.with_suffix(destination.suffix + ".part")
            try:
                temporary.write_bytes(contents)
                validate_wav(temporary)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        validate_wav(destination)
        saved.append(destination.name)
    if len(saved) != 16:
        raise RuntimeError(f"Expected 16 noise evaluation clips, found {len(saved)}.")
    return saved


if __name__ == "__main__":
    for filename in collect():
        print(filename)
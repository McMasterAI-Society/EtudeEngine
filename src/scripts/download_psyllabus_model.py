"""Download the pretrained PSyllabus piano-roll difficulty checkpoints (5 CV folds, ~110 MB).

uv run python -m src.scripts.download_psyllabus_model
Source: https://github.com/PRamoneda/audio-difficulty (MIT), pinned to commit 3c680ce.
Network code: src/assessment/difficulty/model/psyllabus/net.py
"""
import argparse
import urllib.request
from pathlib import Path

COMMIT = "3c680ceb0d9951cff72fba34065fc3a7ece1831a"
VARIANT = "audio_midi_pianoroll_ps_5_v4"
URL = "https://raw.githubusercontent.com/PRamoneda/audio-difficulty/{commit}/models/{variant}/checkpoint_{i}.pth"
N_FOLDS = 5


def download(url: str, dest: Path) -> None:
    """Stream to a .part file, then rename, so an interrupted run never leaves a broken file."""
    if dest.exists():
        print(f"  already have {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    tmp.rename(dest)


def main() -> None:
    p = argparse.ArgumentParser(description="Download the PSyllabus piano-roll checkpoints.")
    p.add_argument("--out", type=Path, default=Path("models/psyllabus") / VARIANT)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(N_FOLDS):
        dest = args.out / f"checkpoint_{i}.pth"
        print(f"{dest.name}")
        download(URL.format(commit=COMMIT, variant=VARIANT, i=i), dest)
    print("done:", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()

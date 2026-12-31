# Mac AI Music Master 2027 - EtudeEngine
WIP

## Setup

### Folder structure

```
.
├── data/                              # downloaded datasets (gitignored)
│   ├── majeppa/                       # MAJEPPA: metadata.csv, alignment.parquet, performance/, score/
│   └── psyllabus/                     # PSyllabus: new_clean_data.json (levels 0–10), optional MIDI
├── models/                            # downloaded model weights (gitignored)
│   └── psyllabus/audio_midi_pianoroll_ps_5_v4/   # checkpoint_0..4.pth (5 CV folds)
├── src/
│   ├── assessment/
│   │   ├── common/                    # shared by everything below
│   │   │   ├── io.py                  # CSV read/write
│   │   │   ├── midi.py                # MIDI reader: notes, pedal, time signatures
│   │   │   └── utils.py               # small helpers (number parsing, median)
│   │   ├── performance/               # scoring a performance against its score
│   │   │   ├── config.py              # all thresholds
│   │   │   ├── ingest.py              # iterate score–performance pairs by ID
│   │   │   ├── align.py               # note alignment from MAJEPPA's time maps → data/alignment_batch
│   │   │   ├── alignment.py           # load + validate a note-level alignment
│   │   │   ├── structure.py           # repeats, skips, passes through the score
│   │   │   ├── validity.py            # when a feature is trustworthy enough to report
│   │   │   ├── features/              # pitch.py, timing.py, chords.py, dynamics.py
│   │   │   └── cli/extract_features.py  # runs the above, writes the feature CSVs
│   │   ├── difficulty/                # piece difficulty on the 0–10 scale
│   │   │   ├── schema.py              # Piece, DifficultyEstimate
│   │   │   ├── catalog/               # psyllabus.py, matching.py, catalog.py (pieces + difficulty)
│   │   │   └── model/                 # piece_features.py, ranker.py, calibration.py, estimate.py
│   │   │       └── psyllabus/         # authors' network, copied verbatim: net.py, helpers.py, LICENSE (MIT)
│   │   └── anchoring/                 # scoring the user from piece difficulty
│   │       ├── schema.py              # SkillEstimate
│   │       ├── quality.py             # features → quality q (0–1)
│   │       ├── anchor.py              # q + piece difficulty → skill on the 0–10 scale
│   │       └── assess.py              # one performance end to end (single-user wrapper)
│   ├── scripts/
│   │   ├── download_majeppa.py        # → data/majeppa
│   │   ├── download_psyllabus.py      # → data/psyllabus
│   │   ├── download_psyllabus_model.py  # → models/psyllabus (pretrained checkpoints)
│   │   ├── anchor_demo.py             # end-to-end run over MAJEPPA → results/
│   │   ├── assess_user.py             # CLI for assess.py: one performance → skill
│   │   └── majeppa_alignment.py       # computes note alignments from score and performance MIDI
│   └── templates/                     # reference code (gitignored)
├── feature_output/                    # step 2 output (gitignored)
├── results/                           # step 3 output: catalog.csv, skills.csv (gitignored)
├── main.py
└── pyproject.toml
```

### Running the pipeline

One-time setup (from the repo root):

```bash
uv sync
uv run python -m src.scripts.download_majeppa            # → data/majeppa
uv run python -m src.scripts.download_psyllabus          # → data/psyllabus
uv run python -m src.scripts.download_psyllabus_model    # → models/psyllabus/audio_midi_pianoroll_ps_5_v4/
```

The pipeline, in order:

```bash
# 1. Align every MAJEPPA performance to its score (~30 s)
PYTHONPATH=src uv run python -m assessment.performance.align

# 2. Feature extraction on those alignments (~1 min)
PYTHONPATH=src uv run python -m assessment.performance.cli.extract_features data/alignment_batch \
    --outdir feature_output --midi-dir data/majeppa

# 3. Difficulty catalog + quality + anchored skill (~4 min the first time, seconds after)
PYTHONPATH=src uv run python -m src.scripts.anchor_demo
```

Step 3 builds `results/catalog.csv` once and loads it on later runs; add `--rebuild-catalog` to rebuild it.

| Step | Prints | Writes |
|---|---|---|
| 1 | aligned / skipped counts | `data/alignment_batch/`: `batch_summary.csv`, `skipped.csv`, one `S_XXXX_P_XXXX/` folder per pair (`final_alignment.csv` = note-by-note match table) |
| 2 | valid count per feature | `feature_output/performance_features.csv` (one row per performance), `feature_quality.csv` (why a feature was left blank) |
| 3 | median d, q, θ per group + rank correlations | `results/catalog.csv` (difficulty per piece, PSyllabus or model), `results/skills.csv` (d, q, θ and band per performance) |

One performance end to end, e.g. P_1942:

```bash
grep P_1942 results/skills.csv
grep P_1942 feature_output/performance_features.csv
head -20 data/alignment_batch/S_0451_P_1942/final_alignment.csv
```



Step 3 (`src/scripts/anchor_demo.py`) runs the difficulty side (matching + model → catalog) and, per performance, q and θ. For a single new performance, `src/scripts/assess_user.py` runs features → q → θ, given that performance's alignment folder.

## Alignment with `majeppa_alignment.py`

The aligner figures out which notes in a MIDI performance correspond to which notes in the written music.

The score says things like “play this B on beat 20.” The recording says “a B was played 14 seconds in.” To connect them, the aligner looks at the surrounding notes and estimates when each beat happened. If the pianist slows down for a few measures, those measures take up more time in the recording. Dynamic Time Warping is the method that lets the two timelines line up despite those changes in speed.

Before, there was an issue where it would duplicate matches causing bad alignment. Fixed now.

Once the timelines line up, the aligner looks for a played B near the time it expects that written B. It saves the matches and marks notes it couldn’t pair. If a long passage goes unmatched, a second pass checks whether the pianist might have gone back and played an earlier section again.

The result is a note-by-note map. The assessment uses that map to measure things like timing and which notes appear to be missing or extra.

## Research

- [`huggingface/MAJEPPA`](https://huggingface.co/datasets/kkwsts/MAJEPPA-Dataset/viewer/metadata/train?p=1&views%5B%5D=metadata&sql=--+The+SQL+console+is+powered+by+DuckDB+WASM+and+runs+entirely+in+the+browser.%0A--+Get+started+by+typing+a+query+or+selecting+a+view+from+the+options+below.%0ASELECT+*+FROM+metadata+LIMIT+10%3B). A dataset of youtube videos of performances over piano pieces. Each entry is tied to a video link, performance file with id `P_*` and score `S_*`. It holds a MIDI recording of each entry for processing and analysis i.e. skill assessment.
- [Applications of the Elo rating system in adaptive educational systems](https://www.sciencedirect.com/science/article/pii/S036013151630080X?via%3Dihub). 
- [Estimating Rasch Measures with Known Polytomous (or Rating Scale) Item Difficulties Anchored Maximum Likelihood Estimation (AMLE)](https://www.rasch.org/rmt/rmt122q.htm).

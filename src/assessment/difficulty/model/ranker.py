"""Difficulty rankers: give each piece a raw score where higher = harder (order matters, not scale)."""
from __future__ import annotations

from typing import Protocol


class DifficultyRanker(Protocol):
    """Anything that can be trained on labelled pieces and score new ones."""

    def fit(self, features: list[dict[str, float]], levels: list[int]) -> DifficultyRanker: ...

    def score(self, features: dict[str, float]) -> float: ...


class FeatureRanker:
    """Fallback ranker trained on PSyllabus levels from simple piece features."""

    def fit(self, features: list[dict[str, float]], levels: list[int]) -> FeatureRanker:
        # TODO: e.g. linear/ordinal regression on standardized features (sklearn), or a
        #       pairwise ranking model; evaluate with Kendall tau on a held-out split.
        raise NotImplementedError

    def score(self, features: dict[str, float]) -> float:
        raise NotImplementedError


class PSyllabusModelRanker:
    """Wrapper for the PSyllabus authors' pretrained difficulty model (inference only).

    Ramoneda, Lee, Jeong, Valero-Mas & Serra (2025). "Can Audio Reveal Music Performance
    Difficulty? Insights from the Piano Syllabus Dataset." IEEE/ACM TASLP.
    Paper: https://arxiv.org/abs/2403.03947 · Data: https://zenodo.org/records/14794592
    Code + weights (MIT): https://github.com/PRamoneda/audio-difficulty

    Released as PyTorch .pth checkpoints (not ONNX); the architecture is in the repo's
    model.py (AudioModel), so copy model.py + utils.py and load the weights, no rebuild.
    Each variant has 5 checkpoints (one per CV fold); their predict_difficulty.py averages them.
    Use variant "audio_midi_pianoroll_ps_5_v4" (rep="pianoroll5"): its input is built from
    MIDI, so MAJEPPA MIDI can be fed directly (skip their audio transcription step).
    Piano roll: pretty_midi get_piano_roll(fs=5)[21:109] / 127 plus an onset channel
    (see get_pianoroll_from_mp3 in their predict_difficulty.py).
    Only download model.py, utils.py and that variant's 5 .pth files (full repo ~2.2 GB).
    Checkpoints load with torch.load(weights_only=False), i.e. pickle: trust the source.

    Best model: Kendall tau_c 0.78 (rank agreement with true levels), but only ~37% exact-level
    accuracy -> use its scores for ORDER, then calibrate to levels (calibration.py).
    Trained on transcribed performances: MAJEPPA performance MIDI is a closer fit than
    score MIDI (quantized; 229 scores use a single velocity).
    """

    def fit(self, features, levels):
        return self   # pretrained

    def score(self, features) -> float:
        # TODO: build the piano-roll tensor, run the 5 fold checkpoints, average.
        raise NotImplementedError

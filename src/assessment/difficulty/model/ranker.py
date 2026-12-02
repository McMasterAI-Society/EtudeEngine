"""Difficulty rankers: give each piece a raw score where higher = harder (order matters, not scale)."""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

CHECKPOINT_DIR = Path("models/psyllabus/audio_midi_pianoroll_ps_5_v4")   # download_psyllabus_model.py
N_FOLDS = 5
FRAMES_PER_SECOND = 5
MIN_FRAMES = 96      # shortest input the network accepts (19.2 s); shorter pieces are padded with silence


class DifficultyRanker(Protocol):
    """Anything that can be trained on labelled pieces and score new ones.

    features is ranker-specific: a feature dict (FeatureRanker) or a MIDI path (PSyllabusModelRanker).
    """

    def fit(self, features: list[Any], levels: list[int]) -> DifficultyRanker: ...

    def score(self, features: Any) -> float: ...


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

    def __init__(self, checkpoint_dir: Path = CHECKPOINT_DIR, device: str = "cpu"):
        """Load the 5 fold checkpoints (torch is imported here, so other rankers don't need it)."""
        import torch

        from assessment.difficulty.model.psyllabus import net
        sys.modules.setdefault("model", net)     # checkpoints pickle model.ordinal_loss
        self._torch, self._device = torch, torch.device(device)
        self._models = []
        for fold in range(N_FOLDS):
            checkpoint = torch.load(Path(checkpoint_dir) / f"checkpoint_{fold}.pth",
                                    map_location=self._device, weights_only=False)
            model = net.AudioModel(num_classes=11, rep="pianoroll5", modality_dropout=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            self._models.append(model.to(self._device).eval())

    def fit(self, features, levels):
        return self   # pretrained

    def score(self, features: Path) -> float:
        """Difficulty of one piece on the 0–10 scale; features = path to its MIDI file.

        As in their predict_difficulty.py: each fold's output → whole level (prediction2label),
        then the mean of the 5, so the result moves in steps of 0.2.
        """
        return float(mean(self.fold_levels(features)))

    def fold_levels(self, midi_path: Path) -> list[int]:
        """Whole level (0–10) from each fold's checkpoint, in fold order 0..4.

        Lets an evaluation use only the checkpoint that never saw a piece
        (catalog/psyllabus.py load_held_out_folds).
        """
        from assessment.difficulty.model.psyllabus.helpers import prediction2label
        x = self._pianoroll(midi_path).to(self._device)
        with self._torch.inference_mode():
            return [int(prediction2label(model(x, None)).item()) for model in self._models]

    def _pianoroll(self, midi_path: Path):
        """(1, 2, T, 88) tensor: velocity/127 and onsets at 5 fps, as in their get_pianoroll_from_mp3."""
        import numpy as np
        import pretty_midi

        torch = self._torch
        # pretty_midi rejects files whose last tick > 1e7 as "likely corrupt"; 29 MAJEPPA scores
        # are long pieces at 10080 ticks/beat that load fine, so raise the limit.
        pretty_midi.pretty_midi.MAX_TICK = max(pretty_midi.pretty_midi.MAX_TICK, 1e9)
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        piano_roll = midi.get_piano_roll(fs=FRAMES_PER_SECOND)[21:109].T / 127     # (T, 88), A0..C8
        time_steps = piano_roll.shape[0]
        onsets = np.zeros_like(piano_roll)
        for instrument in midi.instruments:
            for note in instrument.notes:
                pitch, onset_frame = note.pitch - 21, int(note.start * FRAMES_PER_SECOND)
                if 0 <= pitch < 88 and onset_frame < time_steps:
                    onsets[onset_frame, pitch] = 1.0
        if time_steps < MIN_FRAMES:
            pad = ((0, MIN_FRAMES - time_steps), (0, 0))
            piano_roll, onsets = np.pad(piano_roll, pad), np.pad(onsets, pad)
        return torch.tensor(np.stack([piano_roll, onsets]), dtype=torch.float32).unsqueeze(0)

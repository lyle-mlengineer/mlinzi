"""Manifest-driven datasets.

The manifest is a CSV with at minimum ``path,labels,split`` where ``labels`` is a
``|``-separated list of raw dataset labels. ``scripts/prepare_manifest.py``
produces these from folder structures (ESC-50 / FSD50K / Xeno-canto dumps), and
the same file format is what the training and evaluation entry points consume.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from torch.utils.data import Dataset

from .audio import FrontEndConfig, LogMelSpectrogram, estimate_snr_db, load_audio, snr_bin
from .labels import label_vector


@dataclass
class ManifestConfig:
    manifest: str
    split: str = "train"
    sample_rate: int = 16000
    frontend: FrontEndConfig = field(default_factory=FrontEndConfig)
    root: str | None = None            # prepended to relative paths
    max_clips: int | None = None
    deterministic: bool = False        # centre-crop instead of random crop
    extra: dict = field(default_factory=dict)


def read_manifest(path: str | Path, split: str | None = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if split and row.get("split", "") != split:
                continue
            rows.append(row)
    return rows


class MlinziManifestDataset(Dataset):
    """Wave clip -> (log-mel patch, multi-hot targets, SNR bin)."""

    def __init__(self, cfg: ManifestConfig):
        self.cfg = cfg
        self.frontend = LogMelSpectrogram(cfg.frontend)
        self.rows = read_manifest(cfg.manifest, cfg.split)
        if cfg.max_clips:
            self.rows = self.rows[: cfg.max_clips]
        if not self.rows:
            raise ValueError(f"manifest {cfg.manifest} has no rows for split={cfg.split!r}")

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        if not path.is_absolute() and self.cfg.root:
            path = Path(self.cfg.root) / path
        return path

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        row = self.rows[i]
        wav = load_audio(self._resolve(row["path"]), self.cfg.sample_rate).squeeze(0)
        win = int(self.cfg.frontend.frames * self.cfg.frontend.hop_length)
        if wav.numel() > win:
            if self.cfg.deterministic:
                start = (wav.numel() - win) // 2
            else:
                start = int(torch.randint(0, wav.numel() - win + 1, (1,)))
            wav = wav[start : start + win]
        logmel = self.frontend.fix_length(self.frontend(wav))
        labels = [x for x in row.get("labels", "").split("|") if x]
        return {
            "patch": logmel.squeeze(0),
            "targets": torch.tensor(label_vector(labels), dtype=torch.float32),
            "aux": torch.tensor(snr_bin(estimate_snr_db(wav, self.cfg.sample_rate)), dtype=torch.long),
            "path": str(row["path"]),
        }


class SyntheticDataset(Dataset):
    """In-memory synthetic split (see :mod:`mlinzi.synth`)."""

    def __init__(self, patches: torch.Tensor, targets: torch.Tensor, aux: torch.Tensor):
        self.patches = patches
        self.targets = targets
        self.aux = aux

    def __len__(self) -> int:
        return self.patches.shape[0]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {"patch": self.patches[i], "targets": self.targets[i], "aux": self.aux[i]}


def collate(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "patch": torch.stack([b["patch"] for b in batch]),
        "targets": torch.stack([b["targets"] for b in batch]),
        "aux": torch.stack([b["aux"] for b in batch]),
    }


def positive_weights(targets: torch.Tensor) -> torch.Tensor:
    """``pos_weight`` for BCE: (negatives / positives) per class, clipped."""
    pos = targets.sum(dim=0).clamp_min(1.0)
    neg = targets.shape[0] - pos
    return (neg / pos).clamp(1.0, 20.0)

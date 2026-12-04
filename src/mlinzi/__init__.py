"""Mlinzi - an always-on bioacoustic guardian for crops and homesteads.

Pipeline (one 1-second window at a time):

    microphone -> log-mel (64 x 100) -> MlinziNet (multi-label) -> policy ->
    predator/alarm playback -> re-listen -> verification -> habituation update

Public API::

    from mlinzi import LogMelSpectrogram, FrontEndConfig, build_model, DeterrencePolicy
"""

from __future__ import annotations

__version__ = "0.1.0"

from .audio import FrontEndConfig, LogMelSpectrogram, mel_filterbank  # noqa: F401
from .data import ManifestConfig, MlinziManifestDataset, SyntheticDataset  # noqa: F401
from .labels import (  # noqa: F401
    CLASS_NAMES,
    DETERRENCE_BANK,
    NUM_CLASSES,
    SAFETY_LIMITS,
    TAXONOMY,
    ladder_for,
)
from .losses import MlinziLoss, multi_label_kd  # noqa: F401
from .model import EMA, MlinziConfig, MlinziNet, count_parameters, estimate_macs  # noqa: F401
from .model import build_model  # noqa: F401
from .policy import Action, DeterrencePolicy, Episode, PolicyConfig  # noqa: F401

__all__ = [
    "__version__",
    "Action",
    "CLASS_NAMES",
    "DETERRENCE_BANK",
    "DeterrencePolicy",
    "EMA",
    "Episode",
    "FrontEndConfig",
    "LogMelSpectrogram",
    "ManifestConfig",
    "MlinziConfig",
    "MlinziLoss",
    "MlinziManifestDataset",
    "MlinziNet",
    "NUM_CLASSES",
    "PolicyConfig",
    "SAFETY_LIMITS",
    "SyntheticDataset",
    "TAXONOMY",
    "build_model",
    "count_parameters",
    "estimate_macs",
    "ladder_for",
    "mel_filterbank",
    "multi_label_kd",
]

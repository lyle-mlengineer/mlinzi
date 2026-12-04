"""Parametric bioacoustic synthesiser.

Two uses:

1. **Smoke tests / CI.** Real audio corpora are hundreds of gigabytes and cannot
   be downloaded in CI. This module produces physically plausible, cheap,
   deterministic stand-ins for every Mlinzi class so the whole pipeline
   (features -> model -> training -> evaluation -> export -> policy) can be
   exercised and unit-tested on a laptop in minutes.
2. **Long-tailed augmentation.** The same recipes are used to fill in classes
   that are rare in public corpora (e.g. wild boar, quelea flocks), and to
   simulate *unseen* individuals at test time.

It is NOT a substitute for field data: no synthetic clip ever enters a reported
benchmark number. Reported results on synthetic data are labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .labels import CLASS_NAMES, NUM_CLASSES


@dataclass(frozen=True)
class VoiceSpec:
    """A coarse acoustic description of one animal-sound class."""

    f0: Tuple[float, float]            # fundamental range (Hz)
    harmonics: Tuple[float, ...]       # relative amplitudes of partials
    fm_depth: float = 0.05             # relative frequency modulation depth
    fm_rate: Tuple[float, float] = (3.0, 12.0)
    am_rate: Tuple[float, float] = (2.0, 8.0)
    am_depth: float = 0.4
    bursts: Tuple[int, int] = (1, 3)   # number of syllables
    syllable_s: Tuple[float, float] = (0.08, 0.30)
    noise_band: Tuple[float, float] | None = None
    noise_mix: float = 0.0
    vibrato: float = 0.0


#: One spec per class in :data:`mlinzi.labels.TAXONOMY` (same order).
VOICE_SPECS: Dict[str, VoiceSpec] = {
    "monkey": VoiceSpec((420, 780), (1.0, 0.6, 0.35, 0.2), 0.15, (4, 9), (3, 7), 0.5,
                        bursts=(3, 6), syllable_s=(0.10, 0.18), noise_band=(600, 4000), noise_mix=0.08),
    "baboon": VoiceSpec((150, 320), (1.0, 0.7, 0.45, 0.25), 0.08, (2, 5), (4, 10), 0.6,
                        bursts=(4, 8), syllable_s=(0.07, 0.14), noise_band=(200, 2500), noise_mix=0.15),
    "ape": VoiceSpec((180, 380), (1.0, 0.5, 0.4, 0.3, 0.15), 0.10, (1, 4), (2, 5), 0.3,
                     bursts=(1, 3), syllable_s=(0.25, 0.55), noise_band=(150, 1800), noise_mix=0.10),
    "rodent": VoiceSpec((2600, 5200), (1.0, 0.4), 0.25, (10, 22), (5, 12), 0.2,
                        bursts=(2, 5), syllable_s=(0.03, 0.08), noise_band=(3000, 8000), noise_mix=0.10),
    "bird_flock": VoiceSpec((1800, 4200), (1.0, 0.45, 0.25), 0.30, (6, 18), (4, 10), 0.4,
                            bursts=(4, 9), syllable_s=(0.04, 0.12), noise_band=(2000, 8000), noise_mix=0.12),
    "wild_pig": VoiceSpec((110, 260), (1.0, 0.55, 0.3), 0.12, (2, 6), (6, 14), 0.7,
                          bursts=(2, 4), syllable_s=(0.09, 0.2), noise_band=(100, 2000), noise_mix=0.30),
    "elephant": VoiceSpec((55, 130), (1.0, 0.6, 0.4, 0.25), 0.04, (0.5, 2), (0.5, 2), 0.2,
                          bursts=(1, 2), syllable_s=(0.6, 1.2), noise_band=(30, 300), noise_mix=0.18),
    "insect_swarm": VoiceSpec((4200, 5200), (1.0,), 0.0, (0, 0), (18, 40), 0.8,
                              bursts=(1, 1), syllable_s=(0.8, 1.6), noise_band=(3500, 6500), noise_mix=0.85),
    "livestock": VoiceSpec((130, 260), (1.0, 0.65, 0.45, 0.3), 0.06, (1, 3), (1, 3), 0.25,
                           bursts=(1, 2), syllable_s=(0.5, 0.9), noise_band=(120, 1500), noise_mix=0.10),
    "dog": VoiceSpec((300, 900), (1.0, 0.7, 0.5, 0.3), 0.10, (3, 8), (1, 3), 0.9,
                     bursts=(2, 4), syllable_s=(0.06, 0.13), noise_band=(400, 3500), noise_mix=0.35),
    "human": VoiceSpec((110, 240), (1.0, 0.8, 0.65, 0.5, 0.35, 0.2), 0.18, (1, 4), (3, 8), 0.5,
                       bursts=(2, 5), syllable_s=(0.15, 0.35), noise_band=(200, 3500), noise_mix=0.25),
    "frog": VoiceSpec((520, 1400), (1.0, 0.5), 0.05, (1, 3), (9, 22), 0.9,
                      bursts=(4, 10), syllable_s=(0.05, 0.12), noise_band=(400, 3000), noise_mix=0.10),
    "weather": VoiceSpec((1, 1), (0.0,), 0.0, (0, 0), (0, 0), 0.0,
                         bursts=(1, 1), syllable_s=(0.9, 1.0), noise_band=(40, 8000), noise_mix=1.0),
    "engine": VoiceSpec((55, 120), (1.0, 0.6, 0.35, 0.2, 0.12), 0.03, (1, 4), (4, 12), 0.6,
                        bursts=(1, 2), syllable_s=(0.8, 1.2), noise_band=(60, 2500), noise_mix=0.30),
}


@dataclass
class SynthConfig:
    sample_rate: int = 16000
    seconds: float = 1.0
    noise_floor_db: float = -45.0
    gain_db: Tuple[float, float] = (-12.0, 0.0)
    snr_db: Tuple[float, float] = (0.0, 25.0)
    multi_label_p: float = 0.15       # probability of mixing a second call
    background_p: float = 0.35        # probability of adding weather/engine bed
    lowpass_hz: Tuple[float, float] = (5000.0, 7800.0)
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
def _bandpass_noise(rng: np.random.Generator, n: int, sr: int, band: Tuple[float, float]) -> np.ndarray:
    """White noise shaped by a spectral mask (fast, adequate for augmentation)."""
    x = rng.standard_normal(n)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    lo, hi = band
    mask = 1.0 / (1.0 + np.exp(-(freqs - lo) / max(lo * 0.10, 1e-3)))
    mask *= 1.0 / (1.0 + np.exp((freqs - hi) / max(hi * 0.10, 1e-3)))
    y = np.fft.irfft(spec * mask, n)
    return y / (np.abs(y).max() + 1e-9)


def _envelope(n: int, sr: int, spec: VoiceSpec, rng: np.random.Generator) -> np.ndarray:
    n_bursts = int(rng.integers(spec.bursts[0], spec.bursts[1] + 1))
    env = np.zeros(n)
    total = 0.0
    for _ in range(n_bursts):
        dur = rng.uniform(*spec.syllable_s)
        total += dur
    gap = max((n / sr - total) / max(n_bursts, 1), 0.01)
    pos = rng.uniform(0, gap) * sr
    for _ in range(n_bursts):
        dur = rng.uniform(*spec.syllable_s)
        L = max(int(dur * sr), 8)
        start = int(pos)
        if start + L > n:
            break
        tt = np.linspace(0, 1, L)
        # attack - sustain - decay
        e = np.minimum(tt / 0.15, 1.0) * np.minimum((1 - tt) / 0.25, 1.0)
        env[start : start + L] += np.clip(e, 0, 1)
        pos += L + gap * sr * rng.uniform(0.6, 1.2)
    return np.clip(env, 0, 1)


def synthesise_class(
    label_idx: int,
    sr: int = 16000,
    seconds: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render one clean (no background) synthetic call for a class."""
    rng = rng or np.random.default_rng(0)
    name = CLASS_NAMES[label_idx]
    spec = VOICE_SPECS[name]
    n = int(sr * seconds)
    t = np.arange(n) / sr
    f0 = rng.uniform(*spec.f0)

    if spec.harmonics == (0.0,):  # pure noise classes (weather)
        sig = _bandpass_noise(rng, n, sr, spec.noise_band or (50, sr / 2 - 500))
    else:
        fm_rate = rng.uniform(*spec.fm_rate) if spec.fm_rate[1] > 0 else 0.0
        mod = 1.0 + spec.fm_depth * np.sin(2 * np.pi * fm_rate * t)
        inst_f = f0 * mod
        phase = 2 * np.pi * np.cumsum(inst_f) / sr
        sig = np.zeros(n)
        for k, amp in enumerate(spec.harmonics, start=1):
            if k * f0 > sr / 2 - 200:
                break
            sig += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
        sig /= np.abs(sig).max() + 1e-9
        if spec.noise_mix > 0 and spec.noise_band:
            sig = (1 - spec.noise_mix) * sig + spec.noise_mix * _bandpass_noise(
                rng, n, sr, spec.noise_band
            )
        am_rate = rng.uniform(*spec.am_rate) if spec.am_rate[1] > 0 else 0.0
        if am_rate > 0:
            sig *= 1 - spec.am_depth * 0.5 * (1 - np.cos(2 * np.pi * am_rate * t))
        sig *= _envelope(n, sr, spec, rng)

    # spectral tilt + bandwidth limit, then normalise
    spec_f = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    cutoff = rng.uniform(*SynthConfig().lowpass_hz)
    spec_f *= 1.0 / (1.0 + (freqs / cutoff) ** 2)
    sig = np.fft.irfft(spec_f, n)
    return sig / (np.abs(sig).max() + 1e-9)


def synthesise_clip(
    labels: Sequence[int],
    cfg: SynthConfig | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a multi-label clip: mixed calls + optional background bed + noise."""
    cfg = cfg or SynthConfig()
    rng = rng or np.random.default_rng(0)
    n = int(cfg.sample_rate * cfg.seconds)
    mix = np.zeros(n)
    for idx in labels:
        sig = synthesise_class(int(idx), cfg.sample_rate, cfg.seconds, rng)
        mix += sig * rng.uniform(0.4, 1.0)
    if cfg.background_p > 0 and rng.random() < cfg.background_p:
        bg = synthesise_class(CLASS_NAMES.index("weather"), cfg.sample_rate, cfg.seconds, rng)
        mix += bg * rng.uniform(0.05, 0.35)

    peak = np.abs(mix).max() + 1e-9
    mix = mix / peak
    # random SNR against a pink-ish noise floor
    snr = rng.uniform(*cfg.snr_db)
    noise = rng.standard_normal(n)
    noise = np.convolve(noise, np.ones(4) / 4, mode="same")
    noise /= np.abs(noise).max() + 1e-9
    mix = mix + noise * 10 ** (-snr / 20.0)
    mix *= 10 ** (rng.uniform(*cfg.gain_db) / 20.0)
    return mix.astype(np.float32)


def synth_labels(idx: int, rng: np.random.Generator, multi_label_p: float) -> List[int]:
    labels = [idx]
    if rng.random() < multi_label_p:
        other = int(rng.integers(0, NUM_CLASSES))
        if other != idx:
            labels.append(other)
    return labels


# --------------------------------------------------------------------------- #
class SyntheticSplitSpec:
    """Configuration of a synthetic split (kept serialisable for the configs)."""

    def __init__(
        self,
        clips_per_class: int = 40,
        seed: int = 0,
        classes: Sequence[int] | None = None,
        synth: SynthConfig | None = None,
    ):
        self.clips_per_class = clips_per_class
        self.seed = seed
        self.classes = list(classes) if classes is not None else list(range(NUM_CLASSES))
        self.synth = synth or SynthConfig()


def build_synthetic_split(spec: SyntheticSplitSpec) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return (waveforms (N, samples), targets dict) for a synthetic split."""
    rng = np.random.default_rng(spec.seed)
    waves: List[np.ndarray] = []
    targets, aux = [], []
    for c in spec.classes:
        for _ in range(spec.clips_per_class):
            labs = synth_labels(c, rng, spec.synth.multi_label_p)
            waves.append(synthesise_clip(labs, spec.synth, rng))
            vec = np.zeros(NUM_CLASSES, dtype=np.float32)
            vec[labs] = 1.0
            targets.append(vec)
            # auxiliary target: SNR bin (0..3)
            snr = rng.uniform(*spec.synth.snr_db)
            aux.append(int(sum(snr > e for e in (-5.0, 5.0, 15.0))))
    wav = torch.from_numpy(np.stack(waves))
    return wav, {
        "targets": torch.from_numpy(np.stack(targets)),
        "aux": torch.tensor(aux, dtype=torch.long),
        "labels": torch.from_numpy(np.stack(targets)),
    }

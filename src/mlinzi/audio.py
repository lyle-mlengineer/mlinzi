"""Mlinzi audio front-end.

A dependency-light log-mel implementation (torch + numpy + soundfile only).
Keeping the front-end in-repo matters for deployment: the exact same filterbank
is re-implemented in firmware / on the Raspberry Pi so that edge features match
training features bit-for-bit at the resolution that matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aif", ".aiff"}


# --------------------------------------------------------------------------- #
# I/O and resampling
# --------------------------------------------------------------------------- #
def load_audio(path: str | Path, sample_rate: int = 16000, mono: bool = True) -> torch.Tensor:
    """Load an audio file as a float32 torch tensor of shape (channels, samples)."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(np.ascontiguousarray(data.T))  # (C, N)
    if mono:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        wav = resample(wav, sr, sample_rate)
    return wav.contiguous()


def resample(wav: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    """Linear-interpolation resampler.

    Adequate for 44.1/48 kHz -> 16/32 kHz training data preparation. Production
    pipelines should use ``soxr`` or ``torchaudio.transforms.Resample``; the
    training code never depends on this function for cached features.
    """
    if sr_in == sr_out:
        return wav
    n_out = int(round(wav.shape[-1] * sr_out / sr_in))
    if n_out <= 1:
        return wav[..., :1]
    x = wav.unsqueeze(0) if wav.dim() == 1 else wav
    out = torch.nn.functional.interpolate(
        x.unsqueeze(0), size=n_out, mode="linear", align_corners=True
    ).squeeze(0)
    return out


def to_mono_float(wav: torch.Tensor) -> torch.Tensor:
    """Return a 1-D float tensor, normalising int-like ranges."""
    if wav.dim() > 1:
        wav = wav.mean(dim=0)
    peak = wav.abs().max()
    if peak > 1.5:  # int16-scaled data
        wav = wav / 32768.0
    return wav.float()


# --------------------------------------------------------------------------- #
# Mel filterbank
# --------------------------------------------------------------------------- #
def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
    """HTK mel scale (matches torchaudio's ``mel_scale="htk"``)."""
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 64,
    f_min: float = 50.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Triangular mel filterbank, shape (n_mels, n_fft // 2 + 1), float32."""
    f_max = f_max or sample_rate / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lo, ctr, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        left = (fft_freqs - lo) / max(ctr - lo, 1e-9)
        right = (hi - fft_freqs) / max(hi - ctr, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(left, right))
        fb[i] /= max(fb[i].sum(), 1e-9)  # area normalisation
    return fb.astype(np.float32)


@dataclass
class FrontEndConfig:
    """Feature configuration shared by training, evaluation and deployment."""

    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160          # 10 ms
    win_length: int = 400          # 25 ms
    n_mels: int = 64
    f_min: float = 50.0
    f_max: float | None = None
    top_db: float = 80.0           # dynamic-range floor for the log compression
    frames: int = 100              # 100 frames x 10 ms = 1.0 s window (see docs)
    normalize: str = "per_window"  # "per_window" | "frozen" | "none"
    mean: float = -6.0             # used when normalize == "frozen"
    std: float = 4.0
    # augmentations (train only)
    time_mask: int = 12
    freq_mask: int = 8
    mixup_alpha: float = 0.0
    gain_db: float = 6.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "FrontEndConfig":
        d = dict(d or {})
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        cfg = cls(**{k: v for k, v in d.items() if k in known})
        cfg.extra = extra
        return cfg


class LogMelSpectrogram(nn.Module):
    """Waveform (B, N) or (B, 1, N) -> log-mel (B, n_mels, frames)."""

    def __init__(self, cfg: FrontEndConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "fb", torch.from_numpy(mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max))
        )
        self.register_buffer("window", torch.hann_window(cfg.win_length))

    @property
    def hop_seconds(self) -> float:
        return self.cfg.hop_length / self.cfg.sample_rate

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        spec = torch.stft(
            wav,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spec.abs().pow(2)                       # (B, F, T)
        mel = torch.matmul(self.fb, power)              # (B, n_mels, T)
        logmel = 10.0 * torch.log10(mel.clamp_min(1e-10))
        # dynamic-range clipping relative to the loudest frame of each clip
        peak = logmel.amax(dim=(1, 2), keepdim=True)
        logmel = torch.maximum(logmel, peak - cfg.top_db)

        if cfg.normalize == "per_window":
            mu = logmel.mean(dim=(1, 2), keepdim=True)
            sd = logmel.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
            logmel = (logmel - mu) / sd
        elif cfg.normalize == "frozen":
            logmel = (logmel - cfg.mean) / cfg.std
        return logmel

    # ------------------------------------------------------------------ #
    def fix_length(self, logmel: torch.Tensor) -> torch.Tensor:
        """Tile or centre-crop (B, n_mels, T) to exactly ``cfg.frames`` frames."""
        t = logmel.shape[-1]
        target = self.cfg.frames
        if t < target:
            reps = math.ceil(target / max(t, 1))
            logmel = logmel.repeat(1, 1, reps)[..., :target]
        elif t > target:
            start = (t - target) // 2
            logmel = logmel[..., start : start + target]
        return logmel

    def augment(self, logmel: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        """SpecAugment-style masking on a batch of normalised log-mel patches."""
        cfg = self.cfg
        b, n_mels, frames = logmel.shape
        out = logmel.clone()
        for i in range(b):
            if cfg.freq_mask > 0:
                width = int(torch.randint(0, cfg.freq_mask + 1, (1,), generator=gen))
                if width:
                    f0 = int(torch.randint(0, max(n_mels - width, 1), (1,), generator=gen))
                    out[i, f0 : f0 + width, :] = 0.0
            if cfg.time_mask > 0:
                width = int(torch.randint(0, cfg.time_mask + 1, (1,), generator=gen))
                if width:
                    t0 = int(torch.randint(0, max(frames - width, 1), (1,), generator=gen))
                    out[i, :, t0 : t0 + width] = 0.0
        return out


# --------------------------------------------------------------------------- #
# Helpers used by demo / streaming code
# --------------------------------------------------------------------------- #
def frame_signal(wav: torch.Tensor, window: int, hop: int) -> torch.Tensor:
    """Split a 1-D waveform into overlapping frames -> (n_frames, window)."""
    if wav.dim() > 1:
        wav = wav.mean(dim=0)
    if wav.numel() < window:
        wav = torch.nn.functional.pad(wav, (0, window - wav.numel()))
    frames = wav.unfold(0, window, hop)
    return frames


def rms_db(wav: torch.Tensor) -> float:
    """Root-mean-square level in dBFS; used for the SNR guard in the policy."""
    if wav.numel() == 0:
        return -100.0
    rms = wav.pow(2).mean().sqrt().clamp_min(1e-8)
    return float(20.0 * torch.log10(rms))


def estimate_snr_db(wav: torch.Tensor, sr: int, frame_ms: int = 32) -> float:
    """Crude SNR estimate: loud-frame energy vs. quiet-frame energy.

    Used as (a) an auxiliary supervision target and (b) a gate so that the
    deterrence policy never fires on near-silent recordings.
    """
    fl = max(int(sr * frame_ms / 1000), 1)
    n = wav.numel() // fl
    if n < 4:
        return 0.0
    frames = wav[: n * fl].reshape(n, fl)
    energy = frames.pow(2).mean(dim=1).clamp_min(1e-10)
    db = 10.0 * torch.log10(energy)
    signal = torch.quantile(db, 0.90)
    noise = torch.quantile(db, 0.10)
    return float((signal - noise).clamp(-20.0, 60.0))


def snr_bin(snr_db: float, edges: Tuple[float, ...] = (-5.0, 5.0, 15.0)) -> int:
    """Map SNR in dB to a small categorical bin (auxiliary classification head)."""
    return int(sum(snr_db > e for e in edges))

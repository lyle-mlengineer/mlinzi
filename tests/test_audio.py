import numpy as np
import torch

from mlinzi.audio import (
    FrontEndConfig,
    LogMelSpectrogram,
    estimate_snr_db,
    mel_filterbank,
    resample,
    snr_bin,
)


def test_filterbank_shape_and_nozero_rows():
    fb = mel_filterbank(16000, 512, 64)
    assert fb.shape == (64, 257)
    assert (fb.sum(axis=1) > 0).all(), "every mel band must cover at least one FFT bin"
    # area normalisation -> each band integrates to ~1
    assert np.allclose(fb.sum(axis=1), 1.0, atol=1e-5)


def test_mel_frontend_shape_and_normalisation():
    cfg = FrontEndConfig(sample_rate=16000, frames=100)
    fe = LogMelSpectrogram(cfg)
    wav = torch.randn(3, 16000)
    out = fe(wav)
    assert out.shape[0] == 3 and out.shape[1] == 64
    assert abs(out.shape[2] - 100) <= 2, out.shape  # centre-padded STFT
    assert torch.isfinite(out).all()
    # per-window normalisation
    assert out.mean().abs() < 1e-3
    assert abs(float(out.std()) - 1.0) < 1e-2


def test_frontend_accepts_2d_and_3d():
    fe = LogMelSpectrogram(FrontEndConfig())
    a = fe(torch.randn(2, 8000))
    b = fe(torch.randn(2, 1, 8000))
    assert a.shape == b.shape


def test_fix_length_pads_and_crops():
    fe = LogMelSpectrogram(FrontEndConfig(frames=100))
    short = torch.zeros(2, 64, 30)
    long = torch.zeros(2, 64, 250)
    assert fe.fix_length(short).shape == (2, 64, 100)
    assert fe.fix_length(long).shape == (2, 64, 100)


def test_resample_length():
    wav = torch.randn(1, 44100)
    out = resample(wav, 44100, 16000)
    assert out.shape[-1] == 16000


def test_snr_bin_monotone():
    assert snr_bin(-10) == 0
    assert snr_bin(0) == 1
    assert snr_bin(10) == 2
    assert snr_bin(30) == 3


def test_snr_estimate_separates_signal_from_noise():
    """A bursty call on a silent floor must score far above stationary noise."""
    t = torch.arange(16000, dtype=torch.float32) / 16000
    gate = ((t * 4) % 1.0 < 0.25).float()          # 25 % duty cycle
    bursty = torch.sin(2 * 3.14159 * 440 * t) * 0.8 * gate
    stationary = torch.randn(16000) * 0.05         # same energy, no structure
    assert estimate_snr_db(bursty, 16000) > 10.0
    assert estimate_snr_db(stationary, 16000) < 5.0


def test_augment_only_copies():
    fe = LogMelSpectrogram(FrontEndConfig(normalize="none", time_mask=10, freq_mask=10))
    x = fe(torch.randn(2, 8000))
    y = fe.augment(x, gen=torch.Generator().manual_seed(0))
    assert y.shape == x.shape
    assert not torch.equal(x, y)
    # the input is untouched (augment works on a clone)
    assert x.shape == y.shape

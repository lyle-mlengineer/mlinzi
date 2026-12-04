"""The prediction CLI: shapes, ranges and the threshold contract."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from mlinzi.audio import FrontEndConfig, LogMelSpectrogram
from mlinzi.labels import CLASS_NAMES
from mlinzi.model import build_model
from mlinzi.synth import SynthConfig, synthesise_clip

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def predict_module():
    spec = importlib.util.spec_from_file_location("predict_cli", ROOT / "scripts" / "predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def wav_path(tmp_path_factory) -> Path:
    cfg = SynthConfig(seconds=3.0)
    wav = synthesise_clip([CLASS_NAMES.index("monkey")], cfg, np.random.default_rng(3))
    path = tmp_path_factory.mktemp("audio") / "clicks.wav"
    sf.write(path, wav, cfg.sample_rate)
    return path


def _model():
    m = build_model("mlinzi_xs")  # untrained: shapes and ranges are what we check
    m.eval()
    return m


def test_score_file_covers_every_class(predict_module, wav_path):
    fe = LogMelSpectrogram(FrontEndConfig())
    res = predict_module.score_file(wav_path, _model(), fe, list(CLASS_NAMES), windowed=False)

    assert set(res["probs"]) == set(CLASS_NAMES)
    assert all(0.0 <= p <= 1.0 for p in res["probs"].values())
    assert res["sample_rate"] == 16000
    assert res["duration_s"] == pytest.approx(3.0, abs=0.05)
    assert 0 <= res["snr_bin"] <= 3
    assert res["snr_name"] == predict_module.SNR_NAMES[res["snr_bin"]]


def test_windowed_splits_long_clips(predict_module, wav_path):
    fe = LogMelSpectrogram(FrontEndConfig())
    flat = predict_module.score_file(wav_path, _model(), fe, list(CLASS_NAMES), windowed=False)
    windows = predict_module.score_file(wav_path, _model(), fe, list(CLASS_NAMES), windowed=True)

    assert len(flat["windows"]) == 1
    assert len(windows["windows"]) >= 2
    assert [w["t"] for w in windows["windows"]] == sorted(w["t"] for w in windows["windows"])
    # pooled scores are the max over windows, so a short call is never averaged away
    for name in CLASS_NAMES:
        assert windows["probs"][name] >= min(w["probs"][name] for w in windows["windows"])


def test_threshold_defaults_to_validation(predict_module, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "results.json").write_text(json.dumps({"best": {"best_threshold": 0.31}}), encoding="utf-8")

    thr, source = predict_module.resolve_threshold(run, None)
    assert (thr, source) == (0.31, "validation")

    # an explicit flag always wins, and a run without results falls back safely
    assert predict_module.resolve_threshold(run, 0.5)[0] == 0.5
    assert predict_module.resolve_threshold(tmp_path, None)[1] == "default"


def test_json_payload_is_serialisable(predict_module, wav_path):
    fe = LogMelSpectrogram(FrontEndConfig())
    res = predict_module.score_file(wav_path, _model(), fe, list(CLASS_NAMES), windowed=False)
    payload = {"run": "x", "threshold": 0.25, "results": [res]}
    text = json.dumps(payload)
    assert json.loads(text)["results"][0]["file"] == str(wav_path)
    for p in res["probs"].values():
        assert isinstance(p, float)  # numpy scalars would break strict JSON consumers

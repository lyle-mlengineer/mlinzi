from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from mlinzi.export import export
from mlinzi.train import train


@pytest.fixture()
def tiny_config(tmp_path: Path) -> Path:
    cfg = {
        "name": "tiny",
        "seed": 0,
        "device": "cpu",
        "frontend": {"sample_rate": 16000, "n_fft": 512, "hop_length": 160,
                     "win_length": 400, "n_mels": 64, "frames": 100,
                     "normalize": "per_window"},
        "data": {"synth": {"clips_per_class": 3, "seed": 5, "background_p": 0.2}},
        "model": "mlinzi_xs",
        "epochs": 1,
        "batch_size": 8,
        "lr": 0.003,
        "num_workers": 0,
        "ema": False,
        "run_dir": str(tmp_path / "runs"),
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_train_writes_artifacts_and_predictions(tiny_config: Path, tmp_path: Path):
    result = train(str(tiny_config))
    run_dir = Path(result["run"])
    for name in ("config.yaml", "metrics.jsonl", "results.json", "best.pt", "test_predictions.npz"):
        assert (run_dir / name).exists(), name
    data = np.load(run_dir / "test_predictions.npz")
    assert data["scores"].shape == data["targets"].shape
    assert 0.0 <= result["test"]["mAP"] <= 1.0
    assert 0.0 <= result["test"]["macro_f1"] <= 1.0


def test_export_produces_deployables(tiny_config: Path, tmp_path: Path):
    result = train(str(tiny_config))
    report = export(result["run"], tmp_path / "deploy")
    assert report["params"] > 0
    assert (tmp_path / "deploy" / "mlinzi.torchscript.pt").exists()
    loaded = torch.jit.load(str(tmp_path / "deploy" / "mlinzi.torchscript.pt"))
    logits, aux = loaded(torch.randn(1, 1, 64, 100))
    assert logits.shape == (1, 14) and aux.shape == (1, 4)
    assert report["realtime_factor"] < 1.0, "must run faster than real time on CPU"


def test_policy_simulation_runs_and_is_consistent():
    from mlinzi.labels import DETERRENCE_BANK
    from mlinzi.policy import PolicyConfig
    from mlinzi.sim import SimConfig, run_experiment

    res = run_experiment(SimConfig(seeds=3, night_hours=1.0), PolicyConfig(), pest="monkey")
    assert "closed" in res and "none" in res
    assert res["none"]["plays"] == 0
    # the closed loop must not damage more than doing nothing
    assert res["closed"]["damage"] <= res["none"]["damage"] * 1.02
    assert set(res) >= {"none", "timer", "trigger", "closed"}
    assert "monkey" in DETERRENCE_BANK

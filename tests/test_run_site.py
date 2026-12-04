"""The site-data preflight: layout, audit, manifest, config rendering.

Nothing here trains. The contract under test is "the script refuses to train on
a corpus that cannot support the claims its report would make".
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from mlinzi.labels import CLASS_NAMES, SAFETY_LIMITS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def site():
    spec = importlib.util.spec_from_file_location("run_site", ROOT / "scripts" / "run_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_clip(path: Path, seconds: float = 0.4, sr: int = 16000, channels: int = 1) -> Path:
    """A quiet tone is enough: the preflight reads durations and rates, not content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * seconds)) / sr
    wav = 0.1 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    data = np.stack([wav] * channels, axis=1) if channels > 1 else wav
    sf.write(path, data, sr)
    return path


@pytest.fixture()
def corpus(tmp_path, site):
    root = tmp_path / "site"
    site.scaffold(root)
    for cls in site.PEST_CLASSES:
        for i in range(3):
            _write_clip(root / cls / f"{cls}_{i}.wav")
    for cls in ("frog", "weather"):
        _write_clip(root / cls / f"{cls}_0.wav", sr=44100, channels=2)
    return root


def test_scaffold_creates_every_class_folder(site, tmp_path):
    root = tmp_path / "fresh"
    made = site.scaffold(root)
    assert len(made) == len(CLASS_NAMES)
    assert all((root / c).is_dir() for c in CLASS_NAMES)
    protocol = (root / "README.md").read_text(encoding="utf-8")
    assert "folder-per-label" in protocol.lower() or "Folder-per-label" in protocol
    assert str(SAFETY_LIMITS["max_plays_per_hour"]) in protocol  # caps quoted, not invented


def test_audit_counts_classes_durations_and_rates(site, corpus):
    rep = site.audit(corpus)
    assert rep["files"] == 3 * len(site.PEST_CLASSES) + 2
    for cls in site.PEST_CLASSES:
        assert rep["per_class"][cls]["clips"] == 3
        assert rep["per_class"][cls]["seconds"] == pytest.approx(1.2, abs=0.01)
    # stereo 44.1 kHz negatives are counted and flagged by sample rate, not rejected
    assert rep["per_class"]["frog"]["rates"] == {"44100": 1}
    assert "44100" in str(rep["rates"])


def test_audit_reports_unmapped_folders_and_missing_classes(site, corpus):
    _write_clip(corpus / "unlabelled_bushbabies" / "a.wav")  # a folder the taxonomy cannot map
    rep = site.audit(corpus)
    assert rep["unmapped_folders"] == {"unlabelled_bushbabies": 1}
    # its clip is seen on disk but lands in no class: silent label loss is the
    # failure mode this report exists to make loud
    assert rep["files"] == 3 * len(site.PEST_CLASSES) + 3
    assert sum(v["clips"] for v in rep["per_class"].values()) == rep["files"] - 1
    assert "livestock" in rep["missing_classes"]


def test_alias_maps_site_folder_onto_class(site, corpus):
    _write_clip(corpus / "vervets" / "a.wav")
    rep = site.audit(corpus, aliases={"vervets": "monkey"})
    assert rep["per_class"]["monkey"]["clips"] == 4
    assert "vervets" not in rep["unmapped_folders"]


def test_preflight_fails_on_thin_pest_classes_and_passes_at_floor(site, corpus):
    fails = site.preflight_failures(site.audit(corpus), min_per_class=20)
    assert any("clip(s), floor is 20" in f for f in fails)
    ok = site.preflight_failures(site.audit(corpus), min_per_class=3)
    assert ok == []


def test_preflight_flags_empty_and_unmapped_corpora(site, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert site.preflight_failures(site.audit(empty), min_per_class=1)
    junk = tmp_path / "junk"
    _write_clip(junk / "not_a_class" / "x.wav")
    assert any("map to no Mlinzi class" in f
               for f in site.preflight_failures(site.audit(junk), min_per_class=1))


def test_build_manifest_writes_rows_and_report(site, corpus, tmp_path):
    out = tmp_path / "manifests" / "site.csv"
    report = site.build_manifest(corpus, out, "site", 0.2, 0.2, 0, None)

    header = out.read_text(encoding="utf-8").splitlines()[0]
    assert header == "path,labels,split,dataset"
    assert report["clips_kept"] == report["clips_in"] == site.audit(corpus)["files"]
    assert set(report["splits"]) <= {"train", "val", "test"}
    assert sum(report["splits"].values()) == report["clips_kept"]
    # the report is written beside the manifest and lists what did not map
    side = json.loads(out.with_suffix(".report.json").read_text(encoding="utf-8"))
    assert side["missing_classes"] == report["missing_classes"]
    assert "livestock" in side["missing_classes"]


def test_fuse_manifests_dedupes_by_path(site, corpus, tmp_path):
    a = tmp_path / "a.csv"
    site.build_manifest(corpus, a, "site", 0.2, 0.2, 0, None)
    fused, frep = site.fuse_manifests([a, a], tmp_path / "fused.csv")
    assert frep["clips"] == len(a.read_text(encoding="utf-8").splitlines()) - 1
    assert len(fused.read_text(encoding="utf-8").splitlines()) == frep["clips"] + 1


def test_render_config_points_at_the_manifest(site, tmp_path):
    base = yaml.safe_load((ROOT / "configs" / "mlinzi_s_real.yaml").read_text(encoding="utf-8"))
    out = tmp_path / "cfg.yaml"
    site.render_config(base, "site_2025", Path("data/manifests/site.csv"), 2, "cpu", out)
    cfg = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert cfg["name"] == "site_2025"
    assert cfg["data"]["manifest"] == "data/manifests/site.csv"
    assert (cfg["epochs"], cfg["device"]) == (2, "cpu")
    # the base config must not be mutated in place
    assert base["name"] == "mlinzi_s_fused"

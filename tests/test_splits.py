"""Split assignment: by clip vs by (site, day).

The failure this guards against is quiet: two crops of the same call, or the
same troop on the same night, ending up on opposite sides of the train/test
line and inflating the reported mAP.
"""

from __future__ import annotations

import importlib.util
from collections import defaultdict
from pathlib import Path

import pytest

from mlinzi.labels import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pm():
    spec = importlib.util.spec_from_file_location(
        "prepare_manifest", ROOT / "scripts" / "prepare_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("stem,expected", [
    ("vervet_2026-03-02_night1_003", "2026-03-02"),
    ("vervet_2026_03_02", "2026-03-02"),
    ("vervet_2026.03.02", "2026-03-02"),
    ("vervet_20260302_session", "2026-03-02"),
    ("vervet_2026-3-2", "2026-03-02"),
    ("vervet_night1", "undated"),
    ("vervet_2026-13-02", "undated"),   # month 13: not a date, do not guess
    ("vervet_2026-03-45", "undated"),   # day 45
])
def test_infer_day_formats(pm, tmp_path, stem, expected):
    path = tmp_path / "monkey" / f"{stem}.wav"
    _, day = pm.infer_site_day(path, tmp_path)
    assert day == expected


def test_site_comes_from_the_first_subfolder_under_the_label(pm, tmp_path):
    assert pm.infer_site_day(tmp_path / "monkey" / "siteA" / "x_2026-03-02.wav",
                             tmp_path) == ("siteA", "2026-03-02")
    # no site sub-folder: the fallback tag is used, and the day still resolves
    assert pm.infer_site_day(tmp_path / "monkey" / "x_2026-03-02.wav",
                             tmp_path) == ("default", "2026-03-02")
    assert pm.infer_site_day(tmp_path / "monkey" / "x.wav", tmp_path,
                             site_fallback="plot7") == ("plot7", "undated")


def _rows(n_days=6, sites=("siteA", "siteB"), per_day=3):
    rows = []
    for site in sites:
        for d in range(n_days):
            for i in range(per_day):
                rows.append({"path": f"{site}/2026-03-{d + 1:02d}/clip{i}.wav",
                             "labels": "monkey", "dataset": "site"})
    return rows


def test_group_split_never_leaks_a_day_across_splits(pm):
    rows = _rows()
    placement = pm.split_rows_by_group(
        rows, 0.2, 0.2, 0,
        key_fn=lambda r: pm.infer_site_day(Path(r["path"]), Path(".")))
    by_group = defaultdict(set)
    for r in rows:
        by_group[pm.infer_site_day(Path(r["path"]), Path("."))].add(r["split"])
    assert all(len(s) == 1 for s in by_group.values()), "a (site, day) straddles two splits"
    assert {s for s in placement.values()} == {"train", "val", "test"}


def test_group_split_is_deterministic_and_uses_the_whole_corpus(pm):
    a, b = _rows(), _rows()
    key = lambda r: pm.infer_site_day(Path(r["path"]), Path("."))  # noqa: E731
    pa = pm.split_rows_by_group(a, 0.2, 0.2, 7, key_fn=key)
    pb = pm.split_rows_by_group(b, 0.2, 0.2, 7, key_fn=key)
    assert pa == pb
    assert [r["split"] for r in a] == [r["split"] for r in b]
    assert {r["split"] for r in a} == {"train", "val", "test"}
    assert all(r["split"] in ("train", "val", "test") for r in a)


def test_per_class_split_exposes_an_empty_cell(pm):
    rows = [{"path": "a.wav", "labels": "monkey|dog", "split": "train"},
            {"path": "b.wav", "labels": "monkey", "split": "test"}]
    table = pm.per_class_split(rows)
    assert table["monkey"] == {"train": 1, "val": 0, "test": 1}
    assert table["dog"] == {"train": 1, "val": 0, "test": 0}


def test_clip_split_still_assigns_every_row(pm):
    rows = _rows(n_days=2, sites=("s",), per_day=4)
    pm.split_rows(rows, 0.2, 0.2, 0)
    assert all(r["split"] in ("train", "val", "test") for r in rows)
    assert len({r["split"] for r in rows}) == 3
    assert all(lbl in rows[0]["labels"] for lbl in CLASS_NAMES if lbl in rows[0]["labels"])


def test_label_folder_walks_up_past_site_and_day_folders(pm, tmp_path):
    nested = tmp_path / "monkey" / "siteA" / "2026-03-02" / "clip.wav"
    assert pm.label_folder(nested, tmp_path) == "monkey"
    assert pm.label_folder(tmp_path / "monkey" / "clip.wav", tmp_path) == "monkey"
    assert pm.label_folder(tmp_path / "bushbabies" / "clip.wav", tmp_path) is None


def test_gather_folders_labels_nested_clips_by_class(pm, tmp_path):
    for rel in ("monkey/siteA/2026-03-02/a.wav", "monkey/siteB/2026-03-03/b.wav",
                "dog/siteA/2026-03-02/c.wav"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RIFF")
    items = pm.gather_folders(tmp_path)
    labelled = {path.name: labels for path, labels in items}
    assert labelled["a.wav"] == ["monkey"]
    assert labelled["b.wav"] == ["monkey"]
    assert labelled["c.wav"] == ["dog"]


def test_site_day_split_requires_dates(pm):
    rows = [{"path": f"monkey/a{i}.wav", "labels": "monkey", "dataset": "site"}
            for i in range(6)]
    pm.split_rows_by_group(rows, 0.2, 0.2, 0,
                           key_fn=lambda r: pm.infer_site_day(Path(r["path"]), Path(".")))
    # everything undated collapses into one group, hence one split: the preflight
    # in run_site refuses this rather than reporting an all-train "test" set
    assert len({r["split"] for r in rows}) == 1

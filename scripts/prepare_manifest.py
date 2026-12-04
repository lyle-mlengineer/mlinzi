"""Build a training manifest CSV from a public corpus.

Three input modes:

    # ESC-50 (unpacked): uses meta/esc50.csv
    python scripts/prepare_manifest.py --mode esc50 --input data/raw/ESC-50-master \
        --out data/manifests/esc50.csv

    # One folder per label (Xeno-canto dumps, iNatSounds, own recordings)
    python scripts/prepare_manifest.py --mode folders --input data/raw/xc \
        --out data/manifests/xc.csv

    # Any CSV with a path column and a label column (FSD50K, AudioSet, BEANS)
    python scripts/prepare_manifest.py --mode csv --csv data/raw/fsd50k/dev.csv \
        --path-col fname --label-col labels --audio-root data/raw/fsd50k/audio \
        --out data/manifests/fsd50k.csv

Output columns: path,labels,split,dataset. ``labels`` holds the *Mlinzi* class
name(s) (``|``-separated), i.e. already mapped through ``mlinzi.labels``.
Clips whose labels map to no Mlinzi class are dropped and counted in the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlinzi.audio import AUDIO_EXTENSIONS  # noqa: E402
from mlinzi.labels import CLASS_NAMES, canonical_index  # noqa: E402


def map_labels(raw: Iterable[str]) -> List[str]:
    out: List[str] = []
    for lab in raw:
        idx = canonical_index(lab)
        if idx is not None:
            name = CLASS_NAMES[idx]
            if name not in out:
                out.append(name)
    return out


def split_rows(rows: List[dict], val_frac: float, test_frac: float, seed: int) -> None:
    """Stratified-by-primary-label split assigned in place (keeps classes balanced)."""
    rng = random.Random(seed)
    by_label: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["labels"].split("|")[0]].append(r)
    for label, group in by_label.items():
        rng.shuffle(group)
        n = len(group)
        n_test = max(int(round(n * test_frac)), 0)
        n_val = max(int(round(n * val_frac)), 0)
        if n >= 3:  # guarantee at least one clip per split
            n_test = max(n_test, 1)
            n_val = max(n_val, 1)
        for i, r in enumerate(group):
            if i < n_test:
                r["split"] = "test"
            elif i < n_test + n_val:
                r["split"] = "val"
            else:
                r["split"] = "train"


DATE_PATTERNS = (
    re.compile(r"(?P<y>20\d{2})[-_.](?P<m>\d{1,2})[-_.](?P<d>\d{1,2})"),
    re.compile(r"(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})"),
)

UNDATED = "undated"


def _valid_date(y: str, m: str, d: str) -> bool:
    return 1 <= int(m) <= 12 and 1 <= int(d) <= 31


def _find_day(names: Iterable[str]) -> str | None:
    for name in names:
        for pat in DATE_PATTERNS:
            m = pat.search(name)
            if m and _valid_date(m.group("y"), m.group("m"), m.group("d")):
                return f"{m.group('y')}-{int(m.group('m')):02d}-{int(m.group('d')):02d}"
    return None


def infer_site_day(path: Path, root: Path | None = None, site_fallback: str = "default") -> Tuple[str, str]:
    """(site, day) for one clip, for split-by-site-and-day assignment.

    Site is the first sub-folder below the label folder (``monkey/siteA/...``);
    day is the first date found in the file name or those sub-folder names,
    accepting ``YYYY-MM-DD``, ``YYYY_MM_DD``, ``YYYY.MM.DD`` and ``YYYYMMDD``.
    A clip with no parseable date gets ``UNDATED`` — never a silent guess, because
    every undated clip would otherwise collapse into one group and one split.
    """
    parts: List[str] = []
    if root is not None:
        for pth, rt in ((path, root), (path.resolve(), root.resolve())):
            try:
                parts = list(pth.relative_to(rt).parts[:-1])[1:]  # drop the label folder
                break
            except (ValueError, OSError):
                parts = []
    site = parts[0] if parts else site_fallback
    day = _find_day([path.stem, *reversed(parts)]) or UNDATED
    return site, day


def split_rows_by_group(
    rows: List[dict],
    val_frac: float,
    test_frac: float,
    seed: int,
    key_fn=None,
) -> Dict[Tuple[str, str], str]:
    """Assign whole (site, day) groups to splits so no day or site straddles two.

    Grouped splits are the only honest option for a field corpus: two 1 s crops
    from the same call, or the same troop on the same night, must not land on
    opposite sides of the train/test line. The price is that a class can end up
    absent from a split — ``per_class_split`` in the report makes that visible
    instead of hiding it.
    """
    key_fn = key_fn or (lambda r: (UNDATED, UNDATED))
    rng = random.Random(seed)
    groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)

    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(keys)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    if n >= 3:  # guarantee at least one group per split
        n_test = max(n_test, 1)
        n_val = max(n_val, 1)
    n_test = min(n_test, max(n - 1, 0))
    n_val = min(n_val, max(n - n_test - 1, 0))

    placement: Dict[Tuple[str, str], str] = {}
    for i, key in enumerate(keys):
        split = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
        placement[key] = split
        for r in groups[key]:
            r["split"] = split
    return placement


def per_class_split(rows: List[dict]) -> Dict[str, Dict[str, int]]:
    """class -> {train, val, test} clip counts, for spotting an empty cell."""
    table: Dict[str, Dict[str, int]] = {}
    for r in rows:
        for label in r["labels"].split("|"):
            table.setdefault(label, {"train": 0, "val": 0, "test": 0})[r["split"]] += 1
    return table


def label_folder(path: Path, root: Path | None = None) -> str | None:
    """The nearest ancestor folder that maps to a Mlinzi class.

    Walks up so ``monkey/siteA/2026-03-02/x.wav`` still labels as ``monkey``:
    per-site and per-day sub-folders below the class folder are the layout the
    site protocol recommends, and they must not rename the class.
    """
    root_resolved = root.resolve() if root is not None else None
    for parent in path.parents:
        if parent.resolve() == root_resolved:
            break
        if canonical_index(parent.name) is not None:
            return parent.name
    return None


def gather_folders(root: Path) -> List[Tuple[Path, List[str]]]:
    items: List[Tuple[Path, List[str]]] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            label = label_folder(path, root)
            # keep the top-level folder name as the raw label so the report can
            # name something the user can actually rename or alias
            raw = path.relative_to(root).parts[0] if path.is_relative_to(root) else path.parent.name
            items.append((path, [label or raw]))
    return items


def gather_esc50(root: Path) -> List[Tuple[Path, List[str]]]:
    meta = root / "meta" / "esc50.csv"
    if not meta.exists():
        raise SystemExit(f"expected {meta}")
    items = []
    with open(meta, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            items.append((root / "audio" / row["filename"], [row["category"]]))
    return items


def gather_csv(path: Path, path_col: str, label_col: str, audio_root: Path | None,
               label_sep: str = ";") -> List[Tuple[Path, List[str]]]:
    items = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p = Path(row[path_col])
            if audio_root and not p.is_absolute():
                p = audio_root / p
            labels = [x for x in row[label_col].replace("|", label_sep).split(label_sep) if x.strip()]
            items.append((p, labels))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["folders", "esc50", "csv"], default="folders")
    ap.add_argument("--input", type=Path, default=None, help="corpus root (folders/esc50 modes)")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--path-col", default="path")
    ap.add_argument("--label-col", default="labels")
    ap.add_argument("--label-sep", default=";")
    ap.add_argument("--audio-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-by", choices=["clip", "site_day"], default="clip",
                    help="clip: stratified shuffle (default); site_day: whole (site, day) "
                         "groups, so no day or site straddles train/test")
    ap.add_argument("--site-name", default="default",
                    help="site tag used when recordings are not in per-site sub-folders")
    ap.add_argument("--dataset", default=None, help="name recorded in the manifest")
    ap.add_argument("--limit", type=int, default=None, help="max clips per class")
    args = ap.parse_args()

    if args.mode == "folders":
        if not args.input:
            raise SystemExit("--input required for folders mode")
        items = gather_folders(args.input)
    elif args.mode == "esc50":
        if not args.input:
            raise SystemExit("--input required for esc50 mode")
        items = gather_esc50(args.input)
    else:
        if not args.csv:
            raise SystemExit("--csv required for csv mode")
        items = gather_csv(args.csv, args.path_col, args.label_col, args.audio_root, args.label_sep)

    rows: List[dict] = []
    stats = Counter()
    unmapped = Counter()
    for path, raw_labels in items:
        mapped = map_labels(raw_labels)
        if not mapped:
            unmapped[raw_labels[0] if raw_labels else "?"] += 1
            continue
        stats.update(mapped)
        rows.append({
            "path": str(path).replace("\\", "/"),
            "labels": "|".join(mapped),
            "dataset": args.dataset or (args.input.name if args.input else args.csv.stem),
        })

    if args.limit:
        kept, per_class = [], Counter()
        for r in rows:
            primary = r["labels"].split("|")[0]
            if per_class[primary] < args.limit:
                per_class[primary] += 1
                kept.append(r)
        rows = kept

    groups: Dict[Tuple[str, str], str] = {}
    if args.split_by == "site_day":
        corpus_root = args.input if args.mode in ("folders", "esc50") else args.audio_root
        groups = split_rows_by_group(
            rows, args.val_frac, args.test_frac, args.seed,
            key_fn=lambda r: infer_site_day(Path(r["path"]), corpus_root, args.site_name))
    else:
        split_rows(rows, args.val_frac, args.test_frac, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "labels", "split", "dataset"])
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "source": str(args.csv or args.input),
        "mode": args.mode,
        "clips_in": len(items),
        "clips_kept": len(rows),
        "coverage": round(len(rows) / max(len(items), 1), 4),
        "splits": dict(Counter(r["split"] for r in rows)),
        "split_by": args.split_by,
        "groups": {"|".join(k): v for k, v in sorted(groups.items())},
        "per_class_split": per_class_split(rows),
        "per_class": dict(stats),
        "unmapped_labels": dict(unmapped.most_common(25)),
        "missing_classes": [c for c in CLASS_NAMES if c not in stats],
    }
    report_path = args.out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "unmapped_labels"}, indent=2))
    print(f"[manifest] {args.out}  report -> {report_path}")


if __name__ == "__main__":
    main()

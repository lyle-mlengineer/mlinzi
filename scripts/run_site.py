"""The site-data path: one command from a recording folder to a trained, exported model.

    python scripts/run_site.py --scaffold          # create data/raw/site_2025/<class>/ + protocol
    # ... record ...
    python scripts/run_site.py --dry-run           # audit the corpus, print the plan, change nothing
    python scripts/run_site.py                     # audit -> manifest -> train -> evaluate -> export

Layout (folder per label, anything below it, any depth):

    data/raw/site_2025/
      monkey/        vervet_2026-03-02_night1.wav ...
      baboon/
      bird_flock/
      frog/          <- put your site negatives here: the negatives that matter
      ...

Folder names are mapped onto the Mlinzi taxonomy through ``mlinzi.labels``
aliases, so ``vervet``/``chlorocebus`` land on ``monkey``. Site names that the
alias table does not know are reported rather than guessed: pass
``--alias vervets=monkey`` to teach it, or fix the folders.

The preflight is the point of this script. Training on a corpus with three empty
classes and five clips in another produces a confident-looking model that is
wrong about exactly the animals at your site, so the default is to **stop and
print the coverage table** until every pest class clears ``--min-per-class``
(``--allow-gaps`` overrides, and the gap list is written into the manifest
report either way).

Every split is assigned by the shared ``prepare_manifest`` logic: by clip, in a
stratified shuffle. For the numbers you would publish, use
``--split-by site_day`` (or curate the CSV by hand) so that no day or site
appears in two splits — see docs/datasets.md §4.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import yaml  # noqa: E402

from mlinzi.audio import AUDIO_EXTENSIONS  # noqa: E402
from mlinzi.labels import CLASS_NAMES, SAFETY_LIMITS, canonical_index  # noqa: E402

UNDATED = "undated"

PEST_CLASSES = [c for c in CLASS_NAMES if c not in ("livestock", "dog", "human", "frog",
                                                    "weather", "engine")]

PROTOCOL = """# Site recordings - Mlinzi

Folder-per-label. One folder per Mlinzi class; recordings can sit at any depth
underneath, and file names are free (a ``<species>_<date>_<session>`` name is
recommended so you can rebuild splits by day or by site later).

## What to record

| folder | what goes in it |
|---|---|
| `monkey/` `baboon/` `ape/` | calls, alarm calls, troop movement noise from the pest primates at the plot |
| `rodent/` | rustling, gnawing, squeaks in the crop |
| `bird_flock/` | flock calls and wing noise (the raiding species, not songbirds at dawn) |
| `wild_pig/` | grunts, rooting, snout-in-soil |
| `elephant/` | rumble, trumpet, breaking branches |
| `insect_swarm/` | locust/armyworm swarm or dense cricket bed |
| `livestock/` `dog/` `human/` | non-targets: these must never trigger playback |
| `frog/` `weather/` `engine/` | site negatives: rain on the housing, wind, generators, frogs at night |

The last two rows are the highest-value recordings on this list. Public corpora
do not contain the sounds that cause *your* false alarms.

## How to record

- 16 kHz or higher, mono preferred, WAV (44.1/48 kHz stereo is resampled).
- 1-5 s per clip, one call per clip where possible; trim silence at the edges.
- **Put a date in the file name** (`vervet_2026-03-02_night1_003.wav`) and, if
  you have more than one plot, a per-site sub-folder (`monkey/siteA/...`). That
  is what `--split-by site_day` needs to keep a whole night on one side of the
  train/test line.
- Night sessions are the ones that matter: record the same hours the device runs.
- Keep whole nights or hours of site negatives too; they can be chopped later.

## Aim for

- >= 20 clips per class to clear the preflight floor, >= 200 per pest class for
  a usable detector, and a few hundred/thousand windows of site negatives.
- **At least two recording days per class**, ideally two sites, so a held-out
  day or site exists for an honest test number. Splitting by clip inflates mAP.
- A written record of the nights you left out of training (they are the test set).

## Before you deploy sound

Playback is an intervention on wild animals. Confirm permits (protected
species, noise ordinance, protected areas), avoid predator-call playback where
protected predators or nesting birds are present, and set the device caps from
`mlinzi.labels.SAFETY_LIMITS` (<= {h} plays/h, <= {n} plays/night) rather than
raising them. Log detections and verification outcomes, not audio, by default.
""".format(h=SAFETY_LIMITS["max_plays_per_hour"], n=SAFETY_LIMITS["max_plays_per_night"])


# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _prepare_manifest_module():
    """Import scripts/prepare_manifest.py so the split logic has exactly one home."""
    spec = importlib.util.spec_from_file_location(
        "prepare_manifest", ROOT / "scripts" / "prepare_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def canonical_site_day(path: Path, root: Path, site_fallback: str = "default"):
    """(site, day) via prepare_manifest's parser, so one convention serves both CLIs."""
    return _prepare_manifest_module().infer_site_day(path, root, site_fallback)


def scaffold(root: Path) -> List[Path]:
    """Create the folder-per-label layout plus the recording protocol."""
    made = []
    for name in CLASS_NAMES:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        made.append(d)
    (root / "README.md").write_text(PROTOCOL, encoding="utf-8")
    return made


def _duration(path: Path) -> Tuple[float, int]:
    try:
        info = sf.info(str(path))
        return info.frames / max(info.samplerate, 1), info.samplerate
    except Exception:
        return 0.0, 0


def audit(root: Path, aliases: Dict[str, str] | None = None) -> dict:
    """Scan the corpus and report per-class coverage, gaps and mapping problems.

    No model, no training, no writes: this is what the preflight decision is
    made on, and it is the part worth testing.
    """
    aliases = {k.lower(): v for k, v in (aliases or {}).items()}
    per_class: Dict[str, dict] = {c: {"clips": 0, "seconds": 0.0, "rates": Counter(),
                                      "short": 0, "path": []} for c in CLASS_NAMES}
    unmapped: Counter = Counter()
    by_rate: Counter = Counter()
    files, total_s, broken = 0, 0.0, []

    pm = _prepare_manifest_module()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        files += 1
        # same folder resolution as the manifest builder: nearest mapping ancestor,
        # so per-site/per-day sub-folders never rename the class
        folder = pm.label_folder(path, root) or (
            path.relative_to(root).parts[0] if path.is_relative_to(root) else path.parent.name)
        name = aliases.get(folder.lower(), folder)
        idx = canonical_index(name)
        if idx is None:
            unmapped[folder] += 1
            continue
        dur, rate = _duration(path)
        if dur <= 0.0:
            broken.append(str(path))
            continue
        cls = CLASS_NAMES[idx]
        per_class[cls]["clips"] += 1
        per_class[cls]["seconds"] += dur
        per_class[cls]["rates"][rate] += 1
        per_class[cls]["path"].append(str(path).replace("\\", "/"))
        total_s += dur
        by_rate[rate] += 1
        if dur < 0.3:
            per_class[cls]["short"] += 1

    groups: Counter = Counter()
    undated = 0
    for cls, v in per_class.items():
        for raw in v["path"]:
            site, day = canonical_site_day(Path(raw), root)
            groups[f"{site}|{day}"] += 1
            undated += day == UNDATED
    missing = [c for c in CLASS_NAMES if per_class[c]["clips"] == 0]
    return {
        "root": str(root),
        "files": files,
        "seconds": round(total_s, 2),
        "rates": {str(k): v for k, v in by_rate.most_common()},
        "per_class": {c: {"clips": v["clips"], "seconds": round(v["seconds"], 2),
                          "short_clips": v["short"],
                          "rates": {str(k): n for k, n in v["rates"].most_common()},
                          "paths": v["path"]}
                      for c, v in per_class.items()},
        "missing_classes": missing,
        "groups": dict(groups.most_common()),
        "undated_clips": undated,
        "unmapped_folders": dict(unmapped.most_common()),
        "unreadable_files": broken,
    }


def preflight_warnings(report: dict, split_by: str) -> List[str]:
    """Non-fatal problems worth saying out loud before a run."""
    warns = []
    n = report["files"]
    if split_by != "site_day":
        if n and report["groups"] and len(report["groups"]) < 5:
            warns.append(f"only {len(report['groups'])} (site, day) group(s): a clip-level split "
                         f"will put clips from the same session on both sides of train/test — "
                         f"consider --split-by site_day")
        return warns
    if report["undated_clips"]:
        frac = report["undated_clips"] / max(n, 1)
        warns.append(f"{report['undated_clips']} clip(s) ({frac:.0%}) have no date in the path "
                     f"and will collapse into a single '{UNDATED}' group — put a date in the "
                     f"file or folder name")
    return warns


def preflight_failures(report: dict, min_per_class: int, split_by: str = "clip") -> List[str]:
    """Everything that should stop a training run, as human-readable lines."""
    fails = []
    if report["files"] == 0:
        fails.append(f"no audio files under {report['root']} "
                     f"(expected {','.join(AUDIO_EXTENSIONS)} in per-class folders)")
        return fails
    for cls in PEST_CLASSES:
        n = report["per_class"][cls]["clips"]
        if n < min_per_class:
            fails.append(f"pest class '{cls}' has {n} clip(s), floor is {min_per_class}")
    if report["unmapped_folders"]:
        fails.append("folders that map to no Mlinzi class: "
                     + ", ".join(sorted(report["unmapped_folders"]))
                     + "  (use --alias <folder>=<class>, or rename the folder)")
    if report["unreadable_files"]:
        fails.append(f"{len(report['unreadable_files'])} unreadable file(s)")
    if split_by == "site_day":
        groups = [k for k in report["groups"] if not k.endswith("|" + UNDATED)]
        if len(groups) < 3:
            fails.append(f"--split-by site_day needs at least 3 dated (site, day) groups to "
                         f"hold out a day; found {len(groups)}")
        if report["undated_clips"] == report["files"] and report["files"]:
            fails.append("--split-by site_day needs dates in the file or folder names; "
                         "none of the clips has one")
    return fails


def build_manifest(root: Path, out: Path, dataset: str, val_frac: float, test_frac: float,
                   seed: int, aliases: Dict[str, str] | None,
                   split_by: str = "clip") -> dict:
    """Write the manifest CSV + report using prepare_manifest's own split logic."""
    pm = _prepare_manifest_module()
    aliases = {k.lower(): v for k, v in (aliases or {}).items()}
    items = pm.gather_folders(root)

    rows, stats, unmapped = [], Counter(), Counter()
    for path, raw_labels in items:
        mapped = pm.map_labels([aliases.get(l.lower(), l) for l in raw_labels])
        if not mapped:
            unmapped[raw_labels[0] if raw_labels else "?"] += 1
            continue
        stats.update(mapped)
        rows.append({"path": str(path).replace("\\", "/"), "labels": "|".join(mapped),
                     "dataset": dataset})

    groups = {}
    if split_by == "site_day":
        groups = pm.split_rows_by_group(
            rows, val_frac, test_frac, seed,
            key_fn=lambda r: pm.infer_site_day(Path(r["path"]), root))
    else:
        pm.split_rows(rows, val_frac, test_frac, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "labels", "split", "dataset"])
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "source": str(root), "mode": "folders", "dataset": dataset,
        "clips_in": len(items), "clips_kept": len(rows),
        "splits": dict(Counter(r["split"] for r in rows)),
        "split_by": split_by,
        "groups": {"|".join(k): v for k, v in sorted(groups.items())},
        "per_class_split": pm.per_class_split(rows),
        "per_class": dict(stats),
        "unmapped_labels": dict(unmapped.most_common(25)),
        "missing_classes": [c for c in CLASS_NAMES if c not in stats],
    }
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def fuse_manifests(paths: Sequence[Path], out: Path) -> Tuple[Path, dict]:
    """Concatenate manifests (site + public corpora), deduplicating by path."""
    seen, rows, per_split = set(), [], Counter()
    for p in paths:
        with open(p, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["path"] in seen:
                    continue
                seen.add(row["path"])
                rows.append(row)
                per_split[row["split"]] += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "labels", "split", "dataset"])
        writer.writeheader()
        writer.writerows(rows)
    return out, {"sources": [str(p) for p in paths], "clips": len(rows),
                 "splits": dict(per_split),
                 "per_dataset": dict(Counter(r["dataset"] for r in rows))}


def render_config(base: dict, name: str, manifest: Path, epochs: int | None,
                  device: str | None, out: Path) -> Path:
    """A resolved config for this run: manifest path, run name, optional overrides."""
    cfg = json.loads(json.dumps(base))  # deep copy through JSON (configs are plain data)
    cfg["name"] = name
    cfg.setdefault("data", {})["manifest"] = Path(manifest).as_posix()  # portable in configs
    if epochs is not None:
        cfg["epochs"] = int(epochs)
    if device is not None:
        cfg["device"] = device
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def print_audit(report: dict, min_per_class: int) -> None:
    n_c = len(CLASS_NAMES)
    print(f"[site] {report['root']}: {report['files']} file(s), {report['seconds']:.1f} s, "
          f"{len(CLASS_NAMES) - len(report['missing_classes'])}/{n_c} classes present")
    if report["rates"]:
        rates = ", ".join(f"{r} Hz x{n}" for r, n in report["rates"].items())
        print(f"[site] sample rates: {rates}  (resampled to the front-end rate)")
    print(f"\n  {'class':<14s} {'clips':>6s} {'seconds':>8s}  {'rate(s)':<18s} status")
    for cls in CLASS_NAMES:
        v = report["per_class"][cls]
        rates = ",".join(v["rates"]) or "-"
        if v["clips"] == 0:
            status = "MISSING" if cls in PEST_CLASSES else "absent (allowed)"
        elif cls in PEST_CLASSES and v["clips"] < min_per_class:
            status = f"below floor ({min_per_class})"
        elif v["short_clips"]:
            status = f"ok, {v['short_clips']} clip(s) < 0.3 s"
        else:
            status = "ok"
        print(f"  {cls:<14s} {v['clips']:6d} {v['seconds']:8.1f}  {rates:<18s} {status}")
    if report["unmapped_folders"]:
        print("\n  unmapped folders: " + ", ".join(
            f"{k} ({n})" for k, n in report["unmapped_folders"].items()))
    if report.get("groups"):
        dated = sum(1 for k in report["groups"] if not k.endswith("|" + UNDATED))
        print(f"\n  recording groups: {len(report['groups'])} (site, day) pair(s), "
              f"{dated} dated, {report['undated_clips']} undated clip(s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "site_2025",
                    help="folder-per-label corpus root")
    ap.add_argument("--name", default=None, help="run name (default: the data folder name)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "mlinzi_s_real.yaml",
                    help="base config for the student")
    ap.add_argument("--manifest-out", type=Path, default=None,
                    help="manifest CSV (default: data/manifests/<name>.csv)")
    ap.add_argument("--fuse", nargs="*", type=Path, default=None,
                    help="extra manifests to concatenate (ESC-50/FSD50K), dedup by path")
    ap.add_argument("--alias", nargs="*", default=None, metavar="FOLDER=CLASS",
                    help="map a site folder name onto a class, e.g. vervets=monkey")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-by", choices=["clip", "site_day"], default="clip",
                    help="clip: stratified shuffle; site_day: whole (site, day) groups so no "
                         "night or plot straddles train/test (recommended for field data)")
    ap.add_argument("--min-per-class", type=int, default=20,
                    help="preflight floor for pest classes (default 20)")
    ap.add_argument("--allow-gaps", action="store_true",
                    help="train even when the preflight fails (gaps are still reported)")
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument("--device", default=None, help="override config device (e.g. cpu)")
    ap.add_argument("--scaffold", action="store_true", help="create the folder layout and stop")
    ap.add_argument("--dry-run", action="store_true", help="audit and print the plan, write nothing")
    ap.add_argument("--no-train", action="store_true", help="build the manifest/config only")
    ap.add_argument("--no-export", action="store_true", help="skip the int8/TorchScript export")
    args = ap.parse_args()

    root = args.data if args.data.is_absolute() else ROOT / args.data
    name = args.name or root.name

    aliases: Dict[str, str] = {}
    for item in args.alias or []:
        if "=" not in item:
            raise SystemExit(f"--alias expects FOLDER=CLASS, got {item!r}")
        k, v = item.split("=", 1)
        if v not in CLASS_NAMES:
            raise SystemExit(f"--alias {item!r}: {v!r} is not a Mlinzi class\n"
                             f"available: {list(CLASS_NAMES)}")
        aliases[k] = v

    if args.scaffold:
        made = scaffold(root)
        print(f"[scaffold] {root}: {len(made)} class folder(s) + README.md")
        print(f"  next: drop recordings in, then\n"
              f"        python scripts/run_site.py --data {args.data} --dry-run")
        return

    if not root.exists():
        raise SystemExit(f"no corpus at {root}\n"
                         f"create the layout with:\n"
                         f"    python scripts/run_site.py --scaffold --data {args.data}")

    report = audit(root, aliases)
    print_audit(report, args.min_per_class)
    fails = preflight_failures(report, args.min_per_class, args.split_by)
    warns = preflight_warnings(report, args.split_by)
    report["preflight"] = {"min_per_class": args.min_per_class, "split_by": args.split_by,
                           "failures": fails, "warnings": warns, "passed": not fails}
    for w in warns:
        print(f"\n[preflight] warning: {w}")
    if not args.dry_run:
        audit_path = ROOT / "results" / f"{name}_preflight.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest_out = args.manifest_out or (ROOT / "data" / "manifests" / f"{name}.csv")
    config_out = ROOT / "configs" / "_site" / f"{name}.yaml"
    curves = ["--config", str(config_out.relative_to(ROOT))]
    plan = [f"python -m mlinzi.train {' '.join(curves)}",
            f"python -m mlinzi.evaluate --run runs/{name}"]
    if not args.no_export:
        plan.append(f"python -m mlinzi.export --run runs/{name} --out deploy/")
    print(f"\n[split] {args.split_by}" + (
        "  (whole (site, day) groups held out)" if args.split_by == "site_day" else
        "  (stratified by clip: fine for public corpora, not for field claims)"))

    if fails:
        print("\n[preflight] FAILED:")
        for f in fails:
            print(f"  - {f}")
        if not args.allow_gaps:
            print("\n  nothing was trained. Fix the corpus, or pass --allow-gaps to proceed\n"
                  "  anyway (the gaps will be recorded in the manifest report).")
            raise SystemExit(2)
        print("\n  continuing because --allow-gaps was given.")

    if args.dry_run:
        print("\n[plan] would write:")
        print(f"  manifest -> {manifest_out.relative_to(ROOT)}")
        print(f"  config   -> {config_out.relative_to(ROOT)}")
        print("[plan] would run:")
        for line in plan:
            print(f"  {line}")
        return

    mreport = build_manifest(root, manifest_out, name, args.val_frac, args.test_frac,
                             args.seed, aliases, args.split_by)
    print(f"\n[manifest] {manifest_out.relative_to(ROOT)}  clips={mreport['clips_kept']} "
          f"splits={mreport['splits']}  split_by={args.split_by}")
    if args.split_by == "site_day":
        print("  groups: " + ", ".join(f"{k}->{v}" for k, v in sorted(mreport["groups"].items())))
        empty = [f"{c}.{s}" for c, row in mreport["per_class_split"].items()
                 for s in ("train", "val", "test") if row[s] == 0]
        if empty:
            print(f"  WARNING: class/split cells with no clips: {', '.join(empty)}\n"
                  f"  holding out whole nights means a rare class can miss a split; add more"
                  f" days for it, or accept and report the gap")
    if mreport["unmapped_labels"]:
        print(f"  dropped unmapped: {mreport['unmapped_labels']}")
    final_manifest = manifest_out
    if args.fuse:
        fused, freport = fuse_manifests([manifest_out, *args.fuse],
                                        manifest_out.with_name(manifest_out.stem + "_fused.csv"))
        print(f"[fuse] {fused.relative_to(ROOT)}  clips={freport['clips']} "
              f"by dataset={freport['per_dataset']}")
        final_manifest = fused

    base = yaml.safe_load((args.config if args.config.is_absolute()
                           else ROOT / args.config).read_text(encoding="utf-8"))
    cfg_path = render_config(base, name, final_manifest, args.epochs, args.device, config_out)
    print(f"[config] {cfg_path.relative_to(ROOT)}  manifest={final_manifest.relative_to(ROOT)} "
          f"epochs={base.get('epochs') if args.epochs is None else args.epochs} "
          f"device={args.device or base.get('device')}")

    if args.no_train:
        print("\n[plan] --no-train, so nothing else ran. Next:")
        for line in plan:
            print(f"  {line}")
        return

    from mlinzi.train import train

    print("\n" + "=" * 74)
    print(f"training {name}")
    print("=" * 74)
    result = train(str(cfg_path))
    print(f"[train] best epoch {result['best']['epoch']}  test mAP {result['test']['mAP']:.4f}  "
          f"macro-F1 {result['test']['best_f1']:.4f}  -> {result['run']}")

    if not args.no_export:
        from mlinzi.export import export

        deploy = export(ROOT / result["run"], ROOT / "deploy")
        print(f"[export] int8 {deploy['int8_bytes']/1e6:.2f} MB  "
              f"fp32 {deploy['torchscript_bytes']/1e6:.2f} MB  "
              f"RTF {deploy['realtime_factor']:.4f}")
    print(f"\n[done] runs/{name}  ·  score a clip: python scripts/predict.py "
          f"--run runs/{name} clip.wav")


if __name__ == "__main__":
    main()

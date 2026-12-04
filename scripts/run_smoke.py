"""End-to-end smoke run.

    python scripts/run_smoke.py            # full (~3-5 min on a laptop CPU)
    python scripts/run_smoke.py --fast     # reduced, used by CI

Steps: train teacher -> distil student -> evaluate -> export -> policy simulation
-> figures. Everything lands in ``runs/``, ``deploy/``, ``results/`` and
``assets/``. Results on synthetic audio are labelled as such everywhere they are
reported; they verify the pipeline, not field accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from mlinzi.export import export  # noqa: E402
from mlinzi.figures import (  # noqa: E402
    architecture_diagram,
    deployment_figure,
    per_class_ap,
    policy_sim_figure,
    reliability_diagram,
    training_curves,
)
from mlinzi.metrics import summarise  # noqa: E402
from mlinzi.policy import PolicyConfig  # noqa: E402
from mlinzi.sim import SimConfig, run_experiment  # noqa: E402
from mlinzi.train import train  # noqa: E402
from mlinzi.labels import CLASS_NAMES  # noqa: E402


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def dump_yaml(cfg: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="smaller/faster smoke run for CI")
    ap.add_argument("--seeds", type=int, default=20, help="simulation seeds")
    ap.add_argument("--nights", type=float, default=8.0, help="simulated hours per night")
    args = ap.parse_args()

    runs = ROOT / "runs"
    cfg_dir = ROOT / "configs" / "_smoke"
    assets = ROOT / "assets"
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    teacher_cfg = load_yaml(ROOT / "configs" / "teacher_synth.yaml")
    student_cfg = load_yaml(ROOT / "configs" / "distill_synth.yaml")
    plain_cfg = load_yaml(ROOT / "configs" / "mlinzi_s_synth.yaml")

    if args.fast:
        for cfg in (teacher_cfg, student_cfg, plain_cfg):
            cfg["epochs"] = 2
            cfg["data"]["synth"]["clips_per_class"] = 6
            cfg["batch_size"] = 16

    print("=" * 78)
    print("1/5  teacher (mlinzi_l) on synthetic audio")
    print("=" * 78)
    teacher_result = train(str(dump_yaml(teacher_cfg, cfg_dir / "teacher.yaml")))

    print("=" * 78)
    print("2/5  student (mlinzi_s) + knowledge distillation")
    print("=" * 78)
    student_result = train(str(dump_yaml(student_cfg, cfg_dir / "distill.yaml")))

    print("=" * 78)
    print("3/5  ablation: identical student trained from scratch (no KD)")
    print("=" * 78)
    plain_cfg["name"] = "mlinzi_s_scratch"
    scratch_result = train(str(dump_yaml(plain_cfg, cfg_dir / "scratch.yaml")))

    print("=" * 78)
    print("4/5  test-set summary + export")
    print("=" * 78)
    summaries = {}
    for tag, res in (("distilled", student_result), ("scratch", scratch_result), ("teacher", teacher_result)):
        run_dir = Path(res["run"])
        data = np.load(run_dir / "test_predictions.npz")
        # operating threshold comes from VALIDATION (never tuned on test)
        thr = float(res.get("best", {}).get("best_threshold") or res["test"]["best_threshold"])
        summary = summarise(data["targets"], data["scores"], CLASS_NAMES, threshold=thr)
        summaries[tag] = summary
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    deploy_report = export(runs / "mlinzi_s_distill", ROOT / "deploy")
    (results_dir / "deploy_report.json").write_text(json.dumps(deploy_report, indent=2), encoding="utf-8")

    print("=" * 78)
    print("5/5  closed-loop policy simulation")
    print("=" * 78)
    sim_cfg = SimConfig(seeds=args.seeds, night_hours=args.nights)
    sim_cfg.seeds = max(args.seeds // 4, 4) if args.fast else args.seeds
    sim_results = run_experiment(sim_cfg, PolicyConfig())
    (results_dir / "policy_sim.json").write_text(json.dumps(sim_results, indent=2), encoding="utf-8")
    for k, v in sim_results.items():
        print(f"  {k:<24} damage={v['damage']:8.1f}  plays={v['plays']:6.1f}  "
              f"efficacy={v['efficacy']:.3f}  wasted={v['wasted_frac']:.3f}")

    print("=" * 78)
    print("figures")
    print("=" * 78)
    figs = [
        training_curves(runs / "mlinzi_s_distill" / "results.json", assets / "fig_training_curves.png"),
        per_class_ap(runs / "mlinzi_s_distill" / "summary.json", assets / "fig_per_class_ap.png",
                     title="Per-class AP (synthetic smoke corpus)"),
        reliability_diagram(runs / "mlinzi_s_distill" / "test_predictions.npz", assets / "fig_calibration.png"),
        architecture_diagram(assets / "fig_architecture.png"),
        policy_sim_figure(results_dir / "policy_sim.json", assets / "fig_policy_sim.png"),
        deployment_figure(results_dir / "deploy_report.json", assets / "fig_deployment.png"),
    ]

    report = {
        "synthetic_run": True,
        "note": "All numbers here come from synthetic audio and verify the pipeline only.",
        "teacher": {k: teacher_result[k] for k in ("model", "params", "test", "best")},
        "student_distilled": {k: student_result[k] for k in ("model", "params", "test", "best")},
        "student_scratch": {k: scratch_result[k] for k in ("model", "params", "test", "best")},
        "kd_gain_mAP": student_result["test"]["mAP"] - scratch_result["test"]["mAP"],
        "deploy": {k: v for k, v in deploy_report.items() if k != "classes"},
        "policy_sim": sim_results,
        "figures": [str(p.relative_to(ROOT)) for p in figs],
    }
    (results_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n[done] results/smoke_report.json")
    print(f"  student  mAP={student_result['test']['mAP']:.4f}  "
          f"scratch mAP={scratch_result['test']['mAP']:.4f}  "
          f"KD gain={report['kd_gain_mAP']:+.4f}")
    print(f"  params={student_result['params']}  int8 bytes={deploy_report.get('int8_bytes')}")
    for p in figs:
        print(f"  figure -> {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

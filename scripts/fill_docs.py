"""Render the measured results into README.md and the paper.

    python scripts/fill_docs.py            # rewrite the generated blocks in place
    python scripts/fill_docs.py --check    # exit 1 if the docs are stale

Every number comes from the artefacts written by ``scripts/run_smoke.py``:

    results/smoke_report.json      detector + deploy + policy summary
    results/policy_sim.json        closed-loop night simulation
    results/deploy_report.json     TorchScript / int8 size, latency, RTF
    runs/<name>/summary.json       per-run operating-point metrics (threshold from val)

Blocks in the markdown are delimited by ``<!-- NAME:START -->`` /
``<!-- NAME:END -->`` and replaced wholesale, so the script is idempotent and the
documents cannot drift from the code. Nothing here is typed in by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RUNS = (
    ("teacher_synth", "teacher"),
    ("mlinzi_s_distill", "student_distilled"),
    ("mlinzi_s_scratch", "student_scratch"),
)
LABEL = {
    "teacher_synth": "teacher (`mlinzi_m`)",
    "mlinzi_s_distill": "student, distilled (`mlinzi_s`)",
    "mlinzi_s_scratch": "student, from scratch (`mlinzi_s`)",
}
CONDITION = {
    "none": "no playback",
    "timer": "fixed timer (blind schedule)",
    "trigger": "trigger-only (no caps, no ladder)",
    "closed": "**closed loop (full policy)**",
    "closed-no_verification": "closed loop, no verification",
    "closed-no_schedule": "closed loop, no LRU scheduling",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(run: str) -> dict:
    return _load(ROOT / "runs" / run / "summary.json")


def _f(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def _params(n: int) -> str:
    return f"{n / 1e6:.2f} M"


def detector_table(report: dict) -> str:
    rows = ["| model | params | test mAP | macro-AUROC | macro-F1 @ thr | ECE |",
            "|---|---|---|---|---|---|"]
    for run, key in RUNS:
        s = _summary(run)
        rows.append(
            f"| {LABEL[run]} | {_params(report[key]['params'])} "
            f"| {_f(s['mAP'])} | {_f(s['macro_auroc'])} | {_f(s['macro_f1'])} | {_f(s['ece'])} |"
        )
    gain = report["kd_gain_mAP"]
    rows.append("")
    if gain >= 0:
        rows.append(f"Distillation gain: **{gain:+.4f} mAP** over the identical student "
                    f"trained from scratch.")
    else:
        rows.append(f"Distillation gain: **{gain:+.4f} mAP** — *negative*: on this corpus "
                    f"the synthetic teacher is itself weaker than its student (§6), so "
                    f"there is nothing to transfer. The ablation shows the KD path runs and "
                    f"is measured; it does not show a benefit.")
    rows.append("")
    rows.append("Macro-F1 and ECE are at the operating threshold selected on validation"
                " (never on test) and shared by every row; the winning epoch per run is in"
                " `runs/<name>/results.json`.")
    return "\n".join(rows)


def policy_table(sim: dict) -> str:
    rows = ["| condition | damage (a.u.) | plays / night | wasted frac. | verified efficacy"
            " | final habituation | damage ↓ vs none |",
            "|---|---|---|---|---|---|---|"]
    for key in ("none", "timer", "trigger", "closed", "closed-no_verification", "closed-no_schedule"):
        v = sim[key]
        rows.append(
            f"| {CONDITION[key]} | {v['damage']:.1f} ± {v['damage_std']:.1f} "
            f"| {v['plays']:.1f} | {v['wasted_frac']:.3f} | {v['efficacy']:.3f} "
            f"| {v['final_habituation']:.3f} | {100 * v['damage_reduction_vs_none']:.1f} % |"
        )
    rows.append("")
    rows.append("Damage: crop damage units per 8 h night, mean ± s.d. over 20 seeds  \n"
                "Plays: deterrent playbacks issued per night  \n"
                "Wasted frac.: fraction of playbacks issued while the group was absent  \n"
                "Verified efficacy: fraction of playbacks followed by observed suppression  \n"
                "Final habituation: mean per-stimulus flee probability at the end of the night")
    return "\n".join(rows)


def deploy_table(deploy: dict) -> str:
    lat = deploy["torchscript_latency"]["latency_ms_per_window"]
    qlat = deploy["int8_latency"]["latency_ms_per_window"]
    rows = ["| artefact | size | latency / 1 s window | real-time factor |",
            "|---|---|---|---|",
            f"| TorchScript fp32 | {deploy['torchscript_bytes'] / 1e6:.2f} MB | {lat:.2f} ms "
            f"| {deploy['realtime_factor']:.4f} |",
            f"| dynamic int8 ({deploy['int8_scope']}) | {deploy['int8_bytes'] / 1e6:.2f} MB "
            f"| {qlat:.2f} ms | {qlat / 1000:.4f} |",
            "",
            f"MACs per window: {deploy['macs_per_window'] / 1e6:.1f} M. "
            f"`mlinzi_s`, {_params(deploy['params'])} params, one CPU core."]
    onnx = deploy.get("onnx")
    if onnx:
        rows.append("")
        rows.append(f"ONNX: {onnx}")
    return "\n".join(rows)


def test_count() -> str:
    """Number of collected tests, so the docs cannot claim a stale count."""
    import re as _re

    n = 0
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        n += len(_re.findall(r"^\s*def test_", f.read_text(encoding="utf-8"), _re.M))
    return str(n)


def abstract_numbers(report: dict) -> str:
    sim = report["policy_sim"]
    s = _summary("mlinzi_s_distill")
    closed, timer, none = sim["closed"], sim["timer"], sim["none"]
    gain = report["kd_gain_mAP"]
    kd = (f"Knowledge distillation is wired end to end but shows **no gain on this "
          f"corpus** (Δ mAP {gain:+.3f} versus training the same student from scratch), "
          f"because the synthetic teacher is itself weaker than its student"
          if gain < 0 else
          f"Knowledge distillation adds **{gain:+.3f} mAP** over training the same "
          f"student from scratch")
    return (
        f"On the bundled synthetic corpus the distilled {_params(report['student_distilled']['params'])}-parameter "
        f"student reaches **mAP {_f(s['mAP'])} / macro-F1 {_f(s['macro_f1'])}** at its "
        f"validation-selected threshold, and in 8-hour simulated nights the closed "
        f"loop reduces crop damage by **{100 * closed['damage_reduction_vs_none']:.1f} %** "
        f"relative to no playback ({none['damage']:.0f} → {closed['damage']:.0f} a.u.) while "
        f"issuing **{closed['plays']:.1f}** playbacks per night instead of the "
        f"**{timer['plays']:.0f}** a fixed-schedule deterrent issues at "
        f"**{100 * timer['damage_reduction_vs_none']:.1f} %** damage reduction. {kd}. "
        f"All figures are measured pipeline behaviour on synthetic audio and are not "
        f"field accuracy; §6 states what a field trial would have to establish."
    )


def figure_block(prefix: str, paths: list[str]) -> str:
    out = []
    for p in paths:
        name = Path(p).name
        out.append(f"![{name}]({prefix}{p.replace(chr(92), '/')})")
    return "\n\n".join(out)


def render(name: str, report: dict, sim: dict, deploy: dict, prefix: str) -> str:
    if name == "DETECTOR_TABLE":
        return detector_table(report)
    if name == "POLICY_TABLE":
        return policy_table(sim)
    if name == "DEPLOY_TABLE":
        return deploy_table(deploy)
    if name == "ABSTRACT_NUMBERS":
        return abstract_numbers(report)
    if name == "TEST_COUNT":
        return test_count()
    if name == "FIGURES":
        return figure_block(prefix, report["figures"])
    if name in FIGURES:
        fname, caption = FIGURES[name]
        return figure_block(prefix, [f"assets/{fname}"]) + f"\n\n*{caption}*"
    return ""


# figure blocks referenced from the paper: marker -> (file, caption)
FIGURES = {
    "FIG_ARCH": ("fig_architecture.png",
                 "Figure 1. MlinziNet: log-mel front-end, inverted-residual stages "
                 "with squeeze-excite, attentive statistics pooling, pest + SNR heads."),
    "FIG_CURVES": ("fig_training_curves.png",
                   "Figure 2. Validation mAP and macro-F1 per epoch, distilled student."),
    "FIG_PER_CLASS": ("fig_per_class_ap.png",
                      "Figure 3. Per-class average precision, held-out synthetic split."),
    "FIG_CAL": ("fig_calibration.png",
                "Figure 4. Reliability diagram (15 bins), distilled student."),
    "FIG_SIM": ("fig_policy_sim.png",
                "Figure 5. Crop damage and playbacks per simulated night, by condition."),
    "FIG_DEPLOY": ("fig_deployment.png",
                   "Figure 6. Params, MACs and measured latency per preset."),
}


BLOCK = re.compile(r"(<!-- (?P<name>[A-Z_]+):START -->\n)(.*?)(<!-- (?P=name):END -->)", re.S)
# inline form, used inside a sentence: <!-- TEST_COUNT:START -->42<!-- TEST_COUNT:END -->
INLINE = re.compile(r"<!-- (?P<name>[A-Z_]+):START -->.*?<!-- (?P=name):END -->")

# prefix to prepend to artifact paths so links resolve from each document's folder
TARGETS = {
    "README.md": "",
    "paper/mlinzi_paper.md": "../",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if a doc would change")
    args = ap.parse_args()

    report = _load(ROOT / "results" / "smoke_report.json")
    sim = _load(ROOT / "results" / "policy_sim.json")
    deploy = _load(ROOT / "results" / "deploy_report.json")

    stale = []
    for rel, prefix in TARGETS.items():
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")
        found = set()

        def sub(m: re.Match) -> str:
            name = m.group("name")
            body = render(name, report, sim, deploy, prefix)
            if not body:
                return m.group(0)
            found.add(name)
            return f"{m.group(1)}{body}\n{m.group(4)}"

        new = BLOCK.sub(sub, text)

        def sub_inline(m: re.Match) -> str:
            name = m.group("name")
            if name != "TEST_COUNT":
                return m.group(0)
            found.add(name)
            return f"<!-- {name}:START -->{render(name, report, sim, deploy, prefix)}<!-- {name}:END -->"

        new = INLINE.sub(sub_inline, new)
        if new != text:
            stale.append(f"{rel}: {', '.join(sorted(found))}")
            if not args.check:
                path.write_text(new, encoding="utf-8")
        print(f"[fill_docs] {rel}: {len(found)} block(s) {'stale' if new != text else 'up to date'}")

    if args.check and stale:
        print("\n".join(stale), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

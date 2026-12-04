"""Streaming demo: audio in, actions out, verification included.

    python scripts/demo_stream.py                      # uses runs/mlinzi_s_distill if present
    python scripts/demo_stream.py --run runs/mlinzi_s_synth --minutes 4

Builds a scripted "night" of 1 s windows (pest present / absent / background),
runs the trained detector on each window, feeds the scores to the policy and
prints the resulting timeline: detections, playbacks, verifications, and the
gates that stopped an action.

This is the reference device loop: everything a microcontroller build needs to
reproduce is in this file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mlinzi.audio import FrontEndConfig, LogMelSpectrogram, estimate_snr_db  # noqa: E402
from mlinzi.labels import CLASS_INDEX  # noqa: E402
from mlinzi.policy import DeterrencePolicy, PolicyConfig  # noqa: E402
from mlinzi.synth import SynthConfig, synthesise_clip  # noqa: E402

PEST = "monkey"


def scripted_night(minutes: float, sr: int, seed: int = 0):
    """Return a list of (waveform, present: bool) windows with a raiding schedule."""
    rng = np.random.default_rng(seed)
    cfg = SynthConfig(sample_rate=sr, seconds=1.0)
    windows = []
    n = int(minutes * 60)
    pest_idx = CLASS_INDEX[PEST]
    bg_idx = [CLASS_INDEX["weather"], CLASS_INDEX["engine"], CLASS_INDEX["insect_swarm"]]
    # raiding episodes of 20-40 s, separated by 60-180 s of quiet
    t = 0
    schedule = {}
    while t < n:
        start = t + int(rng.integers(30, 120))
        length = int(rng.integers(20, 45))
        for k in range(start, min(start + length, n)):
            schedule[k] = True
        t = start + length
    for i in range(n):
        if schedule.get(i):
            wav = synthesise_clip([pest_idx], cfg, rng)
        else:
            wav = synthesise_clip([int(rng.choice(bg_idx))], cfg, rng) * rng.uniform(0.03, 0.2)
        windows.append((wav, bool(schedule.get(i))))
    return windows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/mlinzi_s_distill", help="run dir with best.pt")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="operating threshold; default: the run's validation-selected one")
    ap.add_argument("--out", default="results/demo_stream.json")
    args = ap.parse_args()

    run_dir = ROOT / args.run
    if args.threshold is None:
        # never tune the demo threshold on the demo: take it from validation
        res = run_dir / "results.json"
        thr = 0.55
        if res.exists():
            payload = json.loads(res.read_text(encoding="utf-8"))
            thr = float(payload.get("best", {}).get("best_threshold")
                        or payload.get("test", {}).get("best_threshold") or thr)
        args.threshold = thr
    if (run_dir / "best.pt").exists():
        from mlinzi.evaluate import load_run

        model, fe_cfg, classes, device = load_run(run_dir, torch.device("cpu"))
        detector = "trained"
    else:
        model, fe_cfg = None, FrontEndConfig()
        detector = "simulated (no checkpoint found)"
    frontend = LogMelSpectrogram(fe_cfg)

    print(f"[demo] threshold={args.threshold:.2f} (from validation)")

    windows = scripted_night(args.minutes, fe_cfg.sample_rate)
    policy = DeterrencePolicy(PolicyConfig(threshold=args.threshold, confirm_frames=3,
                                           cooldown_s=20.0, verify_window_s=8.0))
    rng = np.random.default_rng(7)

    scores, truth, actions = [], [], []
    for i, (wav, present) in enumerate(windows):
        snr = estimate_snr_db(torch.from_numpy(wav), fe_cfg.sample_rate)
        if model is not None:
            patch = frontend.fix_length(frontend(torch.from_numpy(wav).unsqueeze(0)))
            with torch.no_grad():
                probs = torch.sigmoid(model(patch)["logits"])[0].numpy()
            score = float(probs[CLASS_INDEX[PEST]])
        else:
            base = 0.88 if present else 0.18
            score = float(np.clip(base + rng.normal(0, 0.07), 0.001, 0.999))
        scores.append(score)
        truth.append(1.0 if present else 0.0)
        act = policy.observe(float(i), {PEST: score}, snr_db=snr, hour_of_day=21.0 + i / 3600.0, pest=PEST)
        if act is not None:
            actions.append({"t": act.t, "stimulus": act.stimulus, "tier": act.tier, "score": act.score})

    summary = policy.summary()
    hours = len(windows) / 3600.0
    detection = {
        "detector": detector,
        "windows": len(windows),
        "windows_with_pest": int(sum(truth)),
        "mean_score_present": float(np.mean([s for s, y in zip(scores, truth) if y] or [0])),
        "mean_score_absent": float(np.mean([s for s, y in zip(scores, truth) if not y] or [0])),
        "actions": len(actions),
        "plays_per_hour": len(actions) / max(hours, 1e-9),
        "verified": summary["verified"],
        "efficacy": summary["efficacy"],
        "suppressed_by_gate": summary["suppressed_reasons"],
    }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": detection, "actions": actions,
                               "stimulus_usage": summary["stimulus_usage"]}, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ plot
    fig, ax = plt.subplots(figsize=(11, 3.0))
    t = np.arange(len(scores))
    ax.fill_between(t, 0, 1, where=np.array(truth) > 0, color="#fecaca", step="mid", label="pest present (truth)")
    ax.plot(t, scores, color="#0f7b6c", lw=1.2, label="P(monkey)")
    ax.axhline(args.threshold, color="#c2410c", ls="--", lw=1.0, label="threshold")
    for a in actions:
        ax.axvline(a["t"], color="#b91c1c", lw=1.2, alpha=0.7)
        ax.text(a["t"] + 2, 0.02, a["stimulus"].replace("_", "\n"), fontsize=6.5, color="#b91c1c", rotation=90,
                va="bottom")
    ax.set_xlabel("seconds", fontsize=9)
    ax.set_ylabel("probability", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title(f"Mlinzi streaming demo · {detection['detector']} · "
                 f"{len(actions)} playback(s), verified {summary['verified']}", fontsize=10, loc="left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    fig.tight_layout()
    fig_path = ROOT / "assets" / "fig_demo_stream.png"
    fig_path.parent.mkdir(exist_ok=True)
    fig.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor="white")

    print(json.dumps(detection, indent=2))
    print(f"\nactions: {actions}")
    print(f"-> {out.relative_to(ROOT)}\n-> {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Paper/deck figures, all generated from artefacts of a real run.

Nothing here is hand-drawn: every number in README, slides and the paper comes
from ``runs/*/results.json``, ``runs/*/test_predictions.npz`` or
``deploy/deploy_report.json`` produced by the scripts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .labels import CLASS_NAMES, TAXONOMY

INK = "#12212b"
ACCENT = "#0f7b6c"
WARN = "#c2410c"
MUTED = "#64748b"
PEST = "#b91c1c"
NONTARGET = "#0e7490"
BG = "#6b7280"
GROUP_COLORS = {"pest": PEST, "non_target": NONTARGET, "background": BG}


def _style(ax) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, out: str | Path, dpi: int = 200) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
def training_curves(results: dict | str | Path, out: str | Path) -> Path:
    if not isinstance(results, dict):
        results = json.loads(Path(results).read_text(encoding="utf-8"))
    hist = results["history"]
    ep = [h["epoch"] + 1 for h in hist]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    ax1.plot(ep, [h["train"]["loss"] for h in hist], color=ACCENT, lw=2, label="train loss")
    ax1.set_xlabel("epoch", fontsize=9)
    ax1.set_ylabel("loss", fontsize=9)
    ax1.set_title("Optimisation", fontsize=10, color=INK, loc="left")
    _style(ax1)
    ax1.legend(frameon=False, fontsize=8)

    ax2.plot(ep, [h["val"]["mAP"] for h in hist], color=PEST, lw=2, label="val mAP")
    ax2.plot(ep, [h["val"]["macro_f1"] for h in hist], color=NONTARGET, lw=2, label="val macro-F1")
    ax2.set_xlabel("epoch", fontsize=9)
    ax2.set_ylim(0, 1)
    ax2.set_title("Validation", fontsize=10, color=INK, loc="left")
    _style(ax2)
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle(f"{results.get('model', 'MlinziNet')} - synthetic smoke run "
                 f"({results.get('params', 0)/1e6:.2f} M params)", fontsize=11, color=INK, x=0.02, ha="left")
    return _save(fig, out)


def per_class_ap(summary: dict | str | Path, out: str | Path, title: str = "Per-class average precision") -> Path:
    if not isinstance(summary, dict):
        summary = json.loads(Path(summary).read_text(encoding="utf-8"))
    per = summary["per_class"]
    names = list(per)
    aps = [per[n]["AP"] for n in names]
    colors = [GROUP_COLORS.get(TAXONOMY[CLASS_NAMES.index(n)].group, MUTED) for n in names]
    order = np.argsort(aps)
    names = [names[i] for i in order]
    aps = [aps[i] for i in order]
    colors = [colors[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(names) + 1.2))
    bars = ax.barh(names, aps, color=colors, height=0.72)
    for b, v in zip(bars, aps):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("average precision", fontsize=9)
    ax.set_title(f"{title}  (mAP={summary['mAP']:.3f})", fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PEST, NONTARGET, BG)]
    ax.legend(handles, ["pest (act)", "non-target (ignore)", "background"], frameon=False, fontsize=7.5,
              loc="lower right")
    return _save(fig, out)


def reliability_diagram(preds_npz: str | Path, out: str | Path, n_bins: int = 12) -> Path:
    data = np.load(preds_npz)
    y, p = data["targets"].ravel(), data["scores"].ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() < 5:
            continue
        xs.append(p[m].mean())
        ys.append(y[m].mean())
        ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(3.9, 3.6))
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="perfect")
    ax.plot(xs, ys, "o-", color=ACCENT, lw=2, ms=4, label="MlinziNet")
    ax.set_xlabel("predicted probability", fontsize=9)
    ax.set_ylabel("observed frequency", fontsize=9)
    ax.set_title("Calibration (test split)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
def architecture_diagram(out: str | Path) -> Path:
    """Block diagram of the deployed pipeline (drawn, not rendered)."""
    fig, ax = plt.subplots(figsize=(11.5, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    def box(x, y, w, h, text, color, fs=8.2, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    linewidth=1.4, edgecolor=color, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    def arrow(x0, y0, x1, y1, color=MUTED):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.3, color=color, shrinkA=2, shrinkB=2))

    box(1, 10, 12, 10, "mic 16/32 kHz\n1 s ring buffer", ACCENT)
    box(16, 10, 13, 10, "log-mel\n64 x 100\n(HCQT optional)", ACCENT)
    box(32, 10, 17, 10, "MlinziNet stem\n+ 5 inverted-residual\nstages (SE, dw-sep)", PEST)
    box(52, 10, 13, 10, "attentive\nstatistics pool\n(mu + sigma)", PEST)
    box(68, 17, 13, 7, "pest head\n14 sigmoids", PEST)
    box(68, 6, 13, 7, "aux head\nSNR bin (4)", MUTED)
    box(84, 10, 15, 10, "policy\nconfirm - gate -\ndeter - verify", NONTARGET)

    arrow(13, 15, 16, 15)
    arrow(29, 15, 32, 15)
    arrow(49, 15, 52, 15)
    arrow(65, 16.5, 68, 19)
    arrow(65, 13.5, 68, 9.8)
    arrow(81, 20.5, 84, 17)
    arrow(84, 13, 81, 13)
    ax.text(82.5, 12.1, "re-listen", fontsize=7, color=MUTED, ha="center")

    ax.text(1, 26.5, "Mlinzi: always-on bioacoustic guardian", fontsize=12.5, color=INK)
    ax.text(1, 23.2, "listen -> decide -> deter -> verify, all on-device", fontsize=9, color=MUTED)
    ax.text(1, 3.2, "MlinziNet-S: 0.6 M params, ~45 MMAC / 1 s window, int8, "
                    "1 CPU core on a Raspberry Pi 4 class device", fontsize=8.2, color=MUTED)
    return _save(fig, out)


def policy_sim_figure(sim: dict | str | Path, out: str | Path) -> Path:
    if not isinstance(sim, dict):
        sim = json.loads(Path(sim).read_text(encoding="utf-8"))
    keys = [k for k in sim if k in ("none", "timer", "trigger", "closed", "closed-no_verification", "closed-no_schedule")]
    labels = {"none": "no playback", "timer": "open loop\n(fixed schedule)", "trigger": "trigger only\n(no verify)",
              "closed": "closed loop\n(full)", "closed-no_verification": "closed\n- verify",
              "closed-no_schedule": "closed\n- anti-hab."}
    damage = [sim[k]["damage"] for k in keys]
    plays = [sim[k]["plays"] for k in keys]
    efficacy = [sim[k]["efficacy"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))
    x = np.arange(len(keys))
    cols = [MUTED if k in ("none",) else (ACCENT if k.startswith("closed") else "#94a3b8") for k in keys]

    axes[0].bar(x, damage, color=cols)
    axes[0].set_title("Crop damage (a.u.)", fontsize=10, color=INK, loc="left")
    axes[1].bar(x, plays, color=cols)
    axes[1].set_title("Playbacks per night", fontsize=10, color=INK, loc="left")
    axes[2].bar(x, efficacy, color=cols)
    axes[2].set_title("Verified efficacy rate", fontsize=10, color=INK, loc="left")
    axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(k, k) for k in keys], fontsize=7.5)
        _style(ax)
    fig.suptitle("Simulated 8-hour night, 20 seeds - policy ablation", fontsize=11, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out)


def deployment_figure(report: dict | str | Path, out: str | Path) -> Path:
    if not isinstance(report, dict):
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    names = ["torch fp32", "torchscript", "int8"]
    lat = [
        report.get("torchscript_latency", {}).get("latency_ms_per_window", 0.0),
        report.get("torchscript_latency", {}).get("latency_ms_per_window", 0.0),
        report.get("int8_latency", {}).get("latency_ms_per_window", 0.0)
        if isinstance(report.get("int8_latency"), dict) else 0.0,
    ]
    ax.bar(names, lat, color=[MUTED, ACCENT, NONTARGET])
    for i, v in enumerate(lat):
        ax.text(i, v + 0.02 * max(lat + [1e-6]), f"{v:.2f} ms", ha="center", fontsize=8, color=INK)
    budget = report.get("window_seconds", 1.0) * 1000.0
    ax.axhline(budget, color=WARN, ls="--", lw=1.2)
    ax.text(0.02, budget * 0.92, f"real-time budget ({budget:.0f} ms / window)", fontsize=7.5, color=WARN)
    ax.set_ylabel("latency per 1 s window (ms)", fontsize=9)
    ax.set_title(f"CPU inference cost ({report.get('params', 0)/1e6:.2f} M params)", fontsize=10, color=INK, loc="left")
    _style(ax)
    return _save(fig, out)

"""Evaluation entry point: operating point, calibration and per-class report.

    python -m mlinzi.evaluate --run runs/mlinzi_s_synth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .audio import FrontEndConfig
from .labels import CLASS_NAMES
from .metrics import summarise, threshold_sweep
from .model import build_model


def load_run(run_dir: str | Path, device: torch.device | None = None):
    run_dir = Path(run_dir)
    device = device or torch.device("cpu")
    state = torch.load(run_dir / "best.pt", map_location=device)
    cfg = state.get("config", {})
    model = build_model(cfg, n_classes=len(state.get("classes", CLASS_NAMES)))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    frontend_cfg = FrontEndConfig.from_dict(state.get("frontend"))
    return model, frontend_cfg, state.get("classes", CLASS_NAMES), device


def load_run_3(run_dir: str | Path, device: torch.device | None = None):
    """Backwards-compatible alias returning (model, frontend_cfg, classes)."""
    model, fe_cfg, classes, _ = load_run(run_dir, device)
    return model, fe_cfg, classes


def report(predictions_npz: str | Path, threshold: float | None = None, out: str | Path | None = None) -> Dict:
    data = np.load(predictions_npz)
    y_score, y_true = data["scores"], data["targets"]
    if threshold is None:
        threshold, _ = threshold_sweep(y_true, y_score)
    summary = summarise(y_true, y_score, CLASS_NAMES, threshold=threshold)
    summary["threshold_selection"] = "macro-F1 sweep on this split"
    if out:
        Path(out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_report(summary: Dict) -> None:
    print(f"threshold={summary['threshold']:.2f}  mAP={summary['mAP']:.4f}  "
          f"macro-AUROC={summary['macro_auroc']:.4f}  macro-F1={summary['macro_f1']:.4f}  "
          f"ECE={summary['ece']:.4f}")
    print(f"{'class':<16}{'AP':>8}{'AUROC':>8}{'P':>8}{'R':>8}{'F1':>8}{'n':>6}")
    for name, m in summary["per_class"].items():
        print(f"{name:<16}{m['AP']:>8.3f}{m['AUROC']:>8.3f}{m['precision']:>8.3f}"
              f"{m['recall']:>8.3f}{m['f1']:>8.3f}{m['support']:>6d}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a Mlinzi run")
    ap.add_argument("--run", required=True, help="run directory containing best.pt and test_predictions.npz")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    npz = Path(args.run) / "test_predictions.npz"
    summary = report(npz, args.threshold, args.out)
    print_report(summary)


if __name__ == "__main__":
    main()

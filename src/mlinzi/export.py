"""Export and deployment tooling.

    python -m mlinzi.export --run runs/mlinzi_s_synth --out deploy/

Produces, from one checkpoint:

* ``mlinzi.torchscript.pt`` - portable, no Python needed at inference time
* ``mlinzi_int8.pt``        - dynamic int8 (conv/linear weights) for ARM CPUs
* ``mlinzi.onnx``           - only if ``onnx``/``onnxruntime`` are installed
* ``deploy_report.json``    - parameter count, file sizes, CPU latency, RTF

The real-time factor (RTF) is measured against the hop length of the feature
front-end, which is what decides whether the model can run always-on.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch

from .model import count_parameters, estimate_macs


class ExportWrapper(torch.nn.Module):
    """Tuple-output wrapper: TorchScript/ONNX prefer tuples to dict outputs."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, logmel: torch.Tensor):
        out = self.model(logmel)
        return out["logits"], out["aux_logits"]


def _benchmark(model: torch.nn.Module, n_mels: int, frames: int, iters: int = 30) -> Dict[str, float]:
    x = torch.randn(1, 1, n_mels, frames)
    model.eval()
    with torch.no_grad():
        for _ in range(5):  # warm-up
            model(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        dt = (time.perf_counter() - t0) / iters
    return {"latency_ms_per_window": dt * 1000.0}


def export(run_dir: str | Path, out_dir: str | Path, n_mels: int = 64, frames: int = 100,
           hop_seconds: float = 0.01) -> Dict[str, object]:
    from .evaluate import load_run

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, fe_cfg, classes, device = load_run(run_dir, torch.device("cpu"))
    n_mels = fe_cfg.n_mels
    frames = fe_cfg.frames
    hop_seconds = fe_cfg.hop_length / fe_cfg.sample_rate
    report: Dict[str, object] = {
        "params": count_parameters(model),
        "macs_per_window": estimate_macs(model, n_mels, frames),
        "window_seconds": frames * hop_seconds,
        "classes": list(classes),
    }

    example = torch.randn(1, 1, n_mels, frames)
    wrapper = ExportWrapper(model).eval()
    with torch.no_grad():
        ts = torch.jit.trace(wrapper, example, strict=False)
    ts_path = out / "mlinzi.torchscript.pt"
    torch.jit.save(ts, ts_path)
    report["torchscript_bytes"] = ts_path.stat().st_size
    report["torchscript_latency"] = _benchmark(ts, n_mels, frames)

    # dynamic int8: the whole point is that the same weights run on an ARM CPU
    try:
        quant = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear, torch.nn.Conv2d}, dtype=torch.qint8
        )
        report["int8_scope"] = "linear+conv"
    except Exception:  # some builds only map Linear
        quant = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        report["int8_scope"] = "linear"
    q_path = out / "mlinzi_int8.pt"
    inner = quant.model if hasattr(quant, "model") else quant
    torch.save({"model": inner.state_dict(), "config": model.cfg.__dict__, "classes": list(classes)}, q_path)
    report["int8_bytes"] = q_path.stat().st_size
    try:
        report["int8_latency"] = _benchmark(quant, n_mels, frames)
    except Exception as exc:  # quantised conv on some builds is not traceable
        report["int8_latency"] = {"error": str(exc)}

    try:
        onnx_path = out / "mlinzi.onnx"
        torch.onnx.export(
            wrapper, example, onnx_path,
            input_names=["logmel"], output_names=["logits", "aux_logits"],
            opset_version=17, dynamic_axes={"logmel": {0: "batch", 3: "frames"}},
        )
        report["onnx_bytes"] = onnx_path.stat().st_size
        try:
            import onnxruntime as ort
            import numpy as np

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            arr = np.random.randn(1, 1, n_mels, frames).astype("float32")
            sess.run(None, {"logmel": arr})
            t0 = time.perf_counter()
            for _ in range(20):
                sess.run(None, {"logmel": arr})
            report["onnx_latency"] = {"latency_ms_per_window": (time.perf_counter() - t0) / 20 * 1000.0}
        except ImportError:
            pass
    except Exception as exc:
        report["onnx"] = f"skipped: {exc}"

    lat = report.get("torchscript_latency", {}).get("latency_ms_per_window", 0.0)
    report["realtime_factor"] = lat / 1000.0 / (frames * hop_seconds)

    (out / "deploy_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a Mlinzi model for deployment")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="deploy")
    args = ap.parse_args()
    rep = export(args.run, args.out)
    print(json.dumps({k: v for k, v in rep.items() if k != "classes"}, indent=2))


if __name__ == "__main__":
    main()

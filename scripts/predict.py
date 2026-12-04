"""Score audio with a trained MlinziNet checkpoint and show the model's outputs.

    python scripts/predict.py clip.wav
    python scripts/predict.py clips/*.wav --top-k 5
    python scripts/predict.py --synthetic monkey --synthetic bird_flock
    python scripts/predict.py clip.wav --windowed          # one row per 1 s window
    python scripts/predict.py clip.wav --json --out results/predictions.json

What you get per file: the 14 pest/non-target/background sigmoid probabilities
(the pest head), the 4-way SNR bin (the auxiliary head), and which classes pass
the operating threshold.

The threshold defaults to the checkpoint's **validation-selected** value, read
from ``runs/<name>/results.json`` — never tuned on whatever you are scoring.

Scope note: the bundled checkpoint was trained on the synthetic corpus, so these
numbers show that the pipeline produces sane, calibrated-looking outputs. They
are not field accuracy. See ``progress.md`` and ``paper/mlinzi_paper.md`` §6.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mlinzi.audio import FrontEndConfig, LogMelSpectrogram, load_audio  # noqa: E402
from mlinzi.evaluate import load_run  # noqa: E402
from mlinzi.labels import CLASS_NAMES  # noqa: E402

SNR_NAMES = ("< -5 dB", "-5..5 dB", "5..15 dB", "> 15 dB")


def resolve_threshold(run_dir: Path, override: float | None) -> tuple[float, str]:
    """Operating threshold: explicit flag, else the run's validation choice."""
    if override is not None:
        return float(override), "explicit"
    res = run_dir / "results.json"
    if res.exists():
        payload = json.loads(res.read_text(encoding="utf-8"))
        for split in ("best", "test"):
            thr = payload.get(split, {}).get("best_threshold")
            if thr is not None:
                return float(thr), "validation" if split == "best" else "run test"
    return 0.55, "default"


def score_file(
    path: Path,
    model,
    frontend: LogMelSpectrogram,
    classes: list[str],
    windowed: bool,
) -> dict:
    wav = load_audio(path, sample_rate=frontend.cfg.sample_rate, mono=True)  # (1, N)
    sr = frontend.cfg.sample_rate
    span = frontend.cfg.frames * frontend.hop_seconds
    if wav.shape[-1] < int(0.1 * sr):
        raise ValueError(f"too short to score: {wav.shape[-1]} samples at {sr} Hz "
                         f"(need >= 0.1 s; check the file is not truncated or empty)")

    if windowed and wav.shape[-1] > sr * span * 1.5:
        n = int(round(sr * span))
        starts = range(0, max(wav.shape[-1] - n + 1, 1), n)
        chunks = [wav[..., s : s + n] for s in starts]
    else:
        chunks = [wav]

    rows = []
    for i, chunk in enumerate(chunks):
        feats = frontend.fix_length(frontend(chunk.unsqueeze(0)))
        with torch.no_grad():
            out = model(feats)
        probs = torch.sigmoid(out["logits"])[0].numpy().astype(float)
        rows.append({
            "t": round(i * span, 2),
            "probs": {c: float(p) for c, p in zip(classes, probs)},
            "snr_bin": int(out["aux_logits"].argmax(1).item()),
            "snr_name": SNR_NAMES[int(out["aux_logits"].argmax(1).item())],
        })

    # whole-file view: max over windows, so a short call is not averaged away
    pooled = {c: max(r["probs"][c] for r in rows) for c in classes}
    return {
        "file": str(path),
        "duration_s": round(wav.shape[-1] / sr, 3),
        "sample_rate": sr,
        "windows": rows,
        "probs": pooled,
        "snr_bin": rows[int(np.argmax([max(r["probs"].values()) for r in rows]))]["snr_bin"],
        "snr_name": rows[int(np.argmax([max(r["probs"].values()) for r in rows]))]["snr_name"],
    }


def synthetic_clip(label_names: list[str]) -> torch.Tensor:
    """Build an in-memory clip with the bundled synthesiser (no files, no downloads)."""
    from mlinzi.synth import SynthConfig, synthesise_clip

    cfg = SynthConfig()
    labels = [CLASS_NAMES.index(n) for n in label_names]
    wav = synthesise_clip(labels, cfg, np.random.default_rng(0))
    return torch.from_numpy(wav).unsqueeze(0)


def _bar(p: float, width: int = 22) -> str:
    k = int(round(min(max(p, 0.0), 1.0) * width))
    return "█" * k + "·" * (width - k)


def print_human(result: dict, threshold: float, top_k: int, show_windows: bool) -> None:
    print(f"\n{result['file']}  ({result['duration_s']} s @ {result['sample_rate']} Hz, "
          f"{len(result['windows'])} window(s))")

    ranked = sorted(result["probs"].items(), key=lambda kv: -kv[1])
    print(f"  {'class':<14s} {'prob':>6s}  {'':<22s}")
    for name, p in ranked[:top_k]:
        flag = "  <- over threshold" if p >= threshold else ""
        print(f"  {name:<14s} {p:6.3f}  {_bar(p)}{flag}")
    rest = sum(1 for _, p in ranked[top_k:] if p >= threshold)
    if rest:
        print(f"  ... {rest} more class(es) over threshold")

    above = [name for name, p in ranked if p >= threshold]
    print(f"\n  above threshold ({threshold:.2f}): "
          f"{', '.join(above) if above else 'none -> the policy would stay silent'}")
    print(f"  SNR bin: {result['snr_bin']} ({result['snr_name']})")

    if show_windows and len(result["windows"]) > 1:
        print(f"\n  {'t (s)':>6s}  {'top class':<14s} {'prob':>6s}  {'above thr':<22s}")
        for row in result["windows"]:
            top = max(row["probs"].items(), key=lambda kv: kv[1])
            hot = [k for k, v in row["probs"].items() if v >= threshold]
            print(f"  {row['t']:6.2f}  {top[0]:<14s} {top[1]:6.3f}  "
                  f"{', '.join(hot)[:22]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="*", help="audio file(s) to score")
    ap.add_argument("--run", default="runs/mlinzi_s_distill", help="run dir with best.pt")
    ap.add_argument("--threshold", type=float, default=None,
                    help="operating threshold; default: the run's validation-selected one")
    ap.add_argument("--top-k", type=int, default=5, help="classes to print per file")
    ap.add_argument("--windowed", action="store_true",
                    help="score each 1 s window separately (long recordings)")
    ap.add_argument("--synthetic", nargs="+", metavar="CLASS",
                    help="score a generated clip instead of a file, e.g. monkey bird_flock")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    ap.add_argument("--out", default=None, help="write the JSON result to this path")
    args = ap.parse_args()

    if not args.audio and not args.synthetic:
        ap.error("give at least one audio file, or --synthetic CLASS")

    run_dir = ROOT / args.run
    if not (run_dir / "best.pt").exists():
        raise SystemExit(f"no checkpoint at {run_dir / 'best.pt'} — run scripts/run_smoke.py first")

    threshold, source = resolve_threshold(run_dir, args.threshold)
    model, fe_cfg, classes, device = load_run(run_dir, torch.device("cpu"))
    frontend = LogMelSpectrogram(fe_cfg)

    results, failures = [], 0
    if args.synthetic:
        bad = [n for n in args.synthetic if n not in CLASS_NAMES]
        if bad:
            raise SystemExit(f"unknown class(es): {bad}\navailable: {list(CLASS_NAMES)}")
        wav = synthetic_clip(args.synthetic)
        target = ROOT / "results" / "_synthetic_predict.wav"
        import soundfile as sf

        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, wav.squeeze(0).numpy(), fe_cfg.sample_rate)
        try:
            results.append(score_file(target, model, frontend, classes, args.windowed))
        finally:
            target.unlink()

    for raw in args.audio:
        path = Path(raw)
        if not path.exists():
            raise SystemExit(f"no such file: {raw}")
        try:
            results.append(score_file(path, model, frontend, classes, args.windowed))
        except ValueError as exc:  # unreadable / truncated / too short: keep going
            print(f"[skip] {raw}: {exc}", file=sys.stderr)
            failures += 1

    payload = {"run": str(args.run), "threshold": threshold, "threshold_source": source,
               "note": "synthetic-corpus checkpoint: pipeline verification, not field accuracy",
               "results": results}

    if args.json:
        text = json.dumps(payload, indent=2)
    else:
        print(f"[predict] {args.run}  threshold={threshold:.2f} ({source})  "
              f"{len(classes)}-class pest head + SNR head")
        for res in results:
            print_human(res, threshold, args.top_k, args.windowed)
        text = None

    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"-> {out.relative_to(ROOT)}")
    if text:
        print(text)

    if failures:
        print(f"[predict] {failures} file(s) skipped", file=sys.stderr)
        if not results:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

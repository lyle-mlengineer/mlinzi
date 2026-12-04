"""Training entry point.

    python -m mlinzi.train --config configs/mlinzi_s_synth.yaml

Single-file, config-driven, and identical for (a) synthetic smoke runs, (b) the
public-corpus experiments and (c) knowledge distillation from a teacher
checkpoint. Everything that influences a reported number lives in the config and
is copied into the run directory, so a result can always be reproduced.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .audio import FrontEndConfig, LogMelSpectrogram
from .data import ManifestConfig, MlinziManifestDataset, SyntheticDataset, collate
from .labels import CLASS_NAMES, NUM_CLASSES
from .losses import MlinziLoss
from .metrics import mean_average_precision, macro_f1, threshold_sweep
from .model import EMA, MlinziNet, build_model, count_parameters
from .synth import SynthConfig, SyntheticSplitSpec, build_synthetic_split

try:  # PyYAML is a hard requirement, but keep a friendly error
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pip install PyYAML") from exc


# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------- #
def build_datasets(cfg: dict, frontend: LogMelSpectrogram) -> Tuple[Dataset, Dataset, Dataset]:
    """Return (train, val, test). Real manifests take priority over synth."""

    fe_cfg: FrontEndConfig = frontend.cfg
    steps = int(fe_cfg.frames * fe_cfg.hop_length)

    def _stack_synth(spec: SyntheticSplitSpec):
        wav, tgt = build_synthetic_split(spec)
        patches = []
        with torch.no_grad():
            for i in range(0, wav.shape[0], 32):
                chunk = wav[i : i + 32]
                patches.append(frontend.fix_length(frontend(chunk)).squeeze(1))
        return SyntheticDataset(torch.cat(patches), tgt["targets"], tgt["aux"])

    data_cfg = cfg.get("data", {})
    if data_cfg.get("manifest"):
        base = ManifestConfig(
            manifest=data_cfg["manifest"],
            sample_rate=fe_cfg.sample_rate,
            frontend=fe_cfg,
            root=data_cfg.get("root"),
            max_clips=data_cfg.get("max_clips"),
        )
        train = MlinziManifestDataset(ManifestConfig(**{**base.__dict__, "split": "train", "deterministic": False}))
        val = MlinziManifestDataset(ManifestConfig(**{**base.__dict__, "split": "val", "deterministic": True}))
        test = MlinziManifestDataset(ManifestConfig(**{**base.__dict__, "split": "test", "deterministic": True}))
        return train, val, test

    synth_cfg = data_cfg.get("synth", {}) or {}
    valid = set(SynthConfig.__dataclass_fields__)
    synth_front = SynthConfig(
        sample_rate=fe_cfg.sample_rate,
        seconds=max(steps / fe_cfg.sample_rate, 0.1),
        **{
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in synth_cfg.items()
            if k in valid and k not in {"sample_rate", "seconds"}
        },
    )
    n = int(synth_cfg.get("clips_per_class", 30))
    seed = int(synth_cfg.get("seed", 0))
    train = _stack_synth(SyntheticSplitSpec(n, seed + 1, synth=synth_front))
    val = _stack_synth(SyntheticSplitSpec(max(n // 3, 4), seed + 2, synth=synth_front))
    test = _stack_synth(SyntheticSplitSpec(max(n // 3, 4), seed + 3, synth=synth_front))
    return train, val, test


# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(model: MlinziNet, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores, targets = [], []
    for batch in loader:
        out = model(batch["patch"].to(device))
        scores.append(torch.sigmoid(out["logits"]).float().cpu())
        targets.append(batch["targets"])
    return torch.cat(scores).numpy(), torch.cat(targets).numpy()


def evaluate_model(model: MlinziNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    y_score, y_true = predict(model, loader, device)
    thr, f1 = threshold_sweep(y_true, y_score)
    return {
        "mAP": mean_average_precision(y_true, y_score),
        "macro_f1": macro_f1(y_true, (y_score >= 0.5).astype(np.float32)),
        "best_f1": f1,
        "best_threshold": thr,
    }


# --------------------------------------------------------------------------- #
def train(config_path: str) -> Dict[str, object]:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))

    fe_cfg = FrontEndConfig.from_dict(cfg.get("frontend"))
    frontend = LogMelSpectrogram(fe_cfg).to(device)

    train_ds, val_ds, test_ds = build_datasets(cfg, frontend)
    bs = int(cfg.get("batch_size", 32))
    nw = int(cfg.get("num_workers", 0))
    train_ld = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate, num_workers=nw, drop_last=False)
    val_ld = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=nw)
    test_ld = DataLoader(test_ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=nw)

    model = build_model(cfg.get("model", "mlinzi_s"), n_classes=NUM_CLASSES).to(device)
    teacher: Optional[MlinziNet] = None
    teacher_ckpt = cfg.get("distill", {}).get("teacher_checkpoint")
    if teacher_ckpt:
        tcfg = cfg.get("distill", {}).get("teacher_model", "mlinzi_l")
        teacher = build_model(tcfg, n_classes=NUM_CLASSES).to(device)
        state = torch.load(teacher_ckpt, map_location=device)
        teacher.load_state_dict(state.get("model", state), strict=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    dcfg = cfg.get("distill", {})
    criterion = MlinziLoss(
        focal_gamma=float(cfg.get("focal_gamma", 0.0)),
        label_smoothing=float(cfg.get("label_smoothing", 0.05)),
        kd_weight=float(dcfg.get("kd_weight", 0.0)) if teacher is not None else 0.0,
        kd_temperature=float(dcfg.get("temperature", 2.0)),
        aux_weight=float(cfg.get("aux_weight", 0.1)),
    )

    epochs = int(cfg.get("epochs", 10))
    lr = float(cfg.get("lr", 3e-3))
    wd = float(cfg.get("weight_decay", 1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup = max(int(cfg.get("warmup_epochs", 1)), 0)
    steps_per_epoch = max(len(train_ld), 1)
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    if str(cfg.get("scheduler", "onecycle")).lower() == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=max(total_steps, 1),
            pct_start=float(cfg.get("pct_start", 0.15)),
        )
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = EMA(model, decay=float(cfg.get("ema_decay", 0.99))) if cfg.get("ema", True) else None

    run_dir = Path(cfg.get("run_dir", "runs")) / str(cfg.get("name", "run"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    mixup_alpha = float(cfg.get("mixup_alpha", 0.0))
    log_path = run_dir / "metrics.jsonl"
    log_fh = open(log_path, "a", encoding="utf-8")
    best = {"epoch": -1, "mAP": -1.0, "macro_f1": 0.0, "best_f1": 0.0, "best_threshold": 0.5}
    history: List[dict] = []
    t0 = time.time()

    print(f"[mlinzi] run={run_dir} model={model.cfg.name} params={count_parameters(model)/1e6:.3f}M "
          f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} device={device}")

    for epoch in range(epochs):
        model.train()
        running = {"loss": 0.0, "bce": 0.0, "kd": 0.0, "aux": 0.0}
        n_batches = 0
        for batch in train_ld:
            patch = batch["patch"].to(device)
            targets = batch["targets"].to(device)
            aux = batch["aux"].to(device)
            if cfg.get("augment", True):
                patch = frontend.augment(patch)
            if mixup_alpha > 0 and torch.rand(1).item() < 0.5:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(patch.shape[0], device=device)
                patch = lam * patch + (1 - lam) * patch[perm]
                targets = lam * targets + (1 - lam) * targets[perm]

            teacher_logits = teacher(patch)["logits"] if teacher is not None else None
            out = model(patch)
            losses = criterion(out, targets, teacher_logits, aux)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip", 5.0)))
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            for k in running:
                running[k] += float(losses[k].detach())
            n_batches += 1

        train_stats = {k: v / max(n_batches, 1) for k, v in running.items()}
        if ema is not None:
            ema.store(model)
            ema.copy_to(model)
        val_stats = evaluate_model(model, val_ld, device)
        if ema is not None:
            ema.restore(model)

        rec = {
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats,
            "lr": opt.param_groups[0]["lr"],
            "elapsed_s": round(time.time() - t0, 2),
        }
        history.append(rec)
        log_fh.write(json.dumps(rec) + "\n")
        log_fh.flush()
        print(f"[mlinzi] epoch {epoch+1}/{epochs} loss={train_stats['loss']:.4f} "
              f"val mAP={val_stats['mAP']:.4f} f1@0.5={val_stats['macro_f1']:.4f}")

        if val_stats["mAP"] > best["mAP"]:
            best = {"epoch": epoch, **val_stats}
            torch.save({"model": model.state_dict(), "config": asdict(model.cfg),
                        "frontend": asdict(fe_cfg), "classes": CLASS_NAMES}, run_dir / "best.pt")

    log_fh.close()
    if (run_dir / "best.pt").exists():
        state = torch.load(run_dir / "best.pt", map_location=device)
        model.load_state_dict(state["model"])
    test_stats = evaluate_model(model, test_ld, device)
    y_score, y_true = predict(model, test_ld, device)
    np.savez_compressed(run_dir / "test_predictions.npz", scores=y_score, targets=y_true)

    result = {
        "run": str(run_dir),
        "model": model.cfg.name,
        "params": count_parameters(model),
        "epochs": epochs,
        "best": best,
        "test": test_stats,
        "history": history,
        "wall_clock_s": round(time.time() - t0, 2),
    }
    (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[mlinzi] test mAP={test_stats['mAP']:.4f} macro_f1={test_stats['macro_f1']:.4f} "
          f"-> {run_dir/'results.json'}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MlinziNet")
    ap.add_argument("--config", required=True, help="path to a YAML config")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs")
    args = ap.parse_args()
    if args.epochs is not None:
        cfg = load_config(args.config)
        cfg["epochs"] = args.epochs
        tmp = Path(args.config).with_suffix(".override.yaml")
        tmp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        train(str(tmp))
    else:
        train(args.config)


if __name__ == "__main__":
    main()

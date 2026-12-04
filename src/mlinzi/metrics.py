"""Evaluation metrics implemented in plain numpy.

Why not ``scikit-learn``: the metrics that matter for a *deployed* acoustic
deterrent are not only mAP. We need operating-point metrics (precision/recall at
the threshold the device actually runs), false-trigger rates per hour of
recording, and calibration error - and we want identical numbers in CI, in the
paper and on the device. Everything below is deterministic and dependency-free.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
def _validate(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_score.shape}")
    return y_true, y_score


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve, step-free).

    Uses the standard ranking formulation so that ties are handled by averaging
    precision at each positive rank, matching ``sklearn.average_precision_score``.
    """
    y_true, y_score = _validate(y_true, y_score)
    n_pos = float(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score.ravel(), kind="mergesort")
    yt = y_true.ravel()[order]
    tp = np.cumsum(yt)
    precision = tp / np.arange(1, len(yt) + 1)
    return float((precision * yt).sum() / n_pos)


def mean_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    aps = [average_precision(y_true[:, c], y_score[:, c]) for c in range(y_true.shape[1])]
    aps = [a for a in aps if not np.isnan(a)]
    return float(np.mean(aps)) if aps else float("nan")


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve via the rank (Mann-Whitney U) identity."""
    y_true, y_score = _validate(y_true, y_score)
    y_true, y_score = y_true.ravel(), y_score.ravel()
    pos = y_true > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    # average ranks over ties
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    vals = [auroc(y_true[:, c], y_score[:, c]) for c in range(y_true.shape[1])]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- #
def per_class_prf(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = (y_true * y_pred).sum(axis=0)
    fp = ((1 - y_true) * y_pred).sum(axis=0)
    fn = (y_true * (1 - y_pred)).sum(axis=0)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp, dtype=np.float64), where=(precision + recall) > 0)
    return precision, recall, f1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, ignore_empty: bool = True) -> float:
    _, _, f1 = per_class_prf(y_true, y_pred)
    if ignore_empty:
        keep = y_true.sum(axis=0) > 0
        f1 = f1[keep]
    return float(f1.mean()) if f1.size else float("nan")


def threshold_sweep(
    y_true: np.ndarray, y_score: np.ndarray, thresholds: Sequence[float] | None = None
) -> Tuple[float, float]:
    """Return (best_threshold, macro-F1 at that threshold) on macro-F1."""
    thresholds = thresholds if thresholds is not None else np.linspace(0.05, 0.95, 19)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        f1 = macro_f1(y_true, (y_score >= t).astype(np.float32))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, float(best_f1)


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 15) -> float:
    """ECE over the flattened multi-label probability matrix."""
    y_true, y_score = _validate(y_true, y_score)
    yt, ys = y_true.ravel(), y_score.ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(ys, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        conf = ys[mask].mean()
        acc = yt[mask].mean()
        ece += mask.mean() * abs(conf - acc)
    return float(ece)


# --------------------------------------------------------------------------- #
# Deployment-level metrics
# --------------------------------------------------------------------------- #
def trigger_events(
    scores: np.ndarray, threshold: float, hop_seconds: float, merge_gap_seconds: float = 1.0
) -> List[Tuple[float, float, float]]:
    """Merge consecutive above-threshold windows into trigger events.

    Returns a list of ``(start_s, end_s, peak_score)``. This mirrors the policy
    engine, which opens one deterrance episode per *event*, not per window.
    """
    scores = np.asarray(scores, dtype=np.float32)
    mask = scores >= threshold
    gap_frames = max(int(round(merge_gap_seconds / hop_seconds)), 1)
    on = np.flatnonzero(mask)
    events: List[Tuple[float, float, float]] = []
    start = last = None
    for idx in on:
        if start is None:
            start = last = int(idx)
        elif int(idx) - last <= gap_frames:
            last = int(idx)
        else:
            events.append((start * hop_seconds, (last + 1) * hop_seconds,
                           float(scores[start : last + 1].max())))
            start = last = int(idx)
    if start is not None:
        events.append((start * hop_seconds, (last + 1) * hop_seconds,
                       float(scores[start : last + 1].max())))
    return events


def false_triggers_per_hour(
    scores: np.ndarray,
    truth: np.ndarray,
    threshold: float,
    hop_seconds: float,
    merge_gap_seconds: float = 1.0,
) -> float:
    """False alarms per hour of audio (a window counts as true if the target is present)."""
    events = trigger_events(scores, threshold, hop_seconds, merge_gap_seconds)
    if not events:
        return 0.0
    hours = len(scores) * hop_seconds / 3600.0
    false_events = 0
    for (s, e, _) in events:
        i0, i1 = int(s / hop_seconds), max(int(e / hop_seconds), 1)
        if not truth[i0:i1].any():
            false_events += 1
    return float(false_events / max(hours, 1e-9))


def detection_latency_seconds(
    scores: np.ndarray, truth: np.ndarray, threshold: float, hop_seconds: float
) -> float:
    """Mean delay between the first positive window of a call and the trigger."""
    mask = scores >= threshold
    latencies: List[float] = []
    i = 0
    while i < len(truth):
        if truth[i] > 0:
            j = i
            while j < len(truth) and truth[j] > 0:
                j += 1
            hit = np.where(mask[i:j])[0]
            if hit.size:
                latencies.append(hit[0] * hop_seconds)
            i = j
        else:
            i += 1
    return float(np.mean(latencies)) if latencies else float("nan")


def summarise(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_names: Sequence[str],
    threshold: float = 0.5,
    hop_seconds: float = 0.01,
) -> Dict[str, object]:
    """One dict with everything the paper / dashboard needs."""
    y_pred = (y_score >= threshold).astype(np.float32)
    precision, recall, f1 = per_class_prf(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "mAP": mean_average_precision(y_true, y_score),
        "macro_auroc": macro_auroc(y_true, y_score),
        "macro_f1": float(np.nanmean(f1[y_true.sum(axis=0) > 0])) if (y_true.sum(axis=0) > 0).any() else float("nan"),
        "ece": expected_calibration_error(y_true, y_score),
        "per_class": {
            name: {
                "AP": average_precision(y_true[:, i], y_score[:, i]),
                "AUROC": auroc(y_true[:, i], y_score[:, i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(y_true[:, i].sum()),
            }
            for i, name in enumerate(class_names)
        },
    }

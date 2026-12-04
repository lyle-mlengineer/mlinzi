import numpy as np

from mlinzi.metrics import (
    auroc,
    average_precision,
    detection_latency_seconds,
    expected_calibration_error,
    false_triggers_per_hour,
    macro_f1,
    mean_average_precision,
    threshold_sweep,
    trigger_events,
)


def test_average_precision_perfect_and_random():
    y = np.array([[1.0], [1.0], [0.0], [0.0]])
    perfect = np.array([[0.9], [0.8], [0.2], [0.1]])
    assert average_precision(y, perfect) == 1.0
    worst = np.array([[0.1], [0.2], [0.8], [0.9]])
    assert average_precision(y, worst) < 0.6


def test_auroc_extremes():
    y = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    assert auroc(y, np.array([0.9, 0.8, 0.3, 0.2, 0.1])) == 1.0
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9, 0.7])) == 0.0
    # ties -> 0.5 behaviour
    assert auroc(y, np.full(5, 0.5)) == 0.5


def test_mean_average_precision_ignores_absent_classes():
    y = np.array([[1.0, 0.0], [0.0, 0.0]])
    s = np.array([[0.9, 0.1], [0.2, 0.3]])
    assert np.isclose(mean_average_precision(y, s), 1.0)


def test_macro_f1_and_threshold_sweep():
    y = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    s = np.array([[0.9, 0.1], [0.7, 0.2], [0.2, 0.1], [0.1, 0.95]])
    assert macro_f1(y, (s > 0.5).astype(np.float32)) == 1.0
    thr, f1 = threshold_sweep(y, s)
    assert 0.0 <= thr <= 1.0 and f1 > 0.9


def test_ece_zero_for_perfect_calibration():
    y = np.array([[1.0], [1.0], [0.0], [0.0]])
    s = np.array([[1.0], [1.0], [0.0], [0.0]])
    assert expected_calibration_error(y, s) < 1e-6


def test_trigger_events_merges_adjacent_windows():
    scores = np.array([0.1, 0.9, 0.85, 0.2, 0.15, 0.7, 0.1], dtype=np.float32)
    ev = trigger_events(scores, threshold=0.5, hop_seconds=0.1, merge_gap_seconds=0.25)
    assert len(ev) == 2
    assert ev[0][0] == 0.0 + 0.1  # starts at the second window
    assert ev[1][0] == 0.5


def test_false_triggers_per_hour_counts_only_balloons():
    # 60 s of 0.1 s windows = 600 windows; one true event, one false event
    scores = np.zeros(600, dtype=np.float32)
    truth = np.zeros(600, dtype=np.float32)
    scores[10:20] = 0.9   # true positive region
    truth[10:20] = 1.0
    scores[300:310] = 0.9  # false alarm region
    ftr = false_triggers_per_hour(scores, truth, threshold=0.5, hop_seconds=0.1)
    assert np.isclose(ftr, 60.0)  # 1 false event in 1 minute -> 60/hour


def test_detection_latency():
    scores = np.array([0.1, 0.1, 0.9, 0.9], dtype=np.float32)
    truth = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    assert np.isclose(detection_latency_seconds(scores, truth, 0.5, 0.1), 0.2)

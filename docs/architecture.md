# Architecture

## 1. What the task actually is

Mlinzi is not a species classifier for a dashboard. It is a **closed-loop
controller** whose inputs are audio and whose outputs are actions. That changes
the model requirements:

| Requirement | Consequence for the architecture |
|---|---|
| Runs always-on, on battery/solar, on cheap hardware | small CNN, int8, no attention over long context |
| Must fire on *one* animal call in a noisy field | recall-first operating point, calibration, per-class thresholds |
| Must not fire on dogs, motorbikes, rain, people | explicit `non_target` and `background` classes, not "everything else" |
| Must know when it cannot hear well | auxiliary SNR head + SNR gate feeding the policy |
| Must be auditable after the fact | logits are calibrated probabilities, decisions are re-derivable |
| Must keep working when animals habituate | policy layer (see `src/mlinzi/policy.py`), not model changes |

## 2. Model survey and choice

| Model | Params | AudioSet mAP | Always-on CPU cost | Verdict |
|---|---|---|---|---|
| YAMNet (MobileNetV1, 1024-d) | 3.2 M | ~0.306 | low | strong baseline, but 1024-d pool and fixed 0.96 s window are bulky for 8–32 kHz bioacoustics |
| YAMNet-256 (STM32 distil) | 0.13 M | n/a (transfer) | very low | shows the parameter regime is feasible for MCUs |
| PANNs CNN14 | 81 M | 0.431 | high | excellent teacher, 300x too big for the device |
| AST / PaSST (transformers) | 87 M | 0.485 | very high | best accuracy, wrong deployment class |
| BEATs / NatureLM-audio encoder | 90 M+ | 0.48+ | very high | strongest bioacoustic transfer, server-side only |
| Perch 2.0 / BirdNET | ~8–50 M | n/a (bird-focused) | medium | great for birds, weak coverage of primates/insects |
| **MlinziNet-S (ours)** | **0.35–0.6 M** | **n/a (own label set)** | **~1 ms / s audio on 1 CPU core** | chosen: fits the controller budget, distils from any of the above |

The literature confirms this split: transformer audio taggers (AST, PaSST,
BEATs) win on accuracy, while CNN families (PANNs, MobileNet/YAMNet variants)
win on latency, memory and thermal stability on Raspberry-Pi-class devices
(Grau-Haro et al., 2025; Arioui et al., 2026). Mlinzi therefore uses a
**teacher-student** design: any large audio model is the teacher offline, and a
depthwise-separable CNN is what ships.

## 3. MlinziNet

```
waveform (16 or 32 kHz, 1–2 s)
  │  log-mel: 64 mels, 25 ms window, 10 ms hop, per-window standardisation
  ▼
(1, 64, 100)
  ├─ stem        conv3x3/s2 → conv3x3      (16 ch)
  ├─ stage 1..5  inverted residual blocks, expansion 4, SE, dw-separable
  │              widths 16-24-32-64-96, depths 1-2-2-2-1   (stride 2 between stages)
  ├─ head conv1x1 → 192
  ├─ attentive statistics pooling over time (attention-weighted mean ⊕ std)
  ├─ fc 384 → 192 (Hardswish, dropout 0.15)
  ├──▶ pest head   Linear(192 → 14)  sigmoid, multi-label
  └──▶ aux head    Linear(192 → 4)   SNR bin (auxiliary task, 0.1 weight)
```

Presets (`src/mlinzi/model.py`): `mlinzi_xs` (MCU scale), `mlinzi_s` (default
device model), `mlinzi_m` (edge server / gateway), `mlinzi_l` (teacher, same
topology at CNN14-class compute). All share the feature geometry, so
distillation is a pure width/depth transfer.

Design notes:

* **Attentive statistics pooling** instead of global average: a monkey alarm
  call is 200–400 ms inside a 1–2 s window. Mean+std over time, with learned
  time attention, preserves "how much and how long" - the cue that separates a
  distant call from a broadband transient.
* **Two heads.** The SNR-bin head costs 4 extra logits and gives the policy a
  learned "I cannot hear" signal, which is cheaper and more robust than running
  a separate noise estimator.
* **No recurrence.** Streaming state lives in the policy (confirm/cooldown/
  verification), not in the network - so the model is stateless, batching works,
  and quantisation is trivial.

## 4. Training recipe

1. **Labels.** 14 classes, multi-label (`|`-separated in the manifest): 8 pest
   classes, 3 non-target classes, 3 background classes (`src/mlinzi/labels.py`).
   Non-targets are learned explicitly so the decision threshold can be
   conservative without drowning in dog barks.
2. **Loss.** BCE with label smoothing, optionally Asymmetric Focal Loss
   (`focal_gamma > 0`) for the negative-dominant field distribution, plus
   0.1 × cross-entropy on the SNR head.
3. **Distillation.** Multi-label Bernoulli-KL with temperature
   (`multi_label_kd`), weight 0.5–0.7. The teacher can be any checkpoint of the
   same label set - in this repo a `mlinzi_l` trained on the same data (no
   external weights required), in production an AudioSet-pretrained PANNs/AST or
   a bioacoustic foundation model fine-tuned to the label set.
4. **Augmentation.** SpecAugment (8 freq / 12–24 time masks), mixup on log-mel
   (α=0.2), random gain, synthetic background beds and the parametric call
   synthesiser (`src/mlinzi/synth.py`) for rare classes.
5. **Schedule.** AdamW, cosine decay with warmup, grad-clip 5.0, EMA weights
   (decay 0.99–0.999) used for validation and export.
6. **Selection.** Best checkpoint by validation mAP; the operating threshold is
   chosen on validation macro-F1 and frozen for test - no test-set tuning.

## 5. Deployment

`python -m mlinzi.export --run runs/<name> --out deploy/` produces TorchScript,
a dynamically int8-quantised state dict and (if `onnx` is installed) ONNX with
verified `onnxruntime` latency, plus `deploy_report.json` with parameter count,
MACs per window, latencies and the real-time factor. See
[deployment.md](deployment.md).

## 6. Known weaknesses

* The pest taxonomy is coarse (one `monkey` class, not species). Vervet vs.
  baboon vs. macaque probably needs per-site fine-tuning of the head.
* Insects are treated as one class; acoustic insect monitoring needs its own
  narrow-band front-end.
* The non-target set (dog, human, livestock) is far from exhaustive; a
  deployment should log its own highest-scoring non-target false alarms and add
  them to the negative pool (active learning loop).
* Distillation from a synthetic teacher measures the mechanism, not the ceiling.
  The real ceiling needs AudioSet/Perch-class teachers plus field audio.

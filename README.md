# Mlinzi 🐒🔊

**An always-on acoustic guardian for crops and homesteads.**
It listens for animal sounds, decides whether a pest is actually there, plays a
species-appropriate deterrent (a leopard growl for monkeys, a raptor cry for a
bird flock, a beehive for elephants), then **re-listens to check whether it
worked** and updates what it plays next.

> `mlinzi` — Swahili for *guardian*.
>
> **Status: v0.1, pipeline-verification release.** The detector, policy, export
> path and evaluation battery are complete and tested (<!-- TEST_COUNT:START -->51<!-- TEST_COUNT:END --> tests). Every number in
> this README is produced by `scripts/run_smoke.py` on a **bundled synthetic
> corpus** — it verifies that the pipeline learns and measures correctly, *not*
> field accuracy. `paper/mlinzi_paper.md` §7 defines the field study that
> produces the field claims.

---

## Why a loop, not a classifier

Acoustic deterrents already exist and farmers already use them. They fail for
three reasons, none of which is the loudness of the sound:

| Failure | What Mlinzi does about it |
|---|---|
| **Habituation** — the same sound stops working within days | a tiered stimulus ladder, least-recently-used scheduling, escalation only after verified failures |
| **No trigger, no effect** — playback while the animal is absent wastes power and speeds up habituation | multi-window confirmation, an SNR gate, hourly/nightly caps |
| **No feedback** — nobody knows whether the deterrent worked | every playback is followed by a verification window; the outcome is logged and drives the ladder |

```
mic ── log-mel ── MlinziNet (14 sigmoids + SNR) ── policy ── speaker
                            ▲                        │
                            └──── re-listen ◀────────┘   verify → habituation update
```

## What is in the box

| Component | What it is |
|---|---|
| `mlinzi_s` detector | depthwise-separable CNN, **0.37 M params**, 64×100 log-mel, 14-class multi-label + SNR head, **7.5 ms/window** on one CPU core (RTF 0.0075) |
| deterrence bank | 8 pests → ordered stimulus ladders with behavioural evidence, priors and habituation rates (`src/mlinzi/labels.py`) |
| policy | confirmation, cooldown, SNR gate, quiet hours, rate caps, tier ladder, LRU scheduling, verification bookkeeping (`src/mlinzi/policy.py`) |
| simulator | night-scale raiding-group model with habituation + return dynamics, open-loop vs closed-loop ablation (`src/mlinzi/sim.py`) |
| tooling | manifest builder for ESC-50/FSD50K/folder/CSV corpora, training with knowledge distillation, operating-point evaluation, `predict.py` (wav → per-class probabilities + SNR bin, table or JSON), int8 export with latency/RTF report |
| docs | [`docs/architecture.md`](docs/architecture.md), [`docs/datasets.md`](docs/datasets.md), [`docs/deployment.md`](docs/deployment.md), [`paper/mlinzi_paper.md`](paper/mlinzi_paper.md), [`steps.md`](steps.md), [`progress.md`](progress.md) |

## Quickstart

```bash
pip install -r requirements.txt          # torch, numpy, soundfile, pyyaml, matplotlib

python -m pytest tests -q                # <!-- TEST_COUNT:START -->51<!-- TEST_COUNT:END --> tests, ~20 s on a laptop
python scripts/run_smoke.py              # teacher → distilled student → ablation
                                         # → eval → int8 export → policy sim → figures
python scripts/run_policy_sim.py         # just the closed-loop experiment
python scripts/fill_docs.py              # write results/*.json into README + paper
python scripts/fill_docs.py --check      # CI guard: fail if docs drift from artefacts
python scripts/demo_stream.py            # streaming night: detections → policy → verifications
python scripts/predict.py clip.wav       # score a wav: 14 pest probs + SNR bin
python scripts/run_site.py --scaffold    # site-data path: layout → preflight → train → export
python scripts/make_slides.py            # slides/mlinzi_deck.pptx from the same artefacts
```

Everything lands in:

```
runs/<name>/{config.yaml, metrics.jsonl, results.json, best.pt, test_predictions.npz}
results/{smoke_report.json, policy_sim.json, deploy_report.json}
assets/fig_*.png
deploy/{mlinzi.torchscript.pt, mlinzi_int8.pt, deploy_report.json}
```

Train on your own audio (one folder per label, or any CSV):

```bash
python scripts/prepare_manifest.py --mode folders --input data/raw/site_2025 \
    --out data/manifests/site.csv --dataset site
python -m mlinzi.train --config configs/mlinzi_s_real.yaml
python -m mlinzi.evaluate --run runs/mlinzi_s_fused
python -m mlinzi.export --run runs/mlinzi_s_fused --out deploy/
```

## The model

```
log-mel (1, 64, 100) → stem → 5 × inverted-residual stages (SE, dw-separable)
                    → 1×1 head → attentive statistics pooling (mean ⊕ std)
                    → pest head (14) + SNR head (4)
```

| preset | params | MACs / 1 s window | target |
|---|---|---|---|
| `mlinzi_xs` | 0.22 M | 19.9 M | Cortex-M7 / Ethos-U55 |
| `mlinzi_s` | 0.37 M | 25.7 M | Raspberry Pi 4/5, 1 core |
| `mlinzi_m` | 1.56 M | 78.2 M | gateway / Jetson Nano |
| `mlinzi_l` | 14.4 M | 946.5 M | distillation teacher |

(MACs per 1 s window at 64×100 log-mel, from `mlinzi.model.estimate_macs` on the
built model — the same call `scripts/run_smoke.py` records in the deploy report.)

Two design choices matter most: **stride down time but keep the frequency
axis** (the 8–16 kHz bird/insect band carries a third of the taxonomy), and
**attentive statistics pooling** (mean ⊕ std over time) so a 300 ms primate
alarm call inside a 1 s window is still visible. Bigger models — PANNs, AST,
BEATs, Perch, BirdNET, NatureLM-audio — are used as *teachers* through
multi-label Bernoulli-KL distillation, never shipped.

## The policy (the part that protects a field)

```
confirm ≥ 2 windows above θ  →  gate (SNR, quiet hours, ≤12 plays/h, ≤60/night)
  →  pick the lowest-tier stimulus not recently used
  →  play  →  verify at t+8 s  →  success: de-escalate · failure: escalate tier
```

`SAFETY_LIMITS` is code, not documentation: caps on playback rate, a minimum
confirmation time, an SNR gate, and a rule that a non-target top class (dog,
human, livestock) never triggers sound. See
[`docs/deployment.md`](docs/deployment.md) for the welfare and permitting rules a
real deployment must follow.

## Results (synthetic pipeline run)

> Every number below is written from `results/*.json` by
> `python scripts/fill_docs.py`; regenerate the artefacts first with
> `python scripts/run_smoke.py`. **This is a bundled synthetic corpus, not field
> audio** — it verifies that the pipeline learns and measures, not field accuracy.

<!-- DETECTOR_TABLE:START -->
| model | params | test mAP | macro-AUROC | macro-F1 @ thr | ECE |
|---|---|---|---|---|---|
| teacher (`mlinzi_m`) | 1.56 M | 0.587 | 0.877 | 0.525 | 0.034 |
| student, distilled (`mlinzi_s`) | 0.37 M | 0.632 | 0.928 | 0.569 | 0.043 |
| student, from scratch (`mlinzi_s`) | 0.37 M | 0.662 | 0.947 | 0.595 | 0.038 |

Distillation gain: **-0.0303 mAP** — *negative*: on this corpus the synthetic teacher is itself weaker than its student (§6), so there is nothing to transfer. The ablation shows the KD path runs and is measured; it does not show a benefit.

Macro-F1 and ECE are at the operating threshold selected on validation (never on test) and shared by every row; the winning epoch per run is in `runs/<name>/results.json`.
<!-- DETECTOR_TABLE:END -->

<!-- POLICY_TABLE:START -->
| condition | damage (a.u.) | plays / night | wasted frac. | verified efficacy | final habituation | damage ↓ vs none |
|---|---|---|---|---|---|---|
| no playback | 7583.6 ± 1500.4 | 0.0 | 0.000 | 0.000 | 0.677 | 0.0 % |
| fixed timer (blind schedule) | 7350.2 ± 1466.1 | 95.0 | 0.742 | 0.000 | 0.488 | 3.1 % |
| trigger-only (no caps, no ladder) | 407.7 ± 115.1 | 681.4 | 0.498 | 0.000 | 0.488 | 94.6 % |
| **closed loop (full policy)** | 329.8 ± 435.4 | 15.4 | 0.000 | 0.512 | 0.582 | 95.7 % |
| closed loop, no verification | 713.5 ± 930.4 | 17.6 | 0.000 | 0.463 | 0.577 | 90.6 % |
| closed loop, no LRU scheduling | 1787.0 ± 2083.9 | 24.1 | 0.000 | 0.356 | 0.502 | 76.4 % |

Damage: crop damage units per 8 h night, mean ± s.d. over 20 seeds  
Plays: deterrent playbacks issued per night  
Wasted frac.: fraction of playbacks issued while the group was absent  
Verified efficacy: fraction of playbacks followed by observed suppression  
Final habituation: mean per-stimulus flee probability at the end of the night
<!-- POLICY_TABLE:END -->

<!-- DEPLOY_TABLE:START -->
| artefact | size | latency / 1 s window | real-time factor |
|---|---|---|---|
| TorchScript fp32 | 1.76 MB | 7.47 ms | 0.0075 |
| dynamic int8 (linear+conv) | 1.33 MB | 9.68 ms | 0.0097 |

MACs per window: 25.7 M. `mlinzi_s`, 0.37 M params, one CPU core.

ONNX: skipped: No module named 'onnxscript'
<!-- DEPLOY_TABLE:END -->

### Figures

<!-- FIGURES:START -->
![fig_training_curves.png](assets/fig_training_curves.png)

![fig_per_class_ap.png](assets/fig_per_class_ap.png)

![fig_calibration.png](assets/fig_calibration.png)

![fig_architecture.png](assets/fig_architecture.png)

![fig_policy_sim.png](assets/fig_policy_sim.png)

![fig_deployment.png](assets/fig_deployment.png)
<!-- FIGURES:END -->

## Limitations, honestly

* **Synthetic numbers.** Everything reported above comes from a parametric
  synthesiser, not field audio. It proves the pipeline, not the field accuracy.
* **Primate classes are the weak spot.** Public corpora have thin, mismatched
  primate coverage; a few hundred site-matched calls matter more than any
  architecture change.
* **Habituation priors are from the literature, not from this device.** They are
  refitted online from verification outcomes, but that has not been validated in
  the field yet.
* **Insects, ultrasound and marine use cases are out of scope** for v0.1.

## Ethics

Playback is an intervention on wild animals. Deployments must honour noise
ordinances, avoid predator-call playback where protected predators or nesting
birds are present, obtain the relevant permits, and store logits/event metadata
rather than audio by default. The device is offline-first: nothing leaves the
plot unless an operator exports it.

## Roadmap

`steps.md` §9. Short version: site recordings → teacher from AudioSet/Perch →
site-held-out evaluation → microcontroller port → one-season ABAB field trial.

## Cite

```bibtex
@misc{mlinzi2026,
  title  = {Mlinzi: a closed-loop bioacoustic guardian for crop protection},
  author = {Lyle},
  year   = {2026},
  note   = {https://github.com/lyle-mlengineer/mlinzi},
}
```

Licensed under Apache-2.0 (see `LICENSE`). Datasets keep their own licences —
read [`docs/datasets.md`](docs/datasets.md) before training on ESC-50 (non-commercial).

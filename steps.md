# Steps

The build order for Mlinzi, as executed. Each step lists what it produces and how
to check it. Status: `[x]` done in v0.1, `[ ]` open.

## 0. Scope and success criteria

- [x] Decide what "act accordingly" means: playback of a species-appropriate
      deterrent plus a verification window (not just classification).
- [x] Fix the deployment class: always-on, one CPU core, ≤ 1 s latency budget,
      solar/battery, offline-first → sets the model size ceiling at ~1 M params.
- [x] Write the taxonomy (8 pests, 3 non-targets, 3 background) and the
      deterrence bank with evidence per stimulus.

## 1. Repository skeleton

- [x] `src/mlinzi/` package (audio, labels, model, losses, data, synth, metrics,
      policy, sim, train, evaluate, export, figures)
- [x] `configs/` YAML for teacher, distilled student, scratch ablation, real-data
      run, deployment policy
- [x] `scripts/` (prepare_manifest, run_smoke, run_policy_sim, make_slides)
- [x] `tests/` (<!-- TEST_COUNT:START -->42<!-- TEST_COUNT:END --> tests) and `requirements.txt`

## 2. Audio front-end

- [x] In-repo HTK-mel filterbank + log-mel front-end (no torchaudio dependency,
      identical numbers on device)
- [x] Window fix-length logic (tile/crop), SpecAugment, SNR estimate and binning
- [x] Unit tests: filterbank shape/area, normalisation, resampling, SNR separation

## 3. Model

- [x] MlinziNet: stem + 5 inverted-residual stages (SE, dw-separable), 1×1 head,
      attentive statistics pooling, two heads
- [x] Four presets (xs/s/m/l) with monotone parameter counts; MAC estimator
- [x] EMA with step-adaptive decay; multi-label distillation loss; asymmetric loss
- [x] Tests: shapes, gradient coverage, MAC scaling, EMA behaviour

## 4. Data path

- [x] Manifest CSV format + reader, stratified split assignment
- [x] `scripts/prepare_manifest.py` for ESC-50 / folder-per-label / arbitrary CSV
- [x] Parametric synthesiser for CI and rare-class augmentation
- [x] Dataset survey, licensing and split rules in `docs/datasets.md`

## 5. Training and evaluation

- [x] Config-driven training loop (OneCycle, AMP-ready, grad clip, KD, EMA,
      JSONL metrics, best-checkpoint selection)
- [x] Evaluation at the operating point: mAP, macro-AUROC, macro-F1,
      per-class P/R/F1, ECE, threshold sweep, FTR/h, detection latency
- [x] Threshold from validation only, frozen for test

## 6. Policy (the product)

- [x] Streaming deterrance policy: confirmation, cooldown, SNR gate, quiet hours,
      hourly/nightly caps, tiered ladder, least-recently-used scheduling,
      verification bookkeeping, escalation/de-escalation
- [x] Hard-coded `SAFETY_LIMITS` and `enforce_safety`
- [x] Night-scale simulator with habituation and return dynamics
- [x] Tests: confirmation, cooldown, caps, gates, escalation, anti-repetition

## 7. Export and deployment

- [x] TorchScript export (tuple-output wrapper), dynamic int8, optional ONNX
- [x] Latency + real-time-factor reporting in `deploy_report.json`
- [x] Deployment notes: hardware tiers, power, audio hygiene, failure modes

## 8. Documentation and communication

- [x] `README.md` (what, why, how, results, limitations)
- [x] `docs/{architecture,datasets,deployment}.md`
- [x] `paper/mlinzi_paper.md` (system report + field protocol)
- [x] `slides/mlinzi_deck.pptx` generated from run artefacts
- [x] `scripts/fill_docs.py` renders `results/*.json` into README and the paper
      (`--check` fails if the docs drift from the artefacts)
- [x] `steps.md`, `progress.md`

- [x] Site/day grouped splits (`--split-by site_day`, in `prepare_manifest.py`
      and `run_site.py`): whole `(site, day)` groups held out, so no night or
      plot straddles train/test; the report prints group placement and a
      per-class x split table;
- [x] One-command site path (`scripts/run_site.py`): folder-per-label layout,
      coverage/gap preflight that blocks training below `--min-per-class`, alias
      mapping, optional fusion with public manifests, then train → eval → export;

## 9. Next (field release)

- [ ] Site recordings: 300–500 primate calls + 10 h of site negatives
- [ ] Train with an AudioSet/Perch-class teacher (needs weights + licence review)
- [ ] Site-held-out test numbers (mAP, per-class AP, FTR/h, calibration)
- [ ] On-device port: TFLite-Micro / Ethos-U55, measure real power per night
- [ ] One-season ABAB field trial per §7 of the paper
- [ ] Refit habituation parameters from logged verification outcomes
- [ ] Welfare review per stimulus tier with a collaborating ecologist

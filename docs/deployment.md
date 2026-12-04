# Deployment

## 1. Where it runs

| Tier | Example hardware | Model | Notes |
|---|---|---|---|
| A. Microcontroller | STM32U5 / STM32N6 (Ethos-U55 NPU), ESP32-S3 | `mlinzi_xs` int8 | 0.22 M params, TFLite-Micro; the STM32 YAMNet-256 reference (130 k params) proves the regime |
| B. Linux SBC | Raspberry Pi 4/5, Orange Pi, 1 core at 1.2–1.5 GHz | `mlinzi_s` int8 | the reference device; TorchScript or ONNX Runtime |
| C. Gateway | Jetson Orin Nano, N100 mini-PC, phone | `mlinzi_m` fp16 | multi-mic array, several plots per unit |

`python -m mlinzi.export --run runs/mlinzi_s_distill --out deploy/` writes
`mlinzi.torchscript.pt`, `mlinzi_int8.pt`, an ONNX file when the exporter is
installed, and `deploy_report.json` with parameter count, MACs per window,
latency, and the real-time factor (fraction of the 1 s window spent on
inference). Anything below ~0.2 is comfortable for always-on.

## 2. Runtime shape

```
mic (16/32 kHz, mono)
  └─ ring buffer 2 s
      └─ every hop (0.5–1.0 s): log-mel 64 × T  →  MlinziNet  →  14 sigmoids + SNR bin
          └─ DeterrencePolicy.observe(t, scores, snr_db, hour, pest=None)
              ├─ confirm over >= 2 windows
              ├─ gates: SNR, quiet hours, hour/night caps
              ├─ choose stimulus (tier ladder, least-recently-used)
              ├─ emit action  →  audio out (speaker, 0.5–4 s WAV/OGG)
              └─ schedule verification at t + 8 s → update habituation/tier
```

Reference implementation: `src/mlinzi/policy.py` (state machine) and
`src/mlinzi/export.py` (artefacts). A 40-line C++/Python device loop is in
`scripts/demo_stream.py`.

## 3. Power and storage

* Inference dominates power only if it runs every frame. Run it on a 0.5 s hop
  with a 1 s window (50 % overlap) and sleep between hops: on a Pi 4 the CPU is
  busy ~2 % of the time.
* Storage: keep **no audio** by default. Write a 2 s pre-trigger + 2 s
  post-trigger clip **only** when an event is confirmed, plus a JSONL event log
  (timestamp, scores, action, verification outcome). That is enough for auditing
  and for retraining, without storing people's conversations.
* The event log is the training set for the next iteration: confirmed detections
  are positives, verified failures are hard positives, and human-labelled false
  alarms become new negatives.

## 4. Speaker and acoustics

* A 3–5 W horn speaker outdoors carries 50–100 m for primate alarm calls. Sound
  pressure at 1 m should stay under local ordinance limits (commonly 60–70 dB(A)
  at the property boundary); measure, don't assume.
* Playback and microphone **must not overlap** — the policy's verify window
  requires a clean listen. Mute the mic while playing, then re-open.
* Wind noise is the dominant failure mode. A foam/polyurethane shield matters
  more than a better model; the SNR gate will simply refuse to act otherwise.

## 5. Safety and welfare rules (enforce in code, not in a document)

1. `SAFETY_LIMITS` in `src/mlinzi/labels.py` caps plays/hour and plays/night and
   requires ≥ 2 confirmation windows. `PolicyConfig.enforce_safety` should never
   be disabled in a shipped build.
2. Never play when the classifier's top class is a `non_target` (dog, human,
   livestock) — that is what the classes are for.
3. Human voice detection near the device disables playback for the rest of the
   hour. People, not animals, are the reason this rule exists.
4. Per-species review before enabling a stimulus tier: predator-call playback
   near nesting birds, or lion roars near real predators, are welfare and
   conservation risks, and may be illegal.
5. Log every action with the stimulus name and the verification result. If the
   verification rate for a stimulus drops below ~0.3 over a week, the device must
   stop using it and alert the operator (habituation, or a broken speaker).

## 6. Latency budget (reference device, Pi 4 class)

| Stage | Budget | Notes |
|---|---|---|
| ADC + framing | 5 ms | overlap with inference |
| log-mel 64 × 100 | 2–4 ms | numpy/torch, or CMSIS-DSP on MCU |
| MlinziNet-S int8 | 1–3 ms | measured in `deploy_report.json` |
| policy + logging | < 1 ms | pure Python on the SBC, C on MCU |
| playback (when triggered) | 0.5–4 s | the only expensive part |

## 7. Failure modes to expect

| Symptom | Cause | Fix |
|---|---|---|
| Fires at dawn/dusk | bird chorus class overlap | site-specific negatives, raise threshold for `bird_flock` |
| Fires at motorbikes | broadband transient | add engine/vehicle negatives, add a 20 ms transient rejection in the policy |
| Silent at night | mic condensation / clipped gain | health-check tone, log RMS, SNR gate raises an alert instead of acting |
| Siren used to work, now nothing | habituation | escalate tier, change stimulus, lengthen cooldown (already automatic) |
| Consumption explosion | amplifier + playback rate | cap plays, prefer lowest tier, prefer short stimuli |

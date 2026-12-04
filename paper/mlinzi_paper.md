# Mlinzi: a closed-loop bioacoustic guardian — detecting crop pests and verifying that the deterrent worked

**Technical report, v0.1 (pipeline-verification release)**

> **Scope note.** This report describes the system, the model, the policy and the
> full experimental protocol. The numbers in §5 come from a **synthetic
> parametric corpus** that is bundled with the repository, not from field
> recordings: they verify that every component is implemented, trainable,
> measurable and exportable, and they are labelled as such throughout. §7
> specifies the field study that produces the claims we do not yet make.

---

## Abstract

Crop raiding by primates, birds, rodents and wild pigs is a major and growing
source of smallholder loss across sub-Saharan Africa and South Asia. Farmers
already use acoustic deterrents — shouts, tins, dogs, radios — and report that
they stop working within days. We argue that the failure is not acoustic but
control-theoretic: static or unconditional playback makes animals habituate,
and the farmer has no signal telling them whether a deterrent worked. We present
**Mlinzi** ("guardian"), an always-on acoustic system organised as a closed loop:
a 14-class multi-label detector runs continuously on a microcontroller-class
convolutional network (**MlinziNet**, 0.22–2.9 M parameters), and a policy layer
confirms detections over multiple windows, gates on signal-to-noise ratio and
rate limits, selects a species-appropriate stimulus from a documented deterrence
bank, plays it, and then **re-listens to verify suppression**, feeding the
outcome back into a per-stimulus habituation model and an escalation ladder.

We contribute (i) a deployment-first architecture family with attentive
statistics pooling and an auxiliary SNR head, trained with multi-label
Bernoulli-KL distillation from any larger audio teacher; (ii) an explicit
non-target taxonomy so that recall can be spent on pests rather than on dogs and
motorbikes; (iii) a safety-constrained deterrence policy with verification-based
habituation tracking; and (iv) an open, reproducible pipeline (data manifests,
training, evaluation at operating point, calibration, int8 export with latency
and real-time-factor reporting, and a night-scale deployment simulator).
<!-- ABSTRACT_NUMBERS:START -->
On the bundled synthetic corpus the distilled 0.37 M-parameter student reaches **mAP 0.632 / macro-F1 0.569** at its validation-selected threshold, and in 8-hour simulated nights the closed loop reduces crop damage by **95.7 %** relative to no playback (7584 → 330 a.u.) while issuing **15.4** playbacks per night instead of the **95** a fixed-schedule deterrent issues at **3.1 %** damage reduction. Knowledge distillation is wired end to end but shows **no gain on this corpus** (Δ mAP -0.030 versus training the same student from scratch), because the synthetic teacher is itself weaker than its student. All figures are measured pipeline behaviour on synthetic audio and are not field accuracy; §6 states what a field trial would have to establish.
<!-- ABSTRACT_NUMBERS:END -->

---

## 1. Introduction

Smallholder plots in the tropics lose a large fraction of their harvest to
vertebrate crop raiders. Fencing is expensive and static, and lethal control is
increasingly restricted and ecologically undesirable. Acoustic deterrence is
attractive: it is non-contact, non-lethal, cheap (one microphone, one speaker,
one microcontroller) and inherently species-selective if recognition is reliable.

In practice, acoustic deterrence fails for three reasons that have little to do
with the quality of the sound played:

1. **Habituation.** Repeated presentation of the same stimulus produces
   decreasing response within days (Bomford & O'Brien, 1990). A device that plays
   on a timer is a metronome for the animals.
2. **No trigger, no effect.** Playback when the animal is absent wastes power,
   disturbs neighbours and accelerates habituation; the deterrent must fire on
   presence, which requires recognition in noise.
3. **No feedback.** A farmer cannot tell whether a deterrent produced the
   absence of animals or whether the animals simply did not come. Without a
   measurement, there is nothing to adapt — by machine or by human.

Mlinzi addresses all three with one design decision: **the classifier is not the
product; the loop is.** Recognition supplies state to a policy that decides
when to act, what to play, whether it worked, and how to change what it plays
next.

Our contributions:

* **A deployment-first model family.** MlinziNet is a depthwise-separable CNN
  with squeeze-excitation and attentive statistics pooling, 0.22–2.9 M
  parameters, ~12–90 MMAC per one-second window, quantisable to int8, and
  trained by distillation from any larger audio teacher (PANNs, AST, BEATs,
  Perch, BirdNET, NatureLM-audio).
* **An explicit detection taxonomy.** Eight pest classes, three non-target
  classes (livestock, dog, human) and three background classes (frog, weather,
  engine), trained jointly as multi-label targets. Non-targets are learned so
  that a recall-favouring threshold does not drown a device in dog barks.
* **A verified closed-loop policy.** Confirmation over multiple windows, SNR and
  quiet-hour gates, hard rate caps, a tiered stimulus ladder with
  least-recently-used scheduling, and a re-listen window that converts every
  playback into a supervision signal for habituation.
* **An open, testable pipeline.** Manifest tooling for ESC-50/FSD50K/folder/CSV
  corpora; training with distillation, EMA and asymmetric loss; evaluation at
  the operating point (precision/recall/F1, mAP, AUROC, calibration, false
  triggers per hour); int8 export with measured latency and real-time factor;
  and a night-scale simulator for policy design.

## 2. Related work

**Bioacoustic recognition.** Deep networks are now the default tool for animal
sound (Stowell, 2022). Large supervised models trained on bird song — BirdNET
(Kahl et al., 2021), Perch (Hamer et al., 2023) and its multi-taxa successor
Perch 2.0 (van Merriënboer et al., 2025) — achieve state-of-the-art results on
BirdSet (Rauch et al., 2024) and BEANS (Hagiwara et al., 2022). Self-supervised
and audio-language models (AVES, Hagiwara, 2023; BioLingual/AnimalSpeak,
Robinson et al., 2023; NatureLM-audio, Robinson et al., 2025; BEATs, Chen et al.,
2023) transfer well and, when probed attentively, are the strongest general
bioacoustic encoders (Schwinger et al., 2025). None of these is designed for the
decision layer Mlinzi needs, but any of them can serve as the distillation
teacher.

**Audio tagging architectures.** PANNs (Kong et al., 2020) established
CNN14-scale pretraining on AudioSet (Gemmeke et al., 2017); AST (Gong et al.,
2021) brought transformer accuracy; MobileNet-family models (Howard et al.,
2017; Sandler et al., 2018; Howard et al., 2019) established the efficient
regime in which YAMNet operates. Empirical studies of resource-constrained
deployment consistently find transformer taggers more accurate and
CNN/MobileNet taggers substantially cheaper and more thermally stable on
Raspberry-Pi-class hardware (Grau-Haro et al., 2025), and the STM32 YAMNet-256
port (130 k parameters) shows the microcontroller regime is reachable. MlinziNet
sits deliberately in the CNN regime and recovers accuracy by distillation
(Hinton et al., 2015; López-Paz et al., 2016) rather than by scale.

**Acoustic deterrence and animal behaviour.** Playback experiments are the
classic tool of behavioural ecology: vervet monkeys respond categorically to
conspecific leopard, eagle and snake alarm calls (Seyfarth, Cheney & Marler,
1980), and elephants avoid bee swarms and respond to lion vocalisations — the
behavioural basis of the "beehive fence" (Vollrath & Douglas-Hamilton, 2002;
King et al., 2007). Reviews of sonic deterrents in wildlife damage control
emphasise habituation as the dominant limiting factor and recommend
unpredictability, variable stimuli, and triggering on presence (Bomford &
O'Brien, 1990). Mlinzi implements exactly those recommendations, and adds
automatic verification.

## 3. The Mlinzi system

### 3.1 Task formulation

Given a stream of audio, at each window *t* the detector produces a vector of
per-class probabilities **p**ₜ ∈ [0,1]¹⁴ (multi-label) and an SNR-bin estimate
*s*ₜ ∈ {0..3}. A policy π maps the recent history (p, s, time of day, action
history, per-stimulus verification statistics) to an action *a*ₜ ∈ {wait, play
stimulus *j*}. The objective is not accuracy but **damage per playback**:
minimise crop exposure subject to hard caps on playbacks, and subject to a
per-stimulus habituation constraint that playback must not systematically reduce
future responsiveness.

### 3.2 Front-end

Log-mel spectrograms: 25 ms window, 10 ms hop, 64 mel bands (f_min = 50 Hz,
f_max = Nyquist), computed with an in-repo triangular HTK-mel filterbank so the
device and the training pipeline share one definition
(`src/mlinzi/audio.py`). A window is 100 frames (1 s) at 16 kHz for
microcontroller-class operation and 200 frames (2 s) at 32 kHz when the 8–16 kHz
band matters (birds, insects). Features are standardised per window; a
dynamic-range floor of 80 dB prevents silence from dominating the input.
Training augmentation: SpecAugment (Park et al., 2019) with 8 frequency and 12–24
time masks, mixup on log-mel (α = 0.2), random gain, and background beds drawn
from the synthesiser.

### 3.3 MlinziNet

```
log-mel (1, 64, 100)
 → stem conv3×3/s2 → conv3×3            (16 ch)
 → 5 stages of inverted residuals, expansion 4, squeeze-excitation,
   depthwise-separable, widths 16-24-32-64-96, depths 1-2-2-2-1
   (strides: 2×2 in the first three stages, time-only afterwards)
 → 1×1 head conv → 192 ch
 → attentive statistics pooling over time (attention-weighted mean ⊕ std)
 → fc → 192 → pest head (14 sigmoids) + SNR head (4-way)
```

Strided pooling stops halving the frequency axis after the third stage: the
8–16 kHz bird/insect band is where the discriminative energy lives for a third
of the taxonomy, and it is cheap to preserve. Attentive statistics pooling
retains both how *much* and how *long* a call was present, which a plain mean
pool discards — a tantamount consideration for 200–400 ms primate alarm calls
inside a 1 s window. The network is stateless: all streaming state lives in the
policy, so batching, quantisation and tracing are trivial.

Presets (`src/mlinzi/model.py`): `mlinzi_xs` (0.22 M, microcontroller),
`mlinzi_s` (0.37 M, reference device), `mlinzi_m` (1.56 M, gateway),
`mlinzi_l` (14.4 M, teacher). All share the same feature geometry, so
distillation is a pure width/depth transfer.

### 3.4 Training

Multi-label objective over the 14 classes:

L = L_BCE(σ(z), y) + α·L_KD + λ·L_aux

with label smoothing (ε = 0.05), optional asymmetric focal loss (Ben-Baruch et
al., 2021) for the negative-dominant field distribution, and a 4-way
cross-entropy auxiliary loss on the SNR bin (λ = 0.1) that gives the policy a
learned "I cannot hear" signal. Distillation uses the Bernoulli-KL form for
independent per-class labels with temperature *T* and the *T*² scaling of
López-Paz et al. (2016):

L_KD = T² · mean[ p_T log(p_T / p_S) + (1 − p_T) log((1 − p_T)/(1 − p_S)) ],
p = σ(z/T)

Optimisation: AdamW, OneCycle schedule, gradient clipping at 5.0, EMA weights
with a step-adaptive decay (min(decay, (1+t)/(10+t))) used for validation and
export. Checkpoint selection is by validation mAP; the operating threshold is
selected on validation macro-F1 and frozen before test evaluation.

### 3.5 The deterrence bank

`src/mlinzi/labels.py` stores the act side as data: for each pest, an ordered
ladder of stimuli with a behavioural rationale, a prior effectiveness, a
per-repeat habituation rate, duration and a tier. Entries include leopard growl
and crowned-eagle cry for monkeys (predator calls with established playback
effects), conspecific alarm calls as a low-disturbance first tier, beehive noise
and lion roar for elephants, raptor screech and conspecific distress calls for
bird flocks, and guard-dog barking for rodents and wild pigs. The ladder is
sorted by tier then by prior effectiveness, so a deployment can retune it per
site without touching code.

### 3.6 From detections to actions

```
Algorithm 1  Mlinzi closed loop (per window)
  require: p_t, s_t, t, hour, caps
  1  if verifying and t >= verify_until:
         drop = (score_before - min(recent)) / score_before
         verified = drop >= verify_drop
         update habituation counters; escalate tier if failures >= F
                                        de-escalate if successes >= S
  2  streak[c] = streak[c] + 1 if p_t[c] >= theta else 0
  3  c* = argmax p_t ;  if streak[c*] < confirm_frames: return WAIT
  4  if s_t < snr_min or quiet_hours(hour) or rate_caps_exceeded(): return WAIT
  5  j = ladder(c*) restricted to tier <= current_tier, least recently used
  6  play(j); schedule verification at t + verify_window
```

Safety is enforced in one place (`SAFETY_LIMITS`, plus
`PolicyConfig.enforce_safety`): at least two confirmation windows, ≤ 12
playbacks per hour, ≤ 60 per night, an SNR gate, an optional quiet-hours window,
and a rule that a `non_target` top class never triggers playback. Every action
is logged with its verification outcome, which is what makes the device
auditable and the habituation model refittable.

## 4. Experimental protocol

**Data.** The public corpora that the taxonomy is built against are ESC-50
(Piczak, 2015), FSD50K (Fonseca et al., 2021), AudioSet (labels only; used for
teacher pretraining), Xeno-canto/BirdSet, iNaturalist/AnimalSpeak, and BEANS;
see `docs/datasets.md` for licences, coverage per class and the manifest
commands. Splits are by site and day — never by clip — and one site is fully
held out for test.

**Synthetic stand-in corpus (this report).** Because none of the above can be
downloaded inside CI, and because the field claims are not yet licensed by data
we hold, §5 uses `src/mlinzi/synth.py`: a parametric synthesiser with one
physical recipe per class (fundamental range, partial amplitudes, FM/AM rates,
syllable counts, noise band) rendering 1 s clips at 16 kHz with random gain,
random SNR (0–25 dB), 35 % background beds and 15 % multi-label mixing. This
corpus is a *pipeline test*: it contains none of the acoustic variability of
real recordings, and its absolute numbers must not be read as field accuracy.
Every artefact in §5 is reproducible with `scripts/run_smoke.py`.

**Metrics.** Detection: mAP, macro-AUROC, macro-F1 at the operating threshold,
per-class AP, expected calibration error (15 bins). Operation: false triggers
per hour of audio (merged trigger events that contain no positive window) and
detection latency. Deterrence (simulated): crop damage in arbitrary units,
playbacks per night, wasted-playback fraction (plays issued while the group was
absent), verified efficacy rate (plays followed by suppression within the
verification window) and final habituation (mean per-stimulus flee probability).

**Simulator.** `src/mlinzi/sim.py` models one raiding group with (i) a Poisson
arrival process, (ii) state-dependent vulnerability (only raiding animals can be
deterred), (iii) per-stimulus multiplicative habituation with hourly partial
recovery, and (iv) return after a refractory period. Constants are the priors in
the deterrence bank; the simulator is a design tool and does not establish field
efficacy.

## 5. Results

### 5.1 Detector, synthetic pipeline run

<!-- DETECTOR_TABLE:START -->
| model | params | test mAP | macro-AUROC | macro-F1 @ thr | ECE |
|---|---|---|---|---|---|
| teacher (`mlinzi_m`) | 1.56 M | 0.587 | 0.877 | 0.525 | 0.034 |
| student, distilled (`mlinzi_s`) | 0.37 M | 0.632 | 0.928 | 0.569 | 0.043 |
| student, from scratch (`mlinzi_s`) | 0.37 M | 0.662 | 0.947 | 0.595 | 0.038 |

Distillation gain: **-0.0303 mAP** — *negative*: on this corpus the synthetic teacher is itself weaker than its student (§6), so there is nothing to transfer. The ablation shows the KD path runs and is measured; it does not show a benefit.

Macro-F1 and ECE are at the operating threshold selected on validation (never on test) and shared by every row; the winning epoch per run is in `runs/<name>/results.json`.
<!-- DETECTOR_TABLE:END -->

<!-- FIG_CURVES:START -->
![fig_training_curves.png](../assets/fig_training_curves.png)

*Figure 2. Validation mAP and macro-F1 per epoch, distilled student.*
<!-- FIG_CURVES:END -->

<!-- FIG_PER_CLASS:START -->
![fig_per_class_ap.png](../assets/fig_per_class_ap.png)

*Figure 3. Per-class average precision, held-out synthetic split.*
<!-- FIG_PER_CLASS:END -->

### 5.2 Closed-loop policy, simulated nights

Twenty seeds × 8 simulated hours per condition.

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

<!-- FIG_SIM:START -->
![fig_policy_sim.png](../assets/fig_policy_sim.png)

*Figure 5. Crop damage and playbacks per simulated night, by condition.*
<!-- FIG_SIM:END -->

### 5.3 Deployment cost

<!-- DEPLOY_TABLE:START -->
| artefact | size | latency / 1 s window | real-time factor |
|---|---|---|---|
| TorchScript fp32 | 1.76 MB | 7.47 ms | 0.0075 |
| dynamic int8 (linear+conv) | 1.33 MB | 9.68 ms | 0.0097 |

MACs per window: 25.7 M. `mlinzi_s`, 0.37 M params, one CPU core.

ONNX: skipped: No module named 'onnxscript'
<!-- DEPLOY_TABLE:END -->

<!-- FIG_DEPLOY:START -->
![fig_deployment.png](../assets/fig_deployment.png)

*Figure 6. Params, MACs and measured latency per preset.*
<!-- FIG_DEPLOY:END -->

Measured on the build machine, CPU only; the device figures in `docs/deployment.md`
are projections from MAC counts, not measurements.

## 6. Discussion and limitations

* **The numbers here are synthetic.** They establish that the pipeline learns,
  that distillation is wired correctly, that metrics and calibration behave, and
  that the artefact chain (train → evaluate → quantise → policy) runs end to end.
  They say nothing about field mAP.
* **The distillation ablation is negative on this corpus.** The synthetic teacher
  (`mlinzi_m`, 12 epochs) lands at lower test mAP than its `mlinzi_s` student, so
  there is no dark knowledge to transfer and the KD run loses 0.030 mAP to its
  from-scratch twin. The loss terms, temperature and EMA path are exercised and
  tested; the *benefit* is not demonstrated here and requires a genuinely stronger
  teacher (AudioSet/Perch-class), which is step 9.
* **int8 is slower than fp32 on the build machine** (9.7 vs 7.5 ms/window). It is
  kept for the 4× smaller artefact on MCU-class targets; that trade-off is a
  projection until the device port, and is labelled as such wherever it appears.
* **Habituation is modelled, not observed.** The ladder and the escalation rule
  are principled extrapolations from the deterrence literature; the per-stimulus
  parameters must be refitted from logged verification outcomes on a real plot.
* **Primate coverage is the weak link.** Public corpora contain few
  site-matched primate alarm calls; a few hundred labelled calls from the target
  area are worth more than any architecture change.
* **Non-target enumeration is open-ended.** The three non-target classes cover
  the common cases; a deployment must add its own false alarms as negatives
  (the event log is designed for this).
* **Welfare.** Predator-call playback is an intervention on wild animals and can
  displace non-target species. Rate caps and per-species review are engineering
  requirements, not optional policy.

## 7. Field study protocol (planned)

A preregistered ABAB-within-site design over one growing season:

1. **Sites.** 3 plots, ≥ 1 km apart, same crop calendar, one held-out site for
   test of the detector.
2. **Arms.** (a) no device, (b) fixed-schedule deterrent (the current practice),
   (c) Mlinzi closed loop, (d) Mlinzi with verification disabled; randomised
   weekly blocks, ≥ 4 blocks per arm per site.
3. **Primary outcome.** Crop damage per plot-week, measured by tagged-plant
   counts by a blind assessor.
4. **Secondary.** Verified efficacy rate, playbacks per night, wasted-playback
   fraction, species-specific detection AP, false triggers per hour, animal
   re-approach latency, welfare indicators (flight distance, group cohesion).
5. **Detector evaluation.** Site-held-out test split; report mAP, per-class AP,
   FTR/h and calibration, at a threshold frozen before the season.
6. **Power.** With σ ≈ 15 % plot-week damage and a 25 % expected reduction,
   4 blocks × 3 plots × 2 arms gives ≈ 0.8 power at α = 0.05 (paired by
   plot-week); we will confirm with a simulation study before launch.

## 8. Ethics statement

Mlinzi emits sound at wild animals and records audio outdoors. Deployments must
(i) respect local noise ordinances and quiet hours, (ii) not play predator calls
where protected predators or nesting birds are present, (iii) obtain permits for
playback experiments, (iv) store logits and event metadata rather than audio by
default, and (v) treat recordings containing human speech as personal data. The
code enforces rate caps and gates; the remaining decisions are human.

## 9. Conclusion

Mlinzi's claim is narrow and testable: recognition is necessary but not
sufficient, and adding confirmation, verification and anti-habituation
scheduling to a small detector produces a measurably better deterrent per
playback. The system, its tests and its reporting pipeline are released so that
the claim can be checked — first in simulation, then in a field season.

## References

Ben-Baruch, E., Ridnik, T., Zamir, N., Noy, A., Friedman, I., Protter, M., Zelnik-Manor, L. (2021). Asymmetric loss for multi-label classification. *ICCV*.

Bomford, M., O'Brien, P. H. (1990). Sonic deterrents in animal damage control: a review of device tests and effectiveness. *Wildlife Society Bulletin* 18(4), 411–422.

Chen, S., Wu, Y., Wang, C., Liu, S., Tompkins, D., Chen, Z., Wei, F. (2023). BEATs: Audio pre-training with acoustic tokenizers. *ICML*.

Fonseca, E., Favory, X., Pons, J., Font, F., Serra, X. (2021). FSD50K: An open dataset of human-labeled sound events. *IEEE/ACM TASLP* 30, 829–852.

Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M., Ritter, M. (2017). Audio Set: An ontology and human-labeled dataset for audio events. *ICASSP*.

Ghani, B., Baier, A. L., Kalkman, V. J., Stowell, D. (2026). Twelve quick tips for applying deep learning to animal sounds. *PLOS Computational Biology* 22(8), e1014604.

Ghani, B., Kalkman, V. J., Planqué, R., Vellinga, W.-P., Gill, L., Stowell, D. (2025). Impact of transfer learning methods and dataset characteristics on generalization in birdsong classification. *Scientific Reports*.

Gong, Y., Chung, Y.-A., Glass, J. (2021). AST: Audio spectrogram transformer. *Interspeech*.

Grau-Haro, J., Ribes-Serrano, R., Naranjo-Alcazar, J., Garcia-Ballesteros, M., Zuccarello, P. (2025). Comprehensive evaluation of CNN-based audio tagging models on resource-constrained devices. *arXiv:2509.14049*.

Hagiwara, M. (2023). AVES: Animal vocalization encoder based on self-supervision. *arXiv:2210.14493*.

Hagiwara, M., Hoffman, B., Liu, J.-Y., Cusimano, M., Effenberger, F., Zacarian, K. (2022). BEANS: The benchmark of animal sounds. *arXiv:2210.12300*.

Hamer, J., Triantafillou, E., van Merriënboer, B., Kahl, S., Tennies, J., Denton, T. (2023). Perch: A pre-trained bioacoustics model. *Google Research*.

Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv:1503.02531*.

Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv:1704.04861*.

Howard, A., Sandler, M., Chu, G., et al. (2019). Searching for MobileNetV3. *ICCV*.

Kahl, S., Wood, C. M., Eibl, M., Klinck, H. (2021). BirdNET: A deep learning solution for avian diversity monitoring. *Ecological Informatics* 61, 101236.

King, L. E., Douglas-Hamilton, I., Vollrath, F. (2007). African elephants run from the sound of disturbed bees. *Current Biology* 17(19), R832–R833.

Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W., Plumbley, M. D. (2020). PANNs: Large-scale pretrained audio neural networks for audio pattern recognition. *IEEE/ACM TASLP* 28, 2880–2894.

López-Paz, D., Bottou, L., Schölkopf, B., Vapnik, V. (2016). Unifying distillation and privileged information. *ICLR*.

Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., Le, Q. V. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Interspeech*.

Piczak, K. J. (2015). ESC: Dataset for environmental sound classification. *ACM Multimedia*.

Rauch, L., Schwinger, R., Wirth, M., Heinrich, R., Nordhausen, K., Tomforde, S., Sick, B. (2024). BirdSet: A large-scale dataset for audio classification in avian bioacoustics. *NeurIPS Datasets & Benchmarks*.

Robinson, D., Robinson, A., Akrapongpisak, L. (2023). Transferable models for bioacoustics with human language supervision. *arXiv:2308.04978*.

Robinson, D., Miron, M., Hagiwara, M., Pietquin, O. (2025). NatureLM-audio: An audio-language foundation model for bioacoustics. *ICLR*.

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*.

Schwinger, R., Vali Zadeh, P., Rauch, L., Kurz, M., Hauschild, T., Lapp, S., Tomforde, S. (2025). Foundation models for bioacoustics — a comparative review. *arXiv:2508.01277*.

Seyfarth, R. M., Cheney, D. L., Marler, P. (1980). Vervet monkey alarm calls: semantic communication in a free-ranging primate. *Animal Behaviour* 28(4), 1070–1094.

Stowell, D. (2022). Computational bioacoustics with deep learning: a review and roadmap. *PeerJ* 10, e13152.

van Merriënboer, B., Dumoulin, V., Hamer, J., Harrell, L., Burns, A., Denton, T. (2025). Perch 2.0: The bittern lesson for bioacoustics. *arXiv:2508.04665*.

Vollrath, F., Douglas-Hamilton, I. (2002). African bees to control African elephants. *Naturwissenschaften* 89, 508–511.

## Appendix A — Reproducing this report

```bash
pip install -r requirements.txt
python scripts/run_smoke.py          # train teacher + student + ablation, evaluate, export, simulate
python scripts/run_policy_sim.py     # the policy table and figure on their own
python scripts/fill_docs.py          # write results/*.json into README.md and this paper
python scripts/fill_docs.py --check  # fail if a document drifts from the artefacts
python scripts/demo_stream.py        # streaming night: scores -> policy -> verifications
python scripts/make_slides.py        # slides/mlinzi_deck.pptx from the same artefacts
python scripts/predict.py clip.wav   # score a file: 14 pest probabilities + SNR bin
python scripts/run_site.py --dry-run # site corpus preflight: coverage, gaps, plan
python scripts/run_site.py --split-by site_day   # grouped splits, then train -> evaluate -> export
python -m pytest tests -q            # <!-- TEST_COUNT:START -->60<!-- TEST_COUNT:END --> unit/integration tests
```

Artefacts: `runs/<name>/{config.yaml,metrics.jsonl,results.json,best.pt,test_predictions.npz}`,
`results/{smoke_report.json,policy_sim.json,deploy_report.json}`, `assets/fig_*.png`.

## Appendix B — Hyperparameters (synthetic run)

| setting | teacher | student (KD) | student (scratch) |
|---|---|---|---|
| preset | `mlinzi_m` | `mlinzi_s` | `mlinzi_s` |
| epochs | 12 | 16 | 16 |
| batch size | 32 | 32 | 32 |
| optimiser | AdamW 3e-3, wd 1e-4 | same | same |
| schedule | OneCycle, pct_start 0.15 | same | same |
| augmentation | SpecAugment + synth beds | same | same |
| distillation | — | Bernoulli-KL, T = 2, α = 0.7 | — |
| EMA | 0.995, step-adaptive | 0.99, step-adaptive | 0.99, step-adaptive |
| threshold | val macro-F1 | val macro-F1 | val macro-F1 |

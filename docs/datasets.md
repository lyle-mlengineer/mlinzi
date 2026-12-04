# Datasets

No single public corpus covers "the animals that raid a smallholding". Mlinzi
therefore fuses a small set of permissively-licensed corpora, plus a different
kind of data that only a deployment can produce: **recordings from the site
itself**.

## 1. The corpora

| Dataset | What it is | Scale | Licence | Role in Mlinzi |
|---|---|---|---|---|
| **ESC-50** (Piczak, 2015) | 50 balanced environmental classes, 5 s clips, 44.1 kHz | 2,000 clips | CC BY-NC 3.0 | dev/benchmark only. Its 10 animal classes (dog, rooster, pig, cow, frog, cat, hen, insects, sheep, crow) plus `rain`, `wind`, `thunderstorm`, `engine`, `siren`, `chainsaw` map onto 6 of our 14 classes and give clean background/no-negative material |
| **FSD50K** (Fonseca et al., 2021) | 200 classes from the AudioSet ontology, human-verified | 51,197 clips, 108.3 h | mixed CC0/CC-BY/CC-BY-NC per clip | main training pool for primates, rodents, birds, livestock, vehicles, speech |
| **AudioSet** (Gemmeke et al., 2017) | YouTube-derived 10 s clips, 527 classes | ~2 M clips | labels CC BY 4.0, audio per YouTube ToS | **pretraining / teacher only** - do not redistribute audio; use the ontology and strong labels |
| **Xeno-canto** (+ **BirdSet**, Rauch et al. 2024) | crowdsourced bird recordings, with location/date/species | > 10 k species | per-recording CC licences (BY / BY-NC / BY-SA) | `bird_flock`, and the bird-distractor negatives that dominate a field site |
| **iNaturalist sounds / AnimalSpeak** (Robinson et al., 2023) | > 1 M audio-caption pairs aggregated from Xeno-canto, iNaturalist and the Watkins Marine Mammal database | ~1 M+ pairs | CC BY metadata, per-clip licences | primate/insect/amphibian coverage that FSD50K lacks; also the caption text for zero-shot baselines |
| **BEANS** (Hagiwara et al., 2022) | 12 bioacoustic classification/detection tasks (birds, anurans, insects, land and marine mammals) | 12 datasets | per-dataset | external validation protocol; report generalisation, not just in-domain accuracy |
| **Macaulay Library** (Cornell) | professional wildlife recordings | very large | per-record, check terms | high-quality `monkey`/`baboon`/`elephant` call material where licensed |
| **Site recordings (own)** | continuous audio from the actual deployment housing | hours-days | yours | the non-target negatives that actually matter: local dogs, motorbikes, rain on the enclosure, people |

Two facts worth stating plainly:

* **Primate calls are the weak spot in public corpora.** ESC-50 has none, FSD50K
  has only AudioSet-style `Monkey`/`Baboon`-type tags, and neither matches
  vervet/macaque alarm calls recorded at 20 m through a plastic housing. Budget
  for a few hundred labelled calls from the target site or from a collaborating
  reserve.
* **Background-only negatives are the highest-value data you can add.** Nearly
  every field false alarm we have seen comes from something that was never in
  training. Collect them, keep 30–40 % of every batch as negatives.

## 2. Class coverage

`src/mlinzi/labels.py` defines the 14 target classes and the alias table that
maps raw dataset labels onto them. Coverage guidance:

| Mlinzi class | Primary source | Fallback |
|---|---|---|
| `monkey`, `baboon`, `ape` | Macaulay / site recordings / AnimalSpeak | FSD50K primate tags; parametric synthesis for pretraining |
| `rodent` | FSD50K `Rodents, rats, mice`, `Mouse`, `Rat` | site recordings; high-frequency synth |
| `bird_flock` | Xeno-canto/BirdSet, FSD50K `Bird`, `Crow`, `Parrot` | ESC-50 `chirping_birds`, `crow` |
| `wild_pig` | FSD50K `Pig`-family tags (proxy), site recordings | parametric synthesis (documented as synthetic) |
| `elephant` | Macaulay, elephant conservation partners | — |
| `insect_swarm` | FSD50K `Insect`, ESC-50 `insects`, `crickets` | synth narrow-band AM noise |
| `livestock`, `dog`, `human` | FSD50K + ESC-50 + site negatives | — |
| `frog` | FSD50K, ESC-50 `frog`, BEANS anuran tasks | — |
| `weather`, `engine` | ESC-50 `rain`/`wind`/`thunderstorm`/`engine`, FSD50K | site recordings (rain on the housing is its own class of noise) |

## 3. From files to a manifest

Everything trains from one CSV:

```csv
path,labels,split,dataset
ESC-50-master/audio/1-100032-A-0.wav,dog,train,esc50
xeno/venvet/VEMON1.wav,monkey,val,site
```

Folder-per-label accepts per-site and per-day sub-folders
(`monkey/siteA/2026-03-02_night1.wav`): the class is the nearest ancestor folder
that maps to the taxonomy, so nesting never renames the label. Add
`--split-by site_day` to assign whole `(site, day)` groups to splits.

```bash
# ESC-50 (unpacked distribution)
python scripts/prepare_manifest.py --mode esc50 --input data/raw/ESC-50-master \
    --out data/manifests/esc50.csv

# one folder per label
python scripts/prepare_manifest.py --mode folders --input data/raw/site_2025 \
    --out data/manifests/site.csv --dataset site --val-frac 0.15 --test-frac 0.15

# any CSV corpus (FSD50K, BEANS, your own annotation export)
python scripts/prepare_manifest.py --mode csv --csv data/raw/fsd50k/dev.csv \
    --path-col fname --label-col labels --audio-root data/raw/fsd50k \
    --out data/manifests/fsd50k.csv

# fuse (just concatenate the CSVs, then check the report)
cat data/manifests/*.csv | awk 'NR==1 || !seen[$0]++' > data/manifests/fused.csv
```

Each run writes `<out>.report.json` with clip counts per split, **per-class
counts** and the list of raw labels that did *not* map to a Mlinzi class. Read
that report before training: an unmapped label is a silently missing class.

Set `data.root` in the config to prefix relative paths, and
`frontend.sample_rate: 32000` for corpora that carry usable energy above 8 kHz
(birds, insects).

## 4. Splitting rules (do not skip this)

1. **Split by recording site and by day, never by clip.** Two 1 s crops of the
   same dawn chorus are the same sample. Clip-level splitting produces
   spectacular, meaningless mAP.
2. **Keep a site entirely unseen** for the test split if you can. The number you
   report should answer "does this work at a plot Mlinzi has never heard?".
3. FSD50K ships official train/val/eval splits - use them for the public-corpus
   number, then report the site-held-out number separately.
4. Bad/absent GPS should send a clip to `train`, not to `test`.

## 5. Licensing and ethics

* ESC-50 is **non-commercial**; if Mlinzi is sold as a product, the ESC-50 part
  of the training set must go. FSD50K mixes CC0/BY/BY-NC per clip: filter to
  CC0+BY for a commercial build (`fsd50k_licenses.csv`).
* AudioSet audio is not redistributable. Use labels + your own features, or
  train the teacher yourself from a licensed corpus.
* Xeno-canto/Macaulay recordists must be credited per recording: keep a
  `recordist` and `licence` column in the manifest and generate an attribution
  file for any released model card.
* **Playback is an intervention on wildlife.** Predator-call playback stresses
  animals, can displace breeding birds, and is illegal for protected species in
  many jurisdictions. The shipped policy caps plays per hour/night, gates on
  SNR, and disables quiet hours by default *only* because the pests are
  nocturnal - a deployment must set `quiet_hours_enabled: true` near homes and
  honour local noise rules.
* Recordings of people are personal data. Do not ship audio; ship logits. The
  on-device ring buffer should overwrite within seconds unless an event was
  confirmed (see `docs/deployment.md`).

# Data

Placeholder layout for local corpora. Nothing here is committed except this
README and (optionally) small example manifests — audio corpora are large and
carry their own licences.

```
data/
  raw/                     # unpacked corpora, as downloaded
    ESC-50-master/         #   audio/ + meta/esc50.csv
    fsd50k/                #   audio/ + dev.csv
    xc/                    #   one folder per species
    site_2025/             #   your own recordings, one folder per label
  manifests/               # generated CSVs: path,labels,split,dataset
    esc50.csv
    fused.csv
```

Build manifests with:

```bash
python scripts/prepare_manifest.py --mode esc50 --input data/raw/ESC-50-master \
    --out data/manifests/esc50.csv
python scripts/prepare_manifest.py --mode folders --input data/raw/site_2025 \
    --out data/manifests/site.csv --dataset site
```

Then check `data/manifests/<name>.report.json` — it lists per-class counts and
any raw labels that failed to map onto the Mlinzi taxonomy.

Labels must be Mlinzi class names: see `src/mlinzi/labels.py` for the 14 classes
and the alias table that maps dataset label strings onto them.

Read `docs/datasets.md` before downloading anything: it lists licences (ESC-50
is non-commercial), split rules (split by site and day, never by clip) and the
welfare constraints on playback.

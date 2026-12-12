# Dataset provenance

Per roadmap Chunk 1.1. One entry per dataset file. Never commit the raw data itself —
`data/raw/` is gitignored.

## BODMAS

- **Source:** Blue Hexagon + UIUC, requested via institutional access request.
- **Project page:** https://whyisyoung.github.io/BODMAS/
- **Repository:** https://github.com/whyisyoung/BODMAS
- **Access status:** Granted 2026-09-21. The feature/metadata files (not the raw
  binaries) are served from a Google Drive folder that turned out to be viewable by
  anyone with the link, not gated behind the institutional request; downloaded directly.
- **Licence:** Research use, per the BODMAS project page; cite the DLS'21 paper below.
- **Citation:**
  ```bibtex
  @inproceedings{bodmas,
    title = {BODMAS: An Open Dataset for Learning based Temporal Analysis of PE Malware},
    author = {Yang, Limin and Ciptadi, Arridhana and Laziuk, Ihar and Ahmadzadeh, Ali and Wang, Gang},
    booktitle = {4th Deep Learning and Security Workshop},
    year = {2021}
  }
  ```
- **Retrieval date:** 2026-09-23.
- **Files retrieved:** `bodmas.npz`, `bodmas_metadata.csv`, `bodmas_malware_category.csv`.
- **Checksums (SHA-256):**
  - `bodmas.npz`: `0a833e46c22c096920c8068d4fb54b868067777c277c0a6eecf527c98d7e5a9e`
  - `bodmas_metadata.csv`: `5f1dc793cac4a540ef9e0c40fd7897142095621790d3c6f2d6637971806f4c50`
  - `bodmas_malware_category.csv`: `617fda69347ec907a79f198add431c8bb39102781de41cc03b7cd1718cff2198`
- **Contents:** feature vectors (EMBER-format, 2381-dim, in `bodmas.npz`) + per-sample
  SHA-256 + timestamp + malware family (`bodmas_metadata.csv`, 134,435 rows: 57,293
  malware with a `family` value, 77,142 benign with `family` = NaN) + a per-sample
  `category` tag for the malware rows only (`bodmas_malware_category.csv`, 57,293 rows,
  14 categories including `ransomware`).
- **Ransomware derivation:** see `docs/family_mapping.md` — 1,148 rows (0.85% of the
  full corpus) labelled ransomware via a 21-family allow-list, not the raw `category`
  column, which is noisy at the sample level. Reproducible via
  `python -m training.data.inventory`.

## EMBER

- **Source:** Elastic, public download, no access request required.
- **Repository:** https://github.com/elastic/ember
- **Access status:** Public, no gate.
- **Licence:** MIT (`elastic/ember` repository licence). Cite the paper below per the
  project's own request.
- **Citation:**
  ```bibtex
  @ARTICLE{2018arXiv180404637A,
    author = {{Anderson}, H.~S. and {Roth}, P.},
    title = "{EMBER: An Open Dataset for Training Static PE Malware Machine Learning Models}",
    journal = {ArXiv e-prints},
    archivePrefix = "arXiv",
    eprint = {1804.04637},
    year = 2018
  }
  ```
- **Retrieval date:** 2026-09-23. First attempt dropped mid-transfer at ~1.09 GB (curl
  exit 56, connection reset); resumed with `curl -C -` and completed.
- **Download URL used:** `https://ember.elastic.co/ember_dataset_2018_2.tar.bz2`
- **Checksum:** SHA-256 `b6052eb8d350a49a8d5a5396fbe7d16cf42848b86ff969b77464434cf2997812`,
  MD5 `4548351419e305c979497e4a40463b7f` — both verified against the server's own
  `X-Goog-Hash`/`ETag` response headers at download time, and the file size
  (1,696,539,273 bytes) matches `Content-Length` exactly.
- **Contents:** `ember2018/` inside the tarball: `train_features_0.jsonl` through
  `train_features_5.jsonl` (800,000 rows total) and `test_features.jsonl` (200,000
  rows), each row a JSON record of *named*, unvectorized features (general, header,
  section, imports, exports, strings, byte histograms) for one PE file scanned in or
  before 2018 — plus a pretrained LightGBM baseline model (`ember_model_2018.txt`,
  not used by VOXA). Verified by streaming every `.jsonl` member through the archive
  and counting rows and the `label` field: train is exactly 300,000 malicious (`label:
  1`) + 300,000 benign (`label: 0`) + 200,000 unlabeled (`label: -1`, Kaggle-competition
  holdout rows with no ground truth); test is exactly 100,000 malicious + 100,000
  benign, no unlabeled rows. Total 1,000,000 rows, matching the published EMBER 2018
  spec exactly. Reproducible via `python -m training.data.inventory` (the label count
  pass takes several minutes over the ~10 GB uncompressed archive).
- **Role in VOXA:** EMBER carries no ransomware-specific label (binary malicious/benign
  only, no family). It is not used to derive the ransomware/benign target — BODMAS is
  the sole source of that label (`docs/family_mapping.md`) — but is retained as a much
  larger general malicious/benign pool for robustness and out-of-distribution testing
  once Phase 3 splitting begins, per A-6's feature-parity caveat: EMBER's raw JSONL
  fields are what grounded the semantic definitions in `docs/feature_spec.md`, since
  BODMAS itself only ships EMBER's *vectorized*, hashed output, not named fields.
- **Not extracted to disk.** The tarball is kept compressed under `data/raw/ember/`;
  members are read on demand via Python's `tarfile` module. Full extraction (~10 GB) is
  deferred to whichever Phase 3 chunk actually needs individual JSONL rows on disk.

## Ransomware label derivation

See `docs/family_mapping.md` (to be written alongside this) for the exact BODMAS
family-name allow-list used to derive the ransomware subset, per A-4 in the roadmap:
BODMAS family labels are metadata for generalisation testing, not the deployed model's
training target — the deployed model is binary (ransomware vs benign).

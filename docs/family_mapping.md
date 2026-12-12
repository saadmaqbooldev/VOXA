# Ransomware label derivation from BODMAS

Per roadmap Chunk 1.1, task 4. This is the exact, reproducible rule that turns a malware
corpus into the binary ransomware/benign label VOXA trains on (A-4). The rule is
implemented in `training/data/inventory.py::RANSOMWARE_FAMILIES` — this document is the
human-readable rationale behind that constant; the two must stay in sync.

**Scope note added in Phase 1 of the fix plan.** The same constant now governs **two**
corpora: BODMAS (by its `family` column, as described below) and EMBER 2018 (by its
`avclass` field, via `training/data/ember_ransomware.py`). Any change to the allow-list
therefore moves the EMBER training label, the BODMAS counts in this document, and the
Phase 4 temporal test at once.

## Why not just use BODMAS's `category` column

`bodmas_malware_category.csv` ships a per-sample `category` field with a `ransomware`
value among fourteen categories. Using it directly is tempting but wrong at the sample
level: the same malware **family** appears under multiple categories depending on the
individual sample's dominant AV vote. For example, in this download:

| Family | Tagged `ransomware` | Tagged `trojan` |
| --- | --- | --- |
| gandcrab | 617 | 340 |
| tescrypt | 5 | 78 |
| gandcrypt | 16 | 50 |
| filecoder | 1 | 7 |

GandCrab is unambiguously a ransomware family, yet 340 of its samples carry a `trojan`
category tag from whatever AV-vote process produced the label. Family identity is the
stable, well-documented signal; per-sample category is noisy. The rule below therefore
labels by **family name**, not by the `category` column.

## The rule

1. Join `bodmas_metadata.csv` (`sha` → `family`, all 134,435 rows: malware `family`
   populated, benign `family` is `NaN`) with `bodmas_malware_category.csv` (`sha256` →
   `category`, malware rows only) on the SHA-256 hash.
2. A row is **ransomware** if and only if its `family` (lower-cased) is in the allow-list
   below, regardless of its per-sample `category` tag.
3. A row is **benign** if `family` is `NaN`.
4. Every other malware row (family present, not in the allow-list) is **excluded from
   the deployed binary model's training/eval set** — kept in the full feature table with
   `bodmas_label = "other_malware"` for reference, but never presented to the model as
   either class. This matches A-4: BODMAS family metadata is retained, never treated as
   "all malware is ransomware".

## The allow-list

582 distinct malware families exist in this BODMAS snapshot. The following **22** are
included as ransomware, chosen because each is a publicly documented ransomware family
(WannaCry, VirLock, GandCrab, Cerber, Locky, TeslaCrypt, Petya, STOP/DJVU, Ryuk, Crysis,
Troldesh/Teerac, Xorist, Reveton, TorrentLocker, CryptoDefense, Nemty, and generic
"filecoder"-branded samples):

```
cerber, crysis, cryptodef, filecoder, gandcrab, gandcrypt, hpcerber, jigsaw, locky,
nemptycrypt, petya, reveton, ryuk, stop, teerac, tescrypt, torrentlocker, virlock,
wanna, wannacrypt, wannacry, xorist
```

### `virlock` was added after the Phase 3 evaluation, and why

`virlock` was initially left out: it is a **polymorphic file-infecting ransomware** --
it encrypts the victim's files *and* embeds a copy of itself in each one, which makes it
a hybrid of a ransomware payload and a classic PE infector rather than a pure
file-encryptor. That hybrid nature is the reason for the original hesitation, and it is
a genuine caveat rather than a formality: a model that learns `virlock` is partly
learning file-infector structure.

It was added because the Phase 3 evaluation made the cost of leaving it out concrete.
From the recorded `data/processed/ember_avclass_counts.csv`:

| family | raw EMBER rows | share of allow-list rows |
| --- | --- | --- |
| wannacry | 4,876 | 36.1% (was **47.0%** without virlock) |
| **virlock** | **3,132** | **23.2%** |
| gandcrab | 2,992 | 22.1% |
| cerber | 1,792 | 13.3% |
| gandcrypt | 474 | 3.5% |
| all others | 236 | 1.7% |
| **total** | **13,510** | |

Phase 3 Finding 6 recorded that the family-disjoint split produced an F1 of
**0.1549 +/- 0.3372** -- a standard deviation more than twice the mean -- because
`wannacry` alone was 3,370 of 5,344 deduplicated positives and whichever partition
received it decided the entire run. With `virlock` included there are **three** families
above 2,900 raw rows instead of one, so no single family can monopolise a partition.

The expected effect, to be checked against the re-run rather than assumed: the
family-disjoint and unseen-family scenarios should become far less variable across seeds.
Whether they become *better* is a separate question -- a second large family also means
the unseen-family test is held to a harder standard, since there is now more than one
large family that can be held out.

### Measured, 2026-12-09 -- the prediction held, and dedup changed the shares

The rebuild was run (`python -m training.data.ember_ransomware --stage build` then
`--stage curate`). The raw table above reproduces exactly: 13,510 raw ransomware rows.
**The variance prediction was correct.** Stage D's family-disjoint PR-AUC standard
deviation fell from **+/-0.3228 to +/-0.0973**, a 70% reduction, and the unseen-family
scenario rose from 0.4968 to 0.5349 on an unchanged 418-row holdout.

What was *not* anticipated is how unevenly deduplication falls across families. The raw
counts above are not the counts the models train on:

| family | raw EMBER rows | **curated (deduplicated)** | lost to dedup | share of curated positives |
| --- | --- | --- | --- | --- |
| wannacry | 4,876 | **3,370** | 30.9% | **39.8%** |
| **virlock** | **3,132** | **3,118** | **0.45%** | **36.8%** |
| gandcrab | 2,992 | 1,037 | 65.3% | 12.3% |
| cerber | 1,792 | 519 | 71.0% | 6.1% |
| gandcrypt | 474 | 217 | 54.2% | 2.6% |
| all others | 244 | 201 | — | 2.4% |
| **total** | **13,510** | **8,462** | 37.4% | |

`virlock` loses **14 rows out of 3,132**. That is polymorphism doing precisely what
polymorphism does: it rewrites itself on each infection, so nearly every sample is a
genuinely distinct feature vector. `cerber` and `gandcrab`, by contrast, ship thousands of
near-identical binaries that collapse into a few hundred vectors.

**This strengthens the caveat above rather than settling it.** `virlock` was weighed as
23.2% of the allow-list by raw rows; in the table the models actually see it is **36.8%**,
nearly level with `wannacry`. The hybrid nature that made it a questionable inclusion is
the same property that lets it survive deduplication and claim a third of the training
signal. Stated plainly, and carried into `docs/limitations.md`:

> Roughly **37% of the positive class is a polymorphic file infector**. A model trained on
> this table is partly learning file-infector structure, so some of the random- and
> temporal-split performance may be infector recognition rather than ransomware
> recognition. The family-disjoint and unseen-family scenarios, which hold `virlock` out
> of eligibility or out of training, are the honest measures of ransomware generalisation,
> and they remain far weaker (PR-AUC 0.19 and 0.53).

`wannacry` is still the single largest family, down from **63.1%** of curated positives to
**39.8%** -- the concentration problem is reduced, not eliminated.

## Families considered and explicitly excluded

These family names are ransomware-adjacent by naming convention or by the malware they
deliver, but are not themselves the file-encrypting payload, or are too ambiguous to
include without more evidence than a family name gives:

| Family | Rows | Why excluded |
| --- | --- | --- |
| `blocker` | 285 | Generic screen-locker/blocker detection name spanning informationstealer/trojan/worm/ransomware categories inconsistently; too generic to trust as a single ransomware family. |
| `cryptominer` | 64 | Cryptojacking (coin mining), not file-encrypting ransomware — has its own distinct BODMAS category. |
| `cryptinject`, `cryptran`, `crypterx`, `filecrypter` | 1–116 | "Crypt-" naming here refers to a crypter/packer tool used to obfuscate a payload, not to file encryption for ransom. |
| `trickbotcrypt` | 1 | A Trickbot loader/crypter module. Trickbot is known to deliver Ryuk ransomware as a follow-on payload, but this family label is the loader, not the ransomware itself. |
| `filecoderkrypt` | 8 | Sounds ransomware-adjacent but 8/8 samples are tagged `trojan`, not `ransomware`, and the name is not a documented standalone family; excluded pending closer manual review. |
| `ransomx` | 1 | Single sample, `trojan` category, not a documented family name found in public threat-intel sources; excluded pending review rather than guessed in. |

## Resulting counts (this BODMAS download, retrieved 2026-09-23)

| Class | Rows |
| --- | --- |
| Benign | 77,142 |
| Ransomware (allow-list) | 1,148 |
| Other malware (excluded from binary training) | 56,145 |
| **Total BODMAS rows** | **134,435** |

For scale: EMBER (`docs/datasets.md`) contributes a further 1,000,000 rows, all binary
malicious/benign with no family or ransomware label — usable as a large supplementary
pool once Phase 3 splitting begins, never as a source of the ransomware label itself.

Ransomware is 1.49% of the full corpus and 2.00% of the malware-only pool — a severe
class imbalance that Chunk 3.2's `scale_pos_weight` / class-weighting decision must
account for, and that the split strategy (Chunk 3.1) must stratify on directly rather
than relying on the natural malware/benign ratio.

## Review status

This allow-list is the developers' working rule, cross-checked against public
threat-intelligence naming for each included family. It has not had a second security
reviewer pass beyond the two developers. Recommended before Phase 3 training begins:
a supervisor or TA spot-check of the allow-list and the six excluded/ambiguous rows in
the table above, particularly `filecoderkrypt` and `ransomx`, which read as
ransomware-shaped names but lack corroborating evidence.

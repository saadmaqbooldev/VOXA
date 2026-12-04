# Ransomware label derivation from BODMAS

Per roadmap Chunk 1.1, task 4. This is the exact, reproducible rule that turns BODMAS's
malware corpus into the binary ransomware/benign label VOXA trains on (A-4). The rule is
implemented in `training/data/inventory.py::RANSOMWARE_FAMILIES` — this document is the
human-readable rationale behind that constant; the two must stay in sync.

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

582 distinct malware families exist in this BODMAS snapshot. The following 21 were
included as ransomware, chosen because each is a publicly documented ransomware family
(WannaCry, GandCrab, Cerber, Locky, TeslaCrypt, Petya, STOP/DJVU, Ryuk, Crysis,
Troldesh/Teerac, Xorist, Reveton, TorrentLocker, CryptoDefense, Nemty, and generic
"filecoder"-branded samples):

```
cerber, crysis, cryptodef, filecoder, gandcrab, gandcrypt, hpcerber, jigsaw, locky,
nemptycrypt, petya, reveton, ryuk, stop, teerac, tescrypt, torrentlocker, wanna,
wannacrypt, wannacry, xorist
```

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

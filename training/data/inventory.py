"""Dataset inventory and ransomware-label derivation. Roadmap Chunk 1.1.

Reads the raw BODMAS and EMBER files under data/raw/, joins BODMAS metadata with its
malware-category labels, applies the ransomware family allow-list documented in
docs/family_mapping.md, and writes a summary JSON plus a printable class-balance table.

Run: python -m training.data.inventory
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BODMAS_DIR = REPO_ROOT / "data" / "raw" / "bodmas"
EMBER_DIR = REPO_ROOT / "data" / "raw" / "ember"
OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "inventory_summary.json"

# Kept in sync with docs/family_mapping.md -- see that file for the rationale behind
# each inclusion and for the families that were considered and excluded.
RANSOMWARE_FAMILIES = {
    "cerber",
    "crysis",
    "cryptodef",
    "filecoder",
    "gandcrab",
    "gandcrypt",
    "hpcerber",
    "jigsaw",
    "locky",
    "nemptycrypt",
    "petya",
    "reveton",
    "ryuk",
    "stop",
    "teerac",
    "tescrypt",
    "torrentlocker",
    "virlock",
    "wanna",
    "wannacrypt",
    "wannacry",
    "xorist",
}


def load_bodmas() -> pd.DataFrame:
    metadata = pd.read_csv(BODMAS_DIR / "bodmas_metadata.csv").rename(columns={"sha": "sha256"})
    category = pd.read_csv(BODMAS_DIR / "bodmas_malware_category.csv")
    merged = metadata.merge(category, on="sha256", how="left")

    merged["bodmas_label"] = "benign"
    is_malware = merged["family"].notna()
    merged.loc[is_malware, "bodmas_label"] = "other_malware"
    is_ransomware = merged["family"].isin(RANSOMWARE_FAMILIES)
    merged.loc[is_ransomware, "bodmas_label"] = "ransomware"
    return merged


def bodmas_feature_shape() -> tuple[int, int] | None:
    npz_path = BODMAS_DIR / "bodmas.npz"
    if not npz_path.exists():
        return None
    with np.load(npz_path) as data:
        key = "X" if "X" in data else list(data.keys())[0]
        return tuple(data[key].shape)


def ember_inventory(count_labels: bool = False) -> dict:
    """Inventory the EMBER tarball. `count_labels=True` streams every .jsonl member
    through the bz2 decoder to count rows and the `label` field (0 benign, 1 malicious,
    -1 unlabeled) -- correct but slow (multiple minutes over the ~10 GB uncompressed
    archive), so it defaults to off and member listing only.
    """
    tar_path = EMBER_DIR / "ember_dataset_2018_2.tar.bz2"
    if not tar_path.exists():
        return {"status": "not downloaded", "members": None}
    try:
        with tarfile.open(tar_path, "r:bz2") as tf:
            members = {m.name: m.size for m in tf.getmembers() if m.isfile()}
            if not count_labels:
                return {
                    "status": "downloaded, not extracted",
                    "member_count": len(members),
                    "members": members,
                }

            row_counts: dict[str, int] = {}
            label_counts: dict[str, dict[str, int]] = {}
            for name in members:
                if not name.endswith(".jsonl"):
                    continue
                f = tf.extractfile(name)
                assert f is not None
                n = 0
                labels: dict[str, int] = {}
                for line in f:
                    n += 1
                    label = json.loads(line).get("label")
                    labels[str(label)] = labels.get(str(label), 0) + 1
                row_counts[name] = n
                label_counts[name] = labels
    except (EOFError, tarfile.TarError):
        return {"status": "download in progress or corrupt archive", "members": None}

    return {
        "status": "downloaded, not extracted",
        "member_count": len(members),
        "members": members,
        "row_counts": row_counts,
        "label_counts": label_counts,
        "total_rows": sum(row_counts.values()),
    }


def main(count_ember_labels: bool = True) -> None:
    bodmas = load_bodmas()
    class_counts = bodmas["bodmas_label"].value_counts().to_dict()
    ransomware_families_present = sorted(
        bodmas.loc[bodmas["bodmas_label"] == "ransomware", "family"].unique().tolist()
    )
    feature_shape = bodmas_feature_shape()

    summary = {
        "bodmas": {
            "total_rows": int(len(bodmas)),
            "class_counts": {k: int(v) for k, v in class_counts.items()},
            "distinct_malware_families": int(bodmas["family"].nunique()),
            "ransomware_families_matched": ransomware_families_present,
            "feature_vector_shape": feature_shape,
            "imbalance_ratio_ransomware_to_benign": (
                round(class_counts.get("benign", 0) / class_counts["ransomware"], 2)
                if class_counts.get("ransomware")
                else None
            ),
        },
        "ember": ember_inventory(count_labels=count_ember_labels),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"BODMAS total rows: {summary['bodmas']['total_rows']}")
    print(f"BODMAS class counts: {summary['bodmas']['class_counts']}")
    print(f"BODMAS distinct malware families: {summary['bodmas']['distinct_malware_families']}")
    print(f"BODMAS feature vector shape: {summary['bodmas']['feature_vector_shape']}")
    ember = summary["ember"]
    print(f"EMBER status: {ember.get('status')}")
    print(f"EMBER total rows: {ember.get('total_rows')}")
    print(f"\nWrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

"""Curated crypto/filesystem API keyword list backing feature #20,
`suspicious_api_import_count`. Roadmap Chunk 2.1, task 4.

A match is a case-insensitive substring match against the imported function name.
Kept deliberately small and high-precision: broad keywords like "file" alone would
flag nearly every Windows binary and destroy the feature's signal. Grouped by
rationale so the list can be audited and extended without guessing intent later.

This module is the single source of truth. `training/data/ember_feature_proxy.py` and
`training/data/parity_audit.py` import `is_suspicious` from here. They used to carry
their own 11-entry mirrors "kept in sync manually", which they never were -- that skew
meant the models were trained on a differently-computed `suspicious_api_import_count`
than the one served at scan time. Do not reintroduce a copy.
"""

from __future__ import annotations

# Cryptographic primitives -- ransomware's defining behaviour is encrypting files,
# so calls into CryptoAPI/CNG or common third-party crypto entry points are the
# single highest-precision signal in this list.
CRYPTO_KEYWORDS = (
    "cryptencrypt",
    "cryptdecrypt",
    "cryptacquirecontext",
    "cryptgenkey",
    "cryptimportkey",
    "cryptexportkey",
    # Added after the bundle_v2 positive-control work: `CryptDeriveKey` turns a password
    # into a symmetric key, which is the step between a ransom note's "your key" and the
    # encryption itself, and is arguably higher precision for ransomware than
    # `CryptImportKey`. `CryptDestroyKey` is the matching teardown. Both were absent.
    "cryptderivekey",
    "cryptdestroykey",
    "cryptcreatehash",
    "crypthashdata",
    "bcryptencrypt",
    "bcryptdecrypt",
    "bcryptgenrandom",
    "ncryptencrypt",
    "ncryptdecrypt",
)

# Filesystem enumeration and mass file operations -- ransomware must walk the
# filesystem and rewrite/delete/rename files at scale before it can demand payment.
FILESYSTEM_KEYWORDS = (
    "findfirstfile",
    "findnextfile",
    "createfile",
    "writefile",
    "deletefile",
    "movefile",
    "movefileex",
    "removedirectory",
    "setfileattributes",
    "copyfile",
)

# Shadow-copy and recovery-sabotage -- a strong, ransomware-specific signal:
# legitimate software essentially never touches the Volume Shadow Copy service or
# the boot configuration, but deleting shadow copies to block recovery is a
# near-universal ransomware behaviour, usually via shelling out to vssadmin/bcdedit
# rather than calling these APIs directly -- included for the minority that do.
RECOVERY_SABOTAGE_KEYWORDS = (
    "srsetrestorepoint",
    "srremoverestorepoint",
    "backupread",
    "backupwrite",
)

# Process/registry persistence -- not ransomware-exclusive, but common in the
# packer/loader stage that precedes the encryption payload.
PERSISTENCE_KEYWORDS = (
    "regsetvalue",
    "regcreatekey",
    "regdeletekey",
    "shellexecute",
    "createprocess",
    "winexec",
)

SUSPICIOUS_API_KEYWORDS: tuple[str, ...] = (
    CRYPTO_KEYWORDS + FILESYSTEM_KEYWORDS + RECOVERY_SABOTAGE_KEYWORDS + PERSISTENCE_KEYWORDS
)


def is_suspicious(function_name: str) -> bool:
    """Case-insensitive substring match of an imported function name against the
    curated keyword list above."""
    name = function_name.lower()
    return any(keyword in name for keyword in SUSPICIOUS_API_KEYWORDS)

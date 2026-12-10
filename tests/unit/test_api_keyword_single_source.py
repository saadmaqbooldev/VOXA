"""The keyword list for `suspicious_api_import_count` must have exactly one definition.

Three copies existed before this test: the production list in
`voxa/core/features/api_groups.py` (35 keywords) and two "kept in sync manually"
mirrors in `training/` (11 keywords each). They were never in sync, so every model
VOXA has ever trained learned this feature under a different rule than the one that
computes it at scan time -- a train/serve skew hiding inside a frozen feature.

These tests fail if a copy comes back.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from voxa.core.features.api_groups import SUSPICIOUS_API_KEYWORDS, is_suspicious

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_MODULES = (
    REPO_ROOT / "training" / "data" / "ember_feature_proxy.py",
    REPO_ROOT / "training" / "data" / "parity_audit.py",
)


@pytest.mark.parametrize("path", TRAINING_MODULES, ids=lambda p: p.name)
def test_no_training_module_defines_its_own_keyword_list(path: Path):
    """Parsed, not grepped: a comment mentioning the name must not fail the test, and
    an assignment must not pass it because it was spelled differently."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assigned = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "SUSPICIOUS_API_KEYWORDS" not in assigned, (
        f"{path.name} defines its own copy again; import `is_suspicious` from "
        "voxa.core.features.api_groups instead"
    )


@pytest.mark.parametrize("path", TRAINING_MODULES, ids=lambda p: p.name)
def test_each_training_module_imports_the_production_predicate(path: Path):
    source = path.read_text(encoding="utf-8")
    assert "from voxa.core.features.api_groups import is_suspicious" in source
    assert "is_suspicious(" in source, "imported but never used"


def test_training_and_production_agree_on_every_keyword():
    """The property the mirrors were supposed to have. Now it holds by construction,
    which is the point -- but asserting it keeps the import from being swapped for a
    locally-defined predicate with the same name."""
    from training.data.ember_feature_proxy import is_suspicious as proxy_predicate
    from training.data.parity_audit import is_suspicious as audit_predicate

    assert proxy_predicate is is_suspicious
    assert audit_predicate is is_suspicious


# ---------------------------------------------------------- what the skew actually was


def test_the_old_broad_crypt_substring_over_matched_benign_crypto():
    """Why the old mirror was not merely smaller but *wrong in both directions*.

    `"crypt"` as a substring matched any `Crypt*` name, including the data-protection
    and certificate helpers that ordinary signed Windows software calls constantly. So
    the training-side count was inflated on benign rows, not just deflated on malicious
    ones -- which is worse than a missing feature, because it adds label-correlated
    noise.
    """
    benign_crypto_names = (
        "CryptProtectData",
        "CryptUnprotectData",
        "CryptStringToBinaryA",
        "CryptQueryObject",
    )
    for name in benign_crypto_names:
        assert "crypt" in name.lower(), "the old mirror would have counted this"
        assert not is_suspicious(name), f"{name} must not count as ransomware behaviour"


def test_the_old_mirror_missed_the_recovery_sabotage_group_entirely():
    """The most ransomware-specific group in the list, and the mirror had none of it."""
    for name in ("SRSetRestorePoint", "SRRemoveRestorePoint", "BackupRead", "BackupWrite"):
        assert is_suspicious(name)
        assert not any(
            kw in name.lower() for kw in ("crypt", "file", "directory", "shellexecute", "reg")
        ), "this name is reachable only via the group the mirror omitted"


def test_the_specific_crypto_names_are_still_covered():
    for name in ("CryptEncrypt", "BCryptGenRandom", "CryptDeriveKey", "NCryptDecrypt"):
        assert is_suspicious(name)


def test_the_list_is_deduplicated_and_lowercase():
    assert len(set(SUSPICIOUS_API_KEYWORDS)) == len(SUSPICIOUS_API_KEYWORDS)
    assert all(kw == kw.lower() for kw in SUSPICIOUS_API_KEYWORDS)
    assert len(SUSPICIOUS_API_KEYWORDS) == 35

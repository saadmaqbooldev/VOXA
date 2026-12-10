"""The web UI must not state a number it did not fetch, and must not reach the network.

Two hard rules were set for the interface rebuild, and both are the kind that a reviewer
cannot enforce by reading the page once:

1. **No metric, threshold, bundle version or feature name is written into the static
   assets.** Everything is rendered from `/api/version` and the scan payload. A hardcoded
   interface starts lying the moment a new bundle is exported, and this project has
   exported three bundles in a week. The failure mode is silent: the page keeps showing
   `bundle_v2`'s accuracy next to `bundle_v3`'s verdicts and nothing errors.
2. **No external references.** VOXA is offline and air-gapped-capable (FR-7). A CDN
   stylesheet or a webfont would break that guarantee for a cosmetic gain, and it would
   break it quietly — the page still renders, just slightly wrong, on a machine with no
   route to the internet.

These tests read the shipped asset and fail on either. They are deliberately written
against the real file rather than a fixture: the thing being protected is what gets
served, not a copy of it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from voxa.config import settings
from voxa.core.features.spec import FEATURE_NAMES

STATIC_DIR = Path(__file__).resolve().parents[2] / "voxa" / "ui" / "web" / "static"
INDEX = STATIC_DIR / "index.html"


@pytest.fixture(scope="module")
def page() -> str:
    assert INDEX.exists(), f"{INDEX} is missing; the web UI ships a single static file"
    return INDEX.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = Path(settings.models_dir) / settings.bundle_manifest
    if not path.exists():  # pragma: no cover - only when no bundle is exported
        pytest.skip(f"no bundle manifest at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# -- rule 1: no metric from the manifest may appear in the page -----------------


def _numeric_literals(source: str) -> set[str]:
    """Every number written in the file, as text.

    Matched as text rather than parsed as floats so that `0.9888` and `0.98880` are not
    quietly treated as the same token. CSS percentages and pixel sizes land in here too,
    which is why the comparison below is against *manifest values*, not against a
    blanket ban on digits.
    """
    return set(re.findall(r"\d+\.\d+", source))


def test_no_manifest_metric_is_hardcoded_in_the_page(page, manifest):
    """The one that matters. If `pr_auc` or the threshold is typed into the page, a new
    bundle silently invalidates it."""
    evaluation = manifest.get("evaluation") or {}
    literals = _numeric_literals(page)

    offenders = []
    for name, value in evaluation.items():
        if not isinstance(value, float):
            continue
        # Any rendering a developer would plausibly paste in.
        for dp in (2, 3, 4, 5, 6):
            rendered = f"{value:.{dp}f}"
            if rendered in literals and float(rendered) != 0.0:
                offenders.append(f"{name}={rendered}")
    assert not offenders, (
        "the page hardcodes manifest metrics, which will be wrong after the next "
        f"export: {sorted(set(offenders))}"
    )


def test_the_bundle_version_is_not_written_into_the_page(page, manifest):
    version = manifest.get("bundle_version")
    assert version, "manifest has no bundle_version"
    assert (
        version not in page
    ), f"{version!r} is hardcoded in the page; it must come from /api/version"
    assert "bundle_v" not in page.replace(
        "bundle_v3.json", ""
    ), "a bundle version literal appears in the page"


def test_the_training_data_tag_is_not_written_into_the_page(page, manifest):
    tag = manifest.get("training_data_tag")
    if tag:
        assert tag not in page, "the training-data tag is hardcoded in the page"


def test_no_feature_name_is_hardcoded_in_the_page(page):
    """The feature list is frozen by ADR A-1 but the page must still render it from
    `/api/version`: a page that lists them itself would need editing to stay correct,
    and the whole point of the frozen contract is that it has one definition."""
    # Matched on identifier boundaries, not as a bare substring. `characteristics` is
    # both a frozen feature *and* a fragment of `suspicious_characteristics`, which is a
    # ScanResult field the page is required to read. A substring match cannot tell the
    # two apart and would force the page to stop reading a field it legitimately needs.
    present = [
        name
        for name in FEATURE_NAMES
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", page)
    ]
    assert not present, f"feature names hardcoded in the page: {present}"


def test_the_threshold_is_not_written_into_the_page(page, manifest):
    threshold = (manifest.get("evaluation") or {}).get("threshold")
    if threshold is None:
        pytest.skip("no threshold in the manifest")
    # `0.5` is too common a number to ban outright (opacities, half-widths), so the
    # check is that the page never writes it in a context that reads as a threshold.
    for pattern in (
        rf"threshold\s*[:=]\s*{threshold}",
        rf"threshold\s*=\s*{threshold}",
        rf'"threshold"\s*:\s*{threshold}',
    ):
        assert not re.search(
            pattern, page, re.IGNORECASE
        ), f"the decision threshold is hardcoded in the page ({pattern})"


# -- rule 2: the page must not reach the network --------------------------------


def test_the_page_has_no_external_references(page):
    """Any absolute URL would break the offline guarantee FR-7 makes."""
    urls = re.findall(r"""["'(]\s*(https?:)?//[^"')\s]+""", page)
    assert not urls, f"external references found: {urls}"


def test_the_page_does_not_import_or_link_anything_remote(page):
    for needle in ("cdn.", "googleapis", "unpkg", "jsdelivr", "@import url("):
        assert needle not in page.lower(), f"remote asset reference: {needle!r}"


def test_the_static_directory_ships_only_the_single_page(page):
    """A second asset is not forbidden, but it must be local and accounted for: an
    unnoticed `.js` fetched from elsewhere is exactly what rule 2 exists to stop."""
    files = sorted(p.name for p in STATIC_DIR.iterdir() if p.is_file())
    assert files == [
        "index.html"
    ], f"unexpected static assets {files}; add them to this test deliberately"


# -- the page must actually render from the API ---------------------------------


def test_the_page_reads_the_endpoints_it_renders_from(page):
    """A page that passes every ban above by simply not showing anything would be
    useless. These are the sources it is required to use instead."""
    for endpoint in ("/api/version", "/api/scan", "/api/history"):
        assert endpoint in page, f"the page never calls {endpoint}"


def test_the_page_renders_the_model_card_fields_from_the_payload(page):
    """Named fields, not values: the page is allowed to know the *shape* of the
    response, which is a contract, and forbidden to know the numbers, which are not."""
    for field in ("training_data_tag", "label_definition", "caveat", "not_trained_on"):
        assert field in page, f"the model card never reads {field}"

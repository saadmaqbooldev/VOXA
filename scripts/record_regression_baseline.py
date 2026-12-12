"""Record the regression suite's expected verdicts. Roadmap Chunk 8.2 task 3.

The roadmap calls a regression suite "the single most valuable test type for an
ML-backed tool", and the reason is that an ML pipeline has no compiler to tell
you the behaviour changed: swap a model artifact, refit a preprocessor, or
reorder the feature vector, and everything still runs and returns plausible
numbers. Only a recorded expectation catches it.

This script produces `tests/regression/expected_verdicts.json` by running the
**real** bundle over the committed fixtures. It is not run in CI -- CI *checks*
the file. Re-running it is a deliberate act that should accompany a deliberate
model change, and the diff it produces is the thing a reviewer should look at.

Usage:
    python -m scripts.record_regression_baseline          # refuse to clobber
    python -m scripts.record_regression_baseline --force  # overwrite

The probabilities are recorded to full precision but compared with a tolerance
(see tests/regression/test_verdict_regression.py). Verdicts are compared
exactly, because a flipped verdict is never acceptable drift.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.regression.probe_vectors import PROBE_VECTORS  # noqa: E402
from voxa.core.features.spec import FEATURE_SPEC_VERSION  # noqa: E402
from voxa.services.scan_service import ScanService  # noqa: E402

FIXTURE_DIRS = ("tests/fixtures/pe", "tests/fixtures/malformed")
BASELINE_PATH = REPO_ROOT / "tests" / "regression" / "expected_verdicts.json"


def fixture_paths() -> list[Path]:
    paths: list[Path] = []
    for directory in FIXTURE_DIRS:
        paths.extend(sorted((REPO_ROOT / directory).glob("*")))
    return [p for p in paths if p.is_file()]


def record() -> dict:
    # No repository: recording a baseline must not pollute anybody's scan
    # history with twenty rows.
    service = ScanService(repository=None)
    entries = []
    for path in fixture_paths():
        result = service.scan(path)
        entries.append(
            {
                "fixture": path.relative_to(REPO_ROOT).as_posix(),
                "sha256": result.sha256,
                "verdict": result.verdict,
                "ensemble_confidence": result.ensemble_confidence,
                "xgb_probability": result.xgb_probability,
                "tabnet_probability": result.tabnet_probability,
                "models_agreed": result.models_agreed,
                "error_message": result.error_message,
                "top_feature": (
                    result.explanations[0].feature_name if result.explanations else None
                ),
                "suspicious_characteristic_count": len(result.suspicious_characteristics),
            }
        )

    # The second, higher-resolution layer: diverse synthetic vectors straight
    # through the engine. See tests/regression/probe_vectors.py for why the
    # file-level layer alone is not enough.
    engine = service._engine
    probes = []
    for name, values in PROBE_VECTORS:
        prediction = engine.predict(values)
        probes.append(
            {
                "probe": name,
                "verdict": prediction.verdict,
                "ensemble_probability": prediction.ensemble_probability,
                "xgboost_raw": prediction.xgboost_raw,
                "tabnet_raw": prediction.tabnet_raw,
                "xgboost_calibrated": prediction.xgboost_calibrated,
                "tabnet_calibrated": prediction.tabnet_calibrated,
                "models_agreed": prediction.models_agreed,
            }
        )

    return {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "model_version": engine.model_version,
        "threshold": engine.bundle.ensemble.threshold,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "note": (
            "Recorded by scripts/record_regression_baseline.py against the real model "
            "bundle. Re-record only alongside a deliberate model or feature change, and "
            "review the diff: a changed verdict here means the tool's behaviour changed."
        ),
        "fixtures": entries,
        "probes": probes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing baseline file.")
    args = parser.parse_args()

    if BASELINE_PATH.exists() and not args.force:
        print(
            f"{BASELINE_PATH.relative_to(REPO_ROOT)} already exists. Re-recording it "
            "discards the expectations CI is checking against, so pass --force if that "
            "is genuinely what you mean to do.",
            file=sys.stderr,
        )
        return 1

    baseline = record()
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")

    verdicts: dict[str, int] = {}
    for entry in baseline["fixtures"]:
        verdicts[entry["verdict"]] = verdicts.get(entry["verdict"], 0) + 1
    probe_verdicts: dict[str, int] = {}
    for probe in baseline["probes"]:
        probe_verdicts[probe["verdict"]] = probe_verdicts.get(probe["verdict"], 0) + 1
    print(
        f"Recorded {len(baseline['fixtures'])} fixtures {verdicts} and "
        f"{len(baseline['probes'])} probes {probe_verdicts} to {BASELINE_PATH.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

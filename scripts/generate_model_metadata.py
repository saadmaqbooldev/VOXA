"""Write a JSON metadata sidecar beside every shipped model artifact.
Roadmap Chunk 9.2 task 1.

The objective the chunk states is "know exactly which model produced any given
result". A `ScanResult` records `model_version` (Chunk 6.1), so a stored scan
already names its bundle -- but a bundle name is only useful if something,
somewhere, says what that bundle *was*. These sidecars are that something: for
each artifact, its checksum, the feature-spec version it was built against, the
commit and working-tree state it came from, and the metrics MLflow recorded for
the run that trained it.

Run after exporting a bundle:

    python -m scripts.generate_model_metadata

Honesty note built into the output: this repository's artifacts were produced
from a **dirty working tree**, because the project's standing instruction is
that nothing is pushed without being asked, so development has run far ahead of
the last commit. Recording only `git rev-parse HEAD` would be a lie of omission
-- the named commit does not contain the code that produced the artifact. Each
sidecar therefore records the commit, whether the tree was dirty, and how many
files differed, so a reader can judge what the commit is worth.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voxa.core.features.spec import FEATURE_COUNT, FEATURE_SPEC_VERSION  # noqa: E402

MODELS_DIR = REPO_ROOT / "models"
MLFLOW_DB = REPO_ROOT / "mlruns" / "mlflow.db"
SIDECAR_SUFFIX = ".meta.json"

# Which MLflow run trained which artifact, keyed by filename so an artifact with
# no mapping is reported rather than silently skipped.
ARTIFACT_RUNS: dict[str, tuple[str, str]] = {
    "xgboost_v1.json": ("voxa-xgboost", "xgboost_tuned"),
    "tabnet_v1.zip": ("voxa-tabnet", "tabnet_tuned"),
}

# What each artifact is, in one line, for a reader who has only the sidecar.
ARTIFACT_ROLES: dict[str, str] = {
    "xgboost_v1.json": "Tuned XGBoost classifier, native JSON with embedded feature names.",
    "tabnet_v1.zip": "Tuned TabNet classifier (pytorch-tabnet archive).",
    "preprocessor_inference_v1.joblib": (
        "Median imputer + log1p + StandardScaler fitted on the 7,000-row EMBER-proxy "
        "training split. This is the preprocessor the shipped models were trained with."
    ),
    "preprocessor_v1.joblib": (
        "Chunk 3.2 demonstration fit on 209 System32 binaries. NOT the shipped "
        "preprocessor; kept for provenance only. Using it with these models produces "
        "systematically wrong inputs, and the registry rejects it."
    ),
    "calibrators_v1.joblib": (
        "Isotonic calibrators for both models, fitted on the validation split."
    ),
    "ensemble_v1.json": "Ensemble strategy, weight and operating threshold.",
    "shap_global_v1.joblib": "Global mean-abs-SHAP importances and the population median vector.",
    "bundle_v1.json": "Manifest naming every artifact and the preprocessor fit population.",
}

MISSING_FEATURES = (
    "address_of_entry_point",
    "image_base",
    "size_of_initialized_data",
    "size_of_uninitialized_data",
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv, reading our own repo
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return completed.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return ""


def git_state() -> dict:
    """The commit, plus how far the working tree has drifted from it."""
    status = _git("status", "--porcelain")
    dirty = [line for line in status.splitlines() if line.strip()]
    return {
        "commit": _git("rev-parse", "HEAD") or "unknown",
        "commit_short": _git("rev-parse", "--short", "HEAD") or "unknown",
        "committed_at": _git("log", "-1", "--format=%cI") or "unknown",
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "working_tree_dirty": bool(dirty),
        "uncommitted_file_count": len(dirty),
        "caveat": (
            "The working tree was dirty, so this commit does NOT contain the code that "
            "produced the artifact. Reproducing it exactly needs the uncommitted changes too."
            if dirty
            else "Clean working tree: this commit contains the code that produced the artifact."
        ),
    }


def dataset_provenance() -> dict:
    """The input side of provenance. Checksums stay in docs/datasets.md, the
    tracker Chunk 1.1 established, so there is one source of truth for them."""
    return {
        "source": "BODMAS metadata for splits; EMBER 2018 raw JSONL for features and labels",
        "checksums_recorded_in": "docs/datasets.md",
        "feature_table_builder": "training/data/ember_feature_proxy.py",
        "unreconstructable_features": list(MISSING_FEATURES),
        "label_caveat": (
            "Trained on EMBER's malicious/benign label, NOT a ransomware label. BODMAS "
            "carries the ransomware label but shipped only pre-vectorized hashed features "
            "and its raw binaries were never obtained. See docs/limitations.md section 1."
        ),
    }


def mlflow_run(experiment: str, run_name: str) -> dict | None:
    """Metrics and parameters for one run, read straight from MLflow's own SQLite
    store. The `mlflow` package currently fails to import in this environment, and
    reading the database is both sufficient and independent of that breakage."""
    if not MLFLOW_DB.exists():
        return None
    connection = sqlite3.connect(MLFLOW_DB)
    try:
        row = connection.execute(
            "SELECT r.run_uuid, r.start_time, r.end_time FROM runs r "
            "JOIN experiments e ON e.experiment_id = r.experiment_id "
            "WHERE e.name = ? AND r.name = ? AND r.status = 'FINISHED' "
            "ORDER BY r.start_time DESC LIMIT 1",
            (experiment, run_name),
        ).fetchone()
        if row is None:
            return None
        run_uuid, start_ms, end_ms = row
        metrics = dict(
            connection.execute(
                "SELECT key, value FROM metrics WHERE run_uuid = ? ORDER BY key", (run_uuid,)
            )
        )
        params = dict(
            connection.execute(
                "SELECT key, value FROM params WHERE run_uuid = ? ORDER BY key", (run_uuid,)
            )
        )
        return {
            "experiment": experiment,
            "run_name": run_name,
            "run_id": run_uuid,
            "started_at": (
                datetime.fromtimestamp(start_ms / 1000, UTC).isoformat(timespec="seconds")
                if start_ms
                else None
            ),
            "duration_seconds": (
                round((end_ms - start_ms) / 1000, 1) if start_ms and end_ms else None
            ),
            "metrics": {key: round(value, 6) for key, value in metrics.items()},
            "hyperparameters": params,
        }
    finally:
        connection.close()


def constant_feature_record() -> dict:
    """What the *fitted* preprocessor found constant, read off the shipped artifact.

    Distinct from `dataset_provenance()["unreconstructable_features"]`, which records
    what `training/data/ember_feature_proxy.py` could not rebuild from EMBER's raw
    JSONL. That is a statement about the data source; this is a statement about the
    artifact actually shipped, and the two can disagree -- a feature could be
    reconstructable and still land constant, or be unreconstructable on one corpus and
    vary on another. Only this one determines which columns the models genuinely
    ignored, and which ones `Preprocessor._neutralise_degenerate` therefore replaces at
    inference (ADR 0004).

    Recorded here because ADR 0004's mechanism was otherwise invisible outside
    `voxa/core/preprocess.py`: a stored `ScanResult` names its `model_version`, so this
    sidecar is what lets a reader recover, for that version, which of the 23 features
    contributed nothing to the verdict.
    """
    preprocessor_path = MODELS_DIR / "preprocessor_inference_v1.joblib"
    if not preprocessor_path.exists():
        return {
            "status": "preprocessor artifact not found",
            "path": str(preprocessor_path),
            "constant_at_fit_time": None,
        }
    try:
        from voxa.core.preprocess import Preprocessor

        preprocessor = Preprocessor.load(preprocessor_path)
        names = list(preprocessor.degenerate_features())
        scaler = getattr(preprocessor, "_scaler", None)
        constants = {}
        if scaler is not None and hasattr(scaler, "mean_"):
            from voxa.core.features.spec import FEATURE_NAMES

            constants = {name: float(scaler.mean_[FEATURE_NAMES.index(name)]) for name in names}
        return {
            "status": "read from the fitted artifact",
            "path": str(preprocessor_path),
            "constant_at_fit_time": names,
            "training_constants": constants,
            "neutralised_at_inference": bool(names),
            "mechanism": (
                "voxa/core/preprocess.py::Preprocessor._neutralise_degenerate replaces "
                "each of these with the value training saw, before either model sees "
                "the row. See docs/adr/0004-constant-feature-neutralisation.md."
            ),
        }
    except Exception as exc:  # noqa: BLE001 - a sidecar must not fail the export
        return {
            "status": f"could not read preprocessor: {type(exc).__name__}: {exc}",
            "path": str(preprocessor_path),
            "constant_at_fit_time": None,
        }


def build_metadata(path: Path, git: dict) -> dict:
    name = path.name
    mapping = ARTIFACT_RUNS.get(name)
    stat = path.stat()
    return {
        "artifact": name,
        "role": ARTIFACT_ROLES.get(name, "No role recorded for this artifact."),
        "sha256": sha256_of(path),
        "size_bytes": stat.st_size,
        "modified_at": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(timespec="seconds"),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_count": FEATURE_COUNT,
        "bundle_version": "bundle_v1",
        "git": git,
        "dataset": dataset_provenance(),
        "constant_features": constant_feature_record(),
        "training_run": mlflow_run(*mapping) if mapping else None,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "generated_by": "scripts/generate_model_metadata.py (roadmap Chunk 9.2 task 1)",
    }


def main() -> int:
    if not MODELS_DIR.exists():
        print(f"No models directory at {MODELS_DIR}.", file=sys.stderr)
        return 1

    git = git_state()
    artifacts = sorted(
        p for p in MODELS_DIR.iterdir() if p.is_file() and not p.name.endswith(SIDECAR_SUFFIX)
    )
    if not artifacts:
        print("No artifacts to describe.", file=sys.stderr)
        return 1

    for path in artifacts:
        metadata = build_metadata(path, git)
        sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
        sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        run = metadata["training_run"]
        marker = f"MLflow run {run['run_id'][:8]}" if run else "no MLflow run mapped"
        print(f"  {path.name:<34} {metadata['sha256'][:12]}...  {marker}")

    if git["working_tree_dirty"]:
        print(
            f"\nNote: working tree is dirty ({git['uncommitted_file_count']} files), and every "
            f"sidecar records it. Commit {git['commit_short']} alone does not reproduce "
            "these artifacts."
        )
    print(f"\nWrote {len(artifacts)} sidecar(s) to {MODELS_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

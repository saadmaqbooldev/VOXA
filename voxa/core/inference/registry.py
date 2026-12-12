"""`ModelRegistry` -- resolves a versioned artifact bundle and refuses to load
an inconsistent one. Roadmap Chunk 6.2 task 1.

**Why a bundle manifest rather than loose files.** Task 1 asks that the
preprocessor, XGBoost, TabNet and ensemble config "all declare the same
feature-spec version, and refuse to start if they do not". Two of those cannot
declare it: XGBoost's portable JSON and TabNet's zip are the libraries' own
formats and carry no field for our spec string. They are therefore verified
*structurally* instead -- the booster's embedded `feature_names` must equal
`FEATURE_NAMES` exactly (order included) and TabNet's `input_dim` must equal
`FEATURE_COUNT`. For the XGBoost side that is arguably a stronger check than a
self-declared string, since it compares the contract the model was actually
built against rather than a label someone wrote next to it.

**The failure this exists to catch.** A matching spec-version string is not
sufficient on its own. `models/preprocessor_v1.joblib` (Chunk 3.2) was fit on
209 System32 binaries and declares spec version 1.0.0; the shipped XGBoost and
TabNet models were trained against a preprocessor fit on 7000 EMBER-proxy
rows, which also declares 1.0.0. Scoring with the wrong one of those two is
silent training-serving skew -- same declared version, systematically wrong
inputs (under the System32 fit, `machine` has zero variance, because every
System32 binary is AMD64). The manifest therefore records which population the
bundle's preprocessor was fit on, and `validate()` checks the artifact against
it, so the two cannot be swapped unnoticed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import xgboost as xgb
from pytorch_tabnet.tab_model import TabNetClassifier

from voxa.core.ensemble import EnsembleConfig
from voxa.core.features.spec import FEATURE_COUNT, FEATURE_NAMES, FEATURE_SPEC_VERSION
from voxa.core.preprocess import Preprocessor

#: The bundle every interface loads by default. Phase 5 step 2 moved this from
#: `bundle_v1.json` (EMBER proxy, binary malware label -- `docs/limitations.md` section 1)
#: to `bundle_v2.json`, trained on the ransomware label derived in Phase 1. The Phase 1
#: rebuild of 2026-12-09 then superseded v2 with `bundle_v3.json`: v2 was trained before
#: `virlock` entered the allow-list (5,344 positives, one family at 63.1%) and before
#: Decision 5 corrected `suspicious_api_import_count`, which measurably changed 32.8% of
#: rows. v3 is trained on 8,462 positives across 14 families with the corrected feature.
#: Every superseded bundle is left on disk untouched and stays loadable for comparison
#: (v1 by name, v2 via the constant below):
#:
#:     ModelRegistry(settings.models_dir, PREVIOUS_MANIFEST_NAME).load()
MANIFEST_NAME = "bundle_v3.json"
PREVIOUS_MANIFEST_NAME = "bundle_v2.json"

REQUIRED_ARTIFACT_KEYS = (
    "preprocessor",
    "xgboost",
    "tabnet",
    "ensemble",
    "calibrators",
)


class ModelBundleError(RuntimeError):
    """Raised when a bundle is missing, incomplete, or internally
    inconsistent. Always fatal at startup -- the engine must refuse to serve
    predictions from artifacts that do not belong together."""


@dataclass(frozen=True)
class BundleManifest:
    bundle_version: str
    feature_spec_version: str
    training_data_tag: str
    artifacts: dict[str, str]
    preprocessor_fit_samples: int
    created_at: str

    @classmethod
    def load(cls, path: Path) -> BundleManifest:
        if not path.exists():
            raise ModelBundleError(
                f"No bundle manifest at {path}. Generate one with "
                "`python -m training.models.export_inference_bundle`."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        missing = [k for k in REQUIRED_ARTIFACT_KEYS if k not in data.get("artifacts", {})]
        if missing:
            raise ModelBundleError(f"Bundle manifest {path} is missing artifacts: {missing}.")
        return cls(
            bundle_version=data["bundle_version"],
            feature_spec_version=data["feature_spec_version"],
            training_data_tag=data["training_data_tag"],
            artifacts=data["artifacts"],
            preprocessor_fit_samples=int(data["preprocessor_fit_samples"]),
            created_at=data["created_at"],
        )


@dataclass(frozen=True)
class LoadedBundle:
    manifest: BundleManifest
    preprocessor: Preprocessor
    booster: xgb.Booster
    tabnet: TabNetClassifier
    ensemble: EnsembleConfig
    xgboost_calibrator: Any
    tabnet_calibrator: Any
    calibration_methods: dict[str, str]
    golden: dict[str, Any] | None
    # Chunk 5.2's precomputed global SHAP summary; `population_median` from it is
    # what gives the explanation sentences their "compared to the population"
    # context. None only if the manifest does not declare it.
    shap_global: dict[str, Any] | None = None

    @property
    def population_median(self) -> dict[str, float]:
        if self.shap_global is None:
            return {}
        return dict(self.shap_global.get("population_median", {}))

    @property
    def model_version(self) -> str:
        return self.manifest.bundle_version


class ModelRegistry:
    """Resolves and validates a bundle. Loading is done once by
    `voxa.core.inference.engine.get_engine()`; this class does no caching of
    its own so a test can build an isolated registry against a temp directory."""

    def __init__(
        self,
        models_dir: Path,
        manifest_name: str = MANIFEST_NAME,
        *,
        verify_golden: bool = True,
    ):
        """`verify_golden=False` is **only** for a bundle exporter.

        Recording the golden vector requires loading the bundle and predicting with it,
        but the committed golden vector still names the *previous* bundle version at that
        moment -- so a strict load refuses, and the only way to regenerate the file is to
        bypass the check that the file exists to enforce. The exception is narrow by
        design: the mismatch is downgraded to "no golden vector" rather than ignored, so
        `self_test()` refuses to pass vacuously, and the exporter re-loads strictly
        afterwards and self-tests against the file it just wrote. Nothing on the serving
        path may pass this flag.
        """
        self.models_dir = Path(models_dir)
        self.manifest_path = self.models_dir / manifest_name
        self._verify_golden = verify_golden

    def _artifact_path(self, manifest: BundleManifest, key: str) -> Path:
        path = self.models_dir / manifest.artifacts[key]
        if not path.exists():
            raise ModelBundleError(
                f"Bundle artifact {key!r} is declared as {manifest.artifacts[key]!r} "
                f"but {path} does not exist."
            )
        return path

    def load(self) -> LoadedBundle:
        manifest = BundleManifest.load(self.manifest_path)

        if manifest.feature_spec_version != FEATURE_SPEC_VERSION:
            raise ModelBundleError(
                f"Bundle {manifest.bundle_version!r} declares feature spec version "
                f"{manifest.feature_spec_version!r}, but the frozen spec is "
                f"{FEATURE_SPEC_VERSION!r}. Refusing to load."
            )

        # Preprocessor.load() raises PreprocessorVersionMismatch on a spec
        # mismatch of its own, which is the declarative half of task 1.
        preprocessor = Preprocessor.load(self._artifact_path(manifest, "preprocessor"))
        self._validate_preprocessor_population(preprocessor, manifest)

        booster = xgb.Booster()
        booster.load_model(str(self._artifact_path(manifest, "xgboost")))
        self._validate_booster(booster)

        tabnet = TabNetClassifier()
        tabnet.load_model(str(self._artifact_path(manifest, "tabnet")))
        self._validate_tabnet(tabnet)

        ensemble = EnsembleConfig.load(self._artifact_path(manifest, "ensemble"))
        if ensemble.feature_spec_version != FEATURE_SPEC_VERSION:
            raise ModelBundleError(
                f"Ensemble config declares feature spec version "
                f"{ensemble.feature_spec_version!r}, expected {FEATURE_SPEC_VERSION!r}."
            )

        calibrators = joblib.load(self._artifact_path(manifest, "calibrators"))
        if calibrators.get("feature_spec_version") != FEATURE_SPEC_VERSION:
            raise ModelBundleError(
                f"Calibrator artifact declares feature spec version "
                f"{calibrators.get('feature_spec_version')!r}, "
                f"expected {FEATURE_SPEC_VERSION!r}."
            )

        return LoadedBundle(
            manifest=manifest,
            preprocessor=preprocessor,
            booster=booster,
            tabnet=tabnet,
            ensemble=ensemble,
            xgboost_calibrator=calibrators["xgboost"],
            tabnet_calibrator=calibrators["tabnet"],
            calibration_methods=calibrators.get("methods", {}),
            golden=self._load_golden(manifest),
            shap_global=self._load_shap_global(manifest),
        )

    def _load_shap_global(self, manifest: BundleManifest) -> dict[str, Any] | None:
        if "shap_global" not in manifest.artifacts:
            return None
        summary = joblib.load(self._artifact_path(manifest, "shap_global"))
        if summary.get("feature_spec_version") != FEATURE_SPEC_VERSION:
            raise ModelBundleError(
                f"Global SHAP artifact declares feature spec version "
                f"{summary.get('feature_spec_version')!r}, "
                f"expected {FEATURE_SPEC_VERSION!r}."
            )
        return dict(summary)

    def _load_golden(self, manifest: BundleManifest) -> dict[str, Any] | None:
        """The golden vector lives with the package (committed), not in the
        gitignored models/ directory, so the self-test travels with the code."""
        golden_path = Path(__file__).with_name("golden_vector.json")
        if not golden_path.exists():
            return None
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        if golden.get("bundle_version") != manifest.bundle_version:
            if not self._verify_golden:
                # An exporter mid-regeneration. Returning None rather than the stale
                # file means `self_test()` fails loudly instead of checking a v1
                # expectation against a v2 bundle.
                return None
            raise ModelBundleError(
                f"Golden vector was recorded for bundle "
                f"{golden.get('bundle_version')!r} but the loaded bundle is "
                f"{manifest.bundle_version!r}. Regenerate it with "
                "`python -m training.research.export_bundle` (bundle_v2 onwards) or "
                "`python -m training.models.export_inference_bundle` (bundle_v1)."
            )
        return golden

    @staticmethod
    def _validate_preprocessor_population(
        preprocessor: Preprocessor, manifest: BundleManifest
    ) -> None:
        scaler = preprocessor._scaler  # noqa: SLF001 - validation needs the fitted state
        seen = int(getattr(scaler, "n_samples_seen_", 0))
        if seen != manifest.preprocessor_fit_samples:
            raise ModelBundleError(
                f"Bundle preprocessor was fit on {seen} samples but the manifest "
                f"records {manifest.preprocessor_fit_samples} "
                f"(training data tag {manifest.training_data_tag!r}). This is the "
                "signature of a preprocessor fit on a different population than "
                "the models were trained against -- refusing to load, because the "
                "feature spec version alone cannot catch it."
            )

    @staticmethod
    def _validate_booster(booster: xgb.Booster) -> None:
        if booster.num_features() != FEATURE_COUNT:
            raise ModelBundleError(
                f"XGBoost booster expects {booster.num_features()} features, "
                f"but the frozen spec has {FEATURE_COUNT}."
            )
        names = tuple(booster.feature_names or ())
        if names and names != FEATURE_NAMES:
            raise ModelBundleError(
                "XGBoost booster's embedded feature names do not match "
                "FEATURE_NAMES in frozen order. Refusing to load."
            )

    @staticmethod
    def _validate_tabnet(tabnet: TabNetClassifier) -> None:
        if int(tabnet.input_dim) != FEATURE_COUNT:
            raise ModelBundleError(
                f"TabNet model expects input_dim={tabnet.input_dim}, "
                f"but the frozen spec has {FEATURE_COUNT} features."
            )

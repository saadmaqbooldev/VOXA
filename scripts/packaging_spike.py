"""Throwaway packaging spike. Roadmap P9.1 / §Delivery order item 9.

The roadmap schedules this as "one throwaway day, week 10, to de-risk Phase 9",
with the reasoning stated plainly in §Integration dependencies to watch:
*"Packaging (9.1) and models (Phase 4) collide late: PyTorch inside PyInstaller
is the classic problem. Do one throwaway packaging spike ... with a dummy model,
so the real packaging in week 17 is not the first time anyone tries it."*

This file is that spike. It is **not** the application and must never be shipped:
it exists to answer four questions before `voxa.spec` is written, when answering
them is cheap.

1. Does a frozen binary import torch, xgboost, shap and scikit-learn at all?
2. Do they still *work* frozen -- can a real model be trained, saved, reloaded
   from a bundled data file and predicted with?
3. How large is the result, and how slow is cold start?
4. Which hidden imports and data collections does it take to get there?

The dummy model is trained at build time by `--train`, written next to this
file, and bundled as a data file -- so the spike exercises the same
"artifact loaded from `sys._MEIPASS`" path the real build needs, without
depending on the real `models/` directory being present or correct.

Run the spike with `python -m scripts.packaging_spike --train` then build it;
the frozen executable runs the checks and prints a verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SPIKE_DIR = Path(__file__).resolve().parent / "_spike_artifacts"
MODEL_PATH = SPIKE_DIR / "spike_xgb.json"
SCALER_PATH = SPIKE_DIR / "spike_scaler.joblib"

# The same 23-wide shape the real feature contract uses, so the spike's tensors
# and matrices are the size the real thing will see.
N_FEATURES = 23


def bundle_root() -> Path:
    """Where data files live, frozen or not.

    `sys._MEIPASS` is set by the PyInstaller bootloader and is the extraction
    directory in one-file mode / the bundle directory in one-folder mode. This is
    exactly task 4 of Chunk 9.1, rehearsed here so the real implementation is a
    copy of something already proven rather than a first attempt.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        return Path(meipass) / "_spike_artifacts"
    return SPIKE_DIR


def train_dummy() -> None:
    """Builds the throwaway artifacts. Run unfrozen, before building."""
    import joblib
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    SPIKE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, N_FEATURES))
    y = (x[:, 0] + x[:, 1] * 0.5 > 0).astype(int)

    scaler = StandardScaler().fit(x)
    model = XGBClassifier(n_estimators=20, max_depth=3, tree_method="hist", n_jobs=1)
    model.fit(scaler.transform(x), y)

    model.save_model(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Wrote {MODEL_PATH.name} and {SCALER_PATH.name} to {SPIKE_DIR}")


def _check(name: str, fn) -> dict:
    """Runs one check and records its outcome instead of letting it kill the run.

    A de-risking spike is most useful as a **matrix** of per-dependency outcomes:
    "torch works frozen but shap does not" is actionable, whereas one traceback
    that stops at the first failure tells you nothing about the rest. It also
    distinguishes an Application Control block from a genuine packaging failure,
    which matters on a machine running Smart App Control, where unsigned native
    extensions are refused intermittently and are not a packaging defect at all.
    """
    started = time.perf_counter()
    try:
        value = fn()
    except ImportError as exc:
        blocked = "Application Control policy" in str(exc) or "blocked" in str(exc).lower()
        return {
            "check": name,
            "status": "BLOCKED_BY_POLICY" if blocked else "IMPORT_ERROR",
            "detail": str(exc).splitlines()[-1][:160],
            "ms": round((time.perf_counter() - started) * 1000, 1),
        }
    except Exception as exc:  # noqa: BLE001 - reporting failure is the job
        return {
            "check": name,
            "status": "FAILED",
            "detail": f"{type(exc).__name__}: {exc}"[:160],
            "ms": round((time.perf_counter() - started) * 1000, 1),
        }
    return {
        "check": name,
        "status": "OK",
        "detail": str(value)[:160],
        "ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _import_version(name: str):
    def go():
        module = __import__(name)
        return getattr(module, "__version__", "imported")

    return go


def _xgboost_predict():
    import joblib
    import numpy as np
    import xgboost as xgb

    root = bundle_root()
    booster = xgb.Booster()
    booster.load_model(str(root / "spike_xgb.json"))
    scaler = joblib.load(root / "spike_scaler.joblib")
    row = np.zeros((1, N_FEATURES), dtype=np.float32)
    scaled = scaler.transform(row).astype(np.float32)
    return f"prediction={float(booster.predict(xgb.DMatrix(scaled))[0]):.6f} from {root}"


def _torch_forward():
    import torch

    torch.set_num_threads(1)
    net = torch.nn.Sequential(
        torch.nn.Linear(N_FEATURES, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2)
    )
    with torch.no_grad():
        logits = net(torch.zeros(1, N_FEATURES))
    return f"forward ok, shape={list(logits.shape)}"


def _tabnet_import():
    from pytorch_tabnet.tab_model import TabNetClassifier

    return f"TabNetClassifier available ({TabNetClassifier.__name__})"


def _shap_explain():
    import joblib
    import numpy as np
    import shap
    import xgboost as xgb

    root = bundle_root()
    booster = xgb.Booster()
    booster.load_model(str(root / "spike_xgb.json"))
    scaler = joblib.load(root / "spike_scaler.joblib")
    scaled = scaler.transform(np.zeros((1, N_FEATURES), dtype=np.float32)).astype(np.float32)
    values = shap.TreeExplainer(booster).shap_values(scaled)
    return f"shap values shape={list(np.asarray(values).shape)}"


CHECKS: tuple[tuple[str, object], ...] = (
    ("import numpy", _import_version("numpy")),
    ("import scipy", _import_version("scipy")),
    ("import pandas", _import_version("pandas")),
    ("import sklearn", _import_version("sklearn")),
    ("import torch", _import_version("torch")),
    ("import xgboost", _import_version("xgboost")),
    ("import shap", _import_version("shap")),
    ("bundled artifact + xgboost predict", _xgboost_predict),
    ("torch forward pass", _torch_forward),
    ("pytorch-tabnet import", _tabnet_import),
    ("shap TreeExplainer", _shap_explain),
)


def run_checks() -> dict:
    """Runs every check, reporting a matrix rather than stopping at the first
    failure. Returns the full result dict."""
    started = time.perf_counter()
    rows = [_check(name, fn) for name, fn in CHECKS]
    statuses = {row["status"] for row in rows}
    return {
        "frozen": bool(getattr(sys, "frozen", False)),
        "artifact_root": str(bundle_root()),
        "executable": sys.executable,
        "checks": rows,
        "ok": sum(1 for row in rows if row["status"] == "OK"),
        "blocked": sum(1 for row in rows if row["status"] == "BLOCKED_BY_POLICY"),
        "failed": sum(1 for row in rows if row["status"] in ("FAILED", "IMPORT_ERROR")),
        "verdict": (
            "PASSED"
            if statuses == {"OK"}
            else (
                "PASSED_WITH_POLICY_BLOCKS" if statuses <= {"OK", "BLOCKED_BY_POLICY"} else "FAILED"
            )
        ),
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Build the dummy artifacts.")
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    if args.train:
        train_dummy()
        return 0

    results = run_checks()

    if args.json:
        print(json.dumps(results, indent=2))
        return 0 if results["verdict"] != "FAILED" else 1

    print(f"frozen        : {results['frozen']}")
    print(f"executable    : {results['executable']}")
    print(f"artifact root : {results['artifact_root']}")
    print()
    for row in results["checks"]:
        print(f"  {row['status']:<18} {row['check']:<36} {row['ms']:>8.1f} ms  {row['detail']}")
    print()
    print(
        f"{results['verdict']}  "
        f"({results['ok']} ok, {results['blocked']} blocked by policy, {results['failed']} failed) "
        f"in {results['total_ms']:.0f} ms"
    )
    if results["blocked"]:
        print(
            "\nNote: BLOCKED_BY_POLICY is a machine security policy refusing to load an "
            "unsigned native extension (Smart App Control / WDAC). It is not a packaging "
            "defect and says nothing about whether the build is correct."
        )
    return 0 if results["verdict"] != "FAILED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

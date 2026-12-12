# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the VOXA desktop build. Roadmap Chunk 9.1.

Build with `powershell -File scripts/build.ps1`, or directly:

    pyinstaller --noconfirm voxa.spec

**One-folder, not one-file** (task 3). One-file extracts the whole bundle to a
temp directory on every launch; with PyTorch that is hundreds of megabytes of
copying before the first line of VOXA runs, and the extract-then-execute pattern
is itself a common antivirus heuristic. For a ransomware-detection tool, tripping
antivirus on launch is a particularly bad demo.

Everything the application reads at runtime is listed in `datas` below, and
`voxa/config.py::resource_root()` resolves those paths through `sys._MEIPASS`
when frozen (task 4), so the same code finds its artifacts in both modes.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve()

# --- data files -------------------------------------------------------------
# The model bundle is only ~4 MB; the weight in this build is all dependencies.
datas = [
    (str(PROJECT_ROOT / "models"), "models"),
    # The golden vector lives inside the package and backs the startup self-test
    # (Chunk 6.2 task 5). Without it the engine refuses to serve predictions,
    # so a build that omitted it would fail at launch rather than silently.
    (str(PROJECT_ROOT / "voxa" / "core" / "inference" / "golden_vector.json"), "voxa/core/inference"),
]

binaries = []
hiddenimports = []

# --- dependencies that need explicit collection (task 2) --------------------
# Each of these resolves something dynamically that PyInstaller's static
# analysis cannot see on its own:
#   torch           - native libraries plus a large dynamic dispatch surface
#   xgboost         - ships its own DLL alongside a VERSION data file
#   sklearn         - Cython extension modules imported by string
#   scipy           - likewise, and torch and sklearn both pull parts of it
#   shap            - imports sklearn submodules lazily inside functions
#   pytorch_tabnet  - small, but imported by name through torch's machinery
for package in ("torch", "xgboost", "sklearn", "scipy", "shap", "pytorch_tabnet"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

# --- xgboost's native library, found the hard way ---------------------------
# `collect_all("xgboost")` does NOT pick up `xgboost/lib/xgboost.dll` or the
# `VERSION` file beside it, because xgboost locates its own library at import
# time by walking candidate paths rather than importing it as a module, so
# PyInstaller's analysis never sees a reference to follow.
#
# This was found by the Chunk 9.1 packaging spike (scripts/packaging_spike.py)
# rather than during the real build, which is exactly what the spike is for. The
# frozen spike imported torch, sklearn, scipy and shap successfully and then
# failed with:
#
#   XGBoostLibraryNotFound: Cannot find XGBoost Library in the candidate path:
#     dist\voxa_spike\_internal\xgboost\lib\xgboost.dll
#
# The destination directories below match those candidate paths exactly.
import xgboost as _xgboost  # noqa: E402 - needed to locate the installed package

_XGBOOST_DIR = Path(_xgboost.__file__).resolve().parent
_XGBOOST_DLL = _XGBOOST_DIR / "lib" / "xgboost.dll"
if not _XGBOOST_DLL.exists():  # pragma: no cover - build-time guard
    raise SystemExit(
        f"xgboost.dll not found at {_XGBOOST_DLL}. Without it the frozen build "
        "imports xgboost and then fails at first use."
    )
binaries += [(str(_XGBOOST_DLL), "xgboost/lib")]
if (_XGBOOST_DIR / "VERSION").exists():
    datas += [(str(_XGBOOST_DIR / "VERSION"), "xgboost")]

# SQLAlchemy picks its DBAPI driver by name at connect time, so the SQLite
# dialect is never statically referenced.
hiddenimports += collect_submodules("sqlalchemy.dialects.sqlite")

# Pydantic v2 and pydantic-settings resolve validators dynamically.
hiddenimports += ["pydantic_settings", "pydantic.deprecated.decorator"]

# ReportLab loads its font metrics from package data at render time.
datas += collect_data_files("reportlab")

# VOXA's own package: every module, so a lazily-imported interface module
# (voxa.ui.gui.* is imported inside a function so the CLI need not pay for Qt)
# is still present in the bundle.
hiddenimports += collect_submodules("voxa")

# --- things that must NOT ship ---------------------------------------------
# The training stack and the test tooling have no place in a user build. This is
# not only size: shipping the training code would imply the packaged artifact can
# retrain, which it cannot -- it has no datasets.
excludes = [
    "training",
    "tests",
    "pytest",
    "hypothesis",
    "mlflow",
    "optuna",
    "matplotlib",
    "IPython",
    "jupyter_client",
    "ipykernel",
    "notebook",
    "nbformat",
    "nbclient",
    "pypdf",
    "gdown",
    "PyInstaller",
    # --- size trims (task 6), each verified by re-running the frozen scan ----
    # Measured contributions in the untrimmed 1,161 MB build:
    #   pyarrow  78.5 MB - pandas' parquet engine. Only `training/` reads
    #                      parquet, and training is excluded, so the frozen app
    #                      never touches it.
    "pyarrow",
]

# Excluding numba and llvmlite (114.8 MB) was tried and **reverted**. The
# assumption was that they only accelerate some shap explainers and that
# TreeExplainer's exact TreeSHAP runs in C++ inside the booster. That is true of
# the algorithm but not of the import: `shap` imports numba at module load, so
# the trimmed build raised `No module named 'numba'` on the first scan. Recorded
# here because the next person to look at this bundle's size will have the same
# idea, and the 1,000 MB figure below is what it costs to be wrong.

a = Analysis(
    [str(PROJECT_ROOT / "scripts" / "voxa_launcher.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="voxa",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX off deliberately: compressed executables are a strong antivirus
    # heuristic, and VOXA's own `max_section_entropy` feature would flag a
    # UPX-packed binary. Shipping a tool that its own model would call
    # suspicious is not a defensible demo.
    upx=False,
    # console=True so the CLI works from the same binary. The cost is a console
    # window behind the GUI when launched by double-click; the fix is a second
    # windowed executable sharing this bundle, recorded in docs/installation.md
    # as a known cosmetic issue rather than left as a surprise.
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VOXA",
)

import os
import sys
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

APP_NAME = "VOXA"


def is_frozen() -> bool:
    """True inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def resource_root() -> Path:
    """Where **read-only bundled resources** live (roadmap Chunk 9.1 task 4).

    Frozen, PyInstaller extracts data files under `sys._MEIPASS`; unfrozen, they
    sit at the repository root, two levels up from this file.

    This exists because `Path("./models")` resolves against the *working
    directory*, which is wrong twice over: a frozen app is launched from
    wherever the user happens to be, and even in development `voxa scan` run
    from another folder would fail to find its own models. Anchoring to the code
    rather than the caller fixes both.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def _default_models_dir() -> Path:
    return resource_root() / "models"


def _default_log_dir() -> Path:
    """Logs are written, not read, so they must never land inside the install
    directory -- which is read-only on a proper install and would also mean one
    user's logs sitting in another's program files. Frozen, they go beside the
    database under the per-user app-data path."""
    if is_frozen():
        return resolve_app_data_dir() / "logs"
    return Path("./logs")


def resolve_app_data_dir() -> Path:
    """Per-user application data directory, never the installation directory
    (roadmap Chunk 6.1 task 4 -- a database written next to the installed
    binary breaks on a read-only or multi-user install, and would be lost on
    reinstall).

    Windows is the deployment target (`%LOCALAPPDATA%\\VOXA`); the macOS and
    XDG branches exist so the test suite and any developer machine resolve to
    something sane rather than falling back to the repository directory.
    """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        root = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return root / APP_NAME


class Settings(BaseSettings):
    # `env_file` resolves against the *working directory*, which is a developer
    # convenience unfrozen and a hazard frozen: a packaged app launched from a
    # folder that happens to contain a `.env` would silently take its paths from
    # a stranger's file. Frozen builds therefore read environment variables only.
    model_config = SettingsConfigDict(
        env_file=None if is_frozen() else ".env",
        env_prefix="VOXA_",
        extra="ignore",
    )

    data_dir: Path = Path("./data")
    # Anchored to the code, not the working directory, so the app finds its own
    # artifacts whether frozen or run from source. Still overridable via
    # VOXA_MODELS_DIR for a sideloaded or retrained bundle.
    models_dir: Path = _default_models_dir()
    # Which bundle manifest inside models_dir to load. The default tracks
    # `voxa.core.inference.registry.MANIFEST_NAME` (bundle_v3, trained on the rebuilt
    # ransomware label: 8,462 positives, 14 families, corrected API keyword rule).
    # Overridable via VOXA_BUNDLE_MANIFEST so a superseded bundle (v1 or v2) can be
    # loaded for comparison -- or fallen back to if a v3 export is interrupted -- without
    # editing source. There is deliberately no automatic fallback: silently serving a
    # bundle trained on a different label would be worse than refusing to start.
    bundle_manifest: str = "bundle_v3.json"
    log_dir: Path = _default_log_dir()
    log_level: str = "INFO"

    max_file_size_mb: int = 100
    extraction_timeout_seconds: int = 10

    # Overridable via VOXA_APP_DATA_DIR / VOXA_DB_PATH; the defaults resolve
    # per-user at import time rather than being baked into the repository.
    app_data_dir: Path = resolve_app_data_dir()
    db_path: Path = resolve_app_data_dir() / "voxa_scans.db"


settings = Settings()

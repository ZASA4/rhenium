"""Filesystem anchors for RHENIUM v1.0. Persistent state lives in Application Support (overridable via RHENIUM_DATA_DIR)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = Path(os.environ.get("RHENIUM_WORKSPACE_ROOT", BACKEND_DIR.parent)).resolve()


def _default_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Rhenium"
    return Path.home() / ".local" / "share" / "rhenium"


DATA_DIR = Path(os.environ.get("RHENIUM_DATA_DIR") or _default_data_dir()).resolve()
MEDIA_DIR = DATA_DIR / "media_library"
UPLOAD_DIR = DATA_DIR / "uploads"
STAGING_DIR = DATA_DIR / "staging"
MODELS_DIR = DATA_DIR / "models"
EXPORT_DIR = DATA_DIR / "exports"
LOG_DIR = DATA_DIR / "logs"
DB_PATH = DATA_DIR / "rhenium.db"

QUARANTINE_DIR = WORKSPACE_ROOT / "_quarantine"
CHECKPOINT_DIR = QUARANTINE_DIR / "checkpoints"
REPLICA_DIR = WORKSPACE_ROOT / "_LOCAL_5X_REPLICAS"
REPLICA_SCRIPT = WORKSPACE_ROOT / "tools" / "manage_5x_replicas.sh"
WEB_DIST = WORKSPACE_ROOT / "web_studio" / "dist"


def ensure_dirs() -> None:
    for d in (DATA_DIR, MEDIA_DIR, UPLOAD_DIR, STAGING_DIR, MODELS_DIR, EXPORT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def inside_workspace(path: Path) -> bool:
    """Write operations must never escape RHENIUM/."""
    try:
        path.resolve().relative_to(WORKSPACE_ROOT)
        return True
    except ValueError:
        return False

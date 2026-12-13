"""Immediate Local Model Provisioner for RHENIUM v1.0 (16x Parallel Resume + Atomic Promote)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if importlib.util.find_spec("hf_transfer") is not None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.pop("RHENIUM_HEADLESS", None)

from rhenium_stack import atomic_model_store
from rhenium_stack.sovereign_models import OLLAMA_BASE, ensure_sovereign_profiles


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def _provision_model(model_id: str) -> dict[str, Any]:
    if atomic_model_store.is_model_ready(model_id):
        fdir = atomic_model_store.model_final_dir(model_id)
        return {
            "model_id": model_id,
            "ready": True,
            "already_ready": True,
            "final_dir": str(fdir),
            "size_mb": _dir_size_mb(fdir),
        }

    last_pct = -1.0

    def _on_prog(info: dict[str, Any]) -> None:
        nonlocal last_pct
        pct = info.get("percent")
        if pct is not None and (last_pct < 0 or float(pct) - last_pct >= 2.0 or float(pct) >= 99.9):
            last_pct = float(pct)
            print(f"[{model_id}] {info.get('file')}: {pct}% ({info.get('speed_mbps')} Mbps)", flush=True)

    t0 = time.monotonic()
    res = atomic_model_store.download_model_atomic(
        model_id,
        progress_cb=_on_prog,
        parallel_connections=16,
    )
    ready = atomic_model_store.is_model_ready(model_id)
    fdir = atomic_model_store.model_final_dir(model_id)
    return {
        "model_id": model_id,
        "ready": ready,
        "already_ready": False,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "final_dir": str(fdir),
        "size_mb": _dir_size_mb(fdir),
        "license": res.get("license"),
    }


def _ollama_tags() -> list[str]:
    try:
        with httpx.Client(timeout=2.5, trust_env=False) as client:
            resp = client.get(f"{OLLAMA_BASE}/api/tags")
            if resp.status_code == 200:
                return [str(m.get("name") or "") for m in (resp.json().get("models") or []) if m.get("name")]
    except (httpx.HTTPError, ValueError, OSError):
        pass
    return []


def main() -> int:
    print(f"HF_HUB_ENABLE_HF_TRANSFER={os.environ.get('HF_HUB_ENABLE_HF_TRANSFER', '0')}", flush=True)
    sdxl = _provision_model("sdxl-turbo")
    htdemucs = _provision_model("htdemucs")
    profiles = ensure_sovereign_profiles()
    tags = _ollama_tags()
    out = {
        "sdxl_turbo": sdxl,
        "htdemucs": htdemucs,
        "sovereign_profiles": profiles,
        "ollama_tags": tags,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if not (sdxl["ready"] and htdemucs["ready"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

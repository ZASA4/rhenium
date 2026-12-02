"""Test harness: isolated data dir, fixed token, headless key-file (0600) mode. Must set env BEFORE backend imports."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

_DATA = tempfile.mkdtemp(prefix="rhenium_test_data_")
TOKEN = "T" * 43
PORT = "8765"
os.environ.update({"RHENIUM_DATA_DIR": _DATA, "RHENIUM_TOKEN": TOKEN, "RHENIUM_HEADLESS": "1", "RHENIUM_PORT": PORT})

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

BASE = f"http://127.0.0.1:{PORT}"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return Path(_DATA)


@pytest.fixture(scope="session")
def client():
    from backend.app.main import app
    with TestClient(app, base_url=BASE, headers={"X-Rhenium-Token": TOKEN}) as tc:
        yield tc


@pytest.fixture(scope="session")
def anon():
    from backend.app.main import app
    with TestClient(app, base_url=BASE) as tc:
        yield tc


def raw_db_bytes(data_dir: Path) -> bytes:
    blob = b""
    for f in data_dir.iterdir():
        if f.name.startswith("rhenium.db"):
            blob += f.read_bytes()
    return blob


def pytest_pyfunc_call(pyfuncitem):
    """Run `async def` tests with asyncio.run (no extra plugin needed)."""
    import asyncio
    import inspect
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        kwargs = {a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}
        asyncio.run(pyfuncitem.obj(**kwargs))
        return True
    return None

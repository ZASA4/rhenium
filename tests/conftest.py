"""Share authenticated FastAPI TestClient fixtures with top-level `tests/`."""
from backend.tests.conftest import anon, client, data_dir, pytest_pyfunc_call  # noqa: F401

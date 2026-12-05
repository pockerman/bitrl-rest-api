import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# The app imports its modules from the project root, as `fastapi run main.py` does
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bitrlapp import app  # noqa: E402


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(app)

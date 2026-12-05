"""The versions of the server.

__version__ is the version of the release, from pyproject.toml, which release-please bumps from
the conventional commits. API_VERSION is the major version of the HTTP API, in its paths: every
endpoint is under /api/v1. It changes only with a change that breaks the clients, together with
the major version of the release.
"""
import tomllib
from pathlib import Path

with open(Path(__file__).resolve().parents[1] / "pyproject.toml", "rb") as file:
    __version__: str = tomllib.load(file)["project"]["version"]

API_VERSION = f"v{__version__.split('.')[0]}"

# Where every endpoint is
BASE_URL = f"/api/{API_VERSION}"

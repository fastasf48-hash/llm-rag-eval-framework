"""Streamlit dashboard. `app_path()` locates the entrypoint in a clone or an installed wheel."""

from __future__ import annotations

from importlib import resources
from pathlib import Path


def app_path() -> Path:
    """Filesystem path of the Streamlit script (`streamlit run` needs a real file)."""
    path = Path(str(resources.files("aijudge.ui").joinpath("app.py")))
    if not path.is_file():  # e.g. a zipped install
        raise FileNotFoundError(f"dashboard entrypoint not found at {path}; install aijudge as a regular (unzipped) package")
    return path

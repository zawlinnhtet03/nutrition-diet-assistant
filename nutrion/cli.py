"""Console entry point for launching the Nutrion Streamlit application."""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Sequence
from pathlib import Path


def _app_script() -> Path:
    spec = importlib.util.find_spec("app")
    if spec and spec.origin:
        return Path(spec.origin).resolve()
    return Path(__file__).resolve().parent.parent / "app.py"


def main(argv: Sequence[str] | None = None) -> int:
    from streamlit.web import cli as stcli

    extra = [arg for arg in (argv if argv is not None else sys.argv[1:]) if arg != "--"]
    has_addr = any(arg.startswith("--server.address") for arg in extra)
    if not has_addr:
        addr = os.getenv("STREAMLIT_SERVER_ADDRESS", "127.0.0.1")
        extra = [f"--server.address={addr}", *extra]

    sys.argv = ["streamlit", "run", str(_app_script()), *extra]
    return int(stcli.main())


if __name__ == "__main__":
    raise SystemExit(main())

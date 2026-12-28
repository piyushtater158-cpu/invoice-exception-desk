"""Load a local .env into os.environ without overriding values already set.

app.py historically read only the process environment, so a .env file on disk
was invisible unless the shell exported it. Values already present in the
environment win.
"""
from __future__ import annotations

import os
from pathlib import Path

from paths import PROJECT_ROOT


def load_project_env(root: Path | None = None, environ: dict | None = None) -> None:
    env = environ if environ is not None else os.environ
    if env.get("INVOICE_EXCEPTION_DESK_SKIP_DOTENV") == "1":
        return
    path = (root or PROJECT_ROOT) / ".env"
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            # Strip one matching pair of quotes, never chained strips -- those
            # would also eat a second, literal pair, e.g. '""x""' -> "x"
            # instead of the intended '"x"'.
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key not in env:
                env[key] = value

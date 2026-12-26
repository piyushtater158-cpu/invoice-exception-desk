"""Load a local .env into os.environ without overriding values already set.

app.py historically read only the process environment, so a .env file on disk
was invisible unless the shell exported it. Local runs need that file, including
the alias `open_router_api_key` -> OPENROUTER_API_KEY used by the checked-in
example name mismatch. Values already present in the environment win.
"""
from __future__ import annotations

import os
from pathlib import Path

from paths import PROJECT_ROOT

_OPENROUTER_ALIASES = ("open_router_api_key", "OPEN_ROUTER_API_KEY")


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
            value = value.strip().strip('"').strip("'")
            if key and key not in env:
                env[key] = value

    if not env.get("OPENROUTER_API_KEY"):
        for alias in _OPENROUTER_ALIASES:
            alias_value = env.get(alias)
            if alias_value:
                env["OPENROUTER_API_KEY"] = alias_value
                break

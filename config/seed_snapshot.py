"""Bakes a dated, real (non-fixture) seed of the 15 golden-set invoices plus
the document-intake demo records into seed_snapshot.json.

Why this exists: on Cloud Run with scale-to-zero, every cold start would
otherwise re-run the full live pipeline (extraction + explainer + judge LLM
calls against all 15 invoices, measured at ~110s+) against the local model --
and CPU is throttled outside request handling, so a background-task seed
can't reliably make progress either. Baking a snapshot once at deploy time
means a cold start boots in seconds with zero LLM calls.
/documents/submit (real uploads) always stays live regardless of
SEED_SOURCE -- this snapshot governs the 15-invoice demo seed only, never
the upload path.

Run manually, against a real local model, before each deploy:
    python -m config.seed_snapshot --write

Then commit the resulting seed_snapshot.json. app.py's SEED_SOURCE=snapshot
mode (the Dockerfile's default) loads it instead of calling seed_all/
run_demo_ingestion. is_stale() is the rot detector: if golden_cases.json or
any prompt file changes after a snapshot was written, the UI's mode banner
surfaces a warning rather than silently serving stale numbers forever.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from llm.prompt_loader import prompt_path
from paths import GOLDEN_CASES_PATH, SNAPSHOT_PATH

# The prompt files actually loaded at seed time (extraction.py/explainer.py/
# eval_prompts.py/ingestion_demo.py's load_prompt() calls) -- kept as an
# explicit list here rather than scanning prompts/*.md, since a file this
# module doesn't hash changing should never silently mark the snapshot
# stale, and a file it does hash not changing should never silently miss one.
TRACKED_PROMPTS = ["extraction_v5", "explainer_v1", "judge_v1", "po_ingestion_v2", "grn_ingestion_v2"]


class SnapshotMeta(BaseModel):
    generated_at: str
    provider: str  # app.state.mode at generation time: "local" | "fixture"
    model: str | None
    prompt_versions: dict[str, str]  # name -> first 12 hex chars of its sha256
    golden_cases_sha256: str
    docling_version: str | None


def _sha256_file(path: Path) -> str:
    # Hash LF-normalized bytes so a CRLF checkout on Windows and an LF
    # checkout on Linux agree on whether the snapshot is stale.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _current_golden_cases_hash() -> str:
    return _sha256_file(GOLDEN_CASES_PATH)


def _current_prompt_versions() -> dict[str, str]:
    """Hashes each tracked prompt file's actual content, not just its
    filename -- an in-place edit to extraction_v5.md must mark the snapshot
    stale just as surely as swapping in a later extraction_vN.md would."""
    return {
        name: _sha256_file(prompt_path(name))[:12]
        for name in TRACKED_PROMPTS
        if prompt_path(name).exists()
    }


def is_stale(meta: SnapshotMeta) -> str | None:
    """Returns a human-readable reason the snapshot no longer matches the
    repo's current golden cases/prompts, or None if it's still current."""
    current_hash = _current_golden_cases_hash()
    if current_hash != meta.golden_cases_sha256:
        return "golden_cases.json has changed since this snapshot was generated."

    current_prompts = _current_prompt_versions()
    if current_prompts != meta.prompt_versions:
        all_names = set(current_prompts) | set(meta.prompt_versions)
        changed = sorted(n for n in all_names if current_prompts.get(n) != meta.prompt_versions.get(n))
        return f"Prompt file(s) changed since this snapshot was generated: {', '.join(changed)}."

    return None


def write_snapshot(path: Path | None = None) -> None:
    """Imports app (triggering one real SEED_SOURCE=live startup under
    whatever LLM provider the environment currently selects) and serializes
    the resulting invoices/audit-log/demo state. Must be run against a real
    local model (LLM_PROVIDER=ollama/openvino, or no LLM_PROVIDER at all,
    since openvino is the default) -- refuses to bake a snapshot from
    fixture mode, since that would freeze canned placeholder data as if it
    were a real run.

    Imports app lazily, inside this function, not at module scope: app.py
    imports this module at module scope to read a committed snapshot, and a
    module-scope import here would make that circular. (docling is also
    imported lazily, but only because it's an optional dependency to probe,
    not because of any circularity.)"""
    os.environ["SEED_SOURCE"] = "live"
    import app as app_module

    importlib.reload(app_module)  # fresh startup even if some earlier
    # import (e.g. pytest's test collection) already imported app once.
    state = app_module.app.state

    if state.mode != "local":
        raise RuntimeError(
            f"Refusing to write a snapshot from mode={state.mode!r} -- it would bake canned "
            "placeholder data as if it were a real run. Unset DEMO_FIXTURE_MODE/LLM_PROVIDER=fixture "
            "so the local model (LLM_PROVIDER=ollama/openvino) actually runs before running --write."
        )

    try:
        import docling

        docling_version = getattr(docling, "__version__", None)
    except ImportError:
        docling_version = None

    meta = SnapshotMeta(
        generated_at=datetime.now(UTC).isoformat(),
        provider=state.mode,
        model=state.model_name,
        prompt_versions=_current_prompt_versions(),
        golden_cases_sha256=_current_golden_cases_hash(),
        docling_version=docling_version,
    )

    payload = {
        "meta": meta.model_dump(),
        "invoices": state.storage.list_invoices(),
        "audit_log": state.storage.list_audit_log(),
        "ingestion_demo": state.ingestion_demo,
    }
    (path or SNAPSHOT_PATH).write_text(json.dumps(payload, indent=2), encoding="utf-8")


class SnapshotPayload(NamedTuple):
    """Three same-shaped list[dict]s in a row is exactly the kind of thing a
    positional-only tuple return hides a silent swap of -- naming them still
    lets every existing `a, b, c, meta = load_snapshot()` call site unpack
    this unchanged (a NamedTuple is a tuple), while a future caller can use
    `.invoices`/`.audit_log`/`.ingestion_demo`/`.meta` instead."""

    invoices: list[dict]
    audit_log: list[dict]
    ingestion_demo: list[dict]
    meta: SnapshotMeta


def load_snapshot(path: Path | None = None) -> SnapshotPayload:
    """Raises loudly, not silently, if SEED_SOURCE=snapshot is requested
    with no snapshot file on disk -- a missing snapshot is a deploy-time
    configuration error, not something that should fall back to an empty
    queue or a confusing partial boot."""
    path = path or SNAPSHOT_PATH
    if not path.exists():
        raise RuntimeError(
            f"SEED_SOURCE=snapshot but no snapshot file exists at {path}. "
            "Run `python -m config.seed_snapshot --write` against a real local model first, "
            "then commit seed_snapshot.json."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta = SnapshotMeta.model_validate(payload["meta"])
    return SnapshotPayload(payload["invoices"], payload["audit_log"], payload["ingestion_demo"], meta)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="Run a real live seed and write seed_snapshot.json")
    args = parser.parse_args()

    if args.write:
        write_snapshot()
        print(f"Wrote {SNAPSHOT_PATH}")
    else:
        parser.print_help()

"""Single source of truth for every repo-relative path. Every module that
used to compute its own `Path(__file__).resolve().parent` imports from here
instead -- that per-module anchor silently repoints at whatever directory the
file happens to live in, which breaks the moment a module moves. This file is
the one thing allowed to anchor on its own `__file__`, because it stays at
the repo root on purpose.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Committed, read-only inputs: never written to at runtime.
PROMPTS_DIR = PROJECT_ROOT / "prompts"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"
FIXTURES_DIR = PROJECT_ROOT / "fixtures"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

GOLDEN_CASES_PATH = FIXTURES_DIR / "golden_cases.json"
HARD_EVAL_CASES_PATH = FIXTURES_DIR / "eval_hard_cases.json"
DEMO_CASES_PATH = FIXTURES_DIR / "ingestion_demo_cases.json"
REAL_SAMPLES_DIR = FIXTURES_DIR / "real_samples"
REAL_SAMPLE_CASES_PATH = REAL_SAMPLES_DIR / "cases.json"
SNAPSHOT_PATH = FIXTURES_DIR / "seed_snapshot.json"  # the one exception: committed, but config/seed_snapshot.py --write regenerates it
PURCHASE_ORDERS_PATH = DATA_DIR / "purchase_orders.csv"
GOODS_RECEIPTS_PATH = DATA_DIR / "goods_receipts.csv"

# Generated at runtime: written to, never committed (see .gitignore).
RUNTIME_STATE_DIR = PROJECT_ROOT / ".data"
EVAL_RESULTS_DIR = PROJECT_ROOT / "eval_results"


def resolve_under_project_root(path_str: str) -> Path:
    """A user-configurable path (LOCAL_MODEL env var, a model name passed to
    the eval sweep CLI) may be relative or absolute; relative means relative
    to the repo root, not to whatever directory the process happened to be
    launched from. llm_client.py and evaluation/eval_local.py both resolve a
    model path this same way -- one function instead of two copies."""
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path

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

PROMPTS_DIR = PROJECT_ROOT / "prompts"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"
FIXTURES_DIR = PROJECT_ROOT / "fixtures"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RUNTIME_STATE_DIR = PROJECT_ROOT / ".data"
EVAL_RESULTS_DIR = PROJECT_ROOT / "eval_results"

GOLDEN_CASES_PATH = FIXTURES_DIR / "golden_cases.json"
HARD_EVAL_CASES_PATH = FIXTURES_DIR / "eval_hard_cases.json"
DEMO_CASES_PATH = FIXTURES_DIR / "ingestion_demo_cases.json"
SNAPSHOT_PATH = FIXTURES_DIR / "seed_snapshot.json"
PURCHASE_ORDERS_PATH = DATA_DIR / "purchase_orders.csv"
GOODS_RECEIPTS_PATH = DATA_DIR / "goods_receipts.csv"

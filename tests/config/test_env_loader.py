"""Tests for env_loader.py (moved here from tests/evaluation/test_eval_local.py
-- this module has no eval dependency)."""
from config.env_loader import load_project_env


def test_load_project_env_sets_missing_keys_from_the_dotenv_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LOCAL_MODEL=qwen3.5:2b\n", encoding="utf-8")
    environ = {}
    load_project_env(root=tmp_path, environ=environ)
    assert environ["LOCAL_MODEL"] == "qwen3.5:2b"


def test_load_project_env_does_not_override_existing_values(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LOCAL_MODEL=from-file\n", encoding="utf-8")
    environ = {"LOCAL_MODEL": "already-set"}
    load_project_env(root=tmp_path, environ=environ)
    assert environ["LOCAL_MODEL"] == "already-set"


def test_load_project_env_skip_flag(tmp_path):
    (tmp_path / ".env").write_text("LOCAL_MODEL=from-file\n", encoding="utf-8")
    environ = {"INVOICE_EXCEPTION_DESK_SKIP_DOTENV": "1"}
    load_project_env(root=tmp_path, environ=environ)
    assert "LOCAL_MODEL" not in environ


def test_load_project_env_skips_malformed_lines_without_raising(tmp_path):
    (tmp_path / ".env").write_text("# a comment\n\nnot_a_key_value_pair\nLOCAL_MODEL=ok\n", encoding="utf-8")
    environ = {}
    load_project_env(root=tmp_path, environ=environ)
    assert environ == {"LOCAL_MODEL": "ok"}


def test_load_project_env_strips_quotes_from_values(tmp_path):
    (tmp_path / ".env").write_text('LOCAL_MODEL="qwen3.5:2b"\n', encoding="utf-8")
    environ = {}
    load_project_env(root=tmp_path, environ=environ)
    assert environ["LOCAL_MODEL"] == "qwen3.5:2b"


def test_load_project_env_with_no_env_file_is_a_no_op(tmp_path):
    environ = {}
    load_project_env(root=tmp_path, environ=environ)
    assert environ == {}


def test_load_project_env_defaults_to_os_environ_when_none_given(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LOAD_PROJECT_ENV_DEFAULT_TEST=yes\n", encoding="utf-8")
    monkeypatch.delenv("LOAD_PROJECT_ENV_DEFAULT_TEST", raising=False)
    monkeypatch.delenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", raising=False)
    load_project_env(root=tmp_path)
    import os

    assert os.environ["LOAD_PROJECT_ENV_DEFAULT_TEST"] == "yes"

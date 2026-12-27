"""Local-model sweep for the Invoice Exception Desk.

Reuses eval_prompts.py's field tolerances and explanation rubric. The judge is
frozen on LOCAL_JUDGE_MODEL (default qwen3.5:4b) so a tiny candidate cannot
grade its own notes. Selection picks the smallest download that meets the
golden-set bars; hard-slice scores are reported separately.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from config.env_loader import load_project_env
from core.explainer import explain_exception
from core.extraction import extract_with_routing
from core.match import three_way_match
from core.pipeline import build_throwaway_storage
from evaluation.eval_prompts import (
    JudgeError,
    judge_explanation_quality,
    score_explanation_quality,
    score_extraction_accuracy,
)
from evaluation.golden_set import (
    GoldenCase,
    load_golden_cases,
    load_goods_receipts,
    load_hard_eval_cases,
    load_purchase_orders,
)
from llm.llm_client import LLMCallError, OllamaClient, OpenVINOClient
from paths import EVAL_RESULTS_DIR, PROJECT_ROOT, resolve_under_project_root

OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

DEFAULT_MODELS = [
    "qwen3.5:0.8b",
    "qwen3.5:2b",
    "phi4-mini",
    "qwen3.5:4b",
    "hf.co/heartandkarma/invoice-receipt-bank-statement-0.5b-GGUF:Q4_K_M",
    "hf.co/numind/NuExtract-2.0-2B-GGUF",
    "numind/nuextract3:q4_k_m",
]
JUDGE_MODEL_DEFAULT = "qwen3.5:4b"
DEFAULT_NPU_MODELS = [
    "openvino:models/openvino/Qwen2.5-Coder-0.5B-Instruct-int4-gq-ov",
    "openvino:models/openvino/TinyLlama-1.1B-Chat-v1.0-int4-ov",
    "openvino:models/openvino/LFM2.5-1.2B-Instruct-int4-gq-ov",
    "openvino:models/openvino/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov",
    "openvino:models/openvino/Qwen2.5-1.5B-Instruct-int4-gq-ov",
    "openvino:models/openvino/Phi-3.5-mini-instruct-int4-gq-ov",
    "openvino:models/openvino/Phi-4-mini-instruct-int4-gq-ov",
]
OPENVINO_PREFIX = "openvino:"

JSON_PARSE_BAR = 1.0
EXTRACTION_BAR = 0.95
EXPLANATION_BAR = 0.75


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def figures_in_text(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))


def explanation_covers_detail_figures(explanation: str, detail: str) -> bool:
    haystack_numbers = set(figures_in_text(explanation))
    for figure in figures_in_text(detail):
        variants = {figure}
        if "." in figure:
            variants.add(figure.rstrip("0").rstrip("."))
            try:
                variants.add(str(float(figure)))
                variants.add(f"{float(figure):.2f}")
            except ValueError:
                pass
        try:
            target = float(figure)
        except ValueError:
            return False
        if any(variant in haystack_numbers for variant in variants):
            continue
        if not any(abs(float(candidate) - target) < 1e-9 for candidate in haystack_numbers):
            return False
    return True


def ollama_tags() -> dict[str, dict]:
    response = httpx.get(OLLAMA_TAGS_URL, timeout=5)
    response.raise_for_status()
    models = {}
    for item in response.json().get("models", []):
        name = item.get("name") or item.get("model")
        if name:
            models[name] = item
    return models


def resolve_installed_name(requested: str, installed: dict[str, dict]) -> str | None:
    if requested in installed:
        return requested
    if f"{requested}:latest" in installed:
        return f"{requested}:latest"
    for name in installed:
        if name == requested or name.startswith(requested + ":"):
            return name
    return None


def _ollama_ps_rows(ps_output: str) -> list[list[str]]:
    """Tokenized data rows from `ollama ps`'s table, header and blank lines
    already dropped -- the one place that output is parsed, reused by both
    ollama_processor_for (one model's PROCESSOR column) and run_sweep's own
    "stop everything currently loaded" step (every row's NAME column)."""
    lines = ps_output.strip("\n").splitlines()
    return [tokens for row in lines[1:] for tokens in [row.split()] if tokens]


def ollama_processor_for(model_name: str, ps_output: str) -> str | None:
    """Parse `ollama ps`'s PROCESSOR column for one loaded model (e.g. "100% GPU",
    "42%/58% CPU/GPU", "100% CPU"). Returns None if the model isn't currently
    loaded -- never assume GPU or CPU when nothing was actually observed."""
    for tokens in _ollama_ps_rows(ps_output):
        if tokens[0] in (model_name, f"{model_name}:latest") and len(tokens) >= 6:
            return f"{tokens[4]} {tokens[5]}"
    return None


def loaded_ollama_model_names(ps_output: str) -> list[str]:
    """Every model name `ollama ps` currently reports as loaded."""
    return [tokens[0] for tokens in _ollama_ps_rows(ps_output)]


def pull_model(name: str) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            ["ollama", "pull", name],
            check=False,
            capture_output=True,
            text=True,
            timeout=1800,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "ollama pull failed").strip()
        return False, err[-500:]
    return True, "pulled"


def is_openvino_model(name: str) -> bool:
    return name.startswith(OPENVINO_PREFIX)


def openvino_model_dir(name: str) -> Path:
    raw = name.removeprefix(OPENVINO_PREFIX) if is_openvino_model(name) else name
    return resolve_under_project_root(raw)


def directory_size_bytes(path: Path) -> int | None:
    if not path.exists():
        return None
    total = 0
    for file in path.rglob("*"):
        if file.is_file():
            total += file.stat().st_size
    return total


def model_size_bytes(name: str, installed: dict[str, dict]) -> int | None:
    if is_openvino_model(name):
        return directory_size_bytes(openvino_model_dir(name))
    resolved = resolve_installed_name(name, installed)
    if resolved is None:
        return None
    size = installed[resolved].get("size")
    return int(size) if size is not None else None


def readable_cases(cases: list[GoldenCase]) -> list[GoldenCase]:
    return [c for c in cases if c.exception_type.value != "unreadable_scan"]


def evaluate_cases(
    cases: list[GoldenCase],
    llm,
    judge_llm,
    pos: dict,
    grns: dict,
) -> dict:
    parse_ok = 0
    extraction_scores: list[float] = []
    match_hits = 0
    latencies: list[float] = []
    explanation_scores: list[float] = []
    figure_checks: list[bool] = []
    per_case: list[dict] = []

    for case in cases:
        started = time.perf_counter()
        routing = extract_with_routing(case.raw_text, llm=llm, confidence=case.simulated_confidence)
        latencies.append(time.perf_counter() - started)

        row: dict = {
            "id": case.id,
            "parsed": routing.fields is not None,
            "routed_to": routing.routed_to,
            "reason": routing.reason,
        }

        if routing.fields is None:
            per_case.append(row)
            continue

        parse_ok += 1
        comparison = score_extraction_accuracy(routing.fields.model_dump(), case.expected.model_dump())
        extraction_scores.append(comparison.overall_score)
        row["extraction_score"] = comparison.overall_score
        row["field_correct"] = comparison.field_correct

        if routing.routed_to != "match":
            row["match_status"] = routing.routed_to
            row["match_exception"] = routing.reason
            row["match_agreed"] = False
            per_case.append(row)
            continue

        storage = build_throwaway_storage()
        po = pos.get(routing.fields.po_reference)
        grn = grns.get(routing.fields.po_reference)
        match_result = three_way_match(routing.fields, po=po, grn=grn, storage=storage)
        expected_status = case.expected_match.get("status")
        expected_exception = case.expected_match.get("exception_type")
        actual_exception = match_result.exception_type.value if match_result.exception_type else None
        matched = match_result.status == expected_status and actual_exception == expected_exception
        if matched:
            match_hits += 1
        row["match_status"] = match_result.status
        row["match_exception"] = actual_exception
        row["match_agreed"] = matched

        if match_result.status == "flagged":
            explanation = explain_exception(match_result, routing.fields, llm=llm)
            row["explanation"] = explanation.note
            figures_ok = explanation.success and explanation_covers_detail_figures(
                explanation.note, match_result.detail
            )
            figure_checks.append(figures_ok)
            row["figure_check"] = figures_ok
            if explanation.success:
                try:
                    rubric = judge_explanation_quality(explanation.note, match_result.detail, llm=judge_llm, source_ref=match_result.source_ref)
                    quality = score_explanation_quality(rubric)
                    explanation_scores.append(quality)
                    row["explanation_quality"] = quality
                except JudgeError as e:
                    row["judge_error"] = str(e)
            else:
                row["explanation_quality"] = None

        per_case.append(row)

    n = len(cases)
    return {
        "n_cases": n,
        "json_parse_rate": (parse_ok / n) if n else 0.0,
        "mean_extraction": statistics.mean(extraction_scores) if extraction_scores else 0.0,
        "match_hits": match_hits,
        "match_total": n,
        "mean_explanation_quality": statistics.mean(explanation_scores) if explanation_scores else None,
        "figure_check_pass": all(figure_checks) if figure_checks else False,
        "figure_checks": figure_checks,
        "latency_p50_s": percentile(latencies, 0.50),
        "latency_p95_s": percentile(latencies, 0.95),
        "cases": per_case,
    }


def passes_extraction_bars(summary: dict) -> bool:
    return (
        summary["json_parse_rate"] >= JSON_PARSE_BAR
        and summary["mean_extraction"] >= EXTRACTION_BAR
        and summary["match_hits"] == summary["match_total"]
    )


def passes_all_roles(summary: dict) -> bool:
    quality = summary["mean_explanation_quality"]
    return (
        passes_extraction_bars(summary)
        and quality is not None
        and quality >= EXPLANATION_BAR
        and summary["figure_check_pass"]
    )


def select_winner(results: list[dict]) -> dict:
    scored = [r for r in results if r.get("status") == "scored"]
    full_passers = [r for r in scored if r.get("passed_all_roles")]
    if full_passers:
        winner = min(full_passers, key=lambda r: (r.get("size_bytes") is None, r.get("size_bytes") or 10**18))
        return {
            "mode": "single_model",
            "model": winner["model"],
            "reason": "smallest download that passed extraction, match, explanation, and figure-check bars",
        }

    extractors = [r for r in scored if r.get("passed_extraction")]
    explainers = [r for r in scored if r.get("passed_explanation_role")]
    if extractors and explainers:
        extractor = min(extractors, key=lambda r: (r.get("size_bytes") is None, r.get("size_bytes") or 10**18))
        explainer = min(explainers, key=lambda r: (r.get("size_bytes") is None, r.get("size_bytes") or 10**18))
        return {
            "mode": "split_roles",
            "extractor": extractor["model"],
            "explainer": explainer["model"],
            "reason": "no single model passed every role; smallest extractor plus smallest explainer/judge pair",
        }

    if scored:
        best = max(
            scored,
            key=lambda r: (
                r["golden"]["mean_extraction"],
                r["golden"]["match_hits"],
                r["golden"]["mean_explanation_quality"] or 0.0,
            ),
        )
        return {
            "mode": "no_passer",
            "best_effort": best["model"],
            "reason": "no candidate met the bars; not selecting a silent tiny default",
        }

    return {"mode": "no_results", "reason": "no model was scored"}


def render_markdown(report: dict) -> str:
    lines = [
        "# Local model eval",
        "",
        f"Generated: {report['generated_at']}",
        f"Judge: `{report['judge_model']}`",
        "",
        "| Model | Size MB | Parse | Extract | Match | Explain | Figures | p50 s | Proc | Pass |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for row in report["models"]:
        if row.get("status") != "scored":
            lines.append(
                f"| `{row['model']}` | — | — | — | — | — | — | — | — | {row.get('status')}: {row.get('error', '')} |"
            )
            continue
        g = row["golden"]
        size_mb = f"{row['size_bytes'] / (1024 * 1024):.0f}" if row.get("size_bytes") else "—"
        explain = "—" if g["mean_explanation_quality"] is None else f"{g['mean_explanation_quality']:.2f}"
        p50 = "—" if g["latency_p50_s"] is None else f"{g['latency_p50_s']:.2f}"
        proc = row.get("processor") or "—"
        lines.append(
            f"| `{row['model']}` | {size_mb} | {g['json_parse_rate']:.0%} | {g['mean_extraction']:.2f} | "
            f"{g['match_hits']}/{g['match_total']} | {explain} | "
            f"{'yes' if g['figure_check_pass'] else 'no'} | {p50} | {proc} | "
            f"{'yes' if row['passed_all_roles'] else 'no'} |"
        )
    winner = report["selection"]
    lines.extend(["", "## Selection", "", f"- Mode: `{winner['mode']}`", f"- Reason: {winner['reason']}"])
    if winner.get("model"):
        lines.append(f"- Model: `{winner['model']}`")
    if winner.get("extractor"):
        lines.append(f"- Extractor: `{winner['extractor']}`")
        lines.append(f"- Explainer: `{winner['explainer']}`")
    if winner.get("best_effort"):
        lines.append(f"- Best effort (not selected): `{winner['best_effort']}`")
    lines.extend(["", "Hard-slice scores are in the JSON report; they are not a production-accuracy claim.", ""])
    return "\n".join(lines)


def run_sweep(models: list[str], judge_model: str, pull: bool) -> dict:
    load_project_env(PROJECT_ROOT)
    installed = ollama_tags()
    pos = {po.po_number: po for po in load_purchase_orders()}
    grns = {grn.po_number: grn for grn in load_goods_receipts()}
    golden = readable_cases(load_golden_cases())
    hard = load_hard_eval_cases()

    judge_installed = resolve_installed_name(judge_model, installed)
    if judge_installed is None:
        if pull:
            ok, message = pull_model(judge_model)
            if not ok:
                raise RuntimeError(f"Could not pull judge model {judge_model}: {message}")
            installed = ollama_tags()
            judge_installed = resolve_installed_name(judge_model, installed)
        if judge_installed is None:
            raise RuntimeError(f"Judge model {judge_model} is not installed. Run: ollama pull {judge_model}")

    judge_llm = OllamaClient(model=judge_installed)
    model_reports = []

    for requested in models:
        print(f"Scoring {requested} ...", flush=True)
        report: dict = {"model": requested, "status": "pending"}
        if is_openvino_model(requested):
            # NPU compiles need host RAM. Unload any leftover Ollama models first,
            # including the frozen judge, then reload the judge after the NPU run.
            try:
                loaded = subprocess.run(["ollama", "ps"], check=False, capture_output=True, text=True, timeout=15)
                for name in loaded_ollama_model_names(loaded.stdout):
                    subprocess.run(["ollama", "stop", name], check=False, capture_output=True, text=True, timeout=30)
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
            model_dir = openvino_model_dir(requested)
            if not model_dir.exists():
                report.update({"status": "skipped", "error": f"OpenVINO model dir missing: {model_dir}"})
                model_reports.append(report)
                continue
            resolved = str(model_dir)
            llm = OpenVINOClient(model=resolved, device=os.environ.get("LOCAL_DEVICE", "NPU"))
            try:
                llm.complete(system="Reply with the word ok.", user="ok")
            except LLMCallError as e:
                report.update({"status": "error", "error": str(e)})
                model_reports.append(report)
                continue
        else:
            resolved = resolve_installed_name(requested, installed)
            if resolved is None and pull:
                ok, message = pull_model(requested)
                if not ok:
                    report.update({"status": "skipped", "error": message})
                    model_reports.append(report)
                    continue
                installed = ollama_tags()
                resolved = resolve_installed_name(requested, installed)
            if resolved is None:
                report.update({"status": "skipped", "error": "not installed; re-run with --pull"})
                model_reports.append(report)
                continue
            llm = OllamaClient(model=resolved)
        try:
            golden_summary = evaluate_cases(golden, llm=llm, judge_llm=judge_llm, pos=pos, grns=grns)
            hard_summary = evaluate_cases(hard, llm=llm, judge_llm=judge_llm, pos=pos, grns=grns)
        except (LLMCallError, httpx.HTTPError) as e:
            report.update({"status": "error", "error": str(e)})
            model_reports.append(report)
            continue

        processor = None
        if not is_openvino_model(requested):
            # Report whichever processor Ollama actually used -- never assume GPU.
            # This machine enables the Arc iGPU (OLLAMA_IGPU_ENABLE/OLLAMA_VULKAN),
            # but Ollama falls back to CPU transparently where no GPU backend
            # exists, and that's a supported, equally valid result to report.
            try:
                ps = subprocess.run(["ollama", "ps"], check=False, capture_output=True, text=True, timeout=15)
                processor = ollama_processor_for(resolved, ps.stdout)
            except (FileNotFoundError, subprocess.TimeoutExpired):
                processor = None

        size = model_size_bytes(requested if is_openvino_model(requested) else resolved, installed)
        passed_extraction = passes_extraction_bars(golden_summary)
        quality = golden_summary["mean_explanation_quality"]
        passed_explanation_role = (
            quality is not None
            and quality >= EXPLANATION_BAR
            and golden_summary["figure_check_pass"]
        )
        report.update(
            {
                "status": "scored",
                "resolved_model": resolved,
                "size_bytes": size,
                "processor": processor,
                "runtime": "openvino-npu" if is_openvino_model(requested) else "ollama",
                "golden": golden_summary,
                "hard": hard_summary,
                "passed_extraction": passed_extraction,
                "passed_explanation_role": passed_explanation_role,
                "passed_all_roles": passes_all_roles(golden_summary),
            }
        )
        model_reports.append(report)
        print(
            f"  {requested}: parse={golden_summary['json_parse_rate']:.0%} "
            f"extract={golden_summary['mean_extraction']:.2f} "
            f"match={golden_summary['match_hits']}/{golden_summary['match_total']} "
            f"pass={report['passed_all_roles']}",
            flush=True,
        )
        del llm
        gc.collect()

    selection = select_winner(model_reports)
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "judge_model": judge_installed,
        "bars": {
            "json_parse_rate": JSON_PARSE_BAR,
            "mean_extraction": EXTRACTION_BAR,
            "match": "all readable golden cases",
            "mean_explanation_quality": EXPLANATION_BAR,
            "figure_check": True,
        },
        "models": model_reports,
        "selection": selection,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep local Ollama models against the invoice golden set.")
    parser.add_argument("--models", nargs="*", default=None, help="Ollama tags and/or openvino:<dir> entries to score")
    parser.add_argument("--include-npu", action="store_true", help="Also score local OpenVINO models on Intel AI Boost")
    parser.add_argument("--judge-model", default=JUDGE_MODEL_DEFAULT)
    parser.add_argument("--pull", action="store_true", help="Pull missing models before scoring")
    parser.add_argument("--out-dir", default=str(EVAL_RESULTS_DIR))
    args = parser.parse_args(argv)

    models = list(args.models) if args.models is not None else list(DEFAULT_MODELS)
    if args.include_npu:
        for name in DEFAULT_NPU_MODELS:
            if name not in models:
                models.append(name)

    try:
        report = run_sweep(models=models, judge_model=args.judge_model, pull=args.pull)
    except Exception as e:
        print(f"eval_local failed: {e}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"{stamp}.json"
    md_path = out_dir / f"{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0 if report["selection"]["mode"] in ("single_model", "split_roles") else 2


if __name__ == "__main__":
    raise SystemExit(main())

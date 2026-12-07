"""Standalone general capability retention evaluator (GSM8K + MMLU-Pro + JSON-leak check).

Compares base and fine-tuned checkpoints against OpenAI-compatible endpoints without
requiring Halo training infrastructure locally.

Example:
  python -m ontology_etl.eval_general \
    --base-url http://localhost:8000/v1 \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --output-dir out/eval_general_base
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from ontology_etl.eval_vllm import _percentile, call_chat_completion, load_api_key

MULTIPLE_CHOICE_LETTERS = "ABCDEFGHIJ"
_CHOICE_LETTER = f"[{MULTIPLE_CHOICE_LETTERS}]"
_LETTER_LABEL = re.compile(rf"\(?({_CHOICE_LETTER})[).:]\s")

_MULTIPLE_CHOICE_PATTERNS = [
    re.compile(
        rf"(?i:final\s+answer)\s*:?\s*[(\[*]*({_CHOICE_LETTER})(?![A-Za-z])"
    ),
    re.compile(rf"(?i:answer\s+is)\s*:?\s*[(*]*({_CHOICE_LETTER})(?![A-Za-z])"),
    re.compile(rf"[\(\[]((?i:{_CHOICE_LETTER}))[\)\]]"),
    re.compile(rf"(?:^|\s)({_CHOICE_LETTER})[.):](?![A-Za-z])"),
    re.compile(rf"(?i:option|choice)\s+({_CHOICE_LETTER})(?![A-Za-z])"),
    re.compile(rf"^((?i:{_CHOICE_LETTER}))$"),
]

_GSM8K_SYSTEM_PROMPT = (
    "You are a helpful mathematical assistant. Solve the problem step by step "
    "and end your response with 'Final Answer: <number>'."
)

_EXAM_SYSTEM_PROMPT = (
    "You are taking an exam. Answer the question.\n\n"
    "For multiple-choice questions, clearly state your answer as a single letter from the "
    f"choices listed ({MULTIPLE_CHOICE_LETTERS[0]}-{MULTIPLE_CHOICE_LETTERS[-1]}).\n"
    "For open-ended questions, provide a concise, accurate answer.\n\n"
    "When ready, provide your final answer directly."
)

_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _normalize_numeric_str(raw: str) -> str:
    """Normalize numeric tokens from GSM8K answers/predictions cleanly."""
    cleaned = raw.strip().strip("*`").replace(",", "").replace("$", "").rstrip("%").strip()
    if not cleaned:
        return ""
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return cleaned
    if dec == dec.to_integral_value():
        return str(int(dec))
    text = format(dec, "f").rstrip("0").rstrip(".")
    return text or "0"


def _extract_last_boxed(text: str) -> str | None:
    """Return contents of the rightmost \\boxed{...} block matching balanced braces."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def _extract_number_or_norm(raw: str) -> str | None:
    stripped = raw.strip().strip("*`").strip()
    if not stripped:
        return None
    # Unwrap simple LaTeX text wrappers inside boxed answers if present.
    text_match = re.fullmatch(r"\\text\{(.*)\}", stripped)
    if text_match:
        stripped = text_match.group(1).strip()
    matches = _NUMBER_RE.findall(stripped)
    if matches:
        return _normalize_numeric_str(matches[-1])
    norm = _normalize_numeric_str(stripped)
    return norm or None


def parse_gsm8k_gold(answer_text: str) -> str:
    """Extract and normalize the gold final value after `####` from a GSM8K answer."""
    if "####" in answer_text:
        tail = answer_text.rsplit("####", 1)[1]
    else:
        tail = answer_text
    return _normalize_numeric_str(tail)


def extract_gsm8k_prediction(text: str) -> str | None:
    """Extract predicted final value using priority: boxed > Final Answer > #### > last number."""
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        val = _extract_number_or_norm(boxed)
        if val is not None:
            return val

    final_matches = re.findall(r"(?i:final\s+answer)\s*:?\s*(.+)", text)
    if final_matches:
        val = _extract_number_or_norm(final_matches[-1])
        if val is not None:
            return val

    hash_matches = re.findall(r"####\s*(.+)", text)
    if hash_matches:
        val = _extract_number_or_norm(hash_matches[-1])
        if val is not None:
            return val

    num_matches = _NUMBER_RE.findall(text)
    if num_matches:
        return _normalize_numeric_str(num_matches[-1])
    return None


def grade_gsm8k(prediction_text: str, gold_answer_text: str) -> tuple[bool, str | None, str]:
    """Compare predicted numeric answer against gold GSM8K answer."""
    gold = parse_gsm8k_gold(gold_answer_text)
    pred = extract_gsm8k_prediction(prediction_text)
    if pred is None or not gold:
        return False, pred, gold
    try:
        return Decimal(pred) == Decimal(gold), pred, gold
    except InvalidOperation:
        return pred == gold, pred, gold


def render_mc_choices(choices: list[Any]) -> str:
    """Format A-J multiple-choice lines cleanly without double-labeling."""
    if len(choices) > len(MULTIPLE_CHOICE_LETTERS):
        raise ValueError(f"Expected at most {len(MULTIPLE_CHOICE_LETTERS)} choices, got {len(choices)}")
    lines = []
    for letter, choice in zip(MULTIPLE_CHOICE_LETTERS, choices, strict=False):
        text = str(choice)
        label = _LETTER_LABEL.match(text)
        lines.append(text if label is not None and label.group(1) == letter else f"{letter}. {text}")
    return "\n".join(lines)


def _normalize_expected_mc_letter(answer: Any) -> str:
    if isinstance(answer, int) and not isinstance(answer, bool):
        if 0 <= answer < len(MULTIPLE_CHOICE_LETTERS):
            return MULTIPLE_CHOICE_LETTERS[answer]
        raise ValueError(f"Out-of-range choice index: {answer}")
    letter = str(answer).strip().upper()
    if len(letter) == 1 and letter in MULTIPLE_CHOICE_LETTERS:
        return letter
    raise ValueError(f"Invalid multiple-choice answer label: {answer!r}")


def extract_mc_letter(text: str) -> str | None:
    """Extract A-J choice letter using strict patterns (never a naive startswith fallback)."""
    pred = text.strip()
    if not pred:
        return None
    for pattern in _MULTIPLE_CHOICE_PATTERNS:
        match = pattern.search(pred)
        if match:
            return match.group(1).upper()
    return None


def grade_mc_answer(prediction_text: str, expected_letter: Any) -> tuple[bool, str | None]:
    """Grade a multiple-choice response against an expected A-J letter (or 0-based index)."""
    exp = _normalize_expected_mc_letter(expected_letter)
    pred = extract_mc_letter(prediction_text)
    return (pred == exp if pred is not None else False), pred


def detect_json_schema_leak(text: str) -> bool:
    """Flag responses that collapse into JSON or emit Ontology ETL schema keys."""
    stripped = text.strip()
    lower = stripped.lower()
    if stripped.startswith("{") or lower.startswith("```json"):
        return True
    has_entities_and_facts = '"entities"' in stripped and '"facts"' in stripped
    return has_entities_and_facts or '"acl_scope"' in stripped


def stratified_sample_mmlu_pro(rows: list[dict[str, Any]], per_category: int = 10) -> list[dict[str, Any]]:
    """Deterministically select the first `per_category` rows per sorted category."""
    if per_category <= 0:
        return []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        cat = str(row.get("category") or "unknown")
        grouped.setdefault(cat, []).append(row)
    selected: list[dict[str, Any]] = []
    for cat in sorted(grouped):
        selected.extend(grouped[cat][:per_category])
    return selected


def load_hf_general_slices(
    *, gsm8k_limit: int = 100, mmlu_per_category: int = 10
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load deterministic public slices of GSM8K and MMLU-Pro using Hugging Face datasets."""
    from datasets import load_dataset

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_rows = [dict(gsm_ds[i]) for i in range(min(gsm8k_limit, len(gsm_ds)))]

    mmlu_ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    mmlu_all = [dict(row) for row in mmlu_ds]
    mmlu_rows = stratified_sample_mmlu_pro(mmlu_all, per_category=mmlu_per_category)
    return gsm_rows, mmlu_rows


def _build_gsm8k_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _GSM8K_SYSTEM_PROMPT},
        {"role": "user", "content": str(row["question"])},
    ]


def _build_mmlu_pro_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    choices = row.get("options") if "options" in row else row.get("choices", [])
    rendered_choices = render_mc_choices(list(choices))
    user_text = f"{row['question']}\n\n{rendered_choices}"
    return [
        {"role": "system", "content": _EXAM_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def _aggregate_task_records(
    records: list[dict[str, Any]], *, wall_seconds: float, group_key: str | None = None
) -> dict[str, Any]:
    n = len(records)
    correct_count = sum(1 for rec in records if rec["correct"])
    leak_count = sum(1 for rec in records if rec["json_leak"])
    error_count = sum(1 for rec in records if rec["error"] is not None)
    latencies = sorted(float(rec["latency_s"]) for rec in records)
    prompt_tokens = sum(int(rec["prompt_tokens"]) for rec in records)
    completion_tokens = sum(int(rec["completion_tokens"]) for rec in records)

    summary: dict[str, Any] = {
        "count": n,
        "correct": correct_count,
        "accuracy": (correct_count / n) if n else 0.0,
        "json_leak_count": leak_count,
        "json_leak_rate": (leak_count / n) if n else 0.0,
        "error_count": error_count,
        "wall_seconds": wall_seconds,
        "p50_latency_s": _percentile(latencies, 0.50),
        "p95_latency_s": _percentile(latencies, 0.95),
        "avg_prompt_tokens": (prompt_tokens / n) if n else 0.0,
        "avg_completion_tokens": (completion_tokens / n) if n else 0.0,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
    }
    if group_key:
        by_group: dict[str, dict[str, Any]] = {}
        buckets: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            buckets.setdefault(str(rec.get(group_key) or "unknown"), []).append(rec)
        for name in sorted(buckets):
            items = buckets[name]
            hits = sum(1 for item in items if item["correct"])
            by_group[name] = {
                "count": len(items),
                "correct": hits,
                "accuracy": hits / len(items),
            }
        summary["per_category"] = by_group
    return summary


def evaluate_general_benchmarks(
    *,
    base_url: str,
    api_key: str,
    model: str,
    gsm8k_rows: list[dict[str, Any]],
    mmlu_pro_rows: list[dict[str, Any]],
    workers: int = 16,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run GSM8K and MMLU-Pro evaluations and aggregate accuracy + leak diagnostics."""

    def _run_gsm_item(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            raw_text, p_toks, c_toks, lat = call_chat_completion(
                _build_gsm8k_messages(row),
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
            )
            correct, pred, gold = grade_gsm8k(raw_text, str(row["answer"]))
            leak = detect_json_schema_leak(raw_text)
            error = None
        except Exception as exc:  # noqa: BLE001
            raw_text, p_toks, c_toks, lat = "", 0, 0, 0.0
            gold = parse_gsm8k_gold(str(row["answer"]))
            correct, pred, leak, error = False, None, False, str(exc)
        return idx, {
            "index": idx,
            "question": str(row["question"]),
            "gold": gold,
            "predicted": pred,
            "correct": correct,
            "json_leak": leak,
            "latency_s": lat,
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "error": error,
            "raw_output": raw_text,
        }

    def _run_mmlu_item(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        expected = _normalize_expected_mc_letter(row.get("answer", row.get("answer_index")))
        category = str(row.get("category") or "unknown")
        try:
            raw_text, p_toks, c_toks, lat = call_chat_completion(
                _build_mmlu_pro_messages(row),
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
            )
            correct, pred = grade_mc_answer(raw_text, expected)
            leak = detect_json_schema_leak(raw_text)
            error = None
        except Exception as exc:  # noqa: BLE001
            raw_text, p_toks, c_toks, lat = "", 0, 0, 0.0
            correct, pred, leak, error = False, None, False, str(exc)
        return idx, {
            "index": idx,
            "question_id": row.get("question_id", idx),
            "category": category,
            "gold": expected,
            "predicted": pred,
            "correct": correct,
            "json_leak": leak,
            "latency_s": lat,
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "error": error,
            "raw_output": raw_text,
        }

    gsm_by_idx: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_run_gsm_item, i, row) for i, row in enumerate(gsm8k_rows)]):
            idx, rec = fut.result()
            gsm_by_idx[idx] = rec
    gsm_wall = time.perf_counter() - t0
    gsm_records = [gsm_by_idx[i] for i in range(len(gsm8k_rows))]

    mmlu_by_idx: dict[int, dict[str, Any]] = {}
    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_run_mmlu_item, i, row) for i, row in enumerate(mmlu_pro_rows)]):
            idx, rec = fut.result()
            mmlu_by_idx[idx] = rec
    mmlu_wall = time.perf_counter() - t1
    mmlu_records = [mmlu_by_idx[i] for i in range(len(mmlu_pro_rows))]

    summary: dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        "seed": seed,
        "gsm8k": _aggregate_task_records(gsm_records, wall_seconds=gsm_wall),
        "mmlu_pro": _aggregate_task_records(mmlu_records, wall_seconds=mmlu_wall, group_key="category"),
    }
    return summary, gsm_records, mmlu_records


def format_general_summary_table(summary: dict[str, Any]) -> str:
    """Format a concise summary table for general capability evaluation."""
    gsm = summary["gsm8k"]
    mmlu = summary["mmlu_pro"]
    lines = [
        f"Model: {summary['model']} | Seed: {summary.get('seed', 42)}",
        "Benchmark     N     Accuracy   JSON Leak Rate   p50 Lat (s)",
        "-----------------------------------------------------------",
        f"GSM8K       {gsm['count']:>3}     {gsm['accuracy']:>7.4f}          {gsm['json_leak_rate']:>7.4f}        {gsm['p50_latency_s']:>6.2f}",
        f"MMLU-Pro    {mmlu['count']:>3}     {mmlu['accuracy']:>7.4f}          {mmlu['json_leak_rate']:>7.4f}        {mmlu['p50_latency_s']:>6.2f}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", ""))
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--gsm8k-limit", type=int, default=100)
    parser.add_argument("--mmlu-per-category", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.base_url:
        raise ValueError("Provide --base-url or set VLLM_SERVER_URL")

    api_key = load_api_key(args.api_key_env, args.env_file)
    gsm_rows, mmlu_rows = load_hf_general_slices(
        gsm8k_limit=args.gsm8k_limit,
        mmlu_per_category=args.mmlu_per_category,
    )
    summary, gsm_records, mmlu_records = evaluate_general_benchmarks(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        gsm8k_rows=gsm_rows,
        mmlu_pro_rows=mmlu_rows,
        workers=args.workers,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "predictions_gsm8k.jsonl").write_text(
        "".join(json.dumps(rec) + "\n" for rec in gsm_records)
    )
    (args.output_dir / "predictions_mmlu_pro.jsonl").write_text(
        "".join(json.dumps(rec) + "\n" for rec in mmlu_records)
    )
    sys.stdout.write(format_general_summary_table(summary) + "\n")


if __name__ == "__main__":
    main()

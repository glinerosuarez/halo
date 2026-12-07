"""Standalone OpenAI-compatible evaluation and throughput benchmark runner for Ontology ETL.

Works against local/HF/Modal vLLM (`VLLM_SERVER_URL`), Baseten endpoints, or Nebius baselines.

Example:
  python -m ontology_etl.eval_vllm \
    --episodes data/v1_corpus/eval_unseen_episodes.jsonl \
    --base-url http://localhost:8000/v1 \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --seeds 42,43,44 \
    --output-dir out/eval_base
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ontology_etl.prompts import build_extraction_messages, build_few_shot_extraction_messages
from ontology_etl.schema import RenderedEpisode
from ontology_etl.verifier import VerificationResult, verify_episode

_QUALITY_FIELDS = (
    "schema_valid",
    "entity_precision",
    "entity_recall",
    "entity_f1",
    "fact_precision",
    "fact_recall",
    "fact_f1",
    "temporal_accuracy",
    "provenance_grounding_rate",
    "evidence_set_accuracy",
    "acl_accuracy",
    "critical_acl_leak_rate",
    "acl_over_restriction_rate",
    "hallucinated_fact_rate",
    "safe_ex",
    "composite_reward",
)


def resolve_episodes_path(
    episodes: Path | None,
    *,
    hf_dataset: str | None = None,
    hf_filename: str = "artifacts/eval_unseen_episodes.jsonl",
) -> Path:
    """Resolve an episodes JSONL path from disk or Hugging Face dataset artifact."""
    if episodes is not None and episodes.exists():
        return episodes
    if hf_dataset:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=hf_dataset, filename=hf_filename, repo_type="dataset"))
    raise ValueError("Provide an existing --episodes file or --hf-dataset")


def load_episodes(path: Path, *, limit: int | None = None) -> list[RenderedEpisode]:
    """Load RenderedEpisode records from JSONL."""
    episodes: list[RenderedEpisode] = []
    for line in path.read_text().splitlines():
        raw = line.strip()
        if not raw:
            continue
        payload = json.loads(raw)
        if "episode" in payload and isinstance(payload["episode"], dict):
            payload = payload["episode"]
        episodes.append(RenderedEpisode.model_validate(payload))
        if limit is not None and len(episodes) >= limit:
            break
    return episodes


def select_train_few_shot_exemplars(
    train_episodes_path: Path, count: int = 2
) -> list[tuple[str, str]]:
    """Deterministically pick `count` train-split exemplars with temporal, ACL, and multi-evidence coverage."""
    if count <= 0:
        raise ValueError("count must be positive")
    from ontology_etl.build_dataset import synthesize_target_json

    episodes = load_episodes(train_episodes_path)
    if any(ep.split != "train" for ep in episodes):
        raise ValueError(
            f"Refusing few-shot exemplars from non-train file {train_episodes_path}: all episodes must have split=='train'"
        )

    qualifying = [
        ep
        for ep in episodes
        if any(f.temporal_status == "SUPERSEDED" for f in ep.ground_truth.facts)
        and any(f.acl_scope in {"hr_restricted", "exec_confidential"} for f in ep.ground_truth.facts)
        and any(bool(f.supporting_evidence) for f in ep.ground_truth.facts)
    ]
    if len(qualifying) < count:
        raise ValueError(
            f"Found only {len(qualifying)} qualifying train exemplars in {train_episodes_path}; need {count}"
        )

    picked: list[RenderedEpisode] = []
    seen_industries: set[str] = set()
    for ep in qualifying:
        if len(picked) >= count:
            break
        if ep.org_chart.industry not in seen_industries:
            picked.append(ep)
            seen_industries.add(ep.org_chart.industry)
    for ep in qualifying:
        if len(picked) >= count:
            break
        if ep not in picked:
            picked.append(ep)

    return [
        (build_extraction_messages(ep.org_chart, ep.artifacts)[1]["content"], synthesize_target_json(ep))
        for ep in picked
    ]


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(pct * (len(sorted_values) - 1))))
    return sorted_values[idx]


def load_api_key(env_var: str, env_file: Path | None = None) -> str:
    """Read an API key from the environment first, then an optional local .env file."""
    key = os.environ.get(env_var, "").strip()
    if key:
        return key
    if env_file is not None and env_file.exists():
        prefix = f"{env_var}="
        for line in env_file.read_text().splitlines():
            if line.startswith(prefix):
                return line.partition("=")[2].strip().strip("\"'")
    return ""


def call_chat_completion(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str | None = None,
    timeout: int = 180,
) -> tuple[str, int, int, float]:
    """Call OpenAI-compatible /chat/completions and return (content, prompt_tokens, completion_tokens, latency_s)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    delay = 1.5
    for attempt in range(5):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            latency_s = time.perf_counter() - t0
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            return content, prompt_tokens, completion_tokens, latency_s
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {400, 401, 403, 404}:
                raise
            if attempt < 4:
                time.sleep(min(delay, 30.0))
                delay = min(delay * 2.0, 30.0)
    raise RuntimeError(f"Request failed after retries: {last_err}") from last_err


def aggregate_seed_records(records: list[dict[str, Any]], *, wall_seconds: float) -> dict[str, Any]:
    """Aggregate quality and inference latency/throughput metrics for one seed run."""
    n = len(records)
    quality_means: dict[str, float] = {}
    for field in _QUALITY_FIELDS:
        vals = [float(rec["verification"][field]) for rec in records]
        quality_means[field] = sum(vals) / n if n else 0.0

    latencies = sorted(float(rec["latency_s"]) for rec in records)
    prompt_tokens = [int(rec["prompt_tokens"]) for rec in records]
    completion_tokens = [int(rec["completion_tokens"]) for rec in records]
    total_completion_tokens = sum(completion_tokens)
    total_latency_s = sum(latencies)

    return {
        "episodes": n,
        "quality": quality_means,
        "performance": {
            "wall_seconds": wall_seconds,
            "p50_latency_s": _percentile(latencies, 0.50),
            "p95_latency_s": _percentile(latencies, 0.95),
            "mean_latency_s": (total_latency_s / n) if n else 0.0,
            "episodes_per_min": (n * 60.0 / wall_seconds) if wall_seconds > 0 else 0.0,
            "completion_tok_per_sec": (total_completion_tokens / wall_seconds) if wall_seconds > 0 else 0.0,
            "avg_prompt_tokens": (sum(prompt_tokens) / n) if n else 0.0,
            "avg_completion_tokens": (total_completion_tokens / n) if n else 0.0,
            "total_prompt_tokens": sum(prompt_tokens),
            "total_completion_tokens": total_completion_tokens,
        },
    }


def aggregate_across_seeds(seed_summaries: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Compute across-seed mean and sample std for quality and performance metrics."""
    summaries = list(seed_summaries.values())
    quality_agg: dict[str, dict[str, float]] = {}
    for field in _QUALITY_FIELDS:
        vals = [s["quality"][field] for s in summaries]
        quality_agg[field] = {
            "mean": statistics.mean(vals) if vals else 0.0,
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        }

    perf_keys = (
        "p50_latency_s",
        "p95_latency_s",
        "mean_latency_s",
        "episodes_per_min",
        "completion_tok_per_sec",
        "avg_prompt_tokens",
        "avg_completion_tokens",
    )
    perf_agg: dict[str, dict[str, float]] = {}
    for key in perf_keys:
        vals = [float(s["performance"][key]) for s in summaries]
        perf_agg[key] = {
            "mean": statistics.mean(vals) if vals else 0.0,
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        }

    return {"quality": quality_agg, "performance": perf_agg}


def evaluate_seed(
    episodes: list[RenderedEpisode],
    *,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    workers: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None = None,
    few_shot_exemplars: list[tuple[str, str]] | None = None,
    explicit_conventions: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one full evaluation pass across episodes for a given seed."""

    def _run_one(idx: int, episode: RenderedEpisode) -> tuple[int, dict[str, Any]]:
        if few_shot_exemplars is not None or explicit_conventions:
            messages = build_few_shot_extraction_messages(
                episode.org_chart,
                episode.artifacts,
                few_shot_exemplars or [],
                explicit_conventions=explicit_conventions,
            )
        else:
            messages = build_extraction_messages(episode.org_chart, episode.artifacts)
        try:
            call_kwargs: dict[str, Any] = {
                "base_url": base_url,
                "api_key": api_key,
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "seed": seed,
            }
            if reasoning_effort is not None:
                call_kwargs["reasoning_effort"] = reasoning_effort
            raw_text, p_toks, c_toks, lat = call_chat_completion(messages, **call_kwargs)
            verification: VerificationResult = verify_episode(raw_text, episode)
            error = None
        except Exception as exc:  # noqa: BLE001
            raw_text = ""
            p_toks = 0
            c_toks = 0
            lat = 0.0
            verification = VerificationResult(schema_valid=False, parse_error=str(exc), composite_reward=-1.0)
            error = str(exc)
        return idx, {
            "episode_id": episode.episode_id,
            "seed": seed,
            "latency_s": lat,
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "error": error,
            "raw_output": raw_text,
            "verification": verification.model_dump(),
        }

    t_start = time.perf_counter()
    results_by_idx: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, idx, ep) for idx, ep in enumerate(episodes)]
        for fut in as_completed(futures):
            idx, rec = fut.result()
            results_by_idx[idx] = rec
    wall_seconds = time.perf_counter() - t_start

    ordered = [results_by_idx[i] for i in range(len(episodes))]
    summary = aggregate_seed_records(ordered, wall_seconds=wall_seconds)
    return ordered, summary


def format_summary_table(summary: dict[str, Any]) -> str:
    """Render a concise human-readable metric summary table."""
    agg = summary["aggregate"]
    lines = [
        f"Model: {summary['model']} | Episodes: {summary['num_episodes']} | Seeds: {summary['seeds']}",
        "Metric                        Mean      Std",
        "---------------------------------------------",
    ]
    for field in (
        "schema_valid",
        "entity_f1",
        "fact_f1",
        "temporal_accuracy",
        "provenance_grounding_rate",
        "evidence_set_accuracy",
        "acl_accuracy",
        "critical_acl_leak_rate",
        "acl_over_restriction_rate",
        "safe_ex",
        "composite_reward",
    ):
        stat = agg["quality"][field]
        lines.append(f"{field:<28} {stat['mean']:>7.4f}  {stat['std']:>7.4f}")
    lines.append("---------------------------------------------")
    for key in ("p50_latency_s", "p95_latency_s", "episodes_per_min", "completion_tok_per_sec"):
        stat = agg["performance"][key]
        lines.append(f"{key:<28} {stat['mean']:>7.2f}  {stat['std']:>7.2f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=None)
    parser.add_argument("--hf-dataset", default=None)
    parser.add_argument("--hf-filename", default="artifacts/eval_unseen_episodes.jsonl")
    parser.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", ""))
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--few-shot-file", type=Path, default=None)
    parser.add_argument("--few-shot-count", type=int, default=2)
    parser.add_argument("--explicit-conventions", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.base_url:
        raise ValueError("Provide --base-url or set VLLM_SERVER_URL")

    api_key = load_api_key(args.api_key_env, args.env_file)
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    episodes_path = resolve_episodes_path(
        args.episodes, hf_dataset=args.hf_dataset, hf_filename=args.hf_filename
    )
    episodes = load_episodes(episodes_path, limit=args.limit)
    few_shot_exemplars = (
        select_train_few_shot_exemplars(args.few_shot_file, count=args.few_shot_count)
        if args.few_shot_file is not None
        else None
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_summaries: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        records, seed_summary = evaluate_seed(
            episodes,
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            seed=seed,
            workers=args.workers,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            few_shot_exemplars=few_shot_exemplars,
            explicit_conventions=args.explicit_conventions,
        )
        seed_summaries[seed] = seed_summary
        (args.output_dir / f"predictions_seed_{seed}.jsonl").write_text(
            "".join(json.dumps(rec) + "\n" for rec in records)
        )

    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "num_episodes": len(episodes),
        "seeds": seeds,
        "per_seed": {str(k): v for k, v in seed_summaries.items()},
        "aggregate": aggregate_across_seeds(seed_summaries),
    }
    if args.few_shot_file is not None or args.explicit_conventions:
        summary["few_shot_count"] = len(few_shot_exemplars or [])
        summary["explicit_conventions"] = bool(args.explicit_conventions)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(format_summary_table(summary) + "\n")


if __name__ == "__main__":
    main()

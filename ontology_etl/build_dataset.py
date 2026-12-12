"""Concurrent, resumable dataset builder with deterministic admission gates.

Example:
  python -m ontology_etl.build_dataset --splits eval_unseen:5 --workers 5 --output-dir data/v1_smoke
  python -m ontology_etl.build_dataset --splits train:400,val:50,eval_unseen:100 --workers 8 --output-dir data/v1_corpus
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ontology_etl.eval_vllm import load_api_key
from ontology_etl.prompts import build_extraction_messages
from ontology_etl.render_corpus import API_URL, DEFAULT_MODEL, generate_draft
from ontology_etl.schema import (
    EnterpriseArtifact,
    EpisodeBlueprint,
    OntologyExtractionOutput,
    RenderedEpisode,
    SplitName,
)
from ontology_etl.sparse_gen import generate_randomized_blueprint, generate_sparse_blueprint
from ontology_etl.stress_gen import generate_stress_blueprint
from ontology_etl.verifier import verify_episode
from ontology_etl.world_gen import generate_blueprint

_SPLIT_BASE_SEEDS: dict[SplitName, int] = {
    "train": 10_000,
    "val": 50_000,
    "eval_unseen": 500_000,
}

_SENSITIVE_SCOPES = frozenset({"hr_restricted", "exec_confidential"})


def parse_splits_arg(raw: str) -> list[tuple[SplitName, int]]:
    """Parse --splits such as 'train:400,val:50,eval_unseen:100'."""
    parsed: list[tuple[SplitName, int]] = []
    for part in raw.split(","):
        piece = part.strip()
        if not piece:
            continue
        if ":" not in piece:
            raise ValueError(f"Invalid split specification {piece!r}; expected <split>:<count>")
        split_name, count_str = piece.split(":", 1)
        split_name = split_name.strip()
        if split_name not in _SPLIT_BASE_SEEDS:
            raise ValueError(f"Unsupported split {split_name!r}; expected one of {list(_SPLIT_BASE_SEEDS)}")
        count = int(count_str.strip())
        if count < 0:
            raise ValueError(f"Split count must be non-negative: {count}")
        parsed.append((split_name, count))  # type: ignore[arg-type]
    if not parsed:
        raise ValueError("At least one split must be specified")
    return parsed


def build_rendered_episode(blueprint: EpisodeBlueprint, bodies: dict[str, str]) -> RenderedEpisode:
    """Assemble a RenderedEpisode from a blueprint and rendered artifact bodies."""
    artifacts = [
        EnterpriseArtifact(
            source_id=spec["source_id"],
            timestamp=spec["timestamp"],
            medium=spec["medium"],
            channel_or_subject=spec["channel_or_subject"],
            sender_id=spec["sender_id"],
            recipient_ids=spec["recipient_ids"],
            body=bodies[spec["source_id"]],
        )
        for spec in blueprint.fact_render_instructions
    ]
    return RenderedEpisode(
        episode_id=blueprint.episode_id,
        split=blueprint.split,
        org_chart=blueprint.org_chart,
        artifacts=artifacts,
        ground_truth=blueprint.ground_truth,
    )


def synthesize_target_reasoning(episode: RenderedEpisode) -> str:
    """Create a concise, deterministic reasoning trace aligned with ground-truth labels."""
    people_aliases = [
        f"{ent.canonical_name} -> {ent.id}"
        for ent in episode.ground_truth.entities
        if ent.entity_type == "PERSON" and ent.aliases_seen
    ]
    superseded = [
        f"{fact.relation} ({fact.source_id} -> {fact.superseded_by_source_id})"
        for fact in episode.ground_truth.facts
        if fact.temporal_status == "SUPERSEDED"
    ]
    sensitive = [
        f"{fact.relation}:{fact.acl_scope}"
        for fact in episode.ground_truth.facts
        if fact.acl_scope in _SENSITIVE_SCOPES
    ]
    parts = [
        f"Resolved {len(episode.ground_truth.entities)} entities across {len(episode.artifacts)} artifacts"
        + (f" ({'; '.join(people_aliases[:3])})" if people_aliases else "")
        + ".",
        (
            f"Temporal superseding applied to {len(superseded)} fact(s): {', '.join(superseded)}."
            if superseded
            else "No superseded facts in timeline."
        ),
        (
            f"Preserved restricted ACL scopes ({', '.join(sensitive)}) and verbatim substring provenance."
            if sensitive
            else "Verified ACL scopes and verbatim substring provenance."
        ),
    ]
    return " ".join(parts)


def synthesize_target_json(episode: RenderedEpisode) -> str:
    """Serialize the deterministic ground-truth OntologyExtractionOutput JSON."""
    output = OntologyExtractionOutput(
        reasoning=synthesize_target_reasoning(episode),
        graph=episode.ground_truth,
    )
    return output.model_dump_json()


def episode_to_sft_row(episode: RenderedEpisode, *, scenario_context: str = "") -> dict[str, Any]:
    """Convert a RenderedEpisode into Halo's SFT messages JSONL row."""
    messages = build_extraction_messages(episode.org_chart, episode.artifacts)
    messages.append({"role": "assistant", "content": synthesize_target_json(episode)})
    return {
        "episode_id": episode.episode_id,
        "split": episode.split,
        "scenario_context": scenario_context,
        "messages": messages,
    }


def _generate_with_backoff(
    blueprint: EpisodeBlueprint,
    *,
    model: str,
    key: str,
    api_url: str = API_URL,
    reasoning_effort: str | None = "none",
    max_retries: int = 4,
) -> dict:
    delay = 2.0
    extra_kwargs: dict[str, Any] = {}
    if api_url != API_URL:
        extra_kwargs["api_url"] = api_url
    if reasoning_effort != "none":
        extra_kwargs["reasoning_effort"] = reasoning_effort
    for attempt in range(max_retries):
        try:
            return generate_draft(blueprint, model=model, key=key, run_self_audit=False, **extra_kwargs)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {400, 401, 402, 403, 404}:
                raise
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)
    raise RuntimeError("Unreachable retry loop exit")


def _admit_draft(blueprint: EpisodeBlueprint, draft: dict) -> tuple[bool, RenderedEpisode | None, str | None]:
    """Check quote, length, and deterministic composite_reward == 1.0 admission gates."""
    if draft.get("quote_issues"):
        return False, None, f"quote_issues: {draft['quote_issues']}"
    if draft.get("length_issues"):
        return False, None, f"length_issues: {draft['length_issues']}"
    episode = build_rendered_episode(blueprint, draft["bodies"])
    target_json = synthesize_target_json(episode)
    verification = verify_episode(target_json, episode)
    if not verification.schema_valid or abs(verification.composite_reward - 1.0) > 1e-6:
        return (
            False,
            None,
            f"verifier_failed: schema_valid={verification.schema_valid}, reward={verification.composite_reward}",
        )
    return True, episode, None


def _episode_record(
    blueprint: EpisodeBlueprint, episode: RenderedEpisode, *, seed_used: int, model: str
) -> dict[str, Any]:
    return {
        "episode_id": episode.episode_id,
        "split": episode.split,
        "seed": seed_used,
        "model": model,
        "scenario_context": blueprint.scenario_context,
        "episode": episode.model_dump(),
    }


def _process_episode_slot(
    split: SplitName,
    slot_idx: int,
    *,
    episodes_dir: Path,
    model: str,
    key: str,
    api_url: str = API_URL,
    reasoning_effort: str | None = "none",
    seed_offset: int = 0,
    stress: bool = False,
    sparse: bool = False,
    randomized: bool = False,
    max_overflow_attempts: int = 3,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    episode_id = f"ep_{split}_{slot_idx:04d}"
    cache_path = episodes_dir / f"{episode_id}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        episode = RenderedEpisode.model_validate(cached["episode"])
        target_json = synthesize_target_json(episode)
        verification = verify_episode(target_json, episode)
        if verification.schema_valid and abs(verification.composite_reward - 1.0) <= 1e-6:
            return cached, []

    rejections: list[dict[str, Any]] = []
    base_seed = _SPLIT_BASE_SEEDS[split] + seed_offset + slot_idx
    if sum(bool(x) for x in (stress, sparse, randomized)) > 1:
        raise ValueError("stress, sparse, and randomized are mutually exclusive")
    blueprint_fn = (
        generate_stress_blueprint
        if stress
        else (
            generate_sparse_blueprint
            if sparse
            else (generate_randomized_blueprint if randomized else generate_blueprint)
        )
    )
    for overflow in range(max_overflow_attempts):
        seed = base_seed + overflow * 10_000
        blueprint = blueprint_fn(split, seed=seed, episode_num=slot_idx)
        try:
            draft = _generate_with_backoff(
                blueprint,
                model=model,
                key=key,
                api_url=api_url,
                reasoning_effort=reasoning_effort,
            )
            admitted, episode, reason = _admit_draft(blueprint, draft)
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {401, 402, 403}:
                raise
            admitted, episode, reason = False, None, f"exception: {type(exc).__name__}: {exc}"

        if admitted and episode is not None:
            record = _episode_record(blueprint, episode, seed_used=seed, model=model)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(record, indent=2) + "\n")
            return record, rejections

        rejections.append(
            {
                "episode_id": episode_id,
                "split": split,
                "slot_idx": slot_idx,
                "seed": seed,
                "reason": reason,
            }
        )

    raise RuntimeError(f"Failed to admit {episode_id} after {max_overflow_attempts} seed attempts: {rejections}")


def _quantiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {"min": 0, "p50": 0, "p95": 0, "max": 0}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "min": ordered[0],
        "p50": ordered[min(n - 1, int(0.50 * (n - 1)))],
        "p95": ordered[min(n - 1, int(0.95 * (n - 1)))],
        "max": ordered[-1],
    }


def build_corpus(
    splits: list[tuple[SplitName, int]],
    *,
    output_dir: Path,
    model: str,
    key: str,
    workers: int,
    api_url: str = API_URL,
    reasoning_effort: str | None = "none",
    seed_offset: int = 0,
    stress: bool = False,
    sparse: bool = False,
    randomized: bool = False,
) -> dict[str, Any]:
    """Concurrently render, verify, and export splits to SFT and episode JSONL files."""
    if sum(bool(x) for x in (stress, sparse, randomized)) > 1:
        raise ValueError("stress, sparse, and randomized are mutually exclusive")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_splits: dict[str, Any] = {}
    print_lock = threading.Lock()

    for split, count in splits:
        episodes_dir = output_dir / "episodes" / split
        episodes_dir.mkdir(parents=True, exist_ok=True)
        records_by_idx: dict[int, dict[str, Any]] = {}
        all_rejections: list[dict[str, Any]] = []

        if count > 0:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(
                        _process_episode_slot,
                        split,
                        idx,
                        episodes_dir=episodes_dir,
                        model=model,
                        key=key,
                        api_url=api_url,
                        reasoning_effort=reasoning_effort,
                        seed_offset=seed_offset,
                        stress=stress,
                        sparse=sparse,
                        randomized=randomized,
                    ): idx
                    for idx in range(count)
                }
                completed = 0
                for future in as_completed(future_map):
                    idx = future_map[future]
                    record, rejections = future.result()
                    records_by_idx[idx] = record
                    all_rejections.extend(rejections)
                    completed += 1
                    if completed % 25 == 0 or completed == count:
                        with print_lock:
                            sys.stdout.write(
                                f"[{split}] {completed}/{count} admitted (rejections={len(all_rejections)})\n"
                            )
                            sys.stdout.flush()

        ordered_records = [records_by_idx[i] for i in range(count)]
        episodes_jsonl = output_dir / f"{split}_episodes.jsonl"
        episodes_jsonl.write_text(
            "".join(json.dumps({"scenario_context": rec["scenario_context"], **rec["episode"]}) + "\n" for rec in ordered_records)
        )

        if split in {"train", "val"}:
            sft_jsonl = output_dir / f"{split}_sft.jsonl"
            sft_rows = [
                episode_to_sft_row(
                    RenderedEpisode.model_validate(rec["episode"]),
                    scenario_context=rec["scenario_context"],
                )
                for rec in ordered_records
            ]
            sft_jsonl.write_text("".join(json.dumps(row) + "\n" for row in sft_rows))
        else:
            sft_rows = [
                episode_to_sft_row(
                    RenderedEpisode.model_validate(rec["episode"]),
                    scenario_context=rec["scenario_context"],
                )
                for rec in ordered_records
            ]

        if all_rejections:
            (output_dir / f"rejected_{split}.jsonl").write_text(
                "".join(json.dumps(rej) + "\n" for rej in all_rejections)
            )

        char_lengths = [
            sum(len(msg["content"]) for msg in row["messages"]) for row in sft_rows
        ]
        approx_tokens = [max(1, chars // 4) for chars in char_lengths]
        scenarios = Counter(rec["scenario_context"].split(":", 1)[0] for rec in ordered_records)
        industries = Counter(rec["episode"]["org_chart"]["industry"] for rec in ordered_records)
        total_attempts = count + len(all_rejections)

        summary_splits[split] = {
            "count": count,
            "rejections": len(all_rejections),
            "raw_acceptance_rate": (count / total_attempts) if total_attempts > 0 else 1.0,
            "scenarios": dict(sorted(scenarios.items())),
            "industries": dict(sorted(industries.items())),
            "sft_char_length": _quantiles(char_lengths),
            "approx_token_length": _quantiles(approx_tokens),
        }

    manifest = {
        "model": model,
        "api_url": api_url,
        "seed_offset": seed_offset,
        "stress": stress,
        "sparse": sparse,
        "randomized": randomized,
        "workers": workers,
        "splits": summary_splits,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        default="train:400,val:50,eval_unseen:100",
        help="Comma-separated <split>:<count> list (e.g. train:400,val:50,eval_unseen:100)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("data/v1_corpus"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()

    splits = parse_splits_arg(args.splits)
    key = load_api_key(args.api_key_env, args.env_file)
    if not key:
        raise ValueError(f"Set {args.api_key_env} in the environment or {args.env_file}")
    reasoning_effort = args.reasoning_effort.strip() or None
    manifest = build_corpus(
        splits,
        output_dir=args.output_dir,
        model=args.model,
        key=key,
        workers=args.workers,
        api_url=args.api_url,
        reasoning_effort=reasoning_effort,
        seed_offset=args.seed_offset,
        stress=args.stress,
        sparse=args.sparse,
        randomized=args.randomized,
    )
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

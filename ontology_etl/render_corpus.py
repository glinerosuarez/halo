"""Draft seeded ontology episodes with Nebius Token Factory for manual review.

Example: python -m ontology_etl.render_corpus --split train --count 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

from ontology_etl.prompts import build_nebius_audit_prompt, build_nebius_render_prompt
from ontology_etl.schema import EpisodeBlueprint, SplitName
from ontology_etl.world_gen import generate_blueprint

API_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
RENDER_VERSION = 17


def load_nebius_key(env_file: Path) -> str:
    """Read the environment first, then a local ignored .env assignment."""
    key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if key:
        return key
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("NEBIUS_API_KEY="):
                return line.partition("=")[2].strip().strip("\"'")
    raise ValueError("Set NEBIUS_API_KEY in the environment or the local .env file")


def request_completion(
    messages: list[dict[str, str]],
    *,
    model: str,
    key: str,
    max_tokens: int,
    temperature: float,
    timeout: int = 120,
    api_url: str = API_URL,
    reasoning_effort: str | None = "none",
) -> str:
    """Call OpenAI-compatible chat completions and return one complete JSON text response."""
    import time
    import urllib.error

    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    delay = 1.5
    last_err: Exception | None = None
    for attempt in range(3):
        request = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.load(response)
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {400, 401, 402, 403, 404}:
                raise
            if attempt < 2:
                time.sleep(delay)
                delay *= 2.0
            else:
                raise
    else:
        raise RuntimeError(f"Renderer request failed: {last_err}") from last_err
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Renderer response was truncated")
    content = choice["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("Renderer returned no text content")
    return content


def parse_audit_response(
    blueprint: EpisodeBlueprint, response_text: str, *, source_ids: set[str] | None = None
) -> dict[str, list[str]]:
    """Parse a complete source-by-source audit with no omitted entries."""
    report = json.loads(response_text)
    expected = source_ids or {spec["source_id"] for spec in blueprint.fact_render_instructions}
    if not isinstance(report, dict) or set(report) != expected:
        raise ValueError("Audit must contain exactly the planned source IDs")
    findings = {}
    for source_id, item in report.items():
        claims = (
            item.get("unsupported_claims") if isinstance(item, dict) and set(item) == {"unsupported_claims"} else item
        )
        if not isinstance(claims, list) or any(not isinstance(claim, str) for claim in claims):
            raise ValueError(f"Invalid claim audit for {source_id}")
        findings[source_id] = claims
    return findings


def length_issues(blueprint: EpisodeBlueprint, bodies: dict[str, str]) -> dict[str, dict[str, int]]:
    """Report human-authored long-form artifacts far below their loose length target."""
    return {
        spec["source_id"]: {
            "target_words": spec["target_words"],
            "actual_words": len(bodies[spec["source_id"]].split()),
        }
        for spec in blueprint.fact_render_instructions
        if spec["medium"] in {"meeting_note", "call_transcript", "document"}
        and not spec["is_distractor"]
        and not spec["sender_id"].startswith("system:")
        and len(bodies[spec["source_id"]].split()) < 0.7 * spec["target_words"]
    }


def expand_short_bodies(
    blueprint: EpisodeBlueprint,
    bodies: dict[str, str],
    *,
    model: str,
    key: str,
    api_url: str = API_URL,
    reasoning_effort: str | None = "none",
) -> dict[str, str]:
    """Ask Nebius to expand only short long-form artifacts, preserving their exact evidence."""
    expanded = bodies.copy()
    for source_id in length_issues(blueprint, expanded):
        spec = next(item for item in blueprint.fact_render_instructions if item["source_id"] == source_id)
        for _ in range(2):
            try:
                raw = request_completion(
                    build_nebius_render_prompt(blueprint, source_ids={source_id}),
                    model=model,
                    key=key,
                    max_tokens=3072,
                    temperature=0.8,
                    api_url=api_url,
                    reasoning_effort=reasoning_effort,
                )
                parsed = json.loads(raw)
                if not isinstance(parsed, dict) or set(parsed) != {source_id}:
                    continue
                candidate = parsed[source_id]
                if not isinstance(candidate, str) or len(candidate.split()) <= len(expanded[source_id].split()):
                    continue
                if any(candidate.count(fact["evidence_quote"]) != 1 for fact in spec["facts"]):
                    continue
                expanded[source_id] = candidate
                if source_id not in length_issues(blueprint, expanded):
                    break
            except (ValueError, json.JSONDecodeError):
                continue
    return expanded


def repair_missing_quotes(
    blueprint: EpisodeBlueprint,
    bodies: dict[str, str],
    *,
    model: str,
    key: str,
    api_url: str = API_URL,
    reasoning_effort: str | None = "none",
) -> dict[str, str]:
    """Rerender only artifacts missing exact evidence, accepting complete replacements."""
    repaired = bodies.copy()
    for spec in blueprint.fact_render_instructions:
        source_id = spec["source_id"]
        quotes = [fact["evidence_quote"] for fact in spec["facts"]]
        if all(repaired[source_id].count(quote) == 1 for quote in quotes):
            continue
        for _ in range(2):
            messages = build_nebius_render_prompt(blueprint, source_ids={source_id})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"The previous {source_id} body paraphrased or repeated required evidence. Rewrite only "
                        f"{source_id} as a complete natural body. Include each exact evidence quote once: "
                        f"{json.dumps(quotes)}. Previous body for style and context: "
                        f"{json.dumps(repaired[source_id])}. Return only the JSON object."
                    ),
                }
            )
            try:
                parsed = json.loads(
                    request_completion(
                        messages,
                        model=model,
                        key=key,
                        max_tokens=3072,
                        temperature=0.5,
                        api_url=api_url,
                        reasoning_effort=reasoning_effort,
                    )
                )
            except (ValueError, json.JSONDecodeError):
                continue
            if not isinstance(parsed, dict) or set(parsed) != {source_id}:
                continue
            candidate = parsed[source_id]
            if not isinstance(candidate, str) or not candidate.strip():
                continue
            if all(candidate.count(quote) == 1 for quote in quotes) and source_id not in length_issues(
                blueprint, {**repaired, source_id: candidate}
            ):
                repaired[source_id] = candidate
                break
    return repaired


def generate_draft(
    blueprint: EpisodeBlueprint,
    *,
    model: str,
    key: str,
    run_self_audit: bool = True,
    api_url: str = API_URL,
    reasoning_effort: str | None = "none",
) -> dict:
    """Generate an auditable freeform draft without admitting it to the training corpus."""
    expected = {spec["source_id"] for spec in blueprint.fact_render_instructions}
    for attempt in range(3):
        try:
            raw = request_completion(
                build_nebius_render_prompt(blueprint),
                model=model,
                key=key,
                max_tokens=8192,
                temperature=0.8,
                api_url=api_url,
                reasoning_effort=reasoning_effort,
            )
            bodies = json.loads(raw)
            if (
                not isinstance(bodies, dict)
                or set(bodies) != expected
                or any(not isinstance(body, str) or not body.strip() for body in bodies.values())
            ):
                raise ValueError("Renderer must return one nonempty body per source ID")
            break
        except (json.JSONDecodeError, ValueError):
            if attempt == 2:
                raise
    bodies = expand_short_bodies(
        blueprint, bodies, model=model, key=key, api_url=api_url, reasoning_effort=reasoning_effort
    )
    bodies = repair_missing_quotes(
        blueprint, bodies, model=model, key=key, api_url=api_url, reasoning_effort=reasoning_effort
    )
    quote_issues = {
        spec["source_id"]: [
            fact["evidence_quote"]
            for fact in spec["facts"]
            if bodies[spec["source_id"]].count(fact["evidence_quote"]) != 1
        ]
        for spec in blueprint.fact_render_instructions
    }
    quote_issues = {source_id: quotes for source_id, quotes in quote_issues.items() if quotes}
    findings: dict[str, list[str]] | None = {} if not run_self_audit else None
    audit_error = None
    if run_self_audit:
        for _ in range(3):
            try:
                audit_raw = request_completion(
                    build_nebius_audit_prompt(blueprint, bodies),
                    model=model,
                    key=key,
                    max_tokens=2048,
                    temperature=0.0,
                    api_url=api_url,
                    reasoning_effort=reasoning_effort,
                )
                findings = parse_audit_response(blueprint, audit_raw)
                if any(
                    " ".join(claim.lower().split()) not in " ".join(bodies[source_id].lower().split())
                    for source_id, claims in findings.items()
                    for claim in claims
                ):
                    raise ValueError("Audit cited text absent from generated bodies")
                audit_error = None
                break
            except (ValueError, json.JSONDecodeError) as exc:
                findings = None
                audit_error = str(exc)
    return {
        "episode_id": blueprint.episode_id,
        "split": blueprint.split,
        "model": model,
        "review_status": "pending_manual_review",
        "blueprint": blueprint.model_dump(),
        "bodies": bodies,
        "quote_issues": quote_issues,
        "length_issues": length_issues(blueprint, bodies),
        "audit_findings": findings,
        "audit_error": audit_error,
    }


def validate_saved_draft(blueprint: EpisodeBlueprint, draft: dict, *, model: str) -> None:
    """Reject incomplete draft packets before a resumed run skips them."""
    expected = {spec["source_id"] for spec in blueprint.fact_render_instructions}
    if (
        not isinstance(draft, dict)
        or draft.get("episode_id") != blueprint.episode_id
        or draft.get("split") != blueprint.split
        or draft.get("model") != model
        or draft.get("review_status") != "pending_manual_review"
        or draft.get("blueprint") != blueprint.model_dump()
    ):
        raise ValueError(f"Saved draft metadata differs from current blueprint: {blueprint.episode_id}")
    bodies = draft.get("bodies")
    if (
        not isinstance(bodies, dict)
        or set(bodies) != expected
        or any(not isinstance(body, str) or not body.strip() for body in bodies.values())
    ):
        raise ValueError(f"Saved draft has incomplete bodies: {blueprint.episode_id}")
    quote_issues = {
        spec["source_id"]: [
            fact["evidence_quote"]
            for fact in spec["facts"]
            if bodies[spec["source_id"]].count(fact["evidence_quote"]) != 1
        ]
        for spec in blueprint.fact_render_instructions
    }
    quote_issues = {source_id: quotes for source_id, quotes in quote_issues.items() if quotes}
    if draft.get("quote_issues") != quote_issues:
        raise ValueError(f"Saved draft has stale quote review: {blueprint.episode_id}")
    if draft.get("length_issues") != length_issues(blueprint, bodies):
        raise ValueError(f"Saved draft has stale length review: {blueprint.episode_id}")
    if draft.get("audit_error") is not None or not isinstance(draft.get("audit_findings"), dict):
        raise ValueError(f"Saved draft has incomplete claim audit: {blueprint.episode_id}")
    findings = draft["audit_findings"]
    if set(findings) != expected or any(
        not isinstance(claims, list)
        or any(
            not isinstance(claim, str)
            or " ".join(claim.lower().split()) not in " ".join(bodies[source_id].lower().split())
            for claim in claims
        )
        for source_id, claims in findings.items()
    ):
        raise ValueError(f"Saved draft has invalid claim audit: {blueprint.episode_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "eval_unseen"), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed-base", type=int, help="First seed; defaults to a split-specific range")
    parser.add_argument("--output-dir", type=Path, default=Path("data/ontology_drafts_v17_deepseek"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--dry-run", action="store_true", help="Generate a blueprint and print request size without API calls"
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    split: SplitName = args.split
    seed_base = (
        args.seed_base
        if args.seed_base is not None
        else {
            "train": 1000,
            "val": 300000,
            "eval_unseen": 500000,
        }[split]
    )
    if args.dry_run:
        blueprint = generate_blueprint(split, seed_base, 0)
        prompt_chars = sum(len(m["content"]) for m in build_nebius_render_prompt(blueprint))
        sys.stdout.write(
            f"model={args.model} split={split} count={args.count} "
            f"first_episode={blueprint.episode_id} prompt_chars={prompt_chars}\n"
        )
        return

    key = load_nebius_key(Path(".env"))
    output_dir = args.output_dir / split
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "render_metadata.json"
    metadata = {
        "model": args.model,
        "seed_base": seed_base,
        "api_url": API_URL,
        "prompt_version": 22,
        "render_version": RENDER_VERSION,
    }
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != metadata:
            raise ValueError(
                f"Rendering settings differ from existing corpus: {metadata_path}. "
                "Use a new --output-dir to keep prompt versions separate."
            )
    else:
        if any(output_dir.glob("ep_*.json")):
            raise ValueError(f"Existing episodes have no render metadata: {output_dir}")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    for i in range(args.count):
        blueprint = generate_blueprint(split, seed_base + i, i)
        path = output_dir / f"{blueprint.episode_id}.draft.json"
        if path.exists():
            existing = json.loads(path.read_text())
            validate_saved_draft(blueprint, existing, model=args.model)
            sys.stdout.write(f"skip {path}\n")
            continue
        draft = generate_draft(blueprint, model=args.model, key=key)
        temp_path = path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(draft, indent=2) + "\n")
        temp_path.replace(path)
        sys.stdout.write(f"draft saved {path}\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

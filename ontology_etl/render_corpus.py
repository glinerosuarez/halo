"""Render seeded ontology episodes with Nebius Token Factory.

Example: python -m ontology_etl.render_corpus --split train --count 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from ontology_etl.prompts import build_nebius_render_prompt
from ontology_etl.render_styles import DISTRACTOR_BODIES, STYLE_TEMPLATES, build_approved_body
from ontology_etl.schema import EnterpriseArtifact, EpisodeBlueprint, RenderedEpisode, SplitName
from ontology_etl.world_gen import generate_blueprint

API_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
RENDER_VERSION = 1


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


def assemble_episode(blueprint: EpisodeBlueprint, response_text: str) -> RenderedEpisode:
    """Assemble approved text locally; reject any model-supplied prose or extra fields."""
    choices = json.loads(response_text)
    if not isinstance(choices, dict):
        raise ValueError("Renderer output must be a JSON object")

    specs = blueprint.fact_render_instructions
    expected = {spec["source_id"] for spec in specs}
    if set(choices) != expected:
        missing = sorted(expected - set(choices))
        extra = sorted(set(choices) - expected)
        raise ValueError(f"Source IDs differ: missing={missing}, extra={extra}")

    employees = {employee.id: employee for employee in blueprint.org_chart.employees}
    artifacts = []
    for spec in specs:
        source_id = spec["source_id"]
        choice = choices[source_id]
        if not isinstance(choice, dict):
            raise ValueError(f"Choice for {source_id} must be a JSON object")
        body = build_approved_body(spec, choice, employees)
        artifacts.append(
            EnterpriseArtifact(
                source_id=source_id,
                timestamp=spec["timestamp"],
                medium=spec["medium"],
                channel_or_subject=spec["channel_or_subject"],
                sender_id=spec["sender_id"],
                recipient_ids=spec["recipient_ids"],
                body=body,
            )
        )

    return RenderedEpisode(
        episode_id=blueprint.episode_id,
        split=blueprint.split,
        org_chart=blueprint.org_chart,
        artifacts=artifacts,
        ground_truth=blueprint.ground_truth,
    )


def verify_existing_episode(blueprint: EpisodeBlueprint, episode: RenderedEpisode) -> None:
    """Reject a saved episode that differs from the blueprint or approved surface forms."""
    if (
        episode.episode_id != blueprint.episode_id
        or episode.split != blueprint.split
        or episode.org_chart != blueprint.org_chart
        or episode.ground_truth != blueprint.ground_truth
    ):
        raise ValueError(f"Saved episode does not match blueprint: {blueprint.episode_id}")
    specs = {spec["source_id"]: spec for spec in blueprint.fact_render_instructions}
    artifacts = {artifact.source_id: artifact for artifact in episode.artifacts}
    if len(artifacts) != len(episode.artifacts) or set(artifacts) != set(specs):
        raise ValueError(f"Saved artifact IDs differ from blueprint: {blueprint.episode_id}")
    employees = {employee.id: employee for employee in blueprint.org_chart.employees}
    for source_id, spec in specs.items():
        artifact = artifacts[source_id]
        if any(
            getattr(artifact, field) != spec[field]
            for field in ("timestamp", "medium", "channel_or_subject", "sender_id", "recipient_ids")
        ):
            raise ValueError(f"Saved artifact metadata differs from blueprint: {source_id}")
        options = (
            ({"distractor": distractor_id} for distractor_id in DISTRACTOR_BODIES)
            if spec["is_distractor"]
            else ({"style": style_id} for style_id in STYLE_TEMPLATES[spec["medium"]])
        )
        if artifact.body not in {build_approved_body(spec, option, employees) for option in options}:
            raise ValueError(f"Saved artifact body is outside approved surface forms: {source_id}")


def request_render(blueprint: EpisodeBlueprint, *, model: str, key: str, timeout: int = 120) -> str:
    payload = {
        "model": model,
        "messages": build_nebius_render_prompt(blueprint),
        "response_format": {"type": "json_object"},
        "temperature": 0.7,
        "max_tokens": 512,
        "reasoning_effort": "none",
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Renderer response was truncated")
    content = choice["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("Renderer returned no text content")
    return content


def render_with_retries(blueprint: EpisodeBlueprint, *, model: str, key: str, attempts: int = 3) -> RenderedEpisode:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = request_render(blueprint, model=model, key=key)
            return assemble_episode(blueprint, response)
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            ValueError,
            KeyError,
            IndexError,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {400, 401, 403, 404}:
                break
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(
        f"Rendering {blueprint.episode_id} failed after {attempt + 1} attempt(s): {last_error}"
    ) from last_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "eval_unseen"), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed-base", type=int, help="First seed; defaults to a split-specific range")
    parser.add_argument("--output-dir", type=Path, default=Path("data/ontology_safe_v1"))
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
        "prompt_version": 5,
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
        path = output_dir / f"{blueprint.episode_id}.json"
        if path.exists():
            existing = RenderedEpisode.model_validate_json(path.read_text())
            verify_existing_episode(blueprint, existing)
            sys.stdout.write(f"skip {path}\n")
            continue
        episode = render_with_retries(blueprint, model=args.model, key=key)
        temp_path = path.with_suffix(".tmp")
        temp_path.write_text(episode.model_dump_json(indent=2) + "\n")
        temp_path.replace(path)
        sys.stdout.write(f"saved {path}\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

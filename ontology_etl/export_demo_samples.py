"""Export curated unseen-company demo episodes for the Lovable Sovereign Ontology ETL workbench.

Example:
  python -m ontology_etl.export_demo_samples \
    --input data/v1_corpus/eval_unseen_episodes.jsonl \
    --output specs/sovereign-ontology-etl/demo_samples.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ontology_etl.prompts import build_extraction_messages
from ontology_etl.schema import RenderedEpisode

_SENSITIVE_ACLS = {"hr_restricted", "exec_confidential"}


def _infer_scenario_name(payload: dict[str, Any], episode: RenderedEpisode) -> str:
    raw_ctx = str(payload.get("scenario_context") or "").strip()
    if raw_ctx:
        return raw_ctx.split(":", 1)[0].strip()
    op_ctx = episode.org_chart.profile.operating_context.lower()
    if "transition" in op_ctx or "departure" in op_ctx:
        return "leadership_transition"
    if "regulatory" in op_ctx or "compliance" in op_ctx:
        return "regulatory_hold"
    return "general"


def load_episode_rows(path: Path) -> list[tuple[RenderedEpisode, str]]:
    """Load RenderedEpisode records along with their scenario tag."""
    rows: list[tuple[RenderedEpisode, str]] = []
    for line in path.read_text().splitlines():
        raw = line.strip()
        if not raw:
            continue
        payload = json.loads(raw)
        if "episode" in payload and isinstance(payload["episode"], dict):
            payload = payload["episode"]
        episode = RenderedEpisode.model_validate(payload)
        rows.append((episode, _infer_scenario_name(payload, episode)))
    return rows


def _qualifies_rich_episode(episode: RenderedEpisode) -> bool:
    facts = episode.ground_truth.facts
    has_superseded = any(f.temporal_status == "SUPERSEDED" for f in facts)
    has_sensitive_acl = any(f.acl_scope in _SENSITIVE_ACLS for f in facts)
    has_supporting = any(bool(f.supporting_evidence) for f in facts)
    return has_superseded and has_sensitive_acl and has_supporting


def _serialize_sample(episode: RenderedEpisode, scenario: str) -> dict[str, Any]:
    messages = build_extraction_messages(episode.org_chart, episode.artifacts)
    sorted_artifacts = sorted(episode.artifacts, key=lambda art: art.timestamp)
    return {
        "episode_id": episode.episode_id,
        "company_name": episode.org_chart.company_name,
        "industry": episode.org_chart.industry,
        "scenario": scenario,
        "org_chart": episode.org_chart.model_dump(),
        "artifacts": [art.model_dump() for art in sorted_artifacts],
        "system_prompt": messages[0]["content"],
        "user_prompt": messages[1]["content"],
        "reference_graph": episode.ground_truth.model_dump(),
    }


def select_demo_samples(
    items: list[tuple[RenderedEpisode, str]], *, count: int = 3
) -> list[dict[str, Any]]:
    """Deterministically pick `count` diverse qualifying episodes across industries & scenarios."""
    if count <= 0:
        raise ValueError("count must be positive")
    qualifying = [(ep, scen) for ep, scen in items if _qualifies_rich_episode(ep)]
    if len(qualifying) < count:
        raise ValueError(
            f"Found only {len(qualifying)} qualifying episodes matching temporal+ACL+evidence criteria; need {count}"
        )

    available_scenarios = {scen for _, scen in qualifying}
    selected: list[tuple[RenderedEpisode, str]] = []
    seen_ids: set[str] = set()
    seen_industries: set[str] = set()
    seen_scenarios: set[str] = set()

    # Pass 1: maximize new industry AND unseen scenario coverage.
    for ep, scen in qualifying:
        if len(selected) >= count:
            break
        if ep.org_chart.industry not in seen_industries and scen not in seen_scenarios:
            selected.append((ep, scen))
            seen_ids.add(ep.episode_id)
            seen_industries.add(ep.org_chart.industry)
            seen_scenarios.add(scen)

    # Pass 2: ensure any remaining uncovered scenario is included if still short of count.
    if len(selected) < count and len(seen_scenarios) < len(available_scenarios):
        for ep, scen in qualifying:
            if len(selected) >= count:
                break
            if ep.episode_id in seen_ids:
                continue
            if scen not in seen_scenarios:
                selected.append((ep, scen))
                seen_ids.add(ep.episode_id)
                seen_industries.add(ep.org_chart.industry)
                seen_scenarios.add(scen)

    # Pass 3: fill remaining slots preferring unseen industries first, then file order.
    for prefer_new_industry in (True, False):
        for ep, scen in qualifying:
            if len(selected) >= count:
                break
            if ep.episode_id in seen_ids:
                continue
            if prefer_new_industry and ep.org_chart.industry in seen_industries:
                continue
            selected.append((ep, scen))
            seen_ids.add(ep.episode_id)
            seen_industries.add(ep.org_chart.industry)
            seen_scenarios.add(scen)

    return [_serialize_sample(ep, scen) for ep, scen in selected]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/v1_corpus/eval_unseen_episodes.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("specs/sovereign-ontology-etl/demo_samples.json"),
    )
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()

    rows = load_episode_rows(args.input)
    samples = select_demo_samples(rows, count=args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(samples, indent=2) + "\n")
    summary = [
        f"{s['episode_id']} ({s['company_name']} / {s['industry']} / {s['scenario']})"
        for s in samples
    ]
    print(f"Wrote {len(samples)} demo samples to {args.output}: {', '.join(summary)}")


if __name__ == "__main__":
    main()

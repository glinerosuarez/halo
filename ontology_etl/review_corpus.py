"""Screen Nebius drafts and export only quote-preserving, reviewer-clean candidates.

Example: python -m ontology_etl.review_corpus --draft-dir data/ontology_drafts_v10
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ontology_etl.prompts import build_nebius_audit_prompt
from ontology_etl.render_corpus import length_issues, load_nebius_key, request_completion
from ontology_etl.schema import EnterpriseArtifact, EpisodeBlueprint, RenderedEpisode

DEFAULT_REVIEW_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_SECOND_REVIEW_MODEL = "zai-org/GLM-5.4"


def quote_issues(blueprint: EpisodeBlueprint, bodies: dict[str, str]) -> dict[str, list[str]]:
    """Find planned evidence that is missing or repeated in its artifact."""
    return {
        spec["source_id"]: missing
        for spec in blueprint.fact_render_instructions
        if (
            missing := [
                fact["evidence_quote"]
                for fact in spec["facts"]
                if bodies[spec["source_id"]].count(fact["evidence_quote"]) != 1
            ]
        )
    }


def remove_claim_spans(
    blueprint: EpisodeBlueprint, bodies: dict[str, str], findings: dict[str, list[str]]
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Remove an entire sentence only when it contains no labeled evidence."""
    cleaned = bodies.copy()
    removals = []
    specs = {spec["source_id"]: spec for spec in blueprint.fact_render_instructions}
    for source_id, claims in findings.items():
        for claim in claims:
            body = cleaned[source_id]
            if not claim.strip() or body.count(claim) != 1:
                raise ValueError(f"Ambiguous claim span in {source_id}: {claim!r}")
            claim_start = body.index(claim)
            claim_end = claim_start + len(claim)
            left = max((body.rfind(mark, 0, claim_start) for mark in ".!?\n"), default=-1)
            start = left + 1
            right = [position for mark in ".!?\n" if (position := body.find(mark, claim_end)) >= 0]
            end = min(right) + 1 if right else len(body)
            for fact in specs[source_id]["facts"]:
                quote = fact["evidence_quote"]
                quote_start = body.find(quote)
                if quote_start >= 0 and start < quote_start + len(quote) and quote_start < end:
                    raise ValueError(f"Claim overlaps labeled evidence in {source_id}: {claim!r}")
            cleaned[source_id] = body[:start] + body[end:]
            removals.append({"source_id": source_id, "text": claim, "removed_sentence": body[start:end].strip()})
        cleaned[source_id] = re.sub(r"\n{3,}", "\n\n", cleaned[source_id]).strip()
    if quote_issues(blueprint, cleaned):
        raise ValueError("Removing reviewer claims lost labeled evidence")
    return cleaned, removals


def assemble_clean_episode(blueprint: EpisodeBlueprint, bodies: dict[str, str]) -> RenderedEpisode:
    """Construct an episode after claim review and exact evidence checks have passed."""
    expected = {spec["source_id"] for spec in blueprint.fact_render_instructions}
    if set(bodies) != expected or any(not isinstance(body, str) or not body.strip() for body in bodies.values()):
        raise ValueError("Clean episode requires one nonempty body per planned source")
    if quote_issues(blueprint, bodies):
        raise ValueError("Clean episode is missing planned quotes")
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
    for fact in blueprint.ground_truth.facts:
        for source_id, quote in [(fact.source_id, fact.evidence_quote)] + [
            (ref.source_id, ref.evidence_quote) for ref in fact.supporting_evidence
        ]:
            if bodies[source_id].count(quote) != 1:
                raise ValueError(f"Ground-truth evidence lost from {source_id}")
    return RenderedEpisode(
        episode_id=blueprint.episode_id,
        split=blueprint.split,
        org_chart=blueprint.org_chart,
        artifacts=artifacts,
        ground_truth=blueprint.ground_truth,
    )


def review_bodies(
    blueprint: EpisodeBlueprint, bodies: dict[str, str], *, model: str, key: str, adversarial: bool
) -> dict[str, list[str]]:
    """Audit each source separately so missing source reports cannot look clean."""
    findings = {}
    for spec in blueprint.fact_render_instructions:
        source_id = spec["source_id"]
        for attempt in range(3):
            try:
                raw = request_completion(
                    build_nebius_audit_prompt(blueprint, bodies, adversarial=adversarial, source_ids={source_id}),
                    model=model,
                    key=key,
                    max_tokens=1024,
                    temperature=0.0,
                )
                parsed = json.loads(raw)
                if not isinstance(parsed, dict) or set(parsed) != {"unsupported_claims"}:
                    raise ValueError("Single-source review must contain unsupported_claims")
                claims = parsed["unsupported_claims"]
                if not isinstance(claims, list) or any(not isinstance(claim, str) for claim in claims):
                    raise ValueError("Invalid single-source claim list")
                if any(claim not in bodies[source_id] for claim in claims):
                    raise ValueError("Reviewer cited text absent from source")
                findings[source_id] = claims
                break
            except (ValueError, json.JSONDecodeError) as exc:
                if attempt == 2:
                    raise ValueError(f"Review failed for {source_id} after 3 attempts: {exc}") from exc
    return findings


def review_draft(
    draft: dict, *, model: str, key: str, max_calls: int = 4, second_model: str | None = None
) -> tuple[RenderedEpisode | None, dict]:
    """Scrub exact cited claims, then require clean reviews before a candidate export."""
    blueprint = EpisodeBlueprint.model_validate(draft["blueprint"])
    expected = {spec["source_id"] for spec in blueprint.fact_render_instructions}
    bodies = draft["bodies"].copy()
    report = {
        "episode_id": blueprint.episode_id,
        "model": model,
        "decision": "quarantined",
        "training_ready": False,
        "removals": [],
        "reviews": [],
    }
    if set(bodies) != expected or quote_issues(blueprint, bodies):
        report["reason"] = "missing or repeated planned evidence"
        return None, report
    if length_issues(blueprint, bodies):
        report["reason"] = "long-form artifact below length target"
        return None, report
    findings = draft.get("audit_findings")
    if draft.get("audit_error") or not isinstance(findings, dict) or set(findings) != expected:
        report["reason"] = "draft audit incomplete"
        return None, report
    report["draft_audit_findings"] = findings
    clean_reviews = 0
    findings = None
    for _ in range(max_calls):
        if findings is not None and any(findings.values()):
            try:
                bodies, removals = remove_claim_spans(blueprint, bodies, findings)
                report["removals"].extend(removals)
            except ValueError as exc:
                report["reason"] = str(exc)
                return None, report
            clean_reviews = 0
        try:
            findings = review_bodies(blueprint, bodies, model=model, key=key, adversarial=clean_reviews == 1)
        except ValueError as exc:
            report["reason"] = str(exc)
            return None, report
        report["reviews"].append(findings)
        clean_reviews = clean_reviews + 1 if not any(findings.values()) else 0
        if clean_reviews == 2:
            if second_model:
                try:
                    second_findings = review_bodies(blueprint, bodies, model=second_model, key=key, adversarial=True)
                except ValueError as exc:
                    report["reason"] = f"second review failed: {exc}"
                    return None, report
                report["second_review_model"] = second_model
                report["second_review_findings"] = second_findings
                if any(second_findings.values()):
                    report["reason"] = "second reviewer found unsupported-claim candidates"
                    return None, report
            episode = assemble_clean_episode(blueprint, bodies)
            report["decision"] = "auto_clean_candidate"
            return episode, report
    report["reason"] = "review did not reach two consecutive clean passes"
    return None, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-dir", type=Path, default=Path("data/ontology_drafts_v17_deepseek"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/ontology_clean_candidates_v17_deepseek"))
    parser.add_argument("--model", default=DEFAULT_REVIEW_MODEL)
    parser.add_argument("--second-model", default=DEFAULT_SECOND_REVIEW_MODEL)
    args = parser.parse_args()
    key = load_nebius_key(Path(".env"))
    for path in sorted(args.draft_dir.glob("*/ep_*.draft.json")):
        draft = json.loads(path.read_text())
        output_dir = args.output_dir / path.parent.name
        output_dir.mkdir(parents=True, exist_ok=True)
        episode_path = output_dir / path.name.replace(".draft.json", ".candidate.json")
        report_path = output_dir / path.name.replace(".draft.json", ".review.json")
        if report_path.exists():
            raise ValueError(f"Review already exists; use a new output directory: {report_path}")
        episode, report = review_draft(draft, model=args.model, key=key, second_model=args.second_model)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        if episode is not None:
            episode_path.write_text(episode.model_dump_json(indent=2) + "\n")
        sys.stdout.write(f"{report['decision']} {path}\n")


if __name__ == "__main__":
    main()

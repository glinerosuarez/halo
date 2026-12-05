"""Prompt builders for ontology extraction and Nebius style selection."""

from __future__ import annotations

import json

from ontology_etl.render_styles import DISTRACTOR_CHOICE, STYLE_TEMPLATES
from ontology_etl.schema import CompanyOrgChart, EnterpriseArtifact, EpisodeBlueprint

_EXTRACTION_SYSTEM_PROMPT = """You are a Sovereign Ontology ETL engine converting internal enterprise communications into a strict, auditable JSON Knowledge Graph.

Output ONLY valid JSON matching this schema:
{
  "reasoning": "<concise 2-4 sentence check of timestamps, aliases, and ACL sensitivity>",
  "graph": {
    "entities": [
      {
        "id": "<canonical id: use emp_XXX from org chart for people; lowercase slug for projects/clients/systems>",
        "canonical_name": "<canonical full name>",
        "entity_type": "PERSON | PROJECT | CLIENT | SYSTEM | MILESTONE | BUDGET",
        "aliases_seen": ["<nicknames or handles seen in artifacts>"]
      }
    ],
    "facts": [
      {
        "subject_id": "<canonical entity id>",
        "relation": "OWNS | REPORTS_TO | APPROVED_BY | BLOCKED_BY | TARGET_DATE | BUDGET | STATUS | DECISION | RISK",
        "object_value": "<concise normalized value>",
        "temporal_status": "ACTIVE | SUPERSEDED",
        "superseded_by_source_id": "<source_id of newer overriding artifact, or null>",
        "source_id": "<exact source_id of artifact containing this fact>",
        "evidence_quote": "<exact verbatim substring from that artifact body>",
        "supporting_evidence": [],
        "acl_scope": "public | dept:engineering | dept:sales | dept:finance | dept:product | dept:ops | hr_restricted | exec_confidential"
      }
    ]
  }
}

Strict rules:
1. Resolve every person's nickname/handle back to their exact org-chart `id` (`emp_XXX`).
2. Temporal resolution: if a later timestamp overrides an earlier date, budget, owner, or decision, mark the earlier fact `SUPERSEDED` with `superseded_by_source_id` pointing to the overriding artifact's `source_id`.
3. Provenance: every `evidence_quote`, primary or supporting, MUST be an exact verbatim substring (>= 8 chars) from its cited `source_id` body. If several artifacts independently state the same fact, choose any one as primary and put the others in `supporting_evidence`; otherwise keep that list empty. Never repeat a citation or invent a quote.
4. Governance (ACL): strictly apply the company's ACL rules. Never downgrade `hr_restricted` (salary, PIP, reviews, leave) or `exec_confidential` (board, M&A, layoffs) facts to `public` or `dept:*`.
5. Extract durable project, client, system, ownership, budget, deadline, HR, and strategic decisions. Read routine workplace messages as context, but do not extract transient facilities notices, celebrations, social invitations, or unrelated document digests as graph facts."""


def build_extraction_messages(
    org_chart: CompanyOrgChart,
    artifacts: list[EnterpriseArtifact],
) -> list[dict[str, str]]:
    """Build chat messages formatted for Ministral-3-8B-Instruct ontology extraction."""
    org_summary = {
        "company_id": org_chart.company_id,
        "company_name": org_chart.company_name,
        "industry": org_chart.industry,
        "employees": [emp.model_dump() for emp in org_chart.employees],
        "acl_rules": [rule.model_dump() for rule in org_chart.acl_rules],
    }
    sorted_artifacts = sorted(artifacts, key=lambda art: art.timestamp)
    artifact_payload = [art.model_dump() for art in sorted_artifacts]

    user_content = (
        "### Company Org Chart & ACL Rules\n"
        f"```json\n{json.dumps(org_summary, indent=2)}\n```\n\n"
        "### Chronological Enterprise Artifacts\n"
        f"```json\n{json.dumps(artifact_payload, indent=2)}\n```\n\n"
        "Extract the canonical entities and provenance-grounded, temporally resolved, ACL-tagged facts as valid JSON."
    )

    return [
        {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_nebius_render_prompt(blueprint: EpisodeBlueprint) -> list[dict[str, str]]:
    """Ask Nebius to choose approved surface forms for each artifact."""
    system_prompt = (
        "Choose an approved presentation style for each workplace artifact. "
        "Return ONLY one JSON object mapping every source_id to one choice object. "
        'For a factual artifact return exactly {"style": "<allowed style ID>"}. '
        'For a distractor return exactly {"distractor": "<allowed distractor ID>"}. '
        "Do not write message bodies, facts, explanations, or extra fields. "
        "The application inserts the fixed evidence quotes and assembles the final text."
    )

    render_spec = {
        "company_name": blueprint.org_chart.company_name,
        "industry": blueprint.org_chart.industry,
        "style_options": {medium: list(styles) for medium, styles in STYLE_TEMPLATES.items()},
        "distractor_options": [DISTRACTOR_CHOICE],
        "artifacts": [
            {
                "source_id": spec["source_id"],
                "medium": spec["medium"],
                "channel_or_subject": spec["channel_or_subject"],
                "is_distractor": spec["is_distractor"],
                "evidence_quotes": [fact["evidence_quote"] for fact in spec["facts"]],
            }
            for spec in blueprint.fact_render_instructions
        ],
    }

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Choose one permitted option per artifact:\n```json\n{json.dumps(render_spec, indent=2)}\n```",
        },
    ]

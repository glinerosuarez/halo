"""Prompt builders for Sovereign Ontology ETL extraction and Nebius prose rendering."""

from __future__ import annotations

import json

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
        "acl_scope": "public | dept:engineering | dept:sales | dept:finance | dept:product | dept:ops | hr_restricted | exec_confidential"
      }
    ]
  }
}

Strict rules:
1. Resolve every person's nickname/handle back to their exact org-chart `id` (`emp_XXX`).
2. Temporal resolution: if a later timestamp overrides an earlier date, budget, owner, or decision, mark the earlier fact `SUPERSEDED` with `superseded_by_source_id` pointing to the overriding artifact's `source_id`.
3. Provenance: `evidence_quote` MUST be an exact verbatim substring (>= 8 chars) from the cited `source_id` body. Never invent quotes.
4. Governance (ACL): strictly apply the company's ACL rules. Never downgrade `hr_restricted` (salary, PIP, reviews, leave) or `exec_confidential` (board, M&A, layoffs) facts to `public` or `dept:*`.
5. Ignore off-topic distractor messages containing no business ontology facts."""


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
    """Build rendering instructions for Phase 2 Nebius Token Factory prose generation."""
    system_prompt = (
        "You convert structured enterprise event specs into realistic workplace prose "
        "(Slack threads, emails, and meeting notes).\n"
        "Rules:\n"
        "1. Return ONLY a JSON object mapping each `source_id` to its rendered `body` string.\n"
        "2. For every non-distractor fact listed under `facts`, you MUST embed the exact "
        "`evidence_quote` string verbatim (character-for-character) inside that artifact's `body`.\n"
        "3. Use the specified `actor_alias` naturally instead of repeating full formal names.\n"
        "4. Add only greetings, sign-offs, and neutral connective words around the required quotes. "
        "Do not add any new claim about ownership, scope, status, dates, money, approvals, or decisions, "
        "even if it seems implied by a quote.\n"
        "5. For distractor items, write realistic casual chatter containing no project, client, budget, HR, or exec facts."
    )

    render_spec = {
        "company_name": blueprint.org_chart.company_name,
        "industry": blueprint.org_chart.industry,
        "employees": [
            {
                "id": emp.id,
                "full_name": emp.full_name,
                "aliases": emp.aliases,
                "title": emp.title,
                "department": emp.department,
            }
            for emp in blueprint.org_chart.employees
        ],
        "artifacts_to_render": blueprint.fact_render_instructions,
    }

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Render realistic workplace message bodies for each artifact:\n```json\n{json.dumps(render_spec, indent=2)}\n```",
        },
    ]

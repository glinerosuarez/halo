"""Prompt builders for ontology extraction and synthetic artifact rendering."""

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
5. Extract durable project, client, system, ownership, budget, deadline, HR, and strategic decisions. The company profile is context, not a request to create COMPANY or PRODUCT graph nodes. Read routine workplace messages as context, but do not extract transient facilities notices, celebrations, social invitations, or unrelated document digests as graph facts."""


def build_extraction_messages(
    org_chart: CompanyOrgChart,
    artifacts: list[EnterpriseArtifact],
) -> list[dict[str, str]]:
    """Build chat messages formatted for Ministral-3-8B-Instruct ontology extraction."""
    org_summary = {
        "company_id": org_chart.company_id,
        "company_name": org_chart.company_name,
        "industry": org_chart.industry,
        "profile": org_chart.profile.model_dump(),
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


_CANONICAL_CONVENTIONS_ADDENDUM = """Additional canonical ID and value conventions (strictly match the provided demonstrations):
- People: `emp_XXX` exactly from the org chart directory.
- Projects: `proj_<snake_case_name>` (e.g. `proj_project_borealis`).
- Clients: `client_<snake_case_name>` (e.g. `client_helix_diagnostics`).
- Systems: `sys_<snake_case_name>` (e.g. `sys_flight_sim_core`).
- Milestones / Budgets (if standalone): `ms_<snake_case_name>` / `budget_<snake_case_name>`.
- Keep `object_value` concise and normalized (`YYYY-MM-DD` for TARGET_DATE, `$NNNk` / `$N.NM` for BUDGET, and exact wording style shown in the demonstrations)."""


def build_few_shot_extraction_messages(
    org_chart: CompanyOrgChart,
    artifacts: list[EnterpriseArtifact],
    exemplars: list[tuple[str, str]],
    *,
    explicit_conventions: bool = True,
) -> list[dict[str, str]]:
    """Build ontology-guided few-shot extraction messages using train-split exemplars."""
    base_messages = build_extraction_messages(org_chart, artifacts)
    system_text = (
        f"{base_messages[0]['content']}\n\n{_CANONICAL_CONVENTIONS_ADDENDUM}"
        if explicit_conventions
        else base_messages[0]["content"]
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_text}]
    for ex_user, ex_assistant in exemplars:
        messages.append({"role": "user", "content": ex_user})
        messages.append({"role": "assistant", "content": ex_assistant})
    messages.append(base_messages[1])
    return messages


def build_nebius_render_prompt(
    blueprint: EpisodeBlueprint, *, source_ids: set[str] | None = None
) -> list[dict[str, str]]:
    """Ask Nebius to write varied artifacts while preserving the planned claims."""
    system_prompt = (
        "Write realistic internal communications for a fictional company. Return ONLY one JSON object "
        "mapping every source_id to its complete body string. Vary structure and voice by medium: Slack "
        "threads, emails, meeting notes, call transcripts, and documents should read differently. "
        "The target_words for each artifact is approximate, and lengths should vary naturally. Meeting notes "
        "and call transcripts need substantive discussion or speaker turns; automated notices can be short. "
        "Use known company-profile details, supplied scene_beats, prior_references, clarifying questions, and "
        "summaries of the planned facts to add depth. Scene beats are planned background events, not ontology "
        "labels. A prior reference records an earlier planned fact, not a new change. "
        "Do not pad with invented events, decisions, or commitments. "
        "For each factual artifact, include every evidence_quote verbatim exactly once. You may add natural "
        "greetings, questions, reactions, and connective prose, but add NO new assertion about ownership, "
        "approvals, scope, status, dates, money, policy, decisions, commitments, or mandatory actions. "
        "Do not invent earlier discussions, reasons for a change, resource constraints, vendor/client roles, "
        "ticket watchers, or follow-up tasks. Do not describe a client as a vendor. "
        "Do not turn a planned question into an answer or an open item into a completed action. "
        "Do not infer an approver or decision-maker from the sender or recipients. "
        "Do not repeat ownership, budget, date, blocker, or decision facts from other artifacts inside an artifact unless they are explicitly listed in that artifact's evidence_quotes or prior_references. For background artifacts, "
        "preserve the supplied topic and information while varying its wording and format; do not add "
        "business claims. Keep the chronological story consistent."
    )

    render_spec = {
        "company_name": blueprint.org_chart.company_name,
        "industry": blueprint.org_chart.industry,
        "company_profile": blueprint.org_chart.profile.model_dump(),
        "scenario_context": blueprint.scenario_context,
        "known_entities": [
            {"name": entity.canonical_name, "type": entity.entity_type} for entity in blueprint.ground_truth.entities
        ],
        "employees": [
            {
                "id": employee.id,
                "name": employee.full_name,
                "aliases": employee.aliases,
                "title": employee.title,
                "department": employee.department,
            }
            for employee in blueprint.org_chart.employees
        ],
        "artifacts": [
            {
                "source_id": spec["source_id"],
                "timestamp": spec["timestamp"],
                "medium": spec["medium"],
                "channel_or_subject": spec["channel_or_subject"],
                "sender_id": spec["sender_id"],
                "sender_label": spec.get("sender_label", ""),
                "recipient_ids": spec["recipient_ids"],
                "is_distractor": spec["is_distractor"],
                "target_words": spec["target_words"],
                "evidence_quotes": [fact["evidence_quote"] for fact in spec["facts"]],
                "background_text": spec.get("distractor_text", ""),
                "allowed_context": spec.get("allowed_context", ""),
                "scene_beats": spec.get("scene_beats", []),
                "prior_references": spec.get("prior_references", []),
            }
            for spec in blueprint.fact_render_instructions
            if source_ids is None or spec["source_id"] in source_ids
        ],
    }

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Write the complete body for every artifact:\n```json\n{json.dumps(render_spec, indent=2)}\n```",
        },
    ]


def build_nebius_audit_prompt(
    blueprint: EpisodeBlueprint,
    bodies: dict[str, str],
    *,
    adversarial: bool = False,
    source_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    """Ask for an independent claim audit of generated artifact bodies."""
    single_source = source_ids is not None and len(source_ids) == 1
    system_prompt = (
        "You audit a synthetic company dataset for unlabeled claims. "
        + (
            'Return ONLY {"unsupported_claims": ["exact offending text", ...]}. '
            if single_source
            else 'Return ONLY a JSON object mapping every source_id to ["exact offending text", ...]. '
        )
        + "Every listed string must be copied from that "
        "source's generated body, not from the planned background text or your own paraphrase. "
        "List every material company claim in the generated body that is not entailed by that artifact's planned "
        "evidence_quotes, scene_beats, prior_references, background_text, allowed_context, or company_profile. "
        "A faithful paraphrase of a planned quote is supported. A prior reference supports its earlier fact only, "
        "not a status change or another action. A planned question does not establish an answer. "
        "Material claims include actors, approvals, status, dates, money, "
        "policy, decisions, commitments, access rights, and mandatory actions. A sender, recipient, subject, or company "
        "name is context, not proof of an action. For example, 'on track', 'Julian approved', and "
        "'Update Jira tickets' are unsupported unless explicitly planned. Also flag invented previous "
        "discussions, resource explanations, watcher status, and calling a CLIENT a vendor. "
        "Use only explicitly cited earlier planned references as chronological support; unplanned claims in "
        "earlier generated bodies are not ground truth. "
        "Headers, dates, sender names, and participant names copied from supplied artifact metadata are "
        "permitted. Do not flag greetings, thanks, invitations to talk, generic requests for feedback, "
        "section labels, or neutral connective wording. A phrase like 'current status' or 'circle back' "
        "does not assert a status. Be strict about material facts; an empty list means there are no "
        "unsupported material claims. Check unsupported superlatives, attachments or documents said to "
        "exist, completed conversations, effective dates, access rights, and implied approvals."
    )
    if adversarial:
        system_prompt += (
            " Independently challenge the apparent clean result. Check every sentence and clause for a "
            "material claim implied by role, chronology, notification metadata, causal language, or a mandatory follow-up. "
            "A planned quote supports only its own claim, not neighboring inferences. Copy the smallest exact "
            "offending span from the body for each finding. Do not flag polite speech or metadata headers."
        )
    source_specs = {spec["source_id"]: spec for spec in blueprint.fact_render_instructions}
    audit_spec = [
        {
            "source_id": spec["source_id"],
            "medium": spec["medium"],
            "timestamp": spec["timestamp"],
            "channel_or_subject": spec["channel_or_subject"],
            "sender_id": spec["sender_id"],
            "recipient_ids": spec["recipient_ids"],
            "evidence_quotes": [fact["evidence_quote"] for fact in spec["facts"]],
            "planned_facts": [
                {
                    "subject": fact["subject_label"],
                    "relation": fact["relation"],
                    "object": fact["object_value"],
                }
                for fact in spec["facts"]
            ],
            "background_text": spec.get("distractor_text", ""),
            "allowed_context": spec.get("allowed_context", ""),
            "scene_beats": spec.get("scene_beats", []),
            "prior_references": [
                {**ref, "timestamp": source_specs[ref["source_id"]]["timestamp"]}
                for ref in spec.get("prior_references", [])
            ],
            "body": bodies[spec["source_id"]],
        }
        for spec in blueprint.fact_render_instructions
        if source_ids is None or spec["source_id"] in source_ids
    ]
    audit_context = {
        "company_profile": blueprint.org_chart.profile.model_dump(),
        "known_entities": [
            {"name": entity.canonical_name, "type": entity.entity_type} for entity in blueprint.ground_truth.entities
        ],
        "artifacts": audit_spec,
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(audit_context, indent=2)},
    ]

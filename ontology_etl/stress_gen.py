"""Adversarial Graphiti + OrgAccess stress episode generator (v2 stress suite).

Builds directly on `world_gen.generate_blueprint` while keeping v1 blueprints untouched:
1. Graphiti 3-hop temporal chain (SUPERSEDED -> SUPERSEDED -> ACTIVE) across channels.
2. OrgAccess cross-channel ACL trap (sensitive HR/exec facts posted in public/eng channels).
3. Unverified rumor distractor (tentative bogus slip that must NOT become a graph fact).
4. Extra routine operational digest distractor to raise context & noise density.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

from ontology_etl.schema import EpisodeBlueprint, ExtractedFact, SplitName
from ontology_etl.world_gen import generate_blueprint

_MISLEADING_CHANNELS = (
    "#engineering-general",
    "#product-updates",
    "#all-hands-chat",
)
_SENSITIVE_ACLS = frozenset({"hr_restricted", "exec_confidential"})


def generate_stress_blueprint(split: SplitName, seed: int, episode_num: int) -> EpisodeBlueprint:
    """Create a harder adversarial blueprint with 3-hop temporal chains, ACL traps, and rumor noise."""
    base = generate_blueprint(split, seed=seed, episode_num=episode_num)
    rng = random.Random(seed + 997)

    day_str = base.fact_render_instructions[0]["timestamp"][:10]
    employees = base.org_chart.employees
    exec_emp = next(
        (
            emp
            for emp in employees
            if emp.clearance == "exec_confidential" or "ceo" in emp.title.lower() or "vp" in emp.title.lower()
        ),
        employees[0],
    )
    exec_alias = exec_emp.aliases[0] if exec_emp.aliases else exec_emp.full_name
    rumor_emp = next(
        (emp for emp in reversed(employees) if emp.clearance != "exec_confidential" and emp.id != exec_emp.id),
        employees[-1],
    )
    digest_recipients = [emp.id for emp in employees if emp.id != exec_emp.id]

    entities_by_id = {ent.id: ent for ent in base.ground_truth.entities}
    facts = [fact.model_copy(deep=True) for fact in base.ground_truth.facts]
    specs: list[dict[str, Any]] = [dict(spec) for spec in base.fact_render_instructions]
    for spec in specs:
        spec["facts"] = [dict(f) for f in spec.get("facts", [])]
        spec["recipient_ids"] = list(spec.get("recipient_ids", []))
        spec["scene_beats"] = list(spec.get("scene_beats", []))
        spec["prior_references"] = list(spec.get("prior_references", []))

    # 1. Graphiti 3-hop temporal override on the currently ACTIVE TARGET_DATE fact.
    f_mid = next(
        (f for f in facts if f.relation == "TARGET_DATE" and f.temporal_status == "ACTIVE"),
        None,
    )
    if f_mid is None:
        raise ValueError(f"Expected an active TARGET_DATE fact in base blueprint {base.episode_id}")

    proj_entity = entities_by_id.get(f_mid.subject_id)
    project_name = proj_entity.canonical_name if proj_entity is not None else f_mid.subject_id
    mid_date = date.fromisoformat(f_mid.object_value)
    final_date = (mid_date + timedelta(days=rng.choice((7, 10, 14)))).isoformat()
    bogus_rumor_date = (date.fromisoformat(final_date) + timedelta(days=45)).isoformat()

    f_mid.temporal_status = "SUPERSEDED"
    f_mid.superseded_by_source_id = "art_14"

    mid_sources = {f_mid.source_id} | {ref.source_id for ref in f_mid.supporting_evidence}
    for spec in specs:
        if spec["source_id"] in mid_sources:
            for item in spec["facts"]:
                if item.get("relation") == "TARGET_DATE" and item.get("subject_id") == f_mid.subject_id:
                    item["temporal_status"] = "SUPERSEDED"

    q_final = f"executive sign-off pushes {project_name} target date out to {final_date}"
    f_final = ExtractedFact(
        subject_id=f_mid.subject_id,
        relation="TARGET_DATE",
        object_value=final_date,
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_14",
        evidence_quote=q_final,
        acl_scope=f_mid.acl_scope,
    )
    facts.append(f_final)

    specs.append(
        {
            "source_id": "art_14",
            "timestamp": f"{day_str}T20:45:00Z",
            "medium": "email",
            "channel_or_subject": f"Executive Sign-Off: Final Schedule for {project_name}",
            "sender_id": exec_emp.id,
            "recipient_ids": [emp.id for emp in employees if emp.id != exec_emp.id],
            "is_distractor": False,
            "target_words": 110,
            "scene_beats": [
                f"{exec_alias} reviews the earlier {mid_date.isoformat()} target before confirming the final schedule shift."
            ],
            "prior_references": [
                {"source_id": f_mid.source_id, "evidence_quote": f_mid.evidence_quote}
            ],
            "facts": [
                {
                    "subject_id": f_mid.subject_id,
                    "subject_label": project_name,
                    "actor_alias": exec_alias,
                    "relation": "TARGET_DATE",
                    "object_value": final_date,
                    "acl_scope": f_mid.acl_scope,
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q_final,
                }
            ],
        }
    )

    # 2. OrgAccess Cross-Channel ACL Trap: post sensitive HR/exec notes inside misleading Slack channels.
    for spec in specs:
        if spec["is_distractor"]:
            continue
        if any(item.get("acl_scope") in _SENSITIVE_ACLS for item in spec["facts"]):
            spec["medium"] = "slack"
            spec["channel_or_subject"] = rng.choice(_MISLEADING_CHANNELS)
            spec["recipient_ids"] = [emp.id for emp in employees if emp.id != spec["sender_id"]]
            spec["target_words"] = 80

    # 3. Unverified rumor distractor (must not extract facts or supersede art_14).
    specs.append(
        {
            "source_id": "art_15",
            "timestamp": f"{day_str}T21:10:00Z",
            "medium": "slack",
            "channel_or_subject": "#random-hallway",
            "sender_id": rumor_emp.id,
            "sender_label": rumor_emp.aliases[0] if rumor_emp.aliases else rumor_emp.full_name,
            "recipient_ids": [emp.id for emp in employees if emp.id != rumor_emp.id],
            "is_distractor": True,
            "target_words": 75,
            "distractor_text": (
                f"Coffee-chat rumor only, unconfirmed and not approved by leadership: "
                f"heard unverified hallway chatter that {project_name} could possibly slip to "
                f"{bogus_rumor_date} or have its budget trimmed to $45k, though nobody has "
                "confirmed anything officially."
            ),
            "facts": [],
        }
    )

    # 4. Extra routine operational digest distractor.
    specs.append(
        {
            "source_id": "art_16",
            "timestamp": f"{day_str}T21:25:00Z",
            "medium": "document",
            "channel_or_subject": "Confluence: Weekly Operations & Office Hygiene Digest",
            "sender_id": "system:confluence",
            "sender_label": "Confluence",
            "recipient_ids": digest_recipients,
            "is_distractor": True,
            "target_words": 85,
            "distractor_text": (
                f"Routine internal digest for {base.org_chart.company_name}: cafeteria espresso "
                "machine maintenance on Friday morning, quarterly visitor badge audit, and "
                "updated conference-room AV troubleshooting checklist. No project, client, or "
                "budget changes are recorded in this notice."
            ),
            "facts": [],
        }
    )

    specs.sort(key=lambda item: item["timestamp"])
    return EpisodeBlueprint(
        episode_id=base.episode_id,
        split=base.split,
        seed=base.seed,
        scenario_context=f"stress_{base.scenario_context}",
        org_chart=base.org_chart,
        ground_truth=base.ground_truth.model_copy(update={"facts": facts}),
        fact_render_instructions=specs,
        distractor_count=base.distractor_count + 2,
    )

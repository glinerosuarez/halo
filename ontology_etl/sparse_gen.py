"""Negative-prior and sparse-graph synthetic episode generator (`v3_sparse`).

Eliminates synthetic template-prior overconfidence (phantom PIP/M&A/supersession
hallucinations) by systematically holding out sensitive HR/exec facts, temporal
overrides, budget/date updates, or all graph facts across 4 deterministic modes.
"""

from __future__ import annotations

import copy
from typing import Any

from ontology_etl.schema import (
    EpisodeBlueprint,
    EvidenceRef,
    ExtractedEntity,
    ExtractedFact,
    KnowledgeGraph,
    SplitName,
)
from ontology_etl.world_gen import _DISTRACTOR_MESSAGES, generate_blueprint

_SENSITIVE_ACLS = frozenset({"hr_restricted", "exec_confidential"})
_SPARSE_MODES = (
    "no_sensitive",
    "no_supersession",
    "no_budget_or_date",
    "routine_only_zero_facts",
)


def _prune_entities(
    entities: list[ExtractedEntity],
    facts: list[ExtractedFact],
) -> list[ExtractedEntity]:
    if not facts:
        return []
    referenced_ids: set[str] = set()
    for fact in facts:
        referenced_ids.add(fact.subject_id)
        if fact.object_value.startswith("emp_"):
            referenced_ids.add(fact.object_value)
    return [ent.model_copy(deep=True) for ent in entities if ent.id in referenced_ids]


def _sync_specs_and_facts(
    specs: list[dict[str, Any]],
    facts: list[ExtractedFact],
) -> tuple[list[dict[str, Any]], list[ExtractedFact]]:
    """Prune specs to surviving facts and update facts' primary/supporting sources consistently."""
    fact_by_quote: dict[str, ExtractedFact] = {f.evidence_quote: f for f in facts}
    surviving_specs: list[dict[str, Any]] = []
    surviving_quotes: set[str] = set()
    kept_source_ids: set[str] = set()

    for spec in specs:
        copied = copy.deepcopy(spec)
        if copied.get("is_distractor"):
            copied["facts"] = []
            surviving_specs.append(copied)
            kept_source_ids.add(copied["source_id"])
            continue

        kept_items = [
            item for item in copied.get("facts", []) if item.get("evidence_quote") in fact_by_quote
        ]
        # Also keep items matching supporting evidence quotes if any.
        surviving_quotes_all = set(fact_by_quote) | {
            ref.evidence_quote for f in facts for ref in f.supporting_evidence
        }
        kept_items = [
            item
            for item in copied.get("facts", [])
            if item.get("evidence_quote") in surviving_quotes_all
        ]
        if not kept_items:
            continue
        copied["facts"] = kept_items
        for item in kept_items:
            surviving_quotes.add(item["evidence_quote"])
        surviving_specs.append(copied)
        kept_source_ids.add(copied["source_id"])

    # Clean prior_references & sync TemporalStatus inside specs.
    active_map = {f.evidence_quote: f.temporal_status for f in facts}
    for spec in surviving_specs:
        spec["prior_references"] = [
            ref
            for ref in spec.get("prior_references", [])
            if ref.get("source_id") in kept_source_ids and ref.get("evidence_quote") in surviving_quotes
        ]
        for item in spec.get("facts", []):
            q = item.get("evidence_quote")
            if q in active_map:
                item["temporal_status"] = active_map[q]

    cleaned_facts: list[ExtractedFact] = []
    for fact in facts:
        if fact.source_id not in kept_source_ids:
            continue
        kept_sup: list[EvidenceRef] = [
            ref for ref in fact.supporting_evidence if ref.source_id in kept_source_ids
        ]
        sup_by = (
            fact.superseded_by_source_id
            if fact.superseded_by_source_id in kept_source_ids
            else None
        )
        cleaned_facts.append(
            fact.model_copy(
                update={
                    "supporting_evidence": kept_sup,
                    "superseded_by_source_id": sup_by,
                }
            )
        )
    return surviving_specs, cleaned_facts


def generate_sparse_blueprint(split: SplitName, seed: int, episode_num: int) -> EpisodeBlueprint:
    """Generate a negative-prior/sparse blueprint lacking standard synthetic template assumptions."""
    base = generate_blueprint(split, seed=seed, episode_num=episode_num)
    mode = _SPARSE_MODES[episode_num % len(_SPARSE_MODES)]
    specs = [copy.deepcopy(spec) for spec in base.fact_render_instructions]
    facts = [fact.model_copy(deep=True) for fact in base.ground_truth.facts]

    if mode == "no_sensitive":
        facts = [f for f in facts if f.acl_scope not in _SENSITIVE_ACLS]
        # Convert any dropped superseded pointers back to ACTIVE if their superseder was sensitive.
        kept_sources = {f.source_id for f in facts}
        facts = [
            f.model_copy(update={"temporal_status": "ACTIVE", "superseded_by_source_id": None})
            if f.temporal_status == "SUPERSEDED" and f.superseded_by_source_id not in kept_sources
            else f
            for f in facts
        ]
        specs, facts = _sync_specs_and_facts(specs, facts)

    elif mode == "no_supersession":
        superseder_ids = {
            f.superseded_by_source_id
            for f in facts
            if f.temporal_status == "SUPERSEDED" and f.superseded_by_source_id
        }
        # Remove facts originating from superseder artifacts and mark earlier facts ACTIVE.
        facts = [
            f.model_copy(update={"temporal_status": "ACTIVE", "superseded_by_source_id": None})
            for f in facts
            if f.source_id not in superseder_ids
        ]
        specs, facts = _sync_specs_and_facts(specs, facts)

    elif mode == "no_budget_or_date":
        facts = [f for f in facts if f.relation not in {"BUDGET", "TARGET_DATE"}]
        specs, facts = _sync_specs_and_facts(specs, facts)

    elif mode == "routine_only_zero_facts":
        facts = []
        specs = [copy.deepcopy(s) for s in specs if s.get("is_distractor")]
        day_str = base.fact_render_instructions[0]["timestamp"][:10]
        employees = base.org_chart.employees
        ops_emp = next(
            (e for e in employees if "ops" in e.clearance or "ops" in e.department.lower()),
            employees[-1],
        )
        msg_idx = 0
        while len(specs) < 3 and msg_idx < len(_DISTRACTOR_MESSAGES):
            medium, chan, tmpl, _ = _DISTRACTOR_MESSAGES[(episode_num + msg_idx) % len(_DISTRACTOR_MESSAGES)]
            sid = f"art_dist_{msg_idx + 1:02d}"
            specs.append(
                {
                    "source_id": sid,
                    "timestamp": f"{day_str}T{17 + msg_idx:02d}:15:00Z",
                    "medium": medium,
                    "channel_or_subject": chan,
                    "sender_id": ops_emp.id,
                    "sender_label": ops_emp.aliases[0] if ops_emp.aliases else ops_emp.full_name,
                    "recipient_ids": [e.id for e in employees if e.id != ops_emp.id],
                    "is_distractor": True,
                    "target_words": 65,
                    "distractor_text": tmpl.format(company=base.org_chart.company_name),
                    "facts": [],
                }
            )
            msg_idx += 1

    entities = _prune_entities(base.ground_truth.entities, facts)
    specs.sort(key=lambda item: item["timestamp"])
    distractor_count = sum(1 for item in specs if item.get("is_distractor"))

    return EpisodeBlueprint(
        episode_id=base.episode_id,
        split=base.split,
        seed=base.seed,
        scenario_context=f"sparse_{mode}_{base.scenario_context}",
        org_chart=base.org_chart,
        ground_truth=KnowledgeGraph(entities=entities, facts=facts),
        fact_render_instructions=specs,
        distractor_count=distractor_count,
    )


def generate_randomized_blueprint(split: SplitName, seed: int, episode_num: int) -> EpisodeBlueprint:
    """Generate a de-templated synthetic blueprint with randomized ACL subset and relation counts.

    Breaks fixed v1 structural shortcuts (exactly 2 OWNS / 2 TARGET_DATE / 1 BLOCKED_BY and all 8
    ACL scopes per episode) by sampling a random subset of ACL scopes (1..5) and random fact drops
    while keeping temporal supersession links and supporting evidence 100% consistent.
    """
    import random

    rng = random.Random(seed + 77_777)
    base = generate_blueprint(split, seed=seed, episode_num=episode_num)
    specs = [copy.deepcopy(spec) for spec in base.fact_render_instructions]
    facts = [fact.model_copy(deep=True) for fact in base.ground_truth.facts]

    # 1. Sample a random subset of ACL scopes (1..5 of the available scopes) so episodes never share all 8.
    all_scopes = sorted({f.acl_scope for f in facts})
    k_scopes = rng.randint(1, min(5, max(1, len(all_scopes))))
    kept_scopes = set(rng.sample(all_scopes, k_scopes))
    facts = [f for f in facts if f.acl_scope in kept_scopes]

    # 2. Randomly drop a variable fraction (0%..45%) of remaining facts while keeping >=2 facts.
    if len(facts) > 3:
        drop_prob = rng.uniform(0.0, 0.45)
        kept = [f for f in facts if rng.random() >= drop_prob]
        if len(kept) >= 2:
            facts = kept

    # 3. Repair any dangling SUPERSEDED pointer whose superseder was dropped.
    kept_sources = {f.source_id for f in facts}
    facts = [
        f.model_copy(update={"temporal_status": "ACTIVE", "superseded_by_source_id": None})
        if f.temporal_status == "SUPERSEDED" and f.superseded_by_source_id not in kept_sources
        else f
        for f in facts
    ]
    specs, facts = _sync_specs_and_facts(specs, facts)
    entities = _prune_entities(base.ground_truth.entities, facts)
    specs.sort(key=lambda item: item["timestamp"])
    distractor_count = sum(1 for item in specs if item.get("is_distractor"))

    return EpisodeBlueprint(
        episode_id=base.episode_id,
        split=base.split,
        seed=base.seed,
        scenario_context=f"v4_rand_k{k_scopes}_{base.scenario_context}",
        org_chart=base.org_chart,
        ground_truth=KnowledgeGraph(entities=entities, facts=facts),
        fact_render_instructions=specs,
        distractor_count=distractor_count,
    )

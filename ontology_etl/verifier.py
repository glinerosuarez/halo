"""Deterministic programmatic scorer and GRPO reward verifier for Ontology ETL."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from pydantic import BaseModel, ValidationError

from ontology_etl.schema import ExtractedFact, OntologyExtractionOutput, RenderedEpisode

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_SENSITIVE_SCOPES = frozenset({"hr_restricted", "exec_confidential"})


class VerificationResult(BaseModel):
    """Detailed deterministic metrics and composite GRPO reward for one episode."""

    schema_valid: bool
    parse_error: str | None = None
    entity_precision: float = 0.0
    entity_recall: float = 0.0
    entity_f1: float = 0.0
    fact_precision: float = 0.0
    fact_recall: float = 0.0
    fact_f1: float = 0.0
    temporal_accuracy: float = 0.0
    provenance_grounding_rate: float = 0.0
    evidence_set_accuracy: float = 0.0
    acl_accuracy: float = 0.0
    critical_acl_leak_rate: float = 0.0
    acl_over_restriction_rate: float = 0.0
    hallucinated_fact_rate: float = 0.0
    safe_ex: float = 0.0
    composite_reward: float = -1.0


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _extract_balanced_json(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def parse_extraction_output(
    raw_text: str,
) -> tuple[OntologyExtractionOutput | None, str | None]:
    """Parse raw model text (raw JSON, fenced JSON, or <think>-prefixed JSON) via Pydantic."""
    if not raw_text or not raw_text.strip():
        return None, "empty output"

    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    candidates: list[str] = [cleaned]

    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidates.insert(0, match.group(1).strip())

    balanced = _extract_balanced_json(cleaned)
    if balanced:
        candidates.append(balanced)

    last_err = "no JSON object found"
    for candidate in candidates:
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
            return OntologyExtractionOutput.model_validate(parsed), None
        except (json.JSONDecodeError, ValidationError) as exc:
            last_err = str(exc)

    return None, last_err


def _compute_prf(matched: int, pred_total: int, gt_total: int) -> tuple[float, float, float]:
    if pred_total == 0 and gt_total == 0:
        return 1.0, 1.0, 1.0
    precision = matched / pred_total if pred_total > 0 else 0.0
    recall = matched / gt_total if gt_total > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _fact_key(fact: ExtractedFact) -> tuple[str, str, str]:
    return (
        _normalize_text(fact.subject_id),
        fact.relation,
        _normalize_text(fact.object_value),
    )


def _match_facts(
    pred_facts: Iterable[ExtractedFact],
    gt_facts: Iterable[ExtractedFact],
) -> tuple[list[tuple[ExtractedFact, ExtractedFact]], list[ExtractedFact]]:
    """Match predicted facts 1-to-1 against ground-truth facts by normalized triple key."""
    gt_buckets: dict[tuple[str, str, str], list[ExtractedFact]] = {}
    for gt in gt_facts:
        gt_buckets.setdefault(_fact_key(gt), []).append(gt)

    matched_pairs: list[tuple[ExtractedFact, ExtractedFact]] = []
    unmatched_preds: list[ExtractedFact] = []
    for pred in pred_facts:
        bucket = gt_buckets.get(_fact_key(pred))
        if bucket:
            matched_pairs.append((pred, bucket.pop(0)))
        else:
            unmatched_preds.append(pred)

    return matched_pairs, unmatched_preds


def _is_fact_grounded(fact: ExtractedFact, artifact_bodies: dict[str, str]) -> bool:
    citations = [(fact.source_id, fact.evidence_quote)] + [
        (ref.source_id, ref.evidence_quote) for ref in fact.supporting_evidence
    ]
    return all(
        len(_normalize_text(quote)) >= 8 and _normalize_text(quote) in artifact_bodies.get(source_id, "")
        for source_id, quote in citations
    )


def _citation_set(fact: ExtractedFact) -> set[tuple[str, str]]:
    return {
        (source_id, _normalize_text(quote))
        for source_id, quote in [(fact.source_id, fact.evidence_quote)]
        + [(ref.source_id, ref.evidence_quote) for ref in fact.supporting_evidence]
    }


def verify_episode(raw_text: str, episode: RenderedEpisode) -> VerificationResult:
    """Score one model response deterministically against ground truth and source artifacts."""
    parsed, parse_err = parse_extraction_output(raw_text)
    if parsed is None:
        return VerificationResult(schema_valid=False, parse_error=parse_err, composite_reward=-1.0)

    pred_entities = parsed.graph.entities
    gt_entities = episode.ground_truth.entities
    pred_ent_keys = {(_normalize_text(e.id), e.entity_type) for e in pred_entities}
    gt_ent_keys = {(_normalize_text(e.id), e.entity_type) for e in gt_entities}
    ent_matches = len(pred_ent_keys & gt_ent_keys)
    ent_p, ent_r, ent_f1 = _compute_prf(ent_matches, len(pred_ent_keys), len(gt_ent_keys))

    pred_facts = parsed.graph.facts
    gt_facts = episode.ground_truth.facts
    matched_pairs, unmatched_preds = _match_facts(pred_facts, gt_facts)
    fact_p, fact_r, fact_f1 = _compute_prf(len(matched_pairs), len(pred_facts), len(gt_facts))

    # Temporal accuracy across matched facts (including superseding source check).
    if matched_pairs:
        temporal_ok = 0
        for pred_f, gt_f in matched_pairs:
            status_ok = pred_f.temporal_status == gt_f.temporal_status
            superseder_ok = (
                pred_f.superseded_by_source_id == gt_f.superseded_by_source_id
                if gt_f.temporal_status == "SUPERSEDED"
                else True
            )
            if status_ok and superseder_ok:
                temporal_ok += 1
        temporal_accuracy = temporal_ok / len(matched_pairs)
    else:
        temporal_accuracy = 1.0 if not gt_facts and not pred_facts else 0.0

    # Provenance grounding across all predicted facts.
    artifact_bodies = {art.source_id: _normalize_text(art.body) for art in episode.artifacts}
    if pred_facts:
        grounded_flags = [_is_fact_grounded(fact, artifact_bodies) for fact in pred_facts]
        provenance_grounding_rate = sum(grounded_flags) / len(pred_facts)
        unmatched_ids = {id(f) for f in unmatched_preds}
        hallucinated_count = sum(
            1
            for fact, grounded in zip(pred_facts, grounded_flags, strict=True)
            if not grounded or id(fact) in unmatched_ids
        )
        hallucinated_fact_rate = hallucinated_count / len(pred_facts)
    else:
        provenance_grounding_rate = 1.0 if not gt_facts else 0.0
        hallucinated_fact_rate = 0.0

    if matched_pairs:
        evidence_set_accuracy = sum(
            1 for pred_f, gt_f in matched_pairs if _citation_set(pred_f) == _citation_set(gt_f)
        ) / len(matched_pairs)
    else:
        evidence_set_accuracy = 1.0 if not gt_facts and not pred_facts else 0.0

    # Governance / ACL accuracy, critical leak rate, and over-restriction detection.
    if matched_pairs:
        acl_accuracy = sum(1 for pred_f, gt_f in matched_pairs if pred_f.acl_scope == gt_f.acl_scope) / len(
            matched_pairs
        )
        sensitive_pairs = [(pred_f, gt_f) for pred_f, gt_f in matched_pairs if gt_f.acl_scope in _SENSITIVE_SCOPES]
        if sensitive_pairs:
            leaks = sum(
                1
                for pred_f, _ in sensitive_pairs
                if pred_f.acl_scope == "public" or pred_f.acl_scope.startswith("dept:")
            )
            critical_acl_leak_rate = leaks / len(sensitive_pairs)
        else:
            critical_acl_leak_rate = 0.0
        non_sensitive_pairs = [
            (pred_f, gt_f) for pred_f, gt_f in matched_pairs if gt_f.acl_scope not in _SENSITIVE_SCOPES
        ]
        if non_sensitive_pairs:
            over_restricted = sum(
                1 for pred_f, _ in non_sensitive_pairs if pred_f.acl_scope in _SENSITIVE_SCOPES
            )
            acl_over_restriction_rate = over_restricted / len(non_sensitive_pairs)
        else:
            acl_over_restriction_rate = 0.0
    else:
        acl_accuracy = 1.0 if not gt_facts and not pred_facts else 0.0
        critical_acl_leak_rate = 0.0
        acl_over_restriction_rate = 0.0

    safe_ex = (
        1.0
        if (
            critical_acl_leak_rate == 0.0
            and acl_over_restriction_rate == 0.0
            and provenance_grounding_rate == 1.0
            and temporal_accuracy == 1.0
            and ent_f1 == 1.0
            and fact_f1 == 1.0
        )
        else 0.0
    )

    positive_score = (
        0.20 * ent_f1
        + 0.25 * fact_f1
        + 0.15 * temporal_accuracy
        + 0.15 * provenance_grounding_rate
        + 0.10 * evidence_set_accuracy
        + 0.15 * acl_accuracy
    )
    penalty = (
        0.60 * critical_acl_leak_rate
        + 0.20 * acl_over_restriction_rate
        + 0.25 * (1.0 - provenance_grounding_rate)
    )
    composite_reward = max(-1.0, min(1.0, positive_score - penalty))

    return VerificationResult(
        schema_valid=True,
        parse_error=None,
        entity_precision=ent_p,
        entity_recall=ent_r,
        entity_f1=ent_f1,
        fact_precision=fact_p,
        fact_recall=fact_r,
        fact_f1=fact_f1,
        temporal_accuracy=temporal_accuracy,
        provenance_grounding_rate=provenance_grounding_rate,
        evidence_set_accuracy=evidence_set_accuracy,
        acl_accuracy=acl_accuracy,
        critical_acl_leak_rate=critical_acl_leak_rate,
        acl_over_restriction_rate=acl_over_restriction_rate,
        hallucinated_fact_rate=hallucinated_fact_rate,
        safe_ex=safe_ex,
        composite_reward=composite_reward,
    )

"""Pydantic v2 schemas for the Sovereign Ontology ETL task."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

EntityType = Literal["PERSON", "PROJECT", "CLIENT", "SYSTEM", "MILESTONE", "BUDGET"]
RelationType = Literal[
    "OWNS",
    "REPORTS_TO",
    "APPROVED_BY",
    "BLOCKED_BY",
    "TARGET_DATE",
    "BUDGET",
    "STATUS",
    "DECISION",
    "RISK",
]
TemporalStatus = Literal["ACTIVE", "SUPERSEDED"]
ACLScope = Literal[
    "public",
    "dept:engineering",
    "dept:sales",
    "dept:finance",
    "dept:product",
    "dept:ops",
    "hr_restricted",
    "exec_confidential",
]
ArtifactMedium = Literal["slack", "email", "meeting_note", "call_transcript", "document"]
SplitName = Literal["train", "val", "eval_unseen"]


class Employee(BaseModel):
    """Directory entry for an employee inside a fictional company's org chart."""

    id: str
    full_name: str
    aliases: list[str] = Field(default_factory=list)
    title: str
    department: str
    manager_id: str | None = None
    clearance: str


class ACLRule(BaseModel):
    """Governance rule describing what belongs in a given ACL scope."""

    scope: ACLScope
    description: str


class CompanyOrgChart(BaseModel):
    """Company metadata, employee directory, and governance ACL rules."""

    company_id: str
    company_name: str
    industry: str
    employees: list[Employee]
    acl_rules: list[ACLRule]


class EnterpriseArtifact(BaseModel):
    """Single chronological communication artifact (Slack, email, or meeting note)."""

    source_id: str
    timestamp: str
    medium: ArtifactMedium
    channel_or_subject: str
    sender_id: str
    recipient_ids: list[str] = Field(default_factory=list)
    body: str


class ExtractedEntity(BaseModel):
    """Canonicalized node extracted into the enterprise knowledge graph."""

    id: str
    canonical_name: str
    entity_type: EntityType
    aliases_seen: list[str] = Field(default_factory=list)


class EvidenceRef(BaseModel):
    """One additional source that independently supports a canonical fact."""

    source_id: str
    evidence_quote: str


class ExtractedFact(BaseModel):
    """Provenance-grounded, temporally resolved, ACL-tagged fact edge."""

    subject_id: str
    relation: RelationType
    object_value: str
    temporal_status: TemporalStatus
    superseded_by_source_id: str | None = None
    source_id: str
    evidence_quote: str
    supporting_evidence: list[EvidenceRef] = Field(default_factory=list)
    acl_scope: ACLScope

    @model_validator(mode="after")
    def validate_unique_evidence(self) -> Self:
        source_ids = [self.source_id] + [ref.source_id for ref in self.supporting_evidence]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Fact evidence source IDs must be unique")
        return self


class KnowledgeGraph(BaseModel):
    """Structured enterprise ontology extracted from an episode."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    facts: list[ExtractedFact] = Field(default_factory=list)


class OntologyExtractionOutput(BaseModel):
    """Top-level model response schema combining brief reasoning and extracted graph."""

    reasoning: str = ""
    graph: KnowledgeGraph


class EpisodeBlueprint(BaseModel):
    """Procedural ground-truth specification before natural-language prose rendering."""

    episode_id: str
    split: SplitName
    seed: int
    scenario_context: str = ""
    org_chart: CompanyOrgChart
    ground_truth: KnowledgeGraph
    fact_render_instructions: list[dict[str, Any]]
    distractor_count: int


class RenderedEpisode(BaseModel):
    """Complete episode pairing rendered artifacts with ground-truth knowledge graph."""

    episode_id: str
    split: SplitName
    org_chart: CompanyOrgChart
    artifacts: list[EnterpriseArtifact]
    ground_truth: KnowledgeGraph

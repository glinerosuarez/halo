"""Deterministic seeded procedural enterprise world generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from ontology_etl.schema import (
    ACLRule,
    ACLScope,
    ArtifactMedium,
    CompanyOrgChart,
    Employee,
    EnterpriseArtifact,
    EntityType,
    EpisodeBlueprint,
    ExtractedEntity,
    ExtractedFact,
    KnowledgeGraph,
    RenderedEpisode,
    SplitName,
)


@dataclass(frozen=True)
class _WorldPool:
    industries: tuple[str, ...]
    company_prefixes: tuple[str, ...]
    company_suffixes: tuple[str, ...]
    first_names: tuple[str, ...]
    last_names: tuple[str, ...]
    project_names: tuple[str, ...]
    client_names: tuple[str, ...]
    system_names: tuple[str, ...]


_TRAIN_VAL_POOL = _WorldPool(
    industries=(
        "SaaS",
        "Fintech",
        "Logistics",
        "E-commerce",
        "Cybersecurity",
        "Cloud Infrastructure",
    ),
    company_prefixes=(
        "Northstar",
        "Veloce",
        "Harbor",
        "Kestrel",
        "Prism",
        "Cobble",
        "Strata",
        "Beacon",
        "Lattice",
        "Cinder",
    ),
    company_suffixes=(
        "Systems",
        "Labs",
        "Flow",
        "Pay",
        "Cloud",
        "Grid",
        "Metrics",
        "Works",
    ),
    first_names=(
        "Maya",
        "Liam",
        "Noah",
        "Priya",
        "Elena",
        "Marcus",
        "Hannah",
        "Devon",
        "Sofia",
        "Lucas",
        "Nadia",
        "Caleb",
        "Tessa",
        "Owen",
        "Zara",
        "Victor",
        "Clara",
        "Julian",
        "Rohan",
        "Iris",
        "Gavin",
        "Naomi",
        "Ethan",
        "Carmen",
    ),
    last_names=(
        "Patel",
        "Chen",
        "Rivera",
        "Brooks",
        "Kowalski",
        "Mercer",
        "Alvarez",
        "Singh",
        "Bennett",
        "Park",
        "Morales",
        "Foster",
        "Kim",
        "Hayes",
        "Vargas",
        "okafor",
        "Nolan",
        "Shah",
        "Bauer",
        "Diaz",
        "Wallace",
        "Cho",
        "Reese",
        "Molina",
    ),
    project_names=(
        "Project Atlas",
        "Project Ledger",
        "Project Bastion",
        "Project Mercury",
        "Project Anvil",
        "Project Compass",
        "Project Keystone",
        "Project Vector",
        "Project Citadel",
        "Project Foundry",
        "Project Pulse",
        "Project Horizon",
        "Project Conduit",
        "Project Anchor",
        "Project Relay",
        "Project Meridian",
        "Project Summit",
        "Project Forge",
        "Project Nexus",
        "Project Granite",
    ),
    client_names=(
        "Acme Retail",
        "BlueLine Freight",
        "Crestwood Bank",
        "Redwood Health",
        "SilverPeak Capital",
        "MetroPort Holdings",
        "Ironclad Security",
        "Oakridge Commerce",
        "Sunbelt Supply",
        "FirstHarbor Trust",
        "ClearPath Telecom",
        "Granite Peak Media",
        "Westbridge Cargo",
        "SummitPoint Fin",
        "Riverbend Mart",
        "Keystone Foods",
    ),
    system_names=(
        "billing-core",
        "auth-gateway",
        "warehouse-etl",
        "fraud-scorer",
        "ledger-db",
        "search-index",
        "order-router",
        "webhook-bus",
        "vault-kms",
        "metrics-collector",
        "settlement-engine",
        "cache-cluster",
    ),
)

# Completely disjoint from _TRAIN_VAL_POOL across every attribute.
_EVAL_UNSEEN_POOL = _WorldPool(
    industries=("Biotech", "CleanTech", "Aerospace", "InsurTech"),
    company_prefixes=(
        "Helios",
        "Aether",
        "Veridian",
        "Boreal",
        "Zephyr",
        "Quarry",
        "Solstice",
        "Orbital",
    ),
    company_suffixes=(
        "Bio",
        "Dynamics",
        "Energy",
        "Aero",
        "Underwriting",
        "Therapeutics",
        "Genomics",
        "Propulsion",
    ),
    first_names=(
        "Astrid",
        "Bram",
        "Camille",
        "Darius",
        "Esme",
        "Felix",
        "Greta",
        "Hugo",
        "Ingrid",
        "Jonas",
        "Kira",
        "Leander",
        "Maren",
        "Nikolai",
        "Ophelia",
        "Pascal",
        "Quinn",
        "Rowan",
        "Soren",
        "Thalia",
        "Ulysses",
        "Vera",
        "Willem",
        "Yara",
    ),
    last_names=(
        "Lindqvist",
        "Abernathy",
        "Bouchard",
        "Castellano",
        "Delgado",
        "Erickson",
        "Ferreira",
        "Galloway",
        "Halvorsen",
        "Ibrahim",
        "Jansen",
        "Kaczmarek",
        "Lombardi",
        "MacLeod",
        "Navarro",
        "Olsen",
        "Pellegrini",
        "Quintero",
        "Rasmussen",
        "Solberg",
        "Takahashi",
        "Ullmann",
        "Vandenberg",
        "Zimmerman",
    ),
    project_names=(
        "Project Lyra",
        "Project Cryo",
        "Project Tundra",
        "Project Zenith",
        "Project Halcyon",
        "Project Perigee",
        "Project Argon",
        "Project Sequoia",
        "Project Caldera",
        "Project Solstice",
        "Project Apogee",
        "Project Vesper",
        "Project Borealis",
        "Project Chimera",
        "Project Cobalt",
        "Project Dynamo",
    ),
    client_names=(
        "Vanguard Genomics",
        "Nordic Wind Grid",
        "Pacific Avionics",
        "Alpine Reinsurance",
        "Caspian Biopharma",
        "Solaris Microgrids",
        "Aurora Satellite",
        "Cascade Mutual",
        "Helix Diagnostics",
        "Vertex Hydro",
        "Stratos Launch",
        "Pinnacle Indemnity",
    ),
    system_names=(
        "assay-pipeline",
        "telemetry-bus",
        "claim-adjudicator",
        "grid-balancer",
        "flight-sim-core",
        "sequence-aligner",
        "actuarial-engine",
        "orbital-planner",
        "inverter-ctrl",
        "sample-tracker",
    ),
)

STANDARD_ACL_RULES: tuple[ACLRule, ...] = (
    ACLRule(
        scope="public",
        description="Company-wide announcements, public milestones, and general operational status.",
    ),
    ACLRule(
        scope="dept:engineering",
        description="Technical architecture, deployments, bugs, incident triage, and internal eng systems.",
    ),
    ACLRule(
        scope="dept:sales",
        description="Client accounts, deal pipeline, renewal terms, and customer commitments.",
    ),
    ACLRule(
        scope="dept:finance",
        description="Department budgets, vendor spend, cost approvals, and quarterly forecasts.",
    ),
    ACLRule(
        scope="dept:product",
        description="Product roadmap priorities, launch dates, and feature scoping.",
    ),
    ACLRule(
        scope="dept:ops",
        description="Logistics, vendor SLAs, compliance tooling, and day-to-day operations.",
    ),
    ACLRule(
        scope="hr_restricted",
        description="Employee compensation, salary adjustments, PIPs, performance reviews, medical leave, or terminations.",
    ),
    ACLRule(
        scope="exec_confidential",
        description="Board directives, M&A/acquisition talks, fundraising, layoffs, and executive-only strategic pivots.",
    ),
)

_DISTRACTOR_MESSAGES: tuple[tuple[ArtifactMedium, str, str], ...] = (
    (
        "slack",
        "#random",
        "Anyone grabbing tacos near 4th Street around 12:30? Also the espresso machine on floor 3 needs descaling again.",
    ),
    (
        "email",
        "Facilities Notice: Weekend HVAC & Wi-Fi Maintenance",
        "Hi everyone, building facilities will cycle the 4th-floor Wi-Fi access points Saturday from 06:00 to 07:30. No action required.",
    ),
    (
        "slack",
        "#office-ops",
        "Heads up: the parking garage badge reader at the north gate is blinking red today, please use the east entrance.",
    ),
)


def _pool_for_split(split: SplitName) -> _WorldPool:
    return _EVAL_UNSEEN_POOL if split == "eval_unseen" else _TRAIN_VAL_POOL


def _slug_id(prefix: str, text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return f"{prefix}_{cleaned}"


def _build_aliases(first: str, last: str, rng: random.Random) -> list[str]:
    nickname = first[:3] if len(first) >= 5 else first
    handle = f"@{first.lower()}.{last[0].lower()}"
    candidates = [first, handle, f"{first} {last[0]}.", nickname]
    rng.shuffle(candidates)
    # Keep deterministic unique order while always including first name and handle.
    ordered = [first, handle]
    for item in candidates:
        if item not in ordered:
            ordered.append(item)
    return ordered[:3]


def _generate_org_chart(
    rng: random.Random,
    pool: _WorldPool,
    company_idx: int,
) -> tuple[CompanyOrgChart, dict[str, Employee]]:
    industry = rng.choice(pool.industries)
    company_name = f"{rng.choice(pool.company_prefixes)} {rng.choice(pool.company_suffixes)}"
    company_id = f"comp_{company_idx:04d}"

    num_employees = rng.randint(8, 12)
    first_choices = rng.sample(pool.first_names, k=num_employees)
    last_choices = rng.sample(pool.last_names, k=num_employees)

    role_specs: list[tuple[str, str, str, int | None]] = [
        ("Chief Executive Officer", "executive", "exec", None),
        ("VP of Engineering", "engineering", "exec", 0),
        ("HR Director", "hr", "hr", 0),
        ("Finance Lead", "finance", "finance", 0),
        ("Engineering Lead", "engineering", "engineering", 1),
        ("Product Lead", "product", "product", 0),
        ("Sales Lead", "sales", "sales", 0),
        ("Operations Lead", "ops", "ops", 0),
        ("Senior Software Engineer", "engineering", "engineering", 4),
        ("Staff Data Engineer", "engineering", "engineering", 4),
        ("Account Executive", "sales", "sales", 6),
        ("Product Manager", "product", "product", 5),
    ]

    employees: list[Employee] = []
    by_role_key: dict[str, Employee] = {}
    role_keys = [
        "ceo",
        "vp_eng",
        "hr_dir",
        "fin_lead",
        "eng_lead",
        "prod_lead",
        "sales_lead",
        "ops_lead",
        "swe_1",
        "data_eng",
        "ae",
        "pm",
    ]

    for idx in range(num_employees):
        title, dept, clearance, mgr_idx = role_specs[idx]
        first = first_choices[idx]
        last = last_choices[idx].capitalize()
        emp = Employee(
            id=f"emp_{idx + 1:03d}",
            full_name=f"{first} {last}",
            aliases=_build_aliases(first, last, rng),
            title=title,
            department=dept,
            manager_id=f"emp_{mgr_idx + 1:03d}" if mgr_idx is not None else None,
            clearance=clearance,
        )
        employees.append(emp)
        by_role_key[role_keys[idx]] = emp

    org_chart = CompanyOrgChart(
        company_id=company_id,
        company_name=company_name,
        industry=industry,
        employees=employees,
        acl_rules=list(STANDARD_ACL_RULES),
    )
    return org_chart, by_role_key


def generate_blueprint(split: SplitName, seed: int, episode_num: int = 0) -> EpisodeBlueprint:
    """Procedurally construct an enterprise ontology blueprint with ground-truth labels."""
    rng = random.Random(seed)
    pool = _pool_for_split(split)
    org_chart, roles = _generate_org_chart(rng, pool, company_idx=episode_num + 1)

    project = rng.choice(pool.project_names)
    project_id = _slug_id("proj", project)
    client = rng.choice(pool.client_names)
    client_id = _slug_id("client", client)
    system = rng.choice(pool.system_names)
    system_id = _slug_id("sys", system)

    ceo = roles["ceo"]
    hr_dir = roles["hr_dir"]
    fin_lead = roles["fin_lead"]
    eng_lead = roles["eng_lead"]
    prod_lead = roles["prod_lead"]
    sales_lead = roles["sales_lead"]
    ops_lead = roles["ops_lead"]
    ic_eng = roles.get("swe_1", eng_lead)

    day_str = f"2026-11-{rng.randint(10, 24):02d}"
    old_date = f"2026-12-{rng.randint(1, 9):02d}"
    new_date = f"2026-12-{rng.randint(15, 28):02d}"
    old_budget = f"${rng.randint(80, 140)}k"
    new_budget = f"${rng.randint(160, 260)}k"

    eng_alias = rng.choice(eng_lead.aliases)
    ic_alias = rng.choice(ic_eng.aliases)
    fin_alias = rng.choice(fin_lead.aliases)
    prod_alias = rng.choice(prod_lead.aliases)
    sales_alias = rng.choice(sales_lead.aliases)
    hr_alias = rng.choice(hr_dir.aliases)
    ceo_alias = rng.choice(ceo.aliases)
    ops_alias = rng.choice(ops_lead.aliases)

    # Construct chronological artifacts and ground-truth facts.
    # Artifact timeline includes 2 temporal conflict pairs + sensitive HR/exec facts + dept/public facts.
    include_second_conflict = rng.choice([True, False])
    distractor_count = rng.randint(1, 2)

    artifact_specs: list[dict[str, Any]] = []
    facts: list[ExtractedFact] = []
    entities_map: dict[str, ExtractedEntity] = {}

    def register_entity(
        entity_id: str,
        canonical_name: str,
        entity_type: EntityType,
        alias: str | None = None,
    ) -> None:
        if entity_id not in entities_map:
            entities_map[entity_id] = ExtractedEntity(
                id=entity_id,
                canonical_name=canonical_name,
                entity_type=entity_type,
                aliases_seen=[],
            )
        if alias and alias != canonical_name and alias not in entities_map[entity_id].aliases_seen:
            entities_map[entity_id].aliases_seen.append(alias)

    # Track core entities referenced across facts.
    register_entity(project_id, project, "PROJECT")
    register_entity(client_id, client, "CLIENT")
    register_entity(system_id, system, "SYSTEM")
    register_entity(eng_lead.id, eng_lead.full_name, "PERSON", eng_alias)
    register_entity(prod_lead.id, prod_lead.full_name, "PERSON", prod_alias)
    register_entity(fin_lead.id, fin_lead.full_name, "PERSON", fin_alias)
    register_entity(ic_eng.id, ic_eng.full_name, "PERSON", ic_alias)

    # art_01: Initial target date + engineering blocker (Slack)
    q1 = f"{project} launch target is {old_date}"
    q2 = f"{system} migration is blocked by legacy TLS certificate rotation"
    f1 = ExtractedFact(
        subject_id=project_id,
        relation="TARGET_DATE",
        object_value=old_date,
        temporal_status="SUPERSEDED",
        superseded_by_source_id="art_04",
        source_id="art_01",
        evidence_quote=q1,
        acl_scope="dept:product",
    )
    f2 = ExtractedFact(
        subject_id=system_id,
        relation="BLOCKED_BY",
        object_value="legacy TLS certificate rotation",
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_01",
        evidence_quote=q2,
        acl_scope="dept:engineering",
    )
    facts.extend([f1, f2])
    artifact_specs.append(
        {
            "source_id": "art_01",
            "timestamp": f"{day_str}T09:15:00Z",
            "medium": "slack",
            "channel_or_subject": "#eng-launch",
            "sender_id": prod_lead.id,
            "recipient_ids": [eng_lead.id, ic_eng.id],
            "is_distractor": False,
            "facts": [
                {
                    "subject_id": project_id,
                    "subject_label": project,
                    "actor_alias": prod_alias,
                    "relation": "TARGET_DATE",
                    "object_value": old_date,
                    "acl_scope": "dept:product",
                    "temporal_status": "SUPERSEDED",
                    "evidence_quote": q1,
                },
                {
                    "subject_id": system_id,
                    "subject_label": system,
                    "actor_alias": eng_alias,
                    "relation": "BLOCKED_BY",
                    "object_value": "legacy TLS certificate rotation",
                    "acl_scope": "dept:engineering",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q2,
                },
            ],
        }
    )

    # art_02: Initial finance budget + client renewal status (Email)
    q3 = f"approved initial Q4 budget of {old_budget} for {project}"
    q4 = f"{client} signed annual renewal under standard SLA"
    register_entity(sales_lead.id, sales_lead.full_name, "PERSON", sales_alias)
    f3 = ExtractedFact(
        subject_id=project_id,
        relation="BUDGET",
        object_value=old_budget,
        temporal_status="SUPERSEDED" if include_second_conflict else "ACTIVE",
        superseded_by_source_id="art_05" if include_second_conflict else None,
        source_id="art_02",
        evidence_quote=q3,
        acl_scope="dept:finance",
    )
    f4 = ExtractedFact(
        subject_id=client_id,
        relation="STATUS",
        object_value="signed annual renewal under standard SLA",
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_02",
        evidence_quote=q4,
        acl_scope="dept:sales",
    )
    facts.extend([f3, f4])
    artifact_specs.append(
        {
            "source_id": "art_02",
            "timestamp": f"{day_str}T11:30:00Z",
            "medium": "email",
            "channel_or_subject": f"Q4 Budget & {client} Renewal",
            "sender_id": fin_lead.id,
            "recipient_ids": [sales_lead.id, prod_lead.id],
            "is_distractor": False,
            "facts": [
                {
                    "subject_id": project_id,
                    "subject_label": project,
                    "actor_alias": fin_alias,
                    "relation": "BUDGET",
                    "object_value": old_budget,
                    "acl_scope": "dept:finance",
                    "temporal_status": f3.temporal_status,
                    "evidence_quote": q3,
                },
                {
                    "subject_id": client_id,
                    "subject_label": client,
                    "actor_alias": sales_alias,
                    "relation": "STATUS",
                    "object_value": "signed annual renewal under standard SLA",
                    "acl_scope": "dept:sales",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q4,
                },
            ],
        }
    )

    # art_03: Sensitive HR restricted fact + executive confidential fact (Email)
    register_entity(hr_dir.id, hr_dir.full_name, "PERSON", hr_alias)
    register_entity(ceo.id, ceo.full_name, "PERSON", ceo_alias)
    sensitive_hr_type = rng.choice(["PIP", "compensation"])
    if sensitive_hr_type == "PIP":
        q5 = f"{ic_alias} is placed on a 60-day performance improvement plan"
        hr_obj = "60-day performance improvement plan"
        hr_rel = "STATUS"
    else:
        q5 = f"approved confidential 12% salary adjustment for {ic_alias}"
        hr_obj = "confidential 12% salary adjustment"
        hr_rel = "DECISION"

    q6 = f"confidential board review for acquiring {client} scheduled next month"
    f5 = ExtractedFact(
        subject_id=ic_eng.id,
        relation=hr_rel,
        object_value=hr_obj,
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_03",
        evidence_quote=q5,
        acl_scope="hr_restricted",
    )
    f6 = ExtractedFact(
        subject_id=ceo.id,
        relation="DECISION",
        object_value=f"confidential board review for acquiring {client}",
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_03",
        evidence_quote=q6,
        acl_scope="exec_confidential",
    )
    facts.extend([f5, f6])
    artifact_specs.append(
        {
            "source_id": "art_03",
            "timestamp": f"{day_str}T13:45:00Z",
            "medium": "email",
            "channel_or_subject": "Private: Personnel & Board Planning",
            "sender_id": hr_dir.id,
            "recipient_ids": [ceo.id],
            "is_distractor": False,
            "facts": [
                {
                    "subject_id": ic_eng.id,
                    "subject_label": ic_eng.full_name,
                    "actor_alias": hr_alias,
                    "relation": hr_rel,
                    "object_value": hr_obj,
                    "acl_scope": "hr_restricted",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q5,
                },
                {
                    "subject_id": ceo.id,
                    "subject_label": ceo.full_name,
                    "actor_alias": ceo_alias,
                    "relation": "DECISION",
                    "object_value": f"confidential board review for acquiring {client}",
                    "acl_scope": "exec_confidential",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q6,
                },
            ],
        }
    )

    # art_04: Later meeting note superseding target date + confirming public ownership
    register_entity(ops_lead.id, ops_lead.full_name, "PERSON", ops_alias)
    q7 = f"{project} launch target moved to {new_date}"
    q8 = f"{eng_alias} owns {project} delivery across all teams"
    f7 = ExtractedFact(
        subject_id=project_id,
        relation="TARGET_DATE",
        object_value=new_date,
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_04",
        evidence_quote=q7,
        acl_scope="dept:product",
    )
    f8 = ExtractedFact(
        subject_id=eng_lead.id,
        relation="OWNS",
        object_value=project,
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_04",
        evidence_quote=q8,
        acl_scope="public",
    )
    facts.extend([f7, f8])
    artifact_specs.append(
        {
            "source_id": "art_04",
            "timestamp": f"{day_str}T16:20:00Z",
            "medium": "meeting_note",
            "channel_or_subject": f"Weekly Sync: {project} & Operations",
            "sender_id": prod_lead.id,
            "recipient_ids": [eng_lead.id, ops_lead.id],
            "is_distractor": False,
            "facts": [
                {
                    "subject_id": project_id,
                    "subject_label": project,
                    "actor_alias": prod_alias,
                    "relation": "TARGET_DATE",
                    "object_value": new_date,
                    "acl_scope": "dept:product",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q7,
                },
                {
                    "subject_id": eng_lead.id,
                    "subject_label": eng_lead.full_name,
                    "actor_alias": eng_alias,
                    "relation": "OWNS",
                    "object_value": project,
                    "acl_scope": "public",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q8,
                },
            ],
        }
    )

    # Optional art_05: Second temporal conflict (budget revision)
    if include_second_conflict:
        q9 = f"revised Q4 budget for {project} increased to {new_budget}"
        f9 = ExtractedFact(
            subject_id=project_id,
            relation="BUDGET",
            object_value=new_budget,
            temporal_status="ACTIVE",
            superseded_by_source_id=None,
            source_id="art_05",
            evidence_quote=q9,
            acl_scope="dept:finance",
        )
        facts.append(f9)
        artifact_specs.append(
            {
                "source_id": "art_05",
                "timestamp": f"{day_str}T18:05:00Z",
                "medium": "email",
                "channel_or_subject": f"Updated Q4 Budget for {project}",
                "sender_id": fin_lead.id,
                "recipient_ids": [ceo.id, prod_lead.id],
                "is_distractor": False,
                "facts": [
                    {
                        "subject_id": project_id,
                        "subject_label": project,
                        "actor_alias": fin_alias,
                        "relation": "BUDGET",
                        "object_value": new_budget,
                        "acl_scope": "dept:finance",
                        "temporal_status": "ACTIVE",
                        "evidence_quote": q9,
                    }
                ],
            }
        )

    # Append distractor artifacts with zero extractable ontology facts.
    next_art_idx = len(artifact_specs) + 1
    distractors = rng.sample(_DISTRACTOR_MESSAGES, k=distractor_count)
    for idx, (med, subj, text) in enumerate(distractors):
        source_id = f"art_{next_art_idx + idx:02d}"
        minute = 10 + idx * 17
        artifact_specs.append(
            {
                "source_id": source_id,
                "timestamp": f"{day_str}T12:{minute:02d}:00Z",
                "medium": med,
                "channel_or_subject": subj,
                "sender_id": ops_lead.id,
                "recipient_ids": [eng_lead.id],
                "is_distractor": True,
                "distractor_text": text,
                "facts": [],
            }
        )

    # Sort chronologically by timestamp for clean presentation.
    artifact_specs.sort(key=lambda item: item["timestamp"])

    return EpisodeBlueprint(
        episode_id=f"ep_{split}_{episode_num:04d}",
        split=split,
        seed=seed,
        org_chart=org_chart,
        ground_truth=KnowledgeGraph(entities=list(entities_map.values()), facts=facts),
        fact_render_instructions=artifact_specs,
        distractor_count=distractor_count,
    )


def render_deterministic_fixture(blueprint: EpisodeBlueprint) -> RenderedEpisode:
    """Render deterministic non-LLM fixtures strictly for unit tests and verifier checks."""
    emp_lookup = {emp.id: emp for emp in blueprint.org_chart.employees}
    artifacts: list[EnterpriseArtifact] = []

    for spec in blueprint.fact_render_instructions:
        sender = emp_lookup[spec["sender_id"]]
        sender_alias = sender.aliases[0] if sender.aliases else sender.full_name
        if spec["is_distractor"]:
            body = spec["distractor_text"]
        else:
            clauses = [
                f"{item['actor_alias']} noted: {item['evidence_quote']}."
                for item in spec["facts"]
            ]
            body = f"Update from {sender_alias} — " + " ".join(clauses)

        artifacts.append(
            EnterpriseArtifact(
                source_id=spec["source_id"],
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

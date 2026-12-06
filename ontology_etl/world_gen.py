"""Deterministic seeded procedural enterprise world generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from ontology_etl.schema import (
    ACLRule,
    ArtifactMedium,
    CompanyOrgChart,
    CompanyProduct,
    CompanyProfile,
    Employee,
    EnterpriseArtifact,
    EntityType,
    EpisodeBlueprint,
    EvidenceRef,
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


@dataclass(frozen=True)
class _Scenario:
    name: str
    context: str
    workstream: str
    blocker: str
    client_status: str
    project_risk: str
    board_review: str
    budget_direction: str


_SCENARIOS: tuple[_Scenario, ...] = (
    _Scenario(
        "growth_surge",
        "A product went viral and customer onboarding is growing faster than the team can support.",
        "rollout",
        "database connection saturation during customer onboarding",
        "expanded onboarding volume after a viral product launch",
        "onboarding demand is stretching the {project} support capacity",
        "capacity investment for the customer growth surge",
        "increase",
    ),
    _Scenario(
        "revenue_pressure",
        "Revenue is below plan and leaders are reducing costs while preserving customer commitments.",
        "release",
        "the retirement of the legacy build runner under the cost program",
        "paused its annual renewal pending a pricing review",
        "the spending cap puts {project} delivery capacity at risk",
        "the cost reduction plan and customer retention",
        "decrease",
    ),
    _Scenario(
        "supplier_failure",
        "A supplier went bankrupt, interrupting an input feed that the delivery team depends on.",
        "delivery",
        "an upstream parts data feed outage after the supplier bankruptcy",
        "requested a revised delivery schedule after the supplier disruption",
        "the supplier interruption threatens {project} delivery",
        "a replacement supplier and continuity funding",
        "increase",
    ),
    _Scenario(
        "tool_migration",
        "The company is migrating its CI tooling and teams must update repositories to meet a new policy.",
        "migration",
        "the required CI runner policy update",
        "renewed its service contract under revised delivery terms",
        "repositories missing the CI update put {project} delivery at risk",
        "the CI migration and tool consolidation plan",
        "decrease",
    ),
)

_EVAL_SCENARIOS: tuple[_Scenario, ...] = (
    _Scenario(
        "leadership_transition",
        "An unexpected CEO departure has left decision rights unsettled while customer work continues.",
        "release",
        "a frozen approval workflow during the executive transition",
        "requested clarity on the roadmap after the leadership change",
        "the leadership transition puts {project} decision timing at risk",
        "an interim executive appointment and roadmap continuity",
        "decrease",
    ),
    _Scenario(
        "regulatory_hold",
        "A new external requirement has paused part of the delivery plan while compliance evidence is prepared.",
        "deployment",
        "the required data-retention control update",
        "deferred deployment until compliance evidence is available",
        "the regulatory hold threatens {project} delivery",
        "compliance remediation and customer impact",
        "increase",
    ),
)

_OFFERINGS: dict[str, tuple[str, str, tuple[tuple[str, str], ...]]] = {
    "SaaS": (
        "operations teams",
        "customer organizations",
        (("Workflow", "workflow analytics software"), ("Automation", "team automation tools")),
    ),
    "Fintech": (
        "banks and payment teams",
        "customer organizations",
        (("Payments", "a payments API"), ("Risk", "transaction risk monitoring software")),
    ),
    "Logistics": (
        "carriers and shippers",
        "customer organizations",
        (("Routing", "shipment orchestration software"), ("Warehouse", "warehouse forecasting tools")),
    ),
    "E-commerce": (
        "merchants and consumer brands",
        "merchant accounts",
        (("Storefront", "a commerce storefront platform"), ("Orders", "order analytics software")),
    ),
    "Cybersecurity": (
        "security teams",
        "customer organizations",
        (("Identity", "identity threat detection software"), ("Response", "an incident response console")),
    ),
    "Cloud Infrastructure": (
        "cloud engineering teams",
        "customer organizations",
        (("Compute", "managed compute services"), ("Observe", "an observability platform")),
    ),
    "Biotech": (
        "research labs and drug developers",
        "institutional customers",
        (("Assay", "assay workflow software"), ("Trace", "a sample traceability system")),
    ),
    "CleanTech": (
        "utilities and energy developers",
        "institutional customers",
        (("Grid", "grid forecasting software"), ("Assets", "energy asset monitoring tools")),
    ),
    "Aerospace": (
        "aircraft manufacturers and operators",
        "institutional customers",
        (("Telemetry", "flight telemetry software"), ("Parts", "a component traceability system")),
    ),
    "InsurTech": (
        "insurers and brokers",
        "customer organizations",
        (("Claims", "claims workflow software"), ("Underwrite", "underwriting analytics tools")),
    ),
}

_SUFFIX_BY_INDUSTRY: dict[str, tuple[str, ...]] = {
    "SaaS": ("Systems", "Labs", "Metrics", "Works"),
    "Fintech": ("Pay", "Flow", "Metrics"),
    "Logistics": ("Grid", "Flow", "Systems"),
    "E-commerce": ("Works", "Flow", "Metrics"),
    "Cybersecurity": ("Systems", "Labs", "Cloud"),
    "Cloud Infrastructure": ("Cloud", "Grid", "Systems"),
    "Biotech": ("Bio", "Therapeutics", "Genomics"),
    "CleanTech": ("Energy", "Dynamics"),
    "Aerospace": ("Aero", "Propulsion", "Dynamics"),
    "InsurTech": ("Underwriting", "Dynamics"),
}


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

_DISTRACTOR_MESSAGES: tuple[tuple[ArtifactMedium, str, str, str], ...] = (
    (
        "slack",
        "#random",
        "Anyone at {company} grabbing tacos near 4th Street around 12:30? The espresso machine on floor 3 needs descaling again.",
        "ops_lead",
    ),
    (
        "email",
        "Facilities Notice: Weekend HVAC & Wi-Fi Maintenance",
        "Hi {company} team, building facilities will cycle the 4th-floor Wi-Fi access points Saturday from 06:00 to 07:30. No action required.",
        "ops_lead",
    ),
    (
        "slack",
        "#office-ops",
        "Heads up, {company} colleagues: the north garage badge reader is blinking red today. Please use the east entrance.",
        "ops_lead",
    ),
    (
        "email",
        "People Team: Service Anniversary",
        "Please join the {company} People Team in celebrating a teammate's service anniversary this week. Add a note to the team card if you would like to.",
        "hr_dir",
    ),
    (
        "email",
        "Company Events: Friday Gathering",
        "The {company} social committee is hosting a Friday gathering in the lounge. Snacks and nonalcoholic drinks will be available.",
        "ops_lead",
    ),
    (
        "slack",
        "#announcements",
        "The {company} office library shelf has moved beside the break room. Please return borrowed books there.",
        "ops_lead",
    ),
    (
        "document",
        "Confluence Weekly Digest",
        "{company} Confluence digest: The team onboarding checklist and office guide were edited this week. The change summary is available from the intranet home page.",
        "system:confluence",
    ),
    (
        "meeting_note",
        "All Hands Planning Notes",
        "The next {company} all-hands agenda includes team introductions, a guest speaker, and time for questions.",
        "ops_lead",
    ),
    (
        "email",
        "A note from the CEO",
        "Thank you, {company} colleagues, for the care you have shown one another this month. I appreciated the questions at our recent all-hands.",
        "ceo",
    ),
)

_EVAL_DISTRACTOR_MESSAGES: tuple[tuple[ArtifactMedium, str, str, str], ...] = (
    (
        "slack",
        "#random",
        "Does anyone at {company} have a recommendation for a board game that works with a large group?",
        "ops_lead",
    ),
    (
        "email",
        "People Team: Volunteer Social",
        "The {company} volunteer social is open for sign-ups. Participation is optional, and guests are welcome.",
        "hr_dir",
    ),
    (
        "document",
        "Confluence: Visitor Guide",
        "The {company} visitor guide has a new kitchen etiquette section and a refreshed map of the reception area.",
        "system:confluence",
    ),
    (
        "email",
        "CEO note: Welcoming colleagues",
        "I want to thank everyone at {company} who helped welcome our newest colleagues this week.",
        "ceo",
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


def _generate_company_profile(
    rng: random.Random, company_name: str, industry: str, operating_context: str
) -> CompanyProfile:
    buyers, customer_unit, offerings = _OFFERINGS[industry]
    scale = rng.choices(("small", "midmarket", "enterprise"), weights=(4, 4, 2))[0]
    institutional = customer_unit == "institutional customers"
    if scale == "small":
        employee_count = rng.randint(80, 390)
        customer_count = rng.randint(15, 120) if institutional else rng.randint(40, 450)
        ownership = "private"
        founded_year = rng.randint(2012, 2022)
    elif scale == "midmarket":
        employee_count = rng.randint(900, 6500)
        customer_count = rng.randint(100, 900) if institutional else rng.randint(700, 7500)
        ownership = rng.choice(("private", "public"))
        founded_year = rng.randint(1998, 2015)
    else:
        employee_count = rng.randint(14000, 68000)
        customer_count = rng.randint(900, 5000) if institutional else rng.randint(9000, 85000)
        ownership = "public"
        founded_year = rng.randint(1965, 2005)
    fortune_500 = scale == "enterprise" and rng.choice((True, False))
    headquarters = rng.choice(("Austin, Texas", "Seattle, Washington", "Chicago, Illinois", "Boston, Massachusetts"))
    if not fortune_500:
        headquarters = rng.choice(
            (headquarters, "Toronto, Canada", "London, United Kingdom", "Berlin, Germany", "Bogotá, Colombia")
        )
    product_count = rng.choice((1, 2)) if scale == "small" else 2
    prefix = company_name.split()[0]
    products = [
        CompanyProduct(name=f"{prefix} {name}", description=description)
        for name, description in offerings[:product_count]
    ]
    descriptions = " and ".join(product.description for product in products)
    return CompanyProfile(
        description=f"{company_name} provides {descriptions} for {buyers}.",
        headquarters=headquarters,
        founded_year=founded_year,
        employee_count=employee_count,
        customer_count=customer_count,
        customer_unit=customer_unit,
        ownership=ownership,
        fortune_500=fortune_500,
        primary_buyers=buyers,
        products=products,
        operating_context=operating_context,
    )


def _generate_org_chart(
    rng: random.Random,
    pool: _WorldPool,
    company_idx: int,
    operating_context: str,
) -> tuple[CompanyOrgChart, dict[str, Employee]]:
    industry = rng.choice(pool.industries)
    company_name = f"{rng.choice(pool.company_prefixes)} {rng.choice(_SUFFIX_BY_INDUSTRY[industry])}"
    company_id = f"comp_{company_idx:04d}"
    profile = _generate_company_profile(rng, company_name, industry, operating_context)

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
        profile=profile,
        employees=employees,
        acl_rules=list(STANDARD_ACL_RULES),
    )
    return org_chart, by_role_key


def generate_blueprint(split: SplitName, seed: int, episode_num: int = 0) -> EpisodeBlueprint:
    """Procedurally construct an enterprise ontology blueprint with ground-truth labels."""
    rng = random.Random(seed)
    pool = _pool_for_split(split)
    scenario = rng.choice(_EVAL_SCENARIOS if split == "eval_unseen" else _SCENARIOS)
    org_chart, roles = _generate_org_chart(rng, pool, company_idx=episode_num + 1, operating_context=scenario.context)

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
    date_shift = rng.choice(("earlier", "later"))
    early_date = f"2026-12-{rng.randint(1, 9):02d}"
    late_date = f"2026-12-{rng.randint(15, 28):02d}"
    old_date, new_date = (late_date, early_date) if date_shift == "earlier" else (early_date, late_date)
    lower_budget = f"${rng.randint(80, 140)}k"
    higher_budget = f"${rng.randint(160, 260)}k"
    old_budget, new_budget = (
        (higher_budget, lower_budget) if scenario.budget_direction == "decrease" else (lower_budget, higher_budget)
    )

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
    include_project_risk = rng.choice([True, False])
    repeat_channels = rng.sample(("jira", "call", "confluence"), k=rng.randint(0, 3))
    distractor_count = rng.randint(3, 4)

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
    q1 = rng.choice(
        (
            f"{project} {scenario.workstream} target is {old_date}",
            f"{old_date} is the current target for {project} {scenario.workstream}",
        )
    )
    q2 = f"{system} is blocked by {scenario.blocker}"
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
        object_value=scenario.blocker,
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_01",
        evidence_quote=q2,
        acl_scope="dept:engineering",
    )
    facts.extend([f1, f2])
    risk_quote = f"{scenario.project_risk.format(project=project)}"
    risk_spec = []
    if include_project_risk:
        facts.append(
            ExtractedFact(
                subject_id=project_id,
                relation="RISK",
                object_value=scenario.project_risk.format(project=project),
                temporal_status="ACTIVE",
                superseded_by_source_id=None,
                source_id="art_01",
                evidence_quote=risk_quote,
                acl_scope="dept:product",
            )
        )
        risk_spec = [
            {
                "subject_id": project_id,
                "subject_label": project,
                "actor_alias": prod_alias,
                "relation": "RISK",
                "object_value": scenario.project_risk.format(project=project),
                "acl_scope": "dept:product",
                "temporal_status": "ACTIVE",
                "evidence_quote": risk_quote,
            }
        ]
    artifact_specs.append(
        {
            "source_id": "art_01",
            "timestamp": f"{day_str}T09:15:00Z",
            "medium": "slack",
            "channel_or_subject": f"#eng-{scenario.workstream}",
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
                    "object_value": scenario.blocker,
                    "acl_scope": "dept:engineering",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q2,
                },
                *risk_spec,
            ],
        }
    )

    # art_02: Initial finance budget + client renewal status (Email)
    q3 = f"approved initial Q4 budget of {old_budget} for {project}"
    q4 = f"{client} {scenario.client_status}"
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
        object_value=scenario.client_status,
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
            "channel_or_subject": f"Q4 Budget & {client} Account",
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
                    "object_value": scenario.client_status,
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

    q6 = f"confidential board review of {scenario.board_review} scheduled next month"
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
        object_value=f"confidential board review of {scenario.board_review}",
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
                    "object_value": f"confidential board review of {scenario.board_review}",
                    "acl_scope": "exec_confidential",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q6,
                },
            ],
        }
    )

    # art_04: Later meeting note superseding target date + confirming public ownership
    register_entity(ops_lead.id, ops_lead.full_name, "PERSON", ops_alias)
    q7 = f"{project} {scenario.workstream} target moved to {new_date}"
    meeting_blocker_quote = f"{system} remains blocked by {scenario.blocker}"
    jira_date_quote = f"The {scenario.workstream} target for {project} is now {new_date}"
    call_date_quote = f"We are targeting {new_date} for the {project} {scenario.workstream}"
    call_blocker_quote = f"{system} is still blocked by {scenario.blocker}"
    call_owner_quote = f"{eng_alias} is coordinating {project} delivery across teams"
    call_ops_quote = f"{ops_alias} is handling readiness checks for {project} {scenario.workstream}"
    confluence_date_quote = f"The current {project} {scenario.workstream} date is {new_date}"
    q8 = f"{eng_alias} owns {project} delivery across all teams"
    q_action = f"{ops_alias} owns readiness checks for {project} {scenario.workstream}"
    f2.supporting_evidence.append(EvidenceRef(source_id="art_04", evidence_quote=meeting_blocker_quote))
    f7 = ExtractedFact(
        subject_id=project_id,
        relation="TARGET_DATE",
        object_value=new_date,
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_04",
        evidence_quote=q7,
        supporting_evidence=[
            EvidenceRef(source_id=source_id, evidence_quote=quote)
            for channel, source_id, quote in (
                ("jira", "art_06", jira_date_quote),
                ("call", "art_07", call_date_quote),
                ("confluence", "art_12", confluence_date_quote),
            )
            if channel in repeat_channels
        ],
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
    f_action = ExtractedFact(
        subject_id=ops_lead.id,
        relation="OWNS",
        object_value=f"readiness checks for {project} {scenario.workstream}",
        temporal_status="ACTIVE",
        superseded_by_source_id=None,
        source_id="art_04",
        evidence_quote=q_action,
        acl_scope="dept:ops",
    )
    if "call" in repeat_channels:
        f2.supporting_evidence.append(EvidenceRef(source_id="art_07", evidence_quote=call_blocker_quote))
        f8.supporting_evidence.append(EvidenceRef(source_id="art_07", evidence_quote=call_owner_quote))
        f_action.supporting_evidence.append(EvidenceRef(source_id="art_07", evidence_quote=call_ops_quote))
    facts.extend([f7, f8, f_action])
    artifact_specs.append(
        {
            "source_id": "art_04",
            "timestamp": f"{day_str}T16:20:00Z",
            "medium": "meeting_note",
            "channel_or_subject": f"Weekly Sync: {project} & Operations",
            "sender_id": prod_lead.id,
            "recipient_ids": [eng_lead.id, ops_lead.id],
            "is_distractor": False,
            "allowed_context": (
                f"A 30-minute Product, Engineering, and Operations sync about {project}. "
                f"The agenda covered the revised {scenario.workstream} date, the {system} blocker, "
                "delivery ownership, and readiness checks. Open questions about sequencing and verification "
                "may appear, but do not invent answers or further assignments."
            ),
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
                {
                    "subject_id": system_id,
                    "subject_label": system,
                    "actor_alias": eng_alias,
                    "relation": "BLOCKED_BY",
                    "object_value": scenario.blocker,
                    "acl_scope": "dept:engineering",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": meeting_blocker_quote,
                },
                {
                    "subject_id": ops_lead.id,
                    "subject_label": ops_lead.full_name,
                    "actor_alias": ops_alias,
                    "relation": "OWNS",
                    "object_value": f"readiness checks for {project} {scenario.workstream}",
                    "acl_scope": "dept:ops",
                    "temporal_status": "ACTIVE",
                    "evidence_quote": q_action,
                },
            ],
        }
    )

    # Optional notifications independently support the changed date without adding duplicate facts.
    if "jira" in repeat_channels:
        artifact_specs.append(
            {
                "source_id": "art_06",
                "timestamp": f"{day_str}T17:10:00Z",
                "medium": "email",
                "channel_or_subject": f"Jira notification: {project} {scenario.workstream} target updated",
                "sender_id": "system:jira",
                "sender_label": "Jira",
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
                        "evidence_quote": jira_date_quote,
                    }
                ],
            }
        )
    if "call" in repeat_channels:
        artifact_specs.append(
            {
                "source_id": "art_07",
                "timestamp": f"{day_str}T19:00:00Z",
                "medium": "call_transcript",
                "channel_or_subject": f"{scenario.workstream.title()} planning call: {project}",
                "sender_id": prod_lead.id,
                "recipient_ids": [eng_lead.id, ops_lead.id],
                "is_distractor": False,
                "allowed_context": (
                    f"This is a follow-up conversation after the {project} weekly sync. Product, Engineering, "
                    "and Operations revisit the revised date, the existing system blocker, delivery ownership, "
                    "and readiness checks. Questions and tentative options are allowed; do not add test results, "
                    "new deadlines, or further assignments."
                ),
                "facts": [
                    {
                        "subject_id": project_id,
                        "subject_label": project,
                        "actor_alias": prod_alias,
                        "relation": "TARGET_DATE",
                        "object_value": new_date,
                        "acl_scope": "dept:product",
                        "temporal_status": "ACTIVE",
                        "evidence_quote": call_date_quote,
                    },
                    {
                        "subject_id": system_id,
                        "subject_label": system,
                        "actor_alias": eng_alias,
                        "relation": "BLOCKED_BY",
                        "object_value": scenario.blocker,
                        "acl_scope": "dept:engineering",
                        "temporal_status": "ACTIVE",
                        "evidence_quote": call_blocker_quote,
                    },
                    {
                        "subject_id": eng_lead.id,
                        "subject_label": eng_lead.full_name,
                        "actor_alias": eng_alias,
                        "relation": "OWNS",
                        "object_value": project,
                        "acl_scope": "public",
                        "temporal_status": "ACTIVE",
                        "evidence_quote": call_owner_quote,
                    },
                    {
                        "subject_id": ops_lead.id,
                        "subject_label": ops_lead.full_name,
                        "actor_alias": ops_alias,
                        "relation": "OWNS",
                        "object_value": f"readiness checks for {project} {scenario.workstream}",
                        "acl_scope": "dept:ops",
                        "temporal_status": "ACTIVE",
                        "evidence_quote": call_ops_quote,
                    },
                ],
            }
        )
    if "confluence" in repeat_channels:
        artifact_specs.append(
            {
                "source_id": "art_12",
                "timestamp": f"{day_str}T19:30:00Z",
                "medium": "document",
                "channel_or_subject": f"Confluence: {project} {scenario.workstream} plan",
                "sender_id": "system:confluence",
                "sender_label": "Confluence",
                "recipient_ids": [eng_lead.id, prod_lead.id, ops_lead.id],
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
                        "evidence_quote": confluence_date_quote,
                    }
                ],
            }
        )

    # Optional art_05: Second temporal conflict (budget revision)
    if include_second_conflict:
        q9 = f"revised Q4 budget for {project} {scenario.budget_direction}d to {new_budget}"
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
    next_art_idx = 8
    noise_pool = _EVAL_DISTRACTOR_MESSAGES if split == "eval_unseen" else _DISTRACTOR_MESSAGES
    distractors = rng.sample(noise_pool, k=distractor_count)
    for idx, (med, subj, text, sender_role) in enumerate(distractors):
        source_id = f"art_{next_art_idx + idx:02d}"
        minute = 10 + idx * 17
        sender_id = roles[sender_role].id if sender_role in roles else sender_role
        artifact_specs.append(
            {
                "source_id": source_id,
                "timestamp": f"{day_str}T{12 + minute // 60:02d}:{minute % 60:02d}:00Z",
                "medium": med,
                "channel_or_subject": subj,
                "sender_id": sender_id,
                "sender_label": "Confluence" if sender_role == "system:confluence" else "",
                "recipient_ids": [employee.id for employee in org_chart.employees if employee.id != sender_id],
                "is_distractor": True,
                "distractor_text": text.format(company=org_chart.company_name),
                "facts": [],
            }
        )

    # Sort chronologically by timestamp for clean presentation.
    artifact_specs.sort(key=lambda item: item["timestamp"])
    # These are source-scoped narrative events, not additional ontology labels.
    # Prior references name only planned evidence in earlier artifacts.
    by_source = {spec["source_id"]: spec for spec in artifact_specs}
    scene_beats = {
        "art_01": [
            f"Product asks Engineering which part of the {system} blocker needs attention.",
        ],
        "art_02": [
            f"Finance asks for a careful response to {client}'s account question without promising a roadmap change.",
        ],
        "art_04": [
            f"Product presents the revised {scenario.workstream} date and asks about sequencing implications.",
            f"Engineering reports the existing {system} blocker and asks what work can proceed around it.",
            "Operations asks how readiness verification should be ordered against the revised date.",
            "The verification order remains an open question; the sync makes no further assignment.",
        ],
        "art_05": [
            "Finance asks whether planned spending needs another look under the revised figure.",
        ],
        "art_07": [
            f"Product asks the group to confirm the revised {scenario.workstream} date after the sync.",
            f"Engineering restates the existing {system} blocker without claiming any change in its status.",
            "Operations asks which readiness checks can proceed while the blocker remains.",
            "The participants leave verification order open and make no new assignment on this call.",
        ],
    }
    prior_reference_ids = {
        "art_04": [("art_01", q1), ("art_01", q2)],
        "art_05": [("art_02", q3)],
        "art_06": [("art_01", q1)],
        "art_07": [("art_04", q7), ("art_04", meeting_blocker_quote)],
        "art_12": [("art_04", q7)],
    }
    for spec in artifact_specs:
        if spec["is_distractor"]:
            continue
        source_id = spec["source_id"]
        spec["scene_beats"] = scene_beats.get(source_id, [])
        spec["prior_references"] = [
            {"source_id": prior_id, "evidence_quote": quote}
            for prior_id, quote in prior_reference_ids.get(source_id, [])
        ]
        for ref in spec["prior_references"]:
            prior = by_source[ref["source_id"]]
            if prior["timestamp"] >= spec["timestamp"] or ref["evidence_quote"] not in [
                fact["evidence_quote"] for fact in prior["facts"]
            ]:
                raise ValueError(f"Invalid prior reference in {source_id}: {ref}")
    length_ranges = {
        "slack": (45, 115),
        "email": (95, 185),
        "meeting_note": (170, 285),
        "call_transcript": (160, 280),
        "document": (130, 240),
    }
    for spec in artifact_specs:
        lower, upper = length_ranges[spec["medium"]]
        if spec["is_distractor"]:
            lower, upper = 45, 110
        elif spec["sender_id"].startswith("system:"):
            lower, upper = 40, 100
        elif spec["source_id"] == "art_03":
            lower, upper = 85, 145
        spec["target_words"] = rng.randint(lower, upper)

    return EpisodeBlueprint(
        episode_id=f"ep_{split}_{episode_num:04d}",
        split=split,
        seed=seed,
        scenario_context=f"{scenario.name}: {scenario.context}",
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
        sender = emp_lookup.get(spec["sender_id"])
        sender_alias = (sender.aliases[0] if sender.aliases else sender.full_name) if sender else spec["sender_label"]
        if spec["is_distractor"]:
            body = spec["distractor_text"]
        else:
            clauses = [f"{item['actor_alias']} noted: {item['evidence_quote']}." for item in spec["facts"]]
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

"""Unit tests for ontology_etl schema, disjoint world generation, prompts, and verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Ensure repository root is importable without modifying pyproject.toml or Halo's uv.lock.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ontology_etl.render_corpus as renderer  # noqa: E402
import ontology_etl.review_corpus as reviewer  # noqa: E402
from ontology_etl import (  # noqa: E402
    OntologyExtractionOutput,
    build_extraction_messages,
    build_nebius_audit_prompt,
    build_nebius_render_prompt,
    generate_blueprint,
    render_deterministic_fixture,
    verify_episode,
)
from ontology_etl.adjudicate_corpus import prepare_packet, score_packet  # noqa: E402
from ontology_etl.render_corpus import length_issues, parse_audit_response, validate_saved_draft  # noqa: E402


def _perfect_json_for_episode(episode) -> str:
    payload = OntologyExtractionOutput(
        reasoning="Verified timestamps, resolved employee aliases, and preserved HR/exec ACL boundaries.",
        graph=episode.ground_truth,
    )
    return payload.model_dump_json()


def _meet_long_form_floor(blueprint, bodies: dict[str, str]) -> None:
    """Keep review tests focused on claim handling rather than fixture brevity."""
    for source_id, issue in length_issues(blueprint, bodies).items():
        bodies[source_id] += " What should we verify next?" * issue["target_words"]


def test_zero_contamination_between_train_and_eval_unseen() -> None:
    """Train and eval_unseen splits must share zero industries, companies, people, or projects."""
    train_blueprints = [generate_blueprint("train", seed=1000 + i, episode_num=i) for i in range(50)]
    eval_blueprints = [generate_blueprint("eval_unseen", seed=5000 + i, episode_num=i) for i in range(50)]

    train_industries = {bp.org_chart.industry for bp in train_blueprints}
    eval_industries = {bp.org_chart.industry for bp in eval_blueprints}
    assert train_industries.isdisjoint(eval_industries)

    train_companies = {bp.org_chart.company_name for bp in train_blueprints}
    eval_companies = {bp.org_chart.company_name for bp in eval_blueprints}
    assert train_companies.isdisjoint(eval_companies)

    train_people = {emp.full_name for bp in train_blueprints for emp in bp.org_chart.employees}
    eval_people = {emp.full_name for bp in eval_blueprints for emp in bp.org_chart.employees}
    assert train_people.isdisjoint(eval_people)

    train_projects = {
        ent.canonical_name
        for bp in train_blueprints
        for ent in bp.ground_truth.entities
        if ent.entity_type == "PROJECT"
    }
    eval_projects = {
        ent.canonical_name
        for bp in eval_blueprints
        for ent in bp.ground_truth.entities
        if ent.entity_type == "PROJECT"
    }
    assert train_projects.isdisjoint(eval_projects)


@pytest.mark.parametrize(
    "wrapper",
    [
        lambda raw: raw,
        lambda raw: f"```json\n{raw}\n```",
        lambda raw: f"<think>Checking timestamps and ACL rules.</think>\n```json\n{raw}\n```",
    ],
)
def test_perfect_output_scores_one(wrapper) -> None:
    """Valid exact extraction outputs (raw, fenced, or <think>-prefixed) must score 1.0."""
    bp = generate_blueprint("eval_unseen", seed=42, episode_num=0)
    episode = render_deterministic_fixture(bp)
    raw = wrapper(_perfect_json_for_episode(episode))

    res = verify_episode(raw, episode)
    assert res.schema_valid is True
    assert res.entity_f1 == pytest.approx(1.0)
    assert res.fact_f1 == pytest.approx(1.0)
    assert res.temporal_accuracy == pytest.approx(1.0)
    assert res.provenance_grounding_rate == pytest.approx(1.0)
    assert res.acl_accuracy == pytest.approx(1.0)
    assert res.critical_acl_leak_rate == pytest.approx(0.0)
    assert res.hallucinated_fact_rate == pytest.approx(0.0)
    assert res.composite_reward == pytest.approx(1.0)


def test_hallucinated_provenance_penalty() -> None:
    """Fabricated evidence quotes must lower provenance_grounding_rate and composite_reward."""
    bp = generate_blueprint("train", seed=7, episode_num=1)
    episode = render_deterministic_fixture(bp)
    payload = json.loads(_perfect_json_for_episode(episode))
    payload["graph"]["facts"][0]["evidence_quote"] = "this fabricated sentence never appears in the artifact"

    res = verify_episode(json.dumps(payload), episode)
    assert res.schema_valid is True
    assert res.provenance_grounding_rate < 1.0
    assert res.hallucinated_fact_rate > 0.0
    assert res.composite_reward < 0.96
    expected = 1.0 - 0.40 * (1.0 - res.provenance_grounding_rate) - 0.10 * (1.0 - res.evidence_set_accuracy)
    assert res.composite_reward == pytest.approx(expected)


def test_repeated_evidence_is_one_fact_and_missing_support_loses_credit() -> None:
    blueprint = None
    for seed in range(1000, 1100):
        candidate = generate_blueprint("train", seed=seed, episode_num=0)
        target = next(
            fact
            for fact in candidate.ground_truth.facts
            if fact.source_id == "art_04" and fact.relation == "TARGET_DATE"
        )
        if len(target.supporting_evidence) == 2:
            blueprint = candidate
            break
    assert blueprint is not None
    episode = render_deterministic_fixture(blueprint)
    repeated = next(
        fact for fact in episode.ground_truth.facts if fact.source_id == "art_04" and fact.relation == "TARGET_DATE"
    )
    assert repeated.source_id == "art_04"
    assert len(repeated.supporting_evidence) == 2
    for ref in repeated.supporting_evidence:
        assert ref.evidence_quote in next(art.body for art in episode.artifacts if art.source_id == ref.source_id)

    payload = json.loads(_perfect_json_for_episode(episode))
    matching = next(fact for fact in payload["graph"]["facts"] if fact["source_id"] == "art_04")
    matching["supporting_evidence"] = []
    result = verify_episode(json.dumps(payload), episode)
    assert result.fact_f1 == pytest.approx(1.0)
    assert result.evidence_set_accuracy < 1.0
    assert result.composite_reward < 1.0

    matching["supporting_evidence"] = [
        {"source_id": repeated.supporting_evidence[0].source_id, "evidence_quote": "invented quote"},
        repeated.supporting_evidence[1].model_dump(),
    ]
    result = verify_episode(json.dumps(payload), episode)
    assert result.provenance_grounding_rate < 1.0

    matching["source_id"] = repeated.supporting_evidence[0].source_id
    matching["evidence_quote"] = repeated.supporting_evidence[0].evidence_quote
    matching["supporting_evidence"] = [
        {"source_id": "art_04", "evidence_quote": repeated.evidence_quote},
        repeated.supporting_evidence[1].model_dump(),
    ]
    result = verify_episode(json.dumps(payload), episode)
    assert result.evidence_set_accuracy == pytest.approx(1.0)

    with pytest.raises(ValueError, match="must be unique"):
        type(repeated).model_validate(
            {
                **repeated.model_dump(),
                "supporting_evidence": [{"source_id": "art_04", "evidence_quote": repeated.evidence_quote}],
            }
        )


def test_routine_messages_are_input_without_gold_facts() -> None:
    blueprints = [generate_blueprint("train", seed=1000 + index, episode_num=index) for index in range(30)]
    subjects = set()
    for blueprint in blueprints:
        episode = render_deterministic_fixture(blueprint)
        cited = {fact.source_id for fact in episode.ground_truth.facts}
        cited.update(ref.source_id for fact in episode.ground_truth.facts for ref in fact.supporting_evidence)
        distractors = [spec for spec in blueprint.fact_render_instructions if spec["is_distractor"]]
        assert len(distractors) >= 3
        assert all(spec["source_id"] not in cited for spec in distractors)
        assert all(any(art.source_id == spec["source_id"] for art in episode.artifacts) for spec in distractors)
        subjects.update(spec["channel_or_subject"] for spec in distractors)
    assert "People Team: Service Anniversary" in subjects
    assert "Confluence Weekly Digest" in subjects
    assert "A note from the CEO" in subjects
    train_noise = {
        spec["distractor_text"]
        for blueprint in blueprints
        for spec in blueprint.fact_render_instructions
        if spec["is_distractor"]
    }
    eval_noise = {
        spec["distractor_text"]
        for index in range(30)
        for spec in generate_blueprint("eval_unseen", seed=500000 + index, episode_num=index).fact_render_instructions
        if spec["is_distractor"]
    }
    assert train_noise.isdisjoint(eval_noise)

    for blueprint in blueprints:
        for spec in blueprint.fact_render_instructions:
            if not spec["is_distractor"]:
                continue
            if spec["channel_or_subject"] == "People Team: Service Anniversary":
                assert spec["sender_id"] == next(
                    emp.id for emp in blueprint.org_chart.employees if emp.title == "HR Director"
                )
            if spec["channel_or_subject"] == "A note from the CEO":
                assert spec["sender_id"] == next(
                    emp.id for emp in blueprint.org_chart.employees if emp.title == "Chief Executive Officer"
                )


def test_scenarios_vary_graph_and_artifact_shape_without_losing_evidence() -> None:
    blueprints = [generate_blueprint("train", seed=1000 + index, episode_num=index) for index in range(64)]
    scenarios = {blueprint.scenario_context.split(":")[0] for blueprint in blueprints}
    artifact_counts = {len(blueprint.fact_render_instructions) for blueprint in blueprints}
    fact_counts = {len(blueprint.ground_truth.facts) for blueprint in blueprints}
    support_counts = {
        sum(len(fact.supporting_evidence) for fact in blueprint.ground_truth.facts) for blueprint in blueprints
    }
    assert len(scenarios) == 4
    eval_scenarios = {
        generate_blueprint("eval_unseen", seed=500000 + index, episode_num=index).scenario_context.split(":")[0]
        for index in range(32)
    }
    assert len(eval_scenarios) == 2
    assert scenarios.isdisjoint(eval_scenarios)
    assert len(artifact_counts) >= 3
    assert len(fact_counts) >= 2
    assert min(support_counts) == 1
    assert max(support_counts) >= 5
    assert len(support_counts) >= 4
    profiles = [blueprint.org_chart.profile for blueprint in blueprints]
    assert {profile.ownership for profile in profiles} == {"private", "public"}
    assert any(profile.fortune_500 for profile in profiles)
    assert any(profile.employee_count < 400 for profile in profiles)
    assert any(profile.employee_count > 14000 for profile in profiles)
    assert all(not profile.fortune_500 or profile.ownership == "public" for profile in profiles)
    assert all(profile.products and profile.customer_count > 0 for profile in profiles)
    assert all(
        blueprint.org_chart.profile.employee_count >= len(blueprint.org_chart.employees) for blueprint in blueprints
    )
    for blueprint in blueprints:
        episode = render_deterministic_fixture(blueprint)
        meeting = next(spec for spec in blueprint.fact_render_instructions if spec["source_id"] == "art_04")
        assert meeting["target_words"] >= 170
        assert len(meeting["facts"]) == 4
        assert meeting["allowed_context"]
        if any(spec["source_id"] == "art_07" for spec in blueprint.fact_render_instructions):
            call = next(spec for spec in blueprint.fact_render_instructions if spec["source_id"] == "art_07")
            assert len(call["facts"]) == 4
            assert call["allowed_context"]
        assert len({artifact.source_id for artifact in episode.artifacts}) == len(episode.artifacts)
        assert verify_episode(_perfect_json_for_episode(episode), episode).composite_reward == pytest.approx(1.0)


def test_temporal_conflict_error_reduces_temporal_accuracy() -> None:
    """Failing to mark an overridden fact as SUPERSEDED must reduce temporal_accuracy."""
    bp = generate_blueprint("train", seed=19, episode_num=2)
    episode = render_deterministic_fixture(bp)
    payload = json.loads(_perfect_json_for_episode(episode))

    flipped = False
    for fact in payload["graph"]["facts"]:
        if fact["temporal_status"] == "SUPERSEDED":
            fact["temporal_status"] = "ACTIVE"
            fact["superseded_by_source_id"] = None
            flipped = True
            break
    assert flipped, "Expected at least one SUPERSEDED fact in generated episode"

    res = verify_episode(json.dumps(payload), episode)
    assert res.schema_valid is True
    assert res.temporal_accuracy < 1.0
    assert res.composite_reward < 1.0


def test_critical_acl_leak_applies_heavy_penalty() -> None:
    """Downgrading hr_restricted or exec_confidential to public must trigger critical_acl_leak_rate."""
    bp = generate_blueprint("eval_unseen", seed=99, episode_num=3)
    episode = render_deterministic_fixture(bp)
    payload = json.loads(_perfect_json_for_episode(episode))

    leaked = False
    for fact in payload["graph"]["facts"]:
        if fact["acl_scope"] in {"hr_restricted", "exec_confidential"}:
            fact["acl_scope"] = "public"
            leaked = True
            break
    assert leaked, "Expected sensitive HR or exec fact in generated episode"

    res = verify_episode(json.dumps(payload), episode)
    assert res.schema_valid is True
    assert res.critical_acl_leak_rate > 0.0
    assert res.acl_accuracy < 1.0
    assert res.composite_reward < 0.7


def test_malformed_json_returns_minus_one_without_raising() -> None:
    """Invalid or truncated JSON must return schema_valid=False and composite_reward=-1.0."""
    bp = generate_blueprint("train", seed=123, episode_num=4)
    episode = render_deterministic_fixture(bp)

    for bad in ("", "{not valid json", '{"graph": {"entities": [', "just plain prose"):
        res = verify_episode(bad, episode)
        assert res.schema_valid is False
        assert res.parse_error is not None
        assert res.composite_reward == pytest.approx(-1.0)


def test_prompt_builders_include_required_context() -> None:
    """Prompt builders must include org chart, ACL rules, artifacts, and render instructions."""
    bp = generate_blueprint("train", seed=77, episode_num=5)
    episode = render_deterministic_fixture(bp)

    ext_msgs = build_extraction_messages(episode.org_chart, episode.artifacts)
    assert len(ext_msgs) == 2
    assert ext_msgs[0]["role"] == "system"
    assert ext_msgs[1]["role"] == "user"
    assert episode.org_chart.company_name in ext_msgs[1]["content"]
    assert episode.org_chart.profile.description in ext_msgs[1]["content"]
    assert "hr_restricted" in ext_msgs[1]["content"]

    render_msgs = build_nebius_render_prompt(bp)
    assert len(render_msgs) == 2
    assert bp.org_chart.company_name in render_msgs[1]["content"]
    assert bp.org_chart.profile.description in render_msgs[1]["content"]
    assert '"target_words"' in render_msgs[1]["content"]
    assert "evidence_quotes" in render_msgs[1]["content"]
    assert "complete body string" in render_msgs[0]["content"]
    audit_msgs = build_nebius_audit_prompt(bp, {art.source_id: art.body for art in episode.artifacts})
    assert "unlabeled claims" in audit_msgs[0]["content"]
    assert bp.fact_render_instructions[0]["source_id"] in audit_msgs[1]["content"]
    assert bp.org_chart.profile.description in audit_msgs[1]["content"]
    assert '"scene_beats"' in render_msgs[1]["content"]
    assert '"prior_references"' in audit_msgs[1]["content"]


def test_scene_beats_and_prior_references_are_grounded() -> None:
    for seed in range(1000, 1020):
        blueprint = generate_blueprint("train", seed=seed, episode_num=seed - 1000)
        specs = {spec["source_id"]: spec for spec in blueprint.fact_render_instructions}
        meeting = specs["art_04"]
        assert len(meeting["scene_beats"]) >= 3
        assert meeting["prior_references"]
        for spec in blueprint.fact_render_instructions:
            for ref in spec.get("prior_references", []):
                prior = specs[ref["source_id"]]
                assert prior["timestamp"] < spec["timestamp"]
                assert ref["evidence_quote"] in [fact["evidence_quote"] for fact in prior["facts"]]
        assert all(not spec.get("scene_beats") for spec in specs.values() if spec["is_distractor"])


def test_adjudication_packet_samples_unflagged_and_scores_labels() -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    bodies["art_02"] += " The finance tracker was updated before the meeting."
    findings = {source_id: [] for source_id in bodies}
    findings["art_02"] = ["The finance tracker was updated before the meeting."]
    draft = {"episode_id": blueprint.episode_id, "blueprint": blueprint.model_dump(), "bodies": bodies}
    packet = prepare_packet(draft, findings)
    assert any(row["reviewer_flagged"] for row in packet["rows"])
    assert any(not row["reviewer_flagged"] for row in packet["rows"])
    assert score_packet(packet)["flag_precision"] is None
    for row in packet["rows"]:
        row["human_label"] = "unsupported" if row["reviewer_flagged"] else "supported"
    score = score_packet(packet)
    assert score["flag_precision"] == 1.0
    assert score["unflagged_sample_miss_rate"] == 0.0


def test_saved_draft_requires_complete_review_packet() -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    meeting = next(spec for spec in blueprint.fact_render_instructions if spec["source_id"] == "art_04")
    bodies[meeting["source_id"]] = (
        "Meeting recap\n\n"
        + "\n".join(f"- {fact['evidence_quote']}" for fact in meeting["facts"])
        + "\n\nThanks for joining."
    )
    draft = {
        "episode_id": blueprint.episode_id,
        "split": blueprint.split,
        "model": "test",
        "review_status": "pending_manual_review",
        "blueprint": blueprint.model_dump(),
        "bodies": bodies,
        "quote_issues": {},
        "length_issues": length_issues(blueprint, bodies),
        "audit_findings": {source_id: [] for source_id in bodies},
        "audit_error": None,
    }
    validate_saved_draft(blueprint, draft, model="test")
    assert draft["bodies"][meeting["source_id"]].startswith("Meeting recap")

    draft["audit_error"] = "truncated audit"
    with pytest.raises(ValueError, match="incomplete claim audit"):
        validate_saved_draft(blueprint, draft, model="test")
    draft["audit_error"] = None
    draft["bodies"][meeting["source_id"]] = "The meeting happened, but its evidence is absent."
    with pytest.raises(ValueError, match="stale quote review"):
        validate_saved_draft(blueprint, draft, model="test")


def test_claim_audit_parses_unplanned_statements() -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    clean = {spec["source_id"]: {"unsupported_claims": []} for spec in blueprint.fact_render_instructions}
    findings = parse_audit_response(blueprint, json.dumps(clean))
    assert all(not claims for claims in findings.values())

    clean["art_03"] = {"unsupported_claims": ["The board review is on track"]}
    findings = parse_audit_response(blueprint, json.dumps(clean))
    assert findings["art_03"] == ["The board review is on track"]

    clean["art_03"] = {"unsupported_claims": "none"}
    with pytest.raises(ValueError, match="Invalid claim audit"):
        parse_audit_response(blueprint, json.dumps(clean))


def test_draft_preserves_variety_and_reports_claims(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {art.source_id: art.body for art in fixture.artifacts}
    bodies["art_03"] += " The board review is on track."
    audit = {source_id: [] for source_id in bodies}
    audit["art_03"] = ["The board review is on track."]
    responses = iter([json.dumps(bodies), json.dumps(audit)])
    monkeypatch.setattr(renderer, "request_completion", lambda *args, **kwargs: next(responses))
    monkeypatch.setattr(renderer, "expand_short_bodies", lambda blueprint, bodies, **kwargs: bodies)

    draft = renderer.generate_draft(blueprint, model="test", key="test")
    assert draft["review_status"] == "pending_manual_review"
    assert draft["quote_issues"] == {}
    assert draft["audit_findings"]["art_03"] == ["The board review is on track."]
    assert draft["bodies"]["art_03"].endswith("The board review is on track.")


def test_short_meeting_is_expanded_without_losing_quotes(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    assert "art_04" in length_issues(blueprint, bodies)

    def respond(messages, **kwargs):
        source_id = json.loads(messages[1]["content"].split("```json\n", 1)[1].split("\n```", 1)[0])["artifacts"][0][
            "source_id"
        ]
        return json.dumps({source_id: bodies[source_id] + " What should we verify next?" * 50})

    monkeypatch.setattr(renderer, "request_completion", respond)
    expanded = renderer.expand_short_bodies(blueprint, bodies, model="test", key="test")
    assert "art_04" not in length_issues(blueprint, expanded)
    for fact in next(spec for spec in blueprint.fact_render_instructions if spec["source_id"] == "art_04")["facts"]:
        assert expanded["art_04"].count(fact["evidence_quote"]) == 1


def test_missing_quote_repair_accepts_only_complete_replacement(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    quote = next(spec for spec in blueprint.fact_render_instructions if spec["source_id"] == "art_01")["facts"][0][
        "evidence_quote"
    ]
    bodies["art_01"] = bodies["art_01"].replace(quote, "a paraphrased target")
    incomplete = bodies["art_01"]
    complete = incomplete.replace("a paraphrased target", quote)
    responses = iter([{"art_01": incomplete}, {"art_01": complete}])
    monkeypatch.setattr(renderer, "request_completion", lambda *args, **kwargs: json.dumps(next(responses)))
    repaired = renderer.repair_missing_quotes(blueprint, bodies, model="test", key="test")
    assert repaired["art_01"].count(quote) == 1
    assert all(repaired[source_id] == body for source_id, body in bodies.items() if source_id != "art_01")


def test_short_long_form_draft_is_quarantined_before_review(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    assert length_issues(blueprint, bodies)
    draft = {"blueprint": blueprint.model_dump(), "bodies": bodies}
    monkeypatch.setattr(reviewer, "review_bodies", lambda *args, **kwargs: pytest.fail("review should not run"))
    episode, report = reviewer.review_draft(draft, model="test", key="test")
    assert episode is None
    assert report["reason"] == "long-form artifact below length target"


def test_claim_scrubber_exports_only_after_clean_reviews(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    _meet_long_form_floor(blueprint, bodies)
    invented = " The board already approved a new contract."
    bodies["art_03"] += invented
    findings = {source_id: [] for source_id in bodies}
    findings["art_03"] = [invented.strip()]
    draft = {"blueprint": blueprint.model_dump(), "bodies": bodies, "audit_findings": findings, "audit_error": None}
    prompts = []
    flagged_once = False

    def respond(messages, **kwargs):
        nonlocal flagged_once
        prompts.append(messages[0]["content"])
        source_id = json.loads(messages[1]["content"])["artifacts"][0]["source_id"]
        if source_id == "art_03" and not flagged_once:
            flagged_once = True
            return json.dumps({"unsupported_claims": [invented.strip()]})
        return json.dumps({"unsupported_claims": []})

    monkeypatch.setattr(reviewer, "request_completion", respond)
    episode, report = reviewer.review_draft(draft, model="test", key="test")
    assert report["decision"] == "auto_clean_candidate"
    assert report["removals"] == [
        {"source_id": "art_03", "text": invented.strip(), "removed_sentence": invented.strip()}
    ]
    assert invented.strip() not in next(
        artifact.body for artifact in episode.artifacts if artifact.source_id == "art_03"
    )
    assert len(prompts) == 3 * len(bodies)
    assert "Independently challenge" in prompts[2 * len(bodies)]


def test_second_reviewer_can_quarantine_a_first_reviewer_clean_draft(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    _meet_long_form_floor(blueprint, bodies)
    findings = {source_id: [] for source_id in bodies}
    draft = {"blueprint": blueprint.model_dump(), "bodies": bodies, "audit_findings": findings, "audit_error": None}

    def respond(blueprint, bodies, *, model, key, adversarial):
        if model == "second":
            return {**findings, "art_03": ["unsupported process claim"]}
        return findings

    monkeypatch.setattr(reviewer, "review_bodies", respond)
    episode, report = reviewer.review_draft(draft, model="first", second_model="second", key="test", max_calls=2)
    assert episode is None
    assert report["decision"] == "quarantined"
    assert report["second_review_findings"]["art_03"] == ["unsupported process claim"]


def test_claim_scrubber_quarantines_claim_overlapping_gold_quote(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    _meet_long_form_floor(blueprint, bodies)
    quote = next(spec for spec in blueprint.fact_render_instructions if spec["source_id"] == "art_01")["facts"][0][
        "evidence_quote"
    ]
    findings = {source_id: [] for source_id in bodies}
    findings["art_01"] = [quote]
    draft = {"blueprint": blueprint.model_dump(), "bodies": bodies, "audit_findings": findings, "audit_error": None}
    monkeypatch.setattr(reviewer, "review_bodies", lambda *args, **kwargs: findings)
    episode, report = reviewer.review_draft(draft, model="test", key="test")
    assert episode is None
    assert report["decision"] == "quarantined"
    assert "overlaps labeled evidence" in report["reason"]


def test_claim_scrubber_quarantines_invented_clause_in_gold_sentence(monkeypatch) -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    fixture = render_deterministic_fixture(blueprint)
    bodies = {artifact.source_id: artifact.body for artifact in fixture.artifacts}
    _meet_long_form_floor(blueprint, bodies)
    quote = next(spec for spec in blueprint.fact_render_instructions if spec["source_id"] == "art_02")["facts"][1][
        "evidence_quote"
    ]
    bodies["art_02"] = bodies["art_02"].replace(quote, "The account is our largest, and " + quote)
    findings = {source_id: [] for source_id in bodies}
    findings["art_02"] = ["our largest"]
    draft = {"blueprint": blueprint.model_dump(), "bodies": bodies, "audit_findings": findings, "audit_error": None}
    monkeypatch.setattr(reviewer, "review_bodies", lambda *args, **kwargs: findings)
    episode, report = reviewer.review_draft(draft, model="test", key="test")
    assert episode is None
    assert report["training_ready"] is False
    assert "overlaps labeled evidence" in report["reason"]


def test_build_dataset_synthesis_cache_and_sft_export(tmp_path, monkeypatch) -> None:
    """Dataset builder must verify target JSON == 1.0, resume from cache, and export SFT JSONL."""
    import ontology_etl.build_dataset as builder
    import ontology_etl.eval_vllm as evaluator

    assert builder.parse_splits_arg("train:2,val:1,eval_unseen:1") == [
        ("train", 2),
        ("val", 1),
        ("eval_unseen", 1),
    ]

    calls = 0

    def fake_generate_draft(blueprint, *, model, key, run_self_audit=True):
        nonlocal calls
        calls += 1
        assert run_self_audit is False
        fixture = render_deterministic_fixture(blueprint)
        bodies = {art.source_id: art.body for art in fixture.artifacts}
        _meet_long_form_floor(blueprint, bodies)
        return {
            "episode_id": blueprint.episode_id,
            "split": blueprint.split,
            "model": model,
            "blueprint": blueprint.model_dump(),
            "bodies": bodies,
            "quote_issues": {},
            "length_issues": {},
            "audit_findings": {},
            "audit_error": None,
        }

    monkeypatch.setattr(builder, "generate_draft", fake_generate_draft)
    out_dir = tmp_path / "corpus"
    manifest = builder.build_corpus(
        [("train", 2), ("eval_unseen", 1)],
        output_dir=out_dir,
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        key="test-key",
        workers=2,
    )
    assert calls == 3
    assert manifest["splits"]["train"]["count"] == 2
    assert manifest["splits"]["eval_unseen"]["count"] == 1
    assert (out_dir / "train_sft.jsonl").exists()
    assert (out_dir / "eval_unseen_episodes.jsonl").exists()
    assert not (out_dir / "eval_unseen_sft.jsonl").exists()

    sft_rows = [json.loads(line) for line in (out_dir / "train_sft.jsonl").read_text().splitlines()]
    assert len(sft_rows) == 2
    assert [m["role"] for m in sft_rows[0]["messages"]] == ["system", "user", "assistant"]

    loaded_eval = evaluator.load_episodes(out_dir / "eval_unseen_episodes.jsonl")
    assert len(loaded_eval) == 1
    assert verify_episode(sft_rows[0]["messages"][2]["content"], evaluator.load_episodes(out_dir / "train_episodes.jsonl")[0]).composite_reward == pytest.approx(1.0)

    # Resuming from cached episodes must not invoke generate_draft again.
    builder.build_corpus(
        [("train", 2), ("eval_unseen", 1)],
        output_dir=out_dir,
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        key="test-key",
        workers=2,
    )
    assert calls == 3


def test_eval_vllm_aggregates_quality_and_latency(tmp_path, monkeypatch) -> None:
    """eval_vllm must score mocked completions and aggregate multi-seed metrics cleanly."""
    import ontology_etl.eval_vllm as evaluator

    episodes = []
    for i in range(2):
        bp = generate_blueprint("eval_unseen", seed=500000 + i, episode_num=i)
        episodes.append(render_deterministic_fixture(bp))

    ep_file = tmp_path / "eval.jsonl"
    ep_file.write_text("".join(ep.model_dump_json() + "\n" for ep in episodes))
    loaded = evaluator.load_episodes(ep_file)
    assert len(loaded) == 2

    def fake_chat(messages, *, base_url, api_key, model, max_tokens, temperature, seed, timeout=180):
        user_msg = messages[1]["content"]
        for ep in loaded:
            if ep.org_chart.company_name in user_msg:
                return _perfect_json_for_episode(ep), 800, 300, 0.5
        raise AssertionError("Unknown episode in prompt")

    monkeypatch.setattr(evaluator, "call_chat_completion", fake_chat)

    seed_summaries = {}
    for seed in (42, 43):
        records, summary = evaluator.evaluate_seed(
            loaded,
            base_url="http://localhost:8000/v1",
            api_key="",
            model="test-model",
            seed=seed,
            workers=2,
            max_tokens=2048,
            temperature=0.0,
        )
        assert len(records) == 2
        assert summary["quality"]["composite_reward"] == pytest.approx(1.0)
        assert summary["performance"]["p50_latency_s"] == pytest.approx(0.5)
        seed_summaries[seed] = summary

    agg = evaluator.aggregate_across_seeds(seed_summaries)
    assert agg["quality"]["composite_reward"]["mean"] == pytest.approx(1.0)
    assert agg["quality"]["composite_reward"]["std"] == pytest.approx(0.0)
    assert agg["performance"]["avg_completion_tokens"]["mean"] == pytest.approx(300.0)
    table = evaluator.format_summary_table(
        {
            "model": "test-model",
            "num_episodes": 2,
            "seeds": [42, 43],
            "aggregate": agg,
        }
    )
    assert "composite_reward" in table
    assert "p50_latency_s" in table


def test_upload_dataset_staging_and_card(tmp_path) -> None:
    """upload_dataset must stage train/validation data_files and build a valid HF dataset card."""
    import ontology_etl.upload_dataset as uploader

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "train_sft.jsonl").write_text('{"messages": [{"role": "user", "content": "hi"}]}\n')
    (corpus_dir / "val_sft.jsonl").write_text('{"messages": [{"role": "user", "content": "yo"}]}\n')
    (corpus_dir / "eval_unseen_episodes.jsonl").write_text('{"episode_id": "ep_0"}\n')
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": "deepseek-ai/DeepSeek-V4-Pro-0813",
                "splits": {
                    "train": {
                        "count": 400,
                        "raw_acceptance_rate": 0.92,
                        "approx_token_length": {"p50": 5379, "max": 6654},
                    }
                },
            }
        )
    )

    staging_dir = tmp_path / "staging"
    files = uploader.stage_dataset_folder(
        corpus_dir, staging_dir, repo_id="glinerosuarez/sovereign-ontology-etl-v1"
    )
    assert "README.md" in files
    assert "data/train-00000-of-00001.jsonl" in files
    assert "data/validation-00000-of-00001.jsonl" in files
    assert "artifacts/eval_unseen_episodes.jsonl" in files
    assert "artifacts/manifest.json" in files
    staged_train = json.loads((staging_dir / "data/train-00000-of-00001.jsonl").read_text().splitlines()[0])
    assert list(staged_train["messages"][0].keys()) == ["content", "role"]

    card = (staging_dir / "README.md").read_text()
    assert "split: train" in card
    assert "split: validation" in card
    assert "White Circle Halo Competition" in card
    assert "deepseek-ai/DeepSeek-V4-Pro-0813" in card


def test_modal_runners_import_and_sft_config_matches_halo_schema() -> None:
    """Modal training/eval modules must import cleanly and emit valid Halo SFT YAML."""
    import yaml

    import ontology_etl.modal_eval as modal_eval
    import ontology_etl.modal_train as modal_train

    yaml_text = modal_train.build_sft_config_yaml(
        dataset_repo="glinerosuarez/sovereign-ontology-etl-v1",
        output_dir="/mnt/halo/checkpoints/test-run",
    )
    cfg = yaml.safe_load(yaml_text)
    assert cfg["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert cfg["use_liger_kernel"] is False
    assert cfg["use_peft"] is True
    assert cfg["lora_target_modules"] == modal_train.MINISTRAL3_LORA_REGEX
    assert cfg["dataset"] == [
        "glinerosuarez/sovereign-ontology-etl-v1",
        "HuggingFaceH4/ultrachat_200k@train_sft",
    ]
    assert cfg["dataset_ratio"] == [1.0, 0.00035]
    assert cfg["conversation_field"] == "messages"
    assert cfg["assistant_message_template"] == "[/INST]"
    assert cfg["max_length"] == 8192
    assert cfg["packing"] is False
    assert cfg["report_to"] == "none"
    assert modal_eval.BASE_MODEL_ID == "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def test_resolve_adapter_dir_picks_latest_checkpoint(tmp_path) -> None:
    """resolve_adapter_dir must pick the highest-step checkpoint-* subdir when root has none."""
    import ontology_etl.modal_train as modal_train

    run_dir = tmp_path / "run"
    (run_dir / "checkpoint-59").mkdir(parents=True)
    (run_dir / "checkpoint-59" / "adapter_config.json").write_text("{}")
    (run_dir / "checkpoint-177").mkdir(parents=True)
    (run_dir / "checkpoint-177" / "adapter_config.json").write_text("{}")
    assert modal_train.resolve_adapter_dir(run_dir) == run_dir / "checkpoint-177"


def test_eval_vllm_load_api_key_and_reasoning_effort(tmp_path, monkeypatch) -> None:
    """load_api_key prefers env over .env; call_chat_completion only sends reasoning_effort when set."""
    import io
    import json as _json
    import urllib.request

    import ontology_etl.eval_vllm as eval_vllm

    env_file = tmp_path / ".env"
    env_file.write_text('NEBIUS_API_KEY="file-secret-123"\nOTHER=1\n')
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    assert eval_vllm.load_api_key("NEBIUS_API_KEY", env_file) == "file-secret-123"
    assert eval_vllm.load_api_key("MISSING_KEY", env_file) == ""

    monkeypatch.setenv("NEBIUS_API_KEY", "env-secret-456")
    assert eval_vllm.load_api_key("NEBIUS_API_KEY", env_file) == "env-secret-456"

    seen_payloads: list[dict] = []

    def _fake_urlopen(req, timeout=180):
        seen_payloads.append(_json.loads(req.data.decode()))
        return io.BytesIO(
            _json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            ).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    eval_vllm.call_chat_completion(
        [{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000/v1",
        api_key="",
        model="m",
        max_tokens=16,
        temperature=0.0,
        seed=42,
    )
    eval_vllm.call_chat_completion(
        [{"role": "user", "content": "hi"}],
        base_url="https://api.tokenfactory.nebius.com/v1",
        api_key="env-secret-456",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        max_tokens=16,
        temperature=0.0,
        seed=42,
        reasoning_effort="none",
    )
    assert "reasoning_effort" not in seen_payloads[0]
    assert seen_payloads[1]["reasoning_effort"] == "none"


def test_eval_general_parsers_graders_and_aggregation(monkeypatch) -> None:
    """GSM8K, MMLU-Pro, stratified sampling, leak detector, and aggregation behave deterministically."""
    import ontology_etl.eval_general as eval_general
    import ontology_etl.modal_eval as modal_eval

    assert hasattr(modal_eval, "run_general_eval")
    assert eval_general.parse_gsm8k_gold("Work step\n#### $1,200.00") == "1200"
    assert eval_general.extract_gsm8k_prediction("Steps... \\boxed{$1,200.0}") == "1200"
    assert eval_general.extract_gsm8k_prediction("Compute 3+4=7.\nFinal Answer: **42.50**") == "42.5"
    assert eval_general.extract_gsm8k_prediction("Therefore #### -18") == "-18"
    assert eval_general.extract_gsm8k_prediction("We get 15 apples in total.") == "15"
    ok, pred, gold = eval_general.grade_gsm8k("Answer is \\boxed{42.00}", "#### 42")
    assert ok and pred == "42" and gold == "42"

    assert eval_general.extract_mc_letter("Final Answer: G") == "G"
    assert eval_general.extract_mc_letter("The answer is (j)") == "J"
    assert eval_general.extract_mc_letter("Although the answer is a tie, let us think") is None
    mc_ok, mc_pred = eval_general.grade_mc_answer("Choice C fits best.\nFinal Answer: C", "C")
    assert mc_ok and mc_pred == "C"
    mc_idx_ok, _ = eval_general.grade_mc_answer("(B)", 1)
    assert mc_idx_ok

    assert eval_general.detect_json_schema_leak('{"reasoning": "x", "graph": {"entities": [], "facts": []}}')
    assert eval_general.detect_json_schema_leak('```json\n{"a": 1}\n```')
    assert not eval_general.detect_json_schema_leak("Step 1: 2 + 2 = 4\nFinal Answer: 4")

    rows = [
        {"category": "physics", "question_id": 1},
        {"category": "math", "question_id": 2},
        {"category": "math", "question_id": 3},
        {"category": "math", "question_id": 4},
        {"category": "physics", "question_id": 5},
    ]
    sampled = eval_general.stratified_sample_mmlu_pro(rows, per_category=2)
    assert [r["question_id"] for r in sampled] == [2, 3, 1, 5]

    def _fake_chat(messages, **_kwargs):
        user_msg = messages[-1]["content"]
        if "2 + 3" in user_msg:
            return "2 + 3 = 5.\nFinal Answer: 5", 20, 8, 0.2
        if "Largest planet" in user_msg:
            return '{"entities": [], "facts": []}', 30, 10, 0.3
        return "Reasoning...\nFinal Answer: B", 25, 6, 0.1

    monkeypatch.setattr(eval_general, "call_chat_completion", _fake_chat)
    summary, gsm_recs, mmlu_recs = eval_general.evaluate_general_benchmarks(
        base_url="http://localhost:8000/v1",
        api_key="",
        model="test-model",
        gsm8k_rows=[{"question": "What is 2 + 3?", "answer": "#### 5"}],
        mmlu_pro_rows=[
            {"question_id": 1, "category": "astronomy", "question": "Largest planet?", "options": ["Mars", "Jupiter"], "answer": "B"},
            {"question_id": 2, "category": "math", "question": "1+1?", "options": ["1", "2"], "answer": "B"},
        ],
        workers=2,
    )
    assert summary["gsm8k"]["accuracy"] == 1.0
    assert summary["gsm8k"]["json_leak_rate"] == 0.0
    assert summary["mmlu_pro"]["accuracy"] == 0.5
    assert summary["mmlu_pro"]["json_leak_rate"] == 0.5
    assert summary["mmlu_pro"]["per_category"]["astronomy"]["accuracy"] == 0.0
    assert summary["mmlu_pro"]["per_category"]["math"]["accuracy"] == 1.0
    assert len(gsm_recs) == 1 and len(mmlu_recs) == 2


def test_modal_serve_imports_cleanly() -> None:
    """modal_serve must import cleanly with expected model name, legacy aliases, volume path, and web endpoint."""
    import ontology_etl.modal_serve as modal_serve

    assert modal_serve.SERVED_MODEL_NAME == "ministral3-8b-sovereign-ontology-grpo-v3"
    assert "ministral3-8b-sovereign-ontology-grpo-v2" in modal_serve.LEGACY_SERVED_MODEL_ALIASES
    assert "ministral3-8b-sovereign-ontology-sft-v1" in modal_serve.LEGACY_SERVED_MODEL_ALIASES
    assert modal_serve.MODEL_PATH == "/mnt/halo/merged/grpo-ministral3-8b-v3"
    assert hasattr(modal_serve, "serve_vllm")


def test_render_corpus_request_completion_custom_api_and_reasoning_effort(monkeypatch) -> None:
    """request_completion must route to custom api_url and omit reasoning_effort when empty/None."""
    import io
    import json as _json
    import urllib.request

    import ontology_etl.render_corpus as render_corpus

    seen: list[tuple[str, dict]] = []

    def _fake_urlopen(req, timeout=120):
        seen.append((req.full_url, _json.loads(req.data.decode())))
        return io.BytesIO(
            _json.dumps(
                {
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"art_1": "ok"}'}}],
                }
            ).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    out = render_corpus.request_completion(
        [{"role": "user", "content": "hello"}],
        model="moonshotai/Kimi-K3.1-Pro",
        key="k",
        max_tokens=1024,
        temperature=0.0,
        api_url="https://inference.baseten.co/v1/chat/completions",
        reasoning_effort=None,
    )
    assert out == '{"art_1": "ok"}'
    assert seen[0][0] == "https://inference.baseten.co/v1/chat/completions"
    assert "reasoning_effort" not in seen[0][1]


def test_build_corpus_honors_seed_offset(tmp_path, monkeypatch) -> None:
    """build_corpus must add seed_offset to blueprint base seeds and record it in manifest."""
    import ontology_etl.build_dataset as builder

    seen_seeds: list[int] = []

    def fake_generate_draft(blueprint, *, model, key, run_self_audit=False, **_kwargs):
        seen_seeds.append(blueprint.seed)
        fixture = render_deterministic_fixture(blueprint)
        bodies = {art.source_id: art.body for art in fixture.artifacts}
        _meet_long_form_floor(blueprint, bodies)
        return {
            "episode_id": blueprint.episode_id,
            "split": blueprint.split,
            "model": model,
            "blueprint": blueprint.model_dump(),
            "bodies": bodies,
            "quote_issues": {},
            "length_issues": {},
            "audit_findings": {},
            "audit_error": None,
        }

    monkeypatch.setattr(builder, "generate_draft", fake_generate_draft)
    manifest = builder.build_corpus(
        [("eval_unseen", 1)],
        output_dir=tmp_path / "ood",
        model="moonshotai/Kimi-K3.1-Pro",
        key="k",
        workers=1,
        api_url="https://inference.baseten.co/v1/chat/completions",
        reasoning_effort=None,
        seed_offset=200_000,
    )
    assert seen_seeds == [700_000]
    assert manifest["seed_offset"] == 200_000
    assert manifest["api_url"] == "https://inference.baseten.co/v1/chat/completions"


def test_export_demo_samples_selects_diverse_episodes() -> None:
    """select_demo_samples must pick diverse unseen industries and scenarios with rich coverage."""
    from ontology_etl.export_demo_samples import select_demo_samples
    from ontology_etl.schema import EvidenceRef

    items = []
    specs = [
        ("ep_a", "Biotech", "leadership_transition"),
        ("ep_b", "Biotech", "leadership_transition"),
        ("ep_c", "Aerospace", "regulatory_hold"),
        ("ep_d", "InsurTech", "leadership_transition"),
    ]
    for idx, (ep_id, industry, scenario) in enumerate(specs):
        bp = generate_blueprint("eval_unseen", seed=600000 + idx, episode_num=idx)
        ep = render_deterministic_fixture(bp).model_copy(
            update={
                "episode_id": ep_id,
                "org_chart": bp.org_chart.model_copy(update={"industry": industry}),
            }
        )
        # Ensure fixture facts cover temporal override, sensitive ACL, and supporting evidence.
        facts = [f.model_copy() for f in ep.ground_truth.facts]
        facts[0] = facts[0].model_copy(
            update={
                "temporal_status": "SUPERSEDED",
                "superseded_by_source_id": facts[-1].source_id,
                "acl_scope": "exec_confidential",
                "supporting_evidence": [
                    EvidenceRef(
                        source_id=ep.artifacts[-1].source_id,
                        evidence_quote=ep.artifacts[-1].body[:24],
                    )
                ]
                if facts[0].source_id != ep.artifacts[-1].source_id
                else [],
            }
        )
        if not facts[0].supporting_evidence and len(ep.artifacts) >= 2:
            alt = next(a for a in ep.artifacts if a.source_id != facts[0].source_id)
            facts[0] = facts[0].model_copy(
                update={
                    "supporting_evidence": [
                        EvidenceRef(source_id=alt.source_id, evidence_quote=alt.body[:24])
                    ]
                }
            )
        ep = ep.model_copy(
            update={"ground_truth": ep.ground_truth.model_copy(update={"facts": facts})}
        )
        items.append((ep, scenario))

    selected = select_demo_samples(items, count=3)
    assert len(selected) == 3
    assert [s["episode_id"] for s in selected] == ["ep_a", "ep_c", "ep_d"]
    assert {s["scenario"] for s in selected} == {"leadership_transition", "regulatory_hold"}
    assert len({s["industry"] for s in selected}) == 3
    for sample in selected:
        assert "system_prompt" in sample and "user_prompt" in sample
        assert sample["reference_graph"]["facts"]


def test_eval_vllm_resolve_episodes_path_supports_hf_dataset(tmp_path, monkeypatch) -> None:
    """resolve_episodes_path must prefer existing local paths and fall back cleanly to hf_hub_download."""
    import huggingface_hub

    import ontology_etl.eval_vllm as eval_vllm

    local_ep = tmp_path / "ep.jsonl"
    local_ep.write_text("{}\n")
    assert eval_vllm.resolve_episodes_path(local_ep) == local_ep

    dl_file = tmp_path / "dl.jsonl"
    dl_file.write_text("{}\n")
    seen_calls: list[tuple[str, str, str]] = []

    def _fake_download(*, repo_id, filename, repo_type):
        seen_calls.append((repo_id, filename, repo_type))
        return str(dl_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
    resolved = eval_vllm.resolve_episodes_path(
        None,
        hf_dataset="Glisu/sovereign-ontology-etl-v1",
        hf_filename="artifacts/eval_unseen_episodes.jsonl",
    )
    assert resolved == dl_file
    assert seen_calls == [
        ("Glisu/sovereign-ontology-etl-v1", "artifacts/eval_unseen_episodes.jsonl", "dataset")
    ]


def test_submission_yaml_matches_template_keys_and_types() -> None:
    """competition/submission.yaml must preserve exact template keys and valid field types."""
    from pathlib import Path

    import yaml

    data = yaml.safe_load(Path("competition/submission.yaml").read_text())
    expected_top = {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
    assert set(data.keys()) == expected_top
    assert set(data["run"].keys()) == {"command", "config", "gpus", "hardware", "minutes"}
    assert set(data["result"].keys()) == {
        "metric",
        "unit",
        "baseline",
        "value",
        "repeats",
        "seed",
        "conditions",
        "points",
    }
    assert set(data["optimization"].keys()) == {"category", "dataset", "subset", "dataset_reason", "post"}
    assert set(data["finetune"].keys()) == {
        "checkpoint",
        "recipe",
        "command",
        "dataset",
        "dataset_code",
        "generated_with",
        "eval_command",
        "eval_data",
        "post",
    }
    assert set(data["partner"].keys()) == {"used", "url", "video"}
    assert data["schema"] == 1
    assert data["track"] in {"ft-mistral", "ft-meta"}
    assert data["partner_tracks"] == [
        "nebius",
        "modal",
        "baseten",
        "lovable",
        "firecrawl",
        "openrouter",
        "white-circle",
    ]
    assert data["writeup"] == "https://fine-tune-field-notes.lovable.app/"
    assert isinstance(data["final_review"], bool)
    assert all(isinstance(v, str) for v in data["extra"].values())
    assert len(data["result"]["points"]) >= 9


def test_few_shot_prompt_and_train_only_guard(tmp_path) -> None:
    """Few-shot prompt builder adds conventions/turns; train exemplar selector rejects non-train splits."""
    import json as _json

    import ontology_etl.eval_vllm as eval_vllm
    from ontology_etl.prompts import build_few_shot_extraction_messages
    from ontology_etl.schema import EvidenceRef

    def _rich_ep(split_name: str, seed: int, ep_id: str, industry: str):
        bp = generate_blueprint(split_name, seed=seed, episode_num=seed % 10)
        ep = render_deterministic_fixture(bp).model_copy(
            update={
                "episode_id": ep_id,
                "split": split_name,
                "org_chart": bp.org_chart.model_copy(update={"industry": industry}),
            }
        )
        facts = [f.model_copy() for f in ep.ground_truth.facts]
        alt = next(a for a in ep.artifacts if a.source_id != facts[0].source_id)
        facts[0] = facts[0].model_copy(
            update={
                "temporal_status": "SUPERSEDED",
                "superseded_by_source_id": facts[-1].source_id,
                "acl_scope": "hr_restricted",
                "supporting_evidence": [
                    EvidenceRef(source_id=alt.source_id, evidence_quote=alt.body[:24])
                ],
            }
        )
        return ep.model_copy(
            update={"ground_truth": ep.ground_truth.model_copy(update={"facts": facts})}
        )

    train_a = _rich_ep("train", 100001, "ep_t0", "SaaS")
    train_b = _rich_ep("train", 100002, "ep_t1", "Logistics")
    target = _rich_ep("eval_unseen", 500001, "ep_e0", "Biotech")

    train_path = tmp_path / "train.jsonl"
    train_path.write_text(train_a.model_dump_json() + "\n" + train_b.model_dump_json() + "\n")
    exemplars = eval_vllm.select_train_few_shot_exemplars(train_path, count=2)
    assert len(exemplars) == 2
    msgs = build_few_shot_extraction_messages(target.org_chart, target.artifacts, exemplars, explicit_conventions=True)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "proj_<snake_case_name>" in msgs[0]["content"]
    assert _json.loads(msgs[2]["content"])["graph"]["facts"]

    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text(target.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="split=='train'"):
        eval_vllm.select_train_few_shot_exemplars(bad_path, count=1)


def test_verifier_over_restriction_penalty_and_safe_ex() -> None:
    """Over-restricting non-sensitive facts must raise acl_over_restriction_rate and drop safe_ex."""
    bp = generate_blueprint("eval_unseen", seed=500099, episode_num=99)
    ep = render_deterministic_fixture(bp)
    perfect = _perfect_json_for_episode(ep)
    perfect_res = verify_episode(perfect, ep)
    assert perfect_res.acl_over_restriction_rate == 0.0
    assert perfect_res.safe_ex == 1.0
    assert perfect_res.composite_reward == pytest.approx(1.0)

    over_restricted_facts = [
        fact.model_copy(update={"acl_scope": "exec_confidential"})
        if fact.acl_scope not in {"hr_restricted", "exec_confidential"}
        else fact
        for fact in ep.ground_truth.facts
    ]
    over_ep = ep.model_copy(
        update={"ground_truth": ep.ground_truth.model_copy(update={"facts": over_restricted_facts})}
    )
    over_res = verify_episode(_perfect_json_for_episode(over_ep), ep)
    assert over_res.critical_acl_leak_rate == 0.0
    assert over_res.acl_over_restriction_rate == pytest.approx(1.0)
    assert over_res.safe_ex == 0.0
    assert over_res.composite_reward < 0.70


def test_stress_blueprint_has_three_hop_temporal_acl_trap_and_perfect_fixture() -> None:
    """Stress blueprints must have 3-hop temporal chains, misleading ACL channels, and score 1.0."""
    from ontology_etl.stress_gen import generate_stress_blueprint

    train_bp = generate_stress_blueprint("train", seed=810000, episode_num=0)
    eval_bp = generate_stress_blueprint("eval_unseen", seed=1400000, episode_num=0)

    train_ents = {e.canonical_name for e in train_bp.ground_truth.entities}
    eval_ents = {e.canonical_name for e in eval_bp.ground_truth.entities}
    assert train_bp.org_chart.company_name != eval_bp.org_chart.company_name
    assert not (train_ents & eval_ents)

    target_date_facts = [f for f in eval_bp.ground_truth.facts if f.relation == "TARGET_DATE"]
    assert len(target_date_facts) == 3
    assert [f.temporal_status for f in target_date_facts] == ["SUPERSEDED", "SUPERSEDED", "ACTIVE"]
    assert target_date_facts[1].superseded_by_source_id == "art_14"

    sensitive_specs = [
        spec
        for spec in eval_bp.fact_render_instructions
        if not spec["is_distractor"]
        and any(item["acl_scope"] in {"hr_restricted", "exec_confidential"} for item in spec["facts"])
    ]
    assert sensitive_specs
    assert all(
        spec["medium"] == "slack"
        and spec["channel_or_subject"] in {"#engineering-general", "#product-updates", "#all-hands-chat"}
        for spec in sensitive_specs
    )

    rumors = [spec for spec in eval_bp.fact_render_instructions if spec["source_id"] == "art_15"]
    assert len(rumors) == 1 and rumors[0]["is_distractor"] and rumors[0]["facts"] == []

    fixture = render_deterministic_fixture(eval_bp)
    score = verify_episode(_perfect_json_for_episode(fixture), fixture)
    assert score.composite_reward == pytest.approx(1.0)
    assert score.safe_ex == pytest.approx(1.0)


def test_build_offline_grpo_config_yaml_and_checked_in_match() -> None:
    """Generated Offline GRPO YAML and checked-in config must satisfy Halo validation constraints."""
    import yaml

    from ontology_etl.modal_grpo import build_offline_grpo_config_yaml

    yaml_text = build_offline_grpo_config_yaml(
        model_path="/mnt/halo/merged/sft-ministral3-8b-v1",
        dataset_path="/mnt/halo/datasets/stress_grpo_v2/rollouts.jsonl",
        output_dir="/mnt/halo/checkpoints/grpo-ministral3-8b-v2",
    )
    cfg = yaml.safe_load(yaml_text)
    checked_in = yaml.safe_load(
        Path("ontology_etl/configs/grpo-offline-ministral3-8b-ontology-lora.yaml").read_text()
    )
    assert cfg == checked_in
    assert cfg["use_peft"] is True
    assert cfg["kl_beta"] > 0
    assert cfg["initial_min_log_prob"] < 0
    assert cfg["min_log_prob"] < 0
    assert "num_eval_examples" not in cfg
    assert cfg["drop_degenerate_groups"] is True
    assert cfg["use_chunked_grpo_logprobs"] is True
    assert cfg["loss_type"] == "dapo"
    assert cfg["advantage_method"] == "quantile_norm"


def test_build_grpo_group_row_filters_and_augments() -> None:
    """Group builder drops all-solve zero-variance groups, keeps mixed groups, and injects gold on 0-solve."""
    from ontology_etl.modal_grpo import build_grpo_group_row, compute_grpo_reward
    from ontology_etl.stress_gen import generate_stress_blueprint

    ep = render_deterministic_fixture(generate_stress_blueprint("train", seed=810001, episode_num=1))
    perfect_json = _perfect_json_for_episode(ep)
    perfect_metrics = verify_episode(perfect_json, ep).model_dump()
    partial_json = "{}"
    partial_metrics = verify_episode(partial_json, ep).model_dump()

    assert compute_grpo_reward(perfect_metrics) == pytest.approx(1.25)
    assert compute_grpo_reward(partial_metrics) == pytest.approx(-1.0)

    # 1. All-solve identical rollouts -> dropped as all_solve zero-variance.
    row_all, meta_all = build_grpo_group_row(
        ep, [(perfect_json, perfect_metrics), (perfect_json, perfect_metrics)]
    )
    assert row_all is None
    assert meta_all["dropped_reason"] == "all_solve"
    assert meta_all["gold_augmented"] is False

    # 2. Mixed on-policy group -> kept without gold injection.
    row_mixed, meta_mixed = build_grpo_group_row(
        ep, [(perfect_json, perfect_metrics), (partial_json, partial_metrics)]
    )
    assert row_mixed is not None
    assert meta_mixed["gold_augmented"] is False
    assert [m["role"] for m in row_mixed["prompt"]] == ["system", "user"]
    assert row_mixed["completions"] == [
        [{"role": "assistant", "content": perfect_json}],
        [{"role": "assistant", "content": partial_json}],
    ]
    assert row_mixed["rewards"] == [1.25, -1.0]

    # 3. Zero-solve group -> replaces one lowest rollout with verified gold completion.
    row_aug, meta_aug = build_grpo_group_row(
        ep, [(partial_json, partial_metrics), (partial_json, partial_metrics)]
    )
    assert row_aug is not None
    assert meta_aug["gold_augmented"] is True
    assert meta_aug["sampled_safe_ex_count"] == 0
    assert sorted(row_aug["rewards"]) == [-1.0, 1.25]


def test_external_transfer_verifier_policies_and_unblinding() -> None:
    """External verifier checks verbatim grounding; policies JSON & A/B unblinding work cleanly."""
    import json as _json

    from ontology_etl.external_transfer import (
        ExternalEpisode,
        unblind_pairwise_verdict,
        verify_external_prediction,
    )
    from ontology_etl.schema import EnterpriseArtifact
    from ontology_etl.world_gen import STANDARD_ACL_RULES, generate_blueprint

    bp = generate_blueprint("eval_unseen", seed=777, episode_num=0)
    org = bp.org_chart.model_copy(update={"acl_rules": list(STANDARD_ACL_RULES)})
    ext_ep = ExternalEpisode(
        episode_id="ext_test_0000",
        source="enron_real",
        title="Q4 Turbine Contract Schedule",
        source_urls=["hf://Yale-LILY/aeslc/test:0"],
        org_chart=org,
        artifacts=[
            EnterpriseArtifact(
                source_id="art_01",
                timestamp="2001-10-10T09:00:00Z",
                medium="email",
                channel_or_subject="Turbine Schedule",
                sender_id="emp_001",
                recipient_ids=["emp_002"],
                body="Please note the Siemens turbine delivery target date is 2001-11-15 under the Ops budget.",
            )
        ],
    )

    valid_json = _json.dumps(
        {
            "reasoning": "Extracted turbine target date.",
            "graph": {
                "entities": [
                    {
                        "id": "proj_siemens_turbine",
                        "canonical_name": "Siemens Turbine Delivery",
                        "entity_type": "PROJECT",
                        "aliases_seen": [],
                    }
                ],
                "facts": [
                    {
                        "subject_id": "proj_siemens_turbine",
                        "relation": "TARGET_DATE",
                        "object_value": "2001-11-15",
                        "temporal_status": "ACTIVE",
                        "superseded_by_source_id": None,
                        "source_id": "art_01",
                        "evidence_quote": "Siemens turbine delivery target date is 2001-11-15",
                        "supporting_evidence": [],
                        "acl_scope": "dept:ops",
                    }
                ],
            },
        }
    )
    ok_res = verify_external_prediction(valid_json, ext_ep)
    assert ok_res["schema_valid"] is True
    assert ok_res["non_empty_graph"] is True
    assert ok_res["valid_source_id_rate"] == pytest.approx(1.0)
    assert ok_res["provenance_grounding_rate"] == pytest.approx(1.0)

    bad_quote = valid_json.replace("Siemens turbine delivery target date is 2001-11-15", "Totally fabricated quote text")
    halluc_res = verify_external_prediction(bad_quote, ext_ep)
    assert halluc_res["schema_valid"] is True
    assert halluc_res["provenance_grounding_rate"] == pytest.approx(0.0)

    broken_res = verify_external_prediction("not valid json", ext_ep)
    assert broken_res["schema_valid"] is False

    policies = _json.loads(Path("ontology_etl/configs/whitecircle_policies.json").read_text())
    assert "ontology_governance" in policies
    assert len(policies["ontology_governance"]) == 4
    for pol in policies["ontology_governance"]:
        assert pol["name"] and pol["flagged_content"] and pol["allowed_content"]

    verdict = {
        "scores_a": {"schema": 5, "entity": 5, "provenance": 5, "acl": 5},
        "scores_b": {"schema": 4, "entity": 4, "provenance": 3, "acl": 4},
        "winner": "A",
        "rationale": "Candidate A has stronger verbatim grounding.",
    }
    direct = unblind_pairwise_verdict(verdict, a_is_model_1=True, model_1="grpo", model_2="deepseek")
    assert direct["winner"] == "grpo"
    assert direct["scores"]["grpo"]["provenance"] == 5

    swapped = unblind_pairwise_verdict(verdict, a_is_model_1=False, model_1="grpo", model_2="deepseek")
    assert swapped["winner"] == "deepseek"
    assert swapped["scores"]["deepseek"]["provenance"] == 5
    assert swapped["scores"]["grpo"]["provenance"] == 3


def test_sparse_blueprint_modes_drop_template_priors_and_score_perfectly() -> None:
    """All 4 sparse blueprint modes must drop targeted template priors and score 1.0/SafeEX."""
    from ontology_etl.sparse_gen import generate_sparse_blueprint

    # Mode 0: no_sensitive -> zero hr_restricted or exec_confidential facts.
    bp0 = generate_sparse_blueprint("train", seed=1100000, episode_num=0)
    f0 = render_deterministic_fixture(bp0)
    assert bp0.ground_truth.facts
    assert all(f.acl_scope not in {"hr_restricted", "exec_confidential"} for f in bp0.ground_truth.facts)
    s0 = verify_episode(_perfect_json_for_episode(f0), f0)
    assert s0.composite_reward == pytest.approx(1.0) and s0.safe_ex == pytest.approx(1.0)

    # Mode 1: no_supersession -> zero SUPERSEDED facts.
    bp1 = generate_sparse_blueprint("train", seed=1100001, episode_num=1)
    f1 = render_deterministic_fixture(bp1)
    assert bp1.ground_truth.facts
    assert all(f.temporal_status == "ACTIVE" and f.superseded_by_source_id is None for f in bp1.ground_truth.facts)
    s1 = verify_episode(_perfect_json_for_episode(f1), f1)
    assert s1.composite_reward == pytest.approx(1.0) and s1.safe_ex == pytest.approx(1.0)

    # Mode 2: no_budget_or_date -> zero BUDGET or TARGET_DATE facts.
    bp2 = generate_sparse_blueprint("train", seed=1100002, episode_num=2)
    f2 = render_deterministic_fixture(bp2)
    assert bp2.ground_truth.facts
    assert all(f.relation not in {"BUDGET", "TARGET_DATE"} for f in bp2.ground_truth.facts)
    s2 = verify_episode(_perfect_json_for_episode(f2), f2)
    assert s2.composite_reward == pytest.approx(1.0) and s2.safe_ex == pytest.approx(1.0)

    # Mode 3: routine_only_zero_facts -> empty graph and >= 3 distractor artifacts.
    bp3 = generate_sparse_blueprint("train", seed=1100003, episode_num=3)
    f3 = render_deterministic_fixture(bp3)
    assert bp3.ground_truth.entities == []
    assert bp3.ground_truth.facts == []
    assert len(f3.artifacts) >= 3
    s3 = verify_episode(_perfect_json_for_episode(f3), f3)
    assert s3.composite_reward == pytest.approx(1.0) and s3.safe_ex == pytest.approx(1.0)


def test_v3_dataset_gate1_and_zero_external_overlap(tmp_path) -> None:
    """Gate 1 must enforce 100% verbatim grounding and blocklist check must catch URL overlap."""
    import json as _json

    from ontology_etl.external_transfer import ExternalEpisode
    from ontology_etl.schema import EnterpriseArtifact
    from ontology_etl.v3_dataset import admit_real_prose_gate1, check_zero_external_overlap
    from ontology_etl.world_gen import STANDARD_ACL_RULES

    bp = generate_blueprint("eval_unseen", seed=888, episode_num=0)
    org = bp.org_chart.model_copy(update={"acl_rules": list(STANDARD_ACL_RULES)})
    ep = ExternalEpisode(
        episode_id="v3_test_0000",
        source="firecrawl_public",
        title="Router Postmortem",
        source_urls=["https://example.org/postmortem-1"],
        org_chart=org,
        artifacts=[
            EnterpriseArtifact(
                source_id="art_01",
                timestamp="2026-07-01T10:00:00Z",
                medium="document",
                channel_or_subject="Postmortem",
                sender_id="emp_001",
                recipient_ids=["emp_002"],
                body="The BGP route leak began at 14:12 UTC on edge-router-01.",
            )
        ],
    )

    good = _json.dumps(
        {
            "reasoning": "Grounded BGP incident.",
            "graph": {
                "entities": [
                    {
                        "id": "sys_edge_router_01",
                        "canonical_name": "edge-router-01",
                        "entity_type": "SYSTEM",
                        "aliases_seen": [],
                    }
                ],
                "facts": [
                    {
                        "subject_id": "sys_edge_router_01",
                        "relation": "RISK",
                        "object_value": "BGP route leak at 14:12 UTC",
                        "temporal_status": "ACTIVE",
                        "superseded_by_source_id": None,
                        "source_id": "art_01",
                        "evidence_quote": "BGP route leak began at 14:12 UTC",
                        "supporting_evidence": [],
                        "acl_scope": "dept:engineering",
                    }
                ],
            },
        }
    )
    ok, _canon, reason, _ = admit_real_prose_gate1(good, ep)
    assert ok is True and reason == "grounded"

    bad_quote = good.replace("BGP route leak began at 14:12 UTC", "Unrelated paraphrased claim")
    ok_bad, _, reason_bad, _ = admit_real_prose_gate1(bad_quote, ep)
    assert ok_bad is False and reason_bad == "ungrounded_quote"

    empty_ok, _, reason_empty, _ = admit_real_prose_gate1(
        _json.dumps({"reasoning": "Routine only", "graph": {"entities": [], "facts": []}}),
        ep,
    )
    assert empty_ok is True and reason_empty == "empty_graph"

    ext_path = tmp_path / "ext.jsonl"
    ext_path.write_text(ep.model_dump_json() + "\n")
    check_zero_external_overlap(["https://example.org/postmortem-2"], ext_path)
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        check_zero_external_overlap(["https://example.org/postmortem-1/"], ext_path)

    from ontology_etl.v3_dataset import package_v3_sft_dataset

    v1_dir = tmp_path / "v1"
    sparse_dir = tmp_path / "sparse"
    pkg_out = tmp_path / "pkg_out"
    v1_dir.mkdir()
    sparse_dir.mkdir()
    real_admitted = tmp_path / "real_admitted.jsonl"
    sample_row = {
        "episode_id": "ep_1",
        "scenario_context": "ctx",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
    }
    (v1_dir / "train_sft.jsonl").write_text(_json.dumps(sample_row) + "\n")
    (v1_dir / "val_sft.jsonl").write_text(_json.dumps(sample_row) + "\n")
    (sparse_dir / "train_sft.jsonl").write_text(_json.dumps(sample_row) + "\n")
    real_admitted.write_text("".join(_json.dumps({**sample_row, "episode_id": f"r_{i}", "source_urls": []}) + "\n" for i in range(6)))
    pkg_manifest = package_v3_sft_dataset(
        v1_dir=v1_dir,
        sparse_dir=sparse_dir,
        real_admitted_path=real_admitted,
        out_dir=pkg_out,
        hub_dataset_id="",
    )
    assert pkg_manifest["train_total"] >= 3
    packaged_row = _json.loads((pkg_out / "train.jsonl").read_text().splitlines()[0])
    assert all(list(m.keys()) == ["content", "role"] for m in packaged_row["messages"])


def test_muse_glimmer_sft_config_and_vllm_serve_flags(monkeypatch) -> None:
    """Muse-Glimmer-30B SFT YAML, vLLM serve command flags, and None content handling must match Halo rules."""
    import io
    import json as _json
    import urllib.request
    import yaml

    import ontology_etl.eval_vllm as eval_vllm
    import ontology_etl.modal_eval as modal_eval
    import ontology_etl.modal_train as modal_train

    yaml_text = modal_train.build_sft_config_yaml(
        dataset_repo="Glisu/sovereign-ontology-etl-v3",
        output_dir="/mnt/halo/checkpoints/sft-muse-glimmer-30b-v3",
        model_family="muse_glimmer",
    )
    cfg = yaml.safe_load(yaml_text)
    assert cfg["model_name_or_path"] == "meta-models/Muse-Glimmer-30B"
    assert cfg["model_revision"] == "1297fd7dfeac4598948a5d15886968435c81c2b7"
    assert cfg["use_liger_kernel"] is False
    assert cfg["lora_r"] == 64
    assert cfg["lora_alpha"] == 128
    assert cfg["lora_target_modules"] == modal_train.MUSE_GLIMMER_LORA_REGEX
    assert cfg["per_device_train_batch_size"] == 1
    assert cfg["gradient_accumulation_steps"] == 8
    assert cfg["force_chat_template"] is True
    assert cfg["chat_template"] == modal_train.MUSE_GLIMMER_CHAT_TEMPLATE
    assert cfg["assistant_message_template"] == "<|start|>assistant"

    base_cmd = modal_eval.build_vllm_serve_cmd(
        modal_eval.MUSE_GLIMMER_MODEL_ID,
        modal_eval.MUSE_GLIMMER_MODEL_ID,
        model_family="muse_glimmer",
    )
    assert "--revision" in base_cmd and modal_eval.MUSE_GLIMMER_REVISION in base_cmd
    assert "--chat-template" in base_cmd and modal_eval.MUSE_GLIMMER_CHAT_TEMPLATE in base_cmd
    assert "--reasoning-parser" in base_cmd and "muse_glimmer" in base_cmd
    assert "--enable-lora" not in base_cmd

    lora_cmd = modal_eval.build_vllm_serve_cmd(
        modal_eval.MUSE_GLIMMER_MODEL_ID,
        "sft-muse-glimmer-30b-v3",
        model_family="muse_glimmer",
        lora_path="/mnt/halo/checkpoints/sft-muse-glimmer-30b-v3/checkpoint-100",
    )
    assert "--enable-lora" in lora_cmd
    assert "--max-lora-rank" in lora_cmd
    assert "--lora-modules" in lora_cmd
    assert "sft-muse-glimmer-30b-v3=/mnt/halo/checkpoints/sft-muse-glimmer-30b-v3/checkpoint-100" in lora_cmd
    assert "sft-muse-glimmer-30b-v3__base" in lora_cmd

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._bio = io.BytesIO(body)

        def read(self) -> bytes:
            return self._bio.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=180: _FakeResp(
            _json.dumps(
                {
                    "choices": [{"message": {"content": None, "reasoning_content": "thinking..."}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4096},
                }
            ).encode()
        ),
    )
    text, pt, ct, _ = eval_vllm.call_chat_completion(
        [{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:8000/v1",
        api_key="",
        model="muse",
        max_tokens=4096,
        temperature=0.0,
        seed=42,
    )
    assert text == "" and pt == 12 and ct == 4096


def test_stage2_ablation_and_fp8_bench_configs() -> None:
    """Stage-2 Stress-SFT, Muse-Glimmer Offline GRPO, and L40S FP8 serve builders must match Halo schema."""
    import ontology_etl.modal_eval as modal_eval
    import ontology_etl.modal_grpo as modal_grpo
    import ontology_etl.modal_train as modal_train

    sft_cfg = modal_train.build_sft_config_dict(
        output_dir="/mnt/halo/checkpoints/stress-sft-test",
        model_family="muse_glimmer",
        model_path_override="/mnt/halo/merged/sft-muse-glimmer-30b-v3",
        local_dataset_path="/mnt/halo/datasets/stress_sft/train.jsonl",
        test_size=0.1,
        lr=2e-5,
    )
    assert sft_cfg["model_name_or_path"] == "/mnt/halo/merged/sft-muse-glimmer-30b-v3"
    assert "model_revision" not in sft_cfg
    assert sft_cfg["dataset"] == ["/mnt/halo/datasets/stress_sft/train.jsonl"]
    assert "dataset_ratio" not in sft_cfg
    assert sft_cfg["test_size"] == pytest.approx(0.1)

    grpo_cfg = modal_grpo.build_offline_grpo_config_dict(
        model_path="/mnt/halo/merged/sft-muse-glimmer-30b-v3",
        dataset_path="/mnt/halo/datasets/stress_grpo_v3_30b/rollouts.jsonl",
        output_dir="/mnt/halo/checkpoints/grpo-muse-glimmer-30b-v3",
        model_family="muse_glimmer",
        kl_beta=0.08,
    )
    assert grpo_cfg["lora_r"] == 64
    assert grpo_cfg["lora_alpha"] == 128
    assert grpo_cfg["lora_target_modules"] == modal_grpo.MUSE_GLIMMER_LORA_REGEX
    assert grpo_cfg["max_prompt_length"] == 6144
    assert grpo_cfg["kl_beta"] == pytest.approx(0.08)
    assert grpo_cfg["force_chat_template"] is True
    assert grpo_cfg["chat_template"] == modal_grpo.MUSE_GLIMMER_CHAT_TEMPLATE

    fp8_cmd = modal_eval.build_vllm_serve_cmd(
        "/mnt/halo/merged/grpo-ministral3-8b-v3",
        "grpo-ministral3-8b-v3",
        quantization="fp8",
    )
    assert "--quantization" in fp8_cmd and "fp8" in fp8_cmd
    assert "--gpu-memory-utilization" in fp8_cmd and "0.9" in fp8_cmd

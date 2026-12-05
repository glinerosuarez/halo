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

from ontology_etl import (  # noqa: E402
    OntologyExtractionOutput,
    build_extraction_messages,
    build_nebius_render_prompt,
    generate_blueprint,
    render_deterministic_fixture,
    verify_episode,
)
from ontology_etl.render_corpus import assemble_episode, verify_existing_episode  # noqa: E402
from ontology_etl.render_styles import DISTRACTOR_BODIES, STYLE_TEMPLATES  # noqa: E402


def _perfect_json_for_episode(episode) -> str:
    payload = OntologyExtractionOutput(
        reasoning="Verified timestamps, resolved employee aliases, and preserved HR/exec ACL boundaries.",
        graph=episode.ground_truth,
    )
    return payload.model_dump_json()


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
    expected = 1.0 - 0.45 * (1.0 - res.provenance_grounding_rate)
    assert res.composite_reward == pytest.approx(expected)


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
    assert "hr_restricted" in ext_msgs[1]["content"]

    render_msgs = build_nebius_render_prompt(bp)
    assert len(render_msgs) == 2
    assert bp.org_chart.company_name in render_msgs[1]["content"]
    assert "evidence_quotes" in render_msgs[1]["content"]
    assert "Do not write message bodies" in render_msgs[0]["content"]


def test_rendered_episode_uses_only_approved_surface_forms() -> None:
    blueprint = generate_blueprint("train", seed=88, episode_num=7)
    choices = {
        spec["source_id"]: (
            {"distractor": "coffee"}
            if spec["is_distractor"]
            else {"style": "update"}
            if spec["medium"] in {"slack", "email"}
            else {"style": "summary"}
        )
        for spec in blueprint.fact_render_instructions
    }
    rendered = assemble_episode(blueprint, json.dumps(choices))
    assert rendered.ground_truth == blueprint.ground_truth
    verify_existing_episode(blueprint, rendered)
    by_source = {artifact.source_id: artifact for artifact in rendered.artifacts}
    for spec in blueprint.fact_render_instructions:
        body = by_source[spec["source_id"]].body
        if spec["is_distractor"]:
            assert body == DISTRACTOR_BODIES["coffee"]
        else:
            assert all(body.count(fact["evidence_quote"]) == 1 for fact in spec["facts"])
            assert body.startswith(("Quick update:", "Hi ", "Summary:"))

    source = blueprint.fact_render_instructions[0]["source_id"]
    choices[source] = {"style": "update", "body": "Julian approved a new budget"}
    with pytest.raises(ValueError, match="Invalid style choice"):
        assemble_episode(blueprint, json.dumps(choices))

    choices[source] = "Julian approved a new budget"
    with pytest.raises(ValueError, match="must be a JSON object"):
        assemble_episode(blueprint, json.dumps(choices))

    choices[source] = {"style": "invented style"}
    with pytest.raises(ValueError, match="Invalid style choice"):
        assemble_episode(blueprint, json.dumps(choices))

    del choices[source]
    with pytest.raises(ValueError, match="Source IDs differ"):
        assemble_episode(blueprint, json.dumps(choices))


def test_saved_episode_with_invented_claim_cannot_be_reused() -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    choices = {
        spec["source_id"]: {"distractor": "lunch"} if spec["is_distractor"] else {"style": "plain"}
        for spec in blueprint.fact_render_instructions
    }
    for spec in blueprint.fact_render_instructions:
        if not spec["is_distractor"] and spec["medium"] == "email":
            choices[spec["source_id"]] = {"style": "brief"}
        elif not spec["is_distractor"] and spec["medium"] == "meeting_note":
            choices[spec["source_id"]] = {"style": "notes"}
    episode = assemble_episode(blueprint, json.dumps(choices))
    episode.artifacts[0].body += " Julian approved an extra budget."
    with pytest.raises(ValueError, match="outside approved surface forms"):
        verify_existing_episode(blueprint, episode)


def test_all_approved_styles_preserve_quotes_without_model_prose() -> None:
    blueprint = generate_blueprint("train", seed=1000, episode_num=0)
    for medium, styles in STYLE_TEMPLATES.items():
        for style in styles:
            choices = {
                spec["source_id"]: (
                    {"distractor": "lunch"}
                    if spec["is_distractor"]
                    else {"style": style if spec["medium"] == medium else next(iter(STYLE_TEMPLATES[spec["medium"]]))}
                )
                for spec in blueprint.fact_render_instructions
            }
            episode = assemble_episode(blueprint, json.dumps(choices))
            by_source = {artifact.source_id: artifact for artifact in episode.artifacts}
            for spec in blueprint.fact_render_instructions:
                if spec["medium"] == medium and not spec["is_distractor"]:
                    body = by_source[spec["source_id"]].body
                    for fact in spec["facts"]:
                        assert body.count(fact["evidence_quote"]) == 1

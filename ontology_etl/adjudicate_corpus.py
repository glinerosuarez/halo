"""Prepare a human review packet and score its completed labels.

Example: python -m ontology_etl.adjudicate_corpus prepare --draft DRAFT --findings FINDINGS --output PACKET
         python -m ontology_etl.adjudicate_corpus score --packet PACKET
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

LABELS = {"unsupported", "supported", "non_material"}


def prepare_packet(draft: dict, findings: dict[str, list[str]]) -> dict:
    """Include every reviewer flag plus one reproducible unflagged passage per artifact."""
    specs = {spec["source_id"]: spec for spec in draft["blueprint"]["fact_render_instructions"]}
    bodies = draft["bodies"]
    if set(findings) != set(bodies) or set(specs) != set(bodies):
        raise ValueError("Draft, blueprint, and findings must cover the same sources")
    rows = []
    for source_id, body in bodies.items():
        spec = specs[source_id]
        blocked = []
        context = {
            "episode_id": draft["episode_id"],
            "source_id": source_id,
            "medium": spec["medium"],
            "body": body,
            "planned_quotes": [fact["evidence_quote"] for fact in spec["facts"]],
            "scene_beats": spec.get("scene_beats", []),
            "prior_references": spec.get("prior_references", []),
            "background_text": spec.get("distractor_text", ""),
        }
        for span in findings[source_id]:
            if not span.strip() or body.count(span) != 1:
                raise ValueError(f"Reviewer span is missing or ambiguous in {source_id}: {span!r}")
            start = body.index(span)
            blocked.append((start, start + len(span)))
            rows.append({**context, "reviewer_flagged": True, "text": span, "human_label": None, "note": ""})
        candidates = []
        for match in re.finditer(r"[^.!?\n]+(?:[.!?]|$)", body):
            text = match.group().strip()
            if len(text) < 55 or text.lower().startswith(("subject:", "date:", "attendees:")):
                continue
            if any(match.start() < end and start < match.end() for start, end in blocked):
                continue
            candidates.append(text)
        if candidates:
            picked = min(
                candidates,
                key=lambda item: hashlib.sha256(f"{draft['episode_id']}:{source_id}:{item}".encode()).hexdigest(),
            )
            rows.append({**context, "reviewer_flagged": False, "text": picked, "human_label": None, "note": ""})
    return {
        "episode_id": draft["episode_id"],
        "scenario_context": draft["blueprint"].get("scenario_context", ""),
        "company_profile": draft["blueprint"]["org_chart"]["profile"],
        "instructions": (
            "A person should label each row unsupported, supported, or non_material using the plan and full body. "
            "Check the prior referenced sources in the draft before treating a prior claim as supported. "
            "Do not treat the renderer's own prose as ground truth."
        ),
        "rows": rows,
    }


def score_packet(packet: dict) -> dict:
    """Report flag precision and sampled unflagged miss rate, never claim full recall."""
    rows = packet["rows"]
    if any(row["human_label"] not in LABELS | {None} for row in rows):
        raise ValueError("Unknown human label")
    flagged = [row for row in rows if row["reviewer_flagged"] and row["human_label"] is not None]
    unflagged = [row for row in rows if not row["reviewer_flagged"] and row["human_label"] is not None]
    return {
        "labeled_flagged": len(flagged),
        "total_flagged": sum(row["reviewer_flagged"] for row in rows),
        "flag_precision": (
            sum(row["human_label"] == "unsupported" for row in flagged) / len(flagged) if flagged else None
        ),
        "labeled_unflagged": len(unflagged),
        "total_unflagged_sampled": sum(not row["reviewer_flagged"] for row in rows),
        "unflagged_sample_miss_rate": (
            sum(row["human_label"] == "unsupported" for row in unflagged) / len(unflagged) if unflagged else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--draft", type=Path, required=True)
    prep.add_argument("--findings", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("score")
    score.add_argument("--packet", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        packet = prepare_packet(json.loads(args.draft.read_text()), json.loads(args.findings.read_text()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(packet, indent=2) + "\n")
        sys.stdout.write(f"prepared {len(packet['rows'])} rows: {args.output}\n")
    else:
        sys.stdout.write(json.dumps(score_packet(json.loads(args.packet.read_text())), indent=2) + "\n")


if __name__ == "__main__":
    main()

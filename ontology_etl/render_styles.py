"""Approved surface forms for factual and distractor workplace artifacts."""

from __future__ import annotations

from typing import Any

from ontology_etl.schema import Employee

STYLE_TEMPLATES = {
    "slack": {
        "plain": "{facts}",
        "update": "Quick update: {facts}",
        "visibility": "For visibility: {facts}",
    },
    "email": {
        "brief": "Hi {recipients},\n\nUpdates:\n{facts}\n\nBest,\n{sender}",
        "update": "Hi {recipients},\n\nA quick update:\n{facts}\n\nThanks,\n{sender}",
        "formal": "Hello {recipients},\n\nFor your reference:\n{facts}\n\nRegards,\n{sender}",
    },
    "meeting_note": {
        "notes": "Meeting notes:\n{facts}",
        "discussion": "Discussion:\n{facts}",
        "summary": "Summary:\n{facts}",
    },
}

DISTRACTOR_BODIES = {
    "lunch": "Anyone heading out for lunch today?",
    "coffee": "The coffee machine could use some cleaning.",
    "weather": "The rain really picked up this afternoon.",
    "books": "Any good book recommendations for the weekend?",
}


def build_approved_body(spec: dict[str, Any], choice: dict[str, str], employees: dict[str, Employee]) -> str:
    """Construct an artifact body from fixed evidence and an approved style choice."""
    source_id = spec["source_id"]
    if spec["is_distractor"]:
        if (
            set(choice) != {"distractor"}
            or not isinstance(choice["distractor"], str)
            or choice["distractor"] not in DISTRACTOR_BODIES
        ):
            raise ValueError(f"Invalid distractor choice for {source_id}")
        return DISTRACTOR_BODIES[choice["distractor"]]

    styles = STYLE_TEMPLATES[spec["medium"]]
    if set(choice) != {"style"} or not isinstance(choice["style"], str) or choice["style"] not in styles:
        raise ValueError(f"Invalid style choice for {source_id}")
    facts = []
    for fact in spec["facts"]:
        quote = fact["evidence_quote"]
        if not quote:
            raise ValueError(f"Empty evidence quote in {source_id}")
        facts.append(quote if quote.endswith((".", "!", "?")) else f"{quote}.")
    if not facts:
        raise ValueError(f"Factual artifact {source_id} has no evidence quotes")
    fact_text = " ".join(facts) if spec["medium"] == "slack" else "\n".join(f"- {fact}" for fact in facts)
    sender = employees[spec["sender_id"]]
    recipients = [employees[recipient_id] for recipient_id in spec["recipient_ids"]]
    recipient_names = [recipient.aliases[0] if recipient.aliases else recipient.full_name for recipient in recipients]
    recipient_text = (
        " and ".join(recipient_names) if len(recipient_names) == 2 else ", ".join(recipient_names) or "team"
    )
    return styles[choice["style"]].format(
        facts=fact_text,
        sender=sender.aliases[0] if sender.aliases else sender.full_name,
        recipients=recipient_text,
    )

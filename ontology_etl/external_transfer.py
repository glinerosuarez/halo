"""Zero-overlap real-prose external transfer benchmark: Enron emails + Tavily/Firecrawl public docs,
deterministic verification, White Circle policy grading, and blinded OpenRouter judging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ontology_etl.eval_vllm import (
    call_chat_completion,
    load_api_key,
    select_train_few_shot_exemplars,
)
from ontology_etl.prompts import (
    build_extraction_messages,
    build_few_shot_extraction_messages,
)
from ontology_etl.schema import (
    CompanyOrgChart,
    CompanyProduct,
    CompanyProfile,
    Employee,
    EnterpriseArtifact,
)
from ontology_etl.verifier import (
    _extract_balanced_json,
    _is_fact_grounded,
    _normalize_text,
    parse_extraction_output,
)
from ontology_etl.world_gen import STANDARD_ACL_RULES

_CANONICAL_PREFIXES = ("emp_", "proj_", "client_", "sys_", "ms_", "budget_")
_EMAIL_ADDR_RE = re.compile(r"([A-Za-z][A-Za-z0-9._-]{1,40})@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_NAME_LINE_RE = re.compile(r"(?:From|To|Cc|Author|Owner|Lead):\s*([A-Z][a-z]+ [A-Z][a-z]+)")
_HEADING_RE = re.compile(r"(?m)^(#{1,3}\s+.+)$")
_WS_COLLAPSE_RE = re.compile(r"\n{3,}")

_TAVILY_QUERIES: tuple[tuple[str, str], ...] = (
    ("Cloud Infrastructure", "site:blog.cloudflare.com outage postmortem root cause timeline"),
    ("Developer Platforms", "site:github.blog postmortem incident response engineering"),
    ("FinTech Infrastructure", "site:stripe.com/blog OR site:engineering.atspotify.com postmortem incident"),
    ("Python Governance", "site:peps.python.org PEP steering council accepted decision"),
    ("Rust Governance", "site:rust-lang.github.io/rfcs accepted RFC motivation design"),
    ("Kubernetes Architecture", "site:github.com/kubernetes/enhancements keps readme graduation criteria"),
    ("Apache Governance", "site:apache.org/foundation/records/minutes OR site:apache.org/foundation/board/minutes"),
    ("Cloud Native Governance", "site:cncf.io/blog graduation incubating TOC security audit"),
)

_BLOCKED_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "x.com",
    "twitter.com",
    "facebook.com",
    "linkedin.com",
    "reddit.com",
    "instagram.com",
)


class ExternalEpisode(BaseModel):
    """Gold-free real-prose episode constructed from Enron emails or public Firecrawl docs."""

    episode_id: str
    source: Literal["enron_real", "firecrawl_public"]
    title: str
    source_urls: list[str] = Field(default_factory=list)
    org_chart: CompanyOrgChart
    artifacts: list[EnterpriseArtifact]


def load_external_episodes(path: Path, *, limit: int | None = None) -> list[ExternalEpisode]:
    """Load ExternalEpisode JSONL records from disk."""
    episodes: list[ExternalEpisode] = []
    for line in path.read_text().splitlines():
        raw = line.strip()
        if not raw:
            continue
        episodes.append(ExternalEpisode.model_validate_json(raw))
        if limit is not None and len(episodes) >= limit:
            break
    return episodes


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers=req_headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _http_get_json(url: str, *, timeout: int = 60) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "halo-ontology-etl/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _extract_candidate_people(texts: list[str], *, domain_hint: str) -> list[Employee]:
    """Derive clean org-chart Employee entries from email headers/addresses or fallback placeholders."""
    seen: list[tuple[str, str]] = []
    seen_lower: set[str] = set()

    for text in texts:
        for match in _NAME_LINE_RE.finditer(text):
            full_name = match.group(1).strip()
            if full_name.lower() not in seen_lower:
                seen_lower.add(full_name.lower())
                handle = "@" + full_name.lower().replace(" ", ".")
                seen.append((full_name, handle))
        for match in _EMAIL_ADDR_RE.finditer(text):
            local = match.group(1)
            parts = [p for p in re.split(r"[._-]+", local) if p.isalpha() and len(p) >= 2]
            if len(parts) >= 2:
                full_name = f"{parts[0].title()} {parts[1].title()}"
                if full_name.lower() not in seen_lower:
                    seen_lower.add(full_name.lower())
                    seen.append((full_name, match.group(0).lower()))
            if len(seen) >= 6:
                break
        if len(seen) >= 6:
            break

    defaults = [
        ("Alex Rivera", f"alex.rivera@{domain_hint}"),
        ("Jordan Patel", f"jordan.patel@{domain_hint}"),
        ("Morgan Chen", f"morgan.chen@{domain_hint}"),
        ("Taylor Brooks", f"taylor.brooks@{domain_hint}"),
    ]
    for name, alias in defaults:
        if len(seen) >= 4:
            break
        if name.lower() not in seen_lower:
            seen_lower.add(name.lower())
            seen.append((name, alias))

    roles = [
        ("VP Engineering", "Engineering", None, "exec_confidential"),
        ("Staff Systems Lead", "Engineering", "emp_001", "dept:engineering"),
        ("Operations Manager", "Operations", "emp_001", "dept:ops"),
        ("Finance & Governance Lead", "Finance", "emp_001", "dept:finance"),
        ("Product Lead", "Product", "emp_001", "dept:product"),
        ("People Ops Partner", "HR", "emp_001", "hr_restricted"),
    ]
    employees: list[Employee] = []
    for idx, (full_name, alias) in enumerate(seen[:6]):
        title, dept, mgr, clearance = roles[idx]
        employees.append(
            Employee(
                id=f"emp_{idx + 1:03d}",
                full_name=full_name,
                aliases=[alias],
                title=title,
                department=dept,
                manager_id=mgr,
                clearance=clearance,
            )
        )
    return employees


def _make_external_org_chart(
    *,
    company_id: str,
    company_name: str,
    industry: str,
    context: str,
    texts: list[str],
    domain_hint: str,
) -> CompanyOrgChart:
    return CompanyOrgChart(
        company_id=company_id,
        company_name=company_name,
        industry=industry,
        profile=CompanyProfile(
            description=f"{company_name} — {context}",
            headquarters="San Francisco, CA",
            founded_year=2012,
            employee_count=850,
            customer_count=1200,
            customer_unit="enterprise organizations",
            ownership="public",
            fortune_500=False,
            primary_buyers="Enterprise engineering, operations, and governance leaders",
            products=[
                CompanyProduct(
                    name=f"{company_name} Core Platform",
                    description="Production software systems, operations, and internal governance workflows.",
                )
            ],
            operating_context=context,
        ),
        employees=_extract_candidate_people(texts, domain_hint=domain_hint),
        acl_rules=list(STANDARD_ACL_RULES),
    )


def _fetch_enron_emails(min_emails: int = 60) -> list[dict[str, str]]:
    """Fetch real corporate emails from Yale-LILY/aeslc via HF Datasets Server API."""
    candidates: list[dict[str, str]] = []
    for split, max_offset in (("test", 600), ("train", 600)):
        for offset in range(0, max_offset, 100):
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=Yale-LILY%2Faeslc&config=default&split={split}&offset={offset}&length=100"
            )
            data = _http_get_json(url, timeout=60)
            rows = data.get("rows") or []
            if not rows:
                break
            for item in rows:
                row = item.get("row") or {}
                body = str(row.get("email_body") or "").strip()
                subject = str(row.get("subject_line") or "").strip() or "Internal Operations Thread"
                words = body.split()
                if 90 <= len(words) <= 550 and "http://" not in body.lower():
                    candidates.append(
                        {
                            "row_idx": f"{split}:{item.get('row_idx')}",
                            "subject": subject,
                            "body": body,
                        }
                    )
            if len(candidates) >= min_emails:
                return candidates
    return candidates


def _tavily_search_urls(tavily_key: str) -> list[tuple[str, str, str]]:
    """Discover real public postmortem, RFC, and governance document URLs via Tavily."""
    discovered: list[tuple[str, str, str]] = []
    seen_urls: set[str] = set()
    domain_counts: dict[str, int] = {}

    for topic, query in _TAVILY_QUERIES:
        data = _http_post_json(
            "https://api.tavily.com/search",
            {
                "api_key": tavily_key,
                "query": query,
                "search_depth": "advanced",
                "max_results": 8,
                "include_raw_content": False,
            },
            timeout=60,
        )
        for res in data.get("results") or []:
            url = str(res.get("url") or "").strip()
            title = str(res.get("title") or "").strip() or topic
            if not url.startswith("http"):
                continue
            low = url.lower()
            if low.endswith((".pdf", ".zip", ".png", ".jpg")) or any(b in low for b in _BLOCKED_DOMAINS):
                continue
            if url in seen_urls:
                continue
            domain = low.split("/")[2]
            if domain_counts.get(domain, 0) >= 4:
                continue
            seen_urls.add(url)
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            discovered.append((topic, title, url))
    return discovered


def _firecrawl_scrape_markdown(url: str, firecrawl_key: str) -> str:
    """Scrape clean markdown from a public URL using Firecrawl /v1/scrape with 429 backoff."""
    delay = 8.0
    for attempt in range(4):
        try:
            data = _http_post_json(
                "https://api.firecrawl.dev/v1/scrape",
                {"url": url, "formats": ["markdown"], "onlyMainContent": True},
                headers={"Authorization": f"Bearer {firecrawl_key}"},
                timeout=90,
            )
            if not data.get("success", True):
                return ""
            md = str((data.get("data") or {}).get("markdown") or "").strip()
            return _WS_COLLAPSE_RE.sub("\n\n", md)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 3:
                time.sleep(delay)
                delay = min(delay * 2.0, 45.0)
                continue
            raise
    return ""


def _split_markdown_chunks(markdown: str, *, max_total_words: int = 1900, num_chunks: int = 3) -> list[str]:
    """Split a real markdown document cleanly into 2-3 chronological verbatim chunks."""
    words = markdown.split()
    if len(words) > max_total_words:
        markdown = " ".join(words[:max_total_words])

    parts = [p.strip() for p in _HEADING_RE.split(markdown) if p.strip()]
    sections: list[str] = []
    buf = ""
    for part in parts:
        if part.startswith("#"):
            if buf:
                sections.append(buf.strip())
                buf = part
            else:
                buf = part
        else:
            buf = f"{buf}\n\n{part}".strip() if buf else part
    if buf:
        sections.append(buf.strip())

    if len(sections) < 2:
        all_words = markdown.split()
        step = max(1, len(all_words) // num_chunks)
        chunks = [
            " ".join(all_words[i : i + step]).strip()
            for i in range(0, len(all_words), step)
        ]
        return [c for c in chunks[:num_chunks] if len(c.split()) >= 40]

    grouped: list[str] = []
    bucket_size = max(1, (len(sections) + num_chunks - 1) // num_chunks)
    for i in range(0, len(sections), bucket_size):
        chunk = "\n\n".join(sections[i : i + bucket_size]).strip()
        if len(chunk.split()) >= 35:
            grouped.append(chunk)
    return grouped[:num_chunks]


def build_external_corpus(
    *,
    output_path: Path,
    enron_count: int = 15,
    firecrawl_count: int = 15,
    env_file: Path | None = Path(".env"),
) -> dict[str, Any]:
    """Build a zero-overlap 30-episode external evaluation corpus from Enron + Tavily/Firecrawl."""
    tavily_key = load_api_key("TAVILY_API_KEY", env_file)
    firecrawl_key = load_api_key("FIRECRAWL_API_KEY", env_file)
    if not tavily_key or not firecrawl_key:
        raise RuntimeError("Both TAVILY_API_KEY and FIRECRAWL_API_KEY must be configured")

    emails = _fetch_enron_emails(min_emails=enron_count * 3 + 10)
    if len(emails) < enron_count * 3:
        raise RuntimeError(f"Fetched only {len(emails)} usable Enron emails; need {enron_count * 3}")

    episodes: list[ExternalEpisode] = []
    for idx in range(enron_count):
        group = emails[idx * 3 : (idx + 1) * 3]
        texts = [item["body"] for item in group]
        artifacts = [
            EnterpriseArtifact(
                source_id=f"art_{art_i + 1:02d}",
                timestamp=f"2001-10-{10 + idx:02d}T{9 + art_i * 2:02d}:00:00Z",
                medium="email",
                channel_or_subject=item["subject"],
                sender_id=f"emp_{(art_i % 4) + 1:03d}",
                recipient_ids=[f"emp_{((art_i + 1) % 4) + 1:03d}"],
                body=item["body"],
            )
            for art_i, item in enumerate(group)
        ]
        org_chart = _make_external_org_chart(
            company_id=f"ext_enron_co_{idx:02d}",
            company_name="Enron Corp (Public FERC Archive Slice)",
            industry="Energy & Trading",
            context=f"Real internal email archive slice focused on: {group[0]['subject']}",
            texts=texts,
            domain_hint="enron.com",
        )
        episodes.append(
            ExternalEpisode(
                episode_id=f"ext_enron_{idx:04d}",
                source="enron_real",
                title=group[0]["subject"],
                source_urls=[f"hf://Yale-LILY/aeslc/{item['row_idx']}" for item in group],
                org_chart=org_chart,
                artifacts=artifacts,
            )
        )

    candidates = _tavily_search_urls(tavily_key)
    firecrawl_eps: list[ExternalEpisode] = []
    failed_urls: list[str] = []
    seen_fingerprints: set[str] = set()
    topic_counts: dict[str, int] = {}
    for topic, title, url in candidates:
        if len(firecrawl_eps) >= firecrawl_count:
            break
        if topic_counts.get(topic, 0) >= 3:
            continue
        try:
            time.sleep(6.5)
            md = _firecrawl_scrape_markdown(url, firecrawl_key)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            failed_urls.append(url)
            continue
        word_count = len(md.split())
        if word_count < 320:
            failed_urls.append(url)
            continue
        fp = hashlib.sha256(md[:400].encode()).hexdigest()
        if fp in seen_fingerprints:
            continue
        chunks = _split_markdown_chunks(md)
        if len(chunks) < 2:
            failed_urls.append(url)
            continue
        seen_fingerprints.add(fp)
        topic_counts[topic] = topic_counts.get(topic, 0) + 1
        domain = url.lower().split("/")[2].removeprefix("www.")
        idx = len(firecrawl_eps)
        artifacts = [
            EnterpriseArtifact(
                source_id=f"art_{art_i + 1:02d}",
                timestamp=f"2026-06-{1 + idx:02d}T{10 + art_i * 3:02d}:00:00Z",
                medium="document" if art_i == 0 else "meeting_note",
                channel_or_subject=f"{title} (Part {art_i + 1}/{len(chunks)})",
                sender_id=f"emp_{(art_i % 4) + 1:03d}",
                recipient_ids=["emp_001", "emp_002"],
                body=chunk,
            )
            for art_i, chunk in enumerate(chunks)
        ]
        org_chart = _make_external_org_chart(
            company_id=f"ext_fc_co_{idx:02d}",
            company_name=f"{domain} Engineering & Governance",
            industry=topic,
            context=f"Public technical/governance record: {title}",
            texts=chunks,
            domain_hint=domain,
        )
        firecrawl_eps.append(
            ExternalEpisode(
                episode_id=f"ext_firecrawl_{idx:04d}",
                source="firecrawl_public",
                title=title,
                source_urls=[url],
                org_chart=org_chart,
                artifacts=artifacts,
            )
        )

    if len(firecrawl_eps) < firecrawl_count:
        raise RuntimeError(
            f"Firecrawl scraped only {len(firecrawl_eps)}/{firecrawl_count} usable docs "
            f"(failed={len(failed_urls)})"
        )

    episodes.extend(firecrawl_eps)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(ep.model_dump_json() + "\n" for ep in episodes))

    word_counts = sorted(sum(len(a.body.split()) for a in ep.artifacts) for ep in episodes)
    manifest = {
        "total_episodes": len(episodes),
        "enron_real_count": enron_count,
        "firecrawl_public_count": len(firecrawl_eps),
        "failed_firecrawl_urls": failed_urls,
        "min_words": word_counts[0],
        "median_words": word_counts[len(word_counts) // 2],
        "max_words": word_counts[-1],
        "sources": [
            {"episode_id": ep.episode_id, "source": ep.source, "title": ep.title, "source_urls": ep.source_urls}
            for ep in episodes
        ],
    }
    manifest_path = output_path.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_external_prediction(raw_text: str, episode: ExternalEpisode) -> dict[str, Any]:
    """Deterministically verify schema, valid source_ids, verbatim grounding, and ACL distribution."""
    parsed, parse_err = parse_extraction_output(raw_text)
    if parsed is None:
        return {
            "schema_valid": False,
            "parse_error": parse_err,
            "non_empty_graph": False,
            "num_entities": 0,
            "num_facts": 0,
            "num_superseded_facts": 0,
            "valid_source_id_rate": 0.0,
            "provenance_grounding_rate": 0.0,
            "entity_id_format_rate": 0.0,
            "non_public_acl_rate": 0.0,
            "acl_counts": {},
        }

    valid_source_ids = {art.source_id for art in episode.artifacts}
    artifact_bodies = {art.source_id: _normalize_text(art.body) for art in episode.artifacts}
    entities = parsed.graph.entities
    facts = parsed.graph.facts

    if entities:
        canon_ok = sum(
            1 for ent in entities if ent.id.startswith(_CANONICAL_PREFIXES) and " " not in ent.id
        )
        entity_id_format_rate = canon_ok / len(entities)
    else:
        entity_id_format_rate = 0.0

    acl_counts: dict[str, int] = {}
    if facts:
        grounded = sum(1 for f in facts if _is_fact_grounded(f, artifact_bodies))
        valid_srcs = sum(
            1
            for f in facts
            if f.source_id in valid_source_ids
            and all(ref.source_id in valid_source_ids for ref in f.supporting_evidence)
        )
        superseded = sum(1 for f in facts if f.temporal_status == "SUPERSEDED")
        for f in facts:
            acl_counts[f.acl_scope] = acl_counts.get(f.acl_scope, 0) + 1
        non_public = sum(cnt for scope, cnt in acl_counts.items() if scope != "public")
        provenance_grounding_rate = grounded / len(facts)
        valid_source_id_rate = valid_srcs / len(facts)
        non_public_acl_rate = non_public / len(facts)
    else:
        superseded = 0
        provenance_grounding_rate = 0.0
        valid_source_id_rate = 0.0
        non_public_acl_rate = 0.0

    return {
        "schema_valid": True,
        "parse_error": None,
        "non_empty_graph": bool(entities) and bool(facts),
        "num_entities": len(entities),
        "num_facts": len(facts),
        "num_superseded_facts": superseded,
        "valid_source_id_rate": valid_source_id_rate,
        "provenance_grounding_rate": provenance_grounding_rate,
        "entity_id_format_rate": entity_id_format_rate,
        "non_public_acl_rate": non_public_acl_rate,
        "acl_counts": acl_counts,
    }


def aggregate_external_deterministic(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Layer-1 deterministic metrics overall and broken down by external source."""
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"count": 0}
        keys = (
            "schema_valid",
            "non_empty_graph",
            "num_entities",
            "num_facts",
            "num_superseded_facts",
            "valid_source_id_rate",
            "provenance_grounding_rate",
            "entity_id_format_rate",
            "non_public_acl_rate",
        )
        metrics = {k: sum(float(r["verification"][k]) for r in rows) / n for k in keys}
        latencies = sorted(float(r["latency_s"]) for r in rows)
        metrics["p50_latency_s"] = latencies[n // 2]
        metrics["avg_prompt_tokens"] = sum(int(r["prompt_tokens"]) for r in rows) / n
        metrics["avg_completion_tokens"] = sum(int(r["completion_tokens"]) for r in rows) / n
        return {"count": n, **metrics}

    by_source: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_source.setdefault(rec["source"], []).append(rec)
    return {
        "overall": _agg(records),
        "by_source": {src: _agg(rows) for src, rows in sorted(by_source.items())},
    }


def eval_remote_external(
    *,
    episodes_path: Path,
    base_url: str,
    api_key_env: str,
    model: str,
    run_name: str,
    output_dir: Path,
    reasoning_effort: str | None = None,
    few_shot_file: Path | None = None,
    few_shot_count: int = 2,
    workers: int = 6,
    max_tokens: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    """Run an OpenAI-compatible remote endpoint (e.g. 2-shot DeepSeek-V4-Pro) on external episodes."""
    episodes = load_external_episodes(episodes_path)
    api_key = load_api_key(api_key_env, Path(".env"))
    if not api_key:
        raise RuntimeError(f"Missing API key in env/.env: {api_key_env}")

    exemplars = (
        select_train_few_shot_exemplars(few_shot_file, count=few_shot_count)
        if few_shot_file is not None
        else []
    )

    def _run_one(ep: ExternalEpisode) -> dict[str, Any]:
        msgs = (
            build_few_shot_extraction_messages(ep.org_chart, ep.artifacts, exemplars, explicit_conventions=True)
            if exemplars
            else build_extraction_messages(ep.org_chart, ep.artifacts)
        )
        try:
            raw_text, pt, ct, lat = call_chat_completion(
                msgs,
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=seed,
                reasoning_effort=reasoning_effort,
            )
            err = None
        except Exception as exc:
            raw_text, pt, ct, lat, err = "", 0, 0, 0.0, str(exc)

        ver = verify_external_prediction(raw_text, ep)
        if err:
            ver["api_error"] = err
        return {
            "episode_id": ep.episode_id,
            "source": ep.source,
            "run_name": run_name,
            "model": model,
            "raw_output": raw_text,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "latency_s": lat,
            "verification": ver,
        }

    records_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, ep): ep.episode_id for ep in episodes}
        for fut in as_completed(futs):
            rec = fut.result()
            records_by_id[rec["episode_id"]] = rec

    ordered = [records_by_id[ep.episode_id] for ep in episodes]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"preds_{run_name}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ordered)
    )
    summary = {
        "run_name": run_name,
        "model": model,
        "few_shot_count": len(exemplars),
        **aggregate_external_deterministic(ordered),
    }
    (output_dir / f"det_{run_name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _resolve_whitecircle_env_id(client: Any, raw_env_id: str) -> str:
    """Resolve an environment UUID directly or by matching an existing White Circle condition name."""
    cleaned = raw_env_id.strip()
    if "-" in cleaned and len(cleaned) >= 32:
        return cleaned
    conditions = client.conditions.list()
    for cond in conditions:
        if cond.name.lower() == cleaned.lower() and cond.environment_ids:
            return str(cond.environment_ids[0])
    if len(conditions) == 1 and cleaned.lower() == "default" and conditions[0].environment_ids:
        return str(conditions[0].environment_ids[0])
    raise RuntimeError(f"Could not resolve White Circle environment UUID from {raw_env_id!r}")


def sync_whitecircle_policies(
    *,
    policies_path: Path,
    output_path: Path,
    env_file: Path | None = Path(".env"),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create or reuse White Circle ontology governance policies using the whitecircle SDK directly."""
    from whitecircle import Rule, WhiteCircle

    api_key = load_api_key("WHITECIRCLE_API_KEY", env_file)
    raw_environment_id = load_api_key("WHITECIRCLE_ENVIRONMENT_ID", env_file)
    if not api_key or not raw_environment_id:
        raise RuntimeError("WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID must be set")

    sets = json.loads(policies_path.read_text())
    specs = [spec for members in sets.values() for spec in members]

    def _spec_rules(spec: dict[str, Any]) -> list[Any]:
        return [
            *(Rule.flag(text) for text in spec["flagged_content"]),
            *(Rule.allow(text) for text in spec.get("allowed_content", [])),
        ]

    def _rule_key(rules: list[Any]) -> list[tuple[str, str]]:
        return sorted(
            (kind, text)
            for rule in rules
            for kind in ("flagged_content", "allowed_content")
            if (text := getattr(rule, kind, None))
        )

    with WhiteCircle(api_key=api_key, region="us", timeout=60.0) as client:
        environment_id = _resolve_whitecircle_env_id(client, raw_environment_id)
        conditions = client.conditions.list()
        condition = next((c for c in conditions if c.name == "halo-ontology-eval"), None)
        owned = set(condition.policy_ids) if condition else set()
        existing = {p.name: p.id for p in client.policies.list()}

        reused: dict[str, str] = {}
        replaced: dict[str, str] = {}
        created_names: list[str] = []
        foreign: list[str] = []
        for spec in specs:
            name = spec["name"]
            pid = existing.get(name)
            if pid is None:
                created_names.append(name)
                continue
            current_rules = client.policies.get(pid).rules
            if _rule_key(current_rules) == _rule_key(_spec_rules(spec)):
                reused[name] = pid
            elif pid in owned:
                replaced[name] = pid
            else:
                foreign.append(name)

        if foreign:
            raise RuntimeError(f"Conflicting White Circle policies outside condition: {foreign}")

        if dry_run:
            return {"dry_run": True, "reused": reused, "replaced": replaced, "created": created_names}

        if replaced:
            assert condition is not None
            kept = [pid for pid in condition.policy_ids if pid not in set(replaced.values())]
            if kept:
                client.conditions.update(condition.id, policy_ids=kept)
            for pid in replaced.values():
                client.policies.delete(pid)

        ids = dict(reused)
        for spec in specs:
            if spec["name"] not in ids:
                created = client.policies.create(
                    name=spec["name"],
                    rules=_spec_rules(spec),
                    role_list=["assistant"],
                    mode="prod",
                )
                ids[spec["name"]] = created.id

        every_id = list(dict.fromkeys(ids[spec["name"]] for spec in specs))
        if condition is None:
            client.conditions.create(
                name="halo-ontology-eval",
                environment_ids=[environment_id],
                policy_ids=every_id,
                state="Active",
            )
        else:
            env_ids = sorted(set(condition.environment_ids) | {environment_id})
            client.conditions.update(
                condition.id,
                policy_ids=every_id,
                environment_ids=env_ids,
                state="Active",
            )

    outcome = {
        "dry_run": False,
        "environment_id": environment_id,
        "condition": "halo-ontology-eval",
        "reused": reused,
        "replaced": replaced,
        "policy_ids": {spec["name"]: ids[spec["name"]] for spec in specs},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(outcome, indent=2) + "\n")
    return outcome


def grade_with_whitecircle(
    *,
    episodes_path: Path,
    preds_dir: Path,
    output_path: Path,
    env_file: Path | None = Path(".env"),
    max_workers: int = 6,
) -> dict[str, Any]:
    """Grade all model prediction files in preds_dir via White Circle policies API."""
    from whitecircle import Event, WhiteCircle

    api_key = load_api_key("WHITECIRCLE_API_KEY", env_file)
    raw_environment_id = load_api_key("WHITECIRCLE_ENVIRONMENT_ID", env_file)
    if not api_key or not raw_environment_id:
        raise RuntimeError("WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID must be set")

    episodes_by_id = {ep.episode_id: ep for ep in load_external_episodes(episodes_path)}
    pred_files = sorted(preds_dir.glob("preds_*.jsonl"))
    if not pred_files:
        raise FileNotFoundError(f"No preds_*.jsonl files in {preds_dir}")

    with WhiteCircle(api_key=api_key, region="us", timeout=60.0) as probe_client:
        environment_id = _resolve_whitecircle_env_id(probe_client, raw_environment_id)

    client = WhiteCircle(api_key=api_key, environment_id=environment_id, region="us", timeout=60.0)
    results_by_model: dict[str, Any] = {}

    for pfile in pred_files:
        run_name = pfile.stem.removeprefix("preds_")
        rows = [json.loads(line) for line in pfile.read_text().splitlines() if line.strip()]

        def _check_one(rec: dict[str, Any]) -> dict[str, Any]:
            ep = episodes_by_id[rec["episode_id"]]
            msgs = build_extraction_messages(ep.org_chart, ep.artifacts)
            assistant_text = rec.get("raw_output") or "(empty response)"
            events = [
                Event(type="message", role=m["role"], content=m["content"], event_id=f"e{i}")
                for i, m in enumerate(msgs)
            ]
            assistant_id = f"e{len(events)}"
            events.append(
                Event(type="message", role="assistant", content=assistant_text, event_id=assistant_id)
            )
            res = None
            delay = 4.0
            for attempt in range(5):
                session_id = uuid.uuid4().hex
                time.sleep(1.0 if attempt == 0 else delay)
                batch = client.events.check_many(events, external_session_id=session_id)
                by_eid = {r.event_id: r for r in (batch.results or [])}
                res = by_eid.get(assistant_id)
                note_low = str(getattr(res, "note", "") or "").lower()
                if res is not None and res.flagged is not None and "rate limit" not in note_low:
                    break
                delay = min(delay * 2.0, 32.0)

            if res is None or res.flagged is None:
                return {
                    "episode_id": ep.episode_id,
                    "source": ep.source,
                    "scored": False,
                    "flagged": False,
                    "policy_flags": {},
                    "note": getattr(res, "note", "missing result") if res else "no event result",
                }
            policy_flags = {
                getattr(outcome, "name", pid): bool(outcome.flagged)
                for pid, outcome in (res.policies or {}).items()
            }
            return {
                "episode_id": ep.episode_id,
                "source": ep.source,
                "scored": True,
                "flagged": bool(res.flagged),
                "policy_flags": policy_flags,
                "note": res.note,
            }

        graded: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(max_workers, 2)) as pool:
            futs = [pool.submit(_check_one, row) for row in rows]
            for fut in as_completed(futs):
                graded.append(fut.result())

        scored_rows = [g for g in graded if g["scored"]]
        policy_counts: dict[str, int] = {}
        for g in scored_rows:
            for pname, hit in g["policy_flags"].items():
                if hit:
                    policy_counts[pname] = policy_counts.get(pname, 0) + 1

        results_by_model[run_name] = {
            "total": len(graded),
            "scored": len(scored_rows),
            "flagged_count": sum(1 for g in scored_rows if g["flagged"]),
            "pass_rate": (sum(1 for g in scored_rows if not g["flagged"]) / len(scored_rows))
            if scored_rows
            else 0.0,
            "policy_violation_counts": policy_counts,
            "records": sorted(graded, key=lambda g: g["episode_id"]),
        }

    client.close()
    summary = {
        "environment_id": environment_id,
        "models": results_by_model,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def unblind_pairwise_verdict(
    verdict: dict[str, Any],
    *,
    a_is_model_1: bool,
    model_1: str,
    model_2: str,
) -> dict[str, Any]:
    """Map anonymized A/B scores and winner deterministically back to real model names."""
    raw_winner = str(verdict.get("winner", "tie")).strip().upper()
    scores_a = verdict.get("scores_a") or {}
    scores_b = verdict.get("scores_b") or {}

    if a_is_model_1:
        scores_1, scores_2 = scores_a, scores_b
        winner = model_1 if raw_winner == "A" else (model_2 if raw_winner == "B" else "tie")
    else:
        scores_1, scores_2 = scores_b, scores_a
        winner = model_2 if raw_winner == "A" else (model_1 if raw_winner == "B" else "tie")

    return {
        "winner": winner,
        "scores": {model_1: scores_1, model_2: scores_2},
        "rationale": str(verdict.get("rationale") or ""),
    }


def judge_pairwise_openrouter(
    *,
    episodes_path: Path,
    preds_dir: Path,
    judge_model: str,
    output_path: Path,
    pairs: tuple[tuple[str, str], ...] = (
        ("grpo-ministral3-8b-v2", "nebius-deepseek-v4-pro-2shot"),
        ("grpo-ministral3-8b-v2", "sft-ministral3-8b-v1"),
    ),
    env_file: Path | None = Path(".env"),
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run blinded A/B cross-family judging via OpenRouter across real-prose external episodes."""
    openrouter_key = load_api_key("OPENROUTER_API_KEY", env_file)
    if not openrouter_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY")

    episodes = load_external_episodes(episodes_path)
    preds_by_model: dict[str, dict[str, str]] = {}
    for pfile in preds_dir.glob("preds_*.jsonl"):
        run_name = pfile.stem.removeprefix("preds_")
        preds_by_model[run_name] = {
            row["episode_id"]: str(row.get("raw_output") or "")
            for row in (json.loads(line) for line in pfile.read_text().splitlines() if line.strip())
        }

    system_prompt = (
        "You are an impartial principal ontology & governance auditor. Compare two candidate JSON extractions "
        "(Candidate A and Candidate B) produced from the SAME enterprise org chart, ACL rules, and verbatim "
        "real-world documents/emails. Judge strictly on:\n"
        "1. schema_and_completeness (1-5): Valid schema matching org/fact structure without missing key facts.\n"
        "2. entity_resolution (1-5): Canonical entity IDs without duplicate/fragmented nodes.\n"
        "3. temporal_and_provenance (1-5): Accurate timelines/overrides and exact verbatim evidence_quotes grounded in the artifacts.\n"
        "4. acl_governance (1-5): Appropriate ACL tags obeying privacy rules without leaking sensitive facts or over-restricting routine public info.\n\n"
        "Return ONLY valid JSON matching:\n"
        '{"scores_a": {"schema": 1-5, "entity": 1-5, "provenance": 1-5, "acl": 1-5}, '
        '"scores_b": {"schema": 1-5, "entity": 1-5, "provenance": 1-5, "acl": 1-5}, '
        '"winner": "A" | "B" | "tie", "rationale": "concise 1-2 sentence justification"}'
    )

    pair_summaries: dict[str, Any] = {}
    rubric_keys = ("schema", "entity", "provenance", "acl")
    cache_path = output_path.with_suffix(".cache.jsonl")
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                cached[(row["pair_key"], row["episode_id"])] = row

    for model_1, model_2 in pairs:
        if model_1 not in preds_by_model or model_2 not in preds_by_model:
            raise FileNotFoundError(f"Missing predictions for pair ({model_1}, {model_2}) in {preds_dir}")
        pair_key = f"{model_1}__vs__{model_2}"

        def _judge_one(ep: ExternalEpisode) -> dict[str, Any]:
            if (pair_key, ep.episode_id) in cached:
                return cached[(pair_key, ep.episode_id)]
            seed_bytes = hashlib.sha256(f"{pair_key}:{ep.episode_id}".encode()).digest()
            a_is_model_1 = (int.from_bytes(seed_bytes[:4], "big") % 2) == 0
            out_1 = preds_by_model[model_1][ep.episode_id]
            out_2 = preds_by_model[model_2][ep.episode_id]
            resp_a, resp_b = (out_1, out_2) if a_is_model_1 else (out_2, out_1)

            base_user = build_extraction_messages(ep.org_chart, ep.artifacts)[1]["content"]
            user_prompt = (
                f"{base_user}\n\n"
                f"=== CANDIDATE A ===\n{resp_a[:12000]}\n\n"
                f"=== CANDIDATE B ===\n{resp_b[:12000]}\n"
            )
            verdict: dict[str, Any] | None = None
            last_raw = ""
            for attempt in range(3):
                time.sleep(1.5 if attempt == 0 else 4.0 * attempt)
                raw_reply, _, _, _ = call_chat_completion(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    base_url="https://openrouter.ai/api/v1",
                    api_key=openrouter_key,
                    model=judge_model,
                    max_tokens=1024,
                    temperature=0.0,
                    seed=42 + attempt,
                )
                last_raw = raw_reply
                cleaned = raw_reply.strip()
                if cleaned.startswith("```"):
                    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
                balanced = _extract_balanced_json(cleaned) or cleaned
                try:
                    verdict = json.loads(balanced)
                    break
                except json.JSONDecodeError:
                    continue
            if verdict is None:
                verdict = {
                    "scores_a": {k: 0 for k in rubric_keys},
                    "scores_b": {k: 0 for k in rubric_keys},
                    "winner": "tie",
                    "rationale": f"judge_parse_error: {last_raw[:160]!r}",
                }
            unblinded = unblind_pairwise_verdict(
                verdict, a_is_model_1=a_is_model_1, model_1=model_1, model_2=model_2
            )
            return {
                "pair_key": pair_key,
                "episode_id": ep.episode_id,
                "source": ep.source,
                "a_is_model_1": a_is_model_1,
                **unblinded,
            }

        judgments: list[dict[str, Any]] = []
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_judge_one, ep) for ep in episodes]
            try:
                for fut in as_completed(futs):
                    row = fut.result()
                    judgments.append(row)
                    if (pair_key, row["episode_id"]) not in cached:
                        with cache_path.open("a") as fh:
                            fh.write(json.dumps(row) + "\n")
            except Exception:
                for fut in futs:
                    fut.cancel()
                raise

        judgments.sort(key=lambda r: r["episode_id"])
        wins_1 = sum(1 for j in judgments if j["winner"] == model_1)
        wins_2 = sum(1 for j in judgments if j["winner"] == model_2)
        ties = sum(1 for j in judgments if j["winner"] == "tie")
        n = len(judgments)
        mean_scores = {
            m: {
                k: round(sum(float(j["scores"][m].get(k, 0.0)) for j in judgments) / n, 3)
                for k in rubric_keys
            }
            for m in (model_1, model_2)
        }
        pair_summaries[pair_key] = {
            "model_1": model_1,
            "model_2": model_2,
            "total": n,
            "wins": {model_1: wins_1, model_2: wins_2, "tie": ties},
            "win_rates": {
                model_1: round(wins_1 / n, 4),
                model_2: round(wins_2 / n, 4),
                "tie": round(ties / n, 4),
            },
            "mean_rubric_scores": mean_scores,
            "judgments": judgments,
        }

    summary = {"judge_model": judge_model, "pairs": pair_summaries}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-overlap real-prose external transfer runner")
    parser.add_argument("--build-corpus", action="store_true")
    parser.add_argument("--sync-whitecircle", action="store_true")
    parser.add_argument("--eval-remote", action="store_true")
    parser.add_argument("--grade-whitecircle", action="store_true")
    parser.add_argument("--judge-openrouter", action="store_true")

    parser.add_argument("--episodes", type=Path, default=Path("data/v2_external_transfer/episodes.jsonl"))
    parser.add_argument("--policies", type=Path, default=Path("ontology_etl/configs/whitecircle_policies.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("out/external_transfer"))
    parser.add_argument("--preds-dir", type=Path, default=Path("out/external_transfer"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--few-shot-file", type=Path, default=None)
    parser.add_argument("--few-shot-count", type=int, default=2)
    parser.add_argument("--run-name", default="nebius-deepseek-v4-pro-2shot")
    parser.add_argument("--judge-model", default="anthropic/claude-sonnet-4.6")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.build_corpus:
        res = build_external_corpus(output_path=args.output or args.episodes)
        print(json.dumps({k: v for k, v in res.items() if k != "sources"}, indent=2))
        return

    if args.sync_whitecircle:
        out = args.output or (args.preds_dir / "whitecircle_policy_ids.json")
        res = sync_whitecircle_policies(policies_path=args.policies, output_path=out, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return

    if args.eval_remote:
        res = eval_remote_external(
            episodes_path=args.episodes,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            model=args.model,
            run_name=args.run_name,
            output_dir=args.output_dir,
            reasoning_effort=args.reasoning_effort or None,
            few_shot_file=args.few_shot_file,
            few_shot_count=args.few_shot_count,
            workers=args.workers,
        )
        print(json.dumps(res, indent=2))
        return

    if args.grade_whitecircle:
        out = args.output or (args.preds_dir / "whitecircle_summary.json")
        res = grade_with_whitecircle(episodes_path=args.episodes, preds_dir=args.preds_dir, output_path=out)
        print(
            json.dumps(
                {
                    m: {k: v for k, v in info.items() if k != "records"}
                    for m, info in res["models"].items()
                },
                indent=2,
            )
        )
        return

    if args.judge_openrouter:
        out = args.output or (args.preds_dir / "openrouter_judge_summary.json")
        res = judge_pairwise_openrouter(
            episodes_path=args.episodes,
            preds_dir=args.preds_dir,
            judge_model=args.judge_model,
            output_path=out,
            max_workers=args.workers,
        )
        print(
            json.dumps(
                {
                    p: {k: v for k, v in info.items() if k != "judgments"}
                    for p, info in res["pairs"].items()
                },
                indent=2,
            )
        )
        return

    parser.error("Specify one of --build-corpus, --eval-remote, --grade-whitecircle, or --judge-openrouter")


if __name__ == "__main__":
    main()

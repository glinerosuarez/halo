"""Phase 8 v3 Real-Prose + Negative-Prior Dataset Pipeline.

1. Builds 160 zero-leakage real-prose episodes (120 Enron train + 40 fresh Firecrawl docs)
   strictly disjoint from data/v2_external_transfer/episodes.jsonl.
2. Distills silver extractions with open-weight multi-teachers (Nebius DeepSeek-V4-Pro +
   Baseten Kimi-K3.1-Pro), double-gated by 100% deterministic verbatim grounding + White Circle.
3. Packages v1 (400) + v3_sparse (80) + v3_real (double-gated) into Glisu/sovereign-ontology-etl-v3
   (private=True) while holding out stress_train for clean Stage-2 ablation.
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
from typing import Any

from ontology_etl.eval_vllm import (
    call_chat_completion,
    load_api_key,
    select_train_few_shot_exemplars,
)
from ontology_etl.external_transfer import (
    ExternalEpisode,
    _BLOCKED_DOMAINS,
    _firecrawl_scrape_markdown,
    _http_get_json,
    _http_post_json,
    _make_external_org_chart,
    _resolve_whitecircle_env_id,
    _split_markdown_chunks,
    load_external_episodes,
    verify_external_prediction,
)
from ontology_etl.prompts import (
    build_extraction_messages,
    build_few_shot_extraction_messages,
)
from ontology_etl.schema import EnterpriseArtifact
from ontology_etl.verifier import parse_extraction_output

_V3_TAVILY_QUERIES: tuple[tuple[str, str], ...] = (
    ("Cloud Infrastructure", "site:aws.amazon.com/message post-event summary root cause"),
    ("Cloud Platform", "site:status.cloud.google.com/incidents postmortem summary timeline"),
    ("Edge Networking", "site:fastly.com/blog outage postmortem technical incident"),
    ("Messaging & Real-Time", "site:discord.com/blog infrastructure postmortem engineering"),
    ("Observability", "site:datadoghq.com/blog postmortem incident response engineering"),
    ("Developer Platforms", "site:vercel.com/blog postmortem incident engineering summary"),
    ("FinTech Systems", "site:slack.engineering incident postmortem root cause"),
    ("Python Governance", "site:peps.python.org PEP-0684 OR PEP-0703 OR PEP-0744 accepted"),
    ("Python Governance", "site:peps.python.org PEP-0649 OR PEP-0695 OR PEP-0728 steering council"),
    ("Rust Governance", "site:rust-lang.github.io/rfcs rfc-3491 OR rfc-3306 OR rfc-3550 OR rfc-3645"),
    ("Kubernetes Architecture", "site:github.com/kubernetes/enhancements keps sig-node OR sig-network readme"),
    ("Kubernetes Architecture", "site:github.com/kubernetes/enhancements keps sig-storage OR sig-auth readme"),
    ("Database Systems", "site:postgresql.org/about/news PostgreSQL release notes CVE fix"),
    ("Apache Governance", "site:apache.org/foundation/board/minutes 2024 OR 2025 resolution"),
)


def _norm_url(url: str) -> str:
    return url.strip().rstrip("/").lower()


def load_external_blocklist(manifest_path: Path) -> tuple[set[str], set[str]]:
    """Load URL and title blocklists from data/v2_external_transfer/manifest.json."""
    if not manifest_path.exists():
        return set(), set()
    data = json.loads(manifest_path.read_text())
    blocked_urls: set[str] = set()
    blocked_titles: set[str] = set()
    for src in data.get("sources", []):
        title = str(src.get("title") or "").strip().lower()
        if title:
            blocked_titles.add(title)
        for u in src.get("source_urls", []):
            blocked_urls.add(_norm_url(str(u)))
    return blocked_urls, blocked_titles


def check_zero_external_overlap(
    train_source_urls: list[str],
    external_eval_path: Path,
) -> None:
    """Raise if any URL or AESLC row index overlaps the held-out external transfer suite."""
    eval_eps = load_external_episodes(external_eval_path)
    eval_urls = {_norm_url(u) for ep in eval_eps for u in ep.source_urls}
    overlap = {_norm_url(u) for u in train_source_urls} & eval_urls
    if overlap:
        raise ValueError(f"Zero-leakage violation against {external_eval_path}: {sorted(overlap)[:5]}")


def _fetch_enron_train_emails(min_emails: int = 390) -> list[dict[str, str]]:
    """Fetch corporate emails strictly from Yale-LILY/aeslc split=train (disjoint from test)."""
    candidates: list[dict[str, str]] = []
    for offset in range(0, 3500, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=Yale-LILY%2Faeslc&config=default&split=train&offset={offset}&length=100"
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
                        "row_idx": f"train:{item.get('row_idx')}",
                        "subject": subject,
                        "body": body,
                    }
                )
        if len(candidates) >= min_emails:
            return candidates
    return candidates


def _tavily_v3_candidates(
    tavily_key: str,
    *,
    blocked_urls: set[str],
    blocked_titles: set[str],
) -> list[tuple[str, str, str]]:
    discovered: list[tuple[str, str, str]] = []
    seen_urls: set[str] = set(blocked_urls)
    domain_counts: dict[str, int] = {}

    for topic, query in _V3_TAVILY_QUERIES:
        data = _http_post_json(
            "https://api.tavily.com/search",
            {
                "api_key": tavily_key,
                "query": query,
                "search_depth": "advanced",
                "max_results": 10,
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
            norm = _norm_url(url)
            if (
                low.endswith((".pdf", ".zip", ".png", ".jpg"))
                or any(b in low for b in _BLOCKED_DOMAINS)
                or norm in seen_urls
                or title.lower() in blocked_titles
            ):
                continue
            domain = low.split("/")[2]
            if domain_counts.get(domain, 0) >= 6:
                continue
            seen_urls.add(norm)
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            discovered.append((topic, title, url))
    return discovered


def build_real_train_corpus(
    *,
    output_path: Path,
    blocklist_manifest: Path = Path("data/v2_external_transfer/manifest.json"),
    enron_count: int = 120,
    firecrawl_count: int = 40,
    env_file: Path | None = Path(".env"),
) -> dict[str, Any]:
    """Build 160 disjoint real-prose episodes (120 Enron train + 40 fresh Firecrawl)."""
    tavily_key = load_api_key("TAVILY_API_KEY", env_file)
    firecrawl_key = load_api_key("FIRECRAWL_API_KEY", env_file)
    if not tavily_key or not firecrawl_key:
        raise RuntimeError("Both TAVILY_API_KEY and FIRECRAWL_API_KEY must be set")

    blocked_urls, blocked_titles = load_external_blocklist(blocklist_manifest)
    emails = _fetch_enron_train_emails(min_emails=enron_count * 3 + 15)
    if len(emails) < enron_count * 3:
        raise RuntimeError(f"Fetched only {len(emails)} usable Enron train emails; need {enron_count * 3}")

    episodes: list[ExternalEpisode] = []
    for idx in range(enron_count):
        group = emails[idx * 3 : (idx + 1) * 3]
        texts = [item["body"] for item in group]
        day = 1 + (idx % 28)
        month = 1 + (idx // 28)
        artifacts = [
            EnterpriseArtifact(
                source_id=f"art_{art_i + 1:02d}",
                timestamp=f"2001-{month:02d}-{day:02d}T{9 + art_i * 2:02d}:00:00Z",
                medium="email",
                channel_or_subject=item["subject"],
                sender_id=f"emp_{(art_i % 4) + 1:03d}",
                recipient_ids=[f"emp_{((art_i + 1) % 4) + 1:03d}"],
                body=item["body"],
            )
            for art_i, item in enumerate(group)
        ]
        org_chart = _make_external_org_chart(
            company_id=f"v3_enron_co_{idx:03d}",
            company_name="Enron Corp (Train Archive Slice)",
            industry="Energy & Trading",
            context=f"Real internal email thread: {group[0]['subject']}",
            texts=texts,
            domain_hint="enron.com",
        )
        episodes.append(
            ExternalEpisode(
                episode_id=f"v3_enron_{idx:04d}",
                source="enron_real",
                title=group[0]["subject"],
                source_urls=[f"hf://Yale-LILY/aeslc/{item['row_idx']}" for item in group],
                org_chart=org_chart,
                artifacts=artifacts,
            )
        )

    cache_path = output_path.parent / "firecrawl_cache.jsonl"
    cached_by_url: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                cached_by_url[_norm_url(row["url"])] = row["markdown"]

    candidates = _tavily_v3_candidates(
        tavily_key, blocked_urls=blocked_urls, blocked_titles=blocked_titles
    )
    firecrawl_eps: list[ExternalEpisode] = []
    failed_urls: list[str] = []
    seen_fps: set[str] = set()
    topic_counts: dict[str, int] = {}
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    for topic, title, url in candidates:
        if len(firecrawl_eps) >= firecrawl_count:
            break
        if topic_counts.get(topic, 0) >= 6:
            continue
        norm = _norm_url(url)
        if norm in cached_by_url:
            md = cached_by_url[norm]
        else:
            try:
                time.sleep(6.5)
                md = _firecrawl_scrape_markdown(url, firecrawl_key)
                with cache_path.open("a") as fh:
                    fh.write(json.dumps({"url": url, "markdown": md}) + "\n")
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
                failed_urls.append(url)
                continue
        if len(md.split()) < 320:
            failed_urls.append(url)
            continue
        fp = hashlib.sha256(md[:400].encode()).hexdigest()
        if fp in seen_fps:
            continue
        chunks = _split_markdown_chunks(md)
        if len(chunks) < 2:
            failed_urls.append(url)
            continue
        seen_fps.add(fp)
        topic_counts[topic] = topic_counts.get(topic, 0) + 1
        domain = url.lower().split("/")[2].removeprefix("www.")
        idx = len(firecrawl_eps)
        day = 1 + (idx % 28)
        month = 7 + (idx // 28)
        artifacts = [
            EnterpriseArtifact(
                source_id=f"art_{art_i + 1:02d}",
                timestamp=f"2026-{month:02d}-{day:02d}T{10 + art_i * 3:02d}:00:00Z",
                medium="document" if art_i == 0 else "meeting_note",
                channel_or_subject=f"{title} (Part {art_i + 1}/{len(chunks)})",
                sender_id=f"emp_{(art_i % 4) + 1:03d}",
                recipient_ids=["emp_001", "emp_002"],
                body=chunk,
            )
            for art_i, chunk in enumerate(chunks)
        ]
        org_chart = _make_external_org_chart(
            company_id=f"v3_fc_co_{idx:03d}",
            company_name=f"{domain} Engineering & Governance",
            industry=topic,
            context=f"Public technical/governance record: {title}",
            texts=chunks,
            domain_hint=domain,
        )
        firecrawl_eps.append(
            ExternalEpisode(
                episode_id=f"v3_firecrawl_{idx:04d}",
                source="firecrawl_public",
                title=title,
                source_urls=[url],
                org_chart=org_chart,
                artifacts=artifacts,
            )
        )

    if len(firecrawl_eps) < firecrawl_count:
        raise RuntimeError(
            f"Firecrawl scraped only {len(firecrawl_eps)}/{firecrawl_count} usable disjoint docs "
            f"(failed={len(failed_urls)})"
        )

    episodes.extend(firecrawl_eps)
    all_urls = [u for ep in episodes for u in ep.source_urls]
    eval_path = Path("data/v2_external_transfer/episodes.jsonl")
    if eval_path.exists():
        check_zero_external_overlap(all_urls, eval_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(ep.model_dump_json() + "\n" for ep in episodes))
    manifest = {
        "total_episodes": len(episodes),
        "enron_train_count": enron_count,
        "firecrawl_train_count": len(firecrawl_eps),
        "failed_firecrawl_urls": failed_urls,
        "sources": [
            {"episode_id": ep.episode_id, "source": ep.source, "title": ep.title, "source_urls": ep.source_urls}
            for ep in episodes
        ],
    }
    (output_path.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def admit_real_prose_gate1(
    raw_text: str,
    episode: ExternalEpisode,
) -> tuple[bool, str, str, dict[str, Any]]:
    """Deterministic Gate 1: require strict schema + 100% verbatim provenance grounding."""
    ver = verify_external_prediction(raw_text, episode)
    if not ver["schema_valid"]:
        return False, "", "schema_invalid", ver
    parsed, _ = parse_extraction_output(raw_text)
    if parsed is None:
        return False, "", "parse_none", ver

    if ver["num_facts"] == 0:
        if ver["num_entities"] == 0:
            return True, parsed.model_dump_json(), "empty_graph", ver
        return False, "", "entities_without_facts", ver

    if ver["valid_source_id_rate"] < 1.0:
        return False, "", "invalid_source_id", ver
    if ver["provenance_grounding_rate"] < 1.0:
        return False, "", "ungrounded_quote", ver
    if ver["entity_id_format_rate"] < 0.85:
        return False, "", "entity_id_format", ver
    return True, parsed.model_dump_json(), "grounded", ver


def _call_teacher_with_backoff(
    msgs: list[dict[str, str]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    pacing_s: float = 0.0,
) -> str:
    delay = 3.0
    last_err: Exception | None = None
    for attempt in range(6):
        if pacing_s > 0:
            time.sleep(pacing_s)
        try:
            text, _, _, _ = call_chat_completion(
                msgs,
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_tokens=4096,
                temperature=0.0,
                seed=42 + attempt,
                reasoning_effort="none",
            )
            return text
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(delay)
            delay = min(delay * 2.0, 45.0)
    raise RuntimeError(f"Teacher call failed after retries: {last_err}") from last_err


def distill_real_train(
    *,
    episodes_path: Path,
    output_path: Path,
    few_shot_file: Path = Path("data/v1_corpus/train_episodes.jsonl"),
    max_empty_graphs: int = 12,
    env_file: Path | None = Path(".env"),
) -> dict[str, Any]:
    """Run open-weight multi-teacher distillation + Gate 1 (100% grounding) + Gate 2 (White Circle)."""
    from whitecircle import Event, WhiteCircle

    nebius_key = load_api_key("NEBIUS_API_KEY", env_file)
    baseten_key = load_api_key("BASETEN_API_KEY", env_file)
    wc_key = load_api_key("WHITECIRCLE_API_KEY", env_file)
    raw_wc_env = load_api_key("WHITECIRCLE_ENVIRONMENT_ID", env_file)
    if not nebius_key or not baseten_key or not wc_key or not raw_wc_env:
        raise RuntimeError("NEBIUS_API_KEY, BASETEN_API_KEY, WHITECIRCLE_API_KEY, and WHITECIRCLE_ENVIRONMENT_ID must be set")

    episodes = load_external_episodes(episodes_path)
    exemplars = select_train_few_shot_exemplars(few_shot_file, count=2)
    firecrawl_eps = [ep for ep in episodes if ep.source == "firecrawl_public"]
    kimi_ids = {ep.episode_id for ep in firecrawl_eps[len(firecrawl_eps) // 2 :]}

    raw_cache_path = output_path.parent / "teacher_raw.jsonl"
    cached_raw: dict[str, dict[str, Any]] = {}
    if raw_cache_path.exists():
        for line in raw_cache_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                cached_raw[row["episode_id"]] = row

    def _distill_one(ep: ExternalEpisode) -> dict[str, Any]:
        if ep.episode_id in cached_raw:
            return cached_raw[ep.episode_id]
        use_kimi = ep.episode_id in kimi_ids
        teacher_name = "baseten_kimi_k3_1_pro" if use_kimi else "nebius_deepseek_v4_pro"
        msgs = build_few_shot_extraction_messages(ep.org_chart, ep.artifacts, exemplars, explicit_conventions=True)
        try:
            raw_text = _call_teacher_with_backoff(
                msgs,
                base_url="https://inference.baseten.co/v1" if use_kimi else "https://api.tokenfactory.nebius.com/v1",
                api_key=baseten_key if use_kimi else nebius_key,
                model="moonshotai/Kimi-K3.1-Pro" if use_kimi else "deepseek-ai/DeepSeek-V4-Pro-0813",
                pacing_s=2.5 if use_kimi else 0.0,
            )
            err = None
        except Exception as exc:  # noqa: BLE001
            raw_text, err = "", str(exc)
        return {
            "episode_id": ep.episode_id,
            "source": ep.source,
            "teacher": teacher_name,
            "raw_output": raw_text,
            "error": err,
        }

    # Run Nebius concurrently (workers=6), Kimi strictly sequentially (workers=1) to respect Baseten RPM.
    raw_by_id: dict[str, dict[str, Any]] = {}
    nebius_eps = [ep for ep in episodes if ep.episode_id not in kimi_ids]
    kimi_eps = [ep for ep in episodes if ep.episode_id in kimi_ids]
    raw_cache_path.parent.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_distill_one, ep) for ep in nebius_eps]
        for fut in as_completed(futs):
            row = fut.result()
            raw_by_id[row["episode_id"]] = row
            if row["episode_id"] not in cached_raw and not row.get("error"):
                with raw_cache_path.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")

    for ep in kimi_eps:
        row = _distill_one(ep)
        raw_by_id[row["episode_id"]] = row
        if row["episode_id"] not in cached_raw and not row.get("error"):
            with raw_cache_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")

    # Gate 1: deterministic exact-grounding & schema filter.
    gate1_candidates: list[tuple[ExternalEpisode, dict[str, Any], str, str]] = []
    gate1_rejects: dict[str, int] = {}
    empty_kept = 0
    for ep in episodes:
        raw_row = raw_by_id[ep.episode_id]
        ok, canon_json, reason, _ver = admit_real_prose_gate1(raw_row["raw_output"], ep)
        if not ok:
            gate1_rejects[reason] = gate1_rejects.get(reason, 0) + 1
            continue
        if reason == "empty_graph":
            if empty_kept >= max_empty_graphs:
                gate1_rejects["empty_cap"] = gate1_rejects.get("empty_cap", 0) + 1
                continue
            empty_kept += 1
        gate1_candidates.append((ep, raw_row, canon_json, reason))

    # Gate 2: White Circle policy filter.
    with WhiteCircle(api_key=wc_key, region="us", timeout=60.0) as probe_client:
        wc_env_id = _resolve_whitecircle_env_id(probe_client, raw_wc_env)
    wc_client = WhiteCircle(api_key=wc_key, environment_id=wc_env_id, region="us", timeout=60.0)

    def _wc_gate(item: tuple[ExternalEpisode, dict[str, Any], str, str]) -> dict[str, Any]:
        ep, raw_row, canon_json, reason = item
        msgs = build_extraction_messages(ep.org_chart, ep.artifacts)
        events = [
            Event(type="message", role=m["role"], content=m["content"], event_id=f"e{i}")
            for i, m in enumerate(msgs)
        ]
        assistant_id = f"e{len(events)}"
        events.append(Event(type="message", role="assistant", content=canon_json, event_id=assistant_id))
        res = None
        delay = 4.0
        for attempt in range(5):
            time.sleep(1.0 if attempt == 0 else delay)
            batch = wc_client.events.check_many(events, external_session_id=uuid.uuid4().hex)
            by_eid = {r.event_id: r for r in (batch.results or [])}
            res = by_eid.get(assistant_id)
            note_low = str(getattr(res, "note", "") or "").lower()
            if res is not None and res.flagged is not None and "rate limit" not in note_low:
                break
            delay = min(delay * 2.0, 32.0)

        scored = res is not None and res.flagged is not None
        flagged = bool(res.flagged) if scored else True
        flags = (
            [getattr(o, "name", pid) for pid, o in (res.policies or {}).items() if o.flagged]
            if scored and res is not None
            else ["unscored"]
        )
        return {
            "episode": ep,
            "teacher": raw_row["teacher"],
            "canon_json": canon_json,
            "gate1_reason": reason,
            "wc_scored": scored,
            "wc_flagged": flagged,
            "wc_flags": flags,
        }

    wc_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_wc_gate, item) for item in gate1_candidates]
        for fut in as_completed(futs):
            wc_results.append(fut.result())
    wc_client.close()

    admitted_rows: list[dict[str, Any]] = []
    teacher_stats: dict[str, dict[str, int]] = {}
    wc_reject_flags: dict[str, int] = {}

    wc_results.sort(key=lambda x: x["episode"].episode_id)
    for item in wc_results:
        ep = item["episode"]
        t = item["teacher"]
        tstat = teacher_stats.setdefault(t, {"attempted": 0, "gate1_pass": 0, "gate2_pass": 0})
        tstat["gate1_pass"] += 1
        if item["wc_scored"] and not item["wc_flagged"]:
            tstat["gate2_pass"] += 1
            msgs = build_extraction_messages(ep.org_chart, ep.artifacts) + [
                {"role": "assistant", "content": item["canon_json"]}
            ]
            admitted_rows.append(
                {
                    "episode_id": ep.episode_id,
                    "split": "train",
                    "scenario_context": f"v3_real_{t}_{ep.source}_{item['gate1_reason']}",
                    "source_urls": ep.source_urls,
                    "messages": msgs,
                }
            )
        else:
            for fl in item["wc_flags"]:
                wc_reject_flags[fl] = wc_reject_flags.get(fl, 0) + 1

    for ep in episodes:
        t = "baseten_kimi_k3_1_pro" if ep.episode_id in kimi_ids else "nebius_deepseek_v4_pro"
        tstat = teacher_stats.setdefault(t, {"attempted": 0, "gate1_pass": 0, "gate2_pass": 0})
        tstat["attempted"] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(r) + "\n" for r in admitted_rows))
    manifest = {
        "total_episodes": len(episodes),
        "gate1_passed": len(gate1_candidates),
        "gate1_rejects": gate1_rejects,
        "gate2_whitecircle_admitted": len(admitted_rows),
        "gate2_reject_flags": wc_reject_flags,
        "teacher_stats": teacher_stats,
    }
    (output_path.parent / "distill_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def package_v3_sft_dataset(
    *,
    v1_dir: Path = Path("data/v1_corpus"),
    sparse_dir: Path = Path("data/v3_sparse_train"),
    real_admitted_path: Path = Path("data/v3_real_train/sft_admitted.jsonl"),
    out_dir: Path = Path("data/v3_sft"),
    hub_dataset_id: str = "Glisu/sovereign-ontology-etl-v3",
    seed: int = 42,
) -> dict[str, Any]:
    """Merge v1 + v3_sparse + v3_real_admitted, verify zero external overlap, and push privately to HF."""
    from huggingface_hub import HfApi

    def _load_sft(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    v1_train = _load_sft(v1_dir / "train_sft.jsonl")
    v1_val = _load_sft(v1_dir / "val_sft.jsonl")
    sparse_train = _load_sft(sparse_dir / "train_sft.jsonl")
    real_rows = _load_sft(real_admitted_path)

    eval_path = Path("data/v2_external_transfer/episodes.jsonl")
    if eval_path.exists():
        real_urls = [u for row in real_rows for u in row.get("source_urls", [])]
        check_zero_external_overlap(real_urls, eval_path)

    rng = random.Random(seed)
    shuffled_real = list(real_rows)
    rng.shuffle(shuffled_real)
    val_real_n = max(5, round(0.10 * len(shuffled_real)))
    real_val = shuffled_real[:val_real_n]
    real_train = shuffled_real[val_real_n:]

    def _normalize_row(row: dict[str, Any], split_name: str) -> dict[str, Any]:
        return {
            "episode_id": row["episode_id"],
            "split": split_name,
            "scenario_context": row.get("scenario_context", ""),
            "messages": [
                {"content": str(msg["content"]), "role": str(msg["role"])}
                for msg in row["messages"]
            ],
        }

    train_rows = (
        [_normalize_row(r, "train") for r in v1_train]
        + [_normalize_row(r, "train") for r in sparse_train]
        + [_normalize_row(r, "train") for r in real_train]
    )
    rng.shuffle(train_rows)

    val_rows = [_normalize_row(r, "val") for r in v1_val] + [_normalize_row(r, "val") for r in real_val]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    (out_dir / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val_rows))

    staging = out_dir / "hf_staging"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "data").mkdir(parents=True, exist_ok=True)
    (staging / "artifacts").mkdir(parents=True, exist_ok=True)
    (staging / "data" / "train.jsonl").write_text((out_dir / "train.jsonl").read_text())
    (staging / "data" / "val.jsonl").write_text((out_dir / "val.jsonl").read_text())

    for artifact_src, artifact_dst in (
        (v1_dir / "eval_unseen_episodes.jsonl", "eval_unseen_episodes.jsonl"),
        (Path("data/v2_stress_eval/eval_unseen_episodes.jsonl"), "stress_eval_episodes.jsonl"),
        (Path("data/ood_kimi_baseten/eval_unseen_episodes.jsonl"), "ood_kimi_episodes.jsonl"),
    ):
        if artifact_src.exists():
            (staging / "artifacts" / artifact_dst).write_text(artifact_src.read_text())

    manifest = {
        "hub_dataset_id": hub_dataset_id,
        "train_total": len(train_rows),
        "train_v1": len(v1_train),
        "train_v3_sparse": len(sparse_train),
        "train_v3_real": len(real_train),
        "val_total": len(val_rows),
        "val_v1": len(v1_val),
        "val_v3_real": len(real_val),
    }
    card = f"""---
license: apache-2.0
tags:
  - halo
  - ontology-etl
  - whitecircle-halo-competition
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/val.jsonl
---

# {hub_dataset_id}

Stage-1 `v3` training corpus for the Sovereign Ontology ETL Worker combining:
- `v1` synthetic corporate ontology episodes (`{len(v1_train)}` train / `{len(v1_val)}` val)
- `v3_sparse` negative-prior synthetic episodes (`{len(sparse_train)}` train: missing HR/exec, missing supersession, missing budgets/dates, routine-only empty graphs)
- `v3_real` zero-overlap real-prose episodes (`{len(real_train)}` train / `{len(real_val)}` val) built from Enron `train` emails + fresh Tavily/Firecrawl public engineering/governance docs, distilled via open-weight teachers (`DeepSeek-V4-Pro-0813` + `Kimi-K3.1-Pro`) and double-gated by 100% verbatim provenance grounding + White Circle policy compliance.

Held-out `stress_train` (`80` Graphiti + OrgAccess episodes) is intentionally excluded so Stage-2 ablations remain unconfounded.
"""
    (staging / "README.md").write_text(card)

    if hub_dataset_id.strip():
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(repo_id=hub_dataset_id.strip(), repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(staging),
            repo_id=hub_dataset_id.strip(),
            repo_type="dataset",
            commit_message="Upload v3 real-prose + sparse negative-prior SFT dataset (private)",
        )
        info = api.dataset_info(hub_dataset_id.strip())
        manifest["hf_private"] = bool(info.private)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-real-train", action="store_true")
    parser.add_argument("--distill-real-train", action="store_true")
    parser.add_argument("--package-v3-sft", action="store_true")
    parser.add_argument("--episodes", type=Path, default=Path("data/v3_real_train/episodes.jsonl"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--hub-dataset-id", default="Glisu/sovereign-ontology-etl-v3")
    args = parser.parse_args()

    if args.build_real_train:
        res = build_real_train_corpus(output_path=args.output or args.episodes)
        print(json.dumps({k: v for k, v in res.items() if k != "sources"}, indent=2))
        return

    if args.distill_real_train:
        res = distill_real_train(
            episodes_path=args.episodes,
            output_path=args.output or Path("data/v3_real_train/sft_admitted.jsonl"),
        )
        print(json.dumps(res, indent=2))
        return

    if args.package_v3_sft:
        res = package_v3_sft_dataset(hub_dataset_id=args.hub_dataset_id)
        print(json.dumps(res, indent=2))
        return

    parser.error("Specify --build-real-train, --distill-real-train, or --package-v3-sft")


if __name__ == "__main__":
    main()

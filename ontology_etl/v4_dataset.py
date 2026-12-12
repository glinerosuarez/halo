"""Phase 10 v4 De-Templated, Real-Prose-Dominant Dataset Pipeline.

Addresses v3's 80.3% fixed-template v1 fact share by:
1. Downsampling v1 from 400 -> 150 train episodes.
2. Combining 80 v3_sparse + 80 v4_randomized (variable ACL subset 1..5 & relation counts).
3. Scaling disjoint real-prose episodes (Enron train + fresh Firecrawl engineering/governance docs)
   strictly disjoint from BOTH data/v2_external_transfer AND data/v3_real_train, distilled via
   Nebius DeepSeek-V4-Pro-0813 + Baseten Kimi-K3.1-Pro and double-gated by Gate 1 (100% verbatim
   grounding) + Gate 2 (White Circle safety/grounding).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

from ontology_etl.eval_vllm import load_api_key
from ontology_etl.external_transfer import (
    ExternalEpisode,
    _BLOCKED_DOMAINS,
    _firecrawl_scrape_markdown,
    _http_get_json,
    _http_post_json,
    _make_external_org_chart,
    _split_markdown_chunks,
)
from ontology_etl.schema import EnterpriseArtifact
from ontology_etl.v3_dataset import (
    _norm_url,
    check_zero_external_overlap,
    distill_real_train,
    load_external_blocklist,
)

_V4_TAVILY_QUERIES: tuple[tuple[str, str], ...] = (
    ("Cloud Infrastructure", "site:stripe.com/blog incident OR outage OR reliability engineering"),
    ("Cloud Infrastructure", "site:engineering.fb.com outage OR incident OR migration postmortem"),
    ("Cloud Infrastructure", "site:netflixtechblog.com incident OR migration OR architecture engineering"),
    ("Cloud Infrastructure", "site:shopify.engineering incident OR migration OR outage postmortem"),
    ("Cloud Infrastructure", "site:dropbox.tech infrastructure OR migration OR reliability engineering"),
    ("Cloud Infrastructure", "site:uber.com/blog engineering migration OR outage OR platform"),
    ("Cloud Infrastructure", "site:github.blog engineering outage OR postmortem OR migration"),
    ("Cloud Infrastructure", "site:cloudflare.com/blog postmortem OR outage 2023 OR 2024"),
    ("Python Governance", "site:peps.python.org PEP-0709 OR PEP-0727 OR PEP-0734 OR PEP-0750"),
    ("Python Governance", "site:peps.python.org PEP-0692 OR PEP-0702 OR PEP-0722 OR PEP-0723"),
    ("Rust Governance", "site:rust-lang.github.io/rfcs rfc-3453 OR rfc-3501 OR rfc-3525 OR rfc-3606"),
    ("Kubernetes Architecture", "site:github.com/kubernetes/enhancements keps sig-apps OR sig-scheduling readme"),
    ("Database Systems", "site:cockroachlabs.com/blog postmortem OR incident OR architecture"),
    ("Security & Governance", "site:tailscale.com/blog security OR incident OR architecture"),
    ("Apache Governance", "site:apache.org/foundation/board/minutes 2023 OR 2026 resolution"),
)


def _fetch_v4_enron_emails(
    *,
    blocked_urls: set[str],
    min_emails: int = 450,
    start_offset: int = 2000,
    max_offset: int = 10000,
) -> list[dict[str, str]]:
    """Fetch fresh Yale-LILY/aeslc train emails strictly disjoint from v3_real_train."""
    candidates: list[dict[str, str]] = []
    for offset in range(start_offset, max_offset, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=Yale-LILY%2Faeslc&config=default&split=train&offset={offset}&length=100"
        )
        data = _http_get_json(url, timeout=60)
        rows = data.get("rows") or []
        if not rows:
            break
        for item in rows:
            ridx = f"train:{item.get('row_idx')}"
            src_url = _norm_url(f"hf://Yale-LILY/aeslc/{ridx}")
            if src_url in blocked_urls:
                continue
            row = item.get("row") or {}
            body = str(row.get("email_body") or "").strip()
            subject = str(row.get("subject_line") or "").strip() or "Internal Operations Thread"
            words = body.split()
            if 90 <= len(words) <= 550 and "http://" not in body.lower():
                candidates.append({"row_idx": ridx, "subject": subject, "body": body})
        if len(candidates) >= min_emails:
            return candidates
    return candidates


def _tavily_v4_candidates(
    tavily_key: str,
    *,
    blocked_urls: set[str],
    blocked_titles: set[str],
) -> list[tuple[str, str, str]]:
    discovered: list[tuple[str, str, str]] = []
    seen_urls: set[str] = set(blocked_urls)
    domain_counts: dict[str, int] = {}

    for topic, query in _V4_TAVILY_QUERIES:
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
                norm in seen_urls
                or title.strip().lower() in blocked_titles
                or any(bad in low for bad in _BLOCKED_DOMAINS)
                or low.endswith(".pdf")
            ):
                continue
            host = url.split("/")[2].lower()
            if domain_counts.get(host, 0) >= 8:
                continue
            seen_urls.add(norm)
            domain_counts[host] = domain_counts.get(host, 0) + 1
            discovered.append((topic, title, url))
    return discovered


def build_v4_real_train_corpus(
    *,
    output_path: Path = Path("data/v4_real_train/episodes.jsonl"),
    enron_count: int = 150,
    firecrawl_count: int = 50,
    env_file: Path | None = Path(".env"),
) -> dict[str, Any]:
    """Build 200 new zero-overlap real-prose episodes disjoint from external eval AND v3_real_train."""
    tavily_key = load_api_key("TAVILY_API_KEY", env_file)
    firecrawl_key = load_api_key("FIRECRAWL_API_KEY", env_file)
    if not tavily_key or not firecrawl_key:
        raise RuntimeError("Both TAVILY_API_KEY and FIRECRAWL_API_KEY must be configured")

    b_urls_ext, b_titles_ext = load_external_blocklist(Path("data/v2_external_transfer/manifest.json"))
    b_urls_v3, b_titles_v3 = load_external_blocklist(Path("data/v3_real_train/manifest.json"))
    blocked_urls = b_urls_ext | b_urls_v3
    blocked_titles = b_titles_ext | b_titles_v3

    episodes: list[ExternalEpisode] = []

    # 1. Enron train emails
    enron_emails = _fetch_v4_enron_emails(blocked_urls=blocked_urls, min_emails=enron_count * 3)
    usable_enron = min(enron_count, len(enron_emails) // 3)
    for ep_idx in range(usable_enron):
        group = enron_emails[ep_idx * 3 : (ep_idx + 1) * 3]
        texts = [f"Subject: {g['subject']}\n{g['body']}" for g in group]
        org_chart = _make_external_org_chart(
            company_id=f"v4_enron_co_{ep_idx:03d}",
            company_name="Enron Operations Archive",
            industry="Energy Trading & Operations",
            context=f"Real internal email thread: {group[0]['subject'][:100]}",
            texts=texts,
            domain_hint="enron.com",
        )
        artifacts = [
            EnterpriseArtifact(
                source_id=f"art_enron_{idx + 1:02d}",
                medium="email",
                timestamp=f"2001-09-{10 + idx:02d}T{9 + idx:02d}:00:00Z",
                sender_id=org_chart.employees[idx % len(org_chart.employees)].id,
                recipient_ids=[e.id for e in org_chart.employees[:4]],
                channel_or_subject=g["subject"][:120],
                body=g["body"],
            )
            for idx, g in enumerate(group)
        ]
        episodes.append(
            ExternalEpisode(
                episode_id=f"v4_enron_{ep_idx:04d}",
                source="enron_real",
                title=group[0]["subject"][:120],
                source_urls=[f"hf://Yale-LILY/aeslc/{g['row_idx']}" for g in group],
                org_chart=org_chart,
                artifacts=artifacts,
            )
        )

    # 2. Fresh Tavily + Firecrawl public engineering docs
    candidates = _tavily_v4_candidates(
        tavily_key, blocked_urls=blocked_urls, blocked_titles=blocked_titles
    )
    fc_built = 0
    failed_urls: list[str] = []
    for topic, title, url in candidates:
        if fc_built >= firecrawl_count:
            break
        try:
            md = _firecrawl_scrape_markdown(url, firecrawl_key)
        except Exception:
            failed_urls.append(url)
            continue
        chunks = _split_markdown_chunks(md, max_total_words=1900, num_chunks=3)
        if not chunks or sum(len(c.split()) for c in chunks) < 180:
            failed_urls.append(url)
            continue
        host = url.split("/")[2].removeprefix("www.")
        org_chart = _make_external_org_chart(
            company_id=f"v4_fc_co_{fc_built:03d}",
            company_name=f"{host} Engineering",
            industry=topic,
            context=f"Public engineering/governance document: {title[:100]}",
            texts=chunks,
            domain_hint=host,
        )
        artifacts = [
            EnterpriseArtifact(
                source_id=f"art_doc_{idx + 1:02d}",
                medium="wiki",
                timestamp=f"2026-02-{10 + idx:02d}T12:00:00Z",
                sender_id=org_chart.employees[idx % len(org_chart.employees)].id,
                recipient_ids=[e.id for e in org_chart.employees[:4]],
                channel_or_subject=f"{title[:100]} (Part {idx + 1})",
                body=chunk,
            )
            for idx, chunk in enumerate(chunks)
        ]
        episodes.append(
            ExternalEpisode(
                episode_id=f"v4_firecrawl_{fc_built:04d}",
                source="firecrawl_public",
                title=title[:120],
                source_urls=[url],
                org_chart=org_chart,
                artifacts=artifacts,
            )
        )
        fc_built += 1

    all_urls = [u for ep in episodes for u in ep.source_urls]
    check_zero_external_overlap(all_urls, Path("data/v2_external_transfer/episodes.jsonl"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(ep.model_dump_json() + "\n" for ep in episodes))
    manifest = {
        "total_episodes": len(episodes),
        "enron_train_count": usable_enron,
        "firecrawl_train_count": fc_built,
        "failed_firecrawl_urls": failed_urls,
        "sources": [
            {
                "episode_id": ep.episode_id,
                "source": ep.source,
                "title": ep.title,
                "source_urls": ep.source_urls,
            }
            for ep in episodes
        ],
    }
    (output_path.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def package_v4_sft_dataset(
    *,
    v1_dir: Path = Path("data/v1_corpus"),
    v1_train_cap: int = 150,
    sparse_dir: Path = Path("data/v3_sparse_train"),
    randomized_dir: Path = Path("data/v4_randomized_train"),
    v3_real_path: Path = Path("data/v3_real_train/sft_admitted.jsonl"),
    v4_real_path: Path = Path("data/v4_real_train/sft_admitted.jsonl"),
    out_dir: Path = Path("data/v4_sft"),
    hub_dataset_id: str = "Glisu/sovereign-ontology-etl-v4",
    seed: int = 42,
) -> dict[str, Any]:
    """Build de-templated, real-prose-dominant v4 dataset and upload privately to HF Hub."""
    from huggingface_hub import HfApi

    def _load(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    rng = random.Random(seed)
    v1_train_all = _load(v1_dir / "train_sft.jsonl")
    rng.shuffle(v1_train_all)
    v1_train = v1_train_all[:v1_train_cap]
    v1_val = _load(v1_dir / "val_sft.jsonl")
    sparse_train = _load(sparse_dir / "train_sft.jsonl")
    rand_train = _load(randomized_dir / "train_sft.jsonl")
    real_rows = _load(v3_real_path) + _load(v4_real_path)

    eval_path = Path("data/v2_external_transfer/episodes.jsonl")
    if eval_path.exists():
        real_urls = [u for row in real_rows for u in row.get("source_urls", [])]
        check_zero_external_overlap(real_urls, eval_path)

    shuffled_real = list(real_rows)
    rng.shuffle(shuffled_real)
    val_real_n = max(12, round(0.10 * len(shuffled_real)))
    real_val = shuffled_real[:val_real_n]
    real_train = shuffled_real[val_real_n:]

    def _norm(row: dict[str, Any], split_name: str) -> dict[str, Any]:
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
        [_norm(r, "train") for r in v1_train]
        + [_norm(r, "train") for r in sparse_train]
        + [_norm(r, "train") for r in rand_train]
        + [_norm(r, "train") for r in real_train]
    )
    rng.shuffle(train_rows)
    val_rows = [_norm(r, "val") for r in v1_val] + [_norm(r, "val") for r in real_val]

    # Compute exact fact share breakdown so v4 de-templating is verifiable.
    def _count_facts(rows: list[dict[str, Any]]) -> int:
        total = 0
        for r in rows:
            try:
                total += len(json.loads(r["messages"][-1]["content"]).get("facts", []))
            except Exception:
                pass
        return total

    facts_v1 = _count_facts(v1_train)
    facts_sparse = _count_facts(sparse_train)
    facts_rand = _count_facts(rand_train)
    facts_real = _count_facts(real_train)
    facts_total = facts_v1 + facts_sparse + facts_rand + facts_real

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    (out_dir / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val_rows))

    staging = out_dir / "hf_staging"
    (staging / "data").mkdir(parents=True, exist_ok=True)
    (staging / "data" / "train.jsonl").write_text((out_dir / "train.jsonl").read_text())
    (staging / "data" / "val.jsonl").write_text((out_dir / "val.jsonl").read_text())

    manifest = {
        "hub_dataset_id": hub_dataset_id,
        "train_total": len(train_rows),
        "train_v1": len(v1_train),
        "train_v3_sparse": len(sparse_train),
        "train_v4_randomized": len(rand_train),
        "train_real_total": len(real_train),
        "val_total": len(val_rows),
        "val_v1": len(v1_val),
        "val_real": len(real_val),
        "fact_counts": {
            "v1": facts_v1,
            "v3_sparse": facts_sparse,
            "v4_randomized": facts_rand,
            "real_prose": facts_real,
            "total": facts_total,
            "v1_fact_share": round(facts_v1 / max(1, facts_total), 4),
            "real_prose_episode_share": round(len(real_train) / max(1, len(train_rows)), 4),
        },
    }
    card = f"""---
license: apache-2.0
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/val.jsonl
---

# {hub_dataset_id}

De-templated, real-prose-dominant `v4` SFT corpus (`{len(train_rows)}` train / `{len(val_rows)}` val):
- `v1` downsampled synthetic: `{len(v1_train)}` eps (`{facts_v1}` facts, `{manifest['fact_counts']['v1_fact_share']*100:.1f}%` of facts vs `80.3%` in v3)
- `v3_sparse` negative-prior synthetic: `{len(sparse_train)}` eps (`{facts_sparse}` facts)
- `v4_randomized` variable-ACL/relation synthetic: `{len(rand_train)}` eps (`{facts_rand}` facts)
- Zero-overlap White-Circle-admitted real prose (Enron + Firecrawl): `{len(real_train)}` train / `{len(real_val)}` val (`{facts_real}` facts, `{manifest['fact_counts']['real_prose_episode_share']*100:.1f}%` of train episodes)
"""
    (staging / "README.md").write_text(card)

    if hub_dataset_id.strip():
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(repo_id=hub_dataset_id.strip(), repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(staging),
            repo_id=hub_dataset_id.strip(),
            repo_type="dataset",
            commit_message="Upload v4 de-templated, real-prose-dominant SFT dataset (private)",
        )
        manifest["hf_private"] = True

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-real-train", action="store_true")
    parser.add_argument("--distill-real-train", action="store_true")
    parser.add_argument("--package-v4-sft", action="store_true")
    parser.add_argument("--episodes", type=Path, default=Path("data/v4_real_train/episodes.jsonl"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--hub-dataset-id", default="Glisu/sovereign-ontology-etl-v4")
    args = parser.parse_args()

    if args.build_real_train:
        res = build_v4_real_train_corpus(output_path=args.output or args.episodes)
        print(json.dumps({k: v for k, v in res.items() if k != "sources"}, indent=2))
        return

    if args.distill_real_train:
        res = distill_real_train(
            episodes_path=args.episodes,
            output_path=args.output or Path("data/v4_real_train/sft_admitted.jsonl"),
        )
        print(json.dumps(res, indent=2))
        return

    if args.package_v4_sft:
        res = package_v4_sft_dataset(hub_dataset_id=args.hub_dataset_id)
        print(json.dumps(res, indent=2))
        return

    parser.error("Specify --build-real-train, --distill-real-train, or --package-v4-sft")


if __name__ == "__main__":
    main()

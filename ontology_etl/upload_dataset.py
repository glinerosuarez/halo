"""Upload the verified v1 corpus to a private Hugging Face dataset repository.

Example:
  python -m ontology_etl.upload_dataset --corpus-dir data/v1_corpus --dry-run
  python -m ontology_etl.upload_dataset --corpus-dir data/v1_corpus
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


def build_dataset_card(repo_id: str, manifest: dict | None = None) -> str:
    """Build a Hugging Face dataset card with explicit train/validation data_files config."""
    splits_section = ""
    if manifest and isinstance(manifest.get("splits"), dict):
        rows = []
        for split_name, info in manifest["splits"].items():
            toks = info.get("approx_token_length", {})
            rows.append(
                f"| `{split_name}` | {info.get('count', 0)} | "
                f"{info.get('raw_acceptance_rate', 0.0):.1%} | "
                f"{toks.get('p50', 0)} / {toks.get('max', 0)} |"
            )
        if rows:
            splits_section = (
                "\n## Corpus Summary\n\n"
                "| Split | Episodes | Raw Acceptance Rate | Approx Tokens (p50 / max) |\n"
                "| --- | ---: | ---: | ---: |\n"
                + "\n".join(rows)
                + "\n"
            )

    renderer_model = (manifest or {}).get("model", "deepseek-ai/DeepSeek-V4-Pro-0813")
    return (
        "---\n"
        "license: apache-2.0\n"
        "task_categories:\n"
        "  - text-generation\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: train\n"
        "        path: data/train-*\n"
        "      - split: validation\n"
        "        path: data/validation-*\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        "Synthetic enterprise communication dataset created for the **White Circle Halo Competition** "
        "(`ft-mistral` track: Sovereign Ontology ETL Worker).\n\n"
        f"- **Renderer:** `{renderer_model}` via Nebius Token Factory\n"
        "- **Splits:** Strictly disjoint industries, company names, employee names, projects, clients, "
        "systems, and scenario families between `train`/`validation` and `eval_unseen`.\n"
        "- **Admission Gates:** Exact-quote preservation (`count == 1`), long-form length floors, and "
        "deterministic verifier score `composite_reward == 1.0`.\n"
        f"{splits_section}"
    )


def _normalize_sft_jsonl(src_path: Path, dst_path: Path) -> None:
    """Write SFT JSONL with message keys ordered ('content', 'role') to match HuggingFaceH4/ultrachat_200k."""
    lines_out: list[str] = []
    for raw in src_path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        row["messages"] = [
            {"content": str(msg["content"]), "role": str(msg["role"])}
            for msg in row.get("messages", [])
        ]
        lines_out.append(json.dumps(row))
    dst_path.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))


def stage_dataset_folder(corpus_dir: Path, staging_dir: Path, *, repo_id: str) -> list[str]:
    """Stage dataset splits, artifacts, and README.md into a clean temporary directory."""
    required = [
        corpus_dir / "train_sft.jsonl",
        corpus_dir / "val_sft.jsonl",
        corpus_dir / "eval_unseen_episodes.jsonl",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required corpus files: {missing}")

    data_dir = staging_dir / "data"
    artifacts_dir = staging_dir / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    _normalize_sft_jsonl(corpus_dir / "train_sft.jsonl", data_dir / "train-00000-of-00001.jsonl")
    _normalize_sft_jsonl(corpus_dir / "val_sft.jsonl", data_dir / "validation-00000-of-00001.jsonl")

    for name in (
        "train_episodes.jsonl",
        "val_episodes.jsonl",
        "eval_unseen_episodes.jsonl",
        "manifest.json",
    ):
        src = corpus_dir / name
        if src.exists():
            shutil.copy2(src, artifacts_dir / name)

    manifest_path = corpus_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    (staging_dir / "README.md").write_text(build_dataset_card(repo_id, manifest))

    return sorted(
        str(p.relative_to(staging_dir)) for p in staging_dir.rglob("*") if p.is_file()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/v1_corpus"))
    parser.add_argument("--repo-id", default="")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create/update as a public repo (default is private while working).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    repo_id = args.repo_id.strip()
    if not repo_id:
        if args.dry_run:
            repo_id = "<hf-user>/sovereign-ontology-etl-v1"
        else:
            user = api.whoami()["name"]
            repo_id = f"{user}/sovereign-ontology-etl-v1"

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        staged_files = stage_dataset_folder(args.corpus_dir, staging, repo_id=repo_id)
        if args.dry_run:
            sys.stdout.write(f"Dry run for repo_id={repo_id} (private={not args.public})\n")
            sys.stdout.write("Staged files:\n" + "\n".join(f"  - {f}" for f in staged_files) + "\n\n")
            sys.stdout.write((staging / "README.md").read_text())
            return

        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=not args.public,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(staging),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload Sovereign Ontology ETL v1 corpus",
        )
        sys.stdout.write(f"Uploaded {len(staged_files)} files to https://huggingface.co/datasets/{repo_id}\n")


if __name__ == "__main__":
    main()

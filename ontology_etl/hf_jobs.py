"""Hugging Face Jobs runner & worker for Halo 30B merges, H200 evals, and L40S FP8 benchmarks.

Uses Halo's official ECR Public images (`hopper-1.3.0` for CPU merges, `vllm-0.32.0-1.3.0`
for H200/L40S vLLM serving) mounted with private HF Storage Bucket `Glisu/halo-runs` at `/mnt/halo`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

MUSE_GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MUSE_GLIMMER_CHAT_TEMPLATE = "/mnt/halo/code/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"


def _query_nvidia_smi() -> str:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


@contextmanager
def _running_vllm_server(
    model_source: str,
    served_model: str,
    log_path: Path,
    *,
    model_family: str = "ministral3",
    lora_path: str = "",
    quantization: str = "",
    max_model_len: int = 12288,
    startup_timeout_s: float = 1200.0,
) -> Iterator[None]:
    base_served = f"{served_model}__base" if lora_path.strip() else served_model
    cmd = [
        "vllm",
        "serve",
        model_source,
        "--served-model-name",
        base_served,
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--max-model-len",
        str(int(max_model_len)),
        "--enable-prefix-caching",
    ]
    if quantization.strip().lower() == "fp8":
        cmd.extend(["--quantization", "fp8", "--gpu-memory-utilization", "0.90"])
    if model_family.strip().lower() == "muse_glimmer":
        cmd.extend(
            [
                "--chat-template",
                MUSE_GLIMMER_CHAT_TEMPLATE,
                "--reasoning-parser",
                "muse_glimmer",
            ]
        )
    if lora_path.strip():
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "64",
                "--lora-modules",
                f"{served_model}={lora_path.strip()}",
            ]
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w")
    print(f"[hf_jobs] Launching vLLM: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
    try:
        ready = False
        deadline = time.monotonic() + startup_timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_handle.flush()
                tail = log_path.read_text()[-4000:]
                raise RuntimeError(f"vllm serve exited early ({proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(3.0)
        if not ready:
            log_handle.flush()
            tail = log_path.read_text()[-4000:]
            raise TimeoutError(f"Timed out waiting for vllm serve:\n{tail}")
        print(f"[hf_jobs] vLLM ready! GPU: {_query_nvidia_smi()}", flush=True)
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_handle.close()


def _worker_merge_30b(adapter_dir: str, merged_dir: str, hub_model_id: str) -> None:
    adapter_path = Path(adapter_dir)
    out_path = Path(merged_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_path = str(json.loads((adapter_path / "adapter_config.json").read_text()).get("base_model_name_or_path", ""))

    os.chdir("/workspace")
    cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(adapter_path),
        "--output_dir",
        str(out_path),
        "--dtype",
        "bfloat16",
        "--streaming",
    ]
    if not base_path.startswith("/"):
        cmd.extend(["--base_revision", MUSE_GLIMMER_REVISION])
    print(f"[hf_jobs] Running streaming merge: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[hf_jobs] Merge complete -> {out_path}", flush=True)

    if hub_model_id.strip():
        _worker_upload_dir(str(out_path), hub_model_id.strip())


def _worker_upload_dir(source_dir: str, hub_model_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    repo_id = hub_model_id.strip()
    print(f"[hf_jobs] Creating/uploading private repo {repo_id} from {source_dir}...", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=source_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload merged {Path(source_dir).name} checkpoint (private)",
    )
    print(f"[hf_jobs] Uploaded {repo_id} successfully.", flush=True)


def _run_etl_eval(
    *,
    episodes_path: Path,
    run_name: str,
    served_model: str,
    model_source: str,
    lora_path: str,
    model_family: str,
    quantization: str,
    seeds: list[int],
    workers: int = 8,
    max_tokens: int = 4096,
    limit: int | None = None,
) -> dict[str, Any]:
    from ontology_etl.eval_vllm import aggregate_across_seeds, evaluate_seed, load_episodes

    episodes = load_episodes(episodes_path, limit=limit)
    gpu_after_load = _query_nvidia_smi()
    out_dir = Path(f"/mnt/halo/evals/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_summaries: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        print(f"[hf_jobs] Running {run_name} seed={seed} (n={len(episodes)})...", flush=True)
        records, seed_summary = evaluate_seed(
            episodes,
            base_url="http://127.0.0.1:8000/v1",
            api_key="",
            model=served_model,
            seed=seed,
            workers=workers,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        seed_summaries[seed] = seed_summary
        (out_dir / f"predictions_seed_{seed}.jsonl").write_text(
            "".join(json.dumps(rec) + "\n" for rec in records)
        )

    gpu_after_eval = _query_nvidia_smi()
    summary: dict[str, Any] = {
        "run_name": run_name,
        "model_family": model_family,
        "model": served_model,
        "model_source": model_source,
        "lora_path": lora_path,
        "quantization": quantization or "auto",
        "num_episodes": len(episodes),
        "seeds": seeds,
        "gpu_after_load": gpu_after_load,
        "gpu_after_eval": gpu_after_eval,
        "per_seed": {str(k): v for k, v in seed_summaries.items()},
        "aggregate": aggregate_across_seeds(seed_summaries),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[hf_jobs] Saved {out_dir / 'summary.json'}", flush=True)
    return summary


def _worker_eval_30b_suite(model_path: str, lora_path: str, run_prefix: str) -> None:
    from ontology_etl.eval_general import evaluate_general_suite, load_gsm8k_eval, load_mmlu_pro_eval
    from ontology_etl.external_transfer import generate_external_predictions, load_external_episodes

    served_model = run_prefix
    with _running_vllm_server(
        model_path,
        served_model,
        Path(f"/tmp/vllm_{run_prefix}.log"),
        model_family="muse_glimmer",
        lora_path=lora_path,
    ):
        # 1. stress_eval (40 x 3)
        _run_etl_eval(
            episodes_path=Path("/mnt/halo/eval_data/stress_eval_episodes.jsonl"),
            run_name=f"{run_prefix}-stress",
            served_model=served_model,
            model_source=model_path,
            lora_path=lora_path,
            model_family="muse_glimmer",
            quantization="",
            seeds=[42, 43, 44],
        )

        # 2. external (30 real-prose episodes, seed 42)
        ext_name = f"{run_prefix}-external"
        print(f"[hf_jobs] Running {ext_name}...", flush=True)
        ext_eps = load_external_episodes(Path("/mnt/halo/eval_data/external_episodes.jsonl"))
        records, det_summary = generate_external_predictions(
            ext_eps,
            base_url="http://127.0.0.1:8000/v1",
            api_key="",
            model=served_model,
            workers=8,
            max_tokens=4096,
            temperature=0.0,
            seed=42,
        )
        det_summary = {
            "run_name": ext_name,
            "model_family": "muse_glimmer",
            "model": served_model,
            "model_source": model_path,
            "lora_path": lora_path,
            "gpu_after_eval": _query_nvidia_smi(),
            **det_summary,
        }
        ext_out = Path(f"/mnt/halo/evals/{ext_name}")
        ext_out.mkdir(parents=True, exist_ok=True)
        (ext_out / f"preds_{ext_name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (ext_out / f"det_{ext_name}.json").write_text(json.dumps(det_summary, indent=2) + "\n")
        print(f"[hf_jobs] Saved {ext_out}", flush=True)

        # 3. eval_unseen (100 x 3)
        _run_etl_eval(
            episodes_path=Path("/mnt/halo/eval_data/eval_unseen_episodes.jsonl"),
            run_name=f"{run_prefix}-unseen",
            served_model=served_model,
            model_source=model_path,
            lora_path=lora_path,
            model_family="muse_glimmer",
            quantization="",
            seeds=[42, 43, 44],
        )

        # 4. general retention (GSM8K=100, MMLU-Pro=140, seed 42)
        gen_name = f"{run_prefix}-general"
        print(f"[hf_jobs] Running {gen_name}...", flush=True)
        gsm_rows = load_gsm8k_eval(limit=100)
        mmlu_rows = load_mmlu_pro_eval(per_category=10)
        gen_summary, gsm_recs, mmlu_recs = evaluate_general_suite(
            base_url="http://127.0.0.1:8000/v1",
            api_key="",
            model=served_model,
            gsm8k_rows=gsm_rows,
            mmlu_pro_rows=mmlu_rows,
            workers=16,
            max_tokens=2048,
            temperature=0.0,
            seed=42,
        )
        gen_summary.update(
            {
                "run_name": gen_name,
                "model_family": "muse_glimmer",
                "model_source": model_path,
                "lora_path": lora_path,
                "gpu_after_eval": _query_nvidia_smi(),
            }
        )
        gen_out = Path(f"/mnt/halo/evals/{gen_name}")
        gen_out.mkdir(parents=True, exist_ok=True)
        (gen_out / "summary.json").write_text(json.dumps(gen_summary, indent=2) + "\n")
        (gen_out / "predictions_gsm8k.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gsm_recs))
        (gen_out / "predictions_mmlu_pro.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mmlu_recs))
        print(f"[hf_jobs] Saved {gen_out / 'summary.json'}", flush=True)


def _worker_bench_l40s_fp8(model_source: str, limit: int = 50) -> None:
    episodes_path = Path("/mnt/halo/eval_data/eval_unseen_episodes.jsonl")
    for label, quant in [("l40s-bf16-8b", ""), ("l40s-fp8-8b", "fp8")]:
        with _running_vllm_server(
            model_source,
            "grpo-ministral3-8b-v3",
            Path(f"/tmp/vllm_{label}.log"),
            model_family="ministral3",
            quantization=quant,
        ):
            _run_etl_eval(
                episodes_path=episodes_path,
                run_name=label,
                served_model="grpo-ministral3-8b-v3",
                model_source=model_source,
                lora_path="",
                model_family="ministral3",
                quantization=quant,
                seeds=[42],
                workers=8,
                max_tokens=4096,
                limit=limit,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="HF Jobs worker for Halo Ontology ETL")
    parser.add_argument(
        "--worker",
        required=True,
        choices=["merge_30b", "upload_dir", "eval_30b_suite", "bench_l40s_fp8"],
    )
    parser.add_argument("--adapter-dir", default="")
    parser.add_argument("--merged-dir", default="")
    parser.add_argument("--source-dir", default="")
    parser.add_argument("--hub-model-id", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--run-prefix", default="stress-sft-muse-glimmer-30b-v3")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    if args.worker == "merge_30b":
        _worker_merge_30b(args.adapter_dir, args.merged_dir, args.hub_model_id)
    elif args.worker == "upload_dir":
        _worker_upload_dir(args.source_dir, args.hub_model_id)
    elif args.worker == "eval_30b_suite":
        _worker_eval_30b_suite(args.model_path, args.lora_path, args.run_prefix)
    elif args.worker == "bench_l40s_fp8":
        _worker_bench_l40s_fp8(args.model_path, limit=args.limit)


if __name__ == "__main__":
    main()

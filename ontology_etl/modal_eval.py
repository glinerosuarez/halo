"""Modal vLLM evaluation and inference throughput benchmark runner for Ontology ETL.

Examples:
  # Base Ministral-3-8B baseline on 100 unseen-company episodes:
  modal run ontology_etl/modal_eval.py \
    --run-name base-ministral3-8b \
    --episodes data/v1_corpus/eval_unseen_episodes.jsonl

  # Fine-tuned & merged Ministral-3-8B checkpoint on Modal Volume:
  modal run ontology_etl/modal_eval.py \
    --run-name sft-ministral3-8b-v1 \
    --model-subdir sft-ministral3-8b-v1 \
    --episodes data/v1_corpus/eval_unseen_episodes.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

BASE_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"

app = modal.App("halo-ontology-eval")

image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .pip_install(
        "grpclib",
        "cbor2",
        "synchronicity",
        "toml",
        "watchfiles",
        "types-certifi",
        "types-toml",
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_python_source("ontology_etl")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _query_nvidia_smi() -> str:
    import subprocess

    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_vllm_eval(
    episodes_jsonl_text: str,
    run_name: str,
    model_subdir: str = "",
    seeds_csv: str = "42,43,44",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Serve base or merged checkpoint via Halo's pinned vLLM image and score all seeds."""
    import subprocess
    import time
    import urllib.error
    import urllib.request

    from ontology_etl.eval_vllm import aggregate_across_seeds, evaluate_seed, load_episodes

    for subdir in ("hf", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    episodes_path = Path("/tmp/eval_unseen.jsonl")
    episodes_path.write_text(episodes_jsonl_text)
    episodes = load_episodes(episodes_path, limit=limit)
    seeds = [int(item.strip()) for item in seeds_csv.split(",") if item.strip()]

    model_source = BASE_MODEL_ID
    served_model = BASE_MODEL_ID
    if model_subdir.strip():
        merged_candidate = Path(f"/mnt/halo/merged/{model_subdir.strip()}")
        ckpt_candidate = Path(f"/mnt/halo/checkpoints/{model_subdir.strip()}")
        if merged_candidate.exists():
            model_source = str(merged_candidate)
        elif ckpt_candidate.exists():
            model_source = str(ckpt_candidate)
        else:
            raise FileNotFoundError(
                f"Neither {merged_candidate} nor {ckpt_candidate} exists on Volume halo-runs"
            )
        served_model = model_subdir.strip()

    vllm_log = Path(f"/tmp/vllm_{run_name}.log")
    log_handle = vllm_log.open("w")
    cmd = [
        "vllm",
        "serve",
        model_source,
        "--served-model-name",
        served_model,
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--max-model-len",
        "12288",
        "--enable-prefix-caching",
    ]
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)

    try:
        ready = False
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_handle.flush()
                tail = vllm_log.read_text()[-4000:]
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
            tail = vllm_log.read_text()[-4000:]
            raise TimeoutError(f"Timed out waiting for vllm serve:\n{tail}")

        gpu_after_load = _query_nvidia_smi()
        out_dir = Path(f"/mnt/halo/evals/{run_name}")
        out_dir.mkdir(parents=True, exist_ok=True)

        seed_summaries: dict[int, dict[str, Any]] = {}
        for seed in seeds:
            records, seed_summary = evaluate_seed(
                episodes,
                base_url="http://127.0.0.1:8000/v1",
                api_key="",
                model=served_model,
                seed=seed,
                workers=workers,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            seed_summaries[seed] = seed_summary
            (out_dir / f"predictions_seed_{seed}.jsonl").write_text(
                "".join(json.dumps(rec) + "\n" for rec in records)
            )

        gpu_after_eval = _query_nvidia_smi()
        summary: dict[str, Any] = {
            "run_name": run_name,
            "model": served_model,
            "model_source": model_source,
            "num_episodes": len(episodes),
            "seeds": seeds,
            "gpu_after_load": gpu_after_load,
            "gpu_after_eval": gpu_after_eval,
            "per_seed": {str(k): v for k, v in seed_summaries.items()},
            "aggregate": aggregate_across_seeds(seed_summaries),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_handle.close()


@app.local_entrypoint()
def main(
    run_name: str,
    episodes: str = "data/v1_corpus/eval_unseen_episodes.jsonl",
    model_subdir: str = "",
    seeds: str = "42,43,44",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    limit: int = 0,
    output_dir: str = "",
) -> None:
    from ontology_etl.eval_vllm import format_summary_table

    episodes_path = Path(episodes)
    episodes_text = episodes_path.read_text()
    summary = run_vllm_eval.remote(
        episodes_jsonl_text=episodes_text,
        run_name=run_name,
        model_subdir=model_subdir,
        seeds_csv=seeds,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        limit=limit if limit > 0 else None,
    )

    local_out = Path(output_dir) if output_dir else Path(f"out/eval_{run_name}")
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"GPU after load: {summary.get('gpu_after_load')}")
    print(f"GPU after eval: {summary.get('gpu_after_eval')}")
    print(format_summary_table(summary))
    print(f"Saved summary to {local_out / 'summary.json'}")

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

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, Iterator

import modal

BASE_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MUSE_GLIMMER_MODEL_ID = "meta-models/Muse-Glimmer-30B"
MUSE_GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MUSE_GLIMMER_CHAT_TEMPLATE = "/opt/halo/muse-glimmer-reasoning-effort.jinja"
_REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-ontology-eval")

_base_image = (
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
)


def _with_local_assets(img: modal.Image) -> modal.Image:
    return img.add_local_file(
        _REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja",
        MUSE_GLIMMER_CHAT_TEMPLATE,
        copy=True,
    ).add_local_python_source("ontology_etl")


image = _with_local_assets(_base_image)
general_image = _with_local_assets(_base_image.pip_install("datasets"))

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _resolve_adapter_dir(adapter_root: Path) -> Path:
    if (adapter_root / "adapter_config.json").exists():
        return adapter_root
    candidates: list[tuple[int, Path]] = []
    if adapter_root.exists():
        for child in adapter_root.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-") and (child / "adapter_config.json").exists():
                suffix = child.name.removeprefix("checkpoint-")
                step = int(suffix) if suffix.isdigit() else -1
                candidates.append((step, child))
    if not candidates:
        raise FileNotFoundError(f"No adapter_config.json found in {adapter_root} or its checkpoint-* subdirs")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _resolve_model_source(
    model_subdir: str,
    model_family: str = "ministral3",
    lora_subdir: str = "",
) -> tuple[str, str, str]:
    """Resolve (model_source, served_model, lora_path) from Volume /mnt/halo or HF Hub."""
    family = model_family.strip().lower()
    if family not in {"ministral3", "muse_glimmer"}:
        raise ValueError(f"Unsupported model_family {model_family!r}")

    subdir = model_subdir.strip()
    lora = lora_subdir.strip()
    default_base = MUSE_GLIMMER_MODEL_ID if family == "muse_glimmer" else BASE_MODEL_ID

    if lora:
        lora_dir = _resolve_adapter_dir(Path(f"/mnt/halo/checkpoints/{lora}"))
        if not subdir:
            return default_base, lora, str(lora_dir)
        merged_candidate = Path(f"/mnt/halo/merged/{subdir}")
        if merged_candidate.exists():
            return str(merged_candidate), lora, str(lora_dir)
        raise FileNotFoundError(f"Base merged dir {merged_candidate} does not exist")

    if not subdir:
        return default_base, default_base, ""
    merged_candidate = Path(f"/mnt/halo/merged/{subdir}")
    ckpt_candidate = Path(f"/mnt/halo/checkpoints/{subdir}")
    if merged_candidate.exists():
        return str(merged_candidate), subdir, ""
    if ckpt_candidate.exists():
        return str(ckpt_candidate), subdir, ""
    raise FileNotFoundError(
        f"Neither {merged_candidate} nor {ckpt_candidate} exists on Volume halo-runs"
    )


def build_vllm_serve_cmd(
    model_source: str,
    served_model: str,
    *,
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_path: str = "",
    max_model_len: int = 12288,
    quantization: str = "",
    gpu_memory_utilization: float | None = None,
) -> list[str]:
    """Construct the vllm serve CLI argument list for Ministral-3 or Muse-Glimmer."""
    family = model_family.strip().lower()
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
    quant = quantization.strip().lower()
    if quant == "fp8":
        cmd.extend(["--quantization", "fp8", "--gpu-memory-utilization", str(gpu_memory_utilization or 0.90)])
    elif gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    rev = model_revision.strip()
    if not rev and family == "muse_glimmer" and "/" in model_source and not model_source.startswith("/"):
        rev = MUSE_GLIMMER_REVISION
    if rev:
        cmd.extend(["--revision", rev])
    if family == "muse_glimmer":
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
    return cmd


@contextmanager
def _running_vllm_server(
    model_source: str,
    served_model: str,
    log_path: Path,
    *,
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_path: str = "",
    quantization: str = "",
) -> Iterator[None]:
    """Start local vllm serve, wait until healthy, and terminate cleanly on exit."""
    import subprocess
    import time
    import urllib.error
    import urllib.request

    log_handle = log_path.open("w")
    cmd = build_vllm_serve_cmd(
        model_source,
        served_model,
        model_family=model_family,
        model_revision=model_revision,
        lora_path=lora_path,
        quantization=quantization,
    )
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
    try:
        ready = False
        deadline = time.monotonic() + 1200.0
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
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_handle.close()


def _query_nvidia_smi() -> str:
    import subprocess

    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def _execute_vllm_eval(
    episodes_jsonl_text: str,
    run_name: str,
    model_subdir: str = "",
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    quantization: str = "",
    seeds_csv: str = "42,43,44",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Shared implementation for H100, H200, and L40S vLLM ETL evaluations."""
    from ontology_etl.eval_vllm import aggregate_across_seeds, evaluate_seed, load_episodes

    for subdir in ("hf", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    episodes_path = Path("/tmp/eval_unseen.jsonl")
    episodes_path.write_text(episodes_jsonl_text)
    episodes = load_episodes(episodes_path, limit=limit)
    seeds = [int(item.strip()) for item in seeds_csv.split(",") if item.strip()]
    model_source, served_model, lora_path = _resolve_model_source(
        model_subdir, model_family=model_family, lora_subdir=lora_subdir
    )

    with _running_vllm_server(
        model_source,
        served_model,
        Path(f"/tmp/vllm_{run_name}.log"),
        model_family=model_family,
        model_revision=model_revision,
        lora_path=lora_path,
        quantization=quantization,
    ):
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
        volume.commit()
        return summary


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
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    quantization: str = "",
    seeds_csv: str = "42,43,44",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Serve on H100 via Halo's pinned vLLM image and score all seeds."""
    return _execute_vllm_eval(
        episodes_jsonl_text=episodes_jsonl_text,
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=model_family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        quantization=quantization,
        seeds_csv=seeds_csv,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        limit=limit,
    )


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_vllm_eval_h200(
    episodes_jsonl_text: str,
    run_name: str,
    model_subdir: str = "",
    model_family: str = "muse_glimmer",
    model_revision: str = "",
    lora_subdir: str = "",
    quantization: str = "",
    seeds_csv: str = "42,43,44",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Serve 30B checkpoints on H200 (141 GB VRAM) via vLLM and score all seeds."""
    return _execute_vllm_eval(
        episodes_jsonl_text=episodes_jsonl_text,
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=model_family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        quantization=quantization,
        seeds_csv=seeds_csv,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        limit=limit,
    )


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_vllm_eval_l40s(
    episodes_jsonl_text: str,
    run_name: str,
    model_subdir: str = "",
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    quantization: str = "",
    seeds_csv: str = "42",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Serve and benchmark BF16 vs FP8 throughput & quality on a single 48 GB L40S."""
    return _execute_vllm_eval(
        episodes_jsonl_text=episodes_jsonl_text,
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=model_family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        quantization=quantization,
        seeds_csv=seeds_csv,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        limit=limit,
    )


def _execute_general_eval(
    run_name: str,
    model_subdir: str = "",
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    gsm8k_limit: int = 100,
    mmlu_per_category: int = 10,
    workers: int = 16,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Shared implementation for H100 and H200 GSM8K + MMLU-Pro retention eval."""
    from ontology_etl.eval_general import evaluate_general_benchmarks, load_hf_general_slices

    for subdir in ("hf", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    model_source, served_model, lora_path = _resolve_model_source(
        model_subdir, model_family=model_family, lora_subdir=lora_subdir
    )
    gsm_rows, mmlu_rows = load_hf_general_slices(
        gsm8k_limit=gsm8k_limit,
        mmlu_per_category=mmlu_per_category,
    )

    with _running_vllm_server(
        model_source,
        served_model,
        Path(f"/tmp/vllm_{run_name}.log"),
        model_family=model_family,
        model_revision=model_revision,
        lora_path=lora_path,
    ):
        gpu_after_load = _query_nvidia_smi()
        summary, gsm_records, mmlu_records = evaluate_general_benchmarks(
            base_url="http://127.0.0.1:8000/v1",
            api_key="",
            model=served_model,
            gsm8k_rows=gsm_rows,
            mmlu_pro_rows=mmlu_rows,
            workers=workers,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
        gpu_after_eval = _query_nvidia_smi()

        summary.update(
            {
                "run_name": run_name,
                "model_family": model_family,
                "model_source": model_source,
                "lora_path": lora_path,
                "gpu_after_load": gpu_after_load,
                "gpu_after_eval": gpu_after_eval,
            }
        )
        out_dir = Path(f"/mnt/halo/evals/{run_name}")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "predictions_gsm8k.jsonl").write_text(
            "".join(json.dumps(rec) + "\n" for rec in gsm_records)
        )
        (out_dir / "predictions_mmlu_pro.jsonl").write_text(
            "".join(json.dumps(rec) + "\n" for rec in mmlu_records)
        )
        volume.commit()
        return summary


@app.function(
    image=general_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_general_eval(
    run_name: str,
    model_subdir: str = "",
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    gsm8k_limit: int = 100,
    mmlu_per_category: int = 10,
    workers: int = 16,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Serve on H100 and evaluate GSM8K + MMLU-Pro retention."""
    return _execute_general_eval(
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=model_family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        gsm8k_limit=gsm8k_limit,
        mmlu_per_category=mmlu_per_category,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )


@app.function(
    image=general_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_general_eval_h200(
    run_name: str,
    model_subdir: str = "",
    model_family: str = "muse_glimmer",
    model_revision: str = "",
    lora_subdir: str = "",
    gsm8k_limit: int = 100,
    mmlu_per_category: int = 10,
    workers: int = 16,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Serve 30B checkpoint on H200 and evaluate GSM8K + MMLU-Pro retention."""
    return _execute_general_eval(
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=model_family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        gsm8k_limit=gsm8k_limit,
        mmlu_per_category=mmlu_per_category,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )


def _execute_external_generate(
    episodes_jsonl_text: str,
    run_name: str,
    model_subdir: str = "",
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: int = 42,
    limit: int | None = None,
) -> dict[str, Any]:
    """Shared implementation for H100 and H200 real-prose external transfer generation."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from ontology_etl.eval_vllm import call_chat_completion
    from ontology_etl.external_transfer import (
        aggregate_external_deterministic,
        load_external_episodes,
        verify_external_prediction,
    )
    from ontology_etl.prompts import build_extraction_messages

    for subdir in ("hf", "tmp", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    episodes_path = Path("/tmp/external_episodes.jsonl")
    episodes_path.write_text(episodes_jsonl_text)
    episodes = load_external_episodes(episodes_path, limit=limit)
    model_source, served_model, lora_path = _resolve_model_source(
        model_subdir, model_family=model_family, lora_subdir=lora_subdir
    )

    records_by_id: dict[str, dict[str, Any]] = {}
    with _running_vllm_server(
        model_source,
        served_model,
        Path(f"/tmp/vllm_ext_{run_name}.log"),
        model_family=model_family,
        model_revision=model_revision,
        lora_path=lora_path,
    ):
        gpu_after_load = _query_nvidia_smi()

        def _eval_one(ep: Any) -> dict[str, Any]:
            msgs = build_extraction_messages(ep.org_chart, ep.artifacts)
            try:
                raw_text, pt, ct, lat = call_chat_completion(
                    msgs,
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="",
                    model=served_model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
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
                "model": served_model,
                "raw_output": raw_text,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "latency_s": lat,
                "verification": ver,
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_eval_one, ep) for ep in episodes]
            for fut in as_completed(futs):
                rec = fut.result()
                records_by_id[rec["episode_id"]] = rec
        gpu_after_eval = _query_nvidia_smi()

    ordered = [records_by_id[ep.episode_id] for ep in episodes]
    summary: dict[str, Any] = {
        "run_name": run_name,
        "model_family": model_family,
        "model": served_model,
        "model_source": model_source,
        "lora_path": lora_path,
        "gpu_after_load": gpu_after_load,
        "gpu_after_eval": gpu_after_eval,
        **aggregate_external_deterministic(ordered),
    }
    out_dir = Path(f"/mnt/halo/evals/external_{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ordered))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    return {"summary": summary, "records": ordered}


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_external_generate(
    episodes_jsonl_text: str,
    run_name: str,
    model_subdir: str = "",
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: int = 42,
    limit: int | None = None,
) -> dict[str, Any]:
    """Generate and deterministically score predictions on H100."""
    return _execute_external_generate(
        episodes_jsonl_text=episodes_jsonl_text,
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=model_family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        limit=limit,
    )


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_external_generate_h200(
    episodes_jsonl_text: str,
    run_name: str,
    model_subdir: str = "",
    model_family: str = "muse_glimmer",
    model_revision: str = "",
    lora_subdir: str = "",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: int = 42,
    limit: int | None = None,
) -> dict[str, Any]:
    """Generate and deterministically score 30B predictions on H200 (141 GB VRAM)."""
    return _execute_external_generate(
        episodes_jsonl_text=episodes_jsonl_text,
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=model_family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        workers=workers,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        limit=limit,
    )


@app.local_entrypoint()
def main(
    run_name: str,
    episodes: str = "data/v1_corpus/eval_unseen_episodes.jsonl",
    model_subdir: str = "",
    model_family: str = "ministral3",
    model_revision: str = "",
    lora_subdir: str = "",
    gpu: str = "",
    quantization: str = "",
    seeds: str = "42,43,44",
    workers: int = 8,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    limit: int = 0,
    output_dir: str = "",
    mode: str = "etl",
    gsm8k_limit: int = 100,
    mmlu_per_category: int = 10,
) -> None:
    family = model_family.strip().lower()
    gpu_choice = gpu.strip().lower()
    if mode == "fp8_bench":
        gpu_choice = gpu_choice or "l40s"
        mode = "etl"
    use_h200 = (gpu_choice == "h200") or (not gpu_choice and family == "muse_glimmer")
    use_l40s = gpu_choice == "l40s"

    if mode == "external":
        ext_seed = int(seeds.split(",")[0].strip()) if seeds.strip() else 42
        fn = run_external_generate_h200 if use_h200 else run_external_generate
        payload = fn.remote(
            episodes_jsonl_text=Path(episodes).read_text(),
            run_name=run_name,
            model_subdir=model_subdir,
            model_family=family,
            model_revision=model_revision,
            lora_subdir=lora_subdir,
            workers=workers,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=ext_seed,
            limit=limit if limit > 0 else None,
        )
        local_out = Path(output_dir) if output_dir else Path("out/external_transfer")
        local_out.mkdir(parents=True, exist_ok=True)
        (local_out / f"preds_{run_name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in payload["records"])
        )
        (local_out / f"det_{run_name}.json").write_text(
            json.dumps(payload["summary"], indent=2) + "\n"
        )
        print(json.dumps(payload["summary"], indent=2))
        return

    if mode == "general":
        from ontology_etl.eval_general import format_general_summary_table

        general_max_tokens = (2048 if use_h200 else 1024) if max_tokens == 4096 else max_tokens
        general_seed = int(seeds.split(",")[0].strip()) if seeds.strip() else 42
        fn = run_general_eval_h200 if use_h200 else run_general_eval
        summary = fn.remote(
            run_name=run_name,
            model_subdir=model_subdir,
            model_family=family,
            model_revision=model_revision,
            lora_subdir=lora_subdir,
            gsm8k_limit=gsm8k_limit,
            mmlu_per_category=mmlu_per_category,
            workers=workers,
            max_tokens=general_max_tokens,
            temperature=temperature,
            seed=general_seed,
        )
        local_out = Path(output_dir) if output_dir else Path(f"out/eval_general_{run_name}")
        local_out.mkdir(parents=True, exist_ok=True)
        (local_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"GPU after load: {summary.get('gpu_after_load')}")
        print(f"GPU after eval: {summary.get('gpu_after_eval')}")
        print(format_general_summary_table(summary))
        print(f"Saved summary to {local_out / 'summary.json'}")
        return

    if mode != "etl":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'etl', 'general', or 'external'")

    from ontology_etl.eval_vllm import format_summary_table

    episodes_path = Path(episodes)
    episodes_text = episodes_path.read_text()
    if use_l40s:
        fn = run_vllm_eval_l40s
    elif use_h200:
        fn = run_vllm_eval_h200
    else:
        fn = run_vllm_eval
    summary = fn.remote(
        episodes_jsonl_text=episodes_text,
        run_name=run_name,
        model_subdir=model_subdir,
        model_family=family,
        model_revision=model_revision,
        lora_subdir=lora_subdir,
        quantization=quantization,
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

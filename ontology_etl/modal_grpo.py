"""Modal runner for Halo Offline GRPO (rollout sampling on H100, training on B200, CPU adapter merge).

Examples:
  # 1. Sample 8 rollouts/episode from SFT v1 on stress_train:
  modal run ontology_etl/modal_grpo.py --mode sample

  # 2. Train Halo Offline GRPO on 1x B200:
  modal run ontology_etl/modal_grpo.py --mode train

  # 3. Merge LoRA adapter on CPU and upload privately to Hugging Face:
  modal run ontology_etl/modal_grpo.py --mode merge \
    --hub-model-id Glisu/ministral3-8b-sovereign-ontology-grpo-v2
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import modal
import yaml

MINISTRAL3_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
MUSE_GLIMMER_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
MUSE_GLIMMER_CHAT_TEMPLATE = "/opt/halo/muse-glimmer-reasoning-effort.jinja"
_REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-ontology-grpo")

_rollout_base_image = (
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

rollout_image = _rollout_base_image.add_local_file(
    _REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja",
    MUSE_GLIMMER_CHAT_TEMPLATE,
    copy=True,
).add_local_python_source("ontology_etl")

# Byte-for-byte match with ontology_etl/modal_train.py so Modal reuses cached Blackwell layers.
train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' "
        "grpclib cbor2 synchronicity toml watchfiles types-certifi types-toml"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_file(
        _REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja",
        MUSE_GLIMMER_CHAT_TEMPLATE,
        copy=True,
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def compute_grpo_reward(metrics: dict[str, Any]) -> float:
    """Scalar GRPO reward adding a 0.25 SafeEX bonus so exact-solve rollouts separate cleanly."""
    return round(float(metrics["composite_reward"]) + 0.25 * float(metrics["safe_ex"]), 6)


def build_grpo_group_row(
    episode: Any,
    completions_and_metrics: list[tuple[str, dict[str, Any]]],
    *,
    inject_gold_on_zero_solve: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Build one Halo Offline GRPO JSONL row or mark the group as degenerate.

    When no sampled completion achieves ``safe_ex >= 1.0`` and ``inject_gold_on_zero_solve``
    is True, replaces the single lowest-reward rollout with the verified ground-truth
    completion synthesized from ``episode``.
    """
    from ontology_etl.build_dataset import synthesize_target_json
    from ontology_etl.prompts import build_extraction_messages
    from ontology_etl.verifier import verify_episode

    if not completions_and_metrics:
        return None, {
            "num_rollouts": 0,
            "sampled_safe_ex_count": 0,
            "gold_augmented": False,
            "reward_min": 0.0,
            "reward_max": 0.0,
            "dropped_reason": "empty",
        }

    scored: list[tuple[str, float, float]] = [
        (text, compute_grpo_reward(metrics), float(metrics["safe_ex"]))
        for text, metrics in completions_and_metrics
    ]
    sampled_safe_ex_count = sum(1 for _, _, safe in scored if safe >= 1.0)
    gold_augmented = False

    if inject_gold_on_zero_solve and sampled_safe_ex_count == 0:
        gold_json = synthesize_target_json(episode)
        gold_metrics = verify_episode(gold_json, episode).model_dump()
        gold_reward = compute_grpo_reward(gold_metrics)
        worst_idx = min(range(len(scored)), key=lambda idx: scored[idx][1])
        scored[worst_idx] = (gold_json, gold_reward, float(gold_metrics["safe_ex"]))
        gold_augmented = True

    rewards = [item[1] for item in scored]
    reward_min = min(rewards)
    reward_max = max(rewards)
    meta: dict[str, Any] = {
        "num_rollouts": len(scored),
        "sampled_safe_ex_count": sampled_safe_ex_count,
        "gold_augmented": gold_augmented,
        "reward_min": reward_min,
        "reward_max": reward_max,
        "dropped_reason": None,
    }

    if len(scored) < 2 or (reward_max - reward_min) < 1e-6:
        meta["dropped_reason"] = (
            "all_solve"
            if sampled_safe_ex_count == len(scored) and len(scored) >= 2
            else "zero_variance"
        )
        return None, meta

    row = {
        "prompt": build_extraction_messages(episode.org_chart, episode.artifacts),
        "completions": [[{"role": "assistant", "content": text}] for text, _, _ in scored],
        "rewards": rewards,
    }
    return row, meta


def build_offline_grpo_config_dict(
    *,
    model_path: str,
    dataset_path: str,
    output_dir: str,
    model_family: str = "ministral3",
    test_size: float = 0.1,
    lora_r: int | None = None,
    lr: float = 2e-5,
    epochs: float = 3.0,
    kl_beta: float = 0.04,
    grad_accum: int = 4,
    max_prompt_length: int | None = None,
    max_completion_length: int = 2560,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a validated Halo OfflineGRPOConfig YAML dictionary."""
    family = model_family.strip().lower()
    if family not in {"ministral3", "muse_glimmer"}:
        raise ValueError(f"Unsupported model_family {model_family!r}")

    eff_r = int(lora_r) if lora_r is not None else (64 if family == "muse_glimmer" else 32)
    eff_prompt_len = (
        int(max_prompt_length)
        if max_prompt_length is not None
        else (6144 if family == "muse_glimmer" else 8192)
    )
    cfg: dict[str, Any] = {
        "model_name_or_path": model_path,
        "use_liger_kernel": False,
        "dataset": [dataset_path],
        "test_size": float(test_size),
        "use_peft": True,
        "lora_r": eff_r,
        "lora_alpha": eff_r * 2,
        "lora_target_modules": MUSE_GLIMMER_LORA_REGEX if family == "muse_glimmer" else MINISTRAL3_LORA_REGEX,
        "loss_type": "dapo",
        "advantage_method": "quantile_norm",
        "best_completion_emphasis": 1.5,
        "policy_gradient_formulation": "prob_weighted",
        "kl_beta": float(kl_beta),
        "initial_min_log_prob": -0.5,
        "min_log_prob": -3.0,
        "drop_degenerate_groups": True,
        "use_chunked_grpo_logprobs": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(grad_accum),
        "num_train_epochs": float(epochs),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": float(lr),
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "max_prompt_length": eff_prompt_len,
        "max_completion_length": int(max_completion_length),
        "output_dir": output_dir,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 2,
        "remove_unused_columns": False,
        "dataloader_drop_last": False,
        "seed": int(seed),
    }
    if family == "muse_glimmer":
        cfg["chat_template"] = MUSE_GLIMMER_CHAT_TEMPLATE
        cfg["force_chat_template"] = True
    return cfg


def build_offline_grpo_config_yaml(**kwargs: Any) -> str:
    """Serialize Halo OfflineGRPOConfig dictionary to YAML."""
    return yaml.safe_dump(build_offline_grpo_config_dict(**kwargs), sort_keys=False)


def _resolve_adapter_dir(output_dir: Path) -> Path:
    if (output_dir / "adapter_config.json").exists():
        return output_dir
    candidates: list[tuple[int, Path]] = []
    if output_dir.exists():
        for child in output_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-") and (child / "adapter_config.json").exists():
                suffix = child.name.removeprefix("checkpoint-")
                step = int(suffix) if suffix.isdigit() else -1
                candidates.append((step, child))
    if not candidates:
        raise FileNotFoundError(f"No adapter_config.json found in {output_dir} or its checkpoint-* subdirectories")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _build_grpo_model_card(run_name: str, hub_model_id: str, model_family: str = "ministral3") -> str:
    family = model_family.strip().lower()
    if family == "muse_glimmer":
        return f"""---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
tags:
  - halo
  - grpo
  - offline-grpo
  - ontology-extraction
  - whitecircle-halo-competition
  - ft-meta
---

# {hub_model_id}

Stage-2 **SFT + Halo Offline GRPO** checkpoint (`{run_name}`) for the White Circle Halo Competition (`ft-meta` track).

- **Base model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Stage 1 (`SFT v3`):** LoRA (`r=64`, `alpha=128`) trained with Halo on `Glisu/sovereign-ontology-etl-v3` + `HuggingFaceH4/ultrachat_200k` replay
- **Stage 2 (Offline GRPO):** Halo `OfflineGRPOTrainer` (`loss_type: dapo`, `advantage_method: quantile_norm`, `best_completion_emphasis: 1.5`) trained on `stress_train` rollouts verified by deterministic `SafeEX` + ACL/temporal/provenance rewards
"""
    return f"""---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
tags:
  - halo
  - grpo
  - offline-grpo
  - ontology-extraction
  - whitecircle-halo-competition
  - ft-mistral
---

# {hub_model_id}

Stage-2 **SFT + Halo Offline GRPO** checkpoint (`{run_name}`) for the White Circle Halo Competition (`ft-mistral` track).

- **Base model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- **Stage 1 (`SFT v3`):** LoRA (`r=32`, `alpha=64`) trained with Halo on `Glisu/sovereign-ontology-etl-v3` + `HuggingFaceH4/ultrachat_200k` replay
- **Stage 2 (Offline GRPO):** Halo `OfflineGRPOTrainer` (`loss_type: dapo`, `advantage_method: quantile_norm`, `best_completion_emphasis: 1.5`) trained on `stress_train` rollouts verified by deterministic `SafeEX` + ACL/temporal/provenance rewards
"""


@contextmanager
def _running_vllm_server(
    model_source: str,
    served_model: str,
    log_path: Path,
    *,
    model_family: str = "ministral3",
) -> Iterator[None]:
    import subprocess
    import urllib.error
    import urllib.request

    log_handle = log_path.open("w")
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
    if model_family.strip().lower() == "muse_glimmer":
        cmd.extend(
            [
                "--chat-template",
                MUSE_GLIMMER_CHAT_TEMPLATE,
                "--reasoning-parser",
                "muse_glimmer",
            ]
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


def _query_gpu_name() -> str:
    import subprocess

    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def _execute_sample_grpo_rollouts(
    episodes_jsonl_text: str,
    base_model_subdir: str = "sft-ministral3-8b-v1",
    dataset_name: str = "stress_grpo_v2",
    model_family: str = "ministral3",
    num_generations: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 2560,
    seed_start: int = 101,
) -> dict[str, Any]:
    """Shared implementation for H100 and H200 vLLM rollout sampling."""
    import urllib.request

    from ontology_etl.eval_vllm import load_episodes
    from ontology_etl.prompts import build_extraction_messages
    from ontology_etl.verifier import verify_episode

    t_start = time.perf_counter()
    for subdir in ("hf", "tmp", f"datasets/{dataset_name}"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    episodes_path = Path("/tmp/stress_train_episodes.jsonl")
    episodes_path.write_text(episodes_jsonl_text)
    episodes = load_episodes(episodes_path)

    model_source = str(Path(f"/mnt/halo/merged/{base_model_subdir}"))
    if not Path(model_source).exists():
        raise FileNotFoundError(f"Merged base checkpoint missing: {model_source}")

    out_dir = Path(f"/mnt/halo/datasets/{dataset_name}")
    kept_rows: list[dict[str, Any]] = []
    dropped_all_solve = 0
    dropped_other_zero_var = 0
    gold_augmented_groups = 0
    total_sampled = 0
    total_sampled_safe_ex = 0
    composite_sum = 0.0

    def _sample_one(messages: list[dict[str, str]], rollout_seed: int) -> str:
        payload = {
            "model": base_model_subdir,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": rollout_seed,
        }
        req = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"].get("content") or ""

    with _running_vllm_server(
        model_source,
        base_model_subdir,
        Path(f"/tmp/vllm_{dataset_name}.log"),
        model_family=model_family,
    ):
        gpu_info = _query_gpu_name()
        for ep in episodes:
            messages = build_extraction_messages(ep.org_chart, ep.artifacts)
            raw_texts: list[str] = [""] * num_generations
            with ThreadPoolExecutor(max_workers=num_generations) as pool:
                futures = {
                    pool.submit(_sample_one, messages, seed_start + idx): idx
                    for idx in range(num_generations)
                }
                for fut in as_completed(futures):
                    idx = futures[fut]
                    raw_texts[idx] = fut.result()

            completions_and_metrics: list[tuple[str, dict[str, Any]]] = []
            for raw_text in raw_texts:
                ver_dict = verify_episode(raw_text, ep).model_dump()
                completions_and_metrics.append((raw_text, ver_dict))
                total_sampled += 1
                total_sampled_safe_ex += int(float(ver_dict["safe_ex"]) >= 1.0)
                composite_sum += float(ver_dict["composite_reward"])

            row, meta = build_grpo_group_row(
                ep, completions_and_metrics, inject_gold_on_zero_solve=True
            )
            if meta["gold_augmented"]:
                gold_augmented_groups += 1
            if row is None:
                if meta["dropped_reason"] == "all_solve":
                    dropped_all_solve += 1
                else:
                    dropped_other_zero_var += 1
            else:
                kept_rows.append(row)

    rollouts_path = out_dir / "rollouts.jsonl"
    rollouts_path.write_text("".join(json.dumps(r) + "\n" for r in kept_rows))

    elapsed_s = round(time.perf_counter() - t_start, 2)
    manifest: dict[str, Any] = {
        "dataset_name": dataset_name,
        "model_family": model_family,
        "base_model_subdir": base_model_subdir,
        "num_generations": num_generations,
        "temperature": temperature,
        "top_p": top_p,
        "total_episodes": len(episodes),
        "kept_groups": len(kept_rows),
        "dropped_all_solve_groups": dropped_all_solve,
        "dropped_other_zero_var_groups": dropped_other_zero_var,
        "gold_augmented_groups": gold_augmented_groups,
        "total_sampled_rollouts": total_sampled,
        "sampled_safe_ex_rate": round(total_sampled_safe_ex / total_sampled, 4) if total_sampled else 0.0,
        "sampled_mean_composite_reward": round(composite_sum / total_sampled, 4) if total_sampled else 0.0,
        "rollouts_path": str(rollouts_path),
        "gpu": gpu_info,
        "elapsed_s": elapsed_s,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    volume.commit()
    return manifest


@app.function(
    image=rollout_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def sample_grpo_rollouts(
    episodes_jsonl_text: str,
    base_model_subdir: str = "sft-ministral3-8b-v1",
    dataset_name: str = "stress_grpo_v2",
    model_family: str = "ministral3",
    num_generations: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 2560,
    seed_start: int = 101,
) -> dict[str, Any]:
    """Sample G rollouts per stress_train episode on H100 via local vLLM."""
    return _execute_sample_grpo_rollouts(
        episodes_jsonl_text=episodes_jsonl_text,
        base_model_subdir=base_model_subdir,
        dataset_name=dataset_name,
        model_family=model_family,
        num_generations=num_generations,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed_start=seed_start,
    )


@app.function(
    image=rollout_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def sample_grpo_rollouts_h200(
    episodes_jsonl_text: str,
    base_model_subdir: str = "sft-muse-glimmer-30b-v3",
    dataset_name: str = "stress_grpo_v3_30b",
    model_family: str = "muse_glimmer",
    num_generations: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 2560,
    seed_start: int = 101,
) -> dict[str, Any]:
    """Sample G rollouts per stress_train episode on H200 (141 GB VRAM) via local vLLM."""
    return _execute_sample_grpo_rollouts(
        episodes_jsonl_text=episodes_jsonl_text,
        base_model_subdir=base_model_subdir,
        dataset_name=dataset_name,
        model_family=model_family,
        num_generations=num_generations,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed_start=seed_start,
    )


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_offline_grpo(
    config_yaml: str,
    run_name: str = "grpo-ministral3-8b-v2",
) -> dict[str, str]:
    """Run Halo Offline GRPO on 1x B200 starting from the Stage-1 merged SFT checkpoint."""
    import os
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "merged", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    adapter_root = Path(f"/mnt/halo/checkpoints/{run_name}")
    cfg_path = Path("/tmp/grpo_offline_config.yaml")
    cfg_path.write_text(config_yaml)

    os.chdir("/workspace")
    subprocess.run(
        ["halo", "launch", "grpo/offline", str(cfg_path), "-n", "1", "--", "--report_to=none"],
        check=True,
    )
    volume.commit()

    resolved_adapter = _resolve_adapter_dir(adapter_root)
    return {
        "run_name": run_name,
        "adapter_dir": str(resolved_adapter),
    }


def _execute_merge_grpo(
    *,
    run_name: str,
    hub_model_id: str,
    model_family: str = "ministral3",
    streaming: bool = False,
) -> dict[str, str]:
    """Shared implementation for CPU Offline GRPO LoRA adapter merges and private HF upload."""
    import os
    import subprocess
    import sys

    adapter_root = Path(f"/mnt/halo/checkpoints/{run_name}")
    merged_dir = Path(f"/mnt/halo/merged/{run_name}")
    resolved_adapter = _resolve_adapter_dir(adapter_root)

    os.chdir("/workspace")
    cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(resolved_adapter),
        "--output_dir",
        str(merged_dir),
        "--dtype",
        "bfloat16",
    ]
    if streaming:
        cmd.append("--streaming")
    subprocess.run(cmd, check=True)
    volume.commit()

    hub_id = hub_model_id.strip()
    if hub_id:
        from huggingface_hub import HfApi

        (merged_dir / "README.md").write_text(
            _build_grpo_model_card(run_name, hub_id, model_family=model_family)
        )
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=hub_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=hub_id,
            repo_type="model",
            commit_message=f"Upload merged {run_name} Stage-2 Offline GRPO checkpoint (private)",
        )

    volume.commit()
    return {
        "run_name": run_name,
        "model_family": model_family,
        "adapter_dir": str(resolved_adapter),
        "merged_dir": str(merged_dir),
        "hub_model_id": hub_id,
    }


@app.function(
    image=train_image,
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_grpo(
    run_name: str = "grpo-ministral3-8b-v2",
    hub_model_id: str = "",
    model_family: str = "ministral3",
) -> dict[str, str]:
    """Merge Stage-2 Offline GRPO LoRA adapter into BF16 weights on CPU and push privately to HF."""
    return _execute_merge_grpo(
        run_name=run_name,
        hub_model_id=hub_model_id,
        model_family=model_family,
        streaming=False,
    )


@app.function(
    image=train_image,
    cpu=16.0,
    memory=196608,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_grpo_30b(
    run_name: str = "grpo-muse-glimmer-30b-v3",
    hub_model_id: str = "",
    model_family: str = "muse_glimmer",
    streaming: bool = True,
) -> dict[str, str]:
    """High-RAM streaming CPU merge for 30B Stage-2 Offline GRPO adapters and private HF upload."""
    return _execute_merge_grpo(
        run_name=run_name,
        hub_model_id=hub_model_id,
        model_family=model_family,
        streaming=streaming,
    )


@app.local_entrypoint()
def main(
    mode: str = "all",
    episodes: str = "data/v2_stress_train/train_episodes.jsonl",
    base_model_subdir: str = "sft-ministral3-8b-v1",
    dataset_name: str = "stress_grpo_v2",
    run_name: str = "grpo-ministral3-8b-v2",
    hub_model_id: str = "Glisu/ministral3-8b-sovereign-ontology-grpo-v2",
    model_family: str = "ministral3",
    lora_r: int = 0,
    num_generations: int = 8,
    temperature: float = 0.7,
    lr: float = 2e-5,
    epochs: float = 3.0,
    kl_beta: float = 0.04,
    max_prompt_length: int = 0,
    skip_merge: bool = False,
) -> None:
    if mode not in {"sample", "train", "merge", "all"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected sample|train|merge|all")

    family = model_family.strip().lower()
    use_h200 = family == "muse_glimmer"
    effective_lora_r: int | None = lora_r if lora_r > 0 else None
    effective_prompt_len: int | None = max_prompt_length if max_prompt_length > 0 else None

    if mode in {"sample", "all"}:
        episodes_text = Path(episodes).read_text()
        sampler_fn = sample_grpo_rollouts_h200 if use_h200 else sample_grpo_rollouts
        manifest = sampler_fn.remote(
            episodes_jsonl_text=episodes_text,
            base_model_subdir=base_model_subdir,
            dataset_name=dataset_name,
            model_family=family,
            num_generations=num_generations,
            temperature=temperature,
        )
        out_path = Path(f"out/{dataset_name}_manifest.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print("Rollout sampling manifest:")
        print(json.dumps(manifest, indent=2))

    if mode in {"train", "all"}:
        config_yaml = build_offline_grpo_config_yaml(
            model_path=f"/mnt/halo/merged/{base_model_subdir}",
            dataset_path=f"/mnt/halo/datasets/{dataset_name}/rollouts.jsonl",
            output_dir=f"/mnt/halo/checkpoints/{run_name}",
            model_family=family,
            lora_r=effective_lora_r,
            lr=lr,
            epochs=epochs,
            kl_beta=kl_beta,
            max_prompt_length=effective_prompt_len,
        )
        train_res = train_offline_grpo.remote(config_yaml=config_yaml, run_name=run_name)
        print("Offline GRPO training result:")
        print(json.dumps(train_res, indent=2))

    if mode == "merge" or (mode == "all" and not skip_merge):
        if use_h200:
            merge_res = merge_grpo_30b.remote(
                run_name=run_name,
                hub_model_id=hub_model_id,
                model_family=family,
            )
        else:
            merge_res = merge_grpo.remote(
                run_name=run_name,
                hub_model_id=hub_model_id,
                model_family=family,
            )
        print("Merge result:")
        print(json.dumps(merge_res, indent=2))

"""Modal runner for Halo LoRA SFT on Ministral-3-8B-Instruct-2512-BF16 and adapter merge.

Example:
  modal run ontology_etl/modal_train.py \
    --dataset-repo glinerosuarez/sovereign-ontology-etl-v1 \
    --run-name sft-ministral3-8b-v1
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal
import yaml

BASE_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MINISTRAL3_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

app = modal.App("halo-ontology-sft")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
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
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def build_sft_config_dict(
    *,
    dataset_repo: str,
    output_dir: str,
    replay_ratio: float = 0.00035,
    epochs: float = 3.0,
    lora_r: int = 32,
    lr: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a valid Halo SFT YAML configuration dict for Ministral 3 8B LoRA."""
    datasets: list[str] = [dataset_repo]
    ratios: list[float] = [1.0]
    if replay_ratio > 0:
        datasets.append("HuggingFaceH4/ultrachat_200k@train_sft")
        ratios.append(float(replay_ratio))

    return {
        "model_name_or_path": BASE_MODEL_ID,
        "use_liger_kernel": False,
        "dataset": datasets,
        "dataset_ratio": ratios,
        "conversation_field": "messages",
        "use_peft": True,
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_r) * 2,
        "lora_target_modules": MINISTRAL3_LORA_REGEX,
        "seed": int(seed),
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "num_train_epochs": float(epochs),
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": float(lr),
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "max_length": 8192,
        "packing": False,
        "output_dir": output_dir,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "save_only_model": True,
        "logging_steps": 5,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 4,
        "assistant_message_template": "[/INST]",
    }


def build_sft_config_yaml(**kwargs: Any) -> str:
    """Serialize Halo SFT configuration dictionary to YAML."""
    return yaml.safe_dump(build_sft_config_dict(**kwargs), sort_keys=False)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    dataset_repo: str,
    run_name: str = "sft-ministral3-8b-v1",
    hub_model_id: str = "",
    replay_ratio: float = 0.00035,
    epochs: float = 3.0,
    lora_r: int = 32,
    lr: float = 1e-4,
    seed: int = 42,
) -> dict[str, str]:
    """Run Halo LoRA SFT on 1x B200, merge adapter into BF16 checkpoint, and commit Volume."""
    import os
    import subprocess
    import sys

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "merged", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    adapter_dir = f"/mnt/halo/checkpoints/{run_name}"
    merged_dir = f"/mnt/halo/merged/{run_name}"
    cfg_path = Path("/tmp/sft_config.yaml")
    cfg_path.write_text(
        build_sft_config_yaml(
            dataset_repo=dataset_repo,
            output_dir=adapter_dir,
            replay_ratio=replay_ratio,
            epochs=epochs,
            lora_r=lora_r,
            lr=lr,
            seed=seed,
        )
    )

    os.chdir("/workspace")
    subprocess.run(
        ["halo", "launch", "sft", str(cfg_path), "-n", "1", "--", "--report_to=none"],
        check=True,
    )

    # Merge LoRA adapters so vLLM can serve the dense mistral3 checkpoint cleanly.
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            merged_dir,
            "--dtype",
            "bfloat16",
        ],
        check=True,
    )

    if hub_model_id.strip():
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=hub_model_id.strip(), repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=merged_dir,
            repo_id=hub_model_id.strip(),
            repo_type="model",
            commit_message=f"Upload merged {run_name} checkpoint (private)",
        )

    volume.commit()
    return {
        "run_name": run_name,
        "adapter_dir": adapter_dir,
        "merged_dir": merged_dir,
        "hub_model_id": hub_model_id.strip(),
    }


@app.local_entrypoint()
def main(
    dataset_repo: str,
    run_name: str = "sft-ministral3-8b-v1",
    hub_model_id: str = "",
    replay_ratio: float = 0.00035,
    epochs: float = 3.0,
    lora_r: int = 32,
    lr: float = 1e-4,
    seed: int = 42,
) -> None:
    import json

    result = train_sft.remote(
        dataset_repo=dataset_repo,
        run_name=run_name,
        hub_model_id=hub_model_id,
        replay_ratio=replay_ratio,
        epochs=epochs,
        lora_r=lora_r,
        lr=lr,
        seed=seed,
    )
    print(json.dumps(result, indent=2))

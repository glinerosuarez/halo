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
MUSE_GLIMMER_MODEL_ID = "meta-models/Muse-Glimmer-30B"
MUSE_GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MUSE_GLIMMER_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
MUSE_GLIMMER_CHAT_TEMPLATE = "/opt/halo/muse-glimmer-reasoning-effort.jinja"
_REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("halo-ontology-sft")

image = (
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


def build_sft_config_dict(
    *,
    dataset_repo: str = "",
    output_dir: str,
    model_family: str = "ministral3",
    model_path_override: str = "",
    local_dataset_path: str = "",
    test_size: float = 0.1,
    replay_ratio: float = 0.00035,
    epochs: float = 3.0,
    lora_r: int | None = None,
    lr: float = 1e-4,
    max_length: int = 8192,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a valid Halo SFT YAML configuration dict for Ministral-3-8B or Muse-Glimmer-30B."""
    family = model_family.strip().lower()
    if family not in {"ministral3", "muse_glimmer"}:
        raise ValueError(f"Unsupported model_family {model_family!r}; expected 'ministral3' or 'muse_glimmer'")

    local_ds = local_dataset_path.strip()
    if local_ds:
        datasets: list[str] = [local_ds]
        ratios: list[float] | None = None
    else:
        if not dataset_repo.strip():
            raise ValueError("dataset_repo or local_dataset_path must be provided")
        datasets = [dataset_repo]
        ratios = [1.0]
        if replay_ratio > 0:
            datasets.append("HuggingFaceH4/ultrachat_200k@train_sft")
            ratios.append(float(replay_ratio))

    override_path = model_path_override.strip()
    effective_lora_r = int(lora_r) if lora_r is not None else (64 if family == "muse_glimmer" else 32)
    cfg: dict[str, Any] = {
        "model_name_or_path": override_path
        if override_path
        else (MUSE_GLIMMER_MODEL_ID if family == "muse_glimmer" else BASE_MODEL_ID),
        "use_liger_kernel": False,
        "dataset": datasets,
        **({"dataset_ratio": ratios} if ratios is not None else {"test_size": float(test_size)}),
        "conversation_field": "messages",
        "use_peft": True,
        "lora_r": effective_lora_r,
        "lora_alpha": effective_lora_r * 2,
        "lora_target_modules": MUSE_GLIMMER_LORA_REGEX if family == "muse_glimmer" else MINISTRAL3_LORA_REGEX,
        "seed": int(seed),
        "per_device_train_batch_size": 1 if family == "muse_glimmer" else 2,
        "per_device_eval_batch_size": 1 if family == "muse_glimmer" else 2,
        "num_train_epochs": float(epochs),
        "gradient_accumulation_steps": 8 if family == "muse_glimmer" else 4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": float(lr),
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "max_length": int(max_length),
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
    }
    if family == "muse_glimmer":
        if not override_path:
            cfg["model_revision"] = MUSE_GLIMMER_REVISION
        cfg["chat_template"] = MUSE_GLIMMER_CHAT_TEMPLATE
        cfg["force_chat_template"] = True
        cfg["assistant_message_template"] = "<|start|>assistant"
    else:
        cfg["assistant_message_template"] = "[/INST]"
    return cfg


def build_sft_config_yaml(**kwargs: Any) -> str:
    """Serialize Halo SFT configuration dictionary to YAML."""
    return yaml.safe_dump(build_sft_config_dict(**kwargs), sort_keys=False)


def resolve_adapter_dir(output_dir: Path) -> Path:
    """Resolve either output_dir itself or its highest-step checkpoint-* dir containing adapter_config.json."""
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


def _merge_and_push_adapter(
    *,
    adapter_root: Path,
    merged_dir: Path,
    run_name: str,
    hub_model_id: str,
    model_family: str = "ministral3",
    streaming: bool = False,
) -> str:
    """Merge the latest PEFT adapter into BF16 weights and optionally upload privately to Hugging Face."""
    import json
    import os
    import subprocess
    import sys

    resolved_adapter = resolve_adapter_dir(adapter_root)
    base_path = str(json.loads((resolved_adapter / "adapter_config.json").read_text()).get("base_model_name_or_path", ""))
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
    if model_family.strip().lower() == "muse_glimmer" and not base_path.startswith("/"):
        cmd.extend(["--base_revision", MUSE_GLIMMER_REVISION])
    if streaming:
        cmd.append("--streaming")
    subprocess.run(cmd, check=True)
    volume.commit()

    if hub_model_id.strip():
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=hub_model_id.strip(), repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=hub_model_id.strip(),
            repo_type="model",
            commit_message=f"Upload merged {run_name} checkpoint (private)",
        )
    return str(resolved_adapter)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    dataset_repo: str = "",
    run_name: str = "sft-ministral3-8b-v1",
    model_family: str = "ministral3",
    base_model_subdir: str = "",
    local_dataset_text: str = "",
    test_size: float = 0.1,
    hub_model_id: str = "",
    replay_ratio: float = 0.00035,
    epochs: float = 3.0,
    lora_r: int | None = None,
    lr: float = 1e-4,
    max_length: int = 8192,
    seed: int = 42,
    skip_merge: bool = False,
) -> dict[str, Any]:
    """Run Halo LoRA SFT on 1x B200, optionally merge adapter into BF16 checkpoint, and commit Volume."""
    import os
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "merged", "evals", "datasets"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    model_path_override = ""
    if base_model_subdir.strip():
        candidate = Path(f"/mnt/halo/merged/{base_model_subdir.strip()}")
        if not candidate.exists():
            raise FileNotFoundError(f"Merged base checkpoint missing on Volume: {candidate}")
        model_path_override = str(candidate)

    local_dataset_path = ""
    if local_dataset_text.strip():
        ds_dir = Path(f"/mnt/halo/datasets/{run_name}_sft")
        ds_dir.mkdir(parents=True, exist_ok=True)
        ds_file = ds_dir / "train.jsonl"
        ds_file.write_text(local_dataset_text)
        local_dataset_path = str(ds_file)

    adapter_root = Path(f"/mnt/halo/checkpoints/{run_name}")
    merged_dir = Path(f"/mnt/halo/merged/{run_name}")
    cfg_path = Path("/tmp/sft_config.yaml")
    cfg_path.write_text(
        build_sft_config_yaml(
            dataset_repo=dataset_repo,
            output_dir=str(adapter_root),
            model_family=model_family,
            model_path_override=model_path_override,
            local_dataset_path=local_dataset_path,
            test_size=test_size,
            replay_ratio=replay_ratio,
            epochs=epochs,
            lora_r=lora_r,
            lr=lr,
            max_length=max_length,
            seed=seed,
        )
    )

    os.chdir("/workspace")
    subprocess.run(
        ["halo", "launch", "sft", str(cfg_path), "-n", "1", "--", "--report_to=none"],
        check=True,
    )
    volume.commit()

    resolved_adapter = str(resolve_adapter_dir(adapter_root))
    if not skip_merge:
        resolved_adapter = _merge_and_push_adapter(
            adapter_root=adapter_root,
            merged_dir=merged_dir,
            run_name=run_name,
            hub_model_id=hub_model_id,
            model_family=model_family,
        )
        volume.commit()
    return {
        "run_name": run_name,
        "model_family": model_family,
        "adapter_dir": resolved_adapter,
        "merged_dir": "" if skip_merge else str(merged_dir),
        "hub_model_id": hub_model_id.strip(),
        "skip_merge": skip_merge,
    }


@app.function(
    image=image,
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_sft(
    run_name: str = "sft-ministral3-8b-v1",
    hub_model_id: str = "",
    model_family: str = "ministral3",
    streaming: bool = False,
) -> dict[str, str]:
    """Merge an already-saved SFT PEFT adapter on the Volume into BF16 and upload privately."""
    adapter_root = Path(f"/mnt/halo/checkpoints/{run_name}")
    merged_dir = Path(f"/mnt/halo/merged/{run_name}")
    resolved_adapter = _merge_and_push_adapter(
        adapter_root=adapter_root,
        merged_dir=merged_dir,
        run_name=run_name,
        hub_model_id=hub_model_id,
        model_family=model_family,
        streaming=streaming,
    )
    volume.commit()
    return {
        "run_name": run_name,
        "adapter_dir": resolved_adapter,
        "merged_dir": str(merged_dir),
        "hub_model_id": hub_model_id.strip(),
    }


@app.function(
    image=image,
    cpu=16.0,
    memory=196608,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_sft_adapter_30b(
    run_name: str = "sft-muse-glimmer-30b-v3",
    hub_model_id: str = "",
    model_family: str = "muse_glimmer",
    streaming: bool = True,
) -> dict[str, str]:
    """High-RAM CPU merge for 30B SFT PEFT adapters into BF16 and private HF upload."""
    adapter_root = Path(f"/mnt/halo/checkpoints/{run_name}")
    merged_dir = Path(f"/mnt/halo/merged/{run_name}")
    resolved_adapter = _merge_and_push_adapter(
        adapter_root=adapter_root,
        merged_dir=merged_dir,
        run_name=run_name,
        hub_model_id=hub_model_id,
        model_family=model_family,
        streaming=streaming,
    )
    volume.commit()
    return {
        "run_name": run_name,
        "adapter_dir": resolved_adapter,
        "merged_dir": str(merged_dir),
        "hub_model_id": hub_model_id.strip(),
    }


@app.local_entrypoint()
def main(
    dataset_repo: str = "",
    run_name: str = "sft-ministral3-8b-v1",
    model_family: str = "ministral3",
    base_model_subdir: str = "",
    local_dataset_file: str = "",
    test_size: float = 0.1,
    hub_model_id: str = "",
    replay_ratio: float = 0.00035,
    epochs: float = 3.0,
    lora_r: int = 0,
    lr: float = 1e-4,
    max_length: int = 8192,
    seed: int = 42,
    merge_only: bool = False,
    skip_merge: bool = False,
) -> None:
    import json

    effective_lora_r: int | None = lora_r if lora_r > 0 else None
    if merge_only:
        if model_family.strip().lower() == "muse_glimmer":
            result = merge_sft_adapter_30b.remote(
                run_name=run_name,
                hub_model_id=hub_model_id,
                model_family=model_family,
            )
        else:
            result = merge_sft.remote(
                run_name=run_name,
                hub_model_id=hub_model_id,
                model_family=model_family,
            )
    else:
        local_text = Path(local_dataset_file).read_text() if local_dataset_file.strip() else ""
        if not dataset_repo.strip() and not local_text.strip():
            raise ValueError("Provide --dataset-repo or --local-dataset-file unless --merge-only is passed")
        result = train_sft.remote(
            dataset_repo=dataset_repo,
            run_name=run_name,
            model_family=model_family,
            base_model_subdir=base_model_subdir,
            local_dataset_text=local_text,
            test_size=test_size,
            hub_model_id=hub_model_id,
            replay_ratio=replay_ratio,
            epochs=epochs,
            lora_r=effective_lora_r,
            lr=lr,
            max_length=max_length,
            seed=seed,
            skip_merge=skip_merge,
        )
    print(json.dumps(result, indent=2))

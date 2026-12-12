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
                tail = log_path.read_text()[-20000:]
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
            tail = log_path.read_text()[-20000:]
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
    import shutil

    adapter_path = Path(adapter_dir)
    # Always merge onto local NVMe first to avoid FUSE rename/large-file quirks on buckets.
    local_out = Path("/tmp/merged_30b_out")
    if local_out.exists():
        shutil.rmtree(local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    base_path = str(json.loads((adapter_path / "adapter_config.json").read_text()).get("base_model_name_or_path", ""))

    os.chdir("/workspace")
    cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(adapter_path),
        "--output_dir",
        str(local_out),
        "--dtype",
        "bfloat16",
        "--streaming",
    ]
    if not base_path.startswith("/"):
        cmd.extend(["--base_revision", MUSE_GLIMMER_REVISION])
    print(f"[hf_jobs] Running streaming merge: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    shards = sorted(p.name for p in local_out.glob("*.safetensors"))
    print(f"[hf_jobs] Merge complete -> {local_out} ({len(shards)} safetensors shards)", flush=True)

    if hub_model_id.strip():
        _worker_upload_dir(str(local_out), hub_model_id.strip())
    elif merged_dir.strip():
        out_path = Path(merged_dir)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_out, out_path, dirs_exist_ok=True)
        print(f"[hf_jobs] Copied merged weights -> {out_path}", flush=True)


def _worker_merge_stage2_30b(
    base_hub_repo: str,
    adapter_dir: str,
    target_hub_repo: str,
    replace_base_hub_repo: bool = False,
) -> None:
    import shutil
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ.get("HF_TOKEN")
    base_local = Path("/tmp/base_stage1_30b")
    lora_local = Path("/tmp/stage2_lora")
    merged_local = Path("/tmp/merged_stage2_30b")
    for p in (base_local, lora_local, merged_local):
        if p.exists():
            shutil.rmtree(p)

    print(f"[hf_jobs] Downloading Stage-1 base {base_hub_repo} -> {base_local}...", flush=True)
    snapshot_download(repo_id=base_hub_repo, local_dir=str(base_local), token=token)

    shutil.copytree(adapter_dir, lora_local)
    cfg_path = lora_local / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["base_model_name_or_path"] = str(base_local)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    os.chdir("/workspace")
    cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(lora_local),
        "--output_dir",
        str(merged_local),
        "--dtype",
        "bfloat16",
        "--streaming",
    ]
    print(f"[hf_jobs] Merging Stage-2 30B adapter: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    shards = sorted(p.name for p in merged_local.glob("*.safetensors"))
    print(f"[hf_jobs] Stage-2 merge complete ({len(shards)} safetensors shards).", flush=True)
    if len(shards) < 10:
        raise RuntimeError(f"Expected >=10 safetensors shards, found {len(shards)}")

    if replace_base_hub_repo and base_hub_repo != target_hub_repo:
        print(f"[hf_jobs] Freeing intermediate private repo {base_hub_repo} before upload...", flush=True)
        HfApi(token=token).delete_repo(repo_id=base_hub_repo, repo_type="model")

    _worker_upload_dir(str(merged_local), target_hub_repo)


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


def _stage_to_local_nvme(src: str, dst: str) -> str:
    import shutil

    if not src or not src.startswith("/mnt/halo/"):
        return src
    dst_path = Path(dst)
    if dst_path.exists():
        shutil.rmtree(dst_path)
    print(f"[hf_jobs] Staging {src} -> {dst} (local NVMe)...", flush=True)
    shutil.copytree(src, dst)
    return dst


def _worker_eval_30b_suite(model_path: str, lora_path: str, run_prefix: str) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from ontology_etl.eval_vllm import call_chat_completion
    from ontology_etl.external_transfer import (
        aggregate_external_deterministic,
        load_external_episodes,
        verify_external_prediction,
    )
    from ontology_etl.prompts import build_extraction_messages

    local_model = _stage_to_local_nvme(model_path, "/tmp/staged_model")
    local_lora = _stage_to_local_nvme(lora_path, "/tmp/staged_lora")

    served_model = run_prefix
    with _running_vllm_server(
        local_model,
        served_model,
        Path(f"/tmp/vllm_{run_prefix}.log"),
        model_family="muse_glimmer",
        lora_path=local_lora,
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
        records_by_id: dict[str, dict[str, Any]] = {}

        def _eval_one_ext(ep: Any) -> dict[str, Any]:
            msgs = build_extraction_messages(ep.org_chart, ep.artifacts)
            try:
                raw_text, pt, ct, lat = call_chat_completion(
                    msgs,
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="",
                    model=served_model,
                    max_tokens=4096,
                    temperature=0.0,
                    seed=42,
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
                "run_name": ext_name,
                "model": served_model,
                "raw_output": raw_text,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "latency_s": lat,
                "verification": ver,
            }

        with ThreadPoolExecutor(max_workers=8) as pool:
            for fut in as_completed([pool.submit(_eval_one_ext, ep) for ep in ext_eps]):
                rec = fut.result()
                records_by_id[rec["episode_id"]] = rec
        ordered = [records_by_id[ep.episode_id] for ep in ext_eps]
        det_summary = {
            "run_name": ext_name,
            "model_family": "muse_glimmer",
            "model": served_model,
            "model_source": model_path,
            "lora_path": lora_path,
            "gpu_after_eval": _query_nvidia_smi(),
            **aggregate_external_deterministic(ordered),
        }
        ext_out = Path(f"/mnt/halo/evals/{ext_name}")
        ext_out.mkdir(parents=True, exist_ok=True)
        (ext_out / f"preds_{ext_name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ordered))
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
        print(f"[hf_jobs] Installing datasets and running {gen_name}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from ontology_etl.eval_general import evaluate_general_benchmarks, load_hf_general_slices

        gsm_rows, mmlu_rows = load_hf_general_slices(gsm8k_limit=100, mmlu_per_category=10)
        gen_summary, gsm_recs, mmlu_recs = evaluate_general_benchmarks(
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


def _resolve_latest_adapter(output_dir: Path) -> Path:
    if (output_dir / "adapter_config.json").exists():
        return output_dir
    cands = []
    for child in output_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-") and (child / "adapter_config.json").exists():
            suf = child.name.removeprefix("checkpoint-")
            cands.append((int(suf) if suf.isdigit() else -1, child))
    if not cands:
        raise FileNotFoundError(f"No adapter_config.json found in {output_dir}")
    cands.sort(key=lambda x: x[0])
    return cands[-1][1]


def _worker_train_sft_8b(dataset_repo: str, run_name: str, hub_model_id: str) -> None:
    import shutil
    import yaml

    ckpt_dir = Path(f"/tmp/ckpts/{run_name}")
    merged_dir = Path(f"/tmp/merged/{run_name}")
    for p in (ckpt_dir, merged_dir):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "use_liger_kernel": False,
        "dataset": [dataset_repo, "HuggingFaceH4/ultrachat_200k@train_sft"],
        "dataset_ratio": [1.0, 0.00035],
        "conversation_field": "messages",
        "use_peft": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_target_modules": (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
        "seed": 42,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "num_train_epochs": 3.0,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "max_length": 8192,
        "packing": False,
        "output_dir": str(ckpt_dir),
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
    cfg_path = Path(f"/tmp/{run_name}_sft.yaml")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    os.chdir("/workspace")
    subprocess.run(
        ["halo", "launch", "sft", str(cfg_path), "-n", "1", "--", "--report_to=none"],
        check=True,
    )
    adapter = _resolve_latest_adapter(ckpt_dir)
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter),
            "--output_dir",
            str(merged_dir),
            "--dtype",
            "bfloat16",
        ],
        check=True,
    )
    if hub_model_id.strip():
        _worker_upload_dir(str(merged_dir), hub_model_id.strip())


def _worker_sample_grpo_8b(model_path: str, dataset_name: str, episodes_path: str) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from ontology_etl.build_dataset import synthesize_target_json
    from ontology_etl.eval_vllm import load_episodes
    from ontology_etl.prompts import build_extraction_messages
    from ontology_etl.verifier import verify_episode

    episodes = load_episodes(Path(episodes_path))
    served = "sft_base_8b"
    out_dir = Path(f"/mnt/halo/datasets/{dataset_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    kept_rows: list[dict[str, Any]] = []
    dropped_all_solve = 0
    dropped_other = 0
    gold_augmented = 0
    total_sampled = 0
    total_safe = 0
    comp_sum = 0.0

    def _sample_one(msgs: list[dict[str, str]], seed: int) -> str:
        payload = {
            "model": served,
            "messages": msgs,
            "temperature": 0.7,
            "top_p": 0.95,
            "max_tokens": 2560,
            "seed": seed,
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

    t0 = time.perf_counter()
    with _running_vllm_server(model_path, served, Path(f"/tmp/vllm_{dataset_name}.log"), model_family="ministral3"):
        for ep in episodes:
            msgs = build_extraction_messages(ep.org_chart, ep.artifacts)
            raw_texts = [""] * 8
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = {pool.submit(_sample_one, msgs, 101 + idx): idx for idx in range(8)}
                for fut in as_completed(futs):
                    raw_texts[futs[fut]] = fut.result()

            scored: list[tuple[str, float, float]] = []
            for txt in raw_texts:
                m = verify_episode(txt, ep).model_dump()
                rew = round(float(m["composite_reward"]) + 0.25 * float(m["safe_ex"]), 6)
                safe = float(m["safe_ex"])
                scored.append((txt, rew, safe))
                total_sampled += 1
                total_safe += int(safe >= 1.0)
                comp_sum += float(m["composite_reward"])

            safe_cnt = sum(1 for _, _, s in scored if s >= 1.0)
            if safe_cnt == 0:
                gold = synthesize_target_json(ep)
                gm = verify_episode(gold, ep).model_dump()
                grew = round(float(gm["composite_reward"]) + 0.25 * float(gm["safe_ex"]), 6)
                worst = min(range(len(scored)), key=lambda i: scored[i][1])
                scored[worst] = (gold, grew, float(gm["safe_ex"]))
                gold_augmented += 1

            rewards = [x[1] for x in scored]
            if (max(rewards) - min(rewards)) < 1e-6:
                if safe_cnt == len(scored):
                    dropped_all_solve += 1
                else:
                    dropped_other += 1
            else:
                kept_rows.append(
                    {
                        "prompt": msgs,
                        "completions": [[{"role": "assistant", "content": x[0]}] for x in scored],
                        "rewards": rewards,
                    }
                )

    (out_dir / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept_rows))
    manifest = {
        "dataset_name": dataset_name,
        "base_model": model_path,
        "total_episodes": len(episodes),
        "kept_groups": len(kept_rows),
        "dropped_all_solve_groups": dropped_all_solve,
        "dropped_other_zero_var_groups": dropped_other,
        "gold_augmented_groups": gold_augmented,
        "total_sampled_rollouts": total_sampled,
        "sampled_safe_ex_rate": round(total_safe / max(1, total_sampled), 4),
        "sampled_mean_composite_reward": round(comp_sum / max(1, total_sampled), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[hf_jobs] Rollout sampling done: {json.dumps(manifest)}", flush=True)


def _worker_train_grpo_8b(base_model: str, dataset_name: str, run_name: str, hub_model_id: str) -> None:
    import shutil
    import yaml

    ckpt_dir = Path(f"/tmp/ckpts/{run_name}")
    merged_dir = Path(f"/tmp/merged/{run_name}")
    for p in (ckpt_dir, merged_dir):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    # Copy rollouts from bucket onto local NVMe
    local_rollouts = Path(f"/tmp/{dataset_name}_rollouts.jsonl")
    shutil.copyfile(f"/mnt/halo/datasets/{dataset_name}/rollouts.jsonl", local_rollouts)

    cfg = {
        "model_name_or_path": base_model,
        "use_liger_kernel": False,
        "dataset": [str(local_rollouts)],
        "test_size": 0.1,
        "use_peft": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_target_modules": (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
        "loss_type": "dapo",
        "advantage_method": "quantile_norm",
        "best_completion_emphasis": 1.5,
        "policy_gradient_formulation": "prob_weighted",
        "kl_beta": 0.08,
        "initial_min_log_prob": -0.5,
        "min_log_prob": -3.0,
        "drop_degenerate_groups": True,
        "use_chunked_grpo_logprobs": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 3.0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "max_prompt_length": 8192,
        "max_completion_length": 2560,
        "output_dir": str(ckpt_dir),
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
        "seed": 42,
    }
    cfg_path = Path(f"/tmp/{run_name}_grpo.yaml")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    os.chdir("/workspace")
    subprocess.run(
        ["halo", "launch", "grpo/offline", str(cfg_path), "-n", "1", "--", "--report_to=none"],
        check=True,
    )
    adapter = _resolve_latest_adapter(ckpt_dir)
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter),
            "--output_dir",
            str(merged_dir),
            "--dtype",
            "bfloat16",
        ],
        check=True,
    )
    if hub_model_id.strip():
        _worker_upload_dir(str(merged_dir), hub_model_id.strip())


def _worker_eval_8b_suite(model_path: str, run_prefix: str) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from ontology_etl.eval_vllm import call_chat_completion
    from ontology_etl.external_transfer import (
        aggregate_external_deterministic,
        load_external_episodes,
        verify_external_prediction,
    )
    from ontology_etl.prompts import build_extraction_messages

    served_model = run_prefix
    with _running_vllm_server(
        model_path,
        served_model,
        Path(f"/tmp/vllm_{run_prefix}.log"),
        model_family="ministral3",
    ):
        _run_etl_eval(
            episodes_path=Path("/mnt/halo/eval_data/stress_eval_episodes.jsonl"),
            run_name=f"{run_prefix}-stress",
            served_model=served_model,
            model_source=model_path,
            lora_path="",
            model_family="ministral3",
            quantization="",
            seeds=[42, 43, 44],
        )

        ext_name = f"{run_prefix}-external"
        ext_eps = load_external_episodes(Path("/mnt/halo/eval_data/external_episodes.jsonl"))
        records_by_id: dict[str, dict[str, Any]] = {}

        def _eval_one_ext(ep: Any) -> dict[str, Any]:
            msgs = build_extraction_messages(ep.org_chart, ep.artifacts)
            try:
                raw_text, pt, ct, lat = call_chat_completion(
                    msgs,
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="",
                    model=served_model,
                    max_tokens=4096,
                    temperature=0.0,
                    seed=42,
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
                "run_name": ext_name,
                "model": served_model,
                "raw_output": raw_text,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "latency_s": lat,
                "verification": ver,
            }

        with ThreadPoolExecutor(max_workers=8) as pool:
            for fut in as_completed([pool.submit(_eval_one_ext, ep) for ep in ext_eps]):
                rec = fut.result()
                records_by_id[rec["episode_id"]] = rec
        ordered = [records_by_id[ep.episode_id] for ep in ext_eps]
        det_summary = {
            "run_name": ext_name,
            "model_family": "ministral3",
            "model": served_model,
            "model_source": model_path,
            "lora_path": "",
            "gpu_after_eval": _query_nvidia_smi(),
            **aggregate_external_deterministic(ordered),
        }
        ext_out = Path(f"/mnt/halo/evals/{ext_name}")
        ext_out.mkdir(parents=True, exist_ok=True)
        (ext_out / f"preds_{ext_name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ordered))
        (ext_out / f"det_{ext_name}.json").write_text(json.dumps(det_summary, indent=2) + "\n")

        _run_etl_eval(
            episodes_path=Path("/mnt/halo/eval_data/eval_unseen_episodes.jsonl"),
            run_name=f"{run_prefix}-unseen",
            served_model=served_model,
            model_source=model_path,
            lora_path="",
            model_family="ministral3",
            quantization="",
            seeds=[42, 43, 44],
        )

        gen_name = f"{run_prefix}-general"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from ontology_etl.eval_general import evaluate_general_benchmarks, load_hf_general_slices

        gsm_rows, mmlu_rows = load_hf_general_slices(gsm8k_limit=100, mmlu_per_category=10)
        gen_summary, gsm_recs, mmlu_recs = evaluate_general_benchmarks(
            base_url="http://127.0.0.1:8000/v1",
            api_key="",
            model=served_model,
            gsm8k_rows=gsm_rows,
            mmlu_pro_rows=mmlu_rows,
            workers=16,
            max_tokens=1024,
            temperature=0.0,
            seed=42,
        )
        gen_summary.update(
            {
                "run_name": gen_name,
                "model_family": "ministral3",
                "model_source": model_path,
                "lora_path": "",
                "gpu_after_eval": _query_nvidia_smi(),
            }
        )
        gen_out = Path(f"/mnt/halo/evals/{gen_name}")
        gen_out.mkdir(parents=True, exist_ok=True)
        (gen_out / "summary.json").write_text(json.dumps(gen_summary, indent=2) + "\n")
        (gen_out / "predictions_gsm8k.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gsm_recs))
        (gen_out / "predictions_mmlu_pro.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mmlu_recs))


def main() -> None:
    parser = argparse.ArgumentParser(description="HF Jobs worker for Halo Ontology ETL")
    parser.add_argument(
        "--worker",
        required=True,
        choices=[
            "merge_30b",
            "merge_stage2_30b",
            "upload_dir",
            "eval_30b_suite",
            "bench_l40s_fp8",
            "train_sft_8b",
            "sample_grpo_8b",
            "train_grpo_8b",
            "eval_8b_suite",
        ],
    )
    parser.add_argument("--adapter-dir", default="")
    parser.add_argument("--merged-dir", default="")
    parser.add_argument("--source-dir", default="")
    parser.add_argument("--base-hub-repo", default="")
    parser.add_argument("--replace-base-hub-repo", action="store_true")
    parser.add_argument("--hub-model-id", default="")
    parser.add_argument("--dataset-repo", default="")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--episodes-path", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--run-prefix", default="stress-sft-muse-glimmer-30b-v3")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    if args.worker == "merge_30b":
        _worker_merge_30b(args.adapter_dir, args.merged_dir, args.hub_model_id)
    elif args.worker == "merge_stage2_30b":
        _worker_merge_stage2_30b(
            args.base_hub_repo,
            args.adapter_dir,
            args.hub_model_id,
            replace_base_hub_repo=args.replace_base_hub_repo,
        )
    elif args.worker == "upload_dir":
        _worker_upload_dir(args.source_dir, args.hub_model_id)
    elif args.worker == "eval_30b_suite":
        _worker_eval_30b_suite(args.model_path, args.lora_path, args.run_prefix)
    elif args.worker == "bench_l40s_fp8":
        _worker_bench_l40s_fp8(args.model_path, limit=args.limit)
    elif args.worker == "train_sft_8b":
        _worker_train_sft_8b(args.dataset_repo, args.run_name, args.hub_model_id)
    elif args.worker == "sample_grpo_8b":
        _worker_sample_grpo_8b(args.model_path, args.dataset_name, args.episodes_path)
    elif args.worker == "train_grpo_8b":
        _worker_train_grpo_8b(args.model_path, args.dataset_name, args.run_name, args.hub_model_id)
    elif args.worker == "eval_8b_suite":
        _worker_eval_8b_suite(args.model_path, args.run_prefix)


if __name__ == "__main__":
    main()

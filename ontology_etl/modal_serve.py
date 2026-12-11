"""Scale-to-zero OpenAI-compatible Modal vLLM server for live Stage-2 GRPO v3 inference.

Deploy:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/modal deploy ontology_etl/modal_serve.py
"""

from __future__ import annotations

import os
import subprocess

import modal

from ontology_etl.modal_eval import image, volume

SERVED_MODEL_NAME = "ministral3-8b-sovereign-ontology-grpo-v3"
LEGACY_SERVED_MODEL_ALIASES = (
    "ministral3-8b-sovereign-ontology-grpo-v2",
    "ministral3-8b-sovereign-ontology-sft-v1",
)
LEGACY_SERVED_MODEL_ALIAS = LEGACY_SERVED_MODEL_ALIASES[0]
MODEL_PATH = "/mnt/halo/merged/grpo-ministral3-8b-v3"

app = modal.App("halo-ontology-serve")


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("modal-serve-secret"),
    ],
    scaledown_window=300,
    min_containers=0,
    max_containers=1,
    timeout=10 * 60,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=600)
def serve_vllm() -> None:
    """Launch OpenAI-compatible vLLM serving merged Stage-2 SFT + Offline GRPO v3 weights on L40S."""
    api_key = os.environ.get("VLLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("VLLM_API_KEY must be set via modal-serve-secret")

    cmd = [
        "vllm",
        "serve",
        MODEL_PATH,
        "--served-model-name",
        SERVED_MODEL_NAME,
        *LEGACY_SERVED_MODEL_ALIASES,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--max-model-len",
        "12288",
        "--enable-prefix-caching",
        "--gpu-memory-utilization",
        "0.90",
        "--api-key",
        api_key,
    ]
    subprocess.Popen(cmd)

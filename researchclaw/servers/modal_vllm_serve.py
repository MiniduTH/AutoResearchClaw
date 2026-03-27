"""Modal GPU vLLM serve endpoint for ResearchClaw.

Deploys a vLLM-backed OpenAI-compatible HTTP server on Modal's GPU
infrastructure. Used as the GPU fallback in the LLM chain:

    Ollama → primary chain → Gemini → Groq → **Modal GPU (this)**

Quick start
-----------
1. Authenticate::

    modal token set --token-id ak-... --token-secret as-...

2. Deploy (takes ~5 min on first run; model is cached on the volume)::

    modal deploy researchclaw/servers/modal_vllm_serve.py

3. Note the serve URL printed after deploy, then set in config.arc.yaml::

    llm:
      modal_serve_url: "https://WORKSPACE--researchclaw-vllm-serve.modal.run/v1"
      modal_fallback_model: "meta-llama/Llama-3.3-70B-Instruct"

   Or via environment variables::

    export MODAL_SERVE_URL="https://..."
    export MODAL_TOKEN_ID="ak-..."
    export MODAL_TOKEN_SECRET="as-..."

Configuration
-------------
- MODEL_ID     : HuggingFace model ID to serve (default: Llama-3.3-70B-Instruct)
- GPU_TYPE     : Modal GPU class — "A10G" | "A100" | "H100" (default: A10G)
- GPU_COUNT    : Number of GPUs (default: 1; use 2+ for 70B+ models)
- MAX_MODEL_LEN: vLLM max context window (default: 8192)
- CONTAINER_IDLE_TIMEOUT: Seconds before GPU container sleeps (default: 300)

Requirements
------------
``modal`` must be installed: pip install modal
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Configuration — override via environment variables before deploying
# ---------------------------------------------------------------------------

MODEL_ID: str = os.environ.get(
    "MODAL_VLLM_MODEL", "Qwen/Qwen2.5-14B-Instruct"
)
GPU_TYPE: str = os.environ.get("MODAL_VLLM_GPU", "A10G")
GPU_COUNT: int = int(os.environ.get("MODAL_VLLM_GPU_COUNT", "1"))
MAX_MODEL_LEN: int = int(os.environ.get("MODAL_VLLM_MAX_LEN", "8192"))
CONTAINER_IDLE_TIMEOUT: int = int(os.environ.get("MODAL_VLLM_IDLE_TIMEOUT", "300"))
HF_TOKEN: str = os.environ.get("HF_TOKEN", "")  # Required for gated models

# Model cache path — computed once here so serve() and download_model() share it
_MODEL_DIR = "/model-cache"
MODEL_DIR_PATH: str = f"{_MODEL_DIR}/{MODEL_ID.replace('/', '--')}"

# ---------------------------------------------------------------------------
# Modal app definition
# ---------------------------------------------------------------------------

try:
    import modal
except ImportError as _exc:
    raise ImportError(
        "modal package not found. Install it with: pip install modal"
    ) from _exc

# Persistent volume to cache downloaded model weights across restarts
_model_volume = modal.Volume.from_name(
    "researchclaw-model-cache", create_if_missing=True
)

_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.6.0",
        "huggingface_hub[hf_transfer]>=0.23",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App("researchclaw-vllm")


@app.function(
    image=_image,
    gpu=f"{GPU_TYPE}:{GPU_COUNT}",
    volumes={_MODEL_DIR: _model_volume},
    timeout=3600,
    secrets=(
        [modal.Secret.from_dict({"HF_TOKEN": HF_TOKEN})] if HF_TOKEN else []
    ),
    scaledown_window=CONTAINER_IDLE_TIMEOUT,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=600)
def serve() -> None:
    """Start a vLLM OpenAI-compatible server using `vllm serve`.

    Uses @modal.web_server which launches a subprocess and proxies HTTP to it.
    This avoids any dependency on vLLM's internal Python API (which changes
    frequently) — we just call the stable `vllm serve` CLI instead.

    Served at:
        https://WORKSPACE--researchclaw-vllm-serve.modal.run
    The ResearchClaw client appends /v1 to this URL.
    """
    import subprocess
    import sys

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL_DIR_PATH,
        "--host", "0.0.0.0",
        "--port", "8000",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--tensor-parallel-size", str(GPU_COUNT),
        "--gpu-memory-utilization", "0.90",
        "--served-model-name", MODEL_ID,
        "--trust-remote-code",
        "--disable-log-requests",
        "--enforce-eager",  # Skip CUDA graph capture — faster cold start
    ]
    subprocess.Popen(cmd)


@app.function(
    image=_image,
    volumes={_MODEL_DIR: _model_volume},
    timeout=3600,
    secrets=(
        [modal.Secret.from_dict({"HF_TOKEN": HF_TOKEN})] if HF_TOKEN else []
    ),
)
def download_model() -> None:
    """Pre-download model weights to the persistent volume.

    Run once before deploying the serve function::

        modal run researchclaw/servers/modal_vllm_serve.py::download_model
    """
    from huggingface_hub import snapshot_download

    model_path = f"{_MODEL_DIR}/{MODEL_ID.replace('/', '--')}"
    print(f"Downloading {MODEL_ID} → {model_path}")
    snapshot_download(
        MODEL_ID,
        local_dir=model_path,
        token=HF_TOKEN or None,
        ignore_patterns=["*.pt", "*.bin"],  # Prefer safetensors
    )
    _model_volume.commit()
    print(f"Model cached at {model_path}")




if __name__ == "__main__":
    # Convenience: run `python modal_vllm_serve.py` to download then deploy
    import subprocess
    import sys

    print(f"Downloading model {MODEL_ID} ...")
    subprocess.run(
        [sys.executable, "-m", "modal", "run",
         __file__ + "::download_model"],
        check=True,
    )
    print("Deploying serve endpoint ...")
    subprocess.run(
        [sys.executable, "-m", "modal", "deploy", __file__],
        check=True,
    )

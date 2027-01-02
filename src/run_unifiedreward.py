import subprocess

import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm>=0.17.0",
        "huggingface_hub",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})  # faster model downloads
)

MODEL_NAME = "CodeGoat24/UnifiedReward-2.0-qwen35-4b"
MODEL_REVISION = "a1cb85ca3dd2c65ff561cc1d8fd66e6830c5ab30"  # avoid nasty surprises when repos update!
FAST_BOOT = False

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("vllm-judge")

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000
ROUTING_REGION = "us-west"


@app.server(
    image=vllm_image,
    gpu=f"H100:{N_GPU}",
    scaledown_window=900,  # how long should we stay up with no requests?
    startup_timeout=10 * MINUTES,  # how long should we wait for container start?
    target_concurrency=1,  # how many requests can one replica handle? tune carefully!
    port=VLLM_PORT,
    routing_region=ROUTING_REGION,
    unauthenticated=True,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
class Server:
    @modal.enter()
    def startup(self) -> None:
        cmd = [
            "vllm",
            "serve",
            MODEL_NAME,
            "--default-chat-template-kwargs",
            '{"enable_thinking": false}',
            "--uvicorn-log-level=info",
            "--revision",
            MODEL_REVISION,
            "--served-model-name",
            MODEL_NAME,
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
        ]

        # enforce-eager disables both Torch compilation and CUDA graph capture
        # default is no-enforce-eager. see the --compilation-config flag for tighter control
        cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]

        # assume multiple GPUs are for splitting up large matrix multiplications
        cmd += ["--tensor-parallel-size", str(N_GPU)]

        print(cmd)

        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()

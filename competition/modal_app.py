"""Run Plan B's remaining jobs (B5 offline GRPO, B6 evals) on Modal instead of Hugging Face Jobs.

Same images, same scripts, same paths as the HF Jobs runs: the Modal Volume `halo-runs` is mounted at /outputs (where
the HF bucket was), and competition/{configs,train,eval,data} at /cfg, /train, /eval, /data. Follows
human-docs/modal.md (Volumes v2, .entrypoint([]), commit before returning).

  # one-time
  modal secret create huggingface-secret HF_TOKEN=$HF_TOKEN
  modal volume create --version=2 halo-runs
  modal volume put halo-runs <local grpo_train.jsonl> /rollouts/B5-sft-1500x4/scored/grpo_train.jsonl

  # B5: offline GRPO on 8x H200; weights stay on the Volume under /outputs/train/<name>/model
  modal run --detach competition/modal_app.py::train --stage grpo \
      --config /cfg/grpo-offline-b5-sft-ep8.yaml --logdir /outputs/train/B5-grpo-r3 \
      --repo kramadhariprashant/Nemotron-3.5-Lightning-Base-Halo-GRPO

  # B6: official eval (lm-eval) or length eval of a model on 1x H200
  modal run --detach competition/modal_app.py::evaluate --kind full \
      --model /outputs/train/B5-grpo-r3/model --out /outputs/evals/B6-grpo-full --seeds 1234,1235,1236
"""

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HALO_IN_CONTAINER": "1",
    "WEIGHTS_TO": "volume",  # run_train.sh: copy the checkpoint to <logdir>/model on the Volume first
    "HUB_PUBLIC": "1",  # then publish to a PUBLIC Hub repo (public repos do not use the private storage quota)
}


def _image(tag: str) -> modal.Image:
    # The vLLM image ships only `python3`; Modal looks for `python` to find the image's interpreter.
    img = (modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{tag}").entrypoint([])
           .run_commands("command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python")
           .env(ENV))
    if tag.startswith("vllm"):
        # Modal's runtime does not reach this image's interpreter (its sys.path is set by the image), so install the
        # client here, pinned to every version the image already holds: only new packages are added.
        img = img.run_commands("python3 -m pip freeze > /tmp/pins.txt && "
                               f"python3 -m pip install -c /tmp/pins.txt 'modal=={modal.__version__}'")
    for d in ("configs", "train", "eval", "data"):
        img = img.add_local_dir(HERE / d, f"/{'cfg' if d == 'configs' else d}")
    return img


app = modal.App("halo-plan-b")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
train_image = _image("hopper-1.3.0")
eval_image = _image("vllm-0.32.0-1.3.0")


def _run(cmd: list[str]) -> int:
    print("==", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    volume.commit()
    return rc


@app.function(image=train_image, gpu="H200:8", volumes={"/outputs": volume}, secrets=[hf_secret],
              timeout=90 * 60, ephemeral_disk=800 * 1024)
def train(stage: str, config: str, logdir: str, repo: str = "-") -> int:
    return _run(["bash", "/train/run_train.sh", stage, config, repo, logdir])


@app.function(image=eval_image, gpu="H200", volumes={"/outputs": volume}, secrets=[hf_secret],
              timeout=120 * 60, ephemeral_disk=512 * 1024)
def evaluate(kind: str, model: str, out: str, seeds: str = "1234", limit: str = "all") -> int:
    if kind == "full":
        return _run(["bash", "/eval/run_eval.sh", model, out, limit, seeds])
    if kind == "length":
        return _run(["bash", "/eval/run_length_eval.sh", model, out])
    raise SystemExit(f"unknown kind {kind}")


@app.function(image=train_image, volumes={"/outputs": volume}, timeout=10 * 60)
def check() -> None:
    """CPU-only smoke test (cents): image pulls, mounts, Volume, and the data GRPO reads are all there."""
    for p in ("/workspace/scripts/training/grpo/offline.py", "/cfg/grpo-offline-b5-sft-ep8.yaml",
              "/train/run_train.sh", "/outputs/rollouts/B5-sft-1500x4/scored/grpo_train.jsonl"):
        print(("OK  " if Path(p).exists() else "MISSING ") + p, flush=True)
    subprocess.run(["df", "-h", "/", "/tmp", "/outputs"])

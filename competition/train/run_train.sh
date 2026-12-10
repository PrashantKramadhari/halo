#!/usr/bin/env bash
# Train one stage with Halo on an 8-GPU node, keep the small run files (trainer_state.json, config, log) in the
# bucket, and publish the last checkpoint to a private HF model repo; if that fails or no repo is given ("-"), to the
# bucket under <logdir>/model. Both are blocking uploads checked file by file; the job fails if neither is complete.
#   bash run_train.sh <sft|grpo> <config.yaml> <hf repo id or -> <bucket dir for logs, under /outputs>
# Runs in public.ecr.aws/whitecircle/halo:hopper-1.3.0 (Halo at /workspace); HF_TOKEN must be set.
set -euo pipefail
STAGE="$1"; CONFIG="$2"; REPO="$3"; LOGDIR="$4"
BUCKET_DIR="hf://buckets/kramadhariprashant/halo-runs/${LOGDIR#/outputs/}/model"
case "$STAGE" in
  sft)  SCRIPT=scripts/training/sft.py ;;
  grpo) SCRIPT=scripts/training/grpo/offline.py ;;
  distill) SCRIPT=scripts/training/distillation/teacher_distill.py ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
OUT=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CONFIG")

cd /workspace
mkdir -p "$LOGDIR"
echo "== disk"; df -h / /tmp | tee "$LOGDIR/disk.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

echo "== train: $SCRIPT $CONFIG"
torchrun --nproc_per_node=8 "$SCRIPT" "$CONFIG" 2>&1 | tee "$LOGDIR/train.log"

CKPT=$(ls -d "$OUT"/checkpoint-* | sort -V | tail -1)
echo "== last checkpoint: $CKPT"; ls -la "$CKPT"; du -sh "$CKPT"
# A model trained from a checkpoint that ships no chat template (the Base model) takes the config's, so the export
# serves and evaluates on its own.
TEMPLATE=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1])).get('chat_template') or '')" "$CONFIG")
if [ -n "$TEMPLATE" ] && [ -f "$TEMPLATE" ] && [ ! -f "$CKPT/chat_template.jinja" ]; then
  cp "$TEMPLATE" "$CKPT/chat_template.jinja"; echo "== added chat_template.jinja from $TEMPLATE"
fi
cp "$CONFIG" "$LOGDIR/"
cp "$CKPT"/trainer_state.json "$LOGDIR/" 2>/dev/null || true

# On Modal (WEIGHTS_TO=volume) the checkpoint is copied onto the mounted Volume, which modal_app.py commits before
# the function returns, so nothing is lost when the job ends.
if [ "${WEIGHTS_TO:-}" = "volume" ]; then
  echo "== copy weights to $LOGDIR/model"
  mkdir -p "$LOGDIR/model"
  for f in "$CKPT"/*; do
    case "$(basename "$f")" in optimizer*|scheduler*|rng_state*|global_step*) continue ;; esac
    cp -r "$f" "$LOGDIR/model/"
  done
  ls -la "$LOGDIR/model"; du -sh "$LOGDIR/model"
  if [ "$REPO" = "-" ]; then echo "== done"; exit 0; fi
fi

# Publish with a blocking upload, then check every file arrived: a copy into the mounted bucket returns before the
# mount has uploaded it, and the job can end first (B3 run 2 lost 11 of 13 shards that way).
echo "== upload weights"
python - "$CKPT" "$REPO" "$BUCKET_DIR" <<'EOF2'
import os, subprocess, sys
from huggingface_hub import HfApi
ckpt, repo, bucket_dir = sys.argv[1:4]
skip = ("optimizer", "scheduler", "rng_state", "global_step")
local = {f: os.path.getsize(os.path.join(ckpt, f)) for f in os.listdir(ckpt)
         if os.path.isfile(os.path.join(ckpt, f)) and not f.startswith(skip)}
api = HfApi()
if repo != "-":
    try:
        api.create_repo(repo, private=os.environ.get("HUB_PUBLIC") != "1", exist_ok=True, repo_type="model")
        api.upload_large_folder(folder_path=ckpt, repo_id=repo, repo_type="model",
                                ignore_patterns=[p + "*" for p in skip])
        remote = {s.rfilename: s.size for s in api.model_info(repo, files_metadata=True).siblings}
        missing = [f for f, n in local.items() if remote.get(f) != n]
        if not missing:
            print(f"== verified {len(local)} files in {repo}"); sys.exit(0)
        print("== Hub copy incomplete:", missing)
        if os.environ.get("WEIGHTS_TO") == "volume": sys.exit(1)
    except Exception as e:
        print("== Hub upload failed:", repr(e)[:500])
        if os.environ.get("WEIGHTS_TO") == "volume": sys.exit("== weights are safe on the Volume; upload from there")
print(f"== uploading to bucket {bucket_dir}")
stage = "/tmp/publish"; os.makedirs(stage, exist_ok=True)
for f in local: os.link(os.path.join(ckpt, f), os.path.join(stage, f))
subprocess.run(["hf", "buckets", "sync", stage, bucket_dir], check=True)
out = subprocess.run(["hf", "buckets", "ls", bucket_dir.removeprefix("hf://buckets/")], check=True,
                     capture_output=True, text=True).stdout
remote = {l.split()[-1].rsplit("/", 1)[-1]: int(l.split()[0]) for l in out.splitlines() if l.split() and l.split()[0].isdigit()}
missing = [f for f, n in local.items() if remote.get(f) != n]
if missing:
    sys.exit(f"== bucket copy incomplete: {missing}")
print(f"== verified {len(local)} files in {bucket_dir}")
EOF2
echo "== done"

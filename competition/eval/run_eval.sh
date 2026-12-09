#!/usr/bin/env bash
# Score one model with vLLM + lm-evaluation-harness, inside one job on 1x H200.
#
#   bash run_eval.sh <model-id-or-path> <output-dir> [limit] [seeds]
#
#   model   Hub ID or local path, e.g. nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
#   output  where results go: <output>/seed<seed>/{math,if}/..., e.g. /outputs/evals/base
#   limit   items per benchmark (default and "all": every item). Use 200 for a cheap first look.
#   seeds   comma-separated sampling seeds, run one after another on one server (default 1234)
#
# Two lm-eval calls per seed: MATH_TASKS with SYSTEM_INSTRUCTION (ask for a boxed final answer, so the scorer reads
# what the model meant), and IF_TASKS without it (an extra instruction would interfere with IFEval's own rules).
#
# Settings held fixed for base, SFT and final (see the run log, Step 2):
#   reasoning ON (the chat template's default, enable_thinking=True),
#   temperature 1.0, top_p 0.95 (the model card's recommendation),
#   zero-shot with the chat template, max_gen_toks 28000 (room to reason; the
#   reasoning parser strips the <think> part, so only the final answer is scored).
#
# Chat template: chat_template.jinja next to this script (Lightning's own, byte for byte) is passed to vLLM for every
# model, so the pre-trained-only Base model, which ships none, and every trained model are prompted identically.
#
# Runs in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

MODEL="${1:?model id or path}"
OUT="${2:?output dir}"
LIMIT="${3:-}"
SEEDS="${4:-1234}"
MATH_TASKS="${MATH_TASKS:-minerva_math500,aime24,aime25}"
IF_TASKS="${IF_TASKS:-ifeval}"
DEFAULT_INSTRUCTION='Please reason step by step, and put your final answer within \boxed{}.'
SYSTEM_INSTRUCTION="${SYSTEM_INSTRUCTION:-$DEFAULT_INSTRUCTION}"
LM_EVAL_VERSION="0.4.13"
PORT=8000

mkdir -p "$OUT"

echo "== [1/4] start vLLM: $MODEL"
# Flags: Halo's Nemotron-H doc (agent-docs/models/nemotron-h.md) + model card.
vllm serve "$MODEL" \
  --served-model-name model \
  --chat-template "$HERE/chat_template.jinja" \
  --port "$PORT" \
  --trust-remote-code \
  --mamba-ssm-cache-dtype float32 \
  --reasoning-parser nemotron_v3 \
  --max-model-len 32768 \
  --max-num-seqs 256 \
  --enable-prefix-caching \
  > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "== [2/4] install lm-eval $LM_EVAL_VERSION in its own venv (keeps vLLM's packages untouched)"
python3 -m venv /tmp/lmeval
/tmp/lmeval/bin/pip install -q "lm-eval[api,ifeval,math]==$LM_EVAL_VERSION"

echo "== [3/4] wait for vLLM to load the model (download ~66 GB + load)"
for i in $(seq 1 180); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:$PORT/health', timeout=2)" 2>/dev/null; then
    echo "vLLM ready after ~$((i * 10)) s"; break
  fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died:"; tail -50 "$OUT/vllm.log"; exit 1; fi
  sleep 10
done

LIMIT_ARG=()
[ -n "$LIMIT" ] && [ "$LIMIT" != all ] && LIMIT_ARG=(--limit "$LIMIT")
run_lm_eval() {  # <tasks> <out> <seed> [extra args...]
  local tasks="$1" out="$2" seed="$3"; shift 3
  # The model tokenizer is only used to count tokens client-side; vLLM applies the chat template.
  # timeout: lm-eval's 300 s default cancels long reasoning (AIME) and retries from scratch.
  /tmp/lmeval/bin/lm_eval \
    --model local-chat-completions \
    --model_args "model=model,base_url=http://localhost:$PORT/v1/chat/completions,num_concurrent=128,max_retries=3,timeout=3600,tokenized_requests=False,tokenizer_backend=None" \
    --apply_chat_template \
    --tasks "$tasks" \
    --num_fewshot 0 \
    --gen_kwargs "do_sample=true,temperature=1.0,top_p=0.95,max_gen_toks=28000,until=<|im_end|>" \
    --seed "$seed" \
    "${LIMIT_ARG[@]}" \
    --log_samples \
    --output_path "$out" "$@"
}

for SEED in ${SEEDS//,/ }; do
  echo "== [4/4] seed $SEED: maths ($MATH_TASKS, boxed-answer instruction), then $IF_TASKS (limit=${LIMIT:-all})"
  [ -n "$MATH_TASKS" ] && run_lm_eval "$MATH_TASKS" "$OUT/seed$SEED/math" "$SEED" --system_instruction "$SYSTEM_INSTRUCTION"
  [ -n "$IF_TASKS" ] && run_lm_eval "$IF_TASKS" "$OUT/seed$SEED/if" "$SEED"
done

echo "== done; results in $OUT"
find "$OUT" -name 'results_*.json' -print

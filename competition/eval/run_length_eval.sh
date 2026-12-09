#!/usr/bin/env bash
# Accuracy AND length of one model, in one job on 1x H200: gen_eval.py samples answers with vLLM (whole generation,
# token count, stop reason kept), then score_eval.py grades them with lm-eval 0.4.13's own scoring functions.
#
#   bash run_length_eval.sh <model-id-or-path> <output-dir> [samples] [seed] [max_tokens]
#
#   samples     answers per prompt per task (default aime24=8,aime25=8,minerva_math500=2,ifeval=2)
#   max_tokens  generation cap (default 28000, as run_eval.sh); lower it for a "thinking cap" baseline
# Prompts: eval_prompts.jsonl next to this script (prepare_eval_prompts.py; same prompts lm-eval builds).
# Runs in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${1:?model id or path}"
OUT="${2:?output dir}"
SAMPLES="${3:-aime24=8,aime25=8,minerva_math500=2,ifeval=2}"
SEED="${4:-1234}"
MAX_TOKENS="${5:-28000}"
LM_EVAL_VERSION="0.4.13"
mkdir -p "$OUT"

echo "== [1/3] install lm-eval $LM_EVAL_VERSION in its own venv, in the background (keeps vLLM's packages untouched)"
( python3 -m venv /tmp/lmeval && /tmp/lmeval/bin/pip install -q "lm-eval[ifeval,math]==$LM_EVAL_VERSION" \
  && /tmp/lmeval/bin/python -c "import nltk; nltk.download('punkt_tab', download_dir='/root/nltk_data')" ) \
  > "$OUT/lmeval_install.log" 2>&1 &
INSTALL_PID=$!

echo "== [2/3] generate: $MODEL, samples $SAMPLES, seed $SEED, max_tokens $MAX_TOKENS"
python3 "$HERE/gen_eval.py" --model "$MODEL" --prompts "$HERE/eval_prompts.jsonl" --output_dir "$OUT" \
  --samples "$SAMPLES" --seed "$SEED" --max_tokens "$MAX_TOKENS" 2>&1 | tee "$OUT/gen.log"

echo "== [3/3] score"
wait "$INSTALL_PID" || { cat "$OUT/lmeval_install.log"; exit 1; }
NLTK_DATA=/root/nltk_data /tmp/lmeval/bin/python -I "$HERE/score_eval.py" "$OUT" "$OUT/summary.json" 2>&1 \
  | tee "$OUT/score.log"
echo "== done; summary in $OUT/summary.json"

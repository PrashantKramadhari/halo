"""Build Plan B's SFT set for the pre-trained-only Base model: NVIDIA maths and instruction-following/chat traces plus
our own Step 6 rows, every row rendered with Lightning's chat template, at most --max_tokens long, decontaminated.

Sources (read straight from the Hub, no full download):
  maths   nvidia/Nemotron-SFT-Math-v4, subset "cot" (no tools); one user turn, reasoning in `reasoning_content`
  IF/chat nvidia/Nemotron-SFT-Instruction-Following-Chat-v4: response-length control, multi-turn instruction
          following, chat; each conversation cut after its last turn marked for training (train_turns_mask), and
          the SFT config trains only that last assistant turn (train_on_last_assistant_only)
  ours    Step 6's sft.jsonl: Lightning's own shortest right answers, its "<think>…</think>" moved to reasoning_content
Decontamination: a row is dropped when any user turn shares a 13-gram (or the whole text) with IFEval, MATH-500,
GSM8K, AIME 2024 or AIME 2025 (prepare_prompts.py's rule). Output: <out>/sft_base.jsonl {id, source, messages}
and <out>/stats.json.
    python build_base_sft.py --ours sft_16k.jsonl --out <dir>
"""

import argparse
import json
import os
import random
import statistics

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfFileSystem
from prepare_prompts import build_eval_index, is_contaminated, ngrams, words
from transformers import AutoTokenizer

TOKENIZER = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"  # byte-identical to the Base model's
MATH_REPO = "datasets/nvidia/Nemotron-SFT-Math-v4/data"
IF_REPO = "datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v4/data"
IF_SPLITS = ("instruction_following_for_response_length_control", "multi_turn_instruction_following", "chat")
CHARS_PER_TOKEN_CEILING = 5.0  # skip tokenizing a row whose text cannot fit even at 5 characters per token


def clean(message: dict) -> dict:
    out = {"role": message["role"], "content": message.get("content") or ""}
    if message.get("reasoning_content"):
        out["reasoning_content"] = message["reasoning_content"].strip()
    return out


def eval_index() -> tuple[set, set]:
    grams, exact = build_eval_index()
    for path, split, key in (("Maxwell-Jia/AIME_2024", "train", "Problem"), ("math-ai/aime25", "test", "problem")):
        for row in load_dataset(path, split=split):
            grams |= ngrams(row[key])
            exact.add(" ".join(words(row[key])))
    return grams, exact


class Budget:
    """Keeps rows that fit the token limit and are clean, counting why the others were dropped."""

    def __init__(self, tok, max_tokens: int, grams: set, exact: set):
        self.tok, self.max_tokens, self.grams, self.exact = tok, max_tokens, grams, exact
        self.stats: dict[str, dict] = {}

    def offer(self, source: str, row_id: str, messages: list[dict]) -> dict | None:
        s = self.stats.setdefault(source, {"seen": 0, "contaminated": 0, "too_long": 0, "kept": 0, "tokens": []})
        s["seen"] += 1
        if any(m["role"] == "user" and is_contaminated(m["content"], self.grams, self.exact) for m in messages):
            s["contaminated"] += 1
            return None
        chars = sum(len(m["content"]) + len(m.get("reasoning_content", "")) for m in messages)
        if chars > self.max_tokens * CHARS_PER_TOKEN_CEILING:
            s["too_long"] += 1
            return None
        n = len(self.tok.apply_chat_template(messages, tokenize=True))
        if n > self.max_tokens:
            s["too_long"] += 1
            return None
        s["kept"] += 1
        s["tokens"].append(n)
        return {"id": row_id, "source": source, "messages": messages}


def maths(fs, budget: Budget, want: int, rng: random.Random) -> list[dict]:
    kept = []
    shards = sorted(p for p in fs.ls(MATH_REPO, detail=False) if p.endswith(".parquet"))
    rng.shuffle(shards)
    for shard in shards:
        rows = pq.read_table(fs.open(shard, "rb"), columns=["uuid", "messages", "tools", "subset"]).to_pylist()
        rng.shuffle(rows)
        for r in rows:
            if r["subset"] != "cot" or r["tools"] or any(m.get("tool_calls") for m in r["messages"]):
                continue
            row = budget.offer("math", r["uuid"], [clean(m) for m in r["messages"]])
            if row:
                kept.append(row)
                if len(kept) == want:
                    return kept
    return kept


def instruction_following(fs, budget: Budget, split: str, want: int) -> list[dict]:
    kept = []
    with fs.open(f"{IF_REPO}/{split}.jsonl", "r") as f:
        for line in f:
            r = json.loads(line)
            mask = r["metadata"]["train_turns_mask"]
            trained = [i for i, on in enumerate(mask) if on]
            if not trained or r["messages"][trained[-1]]["role"] != "assistant":
                continue
            messages = [clean(m) for m in r["messages"][: trained[-1] + 1]]
            if messages[0]["role"] == "system" and not messages[0]["content"]:
                messages = messages[1:]  # the template writes an empty system turn by itself
            row = budget.offer(split, r["uuid"], messages)
            if row:
                kept.append(row)
                if len(kept) == want:
                    break
    return kept


def ours(path: str, budget: Budget) -> list[dict]:
    kept = []
    for line in open(path):
        r = json.loads(line)
        user, answer = r["messages"][0], r["messages"][-1]["content"]
        thinking, _, reply = answer.removeprefix("<think>").partition("</think>")
        messages = [clean(user), {"role": "assistant", "content": reply.strip(), "reasoning_content": thinking.strip()}]
        row = budget.offer("ours", r["id"], messages)
        if row:
            kept.append(row)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--math", type=int, default=15000)
    parser.add_argument("--if_each", type=int, default=5000, help="rows from each of the three IF/chat splits")
    parser.add_argument("--max_tokens", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    budget = Budget(tok, args.max_tokens, *eval_index())
    fs = HfFileSystem()
    rows = maths(fs, budget, args.math, rng)
    for split in IF_SPLITS:
        rows += instruction_following(fs, budget, split, args.if_each)
    rows += ours(args.ours, budget)
    rng.shuffle(rows)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sft_base.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {}
    for source, s in budget.stats.items():
        t = s.pop("tokens")
        report[source] = {**s, "total_tokens": sum(t), "mean_tokens": round(statistics.mean(t)) if t else 0,
                          "median_tokens": round(statistics.median(t)) if t else 0}
    report["all"] = {"rows": len(rows), "total_tokens": sum(v["total_tokens"] for v in report.values())}
    json.dump(report, open(os.path.join(args.out, "stats.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

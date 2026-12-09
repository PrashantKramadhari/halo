"""Sample training prompts for rollouts: RLVR-IFeval and DAPO-Math, decontaminated against the eval sets.

Writes one JSONL row per prompt: {id, source, messages, ground_truth}. Runs on CPU (any host with `datasets`).
Decontamination drops a prompt that shares any 13-gram (lowercased word tokens) with an eval item, or matches
one exactly; for RLVR-IFeval only the base prompt counts, since its constraint sentences are IFEval's templates.
"""

import argparse
import json
import random
import re

from datasets import load_dataset

MATH_INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
NGRAM = 13


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(text: str) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i : i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def build_eval_index() -> tuple[set, set]:
    texts = [r["prompt"] for r in load_dataset("google/IFEval", split="train")]
    texts += [r["problem"] for r in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    texts += [r["question"] for r in load_dataset("openai/gsm8k", "main", split="test")]
    grams, exact = set(), set()
    for t in texts:
        grams |= ngrams(t)
        exact.add(" ".join(words(t)))
    return grams, exact


def is_contaminated(text: str, grams: set, exact: set) -> bool:
    return " ".join(words(text)) in exact or not ngrams(text).isdisjoint(grams)


def ifeval_rows(n: int, rng: random.Random, grams: set, exact: set) -> tuple[list[dict], int]:
    ds = load_dataset("allenai/RLVR-IFeval", split="train")
    order = list(range(len(ds)))
    rng.shuffle(order)
    rows, dropped = [], 0
    for i in order:
        r = ds[i]
        content = r["messages"][0]["content"]
        base = content.replace(r["constraint"], "")
        if is_contaminated(base, grams, exact):
            dropped += 1
            continue
        rows.append(
            {
                "id": f"ifeval-{i}",
                "source": "rlvr_ifeval",
                "messages": [{"role": "user", "content": content}],
                "ground_truth": r["ground_truth"],
            }
        )
        if len(rows) == n:
            break
    return rows, dropped


def math_rows(n: int, rng: random.Random, grams: set, exact: set) -> tuple[list[dict], int]:
    ds = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train")
    order = list(range(len(ds)))
    rng.shuffle(order)
    rows, dropped = [], 0
    for i in order:
        r = ds[i]
        if is_contaminated(r["prompt"], grams, exact):
            dropped += 1
            continue
        rows.append(
            {
                "id": f"dapo-{i}",
                "source": "dapo_math",
                # Some DAPO prompts carry "\f" of "\frac" decoded as a form feed (U+000C): restore it.
                "messages": [{"role": "user", "content": r["prompt"].replace("\x0c", "\\f") + MATH_INSTRUCTION}],
                "ground_truth": r["solution"],
            }
        )
        if len(rows) == n:
            break
    return rows, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_ifeval", type=int, required=True)
    parser.add_argument("--n_math", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    grams, exact = build_eval_index()
    if_rows, if_dropped = ifeval_rows(args.n_ifeval, rng, grams, exact)
    m_rows, m_dropped = math_rows(args.n_math, rng, grams, exact)
    rows = if_rows + m_rows
    rng.shuffle(rows)
    with open(args.output, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "ifeval_kept": len(if_rows),
                "ifeval_dropped_contaminated": if_dropped,
                "math_kept": len(m_rows),
                "math_dropped_contaminated": m_dropped,
                "output": args.output,
            }
        )
    )


if __name__ == "__main__":
    main()

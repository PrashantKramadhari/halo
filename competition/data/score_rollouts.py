"""Score gen_rollouts.py output with verifiable rewards and write the SFT and offline-GRPO datasets.

Reward per completion, 1.0 or 0.0, read from the answer after the last "</think>" (none, or a length cut, scores 0):
  dapo_math    math_verify: the answer's parsed expression equals the ground truth.
  rlvr_ifeval  the open-instruct verifier named by ground_truth.func_name (if_functions.py).
Writes:
  offline_grpo.jsonl  {prompt, completions, rewards}: every group, the shape scripts/training/grpo/offline.py reads.
  sft.jsonl           {messages}: the shortest correct completion per prompt with any (rejection-sampling
                      fine-tuning), so SFT teaches the model to reach a right answer with less thinking.
  stats.json          pass rates and counts per source.
A completion's content is "<think>\\n" + the raw text, so template(prompt + completion) extends template(prompt).
"""

import argparse
import glob
import json
import os
from collections import defaultdict

from if_functions import IF_FUNCTIONS_MAP
from math_verify import parse, verify

THINK_OPENER = "<think>\n"
THINK_CLOSER = "</think>"


def final_answer(output: dict) -> str | None:
    if output["finish_reason"] != "stop" or THINK_CLOSER not in output["text"]:
        return None
    return output["text"].split(THINK_CLOSER)[-1].strip()


def score_math(answer: str, ground_truth: str) -> float:
    return float(verify(parse("\\boxed{" + ground_truth + "}"), parse(answer)))


def score_ifeval(answer: str, ground_truth: str) -> float:
    constraint = json.loads(ground_truth)
    func = IF_FUNCTIONS_MAP[constraint.pop("func_name")]
    kwargs = {k: v for k, v in constraint.items() if v is not None}
    try:
        return float(bool(func(answer, **kwargs)))
    except Exception:  # a verifier that cannot read this answer (e.g. langdetect on symbols) means not satisfied
        return 0.0


SCORERS = {"dapo_math": score_math, "rlvr_ifeval": score_ifeval}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory of gen_rollouts.py chunk_*.jsonl files.")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for p in sorted(glob.glob(os.path.join(args.input_dir, "chunk_*.jsonl"))) for line in open(p)]
    os.makedirs(args.output_dir, exist_ok=True)
    stats = defaultdict(lambda: defaultdict(float))
    with (
        open(os.path.join(args.output_dir, "offline_grpo.jsonl"), "w") as grpo_f,
        open(os.path.join(args.output_dir, "sft.jsonl"), "w") as sft_f,
    ):
        for row in rows:
            src = row["source"]
            rewards = []
            for out in row["outputs"]:
                answer = final_answer(out)
                rewards.append(0.0 if answer is None else SCORERS[src](answer, row["ground_truth"]))
            completions = [[{"role": "assistant", "content": THINK_OPENER + o["text"]}] for o in row["outputs"]]
            grpo_f.write(
                json.dumps({"id": row["id"], "prompt": row["messages"], "completions": completions, "rewards": rewards},
                           ensure_ascii=False) + "\n"
            )
            correct = [(o["num_tokens"], c) for c, r, o in zip(completions, rewards, row["outputs"], strict=True)
                       if r == 1.0]
            if correct:
                shortest = min(correct, key=lambda pair: pair[0])
                sft_f.write(json.dumps({"id": row["id"], "messages": row["messages"] + shortest[1]},
                                       ensure_ascii=False) + "\n")
                stats[src]["sft_tokens"] += shortest[0]
                stats[src]["correct_tokens"] += sum(n for n, _ in correct)
                stats[src]["correct_count"] += len(correct)
            s = stats[src]
            s["prompts"] += 1
            s["completions"] += len(rewards)
            s["correct"] += sum(rewards)
            s["truncated"] += sum(o["finish_reason"] == "length" for o in row["outputs"])
            s["tokens"] += sum(o["num_tokens"] for o in row["outputs"])
            s["sft_rows"] += bool(correct)
            s["all_correct"] += all(r == 1.0 for r in rewards)
            s["none_correct"] += not any(rewards)
            s["mixed_groups"] += 0 < sum(rewards) < len(rewards)
    report = {}
    for src, s in stats.items():
        report[src] = {k: int(v) for k, v in s.items()}
        report[src]["pass_rate"] = round(s["correct"] / s["completions"], 4)
        report[src]["mean_tokens"] = round(s["tokens"] / s["completions"])
        report[src]["mean_sft_tokens"] = round(s["sft_tokens"] / max(s["sft_rows"], 1))
        report[src]["mean_correct_tokens"] = round(s["correct_tokens"] / max(s["correct_count"], 1))
    with open(os.path.join(args.output_dir, "stats.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

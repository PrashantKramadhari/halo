"""Plan B, B5-OPD: turn the GRPO v2 training set into conversations for teacher distillation (SFT+GRPO vs SFT+OPD).

Same prompts, same answers, same order as GRPO v2 (grpo_train.jsonl: 427 groups x 4 answers of the SFT model), so the
two runs differ only in the training signal: GRPO pushes whole answers up or down by reward, OPD moves every token of
those answers toward the teacher's distribution (reverse KL). Rewards are dropped: OPD does not read them.

  python competition/data/build_opd_set.py --grpo_set grpo_train.jsonl --output opd_train.jsonl
"""

import argparse
import json
from collections import Counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grpo_set", required=True, help="build_grpo_set.py output (prompt, completions, rewards).")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    stats = Counter()
    with open(args.output, "w") as f:
        for line in open(args.grpo_set):
            row = json.loads(line)
            stats["groups"] += 1
            for completion in row["completions"]:
                # The answer is kept verbatim ("<think>\n...</think>reply"): the chat template renders the last
                # assistant turn's content as is, so the tokens scored are the tokens the SFT model sampled.
                messages = row["prompt"] + completion
                f.write(json.dumps({"messages": messages}) + "\n")
                stats["answers"] += 1
                stats["cut (no </think>)"] += "</think>" not in completion[0]["content"]
    print(dict(stats))


if __name__ == "__main__":
    main()

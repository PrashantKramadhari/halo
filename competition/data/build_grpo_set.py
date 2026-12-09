"""Select offline-GRPO training groups from score_rollouts.py output.

Per group (unless --keep_cut): drop completions cut at the generation limit (no final answer; scoring them 0 would train "think less"
rather than "be right") and completions longer than --max_completion_tokens (they would be truncated in training);
then keep the group only if it still has 2+ completions with differing rewards (a tied group has zero advantage).
--sources limits the prompt sources (Step 7 keeps rlvr_ifeval: on DAPO-Math nearly every finished answer is right,
so its only contrast is "finished" vs "ran out of tokens").
"""

import argparse
import glob
import json
import os
from collections import Counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_dir", required=True, help="gen_rollouts.py chunk_*.jsonl (finish_reason, num_tokens).")
    parser.add_argument("--scored", required=True, help="score_rollouts.py offline_grpo.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_completion_tokens", type=int, default=12000)
    parser.add_argument("--keep_cut", action="store_true",
                        help="Keep completions cut at the generation limit, with reward 0 (Plan B, B5: rollouts are "
                             "generated at max_tokens = training length, so they fit; the contrast 'finished and "
                             "right' vs 'ran out of tokens' is the length signal we want).")
    parser.add_argument("--sources", nargs="+", default=["rlvr_ifeval", "dapo_math"],
                        help="Prompt sources to keep (score_rollouts.py's `source`).")
    args = parser.parse_args()

    outs = {}
    for path in sorted(glob.glob(os.path.join(args.raw_dir, "chunk_*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            outs[r["id"]] = (r["source"], r["outputs"])
    stats = Counter()
    with open(args.output, "w") as f:
        for line in open(args.scored):
            row = json.loads(line)
            source, raw = outs[row["id"]]
            if source not in args.sources:
                continue
            keep = [i for i, o in enumerate(raw)
                    if (o["finish_reason"] == "stop" or args.keep_cut) and o["num_tokens"] <= args.max_completion_tokens]
            stats["completions_in"] += len(raw)
            stats["dropped_cut_or_long"] += len(raw) - len(keep)
            rewards = [row["rewards"][i] for i in keep]
            if len(keep) < 2 or len(set(rewards)) < 2:
                stats["groups_dropped"] += 1
                continue
            f.write(json.dumps({"prompt": row["prompt"], "completions": [row["completions"][i] for i in keep],
                                "rewards": rewards}, ensure_ascii=False) + "\n")
            stats["groups_kept"] += 1
            stats[f"groups_kept_{source}"] += 1
            stats["completions_kept"] += len(keep)
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()

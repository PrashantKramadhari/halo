"""Score gen_eval.py's answers with lm-eval 0.4.13's own process_results and report length next to accuracy.

The answer scored is what vLLM's nemotron_v3 reasoning parser hands lm-eval: the text after </think>, or nothing
when the generation never closed its thinking. Per task: accuracy over every sample (pass@1), its spread across
sample rounds, tokens per answer (mean, median, mean over correct answers) and the cut-off rate (finish_reason
`length`). Run in a venv with lm-eval[ifeval,math]==0.4.13.
    python score_eval.py <gen_eval output_dir> [<summary.json>]
"""

import glob
import json
import os
import random
import statistics
import sys

import datasets
import langdetect
from lm_eval.tasks.aime import utils as aime
from lm_eval.tasks.ifeval import utils as ifeval
from lm_eval.tasks.minerva_math import utils as minerva

METRIC = {"aime24": "exact_match", "aime25": "exact_match", "minerva_math500": "math_verify",
          "ifeval": "prompt_level_strict_acc"}


# IFEval's checks draw from `random` for a kwarg the row leaves empty, and its language check calls langdetect, which
# samples: unseeded, the same answer can pass or fail on a rerun. score() reseeds both per answer.
langdetect.DetectorFactory.seed = 0


def answer(text: str) -> str:
    return text.rsplit("</think>", 1)[1].strip() if "</think>" in text else ""


def score(task: str, doc: dict, response: str) -> dict:
    if task.startswith("aime"):
        return aime.process_results(doc, [response])
    if task == "minerva_math500":
        return minerva.process_results(doc, [response])
    random.seed(0)
    return ifeval.process_results(doc, [response])


def main() -> None:
    out_dir = sys.argv[1]
    summary_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(out_dir, "summary.json")
    summary = {}
    for path in sorted(glob.glob(os.path.join(out_dir, "*.jsonl"))):
        if path.endswith(".scored.jsonl"):
            continue
        rows = [json.loads(line) for line in open(path)]
        task = rows[0]["task"]
        if task == "minerva_math500":
            docs = minerva.process_docs(datasets.Dataset.from_list([r["doc"] for r in rows]))
            for row, doc in zip(rows, docs, strict=True):
                row["doc"] = doc
        metric = METRIC[task]
        per_round, tokens, correct_tokens, cut = {}, [], [], 0
        with open(path.replace(".jsonl", ".scored.jsonl"), "w") as f:
            for row in rows:
                for k, out in enumerate(row["outputs"]):
                    result = score(task, row["doc"], answer(out["text"]))
                    ok = float(result[metric])
                    out["score"] = {m: v for m, v in result.items() if not isinstance(v, list)}
                    per_round.setdefault(k, []).append(ok)
                    tokens.append(out["num_tokens"])
                    cut += out["finish_reason"] == "length"
                    if ok:
                        correct_tokens.append(out["num_tokens"])
                f.write(json.dumps({"id": row["id"], "outputs": [
                    {k: v for k, v in o.items() if k != "text"} for o in row["outputs"]]}) + "\n")
        rounds = [100 * statistics.mean(v) for v in per_round.values()]
        summary[task] = {
            "metric": metric,
            "prompts": len(rows),
            "samples_per_prompt": len(rows[0]["outputs"]),
            "accuracy": round(statistics.mean(rounds), 2),
            "accuracy_per_round": [round(r, 2) for r in rounds],
            "accuracy_std_across_rounds": round(statistics.stdev(rounds), 2) if len(rounds) > 1 else None,
            "mean_tokens": round(statistics.mean(tokens)),
            "median_tokens": round(statistics.median(tokens)),
            "mean_tokens_correct": round(statistics.mean(correct_tokens)) if correct_tokens else None,
            "cutoff_rate": round(100 * cut / len(tokens), 2),
        }
        print(task, json.dumps(summary[task]), flush=True)
    json.dump(summary, open(summary_path, "w"), indent=2)


if __name__ == "__main__":
    main()

"""Write the length eval's prompts: MATH-500, AIME 2024, AIME 2025 and IFEval, built as lm-eval 0.4.13 builds them.

Each row: {id, task, messages, doc}. The maths tasks carry run_eval.sh's system instruction and lm-eval's zero-shot
prompt ("Problem:\\n...\\n\\nSolution:" for minerva_math500, "Question: ...\\nAnswer:" for AIME); IFEval is the bare
prompt. `doc` is the dataset row the scorer hands to lm-eval's own process_results.
    python prepare_eval_prompts.py eval_prompts.jsonl
"""

import json
import sys

from datasets import load_dataset

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def maths(task, path, split, problem_key, prompt):
    for i, doc in enumerate(load_dataset(path, split=split)):
        doc = dict(doc)
        yield {
            "id": f"{task}-{i}",
            "task": task,
            "messages": [
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": prompt(doc[problem_key])},
            ],
            "doc": doc,
        }


def main() -> None:
    rows = [
        *maths("minerva_math500", "HuggingFaceH4/MATH-500", "test", "problem", lambda p: f"Problem:\n{p}\n\nSolution:"),
        *maths("aime24", "Maxwell-Jia/AIME_2024", "train", "Problem", lambda p: f"Question: {p}\nAnswer:"),
        *maths("aime25", "math-ai/aime25", "test", "problem", lambda p: f"Question: {p}\nAnswer:"),
    ]
    for i, doc in enumerate(load_dataset("google/IFEval", split="train")):
        doc = dict(doc)
        rows.append({"id": f"ifeval-{i}", "task": "ifeval", "messages": [{"role": "user", "content": doc["prompt"]}],
                     "doc": doc})
    with open(sys.argv[1], "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    counts = {}
    for row in rows:
        counts[row["task"]] = counts.get(row["task"], 0) + 1
    print(counts)


if __name__ == "__main__":
    main()

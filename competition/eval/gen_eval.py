"""Sample answers to the length eval's prompts with vLLM's offline engine and keep what lm-eval throws away.

lm-eval sees only the text after </think>; this keeps the whole generation, its token count and why it stopped
(`stop` or `length`), so the scorer can report tokens per answer and the cut-off rate next to accuracy.
Settings match run_eval.sh: thinking on, temperature 1.0, top_p 0.95, max 28,000 generated tokens.
Output: <output_dir>/<task>.jsonl, the prompt rows plus `outputs` = [{text, finish_reason, num_tokens}].
Runs in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0.
"""

import argparse
import json
import os
import time

from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--samples", default="aime24=8,aime25=8,minerva_math500=2,ifeval=2",
                        help="answers per prompt, per task; a task left out is skipped")
    parser.add_argument("--max_tokens", type=int, default=28000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--chat_template", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                "chat_template.jinja"),
                        help="Lightning's template, used for every model (the Base model ships none)")
    args = parser.parse_args()

    samples = {task: int(n) for task, n in (item.split("=") for item in args.samples.split(","))}
    rows = [json.loads(line) for line in open(args.prompts)]
    os.makedirs(args.output_dir, exist_ok=True)

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        mamba_ssm_cache_dtype="float32",
        max_model_len=32768,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        seed=args.seed,
    )
    for task, n in samples.items():
        todo = [r for r in rows if r["task"] == task]
        params = SamplingParams(n=n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)
        t0 = time.time()
        results = llm.chat([r["messages"] for r in todo], params, chat_template=open(args.chat_template).read(),
                           chat_template_kwargs={"enable_thinking": True})
        tokens = 0
        with open(os.path.join(args.output_dir, f"{task}.jsonl"), "w") as f:
            for row, res in zip(todo, results, strict=True):
                outs = [{"text": o.text, "finish_reason": o.finish_reason, "num_tokens": len(o.token_ids)}
                        for o in res.outputs]
                tokens += sum(o["num_tokens"] for o in outs)
                f.write(json.dumps({**row, "outputs": outs}) + "\n")
        took = time.time() - t0
        print(f"{task}: {len(todo)} prompts x {n} = {tokens} tokens in {took:.0f} s ({tokens / took:.0f} tok/s)",
              flush=True)


if __name__ == "__main__":
    main()

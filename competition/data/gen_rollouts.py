"""Sample N completions per prompt from a model with vLLM's offline engine (thinking on), in chunks.

Input: prepare_prompts.py's JSONL. Output: the same rows plus `outputs` = [{text, finish_reason, num_tokens}],
where `text` is the raw generation after the chat template's "<think>\\n" opener (reasoning, "</think>", answer).
Each chunk is written whole as its own file under --output_dir (bucket mounts may not append), so a timeout keeps
what finished, and a rerun skips rows already written.
Runs in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0.
"""

import argparse
import glob
import json
import os
import time

from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--chunk", type=int, default=500)
    parser.add_argument("--max_num_seqs", type=int, default=512)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.prompts)]
    os.makedirs(args.output_dir, exist_ok=True)
    written = sorted(glob.glob(os.path.join(args.output_dir, "chunk_*.jsonl")))
    done = {json.loads(line)["id"] for path in written for line in open(path)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} prompts, {len(done)} already done, {len(todo)} to generate", flush=True)

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        mamba_ssm_cache_dtype="float32",
        max_model_len=args.max_tokens + 2048,
        max_num_seqs=args.max_num_seqs,
        seed=args.seed,
    )
    params = SamplingParams(
        n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens
    )
    for start in range(0, len(todo), args.chunk):
        chunk = todo[start : start + args.chunk]
        t0 = time.time()
        results = llm.chat([r["messages"] for r in chunk], params, chat_template_kwargs={"enable_thinking": True})
        n_tokens = 0
        path = os.path.join(args.output_dir, f"chunk_{len(written) + start // args.chunk:03d}.jsonl")
        with open(path, "w") as f:
            for row, res in zip(chunk, results, strict=True):
                outs = [
                    {"text": o.text, "finish_reason": o.finish_reason, "num_tokens": len(o.token_ids)}
                    for o in res.outputs
                ]
                n_tokens += sum(o["num_tokens"] for o in outs)
                f.write(json.dumps({**row, "outputs": outs}, ensure_ascii=False) + "\n")
        dt = time.time() - t0
        print(
            f"chunk {start // args.chunk + 1}: {len(chunk)} prompts, {n_tokens} tokens in {dt:.0f}s "
            f"({n_tokens / dt:.0f} tok/s)",
            flush=True,
        )


if __name__ == "__main__":
    main()

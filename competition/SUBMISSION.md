# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 (the pre-trained-only checkpoint; we do the post-training)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @PrashantKramadhari
- Team member: @Lsayan (Sayan Layek)
- Branch of the public fork that holds the final code: ft-nemotron-submission
- Writeup: https://huggingface.co/spaces/kramadhariprashant/Nemotron-3.5-Lightning-Base-Halo-writeup
- X post: https://x.com/i_m_pr_kr/status/2131729708501123256

## What changed and why

We post-train the pre-trained-only Base model ourselves, in two Halo stages, all code in `competition/`. First,
one epoch of full-weight SFT (`configs/sft-base-lightning-ep8-full.yaml`) on 32,238 rows built by
`data/build_base_sft.py`: NVIDIA's maths and instruction-following SFT data plus short correct answers written by
Lightning, decontaminated against every eval. Second, one round of offline GRPO
(`configs/grpo-offline-b5v2-sft-ep8.yaml`) on 1,708 of the SFT model's own answers, where an answer that runs out
of tokens scores 0, so finishing is rewarded. `modal_app.py` runs training and evaluation on Modal; `eval/run_eval.sh`
scores any model the same way. A first GRPO attempt that collapsed and an on-policy distillation arm on the same
data are reported in the writeup as negative results.

## Result

IFEval prompt-level strict accuracy: **37.0% for the Base model, 83.18% after SFT + GRPO**. lm-eval 0.4.13 on
vLLM, 1× H200, Lightning's chat template, thinking on, temperature 1.0, top_p 0.95, up to 28,000 new tokens;
ours = mean of seeds 1234, 1235, 1236; Base = 1 seed, MATH-500 and IFEval on their first 100 items.

| Benchmark | Base | SFT + GRPO |
|---|---|---|
| IFEval, prompt strict | 37.0 | 83.18 |
| MATH-500 (math_verify) | 85.0 | 96.13 |
| AIME 2024 | 50.0 | 72.22 |
| AIME 2025 | 33.3 | 52.22 |

## How to reproduce

```bash
bash competition/eval/run_eval.sh kramadhariprashant/Nemotron-3.5-Lightning-Base-Halo-GRPO-v2 /tmp/halo-eval all 1234,1235,1236
```

1× H200 in `halo:vllm-0.32.0-1.3.0`, about 75 minutes for three seeds. Training (8× H200, `halo:hopper-1.3.0`):
`finetune.command` in the manifest; the GRPO stage reads the GRPO dataset from the path given in `notes`.

## What it builds on

- [allenai/open-instruct](https://github.com/allenai/open-instruct) `if_functions.py` (Apache-2.0), vendored
  unchanged as `competition/data/if_functions.py`: the IFEval-style reward checkers.
- [nvidia/Nemotron-SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4) and
  [nvidia/Nemotron-SFT-Instruction-Following-Chat-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v4): SFT data.
- Halo's recipes `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-full.yaml` and
  `examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-gsm8k-ep8.yaml`: starting points of our configs.

## Limits

Below NVIDIA's own post-trained Lightning on IFEval (83.2 vs 91.9) and AIME 2025 (52.2 vs 63.3). Base-model
scores are one seed and partly on 100-item subsets. AIME has 30 questions, so one seed moves about 9 points. The
GRPO stage is one offline round: Halo runs no online GRPO on Nemotron-H.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PrashantKramadhari, 2026-12-02
- Rules read and accepted by: @Lsayan, 2026-12-10 (confirmed to the team lead)

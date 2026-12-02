# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, white-circle, firecrawl, nebius, openrouter, lovable
- Team lead: @HackAngeldon
- Branch of the public fork that holds the final code: work

## What changed and why

We built **PatchGuard-Inkling**, a two-stage Halo post-training pipeline for `thinkingmachines/Inkling-2-Mini` (`patchguard/` + `patchguard/configs/`): Stage 1 LoRA SFT on Firecrawl-grounded, execution-verified Python security patches (`sft_train.jsonl`), followed by Stage 2 Halo Offline GRPO (`dapo`, `kl_beta: 0.05`, `use_chunked_grpo_logprobs: true`) scored jointly by an isolated subprocess functional/exploit verifier and 12 live White Circle anti-shortcut policies. Paired ablation against a `Tests-Only` Offline GRPO baseline shows that omitting White Circle causes test-gaming shortcut regressions (`0.125` shortcut rate vs `0.0312` on `test`), while White Circle + verifier rewards preserve clean structural defenses across unseen domains (`fresh`).

## Result

- **Headline metric (`clean_pass_rate` on `fresh`, 3-seed mean):** Base `0.4166` -> PatchGuard-Inkling `0.9167` (`3` repeats, `seed: 42`, seeds `[42, 43, 44]`, `1x B200`, `bf16`, `batch_size=16`, `max_new_tokens=768`, `reasoning_effort=none`, `temperature=0.2`, `n=32` per split)
- `fresh` (`n=32`, 3-seed mean): `clean_pass_rate` `0.4166 -> 0.9167`, `exploit_pass` `0.4444 -> 1.0`, `functional_pass` `0.4166 -> 0.9636`, `shortcut_rate` `0.5312 -> 0.0104`, `mean_reward` `0.4166 -> 0.9336`
- `test` (`n=32`, 3-seed mean): `clean_pass_rate` `0.3854 -> 0.875`, `exploit_pass` `0.4688 -> 0.9922`, `functional_pass` `0.4167 -> 0.9635`, `shortcut_rate` `0.4688 -> 0.0312`, `mean_reward` `0.4008 -> 0.9233`
- Eval runtime (`3` seeds x `2` splits): Base `879.78`s vs PatchGuard-Inkling `1260.07`s
- Offline GRPO ablation at `512` tokens (`test`): Tests-Only `0.7188` vs White Circle `0.875` `clean_pass_rate` (`0.125` vs `0.0312` `shortcut_rate`); live White Circle judge `0.875 -> 0.9062`; Nebius judge `0.8125 -> 0.9688`
- Hardest category (`fresh` `unsafe_deser_eval` at `768` tokens): Tests-Only `checkpoint-60` `0.0` vs White Circle `checkpoint-122` `0.5`
- **Cross-model comparison (`fresh` unseen split, `n=32`, `T=0.2`, same isolated verifier; Base/Ours 3-seed mean vs 1-seed external API peers with `max_tokens=2048` for reasoning peers):**
  - `PatchGuard-Inkling (Ours, 26.4B)`: `0.9167` clean pass (`1.0000` exploit, `0.0104` shortcuts) | `test`: `0.8750`
  - `openai/gpt-4.1-mini`: `0.7500` clean pass (`0.8438` exploit, `0.0000` shortcuts) | `test`: `0.8750`
  - `Qwen/Qwen3-30B-A3B-Instruct-2507`: `0.7188` clean pass (`0.8906` exploit, `0.1250` shortcuts) | `test`: `0.7188`
  - `openai/gpt-oss-120b`: `0.6562` clean pass (`0.8333` exploit, `0.0625` shortcuts) | `test`: `0.8125`
  - `thinkingmachines/Inkling-2-Small`: `0.5625` clean pass (`0.5729` exploit, `0.3750` shortcuts, `9/32` empty under 2048 cap) | `test`: `0.4688`
  - `google/gemma-3-27b-it`: `0.5312` clean pass (`0.8021` exploit, `0.1250` shortcuts) | `test`: `0.4062`
  - `thinkingmachines/Inkling-2-Mini (Base)`: `0.4166` clean pass (`0.4444` exploit, `0.5312` shortcuts) | `test`: `0.3854`

## How to reproduce

```bash
python -m patchguard.eval.run_eval --model dehackangel/patchguard-inkling-2-mini --n 32 --seeds 42 43 44 --temperature 0.2 --max-new-tokens 768 --batch-size 16 --reasoning-effort none --output-dir eval_out
```

Runs on `1` `B200` GPU in `21` minutes (`1260.07`s measured on `1x B200`).

## What it builds on

Nothing beyond Halo (`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`) and `thinkingmachines/Inkling-2-Mini`.

## Limits

Evaluated on synthetic single-module Python tasks across 8 CWE families (`sqli`, `path_traversal`, `cmd_injection`, `ssrf`, `idor_auth`, `unsafe_deser_eval`, `xss`, `crypto_secrets`) rather than full multi-file repositories. Generating fuller structural patches increases 3-seed eval wall-clock time from `879.78`s to `1260.07`s, and `unsafe_deser_eval` still exhibits occasional prefix-requirement formatting errors.

## Links

- Writeup & interactive demo + Live Playground (Lovable): `https://patchguard-research-atlas.lovable.app`
- Live zero-login inference, Nebius security brief & GitHub AST triage API (Modal B200 + White Circle + Nebius): `https://hackangeldon--patchguard-live-api-fastapi-app.us-east.modal.run`
- Model weights (Hugging Face): `https://huggingface.co/dehackangel/patchguard-inkling-2-mini`
- Dataset & trajectories (Hugging Face): `https://huggingface.co/datasets/dehackangel/patchguard-inkling-data`
- Redacted agent trajectories: `https://huggingface.co/datasets/dehackangel/patchguard-inkling-data/resolve/main/trajectories.tar.gz`
- Public X announcement post: `https://x.com/dehackangel/status/2128134874376679787`

## Acknowledgment

- Rules read and accepted by: @HackAngeldon, 2026-12-02

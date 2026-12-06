# Two-stage Qwen4 overlay training

Both modes use the immutable pack's own tokenizer, the native T=2 forward and K3 over 248,320 vocabulary entries. The stock T=1 model supplies the top-16 anchor probabilities. K3 retains the remaining probability mass as its other bucket. The asymmetric profile keeps optimizer state and loss on GPU 0. FP32 Adam master weights preserve small updates when the live overlay is BF16.

## Stage 1

Set the same `GAMPO_BASALT_ENGINE`, `GAMPO_EXPERT_PROFILE`, CUDA device order and extension paths used for the Phase 2 gate. Set `GAMPO_LOOP_ENGINE` to the native executable with `--loop-overlay` support. `--basalt-source` can locate the matching Basalt tokenizer tools explicitly.

```bash
python train.py --mode sft --config basalt_strata_rsi_handoff/configs/rsi_config.yaml \
  --hw-profile "$HW_PROFILE" --pack "$PACK" --sft-data reasoning.txt \
  --out-overlay overlay_warm.safetensors --run-dir runs/warm
```

A blank line separates UTF-8 documents. JSONL also accepts a `text` field or a `prompt` and `response` pair. Paired records train on response tokens. The warm-up makes one pass over the supplied corpus up to the configured labeled-token budget. Each optimizer step weights examples by their active target counts. The run journal records the actual number consumed.

## Stage 2

```bash
python train.py --mode rlvr --config basalt_strata_rsi_handoff/configs/rsi_config.yaml \
  --hw-profile "$HW_PROFILE" --pack "$PACK" --init-overlay overlay_warm.safetensors \
  --rlvr-data tasks.jsonl --sft-data replay.jsonl \
  --out-overlay overlay_candidate.safetensors --run-dir runs/night
```

Each task generates four independent continuations from one saved behavior overlay. Unit-temperature sampling over the full vocabulary makes the native raw log probabilities the behavior-policy log probabilities. The clipped GRPO objective averages over response tokens within each trajectory, then over trajectories. Verified responses may receive the configured length adjustment. Equal rewards give zero relative advantages. The trainer records every trajectory, verdict, reward, advantage, KL, gradient norm and replay contribution. Checkpoint saving and exact reload verification finish each run.

The integer-expression verifier checks a generated Python expression against integer input/output cases using a bounded interpreter. The JSON verifier checks the complete parsed value against a supplied reference. Each task carries a unique `task_id`, `prompt`, `verifier_type` and its cases or expected value. The optional `stop` string ends a response at the first matching delimiter. Its sampled token remains in the policy objective. [Coding smoke tasks](../tests/fixtures/qwen4_rlvr_smoke.jsonl)

For a short hardware check, use `tests/fixtures/qwen4_sft_smoke.txt` for warm-up and replay, and the two fixture coding tasks for RLVR. Add `--accum 1 --max-steps 1` to SFT and `--max-new-tokens 8` to RLVR. The short run tests training mechanics. The full warm-up token budget and held-out improvement require separate runs.

A `python_stdio` task accepts a complete Python program and a list of `{"stdin":"3 1 2\n","stdout":"1 2 3\n"}` cases. A fresh Linux process receives one input at a time. The parent keeps all expected outputs and compares output lines. Each worker loads the standard algorithm modules before installing a libseccomp syscall allowlist. It has 2 CPU seconds, 256 MiB address space and 64 KiB output capacity. A missing isolation setup raises an infrastructure error before the model's program runs.

### Randy hardware smoke

On the official pack and Basalt `a8c99e07`, the warm-up consumed nine labeled tokens. The first four integer-doubling expressions all passed. The second task asked for rounding down to the nearest even integer. One of four expressions passed the verifier and received 0.99125; the other three received zero. The policy-plus-anchor gradient norm was 0.02134 before replay on that step. Its maximum difference between behavior and trainer token log probabilities was 1.69e-6 nats. The updated BF16 overlay was saved and reloaded exactly and had a different hash from the warm overlay. The 5070 peaked at 10,349 MiB. These tasks establish end-to-end reward training on Randy. Held-out performance requires the three-arm evaluation. [Full training journal](../tests/fixtures/qwen4_training_asymmetric.json)

### Randy at coding rollout lengths

Four independent T=2 generations each emitted 2,048 tokens after a 151-token coding prompt. Total device usage was sampled every 200 ms with the trainer and head resident. Training used unpadded prefixes of the longest trajectory and the production checkpointed objective, with an FP32 Adam update at each length. All four answers failed the task's verifier. The relative policy advantages were zero, and Anchor KL supplied the measured gradients. [Raw measurements](../tests/fixtures/qwen4_rollout_memory_asymmetric.json)

| Work | 5060 Ti peak (MiB) | 5070 peak (MiB) |
| --- | ---: | ---: |
| Generate four 2,048-token answers | 13,970 | 9,259 |
| Backward at 512 input tokens | 14,808 | 10,379 |
| Backward at 1,024 input tokens | 14,892 | 10,471 |
| Backward at 2,048 input tokens | 14,918 | 10,603 |

At the configured 2,048-token training limit the 5070 had 1,624 MiB of its reported 12,227 MiB left. The final backward used 1,898 response targets and differed from generation by at most 2.56e-6 nats per token. Randy can run this measured one-trajectory-at-a-time workload with its Qwen4 serving model unloaded.

Tenspeed also completed the nine-target SFT update and both groups of four reward-scored continuations. The rounding group had one pass and three failures. The maximum behavior-score difference was 1.91e-6 nats. The BF16 candidate saved and reloaded exactly, with a different hash from its warm start. Device-wide peaks were 12,925 and 13,906 MiB. [Tenspeed evidence](../tests/fixtures/qwen4_training_symmetric.json)

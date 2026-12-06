# LiveCodeBench v6 Hard three-arm experiment

The experiment uses the official immutable Qwen4 NVFP4 pack with SHA-256 `bf3508be2b110236fe6142182821ef774a7dce3fa18f0c5dc94cd7c49d2531fb`. Basalt is locked to `a8c99e072946458da9744423202cb2d3795cefa9`. The matched control adds a separately hashed local patch on top of the qualified loop port. At the first L27 exit it refines the completed residual using that same residual as the candidate. This invokes the same rank-16 projections, step embedding and four gates as Arm C. Arm B executes zero additional middle-layer visits. Both train 65,556 active scalars. Each file also carries the dormant slot reserved for a third pass.

The six official source shard hashes are pinned. A salted SHA-256 ordering of platform and problem ID assigns the first 200 Hard tasks to training and the remaining 150 to evaluation. All 350 prompts have distinct digests. The manifests contain offsets, IDs and digests. The full test corpus and model generations stay outside Git. The expected Phase 5 comparison covers 600 held-out completions and 96 canary completions **per arm**. [Dataset revision](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505)

The preregistered warm-up is 2,000,000 supervised response tokens per trained arm from accepted Python 3 solutions in the CodeContests training split. The corpus contains 45,911 unique prompt/solution records from the first training shard, ordered by record hash. General coding pretraining can include public contest material, so the held-out scores measure the incremental effect of this training protocol. [CodeContests source](https://huggingface.co/datasets/deepmind/code_contests/tree/802411c3010cb00d1b05bad57ca77365a3c699d6/data)

For reward training each arm samples four continuations per training task from its own snapshot. A matched pair uses the shorter of the two emitted lengths to give both updates exactly the same count of labeled actions. The sandbox rejudges the truncated programs before GRPO computes relative advantages. The loss includes the stock anchor and 25% supervised replay. The ledger requires matching measured training budgets, protocol digest and active parameter counts.

Decoding uses the pinned Qwen4 one-turn chat format with reasoning effort off, temperature 0.2, four fixed seeds, full-vocabulary sampling and a cap of 2,048 emitted tokens. The grader accepts complete Python programs and fenced Python solutions. It tests standard input/output programs and adapts LeetCode methods to JSON argument lines. Each case runs in its own libseccomp-filtered Python process with the Phase 3 CPU and memory limits. These are local sandbox scores. Two patch canaries run genuine pytest checks in isolated checkouts. Pass@1 averages the 600 binary results; tokens per solved completion includes every emitted token on successful trials. This excludes unsuccessful trials from the token-efficiency denominator.

## Reproduction

Run the following from the fork root with `LCB_V6_DIR` pointing to the six pinned JSONL files. Supply both verified native engines and the matching expert profile from the locked build. Use two physical GPU UUIDs in `CUDA_VISIBLE_DEVICES` for device-wide memory accounting. The timer stays disabled.

```sh
python3 eval/lcb_hard.py --dataset "$LCB_V6_DIR"
python3 eval/run_3arm_eval.py freeze --manifest "$OUT/manifest.json"
python3 eval/sft_corpus.py "$CODECONTESTS_SHARD" "$OUT/sft.jsonl"
python3 -m pytest -q tests
```

The native generation journal can resume by arm, task and seed. Scoring checks the fingerprints before invoking the Rust ledger. A real held-out verdict requires all three complete journals and both matched training receipts.

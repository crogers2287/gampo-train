# LiveCodeBench v6 Hard three-arm experiment

The experiment uses the official immutable Qwen4 NVFP4 pack with SHA-256 `bf3508be2b110236fe6142182821ef774a7dce3fa18f0c5dc94cd7c49d2531fb`. Basalt is locked to `a8c99e072946458da9744423202cb2d3795cefa9`. The matched control adds a separately hashed local patch on top of the qualified loop port. At the first L27 exit it refines the completed residual using that same residual as the candidate. This invokes the same rank-16 projections, step embedding and four gates as Arm C. Arm B executes zero additional middle-layer visits. Both train 65,556 active scalars. Each file also carries the dormant slot reserved for a third pass.

The six official source shard hashes are pinned. A salted SHA-256 ordering of platform and problem ID assigns the first 200 Hard tasks to training and the remaining 150 to evaluation. All 350 prompts have distinct digests. The manifests contain offsets, IDs and digests. The full test corpus and model generations stay outside Git. The expected Phase 5 comparison covers 600 held-out completions and 96 canary completions **per arm**. [Dataset revision](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505)

The preregistered warm-up is 2,000,000 supervised response tokens per trained arm from accepted Python 3 solutions in the CodeContests training split. The corpus contains 45,911 unique prompt/solution records from the first training shard, ordered by record hash. General coding pretraining can include public contest material, so the held-out scores measure the incremental effect of this training protocol. [CodeContests source](https://huggingface.co/datasets/deepmind/code_contests/tree/802411c3010cb00d1b05bad57ca77365a3c699d6/data)

Those 45,911 solutions cover 203 distinct problems. Scanning the frozen file in training order with the production tokenizer gives the following coverage. Each count includes the solution that contains the last supervised token of that budget.

| Warm-up point | Accepted solutions reached | Distinct problems | Response tokens from the ten most represented problems |
| --- | ---: | ---: | ---: |
| Saved update 400 (62,358 tokens) | 396 | 89 | 29,003 (46.5%) |
| Planned warm-up per arm (2,000,000 tokens) | 12,600 | 177 | 756,802 (37.8%) |

The split check used the underlying statements before chat instructions or starter code were added. After Unicode NFKC normalization, case folding and collapsing whitespace, zero of the 150 held-out statements matched any of the 203 warm-up statements or the 200 reward-training statements. This checks repeated statement text. Paraphrases and related problem families can still cross the split.

For reward training each arm samples four continuations per training task from its own snapshot. A matched pair uses the shorter of the two emitted lengths to give both updates exactly the same count of labeled actions. The sandbox rejudges the truncated programs before GRPO computes relative advantages. The loss includes the stock anchor and 25% supervised replay. The ledger requires matching measured training budgets, protocol digest and active parameter counts.

Decoding uses the pinned Qwen4 one-turn chat format with reasoning effort off, temperature 0.2, four fixed seeds, full-vocabulary sampling and a cap of 2,048 emitted tokens. The grader accepts complete Python programs and fenced Python solutions. It tests standard input/output programs and adapts LeetCode methods to JSON argument lines. Each case runs in its own libseccomp-filtered Python process with the Phase 3 CPU and memory limits. These are local sandbox scores. Two patch canaries run genuine pytest checks in isolated checkouts. Pass@1 averages the 600 binary results; tokens per solved completion includes every emitted token on successful trials. This excludes unsuccessful trials from the token-efficiency denominator.

The ledger also reports total holdout tokens spent per success, including failed attempts. To check for longer answers on comparable work, it pairs the same task and seed and compares lengths only when both the candidate and control solved it. A positive mean difference flags longer candidate answers. With zero shared solves the comparison is undefined. The preregistered three-arm verdict uses holdout gains, seed spread and canaries.

## Reproduction

Training is paused. The archived update 640 restores both model and optimizer state after 99,911 supervised response tokens. The log reached update 642 (100,270 tokens) between periodic saves. Updates 540–640 averaged 6,330 supervised tokens/hour, implying 12.5 days to finish this warm-up alone at that rate. The controlled three-arm verdict is pending. [Pause checkpoint](../eval/checkpoints/warmup-looped/current.json)

Run the following from the fork root with `LCB_V6_DIR` pointing to the six pinned JSONL files. Supply both verified native engines and the matching expert profile from the locked build. Use two physical GPU UUIDs in `CUDA_VISIBLE_DEVICES` for device-wide memory accounting. The timer stays disabled.

```sh
python3 eval/lcb_hard.py --dataset "$LCB_V6_DIR"
python3 eval/run_3arm_eval.py freeze --manifest "$OUT/manifest.json"
python3 eval/sft_corpus.py "$CODECONTESTS_SHARD" "$OUT/sft.jsonl"
python3 -m pytest -q tests
```

The native generation journal can resume by arm, task and seed. Scoring checks the fingerprints before invoking the Rust ledger. A real held-out verdict requires all three complete journals and both matched training receipts.

Randy's single-pass control saved and reloaded checkpoint `031d8c1d9e70b7d8972bd91ac4560f55ce468f03f4cec59bc2886df964b2c3a4`. The second reward group had one pass and three failures, with gradient norm 0.01743. Peak device usage was 14,848 / 10,349 MiB. The worst absolute behavior/trainer logprob difference across both updates was 1.61e-6 nats. [Matched control smoke results](../tests/fixtures/qwen4_matched_training_asymmetric.json)

The following commands use the same hardware profile for both training arms. The production run uses Randy's 2,048-token training context and tenspeed's two 16 GB GPUs for all three evaluation arms. On the longest training prompt of 1,625 tokens the configured training window leaves 423 response tokens. Evaluation allows all 2,048 response tokens in addition to the prompt. GPU 0 holds the FP32 optimizer masters. The recoverable supervised checkpoints store a standalone FP32 overlay and separate Adam moments.

To resume the looped warm-up, copy its archived recovery directory to a fresh `$OUT/state-looped` before running the commands below. The trainer validates the corpus, base and recipe, then resumes from the example count in `current.json`. At update 400 that was 400 examples and 62,358 supervised targets. A CPU restore on Fred reproduced all four FP32 weight tensors, their BF16 working copies and all 12 Adam state tensors exactly. [Latest recovery checkpoint](../eval/checkpoints/warmup-looped)

Randy saves recovery files every ten updates and at the end of warm-up. Fred publishes a recovery checkpoint for each arm after it crosses 100,000, 500,000, 1,000,000, 1,500,000 and 2,000,000 supervised response tokens. Before each push to `main`, it verifies the two file hashes and restores the weights and optimizer. For the matched one-pass arm, copy the published `eval/checkpoints/warmup-matched` directory to `$OUT/state-matched`.

```bash
CFG=basalt_strata_rsi_handoff/configs/rsi_config.yaml
TRAIN_HW=5060ti_16gb_plus_5070_12gb
EVAL_HW=dual_5060ti_16gb
export GAMPO_BASALT_ENGINE="$LOOP" GAMPO_EXPERT_PROFILE="$PROFILE"
for arm in looped matched; do
  extra=()
  if [[ "$arm" == matched ]]; then extra+=(--single-pass-adapter); fi
  python3 train.py --mode sft --config "$CFG" --pack "$PACK" --hw-profile "$TRAIN_HW" \
    --sft-data "$OUT/sft.jsonl" --accum 1 --budget 2000000 --seed 818 \
    --out-overlay "$OUT/overlay_warm_${arm}.safetensors" --run-dir "$OUT/warm-journals/$arm" \
    --warm-state-dir "$OUT/state-$arm" "${extra[@]}"
done
python3 eval/train_paired.py --config "$CFG" --pack "$PACK" --hw-profile "$TRAIN_HW" \
  --expert-profile "$PROFILE" --loop-engine "$LOOP" --matched-engine "$MATCHED" \
  --matched-warm "$OUT/overlay_warm_matched.safetensors" --looped-warm "$OUT/overlay_warm_looped.safetensors" \
  --sft "$OUT/sft.jsonl" --warm-journals "$OUT/warm-journals" --output "$OUT/paired"

for arm in stock matched looped; do
  engine="$STOCK"; extra=()
  if [[ "$arm" != stock ]]; then
    engine="$LOOP"; extra=(--overlay "$OUT/paired/$arm.safetensors")
    if [[ "$arm" == matched ]]; then engine="$MATCHED"; fi
  fi
  python3 eval/run_3arm_eval.py generate --manifest "$OUT/manifest.json" --pack "$PACK" \
    --expert-profile "$PROFILE" --engine "$engine" --hw-profile "$EVAL_HW" \
    --arm "$arm" --out "$OUT/three-armed" "${extra[@]}"
done
cargo build --release --locked --manifest-path sidecars/ledger/Cargo.toml
python3 eval/run_3arm_eval.py score --manifest "$OUT/manifest.json" --out "$OUT/three-armed" \
  --training "$OUT/paired" --registry "$OUT/canary_repos/registry.json"
```

All published tests in the six pinned files decoded successfully. The training split has 521 public and 5,298 private cases. The holdout has 379 public and 4,323 private cases. Each rig independently reproduced all six source SHA-256 digests. The largest expected output is 10,924,038 characters, so the judge bounds each worker's output relative to the trusted case's expected size.

A supplementary comparison scores the last qualified Phase 3 T=2 candidate under the same protocol. For that comparison, generate with `--arm looped --overlay "$PRIOR" --out "$OUT/prior"` on the evaluation rig, using the ordinary loop binary. Pass `--previous "$OUT/prior"` to the score command. The previous overlay SHA is `9365b61e27aae803fe39adea113be38c13775a79a780b41a772b45b0becd8469`. The main three-arm decision uses only the registered stock, matched and looped arms.

Two positive controls exercised the grader on the training split before reward training or held-out scoring. A partition-counting method passed all 15 published tests for `leetcode/3212`, and a standard-input MEX-triple counter passed all 15 for `atcoder/abc308_e`. An incorrect constant output failed both controls. The first control exposed a contest-helper import that shadowed Python's three-argument `pow`. The sandbox now installs the published helper ordering separately from the submitted source, preserving builtins and legal future imports.

## Stock generation checkpoint

Tenspeed completed all 696 stock trials. Four fixed seeds produced 600 holdout answers and 96 canary answers. The device-wide peaks were 11,246 and 11,786 MiB on GPUs with 16,311 MiB each. Fred independently reproduced the same journal hash from copies of the completed trial files before either trained arm finished. [Stock receipt](../eval/seals/stock.json)

To verify the receipt, run the command below and compare its JSON with the published receipt. It hashes each expected trial file as raw bytes, in sorted trial-key order, and reads the two device memory measurements. The scorer checks the receipt before running the submitted programs.

```sh
python3 eval/run_3arm_eval.py seal --arm stock --manifest "$OUT/manifest.json" --out "$OUT/three-armed"
```

## Output scoring speed on Blackwell

During supervised training the output head sums products of signed 8-bit integers across 2,048 dimensions. The largest possible sum fits in a signed 32-bit integer. The trainer can compute these sums on the GPU’s integer matrix units and apply the original two FP32 scales in the same order. The immutable pack and pinned Basalt engine are unchanged.

On a real 657-token coding example with 171 supervised positions, both implementations gave byte-identical target log probabilities, anchor IDs and probabilities, KL, objective and hidden-state gradients. The timed block included anchor selection, scoring across the full vocabulary and backpropagation through the head. It took 0.89 seconds on Randy compared with 12.77–13.75 seconds using FP64. On tenspeed it took 0.95 seconds compared with 12.45–13.34 seconds. These are output-head timings. Other model layers and fresh answer generation take additional time. [Hardware measurements](../tests/fixtures/phase5_tiled_int8_head.json)

## Previous two-pass checkpoint

Tenspeed generated all 696 answers with the earlier two-pass overlay before the two trained arms finished. Peak memory was 12,688 and 13,228 MiB. Fred reproduced the journal hash from the saved files without grading any answers. The final comparison will also report the trained two-pass model's gain over this checkpoint. [Blinded receipt](../eval/seals/prior.json)

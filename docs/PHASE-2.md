# Phase 2 verification

The trainer streams the frozen layers from the read-only pack and uses the hardware profile in `basalt_strata_rsi_handoff/configs/hardware_profiles.yaml`. The symmetric profile splits at layer 20. The asymmetric profile puts layers 12 through 27 on the 5070 and the other 24 layers and head on the 5060 Ti. These runs measure small teacher-forced batches. They do not qualify a production context length.

## Reproduce the stock comparison

Set `PACK` to the installed model and `BASALT` to its native executable. The original 45 GB pack uses revision `4dbca9ce`. The official 34 GB pack uses v0.7.0, revision `bf55f01d`. Use the build's `data/profiles/qwen4exp-40x256.prof` for `PROFILE`. Run the trainer in the environment with the built sm_120 extension, the Qwen4 Transformers module and flash-linear-attention. Set `CUDA_VISIBLE_DEVICES` in hardware-profile order.

```bash
python scripts/score_basalt.py --engine "$BASALT" --pack "$PACK" \
  --output stock.json --tokens 9707,11,1917,0,40,1079,264,1296,13 \
  -- --gpu-mode peer --expert-profile "$PROFILE"
python tests/check_qwen4_stock.py --pack "$PACK" --stock stock.json \
  --profile 5060ti_16gb_plus_5070_12gb
```

The scorer waits for all eight forced targets and records per-token log probabilities, the top 16 and the pack and engine digests. The gate checks the pack digest and every target before comparing the maximum absolute log-probability difference to 0.0001 nats. It exits with an error on a parity failure. The repository includes both sets of independently generated score rows. [Deployed-pack reference](../tests/fixtures/qwen4_stock_4dbca9ce.json) · [Official one-copy reference](../tests/fixtures/qwen4_stock_bf55f01d.json)

## Isolate the head

Apply [the capture patch](../tests/native/stock-head-input.patch) in a **separate Basalt worktree** at the same revision and build its sm_120 executable. Set `PROBE` to that binary. The optional capture appends one 2,048-element FP32 vector per scored position. Use a fresh directory for each run.

```bash
capture=$(mktemp -d)
GAMPO_NATIVE_HEAD_INPUT="$capture/head.f32" python scripts/score_basalt.py \
  --engine "$PROBE" --pack "$PACK" --output "$capture/probe.json" \
  --tokens 9707,11,1917,0,40,1079,264,1296,13 \
  -- --gpu-mode peer --expert-profile "$PROFILE"
python tests/check_native_head_input.py --pack "$PACK" \
  --stock stock.json --hidden-f32 "$capture/head.f32"
python tests/check_qwen4_precision.py --pack "$PACK"
```

The native-head diagnostic uses bounded vocabulary tiles and the K3 log-sum-exp reduction. The deployed Q8_0 projection consumes activations with one Q8_1 scale per 32 elements. The one-copy head uses one int8 scale per activation row. Both paths accumulate scores in FP32. The Phase 1 training head consumes BF16 hidden rows and weights and rounds the logit dot product to BF16. [Deployed native head](https://github.com/jesdga95/basalt/blob/4dbca9ce/src/models/qwen4exp/decode/verify/record_head.cpp) · [One-copy native head](https://github.com/jesdga95/basalt/blob/bf55f01d/src/models/qwen4exp/decode/verify/record_head.cpp)

The precision probe constructs two distinct BF16 rows that encode to exactly the same native int8 codes and scales. Stock must assign them identical scores. For target 11 the training head separates them by 0.002159 nats on the deployed pack and 0.004112 nats on the official pack. A single score cannot match both training outputs within 0.0001 nats. This counterexample concerns the current training and serving arithmetic. The real-token gate measures the additional effect of the upstream layers.

## Measured stock parity

All entries are maximum absolute target log-probability differences in nats over the same eight tokens on Randy. Each pack used its corresponding unmodified native executable and was compared with the instrumented binary at the same revision.

| Head input and scoring arithmetic | Deployed NVFP4 + Q8_0 | Official NVFP4 + head_i8 |
| --- | ---: | ---: |
| Stock input, native tiled head | 0.00000144 | 0.00000144 |
| Stock input, BF16 training head | 0.052413 | 0.101200 |
| Trainer input, native tiled head | 0.330958 | 0.491889 |
| Trainer input, BF16 training head (Phase 2 gate) | 0.298083 | 0.443366 |

The limit for the last row is 0.0001. The two input comparisons expose discrepancies upstream of the output projection as well as at the head.

## Exercise the trainer loop

```bash
python tests/check_qwen4_loop.py --pack "$PACK" --sha256 "$BASE_SHA256" \
  --profile 5060ti_16gb_plus_5070_12gb
```

The test executes the actual middle layers on every pass. It checks initial identity, changed outputs when each exit gate opens and the T=1 bypass with learned gates. The native incremental runtime, cache slots and speculative bridge require their own tests.

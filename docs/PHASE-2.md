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

## Replay a layer on the stock inputs

Apply [the layer capture patch](../tests/native/stock-layer-trace.patch) to a separate checkout of the pinned Basalt revision and build its Linux executable. Select the peer-mode verifier and a single scoring session. Set `STOCK` to the matching committed fixture. The diagnostic first verifies all target and top-16 score rows against that fixture. Each of the eight native rows contains separate captures for all 40 layers.

```bash
capture=$(mktemp -d)
GAMPO_LAYER_TRACE="$capture/layers.f32" python scripts/score_basalt.py \
  --engine "$PROBE" --pack "$PACK" --output "$capture/probe.json" \
  --tokens 9707,11,1917,0,40,1079,264,1296,13 \
  -- --gpu-mode peer --expert-profile "$PROFILE"
python tests/check_qwen4_layer_trace.py --pack "$PACK" --stock "$STOCK" \
  --trace "$capture/layers.f32" --probe-scores "$capture/probe.json" \
  --output "$capture/layers.json"
```

`min_cos` is the lowest cosine across the eight token positions. `max_rel_l2` is the largest L2 difference divided by the native row's L2 norm. The four residual streams are compared individually. The free-running residual includes all preceding layers. The matched-input measurements restart a sublayer from its actual native input. The forced-route FFN control also reuses the eight native expert IDs and their weights. The Engram comparison reconstructs the deferred layer-0 residual using Basalt's four injection gates before comparing the layer-1 update.

### Matched-input guardrail on Randy

| Eight forced targets | Deployed min cosine | Deployed max relative L2 | Official min cosine | Official max relative L2 |
| --- | ---: | ---: | ---: | ---: |
| GDN layer 0 output | 0.999955 | 0.009481 | 0.999955 | 0.009524 |
| Engram layer 1 output, four streams | 0.999993 | 0.003773 | 0.999995 | 0.003856 |
| QSA layer 3 output | 0.999917 | 0.012871 | 0.999912 | 0.013376 |
| Four-stream attention HC mix, worst layer | 0.999988 | 0.004871 | 0.999685 | 0.027014 |

Every mixer had cosine above 0.9995 on matched inputs. The FP32 Engram increment reproduced the native increment within relative L2 of 0.00000148 on the deployed pack and 0.00000219 on the official pack. On the official pack, reproducing E4M3 activation encoding in layer 0 reduced the HC mix error from 0.011711 to 0.000598.

Routing amplified those local differences. On the native router inputs, top-eight expert membership agreed in all 312 comparable token-layer pairs per pack. Replaying whole blocks from the native residual changed membership in 12 pairs on the deployed pack and 18 on the official pack. In official layer 1, only position 6 changed experts. Substituting the stock choices and weights at the same trainer FFN input reduced that block's maximum relative L2 from 0.216422 to 0.024144. With all preceding errors carried forward, maximum stream relative L2 reached 0.585722 and 0.461906 respectively. These results attribute part of the observed score drift to activation precision and routing on this sequence. They give no indication of a misplaced Engram, GDN, QSA or HC operation here. [Deployed layer report](../tests/fixtures/qwen4_layers_4dbca9ce.json) · [Official layer report](../tests/fixtures/qwen4_layers_bf55f01d.json)

## Run the quantized trainer

Build the headless training path from Basalt commit `bf55f01d0fcaa512f683524e24eaae744f4209d8`. Set `TRAINER` to the absolute path of this repository and run the following in a clean checkout of Basalt.

```bash
git switch --detach bf55f01d0fcaa512f683524e24eaae744f4209d8
git apply "$TRAINER/native/basalt-qwen4-training.patch"
git apply "$TRAINER/native/basalt-qwen4-replay.patch"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp
cmake --build build --target basalt
export GAMPO_BASALT_ENGINE="$PWD/bin/basalt"
export GAMPO_EXPERT_PROFILE="$PWD/data/profiles/qwen4exp-40x256.prof"
cd "$TRAINER"
python tests/check_qwen4_stock.py --pack "$PACK" --stock "$STOCK" --profile "$HW_PROFILE"
```

The trainer passes the read-only file descriptor of its mapped pack to Basalt and requests one document per native session. Each extra visit gets fresh KV and GDN state. It reads FP32 middle residuals and head inputs and computes the loss using vocabulary tiles in K3. A BF16 replay supplies the adjoint of the frozen blocks downstream of each trainable overlay. Set `bf16_reference=True` when constructing `Qwen4Model` to reproduce the earlier BF16 hidden-state comparison.

On Randy the asymmetric native path used three stages, with layers 0–11 on the 5060 Ti, 12–27 on the 5070 and 28–39 back on the 5060 Ti. The stock peer run used the grouped NVFP4 kernel. The training path selects that same kernel even for a fully resident layer. Changing placement alone in unmodified Basalt changed target scores by up to 0.426323 nats at cut 12 and 0.330956 at reversed cut 28. With the three-stage placement and grouped kernel, the native head inputs matched the stock inputs bit-for-bit on both packs. Through the trainer's public forward and tiled head, maximum drift was 0.00000048 nats on the official pack and 0.00000239 on the deployed pack.

### Split text-verifier drafter comparison

Apply `native/basalt-qwen4-dflash-split.patch` after the training patch in the pinned checkout and rebuild the engine. Run this comparison on a dual-GPU host with the official pack, which includes both drafters. On the asymmetric host set `GAMPO_MIDDLE_ON_GPU1=1` in addition to the grouped NVFP4 setting.

```bash
GAMPO_GROUPED_NVFP4=1 python tests/check_qwen4_drafters.py \
  --engine "$GAMPO_BASALT_ENGINE" --basalt-source "$BASALT_SOURCE" --pack "$PACK"
```

Each drafter must reproduce both continuations from the no-draft verifier, accept at least one draft and reject at least one on each prompt. The test compares a single text slot at context 256. [Randy's T=1 result](../tests/fixtures/qwen4_drafters_asymmetric_t1.json)

### Quantized overlay backward smoke

`tests/check_qwen4_overfit.py` uses eight fixed teacher-forced labels, seed 818 and rank 16. It checks the zero-gate loss against stock before the first update. It then requires a strict decrease after each of four optimizer updates. It also checks that all active gradients are finite and nonzero once the gate opens, and that the unused T=3 parameters receive zero gradient.

```bash
python tests/check_qwen4_overfit.py --pack "$PACK" --profile "$HW_PROFILE" \
  --stock "$STOCK" --lr 0.01 --output overfit.json
python tests/check_qwen4_direction.py --pack "$PACK" --profile "$HW_PROFILE" \
  --stock "$STOCK" --output gate-direction.json
```

The direction probe changes only the four exit gates along the direction of the first Adam proposal. For each point it runs the native coda and scores the selected tokens. Its seven measurements distinguish losses on opposite sides of the initialization and expose sensitivity to update size. The observed changes include activation rounding and discrete routing.

### Incremental middle-pass comparison

Build `strata_qwen4_loop` in the trainer's Linux CUDA build. The training path and the incremental verifier use this same shared object for the overlay forward. Each stream row has a fixed reduction order at either decode or prefill widths. The middle-stage CUDA graph completes the deferred HC write and keeps the residual on its owning device. PyTorch differentiates the equivalent low-rank update for the backward pass.

The experimental `native/basalt-qwen4-loop.patch` applies after the training and split-DFlash2 patches. Its Linux build uses the OpenSSL Crypto development headers for the base SHA-256 check. Set `GAMPO_BASALT_ENGINE` to the independently built training engine and pass the loop-enabled binary as `--engine`. The diagnostic writes each standalone test overlay and the measured score rows to the result directory.

```bash
cmake --build "$TRAINER/csrc/build" --target strata_qwen4_loop
export GAMPO_LOOP_LIBRARY="$TRAINER/csrc/build/bin/libstrata_qwen4_loop.so"
cmake -S "$BASALT_SOURCE" -B "$BASALT_SOURCE/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp \
  -DGAMPO_LOOP_INCLUDE="$TRAINER/csrc" -DGAMPO_LOOP_LIBRARY="$GAMPO_LOOP_LIBRARY"
cmake --build "$BASALT_SOURCE/build" --target basalt
export LOOP_ENGINE="$BASALT_SOURCE/bin/basalt"
cd "$TRAINER"
python tests/check_qwen4_overlay_cuda.py
mkdir -p runtime-check
python tests/check_qwen4_runtime.py --pack "$PACK" --stock "$STOCK" \
  --profile "$HW_PROFILE" --engine "$LOOP_ENGINE" --output runtime-check/result.json
```

Pass `--dtype bf16` to serialize and score a BF16 overlay through the same native loader. The default is FP32.

The first build passed zero-gate identity on Randy and failed the active-gate comparison. Its rolled score rows and the independent trainer targets are recorded in the [initial comparison](../tests/fixtures/qwen4_native_loop_asymmetric_initial.json).

### Native activations for BF16 backward replay

Apply `native/basalt-qwen4-replay.patch` after the training patch and rebuild the headless Basalt engine. The same stock and overfit commands above exercise this version. A gradient-enabled visit captures the two mixed inputs, two four-stream residuals and the selected expert IDs and weights per layer. Each replayed Jacobian uses those forward values. K2 differentiates the normalized probabilities within the native top-eight set. K3 continues to score the real quantized head.

For eight tokens the coda tape occupies about 7.76 MiB of temporary storage. It is memory-mapped on the host and released with the autograd graph. The plain T=1 path and inference-only sweeps omit the tape. The rowwise native replay and original Torch-overlay overfit traces are recorded for both hardware profiles in [the fixed-minibatch comparison](../tests/fixtures/qwen4_overfit_native_replay.json).

## Exit gate on the official pack

Eight held-fixed next-token targets, seed 818, rank 16, FP32 master overlay and four Adam updates at 0.010 were identical across hosts. Each row uses the integrated CUDA overlay forward and BF16 backward replay evaluated at native block inputs and expert routes.

| Hardware | Worst T=1 error, nats | T=2 mean CE before and after each update | Peak GPU 0 / GPU 1, MiB |
| --- | ---: | --- | ---: |
| 5060 Ti + 5070 | 4.77e-7 | 7.715464 → 7.686017 → 7.581128 → 7.319959 → 6.522272 | 14,870 / 10,339 |
| Two 5060 Ti | 4.77e-7 | 7.715464 → 7.686017 → 7.580349 → 7.232467 → 6.395014 | 12,949 / 13,615 |

The first update opened the gate. Each subsequent backward pass produced finite, nonzero gradients for the down projection, up projection, step embedding and exit gates. Every unused T=3 parameter had zero gradient. These fixed-minibatch results establish that the approximation can train the overlay on both profiles. Held-out performance needs a separate experiment. [Asymmetric trace](../tests/fixtures/qwen4_overfit_asymmetric_cuda_replay.json) · [Symmetric trace](../tests/fixtures/qwen4_overfit_symmetric_cuda_replay.json)

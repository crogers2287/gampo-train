# V.1 verification report (2026-12-06)

**Setup:**
- Hardware: RTX 4070 Ti SUPER 16 GB (sm_89).
- Software: CUDA 13.2, MSVC 2022, PyTorch 2.11+cu128.
- Model: Ling-3.0-tiny.
- Real activations from 2 training packs at layers 1, 11 and 23, unless noted.
- The kernels were also compiled for sm_120 (RTX 50-series), with no register spills (`ptxas -v`).

The gates run in order, and a failing gate stops the run. The first gate run found a broken fast-path loss kernel and a
too-coarse int8 reference. Both were fixed before the results below. A gate was never loosened to pass.

## Gate 1: op parity

**K2 routing:**
- **Exact:** expert ids and permutation are identical to the PyTorch reference in all 6 cases (24,576 token-layer
  routings, no tie-breaking differences).
- **Routing weights and their backward:** within 5e-7.

**K1 experts on int8 per-row weights.** Both the kernel and the trainer's bf16 reference are compared against an fp32
reference. Fast and deterministic paths give identical numbers.

| layer | max relative error: kernel (y / dx / dw) | max relative error: bf16 reference (y / dx / dw) |
|---|---|---|
| L1 | 5.3e-3 / 3.7e-3 / 3.0e-3 | 5.0e-3 / 9.7e-3 / 4.1e-3 |
| L11 | 5.4e-3 / 4.5e-3 / 3.5e-3 | 5.4e-3 / 1.2e-2 / 4.4e-3 |
| L23 | 1.1e-2 / 3.5e-3 / 3.8e-3 | 1.0e-2 / 6.3e-3 / 5.7e-3 |

**K1 experts on native GGUF blocks**, against gguf-py dequantization followed by an fp32 matmul. The dequantizers are
bit-exact against ggml's `ggml-quants.c` on the CPU for Q8_0, Q6_K, IQ3_XXS and IQ3_S.

| file (types) | worst relative error: y / dx / dw |
|---|---|
| UDx-Q3 (IQ3_XXS / IQ3_S) | 8.2e-3 / 5.1e-3 / 5.9e-3 |
| UDx-Q6 (Q6_K / Q8_0) | 5.8e-3 / 5.5e-3 / 6.6e-3 |

**K3 fused loss** (CE + top-20 KD + top-16 anchor KL), fast and deterministic:
- Per-token differences are at most 2.5e-7.
- The gradient to the hidden states is within 5.2e-3 relative.

## Gate 2: model gates with all kernels on (`--moe-kernel fused --loss-kernel fused --deterministic`)

- Causality (T=1, T=2): prefix logits are bit-identical (0.0) when later tokens change.
- Packed-segment isolation (T=1, T=2): 0.0.
- Zero-init adapter identity: 0.0.
- Gradients flow to the adapter, and the base weights are unchanged after an optimizer step.
- Packed vs alone: 0.0011 / 0.0015 nats/token.
- Parity against the llama.cpp engine (Q8_0, 40 items): +0.0008 / +0.0010.

## Gate 3: 600 held-out items (teacher-forced NLL, nats/token)

| model | reference | kernels | difference |
|---|---|---|---|
| stock, int8 experts | 0.40467 | 0.40477 | +0.0001 |
| with a loop adapter (T=2) | 0.38046 | 0.38055 | +0.0001 |
| stock, native UDx-Q3 GGUF experts | engine: 0.4317 | 0.43188 | +0.0002 |

An independent rerun gave +0.00016 / +0.00011 / +0.00015. The fast path is not bitwise deterministic run to run;
`--deterministic` is.

Native IQ3 experts load in about 1 s and take 4.7 GB on the GPU, vs 8.9 GB for int8.

## Gate 4: training parity (250k tokens, 1-pass gate adapter, same seeds)

| run | step 10 CE | step 40 CE | final NLL (600 items) | labelled tok/s |
|---|---|---|---|---|
| reference | 0.4058 | 0.4749 | 0.386501 | ~1,000 |
| fused MoE only | 0.4065 | 0.4750 | 0.386571 | ~3,650 |
| fused MoE + loss | 0.4055 | 0.4749 | 0.386503 | ~4,180 |

## Gate 5: speed and memory (pack 4096 × 2, 8 measured steps)

| config | 1-pass tok/s | 1-pass peak reserved | loop tok/s | loop peak reserved |
|---|---|---|---|---|
| reference | 979 | 13.90 GB | 960 | 14.95 GB |
| + K1/K2 (int8) | 3,760 | 12.91 GB | 3,057 | 14.20 GB |
| + K3 | **4,247** | **11.76 GB** | **3,358** | **11.76 GB** |
| + K4 deterministic | 3,872 | 11.76 GB | 3,121 | 11.76 GB |
| native UDx-Q3 GGUF | 4,186 | **6.41 GB** | 3,295 | **8.77 GB** |
| native UDx-Q6 GGUF | 3,743 | 9.90 GB | 2,921 | 12.28 GB |

**Tile-dequant MMA vs ggml MMQ** (one layer forward):
- At training sizes (4k-8k tokens) the tile kernel is 1.73-1.75× faster on IQ3 and 1.16-1.20× faster on Q6_K/Q8_0.
- At 1k tokens MMQ is faster. Use MMQ for small-batch inference.

## Known limits

- **Ling-3.0-tiny only so far.** Expert shapes are 128 × (1024+512) × 1536.
- **Windows build scripts only.** CMake itself is portable but untested elsewhere.
- **No weight gradient for routed experts:** they are frozen by design.
- The loop-specific fused mixer is not written yet.

# Phase 1 & 2: Linux/Blackwell Port, `.basalt` NVFP4 Kernels & Qwen4-35B-A3B

## 1. Linux Build System (`csrc/CMakeLists.txt`)
Replace Windows `build.ps1` (MSVC / `.dll`) with a Linux CMake + `nvcc` build:
- Target architecture: `-gencode arch=compute_120,code=sm_120` (with optional `86;89;120` flag for portability).
- Emit `libstrata_train_kernels.so` (CUDA kernels) and `libstrata_train_torch.so` (`torch.ops.strata_train` PyTorch C++ extension).
- Emit `test_dequant_cpu` executable for bit-exact verification of NVFP4 and `dense_i8` / `hc_fp8` dequantizers.
- Build `sidecars/ledger` with `cargo build --release` targeting `sidecars/ledger/target/release/ledger`.

## 2. `.basalt` v2 Pack Loader
Implement a zero-copy `mmap` reader for `.basalt` v2 files covering:
- **Routed Experts (NVFP4):** 4-bit E2M1 weights + 16-element FP8 (E4M3) micro-block scales + per-tensor FP32 scale.
- **Dense Projections (`dense_i8`):** Per-row int8 weights for attention, GDN, QSA, and shared experts.
- **4-Stream Hyper-Connections (`hc_fp8`):** E4M3 FP8 mixing matrices across 78 sites per pass.
- **Layer-2 Engram / PLE Table:** Keep in host RAM (`mmap`) with fast async gather (16 rows/token, `requires_grad=False`).

## 3. CUDA Kernel Updates (`csrc/`)
### `K1`: Fused Grouped MoE Experts (NVFP4 -> BF16)
- Generalize templated dimensions from `Ling-3.0-tiny` (128 experts) to runtime/config-driven Qwen4-35B-A3B geometry:
  - `num_experts = 256`, `top_k = 8`, `hidden_size = 2048`, `moe_intermediate_size = 512`.
- Implement shared-memory NVFP4 dequantizer:
  `w_bf16 = dequant_e2m1(q4) * fp8_e4m3_to_fp32(s_block) * s_tensor`
- Experts remain **frozen** (forward + input/routing-weight backward only; no expert weight gradients).
- *(Optional Phase 1.5 optimization):* Add native Blackwell `sm_120` FP4 Tensor Core MMA path after BF16 dequant path passes parity.

### `K2`: GPU Router (Top-8 Qwen4 Routing)
- Adapt forward and analytical backward from Ling's group-limited sigmoid router to Qwen4-35B-A3B's exact top-8 routing math (softmax/sigmoid normalization per Qwen4 config), maintaining zero host-device syncs.

### `K3`: Fused Tiled Vocabulary Loss (248,320 Vocab)
- Keep tiled `[tokens, vocab]` computation so logits are never materialized in VRAM.
- Support three modes:
  1. **Plain-text Cross-Entropy (SFT)** (no teacher logprob cache required).
  2. **CE + Anchor KL** against stock model top-16 logits (prevents catastrophic forgetting).
  3. **RLVR / GRPO Policy Gradient + Anchor KL** (computes per-token logprobs and group-normalized advantage-weighted loss directly over vocab tiles).

### `K4`: Deterministic Mode & Parity Gates
- Preserve fixed reduction order so `tests/` can verify:
  - `test_dequant_cpu`: exact match against Basalt's NVFP4 / `dense_i8` reference.
  - Sequence packing causality & isolation (zero cross-document gradient leakage).
  - Gradient check (`torch.autograd.gradcheck` / finite-diff) on router, 4-stream gates, and loop overlay.

## 4. Qwen4-35B-A3B `model.py` & 2-GPU Pipeline Split
- **30 Gated DeltaNet (GDN) layers:** Wire via `flash-linear-attention` (`fla`) with gradient checkpointing.
- **10 Qwen Sparse Attention (QSA) layers:** Implement/wire block-indexer forward + backward (4-token blocks, top-512 blocks = 2,048 tokens).
- **4-Stream Gated Residuals:** Expose rank-256 gate sites cleanly for optional adapter injection.
- **2-GPU Pipeline Parallelism (`torch.distributed` / simple 2-stage PP):**
  - Read layer split from `configs/hardware_profiles.yaml`.
  - Support asymmetric splits (e.g., `gpu0: 0..21`, `gpu1: 22..39` or placing the looped middle block on the RTX 5070 12GB to leverage its ~50% higher memory bandwidth while GPU0 16GB holds prelude + coda + tiled loss).

# Master Engineering Specification: Basalt + Strata-Trainer Looped RSI Pipeline

## 1. Objective
Build an end-to-end, local-first **Recursive Self-Improvement (RSI)** training and deployment pipeline for **Qwen4-35B-A3B** running on **Basalt (`.basalt` v2 NVFP4 packs)** by:
1. Porting `InsanelyBiased-Strata-Trainer` from Windows (`sm_89`/MSVC) to **Linux (`sm_120` Blackwell)** with native `.basalt` v2 support.
2. Implementing a **standalone middle-layer loop overlay** (inspired by `alesha-pro/Looped-Qwen3.8-Flash-Next`) that freezes the `.basalt` base pack completely—eliminating compounding quantization drift.
3. Adding a **Stage 1 SFT warm-up** and **Stage 2 nightly RLVR/GRPO** loop with automated trajectory curation, `sidecars/ledger` matched-control gating, and `systemd` handoff.

## 2. Target Hardware Profiles (Blackwell `sm_120`)
Both target rigs use NVIDIA Blackwell consumer GPUs (`sm_120`, 5th-gen Tensor Cores, native BF16 and FP4 support, GDDR7):

| Profile | GPUs | Total VRAM | Memory Bandwidth | Partitioning Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **`dual_5060ti_16gb`** | 2x RTX 5060 Ti (16 GB) | **32 GB** (Symmetric) | ~448 GB/s each | Balanced 2-stage pipeline split (20 layers / 20 layers). |
| **`5060ti_16gb_plus_5070_12gb`** | 1x RTX 5060 Ti (16 GB) + 1x RTX 5070 (12 GB) | **28 GB** (Asymmetric) | ~448 GB/s + ~672 GB/s | Asymmetric 2-stage pipeline split: GPU0 (16 GB) holds prelude + more layers + tiled loss/optimizer states; GPU1 (12 GB) holds compute-heavy middle loop slice to exploit higher bandwidth/SMs. |

*Note:* The frozen 20.5B Layer-2 Engram/PLE n-gram embedding table stays in host RAM (mmap/pinned) and fetches only 16 rows per token, keeping GPU VRAM focused on the 35B NVFP4 MoE backbone (~15–19 GB), KV/activation buffers, and the tiny FP32/BF16 loop overlay.

## 3. Core Architecture Constraints
- **Immutable Base Weights:** Never chain daily merges into `dense_i8` or `hc_fp8`. The base `.basalt` file is read-only. All nightly updates are saved to standalone BF16/FP32 overlay checkpoints (`overlay_latest.safetensors`).
- **Parity-First Engineering:** Every kernel change (`K1`–`K4`) must pass CPU/GPU bit-exact or `<1e-4` nats/token parity gates before running any multi-hour training job.
- **No Unverified Self-Training:** Nightly curation only admits trajectories verified by an external oracle (unit tests, compiler/linter exit codes, JSON schema validators, or explicit user corrections) blended with a 20–30% replay buffer.
- **Fail-Safe Promotion:** If the nightly candidate fails the canary suite, hidden holdout, or `T=2` vs `T=1` ledger gate, `active_overlay.safetensors` remains on yesterday's known-good checkpoint and Basalt restarts automatically.

## 4. Phased Build Order
- **Phase 1:** Linux CMake/nvcc build (`sm_120`) + `.basalt` v2 reader + `K1` NVFP4 dequantizer + `K2`/`K3`/`K4` generalization for Qwen4-35B-A3B.
- **Phase 2:** Qwen4-35B-A3B `model.py` (30 GDN via `fla`, 10 QSA, 4-stream hyper-connections, frozen Engram) + 2-GPU asymmetric pipeline support.
- **Phase 3:** Middle-layer loop overlay (`T=1, 2, 3`) in trainer + Basalt runtime hook (`--loop-passes`, per-pass KV slots, DFlash2 bridge preservation).
- **Phase 4:** Stage 1 SFT warm-up + Stage 2 RLVR/GRPO loss extension on `K3` + `curate.py`, `gate.py`, `sidecars/ledger` integration, and `systemd` nightly automation.

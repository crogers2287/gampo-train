# STEER.md — Live Guardrails for CodeX (`gampo-train`)

> **How to use this file:** Read this before starting any task or resuming a run. If anything in `basalt_strata_rsi_handoff/` conflicts with this file, **this file wins**.

---

## 0. Immediate Repo Override
* **Work directly in this repository (`gampo-train`).** Do **not** re-clone `tyoung515-svg/InsanelyBiased-Strata-Trainer`.
* First command on a fresh workspace:
  ```bash
  git submodule update --init --recursive
  ```
* Keep `basalt_strata_rsi_handoff/` intact as reference specs.

---

## 1. Current Active Phase
* **Active Phase:** **Phase 1 — Linux/Blackwell (`sm_120`) Build + `.basalt` v2 Loader + `K1` NVFP4 Parity**
* **Do NOT start Phase 2** (Qwen4 loop overlay / Basalt runtime hook) until Phase 1's parity gates pass and are committed.

### Phase 1 Exit Criteria (Must Pass Before Moving On)
1. Linux CMake + `nvcc` build compiles cleanly for `sm_120` and emits `.so` libraries (no Windows `.dll` / `build.ps1` leftovers in Linux paths).
2. `.basalt` v2 `mmap` loader reads NVFP4 routed experts, `dense_i8`, `hc_fp8`, and host-RAM Engram tables without copying the full pack into VRAM.
3. `K1` shared-memory NVFP4 dequantizer (`x = x_q * s_block * s_tensor`) passes `test_dequant_cpu` / numerical parity against reference dequantization.
4. `K4` deterministic gradient & sequence-packing causality checks pass on Qwen4-35B-A3B geometry (`256` experts, `hidden_size=2048`, `moe_intermediate_size=512`).

---

## 2. Non-Negotiable Guardrails
1. **Immutable Base `.basalt` Pack:** Never mutate, overwrite, or re-quantize the base `.basalt` file during training or nightly runs. All learned parameters live in standalone FP32/BF16 overlays (`overlay_*.safetensors`).
2. **Strict Dual-GPU VRAM Ceilings (`sm_120`):**
   * `dual_5060ti_16gb`: 16 GB + 16 GB (symmetric).
   * `5060ti_16gb_plus_5070_12gb`: 16 GB (GPU 0) + **12 GB hard ceiling** (GPU 1). Keep optimizer states, prelude/coda, and `K3` loss on GPU 0; place the compute-heavy looped middle slice on GPU 1.
3. **Never Materialize 248k Logits:** All cross-entropy, Anchor KL, and GRPO/RLVR losses **must** go through `K3`'s tiled vocabulary loss kernel. Do not fall back to `torch.nn.functional.cross_entropy` over `[tokens, 248320]`.
4. **No Fake Passes or Stubbed Kernels:** Do not mock CUDA kernels, relax tolerances to hide NaN/drift, or skip backward-pass checks to make tests turn green. If a kernel fails parity, stop and report the exact mismatch.
5. **RLVR Ready, Not Pure SFT Only:** Remember that `T=2` loop adapters tie 1-pass adapters under pure SFT. Keep `K3` and the trainer loop clean for Stage 1 SFT warm-up → Stage 2 GRPO/RLVR updates.

---

## 3. Common Pitfalls to Avoid
* **Attention mismatch:** `Ling-3.0-tiny` uses KDA; `Qwen4-35B-A3B` uses **30 Gated DeltaNet (GDN)** layers (`flash-linear-attention`) + **10 Qwen Sparse Attention (QSA)** layers + **4-stream Gated Residuals (Hyper-Connections)**. Do not wire KDA into Qwen4.
* **Router mismatch:** `K2` is originally sigmoid group-limited top-k for Ling; adapt both forward and analytical backward to Qwen4's top-8 routing.
* **Chained merges:** Never merge nightly adapters back into `dense_i8` / `hc_fp8` repeatedly. Always warm-start the BF16/FP32 overlay over the immutable base.

---

## 4. Commit & Checkpoint Protocol (For Human + Reviewer Steering)
After each logical sub-step (e.g., CMake build, `.basalt` reader, `K1` NVFP4 kernel, `K2` router):
1. Run the relevant unit/parity tests.
2. Make a **small, atomic commit** with a clear message (`phase1: add linux cmake sm_120 build`).
3. Append a 5-line entry to `PROGRESS.md` (create it if missing):
   * **Commit / Step:**
   * **What changed:**
   * **Tests run & result:**
   * **Peak VRAM (GPU 0 / GPU 1):**
   * **Blockers / Next step:**

When a phase's exit criteria are met, **pause and wait for `STEER.md` to be updated** before starting the next phase.
# STEER.md — Autonomous Execution & Verification Guide for CodeX (`gampo-train`)

> **Authority:** Read this file before writing code or resuming work. If anything in `basalt_strata_rsi_handoff/` conflicts with this file, **this file wins**.

---

## 0. Current Baseline & Autonomous Resume
Work directly in this repository (`gampo-train`). Do **not** re-clone `tyoung515-svg/InsanelyBiased-Strata-Trainer`. Before taking action, run `git status && git log -n 10 --oneline` and read `PROGRESS.md`.

### Already Verified (Do Not Redo Unless Regressed)
* **Linux + Blackwell (`sm_120`) Build:** Both ELF libraries built cleanly with CUDA 13.2 / Torch 2.14.0+cu130 (MMQ enabled), `sm_120` codegen confirmed via `cuobjdump`, PyTorch extension registered, and CTest passing.
* **Basalt v2 Read-Only Loader:** Live 45.37 GB pack (40 layers, 256 experts/layer) opened with zero GPU allocation, v6 type-40 expert layout validated, and all three FP32 scales verified against the trailer.
* **K1 NVFP4 Tile Parity:** Bit-exact match across all 3,145,728 BF16 weights of layer 0 expert 0 on CPU and RTX 5060 Ti against Basalt's independent C reference, with SHA-256 read-only integrity confirmed.

### GPU Access & Host Authorization
* **Randy (`5060 Ti 16GB + 5070 12GB`):** You are authorized to stop or pause whatever service/worker is holding VRAM on the RTX 5070 as needed to clear it for hardware gates, Phase 1/2 parity tests, and asymmetric 2-GPU runs.
* **`tenspeed` (50-series GPUs):** You are authorized to use the 50-series cards on `tenspeed` at will for builds, single/multi-GPU parity gates, and training runs.

### Autonomous Mode & Hard Stops
Continue straight through **Remaining Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5** without pausing for human approval between phases, **provided every exit gate for the current phase passes**.

**Only pause if you hit a hard stop:**
1. A numerical parity or gradient check fails and cannot be resolved cleanly without relaxing tolerances.
2. Peak VRAM exceeds the hard ceiling for the target hardware profile (12 GB on GPU 1 for the asymmetric `5060ti_16gb_plus_5070_12gb` profile).
3. Missing external credentials, datasets, or model weights that cannot be mocked/downloaded automatically.

---

## 1. Non-Negotiable Guardrails
1. **Immutable Base `.basalt` Pack:** Never mutate, overwrite, or re-quantize the base `.basalt` file (`NVFP4` experts, `dense_i8`, `hc_fp8`). All learned parameters live in standalone FP32/BF16 overlays (`overlay_*.safetensors`).
2. **Dual-GPU Blackwell (`sm_120`) Ceilings:**
   * `dual_5060ti_16gb`: 16 GB + 16 GB (symmetric).
   * `5060ti_16gb_plus_5070_12gb`: 16 GB (GPU 0) + **12 GB hard ceiling** (GPU 1). Keep optimizer states, prelude/coda, and `K3` loss on GPU 0; place the compute-heavy looped middle slice (`L12..27`) on GPU 1.
3. **Never Materialize 248k Logits:** All cross-entropy, Anchor KL, and GRPO/RLVR losses **must** run through `K3`'s tiled vocabulary loss kernel. Never fall back to `torch.nn.functional.cross_entropy` over `[tokens, 248320]`.
4. **No Fake Passes or Stubbed Kernels:** Do not mock CUDA kernels, relax tolerances to hide NaNs/drift, or skip backward checks to make tests pass.
5. **Architecture Fidelity (`Qwen4-35B-A3B`):**
   * 30 Gated DeltaNet (GDN) layers via `flash-linear-attention` + 10 Qwen Sparse Attention (QSA) layers + 4-stream Gated Residuals (Hyper-Connections). Do not wire Ling's KDA into Qwen4.
   * `K2` router must match Qwen4's top-8 routing (forward + analytical backward).

---

## 2. Phase Roadmap & Mandatory Exit Gates

### Phase 1 (Remaining) — Finish `K1`–`K4` & Clear 5070 Hardware Gate
* Clear the RTX 5070 on Randy (or run on `tenspeed`) to close the pending 5070 hardware gate.
* Wire the three verified FP32 NVFP4 scales into **K1's fused grouped MoE forward and input/routing backward passes**.
* Generalize **K2** (Qwen4 top-8 router forward + analytical backward) and **K3** (248k tiled vocabulary loss + Anchor KL).
* Pass **K4** deterministic gradient & sequence-packing causality checks on `Qwen4-35B-A3B` geometry (`256` experts, `hidden_size=2048`, `moe_intermediate_size=512`).
* **Gate:** All unit, parity, and gradient tests pass on Blackwell hardware. Commit and log to `PROGRESS.md`.

### Phase 2 — Middle-Layer Loop Overlay (`L12..27`) & Basalt Runtime Hook
* Standalone FP32/BF16 loop overlay (`T=1, 2, 3`) over the immutable `.basalt` base.
* Basalt runtime support (`--loop-passes`, per-pass KV/GDN state slots, DFlash2 bridge preservation).
* **Gate:** `T=1` output matches stock base within floating-point tolerance; `T=2` executes cleanly within dual-GPU VRAM ceilings without KV/GDN state corruption.

### Phase 3 — Stage 1 SFT Warm-Up & Stage 2 GRPO/RLVR Trainer
* Plain-text SFT loader + Stage 1 loop-gate stabilization.
* Stage 2 GRPO/RLVR update loop over `K3` (with Anchor KL penalty) supporting multi-rollout (`G=4`) verifier-scored coding trajectories.
* **Gate:** End-to-end training step (forward, verifier reward, GRPO/RLVR backward, overlay checkpoint save/reload) runs cleanly on both hardware profiles with no NaNs and stable VRAM.

### Phase 4 — Nightly RSI Orchestration & Automated Gating
* Implement `scripts/curate.py` (verified wins + user corrections + 20–30% replay buffer; discard unverified chatter).
* Implement `scripts/gate.py` wired to `sidecars/ledger` (Canary suite + Hidden holdout + Ledger verdict).
* Verify `scripts/rsi_orchestrator.py --dry-run` end-to-end (stop → curate → train → gate → atomic symlink promote/rollback → guaranteed Basalt restart via `systemd/rsi-night.service`).
* **Gate:** Dry-run passes cleanly, including simulated gate-failure rollback.

---

## 3. Phase 5 — Controlled Proof-of-Improvement Eval Harness
Build a reproducible evaluation suite under `eval/` to prove genuine improvement over the base model before enabling `rsi-night.timer`.

### A. 3-Arm Controlled Comparison (`eval/run_3arm_eval.py`)
Support evaluating and comparing three arms on the exact same immutable `.basalt` base:
1. **Arm A — Stock Base (`T=1`):** Untouched `Qwen4-35B-A3B` NVFP4.
2. **Arm B — Matched 1-Pass Adapter (`T=1`):** Same trainable parameter count and token budget as Arm C, no looping.
3. **Arm C — Looped Overlay (`T=2`):** Stage 1 SFT + Stage 2 GRPO/RLVR middle-layer loop.

### B. Tier 1 Benchmark: LiveCodeBench v6 Hard (`eval/lcb_hard.py`)
* Deterministic split of the 350 Hard problems into **200 training tasks** (`eval/splits/lcb_v6_hard_train_200.json`) and **150 locked holdout tasks** (`eval/splits/lcb_v6_hard_holdout_150.json`).
* Automated sandboxed unit-test runner returning binary pass/fail rewards (usable both as the Stage 2 RLVR verifier on the 200 train split and as the scorer on the 150 locked holdout).
* Fixed decoding settings (e.g., `temperature=0.2`, `pass@1` across 4–8 samples per problem) logging both **Pass@1** and **average emitted tokens per solved problem**.

### C. Tier 2 Benchmark: Local Repo & Tool-Call Suite (`eval/local_swe_harness.py`)
* Runner for local git-commit tasks (checkout pre-fix commit → run agent/model patch → execute `pytest`/`cargo test` → score pass/fail).
* Deterministic **Canary & Schema Suite** (`eval/canaries.py`): 20–30 checks verifying strict JSON tool-call formatting, diff application syntax, and basic sanity probes.

### D. Ledger Integration (`sidecars/ledger`)
Wire `eval/` outputs into `sidecars/ledger` to report:
1. **Locked Holdout Pass@1** (Arm C vs. Arm A and previous `T=2` checkpoint).
2. **`T=2` vs. Matched `T=1` Delta** (Arm C vs. Arm B).
3. **Tokens per Solved Problem** (flag verbosity hacking).
4. **Canary / Format Pass Rate** (must be 0 regressions).

* **Phase 5 Gate:** All eval scripts run end-to-end with unit tests on mock/sample tasks, split files are generated deterministically, and `sidecars/ledger` produces a valid 3-arm comparison report.

---

## 4. Commit & Progress Protocol
After every logical sub-step:
1. Run the relevant tests.
2. Make a small, atomic commit (`phaseX: concise description`).
3. Append a 5-line entry to `PROGRESS.md`:
   * **Commit / Step:**
   * **What changed:**
   * **Tests run & result:**
   * **Peak VRAM (GPU 0 / GPU 1):**
   * **Next step / Blockers:**

When **Phase 5** passes all gates, write a final summary in `PROGRESS.md` with exact commands to run the weekend LiveCodeBench v6 Hard 3-arm experiment and stop.
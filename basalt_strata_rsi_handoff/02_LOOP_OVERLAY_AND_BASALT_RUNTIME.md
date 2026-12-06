# Phase 3: Middle-Layer Loop Overlay & Basalt Runtime Hook

## 1. Overlay Architecture (Prelude / Looped-Middle / Coda)
Inspired by `alesha-pro/Looped-Qwen3.8-Flash-Next` (268 MB FP32 overlay, ~0.056% of base params), freeze the entire Qwen4-35B-A3B `.basalt` pack and attach a lightweight, standalone FP32/BF16 loop overlay:

- **Prelude (`L0..L11`, 12 layers):** Single-pass. Includes the Layer-2 Engram/PLE lookup.
- **Looped Middle Block (`L12..L27`, 16 layers):** Executed $T \in \{1, 2, 3\}$ times.
  - Contains lightweight per-pass loop adapters (rank-16/32 residual gates + input/output projection adapters + step embeddings so pass $t=2$ knows it is refining pass $t=1$).
  - Zero-initialized at the residual exit gate so $T=2$ starts near identity at step 0 of Stage 1.
- **Coda (`L28..L39`, 12 layers):** Single-pass. Feeds into the LM head / `K3` tiled loss.

*Note:* Make `prelude_end` and `loop_end` configurable in `configs/rsi_config.yaml` so you can sweep layer boundaries with `sidecars/ledger`.

## 2. Why Standalone Overlay > Nightly Merges
- `.basalt` NVFP4 + `dense_i8` + `hc_fp8` remains **100% immutable**.
- Nightly checkpoints are tiny (~50–150 MB `.safetensors` files), making versioning, rollback, and A/B testing instant.
- **Runtime Escape Hatch:** Running Basalt with `--loop-passes 1` bypasses the loop entirely for stock-speed, non-thinking queries.

## 3. Basalt Runtime Integration Spec
Add the following minimal runtime hooks to Basalt (referencing `alesha-pro/Strata`'s `feat/looped-qwen4exp` pattern):
1. **CLI / Config Flags:** `--loop-overlay <path.safetensors>` and `--loop-passes <1|2|3>` (default `2` when overlay is loaded).
2. **Per-Pass KV Cache & GDN Recurrent State:** Allocate distinct KV-cache slots (for QSA layers in `L12..27`) and distinct recurrent states (for GDN layers in `L12..27`) for each pass $t \in \{1..T\}$ so pass 2 does not overwrite pass 1's state.
3. **Speculative Decoding Compatibility:** Preserve DFlash2 / MTP bridge weights on the final coda output (`L39`) without disturbing draft alignment.

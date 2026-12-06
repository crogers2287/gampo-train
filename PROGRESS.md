# Phase 1 checkpoints

- **Commit / Step** — Adopt the supplied STEER.md for gampo-train.
- **What changed** — Recorded the phase boundary, immutable pack requirement, hardware limits and checkpoint protocol.
- **Tests run & result** — Verified the steering file against the supplied attachment and the recursive submodules against the trainer pins.
- **Peak VRAM (GPU 0 / GPU 1)** — No GPU work in this step.
- **Blockers / Next step** — Build and load the two Linux libraries on Blackwell.

- **Commit / Step** — Linux CMake and PyTorch loader.
- **What changed** — Added an sm_120 default, Linux Torch discovery and ABI selection, sibling library loading and a CPU-only CTest build.
- **Tests run & result** — Randy built both ELF libraries with MMQ enabled using CUDA 13.2 and Torch 2.14.0+cu130. cuobjdump found sm_120 code, the extension registered, and CTest passed on Randy and in a CPU-only build on fred.
- **Peak VRAM (GPU 0 / GPU 1)** — Build and CPU checks use host memory. The smoke test did not record device allocation.
- **Blockers / Next step** — Read real expert blocks and their three FP32 scales from a read-only pack mapping.

- **Commit / Step** — Basalt v2 read-only expert mapping.
- **What changed** — Added section bounds and overlap checks, v6 type-40 expert layout validation, per-projection scale lookup and borrowed NumPy block views.
- **Tests run & result** — Four loader tests passed on fred and Randy. The live pack opened with 40 layers and 256 experts per layer. The reader located layer 0 expert 0 at byte 834,666,496 and all three FP32 scales matched the independently read trailer.
- **Peak VRAM (GPU 0 / GPU 1)** — 0 / 0 bytes allocated by the host-only reader.
- **Blockers / Next step** — Decode those blocks on Blackwell and compare the BF16 bits against Basalt.

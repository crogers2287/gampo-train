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

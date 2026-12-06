# Phase 1 — Linux and Blackwell kernel parity

Start with one independently decoded expert tile from the deployed pack. The first milestone is to reproduce its BF16 bits on the CPU, load the same bytes through the trainer's read-only mapping, and reproduce those bits on Randy.

## Inspection baseline

The trainer is at `b7f9534`, with Strata at `3604824` and its llama.cpp at `db1f382`. The upstream CPU math script passes on `fred`. Its current checks cover Ling routing, a frozen-expert gradient identity, tiled loss math, and Python imports. The upstream CMake file links Torch through Windows import libraries, the Python loader looks for a DLL, and the existing CPU dequantization test uses ggml as its reference. [Trainer source](https://github.com/tyoung515-svg/InsanelyBiased-Strata-Trainer/tree/b7f953405993f471f21040c16ad948ecd36d88bf)

Randy has CUDA 13.2 at `/usr/local/cuda-13.2`. Its physical GPU 2 is a 5060 Ti with 16,311 MiB and GPU 1 is a 5070 with 12,227 MiB. Both report compute capability 12.0. Set the visible devices by UUID, in that order, to give the trainer logical GPUs 0 and 1. Randy's other two devices are 3090s. The symmetric profile needs a separate hardware run when a second 16 GB 5060 Ti is available.

The reference engine is on Randy at `~/basalt-q4/source`, revision `4dbca9ce`. Its pack is `/mnt/fred-storage/models/Qwen4-35B-A3B-nvfp4-basalt/Qwen4-35B-A3B-NVFP4.basalt`. A read of the header and index confirmed v2, 16 sections and 45,371,275,429 bytes. The adjacent `SHA256SUMS` supplies the expected digest. The local SSD copy matched the published SHA-256 before and after the hardware checkpoint (`48b940416767872aa20e604afdbbb42eab41c8ad4381d96a36045d8ebc98410a`). [Pack manifest](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt/blob/main/SHA256SUMS)

| Pack observation | Implementation consequence |
| --- | --- |
| `experts.layout` v6 describes 256 blobs per layer, each with separate FP32 gate, up and down scales in its trailer. Basalt decodes a 16-value group with a UE4M3 scale. The low nibbles give elements 0–7 and the high nibbles give elements 8–15. | Validate the three projections independently, including the last expert in the last layer. Use Basalt's CPU row decoder for the micro-block-scaled values and apply the matching projection trailer before BF16 rounding. [CPU reference](https://github.com/jesdga95/basalt/blob/4dbca9ce/src/kernels/cpu/ggml/ggml_quants.c#L1525) |
| `dense.index` is v3. Sampled attention and shared-expert tensors in `meta.tensors` are Q6_K. The head and PLE table are Q8_0. | Resolve each tensor's backing storage and encoding from the indices. Keep the 21,760,487,424-byte PLE tensor host-mapped and gather only the required rows. |
| Basalt's `hc8` stores signed int8 codes with FP16 scales per 32 columns. | Give HC8 its own decoder. Validate the requested per-row `dense_i8` and E4M3 `hc_fp8` variants against independently identified fixtures for those formats. |
| The pack specifies 256 experts, 8 selections and normalized weights. The engine uses softmax with a lower-index tie break. | Compare expert IDs, normalized weights and gradients against the pinned Qwen4 route. |

The reference implementation defines the container, the HC8 table and the router contract. [Container](https://github.com/jesdga95/basalt/blob/4dbca9ce/include/basalt/core/model_format.hpp) · [HC8 layout](https://github.com/jesdga95/basalt/blob/4dbca9ce/include/basalt/core/model_file.hpp) · [Router](https://github.com/jesdga95/basalt/blob/4dbca9ce/include/basalt/models/qwen4exp/kernels/native_router.hpp)

## Implementation order and acceptance

1. **Port the Linux build and loader.** Extend `csrc/CMakeLists.txt` and `strata_kernels/_ext.py` to discover the active PyTorch installation, use its C++ ABI and locate sibling libraries. Default the CUDA build to `sm_120`. Support a CPU-only parity target. Verify the two ELF libraries, `torch.ops.strata_train` registration, the embedded CUDA architecture, the existing ggml tests and the release ledger build.
2. **Establish the pack and CPU reference.** Open the base read-only and validate the section directory, relative offsets, index versions, sizes, shapes and scale spans before exposing views. Test malformed and truncated inputs. Take independent reference values from the pinned Basalt/ggml implementations and record the source digest and byte range for each fixture. Extend `test_dequant_cpu` to compare decoded bits, including scale boundaries, signed zero and different gate/up/down scales. Check the full file against its published digest before and after the real-pack test.
3. **Port K1 and K2.** Feed mapped expert tiles into the grouped K1 BF16 path for hidden size 2,048 and expert width 512. Compare forward, input gradients and routing-weight gradients with an independently dequantized reference. Assert expert weights have no gradients. Extend K2's selection, histograms, offsets, worklists and backward to 256 experts and top-8 with stable ties. Check empty experts and uneven routing. Use finite differences away from top-k boundaries and verify GPU routing introduces zero host synchronizations.
4. **Generalize K3.** Verify production tiling over 248,320 vocabulary entries, with plain CE, optional top-16 Anchor KL including residual probability mass, and differentiable selected-token log probabilities for GRPO. Compare loss and hidden gradients to a dense FP64 oracle on small batches, including a policy loss with fixed positive, negative and zero advantages plus Anchor KL. Exercise masks, overlapping anchor/label IDs and tile boundaries. Profile production shapes to ensure the loss never allocates full token-by-vocabulary logits. Rollouts, group rewards and the training update belong to Phase 4.
5. **Run K4 and record the hardware verdict.** Require bit-exact dequantization and fixed-order repeatability, zero cross-document gradient leakage, and absolute loss deviation below `1e-4` nats per scored token. Declare dtype-specific tolerances for tensor and gradient tests before running them. Check router gradients and isolated four-stream gate and loop-overlay equations against FP64 finite differences. Repeat model-level gates once the Phase 2 and Phase 3 modules exist. Run Phase 1 unit and kernel parity gates for both hardware profiles and record device UUIDs, toolchain, pack digest and measured peak allocation per device. Use the symmetric 20/20 split for budgeting. On the mixed profile assign layers 12–27 to logical GPU 1 and the prelude, coda, optimizer and tiled loss to logical GPU 0. Measure against each card's actual available memory. Full model placement and end-to-end memory qualification occur in Phase 2.

Phase 2 starts after both hardware runs and all Phase 1 unit and parity gates pass. A profile configuration check can be completed before hardware becomes available and recorded separately from its hardware verdict.

## First hardware checkpoint

On Randy, CUDA 13.2.86 and PyTorch 2.14.0+cu130 built and loaded both libraries with MMQ enabled. The CUDA library contains sm_120 cubins. The 5060 Ti ran the K1 shared-memory tile decoder over layer 0, expert 0 of the published pack. The CPU and GPU each matched a fresh build of Basalt's C reference at revision `4dbca9ceb6e9578f4a7b2d20bc2d9c5a25036694`. The comparison reads the reference bytes independently, applies the gate/up/down FP32 trailer and compares all 16 BF16 bits after round-to-nearest-even.

| Projection | First tile (16 rows × 64) | Whole projection | First tile BF16 SHA-256 |
| --- | --- | --- | --- |
| Gate | 0 / 1,024 mismatches | 0 / 1,048,576 | `ce3a8d828960d228222053fad7e75093ff0a80b8c4379c394c4c7d77f6c78fe7` |
| Up | 0 / 1,024 | 0 / 1,048,576 | `2ce8b6ef0f52dbc8ffede084ed0a324987a822ebea1cee186eaec30e6a2aac72` |
| Down | 0 / 1,024 | 0 / 1,048,576 | `871956af4a3c026ab920a5c171d6e6de1f00b42d3d9ebd0a4e30dffaa630ccc3` |

The 5060 Ti peaked at 2,686,976 allocated bytes and 23,068,672 reserved bytes in PyTorch's CUDA allocator. Those figures exclude the CUDA context and other processes. The initial 5070 run had 98 MiB free. After unloading the resident Qwen4 model, the RTX 5070 matched all three complete projections with the same allocator peaks. The resident model returned to ready state afterward.

To reproduce on Randy from the built checkout, use the command below. The test compiles the reference in a temporary directory. It stages only the selected expert's weights. The reader opens the pack read-only.

```bash
CUDA_VISIBLE_DEVICES=GPU-2400080e-509f-71da-cf64-eb3c690ce9c7 OMP_NUM_THREADS=2 \
  ~/vllm-q4/venv/bin/python tests/check_basalt_tile.py \
  --pack /mnt/model-ssd/qwen4-35b-a3b-nvfp4-basalt/Qwen4-35B-A3B-NVFP4.basalt \
  --basalt-source ~/basalt-q4/source --whole-expert
```

The subsequent K1–K4 runs cover both Blackwell profiles. The complete layer 0 and 3 packed tests matched the isolated-document CE and input gradients exactly on Randy and on each 5060 Ti on tenspeed. The 2,057-token QSA test crossed the indexer budget and verified zero gradient for all eight excluded tokens. Per-test memory measurements and the two pack revisions are recorded in [PROGRESS.md](../PROGRESS.md).

## One-copy Basalt v2 fixture

The official 34,384,266,479-byte pack at revision `6c7102b35b5ab96076652f771ad25fb6df8d5062` supplies the row-scaled matrices missing from Randy’s original pack. Its complete SHA-256 on Randy is `bf3508be2b110236fe6142182821ef774a7dce3fa18f0c5dc94cd7c49d2531fb`. The serving pack and this fixture occupy separate paths. [Pinned model](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/6c7102b35b5ab96076652f771ad25fb6df8d5062) · [Basalt v0.7.0 layout](https://github.com/jesdga95/basalt/blob/bf55f01d0fcaa512f683524e24eaae744f4209d8/docs/model-file/qwen4-35b-a3b.md)

`tests/check_basalt_dense.py --pack PATH --basalt-source SOURCE` compares four rows each of dense_i8, hc_fp8 and head_i8 to independent reads at fixed offsets. It also compares 32 scattered IQ4_NL Engram rows against the GGML C decoder and runs the full K3 reference comparison on the one-copy output head.

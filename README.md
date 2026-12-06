# Insanely Biased Strata-Trainer

Training kernels and a reference trainer for mixture-of-experts language models. This is the training side of
[InsanelyBiased Strata](https://github.com/tyoung515-svg/InsanelyBiasedStrata): the same quantized-expert formats the
engine serves, but with backward passes, so adapters and healing runs train against exactly the weights you deploy.

**Status: V.1 (experimental).**
- First target: [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (BailingMoeV3, 8B total /
  1.3B active, 128 experts, top-8).
- Tested on Windows with CUDA 13.2, MSVC 2022 and PyTorch 2.11 (cu128), on an RTX 4070 Ti SUPER.
- The Linux fork builds both shared libraries for sm_120. An RTX 5060 Ti reproduced the first real Qwen4 NVFP4 expert bit for bit. [Phase 1 measurements and reproduction](docs/PHASE-1.md#first-hardware-checkpoint)

## Goal

Bring model customization within reach of the hardware people actually have: consumer cards and older server cards,
not rented clusters.

- **Train against the deployed weights.** The kernels train directly against the quantized weights you will run, so a
  3-bit model can be adapted or repaired on an 8-12 GB card.
- **Honest comparisons.** The ledger keeps those runs comparable, so "it got better" means it got better.
- **Future planner UI.** Pick a model, your card and a method, and see whether it fits, how long it will take and
  what to compare it against, before you spend the GPU time.

## Hardware

V.1 peak VRAM, measured at the default batch of 2 × 4,096 tokens:

| what you train | peak VRAM | 8 GB card | 12 GB card | 16 GB+ card |
|---|---|---|---|---|
| 1-pass adapter, Q3 GGUF experts | 6.4 GB | yes | yes | yes |
| loop adapter (T=2), Q3 GGUF experts | 8.8 GB | needs a smaller batch (not yet measured) | yes | yes |
| 1-pass adapter, Q6 GGUF experts | 9.9 GB | no | yes | yes |
| either adapter, int8 experts | 11.8 GB | no | tight | yes |

About 4.7 GB of that is fixed: the model with Q3 experts. Most of the rest scales with the batch.

| GPU family | arch | status |
|---|---|---|
| RTX 40 series | sm_89 | **supported, tested** |
| RTX 50 series | sm_120 | Linux build and NVFP4 expert dequantization verified on RTX 5060 Ti |
| RTX 30 series, A40 / A100 / A-series workstation | sm_80 / sm_86 | uses the same instructions; needs a build flag and testing (next release) |
| H100 / H200 (rental) | sm_90, Linux | the V.1 kernels run on Hopper as written; needs the Linux build. Hopper-native kernels (wgmma/TMA) are a later speed-up |
| DGX Spark / GB10 | sm_121, ARM Linux | should work once there is a Linux build; forks welcome |
| V100, T4, RTX 20 series | sm_70 / sm_75 | no BF16 tensor cores: needs an FP16 tensor-core path (planned) |
| P40, P100, GTX 10 series | sm_60 / sm_61 | no tensor cores: needs an int8 (dp4a) / FP32 path (planned). The P40's 24 GB and fast int8 make it a good target. |

## What's in it

| Part | What it does |
|---|---|
| `csrc/` K1 | Fused grouped MoE experts, forward and input/routing-weight backward, on BF16 tensor cores. Expert tiles are dequantized in shared memory from **int8 per-row** or **native GGUF blocks (Q8_0, Q6_K, IQ3_XXS, IQ3_S)**, with no re-rounding. The experts are frozen, so there is no weight gradient. |
| `csrc/` K2 | GPU routing (sigmoid, group-limited top-k), stable permutation and tile worklist, with no host syncs, plus the analytical routing backward. |
| `csrc/` K3 | Fused output layer and loss over vocabulary tiles: CE + top-20 knowledge distillation (+"other" bucket) + an optional anchor KL to a reference model's top-16. The `[tokens, vocab]` logits are never stored. |
| `csrc/` K4 | Deterministic mode: fixed reduction order and batch-invariant shapes, so causality and packing-isolation tests are bit-exact. |
| `model.py`, `train.py`, `data.py` | A reference PyTorch trainer for Ling-3.0-tiny: loop adapters and matched 1-pass controls, packed sequences with exact per-segment causality, fixed token budgets, full-state resume. Kernels are behind `--moe-kernel fused --loss-kernel fused [--deterministic]`. |
| `tests/` | Op parity, model gates (causality, isolation, identity, gradients), 600-item eval parity, training parity, speed/VRAM benchmark. |
| `sidecars/ledger/` | A Rust tool that reads run logs and only compares runs under matched-control rules: one axis at a time, matched parameter counts, verdicts against the observed seed spread. |

## Results (RTX 4070 Ti SUPER 16 GB, pack 4096 × 2)

| arm | reference trainer | with kernels | peak VRAM before → after |
|---|---|---|---|
| 1-pass adapter, int8 experts | 979 tok/s | **4,247 tok/s (4.3×)** | 13.9 → 11.8 GB |
| 1-pass adapter, native IQ3 GGUF experts | – | **4,186 tok/s** | **6.4 GB** |
| loop adapter (T=2), int8 experts | 960 tok/s | **3,358 tok/s (3.5×)** | 15.0 → 11.8 GB |
| loop adapter (T=2), native IQ3 GGUF experts | – | **3,295 tok/s** | **8.8 GB** |

(Throughput is labelled tokens per second.)

- **Parity on 600 held-out items:**
  - fused vs reference within 0.0002 nats/token (stock and with an adapter);
  - native IQ3 experts within 0.0002 of the llama.cpp engine on the same GGUF.
- **Training parity:** a 250k-token run on the kernels lands within 0.000002 nats/token of the reference trainer.

Details: [docs/REPORT-v1.md](docs/REPORT-v1.md).

## Build on Linux

From a recursive checkout of gampo-train, activate a CUDA-enabled PyTorch environment.
Select an nvcc that supports Blackwell. CMake defaults to `sm_120` and builds the MMQ comparison kernels.

```bash
git submodule update --init --recursive
cmake -S csrc -B csrc/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
  -DPython3_EXECUTABLE="$(command -v python)"
cmake --build csrc/build -j 6
ctest --test-dir csrc/build --output-on-failure
python -c 'from strata_kernels._ext import ops; print(ops().route_fwd)'
```

The libraries are `csrc/build/bin/libstrata_train_kernels.so` and `libstrata_train_torch.so`.
For CPU parity alone, configure a separate build with `-DSTRATA_TRAIN_CPU_ONLY=ON`.

## Build on Windows

```powershell
git clone --recurse-submodules https://github.com/tyoung515-svg/InsanelyBiased-Strata-Trainer
cd InsanelyBiased-Strata-Trainer\csrc
.\build.ps1 -CudaArchs "89;120" -RunCpuTest      # needs CUDA 13.x, MSVC 2022, and torch installed in `python`
```

- **Outputs** go to `csrc\build\bin\`:
  - `strata_train_kernels.dll`: CUDA, static cudart, so it coexists with PyTorch's runtime;
  - `strata_train_torch.dll`: the `torch.ops.strata_train` extension;
  - `test_dequant_cpu.exe`: a bit-exact check of the dequantizers against ggml.
- **Submodule:** `third_party/InsanelyBiasedStrata` provides ggml (through its llama.cpp submodule) and the optional
  MMQ comparison path. Pass `-WithMmq:$false` to skip MMQ.
- **Ledger:** `cd sidecars\ledger; cargo build --release`.

## Use

Python needs `torch`, `safetensors`, `tokenizers` and `fla` (flash-linear-attention, for the KDA layers), plus
`gguf` for GGUF experts. Paths come from environment variables:

| variable | default | what |
|---|---|---|
| `LING_MODEL_DIR` | `models/Ling-3.0-tiny` | the HF checkpoint (safetensors, tokenizer, chat template) |
| `LING_EVAL_ITEMS` | `data/eval/items.jsonl` | held-out teacher-forced eval items |
| `LING_CACHE_DIR` | `cache/` | tokenized training caches built by `data.py` |
| `LING_DATA_DIR` | `data/` | teacher traces for `data.py` |
| `STRATA_TRAIN_BIN` | `csrc/build/bin` | where the built DLLs are |

```powershell
python train.py --arm onepass --site-kind gate --budget 2e6 --moe-kernel fused --loss-kernel fused --out runs\my-run
python train.py --arm onepass --site-kind gate --budget 2e6 --experts path\to\Ling-3.0-tiny-UDx-Q3.gguf --moe-kernel fused --loss-kernel fused --out runs\q3-heal
sidecars\ledger\target\release\ledger.exe report runs
```

- **GGUF experts:** `--experts <file.gguf>` trains directly against a GGUF's routed experts. For example the
  [Ling-3.0-tiny UDx quants](https://huggingface.co/thestashthai/Ling-3.0-tiny-UDx-GGUF).
- **Data:** `data.py` builds caches from teacher traces: prompt, the teacher's answer, and the teacher's top-20
  logprobs per answer token. Traces are not included. `ling_flash_align.py` aligns provider logprob streams onto the
  student's tokenization.

## What we learned with it (short)

With matched controls, a retrofitted T=2 loop adapter on a frozen Ling-3.0-tiny **ties** a 1-pass adapter of the same
size and form. This held on full-precision experts, on 3-bit experts (healing) and with a sharper depth reader. The
gains we measured came from adapter capacity and quant repair, not from looping. An earlier "loop win" came from an
untuned control.

The ledger encodes that lesson so it isn't repeated. Next steps: LoRA/partial unfreeze with a stronger teacher, and a
redesigned loop (V3) under the same matched-control rules.

## Roadmap

1. **Home-GPU release.**
   - RTX 30 / Ampere builds.
   - A batch-size setting with a measured configuration for 8 GB cards.
   - A plain-text data loader: bring your own text, no teacher traces needed. Cross-entropy alone trained as well as
     distillation in our tests.
   - A tested "fits on my card" table.
2. **Older server cards.**
   - An FP16 tensor-core path (V100, T4, RTX 20).
   - An int8 dp4a / FP32 path (P40, P100).
3. **More platforms.** A Linux build (which also unlocks rented H100/H200s), then ARM Linux (DGX Spark / GB10). Later:
   Hopper-native kernels for rentals.
4. **More models** beyond Ling-3.0-tiny: kernels for any expert size and count, starting with other MoE models
   served by Strata. On big rented cards, 3-bit experts leave room for larger models, bigger batches, or two matched
   runs side by side.
5. **More training methods.** LoRA and partial unfreezing on the attention and shared experts, anchored to the stock
   model, under the same matched-control rules.
6. **Planner UI.** Choose a model, card, quant and method, and see the VRAM and time estimate before running. It will
   then launch the runs and read the results back through the ledger.

Contributions, forks and hardware reports are welcome, especially from people on older or unusual cards.

## Credits and license

MIT ([LICENSE](LICENSE)). Built on, with thanks:
- [InsanelyBiased Strata](https://github.com/tyoung515-svg/InsanelyBiasedStrata), itself built on
  [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata) (robertkarl), PolyStrata (VecSzn and contributors)
  and [Strata](https://github.com/Niko1221/Strata) (Niko1221).
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT): quantization block layouts, lookup tables and the
  MMQ kernels.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT): the KDA kernels used by the
  trainer.
- [inclusionAI](https://huggingface.co/inclusionAI) for Ling-3.0-tiny (MIT) and the Ling-3.0-flash teacher.
- The loop-adapter format follows WebBrain's LingLoop.

See [NOTICE](NOTICE) for upstream copyright lines.

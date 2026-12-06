# Basalt upstream qualification

Training is locked to upstream commit `a8c99e072946458da9744423202cb2d3795cefa9` plus the trainer’s recorded patch. The stock control uses the same upstream commit. PRs #1356 and #1468 are excluded. Both qualified hardware binaries are recorded by SHA-256. For a fresh build, use `python scripts/build_pinned_basalt.py BUILD_DIRECTORY --source LOCAL_BASALT_REPO`. The builder checks out the revision into an empty directory and writes a receipt for each executable.

Run the read-only check from the trainer checkout. It compares the pinned build to the current Basalt default branch, reports the latest release and lists relevant open PR heads. With `--check` it exits nonzero if source or build inputs have changed, the histories have diverged, or the file comparison is truncated.

```bash
python scripts/check_basalt_upstream.py --check
```

On 2026-12-06 the release was v0.7.0 at `bf55f01d`. The tested release baseline remains reproducible from the four patches in the [Phase 2 guide](PHASE-2.md). The new build uses `a8c99e072946458da9744423202cb2d3795cefa9`, 122 commits past the tag. The subsequent `96712599` head adds five community benchmark JSON files. [Release-to-main changes](https://github.com/jesdga95/basalt/compare/bf55f01d...a8c99e07) · [Documentation-only changes](https://github.com/jesdga95/basalt/compare/a8c99e07...96712599)

### What the release already contains

The December 6 audit covers all 164 distinct references in the v0.7.0 notes (162 merged PRs and two issues), the 43 PRs GitHub marked merged after publication through 21:02 UTC, and all 133 PRs open at that snapshot. The inventory records each title, link, state and revision. The open list is an inventory. The assessments below cover changes relevant to this trainer. [Audit inventory](basalt-v070-pr-audit.tsv) · [Basalt v0.7.0 release notes](https://github.com/jesdga95/basalt/releases/tag/v0.7.0)

| Area | What is already in our v0.7.0 build |
| --- | --- |
| Model and quantization | Qwen4 metadata, tokenizer, hc8 data, the correct CPU expert stride and per-layer hit-quantizer width. [#1242](https://github.com/jesdga95/basalt/pull/1242) · [#1263](https://github.com/jesdga95/basalt/pull/1263) · [#1284](https://github.com/jesdga95/basalt/pull/1284) · [#1290](https://github.com/jesdga95/basalt/pull/1290) |
| Determinism and two-card correctness | GDN solo/batch consistency, stable dense prompt products, stage-local prompt state and correct strided attention-cache copies. [#849](https://github.com/jesdga95/basalt/pull/849) · [#1108](https://github.com/jesdga95/basalt/pull/1108) · [#1331](https://github.com/jesdga95/basalt/pull/1331) · [#1333](https://github.com/jesdga95/basalt/pull/1333) |
| Speed and memory | FP4 prompt scratch and flush fixes, a device-planned single-card expert path, and optional smaller attention caches. The latter two depend on the selected execution mode. [#1227](https://github.com/jesdga95/basalt/pull/1227) · [#1293](https://github.com/jesdga95/basalt/pull/1293) · [#1347](https://github.com/jesdga95/basalt/pull/1347) |

The open regression reported about 28% slower serving on one RTX 5080 with Qwen3.8-Flash-Next, resident KV set to 32,768, and experts in RAM. One-shot generation in that report held steady. Our short-context Qwen4 measurements use two cards and omit `--kv-resident`. [Issue #1248](https://github.com/jesdga95/basalt/issues/1248)

### Port and additional PRs

The newer engine includes changes to small-window routing, the GDN chain, HC reductions, int8 projections and DFlash2 launch scheduling. Our port preserves upstream's deferred-commit wait during slot resets and uses its updated HC write-gate arithmetic for both storage formats. The combined patch includes headless training, activation replay, split drafting and the incremental overlay. Build the independent stock executable from an unmodified checkout before applying it.

```bash
git switch --detach a8c99e072946458da9744423202cb2d3795cefa9
cmake -S . -B build -G Ninja -DBASALT_MODELS=qwen4exp \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --target basalt
cp bin/basalt stock-basalt
git apply "$TRAINER/native/basalt-qwen4-a8c99e07.patch"
cmake -S . -B build -DGAMPO_LOOP_INCLUDE="$TRAINER/csrc" \
  -DGAMPO_LOOP_LIBRARY="$TRAINER/csrc/build/bin/libstrata_qwen4_loop.so"
cmake --build build --target basalt
```

| Upstream PR | Relevance to this workload |
| --- | --- |
| [#1356](https://github.com/jesdga95/basalt/pull/1356) | Removes a staging copy in the file-tier reader. Built with its exact two commits. The Qwen4 executable was byte-for-byte identical to main on each rig. SHA-256 begins `ed6e7fc9eb7c` on Randy and `c30ce94c57d1` on the dual 5060 Ti. The new reader is absent from the linked Qwen4 program. |
| [#1468](https://github.com/jesdga95/basalt/pull/1468) | Can move the n-gram lookup table from SSD to RAM after expert placement if memory permits. Explicit direct and RAM selections retain their meaning. Randy passed the placement-policy test, file-source test and GPU reader self-test with this isolated patch. The release/main/PR comparison measures the default choice using exactly the training rollout flags. |
| [#1593](https://github.com/jesdga95/basalt/pull/1593) | Already in the newer main build. Allocates DFlash2's per-conversation buffers when needed. Upstream's memory saving depends on how many configured slots are idle. |
| [#1669](https://github.com/jesdga95/basalt/pull/1669) | Overlaps staged expert copies and routing. Upstream's 2% median decode gain used one RTX 5080, a forced batched path and long prompts. Randy's trainer runtime logged that its device-planned expert path was off because all experts were resident. |
| [#1379](https://github.com/jesdga95/basalt/pull/1379) | Places the DFlash2 block drafter on the last split stage. Its two-5060 Ti results depend on prompt type. The trainer's existing split bridge has independent token-identity checks. The PR is a separate placement implementation. |
| [#1627](https://github.com/jesdga95/basalt/pull/1627) | Adaptive expert swaps for layer-split serving depend on [#1595](https://github.com/jesdga95/basalt/pull/1595). Its author reports improved cache hits and nearly unchanged prompt time on their two-card configuration. |
| [#1439](https://github.com/jesdga95/basalt/pull/1439) | Targets a different checkpoint schema and RMS-matched adapter. Importing its checkpoint would change the training experiment. Its batched prompt path is relevant to future prefill measurements. |
| [#1161](https://github.com/jesdga95/basalt/pull/1161), [#1219](https://github.com/jesdga95/basalt/pull/1219) | Related recurrent adapters use their own tensor layout and loop schedule. The former targets Qwen3.8 and explicitly excludes layer splits. Neither supplies the trained overlay or the backward approximation used in this project. |
| [#1460](https://github.com/jesdga95/basalt/pull/1460), [#1488](https://github.com/jesdga95/basalt/pull/1488) | Programmatic DFlash2 launches are already in the newer source. The stacked graph change optimizes the solo drafter. Our split bridge calls the batched draft entry point. |
| [#1494](https://github.com/jesdga95/basalt/pull/1494), [#1554](https://github.com/jesdga95/basalt/pull/1554) | Cover NVFP4 or rotated four-bit attention caches. A cache-format change needs its own quality and memory comparison. The immutable NVFP4 expert pack and the attention cache are separate. |
| [#1485](https://github.com/jesdga95/basalt/pull/1485), [#1641](https://github.com/jesdga95/basalt/pull/1641), [#1642](https://github.com/jesdga95/basalt/pull/1642) | Respectively target unseeded single-card sampled MTP, peer-mode expert placement, and 640-wide expert tails. These runs use seeded sampling, fixed layer splits and 512-wide experts. |

For the speed check, `scripts/bench_qwen4_basalt.py` accepts repeated `--engine LABEL=PATH` arguments plus the pack, overlay, expert profile, hardware profile and output path. The three treatments are `release`, `main` and `pr1468`. It runs them in forward and reverse order, warms both prompts, records three repetitions per prompt per session, and fails if any greedy continuation differs. The output includes binary, pack and overlay hashes, load time, time to first token, warm decode throughput and all generated IDs. These timings measure T=2 generation with speculation off. End-to-end training also includes verification and backward updates.

### Measured T=2 generation on Randy

Measurements used the official NVFP4 pack, one active overlay, two short prompts, greedy sampling, and speculation off. Each build handled 12 timed requests across two independently warmed starts. The two prompts produced 48 and 20 tokens, respectively. All 36 continuations matched exactly. The table reports the median over the 12 requests for decode and time to first token, and both startup measurements. [Timing samples, token IDs, hashes and parity results](../tests/fixtures/qwen4_upstream_asymmetric_a8c99e07.json)

| Build | Warm decode (tokens/s) | First token (ms) | Start to ready (s) |
| --- | ---: | ---: | --- |
| v0.7.0 with loop support | 95.21 | 26.83 | 37.6, 37.4 |
| Newer main with loop support | 94.47 | 27.06 | 37.4, 37.0 |
| Main with PR #1468 | 94.45 | 27.07 | 38.8, 39.0 |

On this workload main was 0.8% slower than the release. PR #1468 selected RAM for the 10.7 GiB n-gram table on both starts. The engine reported that the allocation was pageable and took 1.7 seconds to stage on the first start. Warm decode differed from main by 0.02%. The trainer keeps the unmerged PR out of its default build. A longer prompt, a cold SSD or many concurrent conversations would be a separate measurement.

### Measured T=2 generation on the dual 5060 Ti

The same experiment produced the same two continuations in all 36 requests. With PR #1468 the engine locked the 10.7 GiB table in RAM on both starts. It reported 9.1 and 6.8 seconds to stage the table. Warm decode differed from main by 0.01%. The stock and loop checks also passed on this build. [Dual 5060 Ti timing samples, token IDs, hashes and parity results](../tests/fixtures/qwen4_upstream_symmetric_a8c99e07.json)

| Build | Warm decode (tokens/s) | First token (ms) | Start to ready (s) |
| --- | ---: | ---: | --- |
| v0.7.0 with loop support | 79.28 | 32.28 | 52.3, 52.1 |
| Newer main with loop support | 79.08 | 32.35 | 52.2, 52.2 |
| Main with PR #1468 | 79.07 | 32.33 | 61.4, 59.7 |

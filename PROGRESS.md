# Blackwell port progress

**Phases 1–4 passed. Phase 5 training is paused at the operator’s request.** Both Blackwell rigs matched stock, trained the loop overlay and reloaded its saved weights. Randy’s 12 GB card peaked at 10,603 MiB during the 2,048-token backward check. The nightly dry-run exercised promotion and rollback. The nightly timer is inactive. [Training checks](docs/PHASE-3.md) · [Nightly checks](docs/PHASE-4.md) · [Three-arm experiment](docs/PHASE-5.md)

## Phase 1 checkpoints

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

- **Commit / Step** — K1 shared-memory NVFP4 tile parity on Randy.
- **What changed** — Added CPU and CUDA BF16 decode operators, a 16 × 64 shared-memory tile and a real-pack gate against Basalt's independent C reference. Pinned fixture coordinates, reference revision and output hashes are in docs/PHASE-1.md.
- **Tests run & result** — CPU CTest passed, including 16,384 bit-exact FP32 comparisons. CPU and RTX 5060 Ti each matched all 3,145,728 BF16 weights of layer 0 expert 0. Empty and partial CUDA tiles passed. The 45,371,275,429-byte pack matched its published SHA-256 before and after.
- **Peak VRAM (GPU 0 / GPU 1)** — RTX 5060 Ti PyTorch allocator peaked at 2,686,976 bytes allocated and 23,068,672 reserved. RTX 5070 had 98 MiB free and failed CUDA allocation before any comparison, with no measured test peak.
- **Blockers / Next step** — Phase 1 remains open. Integrate K1 expert scales into fused forward and input/routing backward, then prove gradient parity. The 5070 needs free memory for its hardware gate.

- **Commit / Step** — Adopt the autonomous execution guide.
- **What changed** — The supplied five-phase plan authorizes hardware access and continuation after verified gates.
- **Tests run & result** — Confirmed the guide matches the attachment and the existing checkout starts at the recorded K1 tile checkpoint.
- **Peak VRAM (GPU 0 / GPU 1)** — No GPU allocation in this step.
- **Next step / Blockers** — Clear the pending 5070 gate, then test the fused expert forward and backward paths.

- **Commit / Step** — Close the 5070 NVFP4 decode gate.
- **What changed** — Unloaded only the idle Qwen4 model on Randy via llama-swap, ran the hardware test, then reloaded the model and verified ready state.
- **Tests run & result** — On the RTX 5070, tests/check_basalt_tile.py --whole-expert matched Basalt on all 3,145,728 BF16 values, with the same gate, up and down hashes as the 5060 Ti.
- **Peak VRAM (GPU 0 / GPU 1)** — No new GPU 0 allocations. GPU 1 peaked at 2,686,976 allocated and 23,068,672 reserved bytes in PyTorch.
- **Next step / Blockers** — Test fused MoE forward, input gradient and routing-weight gradient on the real pack.

- **Commit / Step** — Use Basalt NVFP4 projections inside fused K1 forward and backward.
- **What changed** — Each grouped kernel decodes real per-expert gate, up and down FP32 scales inside the weight tile. The loader stages a single encoded layer; expert weights stay frozen.
- **Tests run & result** — On the 5060 Ti, compare layer 0 (256 × 2048 × 512, top-8) to FP64 autograd using Basalt-decoded weights. Relative L2 errors for output, input gradient and routing-weight gradient were 0.00354, 0.00289 and 0.00216 in deterministic and fast modes, below 0.012. Deterministic repeats matched bitwise and the isolated document had zero gradients.
- **Peak VRAM (GPU 0 / GPU 1)** — 724,611,072 allocated and 773,849,088 reserved bytes on logical GPU 0. GPU 1 unused for this check.
- **Next step / Blockers** — Route Qwen4 tokens into K1 with the normalized softmax top-8 operator.

- **Commit / Step** — Qwen4 normalized top-8 routing and stable K1 worklists.
- **What changed** — The fused MoE path now selects the Qwen4 router for Basalt packs. Its CUDA forward uses Basalt’s selection order and its backward propagates derivatives through selected weights.
- **Tests run & result** — Randy’s 5060 Ti passed independent FP64 comparisons, directional finite differences, empty and tied rows, 129-token tile splitting and permutation inversion.
- **Peak VRAM (GPU 0 / GPU 1)** — 2,284,544 bytes allocated on the 5060 Ti. GPU 1 unused for this test.
- **Next step / Blockers** — Test K3 selected-token log probabilities, Anchor KL and gradients over the real 248,320-row output head.

- **Commit / Step** — K3 selected-token log probabilities, CE and Anchor KL on the real output head.
- **What changed** — Mapped the immutable Q8_0 head and staged its BF16 weights in bounded row copies. K3 accepts per-token policy derivatives and accumulates Anchor KL in the same tiled backward. Existing summed-loss callers retain their API.
- **Tests run & result** — Randy passed CTest, independent GGML head row comparisons and the production-shape loss gate. Maximum selected log-probability and aggregate KL errors against the streamed FP64 reference were 1.50e-6 and 7.47e-7. Relative hidden-gradient errors were 0.00204 deterministic and 0.00244 fast. Masked gradients were zero and deterministic reruns matched bitwise.
- **Peak VRAM (GPU 0 / GPU 1)** — 1,084,626,944 bytes allocated and 1,105,199,104 reserved on the 5060 Ti, including the independent reference. GPU 1 unused.
- **Next step / Blockers** — Check deterministic packed causality and the remaining dense and four-stream weight encodings.

- **Commit / Step** — Preserve the caller’s CUDA device across K1–K4 bindings.
- **What changed** — Added scoped device guards and removed a stale device cache from the C ABI so launches follow the input tensor and its stream even when the caller switches GPUs.
- **Tests run & result** — Randy passed the two-device nondefault-stream regression. Its 5070 also passed the fused K1 forward/backward, K2 router and K3 full-vocabulary loss suites. The Qwen4 service returned to ready.
- **Peak VRAM (GPU 0 / GPU 1)** — The two-device gate peaked at 36,351,488 bytes allocated per card. The largest standalone 5070 gate allocated 1,084,626,944 bytes for K3 and its oracle.
- **Next step / Blockers** — Repeat the hardware gates on the symmetric rig and check the real packed sequence mixers.

- **Commit / Step** — Read both published Qwen4 layouts and check the official one-copy matrices.
- **What changed** — Added row-scaled dense_i8, head_i8, E4M3FN hc_fp8, legacy hc8 and dense.index v3 views, GGUF row decoding and indexed 16-row-per-token Engram transfer. Pinned a separate official fixture in docs/PHASE-1.md.
- **Tests run & result** — CPU CTest passed all int8 and E4M3FN codes at four scales. On Randy, sampled dense, HC, head and IQ4_NL Engram rows matched independent reads bit for bit. Full-head K3 selected log probabilities differed by at most 1.26e-6, Anchor KL by 1.99e-6 and hidden gradients by 0.00244 relative L2.
- **Peak VRAM (GPU 0 / GPU 1)** — 1,084,626,944 bytes allocated and 1,105,199,104 reserved on Randy’s 5060 Ti. GPU 1 unused for this test.
- **Next step / Blockers** — Verify the Qwen4 sequence mixers and gated residual derivatives with document boundaries.

- **Commit / Step** — Resolve the Python package-name collision with Hugging Face Kernels.
- **What changed** — Moved trainer bindings to `strata_kernels` and updated the trainer, tests and documented imports. Qwen4 Transformers and flash-linear-attention can now import their own `kernels` dependency in the same interpreter.
- **Tests run & result** — Loaded the Strata CUDA op, Hugging Face Device, Qwen4ExpTextAttention and FLA’s gated-delta operator together on Randy. Four loader checks and all CPU math tests passed. The release ledger build passed on fred.
- **Peak VRAM (GPU 0 / GPU 1)** — No tensor workload measured in this import and CPU regression check.
- **Next step / Blockers** — Exercise the imported mixers on real packed Qwen4 weights.

- **Commit / Step** — Check packed Qwen4 GDN, QSA, four-stream mixing and the loop-exit derivative.
- **What changed** — Added FLA Gated DeltaNet in Basalt’s value-head order, Qwen4’s block indexer and per-document positions, frozen four-stream gates and the extra-pass exit equation.
- **Tests run & result** — On Randy’s 5060 Ti, both pack formats passed deterministic forward/backward repeats and zero cross-document and future-token gradients. Against an FP64 recurrence, GDN output/input-gradient errors were 0.00486/0.00675 on the official pack and 0.00495/0.00563 on the deployed pack. Four-stream and all six loop-exit directional derivatives passed. The K2 route also passed CUDA Graph capture and replay.
- **Peak VRAM (GPU 0 / GPU 1)** — Final packed-sequence run allocated 195,420,160 bytes and reserved 236,978,176 on the 5060 Ti. GPU 1 unused for this run.
- **Next step / Blockers** — Run the packed geometry tests on the 5070 and symmetric host before closing Phase 1.

- **Commit / Step** — Connect packed attention, four-stream mixing, shared/routed experts and full-vocabulary loss in the K4 test.
- **What changed** — Added a real-weight integration test for layer 0 (GDN) and layer 3 (QSA) comparing the same scored token alone and in a packed document batch.
- **Tests run & result** — On Randy’s 5060 Ti and the official pack, both complete blocks produced exactly 0 nats/token difference and identical input gradients. Both deterministic repeats matched bitwise and all masked future/cross-document gradients were zero.
- **Peak VRAM (GPU 0 / GPU 1)** — 1,636,743,168 bytes allocated and 1,652,555,776 reserved on GPU 0. GPU 1 unused for this run.
- **Next step / Blockers** — Finish the symmetric-host geometry gate and record the profile verdict.

- **Commit / Step** — Pin and test the first and last routed expert in both pack revisions.
- **What changed** — Extended the CPU/CUDA tile gate with independent byte offsets and trailer bytes for layer 0 expert 0 and layer 39 expert 255 of each fixture.
- **Tests run & result** — Randy’s 5060 Ti passed `check_basalt_tile.py --whole-expert --last-expert` on both packs. Across the four experts all 12,582,912 BF16 values matched Basalt’s C decoder on both CPU and CUDA.
- **Peak VRAM (GPU 0 / GPU 1)** — 2,686,976 bytes allocated and 23,068,672 reserved on GPU 0. GPU 1 unused.
- **Next step / Blockers** — Complete the symmetric-host gradient run.

- **Commit / Step** — Close Phase 1 on both Blackwell profiles.
- **What changed** — Pass explicit three-axis text positions to QSA across both Transformers releases. Added a real-weight sparse-budget regression at 2,057 tokens.
- **Tests run & result** — Both symmetric-host 5060 Ti cards passed packed GDN/QSA and four-stream derivatives. Layer 0 and layer 3 packed CE drift and relative input-gradient differences were exactly zero on each card. On Randy, the sparse indexer selected 512 complete blocks plus the live tail. All eight excluded tokens had zero gradient.
- **Peak VRAM (GPU 0 / GPU 1)** — Sequential symmetric full-block tests allocated 1,636,743,168 bytes on each device, with 1,652,555,776 bytes reserved. The long QSA test on Randy allocated 400,958,976 bytes and reserved 507,510,784 bytes on one 5060 Ti.
- **Next step / Blockers** — Begin Phase 2 with runtime and overlay parity against stock Basalt. Full-model placement and training memory remain separate gates.

## Phase 2 checkpoints

- **Commit / Step** — Add standalone middle-slice loop checkpoints.
- **What changed** — Two rank-16/32 adapters have independent step embeddings and four zero-initialized residual exit gates for passes 2 and 3. Safetensors metadata binds weights to the base SHA-256 and slice boundaries. Atomic replacement preserves the previous checkpoint on failure.
- **Tests run & result** — CPU unit test on Randy passed BF16 and FP32 initial identity, first-step gate gradients, save/reload equivalence for each pass, wrong-base rejection and nonfinite-save recovery. The symmetric host's inference service returned to ready after Phase 1.
- **Peak VRAM (GPU 0 / GPU 1)** — Zero on both devices for this CPU checkpoint test.
- **Next step / Blockers** — Integrate all 40 packed layers and compare teacher-forced predictions with native Basalt.

- **Commit / Step** — Connect the full frozen Qwen4 text stack, middle passes and hardware-profile placement.
- **What changed** — Model execution now reads real token embeddings, hashes and gathers document-local Engram rows, runs all 40 blocks with K1/K2 and feeds tiled K3. Additional visits reuse the middle weights. Frozen layer weights are staged on demand and checkpoint replay can reload them. The overlay digest is checked against the mapped pack.
- **Tests run & result** — On both 5060 Ti cards of the symmetric host, the full trainer passed exact zero-gate identity for T=2 and T=3, distinct outputs with nonzero gates, and T=1 bypass after modifying both gates. CPU loader, checkpoint and n-gram boundary tests passed. On the mixed host, the deployed-pack T=1 stock comparison still fails after preserving FP32 Engram rows.
- **Peak VRAM (GPU 0 / GPU 1)** — Symmetric, four input tokens, all three pass counts: 581,471,744 / 1,606,519,296 bytes allocated and 599,785,472 / 1,621,098,496 reserved. The asymmetric eight-token stock comparison allocated 1,607,029,760 / 581,325,824 bytes.
- **Next step / Blockers** — Isolate the stock score discrepancy. These trainer results cover full-sequence execution only. Native incremental KV, convolution, recurrent state and speculative decoding are open.

- **Commit / Step** — Compare intact Basalt score rows, isolate the head and retain the failing end-to-end gate.
- **What changed** — Added the native score recorder, digest-bound reference and full-model comparison, an optional instrumented-engine head capture, and a tiled stock head using K3's reduction. Reproduction commands are in docs/PHASE-2.md.
- **Tests run & result** — All eight deployed-pack stock probability rows matched the instrumented executable verbatim. On the captured stock states the Q8 head reproduced stock within 0.00000144 nats per target. BF16 K3 differed by up to 0.052413 on those same states. Full-model maximum drift was 0.298084 with the training head and 0.330958 with the stock head on trainer states. A two-input counterexample exceeds 0.0001 on both published heads. Randy also passed trainer T=1/2/3 identity and nonzero-gate checks.
- **Peak VRAM (GPU 0 / GPU 1)** — Randy's four-token loop test allocated 1,607,077,376 / 580,930,048 bytes and reserved 1,621,098,496 / 599,785,472 bytes. The isolated head check allocated 1,017,456,640 bytes on GPU 0.
- **Next step / Blockers** — Phase 2 stock parity is red. Repeat the independent capture on the official one-copy engine. The verified BF16 head and native int8 forward have measurably different outputs even for the same hidden rows.

- **Commit / Step** — Record the independent official-pack baseline and the Phase 2 numerical hard stop.
- **What changed** — Added the unmodified Basalt v0.7.0 score fixture, the two-pack result table and a summary at the top of this log.
- **Tests run & result** — Stock and instrumented v0.7.0 produced identical top-16 and target rows for all eight positions. On captured native hidden rows the tiled int8 head differed by at most 0.00000144 nats and BF16 K3 by 0.101200. The full trainer differed by up to 0.443366. Applying the native head to trainer hidden rows still differed by up to 0.491889. The real-pack overlay binding rejected a mismatched base and accepted the matching SHA-256.
- **Peak VRAM (GPU 0 / GPU 1)** — The official full-model T=1 test allocated 1,607,029,760 / 581,325,824 bytes and reserved 1,621,098,496 / 599,785,472 bytes. These are eight-token PyTorch allocator measurements.
- **Next step / Blockers** — Resolve the forward and gradient contract before changing training arithmetic or the scope of the stock gate. Native per-pass caches and the speculative bridge are pending. Phases 3–5 have not started.

- **Commit / Step** — Trace native and BF16 hidden states before modifying the trainer forward.
- **What changed** — Added a stock-score-checked native trace and matched-input replays for GDN, QSA, Engram, all four HC streams and routed FFNs. Published all 40 layers on both packs.
- **Tests run & result** — Instrumented and stock executables matched every target and top-16 score on both packs. All 40 matched mixers had cosine above 0.9995. E4M3 encoding reduced the first official HC error from 0.011711 to 0.000598 relative L2. Stock router inputs reproduced 312/312 expert sets per pack. Rounding within a BF16 block changed 18 official and 12 deployed expert sets. Restoring stock routing at official layer 1 reduced block error from 0.216422 to 0.024144. CPU dequant CTest passed.
- **Peak VRAM (GPU 0 / GPU 1)** — The layer replay reserved 698,351,616 / 0 PyTorch bytes on Randy. Native engine peaks were not instrumented.
- **Next step / Blockers** — The checked layers support precision changes amplified by top-eight routing. The strict T=1 stock gate and the T=2 backward guardrail on both rigs remain open. [Layer comparison and reports](docs/PHASE-2.md#matched-input-guardrail-on-randy)

- **Commit / Step** — Integrate quantized K3 target scoring and Anchor KL with a BF16 head Jacobian.
- **What changed** — Qwen4 forward uses the frozen pack's activation/weight encoding for each vocabulary tile. Backward recomputes those probabilities and multiplies the logit derivatives by the frozen BF16 projection. The stock gate now calls the trainer's public forward.
- **Tests run & result** — On eight native head inputs, deployed/official target errors were 0.00000239/0.00000048 nats. Against an independent weighted CE and top-16-plus-other KL gradient calculation, the worst relative L2 was 0.002072/0.001915. Ignored rows had exactly zero gradient. Both tests ran on Randy.
- **Peak VRAM (GPU 0 / GPU 1)** — Each head test reserved 1,254,096,896 / 0 bytes on Randy.
- **Next step / Blockers** — Connect native hidden states on the required layer placements. The head-only Jacobian check covers a component of the backward path. The real T=2 overfit guardrail remains pending.

- **Commit / Step** — Pass the public trainer's strict T=1 stock gate on the asymmetric profile.
- **What changed** — Added a headless Basalt forward on the same read-only pack inode. It executes the profile's actual layer placement and supplies FP32 states to K3. Each extra pass uses a separately initialized native session and recomputes the frozen BF16 adjoint downstream of learned parameters.
- **Tests run & result** — The three-stage native hidden rows on Randy matched all eight stock rows bit-for-bit on each pack. Public trainer target errors reached 0.00000239 nats deployed and 0.00000048 official against the existing peer-mode references. The independent native scorer also matched all top-16 rows on the official pack with the asymmetric placement and grouped NVFP4 kernel.
- **Peak VRAM (GPU 0 / GPU 1)** — T=1 PyTorch reserved 1,207,959,552 / 0 bytes on Randy. The native process used both GPUs in addition to this allocation.
- **Next step / Blockers** — Validate both profiles on actual T=2 optimization, then finish the serving cache and speculative bridge gates. [Build and reproduction](docs/PHASE-2.md#run-the-quantized-trainer)

- **Commit / Step** — Validate the T=2 straight-through overlay on Randy with four real Adam updates.
- **What changed** — Added a fixed-minibatch overfit test on eight forced targets. It checks initial stock identity, a strictly descending measured loss, finite active gradients and zero gradient in the unused T=3 slot.
- **Tests run & result** — With seed 818 and fixed LR 0.01, mean CE went 7.715464 → 7.656361 → 7.611621 → 7.334010 → 6.394102. Gate gradients were 0.1461, 0.1462, 3.2550 and 13.8545. After the first update every active adapter parameter received a nonzero gradient. All ten local unit tests and the CPU CTest passed. [Exact measurements](tests/fixtures/qwen4_overfit_asymmetric.json)
- **Peak VRAM (GPU 0 / GPU 1)** — PyTorch reserved 1,776,287,744 / 69,206,016 bytes. Device-wide observations during the run reached 14,868 / 10,339 MiB including Basalt. Monitoring began before the first optimizer update.
- **Next step / Blockers** — Repeat the same check on two 5060 Ti cards. The four-step result validates local learning on this minibatch. The serving cache and speculative bridge still require independent tests.

- **Commit / Step** — Exercise both speculative drafters over an asymmetric three-stage text verifier.
- **What changed** — Added the native split DFlash2 patch and a greedy comparison against the same verifier with drafting disabled. It gathers the stock layer taps from all three stages before committing the accepted rows. The MTP path uses the final coda residual.
- **Tests run & result** — On Randy's official pack, all three modes produced identical 24-token and 20-token continuations. DFlash2 accepted 16/27 and 5/13 drafts. MTP accepted 14/18 and 10/13. An initial no-draft run exhausted scratch with auto prefill; explicitly setting a 256-token prefill chunk and 256-token context allowed all three runs to finish.
- **Peak VRAM (GPU 0 / GPU 1)** — No peak sampler ran for this comparison.
- **Next step / Blockers** — Validate the same acceptance and rollback paths with an active T=2 overlay and independent middle-layer state.

- **Commit / Step** — Record the symmetric deployed-pack T=1 pass and T=2 monotonicity failure.
- **What changed** — Ran the same seed, eight labels, public native forward, BF16 backward and four Adam updates on two 16 GB 5060 Ti cards. The optimizer and overlay stayed on GPU 0, with K3 on GPU 1 per the symmetric profile.
- **Tests run & result** — Worst T=1 error was 0.0000023842 nats. T=2 mean losses were 7.822020, 7.825118, 7.729299, 7.283616 and 6.514674. The original assertion failed at the first update. All expected gradients were finite and the unused third-pass slot stayed zero. [Unfiltered run](tests/fixtures/qwen4_overfit_symmetric_deployed.json)
- **Peak VRAM (GPU 0 / GPU 1)** — PyTorch reserved 4,194,304 / 1,776,287,744 bytes. Device-wide peak readings at 500 ms intervals during the two gates were 13,153 / 13,869 MiB.
- **Next step / Blockers** — Compare both profiles on the identical official pack and measure the deployed pack’s native objective on both sides of the proposed first update.

- **Commit / Step** — Measure the true quantized objective around the deployed pack’s first proposed gate update.
- **What changed** — Added a directional probe for positive and negative steps along the initial Adam gate direction. All evaluations reuse the two frozen middle-pass outputs, run the real coda, and score the same eight labels through tiled K3.
- **Tests run & result** — On Randy, the zero-step mean loss was 7.822020. At +0.001 it fell to 7.805882 and at −0.001 it rose to 7.827208. At +0.010 it rose to 7.834171. The BF16 model predicted slope −0.14646. The native finite differences changed sign with step size. [All seven objective values](tests/fixtures/qwen4_first_gate_direction_deployed.json)
- **Peak VRAM (GPU 0 / GPU 1)** — This probe did not record allocator peaks.
- **Next step / Blockers** — Repeat the four-step smoke at a fixed Adam learning rate of 0.001. The failed 0.010 test stays visible.

- **Commit / Step** — Compare the two hosts on the same immutable official pack.
- **What changed** — The symmetric host verified the official pack SHA-256 before running the unchanged T=1 and T=2 gates using the same seed and labels as Randy.
- **Tests run & result** — The largest official T=1 error was 0.0000004768 nats on both hosts. Symmetric T=2 losses were 7.715464, 7.655250, 7.683999, 7.276568 and 6.320886. The monotonicity assertion correctly rejected the second update. All active gradient norms remained finite. [Symmetric official run](tests/fixtures/qwen4_overfit_symmetric_official.json)
- **Peak VRAM (GPU 0 / GPU 1)** — Symmetric PyTorch reservations were 4,194,304 / 1,776,287,744 bytes. Device-wide sampled peaks for the two gates were 12,949 / 13,613 MiB.
- **Next step / Blockers** — Finish the fixed-rate 0.001 tests and compare the native serving path with the teacher-forced trainer at an active exit gate.

- **Commit / Step** — Build and test the first incremental native middle-pass implementation on Randy.
- **What changed** — The optional loop patch adds standalone overlay loading, extra verifier stages sharing immutable weights, independent KV/GDN sessions per slot and pass, and text decode-window prefill. It supports the 12–28 and 12–20–28 stage boundaries. The regression compares native serving with independent document sweeps.
- **Tests run & result** — The Linux sm_120 binary built. The T=2 zero gate matched all eight stock targets exactly. With a nonzero exit gate the largest trainer/serving difference was 0.183392 nats. This fails the comparison; Phase 2 remains open. [First run](tests/fixtures/qwen4_native_loop_asymmetric_initial.json)
- **Peak VRAM (GPU 0 / GPU 1)** — Peak device-wide readings over the comparison were 14,826 / 10,299 MiB at 500 ms sampling intervals.
- **Next step / Blockers** — Compare the two L27 residuals and the merged overlay output on the same inputs to locate the first discrepancy. Defer rollouts until the active-overlay verifier passes.

- **Commit / Step** — Compare the two middle visits and the merged residual on Randy.
- **What changed** — Captured all 4 × 2,048 FP32 residual values at each of eight token positions from an incremental verifier and from independent document sweeps. Both used the official pack and the same saved 0.15-gate overlay.
- **Tests run & result** — The largest row-relative L2 differences were 4.72e-9 on the first L27 exit, 3.82e-9 on the second and 7.23e-8 after the overlay. The largest absolute difference at the coda input was 9.54e-7. The separate 0.183392-nat score disagreement remains open. [Per-row results and capture digests](tests/fixtures/qwen4_native_loop_boundaries_asymmetric.json)
- **Peak VRAM (GPU 0 / GPU 1)** — This residual capture did not sample device memory.
- **Next step / Blockers** — Compare the coda and head using the exact saved incremental residual as input to the headless verifier.

- **Commit / Step** — Complete the fixed Adam 0.001 T=2 trials on both hardware profiles and both packs.
- **What changed** — Reused the prior minibatch, seed, optimizer, gradient checks and strict per-update loss assertion. The fixture contains all four trials, including the failures.
- **Tests run & result** — Official mean CE on Randy fell 7.715464 → 7.710784 → 7.703415 → 7.701391 → 7.676787. On the symmetric rig it went 7.715464 → 7.710784 → 7.669290 → 7.679340 → 7.655415, failing update three. Both deployed-pack trials failed update two. The expected gradients were finite throughout and the unused T=3 slot had zero gradient. [Per-update loss and gradient norms](tests/fixtures/qwen4_overfit_lr_0001.json)
- **Peak VRAM (GPU 0 / GPU 1)** — Across the 500 ms monitoring windows, Randy reached 15,112 / 10,525 MiB and the symmetric rig reached 13,153 / 13,869 MiB. Randy’s window also covered the subsequent initial-gradient probe.
- **Next step / Blockers** — Test the native-activation BF16 replay on the original minibatch and learning rate. Phase 3 remains gated on both-profile overfit and the serving checks.

- **Commit / Step** — Identify the source of the active-overlay serving discrepancy using an identical coda input.
- **What changed** — Injected the exact saved incremental residual into a fresh headless verifier and captured all twelve coda layers and the final head input. Repeated with the independent trainer's merged residual. All eight token positions used the same official pack.
- **Tests run & result** — With the same FP32 input, all twelve layers and the head input matched bit-for-bit on every row. K3 reproduced native target scores within 5e-7 nats. The independent overlay merge differed by at most 9.54e-7 in FP32 at L28, growing to 0.094506 relative L2 at the head and 0.183392 nats at scoring. [Both controls, all layers and targets](tests/fixtures/qwen4_native_loop_coda_asymmetric.json)
- **Peak VRAM (GPU 0 / GPU 1)** — This per-layer capture did not sample device memory.
- **Next step / Blockers** — Use identical, fixed-order CUDA arithmetic for the training and serving overlays. Retest stored FP32 and BF16 weights, decode-window grouping, nonzero gates and backward on both boards.

- **Commit / Step** — Use the same CUDA arithmetic for training and incremental inference.
- **What changed** — Added a fixed-order FP32/BF16 overlay operator shared by Basalt and PyTorch. The repeated verifier completes the native HC write and applies the overlay on the middle-stage GPU inside the CUDA graph. Each token's dot products use the same reduction order at every window size.
- **Tests run & result** — Both Linux sm_120 builds succeeded. Across both Randy GPUs the eight operator cases for rank and dtype agreed with the Torch expression within 4.39e-8 relative L2, with identical adjoints and bit-identical single-token versus five-token execution. Against independent full-document sweeps, maximum target error was 9.54e-7 at both nonzero T=2 and T=3. Zero-gate and T=1 bypass had zero error. The 10 local unit tests, three subtests and CPU CTest passed. [Randy runtime comparison](tests/fixtures/qwen4_native_loop_asymmetric_cuda.json)
- **Peak VRAM (GPU 0 / GPU 1)** — Sampled at 500 ms intervals through the runtime comparisons, the devices reached 14,872 / 10,225 MiB.
- **Next step / Blockers** — Verify active-overlay speculative acceptance and rejection and the updated end-to-end backward path on both hardware profiles.

- **Commit / Step** — Replay the BF16 backward path on the native block inputs and selected experts.
- **What changed** — Added an experimental capture from the headless engine and a memory-mapped backward replay for gradients through the coda and repeated middle layers. Every active block receives the actual native residuals, mixed inputs, expert IDs and probabilities.
- **Tests run & result** — Both Linux sm_120 builds completed. The selected-softmax Jacobian matched PyTorch FP64 autograd on an independent routing tensor within 1e-14 absolute error. On Randy the deployed pack produced initial gate gradients of 0.02410, −0.05048, −0.05577 and −0.02943. Matching the native states changed the gradient magnitudes and preserved all four signs. [First native-matched gradient](tests/fixtures/qwen4_native_replay_first_gradient_deployed.json)
- **Peak VRAM (GPU 0 / GPU 1)** — The directional diagnostic did not separately measure device peaks.
- **Next step / Blockers** — Evaluate four fixed Adam updates on both hardware profiles using the official pack and the existing monotonicity assertion.

- **Commit / Step** — Integrate the native-activation BF16 backward and verify active-gate speculative decoding on Randy.
- **What changed** — The trainer evaluates its surrogate Jacobians at the block inputs and expert choices actually selected by the quantized forward. The serving verifier and trainer use the shared CUDA overlay forward.
- **Tests run & result** — On the native-activation-replay branch's original overlay arithmetic, the same four Adam 0.010 updates decreased the actual official-pack loss on both profiles. Randy reached 6.430606 and the symmetric rig reached 6.409062 from 7.715464. All active gradients were finite and the inactive T=3 slot stayed zero. In the separate shared-CUDA serving test, Randy's MTP and DFlash2 reproduced the verifier's 24-token and 20-token continuations. MTP accepted 13/18 and 10/11, DFlash2 16/29 and 5/17. [Both overfit traces](tests/fixtures/qwen4_overfit_native_replay.json) · [Active-gate drafter comparison](tests/fixtures/qwen4_drafters_asymmetric_t2.json)
- **Peak VRAM (GPU 0 / GPU 1)** — The symmetric matched-backward test reached 12,949 / 13,615 MiB. Randy's operator, runtime and drafter series reached 14,913 / 10,225 MiB. Its matched-backward-only run recorded PyTorch reservations of 1,776,287,744 / 69,206,016 bytes.
- **Next step / Blockers** — Repeat the end-to-end backward test with both changes active on each rig. Verify the symmetric incremental and speculative checks.

- **Commit / Step** — Verify the integrated CUDA forward and native-matched BF16 backward on Randy.
- **What changed** — Ran the public T=1 stock check, followed by the fixed eight-label T=2 overfit on the official pack with both changes active. The runtime comparison also accepts a BF16 checkpoint dtype for independent serving tests.
- **Tests run & result** — Worst stock error was 4.77e-7 nats. Four uninterrupted Adam updates at LR 0.010 reduced CE from 7.715464 to 7.686017, 7.581128, 7.319959 and 6.522272. Gate gradient norms were 0.1672, 0.1582, 3.2440 and 12.1870. All active tensors received finite gradients after the gate opened. [Full trace and stock errors](tests/fixtures/qwen4_overfit_asymmetric_cuda_replay.json)
- **Peak VRAM (GPU 0 / GPU 1)** — Device-wide peaks across stock and overfit checks were 14,870 / 10,339 MiB at 500 ms sampling intervals.
- **Next step / Blockers** — Repeat the integrated overfit and active-gate runtime checks on the symmetric profile.

- **Commit / Step** — Verify all three pass counts on the symmetric verifier and protect base pack paths during checkpoint saves.
- **What changed** — Overlay writes require a `.safetensors` destination. The regression passes a real file named `base.basalt` and verifies its contents after the rejected write.
- **Tests run & result** — On two 5060 Ti GPUs, T=1 bypass and T=2 zero-gate scores matched stock exactly. Active T=2 and T=3 each matched independent document sweeps within 9.54e-7 nats. On both devices the rank-16/32 FP32 and BF16 operator cases had relative L2 below 4.39e-8. All 12 local tests, three subtests and CPU CTest passed. [Eight-token runtime comparison](tests/fixtures/qwen4_native_loop_symmetric_cuda.json)
- **Peak VRAM (GPU 0 / GPU 1)** — The symmetric monitoring window through completion of the runtime test reached 12,947 / 13,569 MiB.
- **Next step / Blockers** — Complete the symmetric speculative decoding and integrated backward checks.

- **Commit / Step** — Verify both speculative drafters on the symmetric rig and a BF16 checkpoint on Randy.
- **What changed** — Archived the two prompts' token IDs, acceptance counts and all eight teacher-forced targets for each BF16 loop mode.
- **Tests run & result** — At an active T=2 exit gate the symmetric verifier emitted 24 and 20 tokens. MTP reproduced both continuations with 13/18 and 10/11 accepted. DFlash2 reproduced both with 16/29 and 5/17 accepted. Randy loaded a BF16 safetensors overlay and matched the independent trainer within 9.54e-7 nats at T=2 and 1.91e-6 at T=3. Its zero-gate and bypass comparisons were exact. [Symmetric drafter results](tests/fixtures/qwen4_drafters_symmetric_t2.json) · [BF16 storage results](tests/fixtures/qwen4_native_loop_asymmetric_bf16.json)
- **Peak VRAM (GPU 0 / GPU 1)** — The full symmetric operator, runtime and speculative series reached 12,947 / 13,569 MiB. Randy's storage run shares its monitoring window with the legacy-pack comparison.
- **Next step / Blockers** — Verify the final combined forward and backward on the symmetric rig.

- **Commit / Step** — Check native-loop inference against the older Q8_0-head serving pack on Randy.
- **What changed** — Captured verifier and K3 target scores for an FP32 overlay saved against the deployed pack's own SHA-256.
- **Tests run & result** — The eight-token maximum errors were 1.91e-6 nats for zero-gate T=2, 1.43e-6 for active T=2 and T=3, and 1.91e-6 for the T=1 bypass. The separate backward smoke uses the official dense_i8/hc_fp8 pack. [Legacy-pack runtime comparison](tests/fixtures/qwen4_native_loop_asymmetric_deployed.json)
- **Peak VRAM (GPU 0 / GPU 1)** — The monitoring window covering the official BF16 and deployed FP32 runs reached 15,068 / 10,411 MiB.
- **Next step / Blockers** — The symmetric official-pack integrated overfit is running.

- **Commit / Step** — Close Phase 2 on both hardware profiles for the official NVFP4/dense_i8/hc_fp8 pack.
- **What changed** — Ran the symmetric stock and four-update backward tests with the final shared CUDA forward, native activations, native top-eight routes and BF16 surrogate Jacobians. The seed, labels, optimizer, LR and thresholds matched Randy's run.
- **Tests run & result** — Worst T=1 error on either rig was 4.77e-7 nats. Symmetric CE was 7.715464 → 7.686017 → 7.580349 → 7.232467 → 6.395014. Exit-gate gradient norms were 0.1672, 0.1582, 3.2328 and 10.6869. All active gradients were finite and nonzero after the gate opened, and the unused T=3 slot stayed zero. Randy finished at 6.522272 with the same checks. [Symmetric run](tests/fixtures/qwen4_overfit_symmetric_cuda_replay.json) · [Randy run](tests/fixtures/qwen4_overfit_asymmetric_cuda_replay.json)
- **Peak VRAM (GPU 0 / GPU 1)** — Symmetric 12,949 / 13,615 MiB. Randy 14,870 / 10,339 MiB. Device-wide peaks sampled every 500 ms during stock and overfit tests.
- **Next step / Blockers** — Begin Phase 3 with plain-text SFT and verifier-scored, four-rollout GRPO over tiled K3 and stock Anchor KL. Generalization and reasoning gains require held-out evaluation.

## Phase 3 checkpoints

- **Commit / Step** — Add plain-text SFT and verifier-scored GRPO through the public training entry point.
- **What changed** — Added native four-rollout sampling with recorded behavior log probabilities, deterministic integer-code and JSON verifiers, response masking, K3 stock top-16 Anchor KL, clipped policy gradients, SFT replay and atomic overlay save/reload. BF16 overlays keep FP32 Adam state.
- **Tests run & result** — All 17 local unit tests and three subtests passed, including exact signed PPO clipping derivatives, zero advantages for tied rewards, document boundaries, native token/probability alignment and BF16 master updates. The CLI loaded in a CPU-only environment. [Commands and scope](docs/PHASE-3.md)
- **Peak VRAM (GPU 0 / GPU 1)** — These checks ran on CPU.
- **Next step / Blockers** — Test against the independently built latest Basalt stock reference, then run the SFT and four-rollout update on both hosts.

- **Commit / Step** — Add a Linux stdio judge for complete Python coding trajectories.
- **What changed** — The judge runs a fresh isolated interpreter per case and scores its stdout in the parent. The subprocess has a syscall allowlist, bounded CPU, memory, wall time and output, and receives only the current input.
- **Tests run & result** — A sorting solution passed both cases on fred, Randy and the symmetric host. A wrong program, an attempted host file read and oversized output failed. The full local suite passed 18 tests, three subtests and CPU CTest.
- **Peak VRAM (GPU 0 / GPU 1)** — The verifier runs on CPU.
- **Next step / Blockers** — Run the integrated native policy and verifier against the pinned Basalt main build.

- **Commit / Step** — Build the loop engine against post-v0.7.0 Basalt on both Blackwell profiles and audit upstream PRs.
- **What changed** — Pinned source revision `a8c99e07`, ported the training and loop patch, added an upstream drift check, and inventoried 164 release references, 43 subsequent merges and 133 open PRs at 21:02 UTC. [Build and PR review](docs/BASALT-UPSTREAM.md)
- **Tests run & result** — Both rigs compiled stock and loop executables and repeated the eight-label stock comparison within 4.77e-7 nats. Randy repeated the four monotonic updates to 6.522272 loss and both drafters reproduced the verifier tokens. PR #1356 produced the exact same Qwen4 executable as main on each machine. PR #1468 passed the two CPU tests and the GPU reader test on Randy.
- **Peak VRAM (GPU 0 / GPU 1)** — Device-wide samples through 21:05 UTC reached 14,883 / 10,347 MiB on Randy and 15,308 / 13,507 MiB on the dual 5060 Ti. The latter also includes memory used by other processes on the devices.
- **Next step / Blockers** — Finish the fresh symmetric runtime and backward checks, then compare warm T=2 generation on the release, main and PR #1468 using identical prompts and output tokens. Phase 3 hardware training is pending.

- **Commit / Step** — Compare v0.7.0, newer main and isolated PR #1468 on Randy's real T=2 rollout path.
- **What changed** — Archived every warmed request's latency and throughput, both continuations, build and pack hashes, stock score errors, four-step gradient norms and drafter acceptance counts. [Measurements](tests/fixtures/qwen4_upstream_asymmetric_a8c99e07.json)
- **Tests run & result** — All 36 timed continuations matched. Release/main/PR #1468 produced medians of 95.21 / 94.47 / 94.45 tokens/s. The PR placed 10.7 GiB in system RAM and added about 1.7 seconds at startup. The trainer tests passed (18 tests, three subtests and CPU CTest). Unrestricted pytest also discovers vendored upstream test fixtures, six of which fail during collection.
- **Peak VRAM (GPU 0 / GPU 1)** — 14,883 / 10,347 MiB across the stock, overfit, speculative and generation window.
- **Next step / Blockers** — Compare the dual 5060 Ti results and run the SFT and verifier-reward training checks. PR #1468 stays outside the default build.

- **Commit / Step** — Run Randy's first supervised and verifier-reward updates on newer Basalt.
- **What changed** — Recorded stock-anchor agreement, the warm overlay hash, and all four sampled answers to the integer-doubling task. [Randy's training journal](tests/fixtures/qwen4_training_asymmetric.json)
- **Tests run & result** — All eight stock top-16 sets matched; the largest log-probability error was 1.41e-6 nats. The nine-target supervised update produced a finite gradient (0.03914) and saved and reloaded its BF16 overlay. All four generated expressions passed their test cases. Three scored 0.995, and the longer expression scored 0.99375. The policy-plus-anchor gradient norm was 0.02621 before replay. This group exercised the configured length reward. Correctness discrimination and held-out reasoning gains require separate evidence.
- **Peak VRAM (GPU 0 / GPU 1)** — Device-wide samples through the first reward update reached 14,844 / 10,349 MiB on Randy.
- **Next step / Blockers** — Complete the second coding task, candidate checkpoint reload and the dual 5060 Ti hardware run before closing Phase 3.

- **Commit / Step** — Finish the two-task verifier-training smoke on Randy and the release/main/PR benchmark on the dual 5060 Ti.
- **What changed** — Archived both updates, the reloaded candidate's digest and the symmetric rig's timing, gradient and token evidence. [Randy training](tests/fixtures/qwen4_training_asymmetric.json) · [Dual 5060 Ti measurements](tests/fixtures/qwen4_upstream_symmetric_a8c99e07.json)
- **Tests run & result** — On Randy the second four-answer group had one verified pass and three failures, policy-plus-anchor gradient norm 0.02134, and worst behavior-score difference 1.69e-6 nats. The candidate saved and reloaded exactly. On the symmetric rig, loss fell at all four updates to 6.395014 and both drafters reproduced the verifier's tokens. All 36 warmed responses matched. Release/main/PR #1468 ran at 79.28 / 79.08 / 79.07 tokens/s. The PR increased startup time.
- **Peak VRAM (GPU 0 / GPU 1)** — Randy training reached 14,848 / 10,349 MiB. The complete symmetric parity and benchmark window reached 15,308 / 13,621 MiB.
- **Next step / Blockers** — Repeat the supervised and verifier-reward checkpoint smoke on the symmetric rig. The nightly and held-out gates remain open.

- **Commit / Step** — Lock training to Basalt `a8c99e072946458da9744423202cb2d3795cefa9` and exercise production-length rollout admission.
- **What changed** — The build helper fetches the exact commit, verifies the trainer patch digest, and records each output hash. Training checks the native and rollout executables against the lock. PR #1356 and PR #1468 are excluded. The memory probe uses four sampled coding trajectories and checkpointed backward on a real trajectory.
- **Tests run & result** — The exact checkout accepted the patch, an unqualified executable was rejected, 19 trainer tests and three subtests passed, and CPU CTest passed. A first 2,048-token request exposed Basalt's eight-position admission reserve. After fixing it in the trainer and probe, Randy generated real 2,048-token continuations.
- **Peak VRAM (GPU 0 / GPU 1)** — The first admission attempt reached 13,908 / 9,259 MiB. Longer backward measurements are recorded separately when complete.
- **Next step / Blockers** — Collect the length-dependent device-wide peaks and the second rig's reward-checkpoint evidence before Phase 4.

- **Commit / Step** — Profile the real coding rollout and checkpointed backward on Randy at full configured length.
- **What changed** — Added the actual device samples' peaks, response counts, gradients, and generation-versus-training log-probability checks. [Length profile](docs/PHASE-3.md)
- **Tests run & result** — All four continuations reached 2,048 emitted tokens. Backward and Adam completed at 512, 1,024 and 2,048 input tokens. Worst log-probability error at full length was 2.56e-6 nats. This group's equal verifier rewards left Anchor KL as its gradient source.
- **Peak VRAM (GPU 0 / GPU 1)** — Generation 13,970 / 9,259 MiB. Full-length backward 14,918 / 10,603 MiB, leaving 1,624 MiB on the 5070. Both inference models on Randy returned to ready.
- **Next step / Blockers** — Randy is eligible for the measured sequential sweep. Collect tenspeed's second genuine reward update and final reload before Phase 4.

- **Commit / Step** — Close Phase 3 on tenspeed and both hardware profiles.
- **What changed** — Archived the dual 5060 Ti supervised and reward journals, independent checkpoint hashes, exact token log probabilities and total VRAM samples. [Full journal](tests/fixtures/qwen4_training_symmetric.json)
- **Tests run & result** — SFT gradient norm 0.03916. The second reward group passed one of four generated answers, produced a finite total gradient norm of 0.02395, and matched behavior log probabilities within 1.91e-6 nats. Both updated standalone BF16 files saved and reloaded exactly on the immutable official pack.
- **Peak VRAM (GPU 0 / GPU 1)** — 12,925 / 13,906 MiB on tenspeed during SFT and RLVR. Randy's corresponding short-run peaks were 14,848 / 10,349 MiB and full-length backward peaks were 14,918 / 10,603 MiB.
- **Next step / Blockers** — Begin Phase 4 curation, matched scoring, atomic promotion and fail-rollback dry-runs. The timer is uninstalled on both rigs.

- **Commit / Step** — Phase 4 nightly promotion and rollback gate.
- **What changed** — Verified daily curation and replay, native paired evaluation, Rust coding ledger, isolated repository checks, serialized atomic publication and restart recovery. Details in [PHASE-4.md](docs/PHASE-4.md).
- **Tests run & result** — 22 Python tests and 3 subtests, 6 Rust tests and CPU dequant CTest passed. The full dry-run promoted one fixture, then rejected a canary regression and retained the identical active digest. Separate restart-failure and incomplete-comparison checks passed. A clean CUDA 13.2 rebuild produced both pinned engine binaries and provenance receipts.
- **Peak VRAM (GPU 0 / GPU 1)** — Dry-run used CPU only. Live readiness probes returned ready for both Randy engines and tenspeed Qwen. The timer remains uninstalled.
- **Next step / Blockers** — Freeze the LiveCodeBench v6 Hard split and validate a genuine single-pass matched adapter before training and scoring the three arms.

- **Commit / Step** — Phase 5 split, real matched adapter, sandboxed judging and preregistered comparison.
- **What changed** — Froze 200 training and 150 held-out LiveCodeBench v6 Hard tasks from six verified shards, 24 canaries, the 2M-token supervised budget and paired GRPO protocol. The matched native engine executes one pass and reports zero extra middle verifier stages. [Protocol and commands](docs/PHASE-5.md)
- **Tests run & result** — 27 Python tests and 3 subtests passed. On Randy, the first matched supervised update had gradient norm 0.04281 and the first four matched behavior scores differed from K3 by at most 1.61e-6 nats. The accepted-solution corpus rebuilt with identical SHA-256. Real stock generation started on tenspeed.
- **Peak VRAM (GPU 0 / GPU 1)** — Device-wide samplers are attached to the matched smoke and stock evaluation. Completed per-arm measurements will accompany the ledger.
- **Next step / Blockers** — Complete matched hardware validation, the paired warm-up and reward updates, then judge all locked samples.

- **Commit / Step** — Phase 5 matched hardware qualification and recoverable long training.
- **What changed** — Added exact FP32 overlay/Adam recovery for supervised training and paired transactional recovery across reward updates. The 2M-token warm-ups and all three generation arms have reproducible commands in [PHASE-5.md](docs/PHASE-5.md).
- **Tests run & result** — 28 Python tests and 3 subtests passed, including bit-identical next Adam update after a CPU checkpoint round trip. The real single-pass control on Randy saved/reloaded and produced one correct answer in its four-sample second group. Worst behavior/trainer drift 1.61e-6 nats. [Hardware receipt](tests/fixtures/qwen4_matched_training_asymmetric.json)
- **Peak VRAM (GPU 0 / GPU 1)** — Matched control smoke 14,848 / 10,349 MiB. Randy's two deployed models returned to ready after the check. Neither rig has the RSI timer installed.
- **Next step / Blockers** — Collect the two training receipts and all three sets of locked generations. A hardware smoke verdict or partial sample count cannot establish the held-out result.

- **Commit / Step** — Phase 5 published-case audit and independent prior-overlay comparison.
- **What changed** — The scorer requires the registered manifest, training recipe, 65,556 active parameters, two million SFT targets, and the same evaluation hardware. It can produce a separate comparison against the Phase 3 T=2 checkpoint.
- **Tests run & result** — 29 Python tests and 3 subtests passed. Verified all six dataset hashes on both rigs and decoded every published case. Holdout contains 379 public and 4,323 private cases across 150 tasks.
- **Peak VRAM (GPU 0 / GPU 1)** — The first registered looped warm-up update completed on Randy with 171 supervised tokens and gradient norm 0.03822. The live sampler had reached 14,852 / 10,393 MiB at this checkpoint.
- **Next step / Blockers** — Both registered jobs are running. The stock job stores sealed answers, and the trained arms require complete warm-up and reward receipts before locked scoring.

- **Commit / Step** — Phase 5 verifier qualification with real positive and negative controls.
- **What changed** — Fixed the contest helper namespace after a valid modular-exponentiation solution was rejected. The same filtered Python worker now preserves builtins and future imports.
- **Tests run & result** — Positive controls passed all 30 public/private cases across two real training tasks, one functional and one stdio. The deliberately incorrect answer failed both. 30 Python tests and 3 subtests passed. No locked answers were scored or inspected to make this change.
- **Peak VRAM (GPU 0 / GPU 1)** — Judge checks used the CPU. The registered training and stock generation jobs continued independently.
- **Next step / Blockers** — The full SFT budget consumes 8,087,941 causal input positions over 12,676 updates per arm. The first seven looped updates consumed 718 supervised targets. Timing on the current native training path is measured in weeks per arm.

- **Commit / Step** — Phase 5 device-level measurement and scoring provenance.
- **What changed** — Scoring rechecks each reported peak against the raw memory samples and requires the same two physical GPUs in the same order across all four generation journals, including the previous T=2 control. Paired evidence includes each native engine digest.
- **Tests run & result** — 30 Python tests and 3 subtests passed. The journal regression check rejects a swapped GPU pair and a peak that differs from the sampled data.
- **Peak VRAM (GPU 0 / GPU 1)** — Tenspeed's stock arm had reached 11,246 / 11,786 MiB on two cards with 16,311 MiB each. These are interim device-wide measurements.
- **Next step / Blockers** — At this checkpoint tenspeed had sealed 228 of 696 stock answers. Randy had completed 13 looped supervised updates and 1,379 targets. The locked scores stay sealed until the trained arms finish.

- **Commit / Step** — Phase 5 supervised checkpoint recovery and numerical qualification on Randy.
- **What changed** — Restored update 30 at 3,905 supervised targets with the original training path. A proposed shortcut shared the stock forward between the anchor and the policy. The matched loss was identical, but the overlay gradients failed the byte-for-byte check. The shortcut was rejected for this run. [Hardware receipt](tests/fixtures/phase5_numerics_asymmetric.json)
- **Tests run & result** — On one 657-position training example, independent sweeps took 91.88 seconds and the shortcut took 63.21 seconds. A separate integer output-head experiment matched FP64 on ten aligned tiles across both GPUs. Ten unaligned tail checks also passed. The graders on tenspeed, Randy and Fred each accepted all 30 published cases in the two training controls and rejected the incorrect solutions.
- **Peak VRAM (GPU 0 / GPU 1)** — Registered warm-up reached 14,894 / 10,481 MiB. Both profile rehearsals on main again promoted the passing fixture and retained its identical digest after a canary failure.
- **Next step / Blockers** — Continue the registered training and sealed stock generation. The integer output-head implementation needs full K3 loss and backward qualification before deployment.

- **Commit / Step** — Phase 5 token-efficiency reporting before locked scoring.
- **What changed** — The Rust ledger reports both mean answer length on successes and total tokens spent per solve across all attempts. It flags longer candidate answers on task/seed pairs both policies solved. The registered statistical decision uses the original criteria.
- **Tests run & result** — 30 Python tests and 3 subtests passed, including no shared solves, counted failed attempts, and paired length increases. All 6 Rust tests and the rebuilt CPU dequant CTest passed.
- **Peak VRAM (GPU 0 / GPU 1)** — This reporting change runs on CPU. The supervised and blinded generation jobs continued.
- **Next step / Blockers** — Complete both warm-ups and paired reward training, then apply the ledger to all 600 held-out and 96 canary trials per arm.

- **Commit / Step** — Archive a real, resumable Phase 5 optimizer checkpoint.
- **What changed** — Copied Randy's update 40 FP32 loop overlay and separate Adam state into the fork, together with the exact training recipe and SHA-256 digests. [Checkpoint](eval/checkpoints/warmup-looped)
- **Tests run & result** — Restored both files into a fresh model and optimizer on Fred. Every master weight, Adam step, first and second moment, and BF16 working-weight tensor matched the archive. Recovery resumed at 40 examples and 6,121 supervised targets.
- **Peak VRAM (GPU 0 / GPU 1)** — The archive verification ran on CPU. The GPU training process continued on the original numerical path.
- **Next step / Blockers** — Complete the registered 2M supervised targets for each trained arm and 200 paired reward updates before scoring the held-out experiment.

- **Commit / Step** — Phase 5 stock generation complete on tenspeed.
- **What changed** — Sealed all 696 stock outputs before grading, covering four seeds for each of 150 locked problems and 24 canaries. [Stock receipt](eval/seals/stock.json)
- **Tests run & result** — Fred independently reproduced the journal SHA-256 `3aab7e0ccc4c515e21a5328ce37a5e4d9ac28960204fd5f92b4e74bc41fa888d` and matched the native engine and manifest fingerprints. The regression test detects a single changed byte before grading. All 30 Python tests and 3 subtests passed.
- **Peak VRAM (GPU 0 / GPU 1)** — Stock evaluation used 11,246 / 11,786 MiB of 16,311 / 16,311 MiB.
- **Next step** — Complete both warm-ups and paired reward training, then score all arms together. No locked Pass@1 or acceptance verdict has been calculated.

- **Commit / Step** — Qualify integer output scoring on both Blackwell rigs.
- **What changed** — The trainer now uses integer matrix multiplication for aligned signed 8-bit output tiles on supported GPUs. This speeds up a repeated training calculation while preserving the pinned Basalt release.
- **Tests run & result** — Both rigs matched all 248k-vocabulary objective and hidden-gradient checks byte for byte, including all 171 supervised positions in a real coding example. The output-head calculation dropped from 12.77–13.75 s to 0.89 s on Randy and from 12.45–13.34 s to 0.95 s on tenspeed. The stock check stayed within 4.77e-7 nats. [Hardware measurements](tests/fixtures/phase5_tiled_int8_head.json)
- **Peak VRAM (GPU 0 / GPU 1)** — During qualification, Randy used 13,621 / 10,071 MiB and tenspeed used 12,774 / 12,394 MiB.
- **Next step** — Continue supervised training from Randy’s exact update-90 checkpoint. A separate shortcut that reused a whole frozen pass still failed byte-for-byte gradient checks. Repeating the original calculation also showed small gradient differences on tenspeed. The production run continues to compute those passes independently.

- **Commit / Step** — Register a separate 20-question base-versus-bare-loop check.
- **What changed** — Fixed four Terminal-Bench tasks and 16 AIME 2026 problems before generation. Both arms use zero learned overlay weights. The extra-pass arm feeds the second middle result directly into the model. [Test sheet and scoring](docs/BARE-LOOP-20.md)
- **Tests run & result** — Confirmed every selected math answer with a second answer key. Each of four original terminal graders accepted its positive control and rejected the initial workspace.
- **Peak VRAM (GPU 0 / GPU 1)** — The native diagnostic records physical device peaks in each arm’s generation journal.
- **Next step** — Run both versions on tenspeed and compare all 20 paired answers. Randy continues the registered coding warm-up.

- **Commit / Step** — Use mini-SWE-agent 2.4.6 for both versions of the 20-question test.
- **What changed** — Replaced the initial driver’s shell-turn loop with upstream DefaultAgent and DockerEnvironment. AIME uses the same agent with a text-only answer sheet. Both arms save the original mini-SWE-agent trajectories.
- **Tests run & result** — Exercised the harness on a one-call math submission and a two-call C/Python submission with a known working file. The latter compiled and ran under the original Terminal-Bench checks.
- **Peak VRAM (GPU 0 / GPU 1)** — Harness controls used CPU. Hardware peaks are recorded by the native backend.
- **Next step** — Score the paired hardware runs with the four original terminal graders and the 16 checked math answers.

- **Supplementary live comparison** — Randy runs the untrained one-pass model alongside tenspeed’s two-pass model. Tenspeed then runs three passes on the questions missed by either earlier version. The official base pack and diagnostic executable are identical across both hosts. Each public question now runs to the model’s end token, with rolling context as needed. All scored attempts start fresh after the capped pilot.
- **Scoring and timing** — The browser shows each question’s verdict, elapsed time, and terminal grading time. The first stock failure was independently verified by checking all 720 permutations. The model omitted 120 valid cases and voluntarily submitted 276. [Method, live viewer, and audit](docs/BARE-LOOP-20.md)
- **Question 9 audit** — Stock wrote 13,290 regular tokens and stopped after 186.2 seconds. Two passes wrote 2,785 regular tokens and stopped after 39.4 seconds. Both also emitted one end token. Stock restarted its counting after deriving an impossible probability and reread its context twice. The two-pass answer assumed independence and explicitly submitted 4421. Enumerating every outcome gives 029. The live board now identifies out-of-range answers and shows question, regular and marked-thinking token counts.

- **Sampling restart, December 6** — Archived 15 completed greedy attempts and stopped the two unfinished answers. Randy had tried successive candidates on AIME II #8. Tenspeed repeatedly wrote the same four-digit answer on AIME I #14. The new non-thinking run starts all arms fresh with temperature 0.7, top-p 0.80, top-k 20, min-p 0.0, presence penalty 1.5 and repetition penalty 1.01. Basalt applies the penalties over its standard 64-token history. Both rigs reported the identical preset and matched every token and log probability on the stock control.
- **First scored question after restart** — On AIME I #7, Randy’s one-pass answer failed after 491 tokens and 5.4 seconds. Tenspeed’s two-pass answer passed after 781 tokens and 12.1 seconds. Both ended naturally. The thinking preset uses temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence penalty 0.0 and repetition penalty 1.01. Both prompt modes and native sampling commands were checked. Hardware scoring is running in non-thinking mode. [Settings and reproduction](docs/BARE-LOOP-20.md)

- **Supplementary comparison stopped December 6.** Six answers were graded, two were interrupted, and the third arm never started. Stock corrected itself on I #11 and submitted 896 after 32,101 tokens. Tenspeed was still rechecking I #9 after 13 min 21 sec. Six full context refills spent over five minutes rereading the shortened history. Corrected the Python worker to honor both Qwen end tokens. The benchmark remains stopped. [Evidence, Hugging Face research and next comparison](docs/BARE-LOOP-20.md#december-6-repetition-investigation)

### Native full-context AIME replay

The public benchmark now requests Randy’s 196,608-token window and tenspeed’s 262,144-token window, and verifies the exact context in Basalt’s startup reply. Both native engines opened those sizes for the paired AIME I #9 and #11 replay. Randy’s one-pass practice answer and log probabilities matched its pinned stock binary exactly after using the stock layer placement. Tenspeed allocated its two independent middle stages with the full window after reserving GPU space and reducing temporary prompt buffers to 512 tokens. The largest replay prompt is 254 tokens. All four attempts use seed 818 and the same non-thinking sampler. The scoreboard shows output rates and grades per question. [Replay protocol and measurements](docs/BARE-LOOP-20.md)

**Replay scores.** Both rigs passed AIME I #9 and missed #11. On #9 the two-pass model repeatedly derived 29 before submitting it in 349.8 seconds. All prior text stayed visible, and all four responses ended naturally in one window. Randy generated 70.0 tokens/s on #9 and 67.3 on #11. Its former 8K run reached 116.8 on #9 with all expert weights on GPU, compared with 3.4 GiB in system RAM at full context. [Per-question scores, rates and repetition evidence](docs/BARE-LOOP-20.md#full-context-replay-of-aime-i-questions-9-and-11)

**Full-board math scores with thinking off.** One pass solved 9/16 and two solved 6/16. All three two-pass answers finishing in under a quarter of the one-pass time contained identifiable math errors and submitted their own final number. Both machines received the same questions and answer instructions. The pentagon was the only one of those three that stock solved. [Timings, answers and independent checks](docs/BARE-LOOP-20.md#why-three-two-pass-math-answers-ended-early)

**Two-pass C/Python attempt stopped on request.** The model repeated a 1,120-character passage 180 consecutive times. It emitted 75,076 tokens before the operator stopped generation. The board initially preserved the record as unfinished. The subsequent repetition-failure rule scored it as a failure and retained it for three passes. [Interruption accounting](docs/BARE-LOOP-20.md#interrupted-cpython-attempt)

**Three-pass full-context startup on Tenspeed.** The engine opened 262,144 tokens and began the 15 selected tasks with all four additional middle stages allocated. Giving the first stage a 2,048-slot expert cache left room for the other three stages at the existing 4,096 MiB reserve. This changes expert placement. The pack, executable, sampler and prompts match the earlier arms. [Native cache settings](docs/BARE-LOOP-20.md#sampling-presets)


**Repeated output now counts as a failure.** Two passes repeated a 375-token code passage and three passes repeated a 302-token math passage. Replaying the guard against recorded output caught both and spared all 39 naturally graded attempts on the first two arms. The rule keeps long answers uncapped while they continue producing changing text. [Failure rule and controlled experiment](docs/BARE-LOOP-20.md#repetition-failures-and-the-longer-history-experiment)

**Repetition fix tested on both original failures.** With a 512-token lookback, three-pass AIME I #7 finished and submitted 381 (key 396). Two-pass C/Python repeated a three-character fragment at least 1,366 times. The live guard ended that attempt at 3,841 tokens in 81.9 seconds and recorded a failure before executing a command. Both experiments held the model, seed, other sampler settings and expert placement fixed. The longer history alone fixed neither grade. [Token counts, timing and trajectory hashes](docs/quick20-repetition-replay.json)

**Three-pass pentagon stopped and failed.** The model copied 11,700 characters of its earlier derivation. The two matching passages started 16,632 characters apart, outside the original consecutive-cycle check. The new check caught an 8,192-character exact copy at token 32,384. It spared the 39 naturally finished one- and two-pass attempts, the three-pass grid answer and all three stock thinking-on comparisons. [Evidence and scope of the check](docs/BARE-LOOP-20.md#a-long-copied-derivation-on-three-passes)

**Randy resumed the separate Phase 5 training run.** The host launcher was looking for the retired 1M-context inference service when the stock benchmark finished. The launcher now checks the active service name and its live request counters. The output-head parity gate passed again. Training restored optimizer step 120 with 17,858 supervised tokens and advanced to step 124 with 18,258 supervised tokens and a finite gradient norm of 0.672. The benchmark grades use the frozen base.

**Tenspeed reproduced the two-token C/Python loop.** At two positions in the same recorded answer, the ordinary settings continued the cycle on all eight next-token draws across four seeds. Charging each token an extra 0.1 for every occurrence in the previous 512 tokens broke the cycle on all eight paired draws. In a fresh full-task run with the extra penalty, all six responses ended on their own. The task still failed because the final C file did not compile. The run took 237.2 seconds and emitted 3,358 tokens. [Paired measurements](docs/BARE-LOOP-20.md#what-made-the-cpython-loop-persist)

**The resumed three-pass board stopped a repetition automatically.** On AIME I #15 the model repeated a 230-character passage 18 times. Basalt stopped at 8,705 tokens, the board recorded a failure, and the next question started. Three previously observed math loops are queued for a separate test of the setting that prevented the C/Python loop. [Selection and controls](docs/BARE-LOOP-20.md#three-pass-prevention-check)

**Public bare-loop comparison complete.** One pass solved 10/20 and two passes solved 6/20. On the 15 questions missed by either, one pass solved 5, two passes solved 1 and three passes solved 1. The third pass gained 1 previously missed by two passes (II#9) and lost 1 solved by two passes (II#11). [Results by question](docs/quick20-full-board-results.json)

**Why the thinking scoreboard can pause at a full window.** Tenspeed generated 261,802 tokens on AIME I #15 in its first two-pass window. At that point the next read consists of the original 334-token prompt and the last 130,901 generated tokens. The output counter stays still during that read. On the same rig the two-pass reader processed a 5,530-token coding prompt at 50.2 tokens per second. On Randy the stock reader processed a 98,467-token grid refill at 4,014 tokens per second. The long-input paths differ, so answer time on these rigs includes a different cost for rereading. The 8,192 setting in the run receipt is the requested prompt-read threshold. [Runtime override](native/basalt-qwen4-a8c99e07.patch#L341) · [Sampling and context settings](docs/BARE-LOOP-20.md#sampling-presets)

**Thinking-on quick comparison complete.** With thinking on, one pass solved 2/3 and two passes solved 2/3 across the three questions selected for their unusually short two-pass answers. [Scores, times and same-rig check](docs/quick20-thinking-comparison.json)

**Three-pass math repetition replay complete.** With a 512-token lookback and a 0.1 frequency penalty, 3 of the three math answers ended naturally, 0 triggered the repetition rule and 0 passed the official answer check. [Scores and times](docs/quick20-math-frequency.json)

**New quick-board attempts have 15 minutes per problem.** The clock covers the whole attempt on each arm, including thinking, prompt reads and shell commands. A timeout scores a failure, preserves emitted token counts and discards any partial command. The original board and thinking comparison completed under the earlier protocol. On the thinking-on grid problem, the two-pass model took 2 hours 36 minutes and submitted a wrong answer. A shortened-deadline test using a controlled worker exercised the same Mini agent, native protocol reader and scoreboard. One worker ignored the stop and was replaced, a second timed out before emitting a token, and the next answer passed. [Benchmark rules](docs/BARE-LOOP-20.md) · [Original times and grades](docs/quick20-thinking-comparison.json)

**Trained two-pass checkpoint at update 400.** Randy processed 400 training windows covering 62,358 of the planned 2,000,000 supervised response tokens (3.12%). The windows span 396 accepted Python solutions to 89 distinct problems. Fred verified both file hashes and restored the weights and optimizer state exactly. Each of the four second-pass gates had moved from zero, with multipliers between 0.0274 and 0.0426. Whether that change helps solve unseen problems will be measured against stock and the equally trained one-pass adapter after training. [Checkpoint and restore instructions](docs/PHASE-5.md)

**Warm-up data coverage.** Both trained arms will see 12,600 accepted Python solutions to 177 distinct problems within the registered two-million-token budget. Ten problems supply 37.8% of those response tokens. An exact statement-text check found zero overlaps between the 150 held-out problems and either training source. [Corpus counts and comparison method](docs/PHASE-5.md)

**Earlier two-pass comparison sealed.** Tenspeed completed 600 held-out coding attempts and 96 canary attempts with the earlier two-pass overlay. Fred independently verified the fingerprint. Scores stay sealed until both trained models finish. [Blinded receipt](eval/seals/prior.json)

**Phase 5 training paused.** The last verified restart point is update 640 with 99,911 of 2,000,000 supervised tokens. The log reached 100,270 at update 642. A restart from this checkpoint would repeat the final 359 tokens. Updates 540–640 processed 16,642 targets in 2.629 hours, about 6,330 per hour. At that pace the two-pass warm-up alone had about 12.5 days remaining. The matched one-pass warm-up and reward training are also paused. Tenspeed’s separate public-question comparison runs inference only. [Recovery checkpoint](eval/checkpoints/warmup-looped/current.json)

**Randy’s 50-series production endpoint now serves Qwen4-35B-A3B Unbound.** The existing `qwen4-35b-a3b` model ID serves the stock, one-pass Unbound model through Basalt `a8c99e07`. The 45,937,527,606-byte NVFP4 pack matched SHA-256 `5e73223ca785544e23d383227cee62162a3a1af907f0151b707f5ca4a13b0ade`. The live engine mapped the read-only pack and reported a 196,608-token context. Its process used 11,302 MiB on the RTX 5070 and 9,634 MiB on the RTX 5060 Ti after the first request. Through the production router, an ordinary chat returned 13 for 6 + 7 and a streamed chat returned 56 for 8 × 7 and finished normally. The 3090 service kept the same worker and passed its health check. The router display name will update on its next service start. Phase 5 training remains paused.

**Tenspeed Unbound pilot complete.** Both packs ran the same three public problems with one and two passes. Per-question grades, timing, tokens, memory and the separate training check are recorded in the [pilot results](docs/BARE-LOOP-20.md#completed-tenspeed-pilot).

**Randy’s Basalt production window increased to 1,048,576 tokens.** The existing `qwen4-35b-a3b` route serves the one-pass Unbound pack on the RTX 5070 and RTX 5060 Ti, with one active request at a time. On December 7 the engine read 1,002,750 uncached input tokens in 150.807 seconds (6,649 tokens/s). The first answer token reached the client at 151.52 seconds, and the model returned the exact accession number planted halfway through the document. A follow-up reused 1,002,757 tokens and generated 256 new tokens in 2.622 seconds (97.6 tokens/s by Basalt, about 97 tokens/s from the client stream). Its first token reached the client in 0.387 seconds. The router advertises the full context window. Its legacy display label will refresh at the next router service start.

**Repaired the explicit `qwen4-35b-a3b-1m` route on Randy.** It had selected the old stock pack even though the default production route served Unbound. Both packs were on the local Samsung 9100 PRO NVMe. During the slow stock load, disk utilization averaged 3.3% over four seconds while the loader consumed eight CPU cores. Of 1,259 CPU samples, 1,252 included Linux memory compaction and 1,258 included an anonymous huge-page fault. The production Basalt launcher now disables transparent huge pages for its own processes. The explicit 1M route loads the verified Unbound pack and accepts images. The first text answer after unloading took 43.6 seconds with image support enabled. A warm, idle request from another machine took 0.72 seconds. The endpoint correctly identified both colors in a test image, and two requests exceeding 270,000 input tokens subsequently returned HTTP 200. The existing 3090 worker remained online. At the operator’s request the two production model IDs will become aliases of a single worker on the next normal router restart.

**Randy keeps idle production models loaded.** All nine model entries in llama-swap have `ttl: 0`. Each GPU pair has its own persistent swap group, so a request for a different model in one group can release that group’s cards. The Unbound 1M Basalt profile now explicitly sets `idle-sleep` and `idle-unload` to zero, matching the live settings. The configuration check passed and both existing workers stayed ready. Until the next normal router restart merges the Unbound model IDs, use `qwen4-35b-a3b-1m` consistently to avoid a name-triggered reload.

**Randy’s Unbound 1M worker reused 91% of input tokens across large production requests.** Between 02:00 and 02:48 UTC on December 8, 2026, the router reported usage for 93 requests with at least 100,000 input tokens. Of those, 61 reused at least 99% of their input and eight reused less than half. The same Basalt worker stayed loaded throughout. The native engine log and proxy request fingerprints showed two distinct cases.

- A 257,876-token request had different system instructions and tool definitions from the preceding large request. Basalt read the entire prompt and took about 95 seconds to start answering. A later turn reused 264,363 of 264,420 tokens and started answering in about one second.
- A 264,788-token request fell back to a checkpoint at token 20,692. It disconnected after Basalt had read another 189,982 tokens. The next request reused the same checkpoint, reread 244,632 tokens, and took about 92 seconds to start answering. The following turn needed only 123 new tokens. The system and tool fingerprints matched across these turns. The client supplied no session ID for the proxy’s message-by-message comparison, so the records cannot distinguish a change in earlier messages from a missing matching checkpoint. On a repeat, a stable `X-CFR-Session` per conversation and `X-CFR-Branch` per branch allow the proxy to compare consecutive requests without logging prompt text.

**Staged a larger conversation cache for Unbound’s next normal load on Randy.** The worker had evicted saved conversations 30 times and still had four parked entries using under 1 GiB of its 24 GiB allowance at 03:02 UTC. The production profile now sets `conversation-cache-slots` to 12 and keeps `conversation-cache-mib` at 24576. Basalt reads the slot count when it creates the worker. The active worker continued serving with four slots, preserving the current conversation. The 3090 endpoint also stayed ready. In the same 02:00–02:48 UTC window, the two QEngine model names on Randy reused about 98% of the input tokens on their large requests. Different requests reached the two backends, so these figures describe the workload each served.

In a CPU replay using the pinned Basalt `a8c99e07` cache implementation, six synthetic conversations shared a 20,692-token opening and diverged thereafter. Returning to the first conversation with one token appended reused only the opening with four slots (two evictions). With 12 slots it reused all 264,420 previous tokens (zero evictions). The replay used synthetic checkpoint state to isolate the slot limit. The upstream conversation cache test passed all 15,361 checks, and the installed Basalt parser accepted the new profile. A live latency result with 12 slots is pending the next normal load. Earlier edits to chat history can still require a reread from the last matching checkpoint.

**Randy’s 3090 QEngine experiment targets INT6 Unbound v1.1.** The stock control already serves INT6 experts with INT8 dense weights on two RTX 3090s at a configured 1,048,576 tokens. On December 8 a CPU format check fetched the BF16 bytes of layer 0, expert 0 from NoKeep revision `184bef25ada4bf9e4b7f5a017ae7f267ab61e20f`. For each row, the probe divided the maximum absolute weight in each group of 128 by 31, stored the scale as FP16, and rounded the signed levels to the nearest integer. It wrote the biased levels as QEngine’s low four-bit and high two-bit planes, reopened the safetensors file, and independently unpacked it. All 3,145,728 integer codes across gate/up and down matched. Relative L2 weight error against BF16 was 2.94% for INT6 and 13.00% for an INT4 control using the same rule with divisor 7. This measures one expert with round-to-nearest quantization. The stock QEngine pack uses GPTQ calibration. A calibrated full checkpoint, dual-3090 generation, Hermes tool use, and a 1M-context run are still unverified for Unbound. [Unbound source](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/tree/184bef25ada4bf9e4b7f5a017ae7f267ab61e20f) · [QEngine 1.7.4 loader](https://github.com/bpx03/QEngine/blob/3fe0a6b01cb8662591abeae2ae8373c5851ca6fe/src/flash/flash.cu#L2093) · [Stock INT6 checkpoint](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine)

**Built the full Unbound v1.1 QEngine INT6 candidate on Randy’s NVMe.** All 33 BF16 weight shards passed the source checksum check. The conversion used 1,536 calibration tokens, wrote all 40 routed-expert layers, and verified the shape and type of every tensor across 84 files. The candidate contains 54,188,353,528 bytes of tensor data. The released stock index had 164 stale entries and omitted 362 tensors present on disk. The new index lists all 2,412 distinct tensor names from the candidate’s actual files. The 20,800,465,920 bytes of quantized lookup data matched stock across all 128 tensors. Against original BF16, both tables measured 0.6416% mean and 1.1008% maximum relative row error on the same 8,192 sampled rows. These are lookup-vector measurements. [Conversion steps and numerical checks](scripts/qengine/README.md)

**Unbound v1.1 INT6 is serving through Randy’s existing `qwen4-35b-a3b-qengine` route on the two RTX 3090s.** The offline comparison used six held-out passages and 258 next-token positions. The candidate picked the same top token as BF16 at 237 positions (91.86%). Mean KL was 0.01872 nat and mean next-token loss changed by −0.01440 nat. Both met the predeclared 0.15-nat limits. This small sample measures conversion fidelity.

The running container mounted the candidate read-only and advertised 1,048,576 tokens. A real Hermes Agent called `read_file`, received a fresh dispatch code, and returned it exactly. Through the production router, Unbound also recovered the exact passphrase one-third of the way through a 1,048,158-token prompt with zero cached tokens. End-to-end time was 465.53 seconds. The engine measured 2,382.62 input tokens/s and 78.75 output tokens/s for the 13-token answer. A separate 4,062-token prompt prefilled at 9,843.66 tokens/s. Three 256-token responses on the live service decoded at 55.26, 97.46 and 110.02 tokens/s. The first cutover briefly restored stock when the readiness probe timed out after eight seconds during image processing. The retry allowed for busy startup and verified the mount and model window. Randy’s separate Blackwell Basalt endpoint remained ready. [Measurements and receipts](docs/qengine-unbound-3090.json)

# Does an extra pass help before training?

The same frozen Qwen4 model gets two attempts at the test as a whole. In the first run its middle layers run once. In the second run layers 12 through 27 run twice. The model uses the second result directly. Neither version receives an add-on or any training. Each version gets one attempt per question. This test runs separately from the locked coding experiment.

| Questions | What counts as correct |
|---|---|
| 16 AIME problems | The final integer matches the published key. The set uses problems 7, 8, 9, 11, 12, 13, 14 and 15 from each of the 2026 AIME I and II exams. |
| Schedule a meeting | The submitted calendar event passes the original tests for availability and tie-breaking. |
| Read a 3D-printer file | The output file contains the text represented by the printer movements. |
| Write a Fibonacci program | The same source file runs correctly as both C and Python. |
| Build a Fibonacci circuit | The submitted circuit fits the gate limit and produces the required results in the simulator. |

All 16 math answers agreed across the dataset and the independent printed answer keys. The sources differed on AIME II problem 10, which is outside the selection. The questions and budgets were fixed before generation. Each of the four terminal graders accepted a positive control and rejected the initial workspace. [AIME dataset](https://huggingface.co/datasets/math-ai/aime26/tree/79037aebdb6580008fb960d17cb21fd3099083e3) · [AIME I key](https://live.poshenloh.com/past-contests/aime/2026I/answers) · [AIME II key](https://live.poshenloh.com/past-contests/aime/2026II/answers) · [Terminal-Bench revision](https://github.com/laude-institute/terminal-bench-2/tree/2fd12b88aafdd04a52c298e3940bcb189f9766d6)

Both versions run on tenspeed with identical prompts, greedy decoding and the same question-specific limits. Math gets 2,048 output tokens with no tools. A terminal task gets up to six shell turns and 3,072 output tokens in a fresh offline container. Each shell call can run for 25 seconds. The original task image and pytest checks are pinned. The C/Python task gets the Python 3.12.3 runtime named in its instructions. Terminal scores reflect this shortened offline setting. These public questions may have appeared in the base model’s original training.

## Agent harness

Both arms run through mini-SWE-agent 2.4.6. Its `DefaultAgent` manages the conversation, turn limits, tool observations and termination. For the terminal tasks its `DockerEnvironment` executes the commands in each task’s official image. For AIME an answer-sheet environment collects one text submission and provides no tools. The local Basalt connector handles generation and counts tokens. Every question writes a standard mini-SWE-agent trajectory with the harness version and exit status. [Pinned harness](https://github.com/SWE-agent/mini-swe-agent/tree/a83fcae82d2a08f0ee0c688f9d137b3566c097f8)

## Reproduction

Apply the pinned trainer patch followed by the bare-loop diagnostic patch to a clean Basalt checkout at the registered revision and build its Linux `basalt` target with CUDA architecture 120 and the trainer loop library. The diagnostic takes `--bare-loop`, loads zero overlay parameters, and logs two independent middle verifier stages. Running the same diagnostic binary without the flag uses the one-pass path. A short deterministic prompt must match the separately built stock engine token for token and log probability for log probability before evaluation. [Registered questions and budgets](../eval/quick20.json) · [Diagnostic patch](../native/basalt-bare-loop-a8c99e07.patch)

Install `mini-swe-agent==2.4.6` in the task driver’s Python environment. Run the native backend on the GPU host and the task driver on a Docker host. Point `--backend` to a JSON argument array that invokes `eval/quick20_native.py` with the pack, stock binary, diagnostic binary, expert profile, output directory and a trailing `--arm`. The driver appends the arm name. Both may run on one host. The four official images must be present by their registered content digests. Point `--pytest` to a directory containing pytest 8.4.1 and its dependencies, and `--python` to a relocatable CPython 3.12.3 installation.

```sh
python3 eval/quick20.py --aime "$DATA/aime2026.jsonl" --terminal "$TERMINAL_BENCH_CHECKOUT" \
  --backend "$DATA/backend.json" --pytest "$PYTEST_PACKAGES" --python "$PYTHON_3123" --out "$DATA/results"
```

The driver saves each answer and checks both arms used the same executable and physical GPUs. Its result includes per-question correctness, emitted tokens, length cutoffs, terminal turns and which questions changed from a pass to a fail or vice versa.

# Does an extra pass help before training?

The frozen Qwen4 model takes all 20 questions with one and two passes through layers 12 through 27. New boards stop once the one-pass and two-pass runs are scored. The archived three-pass comparison covered questions missed by either of the first two versions. Each repeat uses the preceding pass’s output directly and has its own attention and recurrent state. Each scheduled version gets one attempt per question with zero learned overlay parameters. This public test runs separately from the locked coding experiment.

| Questions | What counts as correct |
|---|---|
| 16 AIME problems | The final integer matches the published key. The set uses problems 7, 8, 9, 11, 12, 13, 14 and 15 from each of the 2026 AIME I and II exams. |
| Schedule a meeting | The submitted calendar event passes the original tests for availability and tie-breaking. |
| Read a 3D-printer file | The output file contains the text represented by the printer movements. |
| Write a Fibonacci program | The same source file runs correctly as both C and Python. |
| Build a Fibonacci circuit | The submitted circuit fits the gate limit and produces the required results in the simulator. |

All 16 math answers agreed across the dataset and the independent printed answer keys. The sources differed on AIME II problem 10, which is outside the selection. The questions and budgets were fixed before generation. Each of the four terminal graders accepted a positive control and rejected the initial workspace. [AIME dataset](https://huggingface.co/datasets/math-ai/aime26/tree/79037aebdb6580008fb960d17cb21fd3099083e3) · [AIME I key](https://live.poshenloh.com/past-contests/aime/2026I/answers) · [AIME II key](https://live.poshenloh.com/past-contests/aime/2026II/answers) · [Terminal-Bench revision](https://github.com/laude-institute/terminal-bench-2/tree/2fd12b88aafdd04a52c298e3940bcb189f9766d6)

Randy runs one pass while tenspeed runs two passes. Both use the same prompts, the pinned Qwen4 chat encoder and the selected sampling preset. Math allows written work with no tools. Each arm has 15 minutes to solve each problem. The clock starts when the driver opens the question and spans all model calls, context reads and shell commands. An expired attempt scores a failure labeled **Time limit reached**. An earlier verified repetition scores **Repeated output**. Model loading precedes the clock and the independent grader runs after submission. Randy uses 196,608 tokens of native context and tenspeed uses 262,144, matching the reported serving configurations. The benchmark checks the native window at startup. If that machine’s entire window fills, the driver keeps the prompt and the most recent half-window of generated text in view, continues generating, and retains the full answer for grading. The result records how many windows were used. Terminal tasks allow six shell turns, with 25 seconds per shell command. The original task image and pytest checks are pinned. The C/Python task gets the Python 3.12.3 runtime named in its instructions. Terminal scores reflect this shortened offline setting. These public questions may have appeared in the base model’s original training.

## Sampling presets

| Setting | Non-thinking (current run) | Thinking |
|---|---:|---:|
| Temperature | 0.7 | 1.0 |
| Top-p | 0.80 | 0.95 |
| Top-k | 20 | 20 |
| Min-p | 0.0 | 0.0 |
| Presence penalty | 1.5 | 0.0 |
| Repetition penalty | 1.01 | 1.01 |

Both presets use Basalt’s standard 64-token penalty window. The first window uses seed 818. At each context refill, the driver adds the number of tokens generated so far to that seed. A repetition penalty changes the odds of repeating text. A sustained verbatim cycle ends the attempt as a failure. Other responses run to the model’s end token or the question deadline. Stock parity checks still use greedy decoding.

Each results directory records its mode and settings in `sampling.json`, and each GPU worker reports its settings in `generation.json`. The driver checks that they match before asking a question. Use `--mode thinking` and a fresh results directory for a thinking run. The encoder opens the thinking span, and mini-SWE-agent receives the visible answer after the span closes.

For a paired replay of AIME I questions 9 and 11, add `--paired-aime 2026-I-09 2026-I-11` to the driver command and use a fresh output directory. The scoreboard then tracks four attempts. Each attempt records timestamped output chunks in `<question>.stream.jsonl`, followed by the complete graded trajectory. The driver requests a short-read threshold of 8,192 and a 512-token prefill workspace. Stock can use its batched prompt reader above that threshold. With two or three passes the pinned engine sets the threshold to the full context so text prompts go through the repeated middle layers. Both paths keep the full context available for generation. Stock and the one-pass diagnostic use the same layer placement so their practice answers and log probabilities can be compared exactly. The looped engine reserves 4,096 MiB per GPU for the extra visit before allocating its expert cache.

Add `--trace-output` to record live model text for the full board as well. Each chunk records the tokens already generated in earlier agent turns, so a multi-turn Terminal-Bench attempt can be followed from start to finish. On Tenspeed, three passes use a 4,096 MiB reserve and `--expert-cache 2048` to size the first stage independently. Automatic sizing exhausted the room for a later stage, first on GPU 0 and then, with a 5,120 MiB reserve, on GPU 1. Basalt applies the same reserve to its split stages. With the explicit first-stage cache, the four stages received 2,048, 809, 2,048 and 522 expert slots. The native engine opened the full 262,144-token context and confirmed four independent extra middle stages before starting the first scored question.

## Agent harness

All three versions run through mini-SWE-agent 2.4.6. Its `DefaultAgent` manages the conversation, turn limits, tool observations and termination. For the terminal tasks its `DockerEnvironment` executes the commands in each task’s official image. For AIME an answer-sheet environment collects one text submission and provides no tools. The local Basalt connector handles generation and counts tokens. Every question writes a standard mini-SWE-agent trajectory with the harness version and exit status. [Pinned harness](https://github.com/SWE-agent/mini-swe-agent/tree/a83fcae82d2a08f0ee0c688f9d137b3566c097f8)

## Reproduction

Apply the pinned trainer patch followed by the bare-loop diagnostic patch to a clean Basalt checkout at the registered revision and build its Linux `basalt` target with CUDA architecture 120 and the trainer loop library. The diagnostic takes `--bare-loop --loop-passes 2` or `--bare-loop --loop-passes 3`. On the dual rig it logs two additional middle verifier stages for two passes and four for three passes. Running the same diagnostic binary without the flag uses the one-pass path. A short deterministic prompt must match the separately built stock engine token for token and log probability for log probability before evaluation. [Registered questions and budgets](../eval/quick20.json) · [Diagnostic patch](../native/basalt-bare-loop-a8c99e07.patch)

Install `mini-swe-agent==2.4.6` in the task driver’s Python environment. Run the native backend on the GPU host and the task driver on a Docker host. Point `--backend` to a JSON object keyed by the two registered hardware profile names. Each value is an argument array that invokes `eval/quick20_native.py` with the pack, stock binary, diagnostic binary, expert profile, output directory and a trailing `--arm`. The driver appends the arm name and `--mode non-thinking` or `--mode thinking`. Launch wrappers must forward both arguments. The driver runs one worker per hardware profile. The four official images must be present by their registered content digests. Point `--pytest` to a directory containing pytest 8.4.1 and its dependencies, and `--python` to a relocatable CPython 3.12.3 installation.

```sh
python3 eval/quick20.py --aime "$DATA/aime2026.jsonl" --terminal "$TERMINAL_BENCH_CHECKOUT" \
  --backend "$DATA/backend.json" --pytest "$PYTEST_PACKAGES" --python "$PYTHON_3123" --out "$DATA/results"
```

All three versions use the stock engine’s expert-kernel selection and the same diagnostic executable. Each saved trial must agree with its mini-SWE-agent trajectory on harness version, environment, call count, emitted tokens, submission and exit reason. The driver checks stock practice tokens and probabilities across the rigs and verifies the two- and three-pass runs used the same physical GPUs.

## Live scoring and timing

Run the read-only viewer alongside the task driver and open its address in a browser.

```sh
python3 eval/quick20_watch.py --out "$DATA/results" --bind 127.0.0.1 --port 8765
```

The board refreshes every two seconds. Each cell reports the score as soon as the answer is graded. Elapsed time starts when the driver opens the question and ends when it saves the score. Terminal timing includes container setup, tool use and the original grader, with grading time shown separately. The bottom bar counts scored attempts out of 40 on the default full board. Archived boards that included three passes also show third-pass eligibility. The exported result lists question-level gains and losses between the first two versions on all 20 questions. When explicitly requested with `--include-third-pass`, it also compares two and three passes on the selected subset. Skipped questions receive no three-pass score.

## First-question audit from the archived greedy run

On the uncapped greedy run, stock submitted `Final: 276` after 1,713 tokens and 15.8 seconds. The original prompt reached the agent intact. The grader extracted 276 and the generation ended with EOS in its first context window. Enumerating all 720 permutations gives 396 valid permutations. Stock omitted all 120 single cycles of length six. Its sum for the other valid cases was correct.

An earlier two-pass answer to AIME I question 9 reached the former 2,048-token limit before submitting a number. The current scoreboard starts with fresh attempts on all questions.


## Token counts and the archived greedy question 9

Question tokens count the original task wording with the frozen pack’s tokenizer. The initial prompt also includes the system message, chat markup and answer instructions. Input processed includes later turns and any context rereads. Each emitted token counts once as regular output, explicitly marked thinking, or a control token such as EOS. The direct-answer template closes the thinking span before generation. Reasoning written in the answer counts as regular output. The extra layer visits produce no text tokens of their own.

For 2026 AIME I question 9, both versions received the same 174-token question and 250-token initial prompt. The table records native generation and the time from question start to saved score.

| Version | Regular | Marked thinking | End tokens | Input tokens processed | Seconds to score | Submitted |
|---|---:|---:|---:|---:|---:|---:|
| One pass on Randy | 13,290 | 0 | 1 | 8,684 | 186.2 | 701 |
| Two passes on tenspeed | 2,785 | 0 | 1 | 250 | 39.4 | 4421 |

Stock derived a probability of 3/2, noticed the contradiction, and revisited its counting. Its transcript contains 13 lines beginning with “Wait”. Crossing the context boundary twice added 70.5 seconds of prompt processing. The two-pass response multiplied probabilities of dependent sticker events and finished within its first window. It explicitly submitted 4421, outside the AIME range. Enumerating the 46,656 roll sequences gives 6,480 qualifying outcomes among 14,400 with all even stickers visible. The conditional probability is 9/20 and the requested answer is 029. Both native generations ended with EOS. The models ran on different rigs, so their decode rates alone do not isolate the cost of a layer visit.

## December 6 repetition investigation

The non-thinking comparison was stopped on request. Randy scored three of four completed AIME answers correctly. Tenspeed scored two of two. Randy’s I #12 and tenspeed’s I #9 were interrupted. Three passes never started. The arms completed different subsets, so these figures do not measure a benefit from looping.

| Attempt | What happened |
|---|---|
| Randy, I #9 | Submitted 029 and passed after 4,934 tokens in 44.4 seconds. |
| Tenspeed, I #9 | Revisited the same sticker placements, derived a probability greater than one and started checking again. The last progress report showed 32,104 tokens at interruption, 13 min 21 sec after the question started. |
| Randy, I #11 | Mentioned 4008 twenty times across four successive generation windows, then corrected its calculation and submitted 896. Passed after 32,101 tokens in 8 min 46 sec. |

### What the logs establish

The interrupted run reserved eight positions in an 8,192-token window. On I #9 the first prompt occupied 254 positions. After the first 7,930 output tokens, each refill submitted the original prompt and just the newest 3,965 output tokens as a fresh request. Six complete refills logged zero reused tokens. Reading each 4,219-token prefix took about 54 seconds on tenspeed, or over five minutes in total. Earlier calculations fell out of the model’s view even though the grader retained the full text. This explains a measured part of elapsed time. Its effect on answer quality still needs a controlled comparison. [Runner](../eval/quick20_native.py)

Qwen registers two end tokens. Basalt’s Qwen adapter also recognizes both. Our Python runner checked only the pack’s primary ID. The runner now verifies the engine’s advertised end tokens and treats either as a natural end, including at the exact context boundary. Previously an alternate end token inside a window would normally produce an error. The long attempts continued returning full windows. We found no evidence that either attempt emitted the alternate end token and continued. [Qwen generation configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/generation_config.json)

### What others have tried

- **Sampling.** Qwen recommends presence penalty 1.5 for non-thinking and 0 for thinking, with repetition penalty 1.0 in both. Its suggested presence-penalty tuning range is 0–2. We used the requested 1.01 repetition penalty and Basalt’s default 64-token penalty history. A token penalty cannot recognize a repeated idea expressed in different words. In a community thread on tool-call loops, users reported different results with the same settings. One reported improvement after an engine update without identifying a specific fix. [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) · [Unsloth community report](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/32)
- **Thinking effort.** An independent evaluator reported one engineering task reaching 8,192 tokens without a final answer under greedy high effort, then solving the same task with 158 thinking tokens at low effort. That was a different engine and task. Our interrupted run already had thinking disabled and was repeating in visible text. [Hugging Face field evaluation](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/68)
- **Longer uninterrupted context.** A community member reported 128K context on stock Basalt NVFP4 with a 16 GB RTX 5060 Ti. Different KV precision, cache settings, and extra passes affect memory. This is a feasibility lead for our two rigs. It does not establish a safe size on Randy’s 12 GB card or prove a larger window cures repetition. [Basalt hardware report](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/93)
- **Loop-aware decoding.** Sushi reports that a trained recurrent adapter with a small adjustment to the last pass’s hidden state during thinking used about 19% fewer tokens than plain three-pass generation on ten coding problems. This mechanism is active during thinking. The adapter author’s larger audit also found the earlier accuracy gains shrank substantially. This is a separate experiment from our raw two-pass, non-thinking comparison. [Sushi results](https://github.com/beamivalice/sushi/blob/main/blog/qwen4-35b-loop.md) · [Adapter and larger audit](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)

For the next diagnostic, replay I #9 and I #11 at a matched seed and sampler in one uninterrupted context large enough to cover the observed 32K-token attempts. Verify actual fit on each GPU pair first. Compare the final answer, repeated calculations, prompt rereads, and time across several paired seeds before changing penalties, prompting, or the overlay. Repeated intermediate answers should trigger observation. Automatically accepting the first confident number would have lost Randy’s correct answer on I #11.

## Full-context replay of AIME I questions 9 and 11

On December 6 the two rigs ran the same questions concurrently through mini-SWE-agent 2.4.6. Both used seed 818, the registered non-thinking settings, repetition penalty 1.01 and the same frozen pack and diagnostic executable. There was no answer-token limit. Randy opened a native 196,608-token window and tenspeed opened 262,144 tokens. All four answers ended naturally inside their first window. Basalt read **254 input tokens on #9 and 237 on #11**, exactly once on each rig. Every answer included one end token and zero hidden thinking tokens.

| Rig and passes | AIME I | Submitted | Grade | Time to score | Regular output tokens | Native output tokens/s |
|---|---|---:|---|---:|---:|---:|
| Randy, one | #9 | 029 | Pass | 76.0 s | 5,103 | 70.0 |
| tenspeed, two | #9 | 029 | Pass | 349.8 s | 16,249 | 47.2 |
| Randy, one | #11 | 563 | Fail (key 896) | 16.5 s | 893 | 67.3 |
| tenspeed, two | #11 | 140 | Fail (key 896) | 23.8 s | 873 | 46.2 |

**Question 9 still repeated.** The two-pass transcript first explicitly computed the correct sum of 29 in the chunk ending at token 12,288. It reopened the same counting argument and gave 29 again in the chunks ending at 14,208 and 15,104, then submitted it at 16,250. It spent roughly 4,000 output tokens checking an answer it already had, with all earlier calculations still available. It finished this replay correctly. The older 8K attempt had been interrupted with no answer at 32,104 observed tokens. On #11 neither replay showed the long restart pattern and both answers were wrong. The original 8K one-pass attempt had eventually solved #11. These two sampled questions do not establish an accuracy gain from the larger context or an extra pass.

**Randy’s speed.** On #9 its prior 8K run generated 116.8 tokens/s with all 16.9 GiB of expert weights on GPU. At full context its native log reported 70.0 tokens/s, 13.5 GiB of expert weights on GPU, 3.4 GiB in system RAM and 61.8% of expert lookups hitting the GPU cache. Both runs used single-token decoding with speculative decoding disabled. Randy’s separate production Basalt configurations use peer mode, int8 KV and resident experts. The measured replay used the benchmark’s split engine. The replay did not reach 140 tokens/s. The residency and placement changes prevent attributing the entire speed or output difference to context length alone.

The deterministic one-pass control matched the local stock output exactly. Stock control token IDs also matched between rigs with a maximum log-probability difference of 0.000054 nats. Peak VRAM in GPU order was 14,205 / 11,223 MiB on Randy and 14,096 / 14,112 MiB on tenspeed. The scoreboard measures arrival of output chunks, while the table uses Basalt’s native decode timer. The score time includes prompt reading and grading. [Machine-readable replay measurements](quick20-full-context-aime.json)

## Why three two-pass math answers ended early

With thinking off, one pass solved 9 of 16 math problems and two passes solved 6. Three two-pass answers finished in less than one quarter of the corresponding one-pass time. Each pair received identical system and user messages. Each answer fit in its first context window, submitted a number and emitted its own end token. Times include prompt reading and grading. Token counts include the end token.

| AIME question | Key | One pass on Randy | Two passes on Tenspeed |
|---|---:|---|---|
| I #14, pentagon | 681 | **681**, 4,071 tokens in 81.1 s | 445, 733 tokens in 19.7 s |
| I #15, grid | 83 | 126, 8,038 tokens in 146.1 s | 0, 1,204 tokens in 32.3 s |
| II #13, sets | 107 | 12, 17,954 tokens in 303.3 s | 273, 821 tokens in 21.6 s |

On I #14, the two-pass answer wrote the diagonal as the sum of two forward side vectors, then subtracted their dot product when squaring the sum. It subsequently asserted a perimeter without deriving it. On I #15, it ruled out every partition using a parity claim. Five adjacent 2-by-10 strips already give a counterexample. An independent enumeration of rectangular borders counted exactly 83 partitions. The enumeration covers the first remaining cell with each possible disjoint border and counts complete covers using five borders.

On II #13, the two-pass answer claimed that the set {1, 2} has cousins {0} and {3}. Each proposed cousin has the wrong size. The answer then asserted 273 without constructing a set or proving minimality. One pass also got this problem wrong after writing over 20 times as many tokens.

The two-pass runtime feeds the previous middle-layer output through layers 12–27 again before selecting **each** output token. There is one answer and one opportunity per token to continue or stop. Turning thinking on additionally opens the model’s private reasoning span. With thinking off the model can still show calculations in its answer. In this run the extra layer pass changed scores in both directions. It lost four math questions that one pass solved and gained AIME II #11. The repeated one- and two-pass answers to I #9 and I #11 matched their earlier full-context replays word for word at the same seed.

### Interrupted C/Python attempt

On the two-pass C/Python task, the model generated 75,076 tokens in four calls. The operator stopped the fourth call after 72,226 tokens. By then a 1,120-character passage had repeated verbatim 180 consecutive times. The partial output, mini-SWE-agent history and hardware settings each have a recorded SHA-256. The original operator verdict was **unfinished**. Under the subsequent instruction to score confirmed cycles as failures, the board records **Repeated output**. The attempt remains eligible for three passes.


### Repetition failures and the longer-history experiment

The driver examines streamed output every 128 tokens, within each model call. It stops Basalt when the ending contains at least eight consecutive identical copies covering at least 4,096 characters. It checks repeating passages up to 4,096 characters long. The evidence records the exact period and trigger position. The driver drains the stopped request, preserves its token usage and gives the attempt a failing score. A terminal command from the interrupted answer is never executed. Answers with changing text can continue through a full context refill.

Replaying the rule on 39 naturally graded one- and two-pass attempts triggered zero stops. It caught the two-pass C/Python cycle at 7,424 tokens of its fourth call (10,274 across the task). It also caught the three-pass AIME I #7 cycle at 9,344 tokens. The actual operator stops occurred later. These two answers failed under the same rule.

Using the pack tokenizer, the repeated units were 375 tokens on C/Python and 302 tokens on AIME I #7. Basalt’s registered 64-token penalty history covers only part of either passage. The pinned source forwards the sampler and its token history to the last layer stage, where it selects a token using the seed and current position. A separate test on Tenspeed changes the penalty history to 512 tokens. It keeps the full context, questions, prompts, seed, all penalty strengths and other sampling settings.

To reproduce the longer lookback, use `--penalty-last-n 512` with a fresh output directory. The driver passes it to each worker, checks the returned value against the requested value, and displays it on the board. The original board uses 64 throughout.

On three-pass AIME I #7, the 512-token run ended naturally after 14,927 tokens in 370.8 seconds and submitted 381. It listed the eight correct counts and misadded them. Their sum is 396. The native logs confirmed identical expert-cache placement on both runs. This comparison establishes that the longer lookback changed this trajectory enough for it to finish. It still received a failing math score.

On the two-pass C/Python task, the 512-token run started a different cycle in its **first** model call. It repeated a three-character string literal fragment at least 1,366 times consecutively. The guard sent a stop at token 3,840. The engine returned one more token while it processed the stop. The harness recorded 3,841 tokens, 81.9 seconds and a failing grade. It executed no command. The original 64-token run repeated a long passage in its fourth call. Both C/Python runs used the same expert-cache placement on Tenspeed.

The earlier C/Python attempt produced 1,247, 599, 1,004 and 72,226 tokens in successive calls. The first answer supplied five fenced commands and the harness requested one. The next two attempts ran different files and received actual C compiler errors. The 72,226-token cycle occurred inside one response to the second compiler error, before any further tool feedback. In the 512-token replay, the final six complete 128-token chunks each contained 192 characters of alternating plus signs and quote pairs. Re-encoding the suffix with the pack vocabulary gave 256 occurrences of each of two tokens in the final 512. The same failure mode can start before the first shell command.

The native sampler applies the presence penalty once whenever a token occurs anywhere in the lookback. The repetition multiplier also applies once. The frequency penalty, which scales with the number of occurrences, defaults to zero in both presets. A larger window changes which tokens receive a penalty. It gives a token that already appeared 100 times the same adjustment as one that appeared once. These two matched replays yielded one natural finish and zero correct answers. The scoreboard can display the replays alongside the original grades with `--history-replay PATH`. [Verified replay measurements](quick20-repetition-replay.json) · [Pinned Basalt sampler](https://github.com/jesdga95/basalt/blob/a8c99e072946458da9744423202cb2d3795cefa9/src/kernels/cuda/sampler.cu#L63-L70)

A separate C/Python prevention test uses `--penalty-last-n 512 --frequency-penalty 0.1` on Tenspeed. It holds the registered seed and the six non-thinking settings fixed. Each occurrence of a candidate token in the lookback now subtracts another 0.1 from its score before the next draw. The worker reports the setting at startup and the driver checks it before accepting answers. An earlier occurrence of a necessary brace or quote also counts, so the original task grader and the repetition detector both run on the new answer. Add one `--sampling-replay PATH` per replay to the viewer.

### A long copied derivation on three passes

On AIME I #14, three passes copied a previous part of their own answer after an intervening calculation. At output token 32,384, the last 8,192 characters exactly matched a passage 16,632 characters earlier in the same response. By the operator stop at token 33,997 the consecutive match between those locations had grown to 11,700 characters. Basalt reported one 169-token prompt and one decode. The attempt received **Fail · Repeated output** after 845.4 seconds. The saved stream contains no end token.

The guard now also detects a second exact copy of 8,192 characters anywhere within the previous 131,072 characters of the same model call. The two copies must be disjoint. This catches long passages with different text between them. Replaying this rule on all 39 naturally finished attempts in the first two arms, the naturally finished three-pass I #11 and all three one-pass thinking trials produced zero new failures. The 216,216-token thinking-on grid answer finished naturally and kept its original wrong-answer grade. The board checks saved grades when upgrading its rule, and each repetition receipt records the rule that produced it.

### What made the C/Python loop persist

Tenspeed regenerated the first 1,664 output tokens of the 512-token-lookback C/Python failure with seed 818. Each 128-token block decoded to the exact text in the original recording. At output positions 1,536 and 1,537, the previous 512 tokens consisted of two alternating tokens, each appearing 256 times. We gave Basalt the same recorded prefix at each position and sampled the next token with seeds 818, 819, 820 and 821. Each pair of draws used identical input, hardware, context, weights and six original sampling settings.

| Output tokens already written | Next draws continuing the cycle at frequency penalty 0 | Next draws continuing the cycle at frequency penalty 0.1 |
|---:|---:|---:|
| 1,536 | 4/4 | 0/4 |
| 1,537 | 4/4 | 0/4 |

The original presence and repetition settings apply the same adjustment to a token whether it has appeared once or 256 times. At those two positions the additional frequency penalty lowered the score of each overused token by 25.6 before sampling. All eight paired draws changed away from the cycle. This isolates a way out of this particular repeated sequence. [Hardware measurements and recording fingerprints](quick20-frequency-probe.json)

Starting again from the original C/Python prompt with seed 818, the added penalty let the model finish all six replies naturally. It emitted 519, 484, 473, 685, 575 and 622 tokens. Each reply ended with an end token. Five commands were executed. The original Terminal-Bench grader rejected the final file because the C compiler could not build it. Total elapsed time was 237.2 seconds, including 2.35 seconds for grading. The 3,358 output tokens included 3,352 regular tokens and six control tokens. GPU peaks were 14,096 and 14,112 MiB, matching the earlier two-pass replay. The board records this as **Fail · C compilation failed**, alongside the earlier **Fail · Repeated output**. Both replays are supplementary and leave the original board totals intact.

### Three-pass prevention check

The resumed full board automatically stopped the three-pass grid problem (AIME I #15) at 8,705 output tokens in 220.7 seconds. The last 4,140 characters at token 8,704 contained 18 identical 230-character passages. The engine emitted one more token while processing the stop and then accepted the next question. With the pack vocabulary the same passage repeated every 76 tokens, longer than the registered 64-token lookback.

Three AIME questions already had recorded three-pass repetition failures when this follow-up was scheduled. They are I #7, I #14 and I #15. The follow-up uses Tenspeed, three untrained passes, the original questions, seed 818, full context and six non-thinking settings. It adds the same 512-token lookback and 0.1 frequency penalty used in the C/Python replay. For I #7 an existing 512-token control isolates the added frequency penalty. For I #14 and I #15 the paired originals used 64 tokens and zero frequency penalty, so the comparison measures the combined change. The follow-up runs after the main board, thinking-on comparison and stock crossover. Each question gets a separate correctness grade and records whether it ended naturally or triggered the repetition rule.

## Completed full-context bare-loop board

One pass solved 10/20 and two passes solved 6/20. On the 15 questions missed by either, one pass solved 5, two passes solved 1 and three passes solved 1.

| Arm | Questions solved | Solved on the same 15 | Repetition failures | Peak VRAM, GPU 0 / 1 (MiB) |
|---|---:|---:|---:|---:|
| One pass | 10/20 | 5/15 | 0 | 14269 / 11231 |
| Two passes | 6/20 | 1/15 | 1 | 14096 / 14112 |
| Three passes | 1/15 | 1/15 | 6 | 15436 / 15438 |

The third pass gained 1 previously missed by two passes (II#9) and lost 1 solved by two passes (II#11).

These results use the untrained loop, the non-thinking preset, seed 818 and the original 64-token penalty history. The five joint successes were skipped on three passes. Each published row contains elapsed time, output and input token counts, and a fingerprint of its graded trajectory. The supplementary sampling replays have separate scores. [Per-question results](quick20-full-board-results.json)

## Thinking-on comparison and same-machine stock check

With thinking on, one pass solved 2/3 and two passes solved 2/3 across the three questions selected for their unusually short two-pass answers.

| Question | Passes | Grade | Submitted number | Time (s) | Thinking | Regular | Control |
|---|---:|---|---:|---:|---:|---:|---:|
| I#14 | 1 | Pass | 681 | 59.0 | 2,358 | 806 | 2 |
| I#15 | 1 | Fail | 103 | 3442.1 | 215,363 | 851 | 2 |
| II#13 | 1 | Pass | 107 | 508.7 | 30,660 | 918 | 2 |
| I#14 | 2 | Pass | 681 | 1150.3 | 52,129 | 907 | 2 |
| I#15 | 2 | Fail | 520 | 9391.6 | 304,885 | 563 | 2 |
| II#13 | 2 | Pass | 107 | 1442.3 | 64,996 | 889 | 2 |

Both arms received the original questions, the registered thinking preset and seed 818. The thinking preset also changes temperature, top-p and presence penalty. These three selected math questions cover a narrower population than the 20-question board.

The separate one-pass, thinking-off pentagon crossover produced different answer text on the two machines. Tenspeed used 861 output tokens in 10.9 seconds and failed. Each rig kept its full physical context. [Per-question thinking and crossover measurements](quick20-thinking-comparison.json)

## Results on the three previously repeating math questions

With a 512-token lookback and a 0.1 frequency penalty, 3 of the three math answers ended naturally, 0 triggered the repetition rule and 0 passed the official answer check.

| Three-pass question | Grade | Answer | Elapsed (s) | Output tokens |
|---|---|---:|---:|---:|
| I#7 | Fail · wrong or missing answer | 66 | 71.9 | 2,714 |
| I#14 | Fail · wrong or missing answer | 50 | 21.8 | 698 |
| I#15 | Fail · wrong or missing answer | 34 | 12.7 | 186 |

The 64-token originals each failed for repeated output. In an intermediate 512-token replay with zero frequency penalty, I #7 finished and submitted the wrong answer. These questions were selected for previous failures. [Verified replay measurements](quick20-math-frequency.json)

## Unbound comparison on Tenspeed

This pilot compares the registered stock pack with NoKeep's Qwen4-35B-A3B-Unbound v1.0 NVFP4 pack at revision `b6990afffb826ad1cc33e9e0b6e983fba32cd4be`. Each runs once with one pass and once with two passes, with both 16 GB 5060 Ti GPUs on Tenspeed. The two-pass run uses the raw second middle-layer output. The existing Phase 5 training experiment retains its original base and locked holdout. [Unbound pack](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/tree/b6990afffb826ad1cc33e9e0b6e983fba32cd4be)

The three public tasks are AIME I #9, AIME I #11 and Terminal-Bench `polyglot-c-py`. All four configurations use Mini-SWE-agent, seed 818, the non-thinking preset, a repetition penalty of 1.01, Tenspeed's 262,144-token context and a 900-second problem deadline. Repeated output and timeouts count as failures. The comparison records time and tokens for each answer. With three selected problems and one seed, it tests the failures we saw and offers limited evidence about general coding ability.

The published Unbound file is 45,937,527,606 bytes with SHA-256 `5e73223ca785544e23d383227cee62162a3a1af907f0151b707f5ca4a13b0ade`. Its header and tensor metadata identify v6 NVFP4 experts, an `hc8` section and a Q8_0 output head. On Randy's CPU all 3,145,728 BF16 weights of layer 0 expert 0 matched the pinned Basalt C decoder exactly. Tenspeed checks both GPUs against the reference decoder before running the questions. Trainer qualification is deferred while training is paused.

### Completed Tenspeed pilot

| Pack | Middle-layer passes | AIME I #9 | AIME I #11 | C/Python | Total |
| --- | ---: | --- | --- | --- | ---: |
| Stock | 1 | Pass | Pass | Fail | 2/3 |
| Stock | 2 | Pass | Fail | Fail | 1/3 |
| Unbound | 1 | Fail | Fail | Fail | 0/3 |
| Unbound | 2 | Fail | Fail | Fail | 0/3 |

Training was paused by the operator before the Unbound optimizer check. These grades measure inference. Both GPUs decoded every tested weight of the first and last experts exactly. Tenspeed restored its usual inference service after the pilot. The stock run overlapped part of the candidate download, so wall times are approximate for model-speed comparisons. [Per-answer tokens, times, outcomes and GPU memory](unbound-tenspeed-pilot.json)

# Phase 4: Nightly RSI Loop (SFT Warm-Up -> RLVR/GRPO) & Automated Gating

## 1. Two-Stage Training Strategy
Strata-Trainer V.1 demonstrated that pure SFT on a frozen base causes `T=2` loop adapters to **tie** matched 1-pass adapters. To unlock genuine latent reasoning gains (like `Looped-Qwen3.8-Flash-Next`'s +8% LiveCodeBench jump and -34% token reduction):

### Stage 1: One-Time SFT Warm-Up (`--mode sft`)
- Run once after Phase 3 parity passes.
- Trains the loop entry/exit gates on 2M–5M tokens of clean reasoning/coding traces with `K3` CE + Anchor KL (`beta = 0.05`).
- Goal: Stabilize pass-2 hidden-state norms so `T=2` matches or slightly beats `T=1` before RLVR begins.

### Stage 2: Nightly RLVR / GRPO Loop (`--mode rlvr`)
- Runs every night via `systemd` on `overlay_latest.safetensors`.
- **Rollout Generation:** For each curated verifiable task from the day, generate $G = 4$ (or $8$) rollouts at `T=2` using Basalt (fast NVFP4 inference).
- **Deterministic Scoring:** Score each rollout with its automated verifier (pytest/cargo test exit code, JSON schema validator, linter/compiler check) + optional length efficiency bonus (rewarding correct answers that use fewer reasoning tokens).
- **GRPO Update:** Compute group-normalized advantages $A_i = (r_i - 	ext{mean}(r)) / (	ext{std}(r) + \epsilon)$ and update **only** the loop overlay via `K3`'s tiled GRPO + Anchor KL loss (`beta = 0.02–0.05`).

## 2. Trajectory Logging & Curation (`scripts/curate.py`)
Every daytime session logs JSONL records to `/var/lib/basalt-rsi/logs/YYYY-MM-DD.jsonl`:
```json
{
  "task_id": "uuid",
  "prompt": "...",
  "response": "...",
  "verifier_type": "pytest|cargo|json_schema|user_correction|none",
  "verifier_cmd": "pytest tests/test_foo.py",
  "passed": false,
  "user_correction": null
}
```
Curation rules:
1. **RLVR Pool:** Tasks with a deterministic `verifier_type` that *failed* or took multiple retries during the day (highest learning signal).
2. **SFT Replay Pool:** Verified wins + explicit user corrections, blended with **25% static anchor replay** from `/var/lib/basalt-rsi/replay_anchor.jsonl` to prevent catastrophic forgetting.
3. **Strict Exclusion:** Drop all `verifier_type == "none"` open-ended chatter.

## 3. Three-Layer Automated Acceptance Gate (`scripts/gate.py` + `sidecars/ledger`)
Before promoting `candidate_overlay.safetensors` to `active_overlay.safetensors`:
1. **Canary Suite:** Fast deterministic probes (strict tool-call JSON schemas, needle-in-a-haystack, Qwen4 edge cases). Must pass **100%** of hard format checks.
2. **Hidden Holdout:** Rotating suite of past verified coding/tool tasks excluded from training. Candidate at `T=2` must **match or beat** yesterday's `T=2` overlay AND strictly beat stock `T=1`.
3. **Ledger Verdict:** Run `sidecars/ledger` under matched-control rules. Promote only if net score improvement exceeds observed noise floor; otherwise archive candidate, keep yesterday's symlink, and log rejection reason.

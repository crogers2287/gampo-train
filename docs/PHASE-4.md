# Phase 4 nightly curation and acceptance

Run from the repository root with the same Python environment used by the trainer, including PyYAML, safetensors and jsonschema.

```sh
cargo build --locked --release --manifest-path sidecars/ledger/Cargo.toml
python3 scripts/rsi_orchestrator.py --dry-run
```

The rehearsal creates a new temporary tree. It runs real curation, the syscall-filtered Python verifier, schema checks, the compiled ledger, archive writes and atomic symlink replacement. It substitutes scripted answers, small safetensors files and recorded service transitions for GPU generation, training and systemd. Each transition writes a comparison, gate verdict and night receipt. No fixture answers enter the live gate.

On December 6 the first case promoted SHA `71027194306d90dc212377acf7b720748901fdc400a3d940a594d07d5fc14b83`. The next case failed two paired canary trials. The ledger retained the same active file and archived the rejected candidate with SHA `33e75335522a007d43d63ef4795fb1ed9ac15f5e60855884fa87c2e24aa265aa`. Each day's replay contained three verified examples and one static example. An injected service-readiness failure after promotion also restored the prior link before a second restart.

For a live run the configured active symlink must already point to an initial trained overlay. Configure the binary, profile, pack, datasets, service name and inference readiness URL for the host. The unit's Python interpreter needs the training dependencies. A process lock serializes nights. Curation reads yesterday's JSONL, skips open-ended chatter, excludes locked prompts and task IDs, and groups failed/retried tasks. Only verified wins and explicit corrections contribute daily SFT targets. Nonempty daily replay mixes in 25% static examples when available. A failure-only day uses static replay. Repository tasks use a trusted task catalog and a separate registry with allowed checkout, revision, editable paths and test arguments. The judge runs the registered test inside a network-isolated bubblewrap namespace. The trainer never executes a command supplied by a daily log.

The same tasks, decoding settings and seeds go to stock, current and candidate. The ledger rejects incomplete pairs. Promotion requires every candidate canary to pass, a positive gain over stock and a gain over the current overlay above twice the largest observed pass-rate range across seeds for those two arms. Each arm reports mean Pass@1 across single completions and average emitted tokens for solved completions. The night retains the previous overlay on a gate rejection or infrastructure failure. The service unit has an independent final restart. The scheduler remains uninstalled on both GPU hosts.

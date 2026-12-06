# ledger

Reads training-run logs (`log.jsonl`, one JSON event per line: `start` with `args` and `trainable`, `eval` with `at`,
`nll`, `top1`, `items`, `final`, `resume`, `done`). It compares runs under matched-control rules.

```
cargo build --release
ledger runs   [ROOT...]                  # one row per run (default root: ./runs)
ledger report [ROOT...]                  # + seed spread per replicate group + every valid comparison
ledger compare A B [--root R] [--at N]   # one comparison with every check spelled out
options: --tie 0.003  --param-tol 0.05
```

**Rules:**
- **One axis.** Runs may differ in one of these only:
  - design (arm, site kind, ranks; LR may change with it),
  - LR alone,
  - one recipe field (KD weight, data, experts, budget, ...).

  Anything else is CONFOUNDED. Unknown new fields count as recipe fields, so a new trainer flag is strict by default.
- **Same tokens per optimizer step** (`pack_len × accum`). The split may differ; it is noted.
- **Trainable parameters** within 5% for design comparisons.
- **Same eval items** at the compared mark. By default that is the largest mark every run has.
- **Replicates.** Runs with identical settings except seeds form a replicate group, and their spread is the noise
  estimate.
  - Differences within 2× spread are TIE.
  - Differences under `--tie` need 2 seeds per side.
- **LR notes.** Same LR across different designs is flagged: on 2026-12-06 an untuned control faked a 0.014 loop win.

//! ledger: read training-run logs (`log.jsonl`) and compare runs under matched-control rules.
//!
//!   ledger runs    [ROOT...]                 one row per run
//!   ledger report  [ROOT...]                 runs, seed spread per replicate group, every valid comparison
//!   ledger compare A B [--root R]... [--at N] one comparison, with every check spelled out
//!   options: --tie 0.003 (difference that needs a second seed), --param-tol 0.05
//!
//! Rules (lessons of 2026-12-06):
//!  * A comparison is valid if the runs differ on one axis only: the design (arm, site kind, ranks; LR may
//!    differ with it), or a single recipe field (KD weight, data, experts, budget ...). Anything else is CONFOUNDED.
//!  * Tokens per optimizer step (pack_len x accum) must match; the split itself may differ (noted).
//!  * Trainable parameters within --param-tol for design comparisons.
//!  * The same eval items at the compared mark.
//!  * Differences are judged against the seed spread observed between replicate runs, and anything under --tie
//!    needs two seeds per side before it counts.
//!  * Same LR across different designs is noted: a control with an untuned LR made the loop look 0.014 better.

mod model;
mod coding;

use model::*;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = Cfg::default();
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        let a = argv[i].as_str();
        let val = |i: usize| argv.get(i + 1).cloned().unwrap_or_default();
        match a {
            "--tie" => { cfg.tie = val(i).parse().unwrap_or(cfg.tie); i += 1; }
            "--param-tol" => { cfg.param_tol = val(i).parse().unwrap_or(cfg.param_tol); i += 1; }
            "--at" => { cfg.at = val(i).parse().ok(); i += 1; }
            "--root" => { roots.push(PathBuf::from(val(i))); i += 1; }
            "-h" | "--help" => { print_help(); return ExitCode::SUCCESS; }
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }
    let Some(cmd) = pos.first().cloned() else { print_help(); return ExitCode::from(2); };
    let rest: Vec<String> = pos[1..].to_vec();
    match cmd.as_str() {
        "coding" if rest.len() == 1 => match coding::report(&rest[0]) {
            Ok(value) => { println!("{}", value); ExitCode::SUCCESS }
            Err(error) => { eprintln!("invalid coding comparison: {error}"); ExitCode::from(2) }
        },
        "runs" | "report" => {
            let roots: Vec<PathBuf> = if rest.is_empty() { vec![PathBuf::from("runs")] } else { rest.iter().map(PathBuf::from).collect() };
            let runs = load_roots(&roots);
            if runs.is_empty() { eprintln!("no log.jsonl found under {:?}", roots); return ExitCode::from(1); }
            print!("{}", runs_table(&runs));
            if cmd == "report" { print!("{}", report(&runs, &cfg)); }
            ExitCode::SUCCESS
        }
        "compare" => {
            if rest.len() != 2 { eprintln!("compare needs two run names"); return ExitCode::from(2); }
            if roots.is_empty() { roots.push(PathBuf::from("runs")); }
            let runs = load_roots(&roots);
            let (Some(a), Some(b)) = (find(&runs, &rest[0]), find(&runs, &rest[1])) else {
                eprintln!("run not found (names are paths under the root, suffix match)"); return ExitCode::from(1);
            };
            let groups = replicate_groups(&runs);
            let c = compare_groups(&[a], &[b], &groups, &cfg);
            print!("{}", c.render(&a.name, &b.name));
            ExitCode::SUCCESS
        }
        _ => { print_help(); ExitCode::from(2) }
    }
}

fn find<'a>(runs: &'a [Run], name: &str) -> Option<&'a Run> {
    let name = name.replace('\\', "/").trim_end_matches('/').to_string();
    let hits: Vec<&Run> = runs.iter().filter(|r| r.name == name || r.name.ends_with(&format!("/{name}"))).collect();
    if hits.len() > 1 { eprintln!("'{name}' is ambiguous: {:?}", hits.iter().map(|r| &r.name).collect::<Vec<_>>()); return None; }
    hits.first().copied()
}

fn print_help() {
    println!("ledger runs [ROOT...] | ledger report [ROOT...] | ledger compare A B [--root R] [--at TOKENS]");
    println!("options: --tie 0.003  --param-tol 0.05");
}

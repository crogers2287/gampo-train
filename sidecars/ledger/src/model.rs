use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

pub struct Cfg {
    pub tie: f64,
    pub param_tol: f64,
    pub at: Option<f64>,
}
impl Default for Cfg {
    fn default() -> Self { Cfg { tie: 0.003, param_tol: 0.05, at: None } }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Eval { pub at: f64, pub nll: f64, pub top1: f64, pub items: u64 }

#[derive(Clone, Debug, Default)]
pub struct Run {
    pub name: String,
    pub args: BTreeMap<String, Value>,
    pub trainable: Option<u64>,
    pub evals: Vec<Eval>,
    pub finals: BTreeMap<String, Eval>,
    pub done: bool,
    pub resumes: usize,
    pub bad_lines: usize,
    pub last_tok: f64,
    pub last_time: String,
}

// ---------- field classes ----------

const DESIGN: &[&str] = &["arm", "site_kind", "rank", "ctl_rank", "router_rank"];
const TUNING: &[&str] = &["lr", "down_lr_mult", "q_lr_mult"];
const SEEDS: &[&str] = &["init_seed", "data_seed"];
const LAYOUT: &[&str] = &["pack_len", "accum"];
const IGNORE: &[&str] = &["out", "max_steps", "ckpt_every", "eval_at", "eval_per_group"];
/// Implementation choices that must not change the math (fused kernels): noted, never an experiment axis.
const IMPL: &[&str] = &["moe_kernel", "loss_kernel", "deterministic"];

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum Class { Design, Tuning, Seed, Layout, Ignore, Impl, Recipe }

pub fn class_of(k: &str) -> Class {
    if DESIGN.contains(&k) { Class::Design }
    else if TUNING.contains(&k) { Class::Tuning }
    else if SEEDS.contains(&k) { Class::Seed }
    else if LAYOUT.contains(&k) { Class::Layout }
    else if IGNORE.contains(&k) { Class::Ignore }
    else if IMPL.contains(&k) { Class::Impl }
    else { Class::Recipe } // budget, warm, kd_w, ce_w, caches, experts, and any new field: strict by default
}

/// Trainer defaults (train.py), so old logs without a field compare equal to new ones.
fn defaults() -> BTreeMap<String, Value> {
    let d = json!({
        "rank": 64, "ctl_rank": 128, "router_rank": 0, "site_kind": "lowrank", "budget": 2e6, "lr": 2e-4,
        "down_lr_mult": 4.0, "q_lr_mult": 1.0, "warm": 0.05, "kd_w": 1.0, "ce_w": 1.0, "pack_len": 4096,
        "experts": null, "caches": "train.pt", "accum": 2, "init_seed": 1, "data_seed": 1
    });
    d.as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

pub fn normalize(raw: &serde_json::Map<String, Value>) -> BTreeMap<String, Value> {
    let mut a = defaults();
    for (k, v) in raw { a.insert(k.clone(), canon(v)); }
    if a.get("arm").and_then(|v| v.as_str()) == Some("loop") {
        a.remove("site_kind"); // only meaningful for the 1-pass arm
    }
    a
}

/// Numbers compare by value (2e6 == 2000000.0), everything else as is.
fn canon(v: &Value) -> Value {
    match v.as_f64() { Some(x) => json!(x), None => v.clone() }
}

fn show(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "-".into(),
        Some(Value::String(s)) => s.rsplit(['/', '\\']).next().unwrap_or(s).to_string(),
        Some(x) => match x.as_f64() {
            Some(f) if f.abs() >= 1e5 => format!("{}M", f / 1e6),
            Some(f) if f != 0.0 && f.abs() < 1e-2 => format!("{f:e}"),
            Some(f) if f.fract() == 0.0 => format!("{}", f as i64),
            _ => x.to_string(),
        },
    }
}

// ---------- loading ----------

pub fn load_roots(roots: &[PathBuf]) -> Vec<Run> {
    let mut out = Vec::new();
    for root in roots {
        let mut files = Vec::new();
        walk(root, &mut files);
        files.sort();
        for f in files {
            let dir = f.parent().unwrap_or(root);
            let rel = dir.strip_prefix(root).unwrap_or(dir);
            let mut name = rel.to_string_lossy().replace('\\', "/");
            if name.is_empty() { name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(); }
            if let Some(r) = load_run(&f, name) { out.push(r); }
        }
    }
    out
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            let n = e.file_name();
            if n == "target" || n == ".git" { continue; }
            walk(&p, files);
        } else if e.file_name() == "log.jsonl" {
            files.push(p);
        }
    }
}

pub fn load_run(path: &Path, name: String) -> Option<Run> {
    let text = fs::read_to_string(path).ok()?;
    Some(parse_run(&text, name))
}

pub fn parse_run(text: &str, name: String) -> Run {
    let mut r = Run { name, ..Default::default() };
    let mut have_start = false;
    for line in text.lines() {
        if line.trim().is_empty() { continue; }
        let Ok(v) = serde_json::from_str::<Value>(line) else { r.bad_lines += 1; continue };
        let ev = v.get("event").and_then(|e| e.as_str());
        match ev {
            Some("start") if !have_start => {
                if let Some(a) = v.get("args").and_then(|a| a.as_object()) { r.args = normalize(a); }
                r.trainable = v.get("trainable").and_then(|t| t.as_u64());
                have_start = true;
            }
            Some("eval") => {
                if let Some(e) = eval_of(&v) {
                    r.evals.retain(|x| x.at != e.at);
                    r.evals.push(e);
                }
            }
            Some("final") => {
                if let Some(o) = v.as_object() {
                    for (k, x) in o {
                        if let Some(e) = eval_of(x) { r.finals.insert(k.clone(), e); }
                    }
                }
            }
            Some("done") => r.done = true,
            Some("resume") => r.resumes += 1,
            _ => {}
        }
        if let Some(t) = v.get("tok").and_then(|t| t.as_f64()) { r.last_tok = r.last_tok.max(t); }
        if let Some(t) = v.get("time").and_then(|t| t.as_str()) { r.last_time = t.to_string(); }
    }
    r.evals.sort_by(|a, b| a.at.total_cmp(&b.at));
    r
}

fn eval_of(v: &Value) -> Option<Eval> {
    Some(Eval {
        at: v.get("at").and_then(|x| x.as_f64()).unwrap_or(f64::NAN),
        nll: v.get("nll")?.as_f64()?,
        top1: v.get("top1").and_then(|x| x.as_f64()).unwrap_or(f64::NAN),
        items: v.get("items").and_then(|x| x.as_u64()).unwrap_or(0),
    })
}

impl Run {
    pub fn eval_at(&self, at: f64) -> Option<&Eval> { self.evals.iter().find(|e| e.at == at) }
    pub fn tokens_per_step(&self) -> f64 {
        let g = |k: &str| self.args.get(k).and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
        g("pack_len") * g("accum")
    }
    /// Everything that must match for two runs to be replicates (seeds and the pack split excluded).
    pub fn replicate_key(&self) -> String {
        let mut k: BTreeMap<&str, String> = BTreeMap::new();
        for (f, v) in &self.args {
            match class_of(f) { Class::Seed | Class::Ignore | Class::Layout | Class::Impl => {}, _ => { k.insert(f, v.to_string()); } }
        }
        k.insert("tokens_per_step", format!("{}", self.tokens_per_step()));
        format!("{k:?}")
    }
    fn status(&self) -> String {
        let mut s = if self.done { "done".to_string() } else { format!("RUNNING/STOPPED @{:.2}M ({})", self.last_tok / 1e6, self.last_time) };
        if self.resumes > 0 { let _ = write!(s, ", resumed x{}", self.resumes); }
        if self.bad_lines > 0 { let _ = write!(s, ", {} bad lines", self.bad_lines); }
        s
    }
}

// ---------- groups and noise ----------

#[allow(dead_code)]
pub struct Group<'a> { pub key: String, pub runs: Vec<&'a Run> }

pub fn replicate_groups(runs: &[Run]) -> Vec<Group<'_>> {
    let mut m: BTreeMap<String, Vec<&Run>> = BTreeMap::new();
    for r in runs.iter().filter(|r| !r.args.is_empty()) { m.entry(r.replicate_key()).or_default().push(r); }
    m.into_iter().map(|(key, runs)| Group { key, runs }).collect()
}

/// Largest spread (max - min NLL) between replicate runs at this mark; None if no group has two runs there.
pub fn seed_spread(groups: &[Group], at: f64) -> Option<f64> {
    groups.iter().filter_map(|g| {
        let v: Vec<f64> = g.runs.iter().filter_map(|r| r.eval_at(at)).map(|e| e.nll).collect();
        (v.len() >= 2).then(|| v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min))
    }).reduce(f64::max)
}

// ---------- comparison ----------

#[derive(Debug, PartialEq)]
pub enum Axis { Design, Tuning, Recipe(String), Same, Confounded }

pub struct Comparison {
    pub axis: Axis,
    pub fails: Vec<String>,
    pub notes: Vec<String>,
    pub diffs: Vec<String>,
    pub at: Option<f64>,
    pub a: Option<(f64, usize)>, // mean NLL, seeds
    pub b: Option<(f64, usize)>,
    pub spread: Option<f64>,
    pub verdict: String,
}

pub fn compare_groups(a: &[&Run], b: &[&Run], groups: &[Group], cfg: &Cfg) -> Comparison {
    let (ra, rb) = (a[0], b[0]);
    let mut fails = Vec::new();
    let mut notes = Vec::new();
    let mut diffs = Vec::new();
    let keys: BTreeSet<&String> = ra.args.keys().chain(rb.args.keys()).collect();
    let (mut design, mut tuning, mut recipe) = (vec![], vec![], vec![]);
    for k in keys {
        let (va, vb) = (ra.args.get(k), rb.args.get(k));
        if va == vb { continue; }
        let line = format!("{k}: {} vs {}", show(va), show(vb));
        match class_of(k) {
            Class::Design => { design.push(k.clone()); diffs.push(line); }
            Class::Tuning => { tuning.push(k.clone()); diffs.push(line); }
            Class::Recipe => { recipe.push(k.clone()); diffs.push(line); }
            Class::Seed => { if a.len() == 1 && b.len() == 1 { notes.push(format!("different seeds ({line}): a single pair mixes seed noise into the difference")); } }
            Class::Impl => notes.push(format!("implementation differs ({line}): must not change results; this comparison is a parity check")),
            Class::Layout | Class::Ignore => {}
        }
    }
    if ra.tokens_per_step() != rb.tokens_per_step() {
        fails.push(format!("tokens per optimizer step differ: {} vs {}", ra.tokens_per_step(), rb.tokens_per_step()));
    } else if ra.args.get("pack_len") != rb.args.get("pack_len") {
        notes.push(format!("pack split differs ({}x{} vs {}x{}), same tokens per step",
            show(ra.args.get("pack_len")), show(ra.args.get("accum")), show(rb.args.get("pack_len")), show(rb.args.get("accum"))));
    }
    let axis = match (design.is_empty(), tuning.is_empty(), recipe.len()) {
        (true, true, 0) => Axis::Same,
        (true, true, 1) => Axis::Recipe(recipe[0].clone()),
        (true, false, 0) => Axis::Tuning,
        (false, _, 0) => Axis::Design,
        _ => Axis::Confounded,
    };
    if axis == Axis::Confounded {
        fails.push(format!("CONFOUNDED: differs on more than one axis (design/LR: {:?}, recipe: {:?})",
            design.iter().chain(&tuning).collect::<Vec<_>>(), recipe));
    }
    if axis == Axis::Design {
        if let (Some(pa), Some(pb)) = (ra.trainable, rb.trainable) {
            let rel = (pa as f64 - pb as f64).abs() / (pa.max(pb) as f64);
            let msg = format!("trainable params {:.2}M vs {:.2}M ({:+.1}%)", pa as f64 / 1e6, pb as f64 / 1e6, 100.0 * (pb as f64 - pa as f64) / pa as f64);
            if rel > cfg.param_tol { fails.push(format!("{msg}: over the {:.0}% tolerance", cfg.param_tol * 100.0)); } else { notes.push(msg); }
        } else { notes.push("trainable params not logged for one side".into()); }
        if tuning.is_empty() {
            notes.push("same LR for different designs: was the LR checked for each? (an untuned control faked a 0.014 loop win)".into());
        } else {
            notes.push(format!("LR settings differ ({tuning:?}): fine only if each was tuned"));
        }
    }
    if matches!(&axis, Axis::Recipe(f) if f == "budget") {
        notes.push("budgets differ: LR schedules differ, so intermediate marks are not comparable; read the final marks".into());
    }
    for r in a.iter().chain(b) {
        if !r.done { notes.push(format!("{} is not finished ({})", r.name, r.status())); }
        if r.resumes > 0 { notes.push(format!("{} was resumed x{} (exact resume)", r.name, r.resumes)); }
    }

    // mark: requested, else the largest mark that every run has
    let common: Option<f64> = {
        let sets: Vec<BTreeSet<u64>> = a.iter().chain(b).map(|r| r.evals.iter().map(|e| e.at as u64).collect()).collect();
        sets.iter().skip(1).fold(sets[0].clone(), |acc, s| acc.intersection(s).cloned().collect()).into_iter().max().map(|x| x as f64)
    };
    let at = cfg.at.or(common);
    let mean = |rs: &[&Run], at: f64| -> Option<(f64, usize, BTreeSet<u64>)> {
        let e: Vec<&Eval> = rs.iter().filter_map(|r| r.eval_at(at)).collect();
        (e.len() == rs.len()).then(|| (e.iter().map(|x| x.nll).sum::<f64>() / e.len() as f64, e.len(), e.iter().map(|x| x.items).collect()))
    };
    let (ma, mb) = match at { Some(t) => (mean(a, t), mean(b, t)), None => (None, None) };
    if let (Some((_, _, ia)), Some((_, _, ib))) = (&ma, &mb) {
        let items: BTreeSet<u64> = ia.union(ib).cloned().collect();
        if items.len() > 1 { fails.push(format!("eval item counts differ at this mark: {items:?}")); }
    }
    let spread = at.and_then(|t| seed_spread(groups, t));
    let verdict = match (&ma, &mb) {
        _ if axis == Axis::Same && fails.is_empty() => "replicates (same settings): see seed spread".into(),
        _ if !fails.is_empty() => "NOT A VALID COMPARISON".into(),
        (Some((na, sa, _)), Some((nb, sb, _))) => verdict(*na, *nb, (*sa).min(*sb), spread, cfg.tie),
        _ => "no common eval mark".into(),
    };
    Comparison { axis, fails, notes, diffs, at, a: ma.map(|m| (m.0, m.1)), b: mb.map(|m| (m.0, m.1)), spread, verdict }
}

/// Lower NLL is better. `seeds` = the smaller replicate count of the two sides.
pub fn verdict(na: f64, nb: f64, seeds: usize, spread: Option<f64>, tie: f64) -> String {
    let d = nb - na;
    let who = if d > 0.0 { "A" } else { "B" };
    let noise = spread.unwrap_or(0.0);
    if d.abs() <= 2.0 * noise {
        return format!("TIE: |diff| {:.4} <= 2 x seed spread {:.4}", d.abs(), noise);
    }
    if d.abs() < tie {
        return if seeds >= 2 {
            format!("SMALL: {who} better by {:.4} (above 2 x spread, under the {tie} bar)", d.abs())
        } else {
            format!("UNCLEAR: {who} better by {:.4} on one seed, under the {tie} bar: run seed 2", d.abs())
        };
    }
    if seeds >= 2 { format!("{who} better by {:.4} ({seeds} seeds per side)", d.abs()) }
    else { format!("{who} better by {:.4} (one seed: confirm)", d.abs()) }
}

impl Comparison {
    pub fn render(&self, a: &str, b: &str) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "## A = {a}\n## B = {b}\n");
        let _ = writeln!(s, "axis: {:?}", self.axis);
        for d in &self.diffs { let _ = writeln!(s, "  differs  {d}"); }
        for f in &self.fails { let _ = writeln!(s, "  FAIL     {f}"); }
        for n in &self.notes { let _ = writeln!(s, "  note     {n}"); }
        if let Some(t) = self.at { let _ = writeln!(s, "mark: {:.2}M tokens", t / 1e6); }
        if let (Some(x), Some(y)) = (self.a, self.b) {
            let _ = writeln!(s, "NLL: A {:.4} ({} seed) | B {:.4} ({} seed) | B - A {:+.4}", x.0, x.1, y.0, y.1, y.0 - x.0);
        }
        match self.spread { Some(sp) => { let _ = writeln!(s, "seed spread at this mark (largest replicate group): {sp:.4}"); } None => { let _ = writeln!(s, "seed spread at this mark: unknown (no replicates)"); } }
        let _ = writeln!(s, "VERDICT: {}\n", self.verdict);
        s
    }
}

// ---------- tables ----------

pub fn runs_table(runs: &[Run]) -> String {
    let mut s = String::from("| run | arm | params | budget | data | experts | kd | lr | seeds | NLL by mark | final full / zero msg | status |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for r in runs {
        let g = |k: &str| show(r.args.get(k));
        let arm = match r.args.get("site_kind") { Some(_) => format!("{} {}", g("arm"), g("site_kind")), None => g("arm") };
        let marks: Vec<String> = r.evals.iter().map(|e| format!("{}:{:.4}", short_tok(e.at), e.nll)).collect();
        let fin = match (r.finals.get("full"), r.finals.get("zero_msg")) {
            (Some(f), Some(z)) => format!("{:.4} / {:.4}", f.nll, z.nll),
            (Some(f), None) => format!("{:.4}", f.nll),
            _ => "-".into(),
        };
        let p = r.trainable.map(|p| format!("{:.2}M", p as f64 / 1e6)).unwrap_or("-".into());
        let _ = writeln!(s, "| {} | {} | {} | {} | {} | {} | {} | {} | {}/{} | {} | {} | {} |",
            r.name, arm, p, g("budget"), g("caches"), g("experts"), g("kd_w"), g("lr"), g("init_seed"), g("data_seed"),
            marks.join(" "), fin, r.status());
    }
    s
}

fn short_tok(t: f64) -> String { if t == 0.0 { "0".into() } else if t >= 1e6 { format!("{}M", t / 1e6) } else { format!("{}k", t / 1e3) } }

pub fn report(runs: &[Run], cfg: &Cfg) -> String {
    let groups = replicate_groups(runs);
    let mut s = String::from("\n## Replicate groups (same settings, different seeds)\n\n");
    let mut any = false;
    for g in groups.iter().filter(|g| g.runs.len() >= 2) {
        any = true;
        let marks: BTreeSet<u64> = g.runs.iter().flat_map(|r| r.evals.iter().map(|e| e.at as u64)).collect();
        let spreads: Vec<String> = marks.iter().filter_map(|&m| {
            let v: Vec<f64> = g.runs.iter().filter_map(|r| r.eval_at(m as f64)).map(|e| e.nll).collect();
            (v.len() >= 2).then(|| format!("{}: {:.4}", short_tok(m as f64), v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)))
        }).collect();
        let _ = writeln!(s, "- {}: spread {}", g.runs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>().join(", "), spreads.join(", "));
    }
    if !any { s.push_str("- none: no seed spread known, so every small difference is unclear\n"); }
    s.push_str("\n## Valid comparisons (one axis; replicate groups pooled)\n\n| A | B | axis | mark | A NLL (n) | B NLL (n) | B - A | verdict | notes |\n|---|---|---|---|---|---|---|---|---|\n");
    let mut skipped = 0;
    for i in 0..groups.len() {
        for j in i + 1..groups.len() {
            let c = compare_groups(&groups[i].runs, &groups[j].runs, &groups, cfg);
            if !c.fails.is_empty() || c.axis == Axis::Same { skipped += 1; continue; }
            let name = |g: &Group| g.runs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>().join(" + ");
            let axis = match &c.axis { Axis::Recipe(f) => f.clone(), a => format!("{a:?}").to_lowercase() };
            let (Some(x), Some(y)) = (c.a, c.b) else { continue };
            let notes: Vec<&str> = c.notes.iter().map(|n| n.as_str()).filter(|n| !n.starts_with("trainable")).collect();
            let _ = writeln!(s, "| {} | {} | {} | {} | {:.4} ({}) | {:.4} ({}) | {:+.4} | {} | {} |",
                name(&groups[i]), name(&groups[j]), axis, c.at.map(short_tok).unwrap_or("-".into()), x.0, x.1, y.0, y.1, y.0 - x.0, c.verdict, notes.join("; "));
        }
    }
    let _ = writeln!(s, "\n{skipped} group pairs skipped as confounded or invalid (use `ledger compare A B` to see why).");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(name: &str, args: Value, trainable: u64, evals: &[(f64, f64)]) -> Run {
        let mut text = format!("{}\n", json!({"event": "start", "args": args, "trainable": trainable}));
        for (at, nll) in evals { text += &format!("{}\n", json!({"event": "eval", "at": at, "nll": nll, "top1": 0.87, "items": 600})); }
        text += "{\"event\": \"done\"}\n";
        parse_run(&text, name.into())
    }

    #[test]
    fn defaults_make_old_and_new_logs_equal() {
        let a = run("a", json!({"arm": "onepass", "budget": 2000000.0}), 1, &[]);
        let b = run("b", json!({"arm": "onepass", "budget": 2e6, "site_kind": "lowrank", "caches": "train.pt"}), 1, &[]);
        assert_eq!(a.replicate_key(), b.replicate_key());
    }

    #[test]
    fn pack_split_is_not_a_replicate_difference() {
        let a = run("a", json!({"arm": "loop", "pack_len": 4096, "accum": 2}), 1, &[]);
        let b = run("b", json!({"arm": "loop", "pack_len": 2048, "accum": 4, "init_seed": 2, "data_seed": 2}), 1, &[]);
        assert_eq!(a.replicate_key(), b.replicate_key());
    }

    #[test]
    fn design_plus_recipe_is_confounded() {
        let a = run("a", json!({"arm": "loop"}), 100, &[(2e6, 0.38)]);
        let b = run("b", json!({"arm": "onepass", "site_kind": "gate", "kd_w": 0.0}), 100, &[(2e6, 0.38)]);
        let runs = vec![a.clone(), b.clone()];
        let c = compare_groups(&[&a], &[&b], &replicate_groups(&runs), &Cfg::default());
        assert_eq!(c.axis, Axis::Confounded);
        assert_eq!(c.verdict, "NOT A VALID COMPARISON");
    }

    #[test]
    fn param_mismatch_fails() {
        let a = run("a", json!({"arm": "loop"}), 100, &[(2e6, 0.38)]);
        let b = run("b", json!({"arm": "onepass", "site_kind": "gate"}), 150, &[(2e6, 0.37)]);
        let runs = vec![a.clone(), b.clone()];
        let c = compare_groups(&[&a], &[&b], &replicate_groups(&runs), &Cfg::default());
        assert!(c.fails.iter().any(|f| f.contains("tolerance")));
    }

    #[test]
    fn verdicts() {
        assert!(verdict(0.3805, 0.3811, 2, Some(0.0006), 0.003).starts_with("TIE"));
        assert!(verdict(0.3805, 0.3820, 1, Some(0.0006), 0.003).starts_with("UNCLEAR"));
        assert!(verdict(0.3805, 0.3820, 2, Some(0.0006), 0.003).starts_with("SMALL"));
        assert!(verdict(0.3805, 0.3942, 1, Some(0.0006), 0.003).starts_with("A better"));
        assert!(verdict(0.3942, 0.3805, 2, None, 0.003).starts_with("B better"));
    }

    #[test]
    fn truncated_line_is_counted_not_fatal() {
        let r = parse_run("{\"event\": \"start\", \"args\": {\"arm\": \"loop\"}}\n{\"event\": \"ev", "x".into());
        assert_eq!(r.bad_lines, 1);
        assert_eq!(r.args.get("arm").and_then(|v| v.as_str()), Some("loop"));
    }
}

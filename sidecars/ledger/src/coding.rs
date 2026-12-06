//! Paired verifier scores. Keep pass rates separate from the language-model NLL report.
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;

type Key = (String, String, u64);
type Rows = BTreeMap<Key, (bool, u64)>;

fn array<'a>(value: &'a Value, field: &str) -> Result<&'a Vec<Value>, String> {
    value[field]
        .as_array()
        .ok_or_else(|| format!("missing array {field}"))
}
fn string<'a>(value: &'a Value, field: &str) -> Result<&'a str, String> {
    value[field]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("missing {field}"))
}
fn hash(value: &Value, field: &str) -> Result<String, String> {
    let h = string(value, field)?;
    if h.len() != 64 || !h.bytes().all(|x| x.is_ascii_hexdigit()) {
        return Err(format!("invalid digest {field}"));
    }
    Ok(h.to_string())
}
fn number(value: &Value, field: &str) -> Result<u64, String> {
    value[field]
        .as_u64()
        .ok_or_else(|| format!("invalid unsigned count {field}"))
}

fn metrics(rows: &Rows) -> Value {
    let mut successes = 0;
    let mut solved_tokens = 0u128;
    let mut all_tokens = 0u128;
    let mut trials = 0;
    let mut canaries = 0;
    let mut canary_pass = 0;
    let mut seeds: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for ((suite, _, seed), &(passed, emitted)) in rows {
        if suite == "canary" {
            canaries += 1;
            canary_pass += u64::from(passed);
        } else {
            trials += 1;
            successes += u64::from(passed);
            all_tokens += u128::from(emitted);
            if passed {
                solved_tokens += u128::from(emitted);
            }
            let pair = seeds.entry(*seed).or_default();
            pair.0 += u64::from(passed);
            pair.1 += 1;
        }
    }
    let rates: Vec<f64> = seeds.values().map(|(a, b)| *a as f64 / *b as f64).collect();
    let spread =
        rates.iter().copied().fold(0.0, f64::max) - rates.iter().copied().fold(1.0, f64::min);
    json!({"pass_at_1":successes as f64 / trials as f64, "solved_trials":successes, "holdout_trials":trials,
        "tokens_per_solved":if successes>0 {Some(solved_tokens as f64 / successes as f64)} else {None},
        "tokens_spent_per_solve":if successes>0 {Some(all_tokens as f64 / successes as f64)} else {None},
        "canary_pass_rate":canary_pass as f64 / canaries as f64, "canary_trials":canaries,
        "seed_pass_rates":rates, "seed_spread":spread})
}

fn paired_lengths(control: &Rows, candidate: &Rows) -> Value {
    let mut shared_solves = 0u64;
    let mut difference = 0i128;
    for (key, &(passed, control_tokens)) in control {
        let (candidate_passed, candidate_tokens) = candidate[key];
        if key.0 == "holdout" && passed && candidate_passed {
            shared_solves += 1;
            difference += i128::from(candidate_tokens) - i128::from(control_tokens);
        }
    }
    json!({
        "shared_solved_trials": shared_solves,
        "mean_extra_tokens_on_shared_solves": (shared_solves > 0).then(|| difference as f64 / shared_solves as f64),
        "candidate_longer_on_shared_solves": (shared_solves > 0).then_some(difference > 0),
    })
}

pub fn evaluate(input: &Value) -> Result<Value, String> {
    let mode = string(input, "mode")?;
    let roles = match mode {
        "nightly" => ["stock", "current", "candidate"],
        "three_arm" => ["stock", "matched", "looped"],
        _ => return Err("unknown coding comparison".into()),
    };
    let base = hash(input, "base_sha256")?;
    let max_tokens = number(&input["decoding"], "max_new_tokens")?;
    let temperature = input["decoding"]["temperature"]
        .as_f64()
        .ok_or("invalid temperature")?;
    if max_tokens == 0 || !(0.0..=2.0).contains(&temperature) {
        return Err("invalid decoding protocol".into());
    }
    if input["arms"].as_object().map(|a| a.len()) != Some(roles.len()) {
        return Err("expected exactly three arms".into());
    }
    let mut seeds = BTreeSet::new();
    for seed in array(input, "seeds")? {
        if !seeds.insert(seed.as_u64().ok_or("invalid seed")?) {
            return Err("duplicate seed".into());
        }
    }
    if seeds.len() < 2 {
        return Err("at least two paired decoding seeds required to measure noise".into());
    }
    let mut tasks = BTreeMap::new();
    let mut required = BTreeSet::new();
    let mut identities = BTreeSet::new();
    for task in array(input, "tasks")? {
        let id = string(task, "task_id")?.to_owned();
        let suite = string(task, "suite")?.to_owned();
        if !matches!(suite.as_str(), "holdout" | "canary") || !identities.insert(id.clone()) {
            return Err("invalid suite or repeated task".into());
        }
        tasks.insert(id.clone(), hash(task, "task_sha256")?);
        for seed in &seeds {
            required.insert((suite.clone(), id.clone(), *seed));
        }
    }
    if !["holdout", "canary"]
        .iter()
        .all(|s| required.iter().any(|k| k.0 == *s))
    {
        return Err("empty holdout or canary suite".into());
    }
    let mut maps: BTreeMap<&str, Rows> = BTreeMap::new();
    let mut output = json!({});
    for (idx, role) in roles.iter().enumerate() {
        let arm = &input["arms"][role];
        if hash(arm, "base_sha256")? != base
            || input["decoding"].as_object().is_none()
            || arm["decoding"] != input["decoding"]
        {
            return Err(format!("unmatched base or decoding for {role}"));
        }
        let passes = if idx == 0 || (mode == "three_arm" && idx == 1) {
            1
        } else {
            2
        };
        if number(arm, "passes")? != passes {
            return Err(format!("wrong pass count for {role}"));
        }
        if idx == 0 {
            if !arm["overlay_sha256"].is_null() {
                return Err("stock has an overlay".into());
            }
        } else {
            hash(arm, "overlay_sha256")?;
        }
        let mut rows = Rows::new();
        for row in array(arm, "results")? {
            let id = string(row, "task_id")?.to_owned();
            let digest = hash(row, "task_sha256")?;
            if tasks.get(&id) != Some(&digest) {
                return Err(format!("changed task {id}"));
            }
            let key = (string(row, "suite")?.to_owned(), id, number(row, "seed")?);
            let passed = row["passed"].as_bool().ok_or("invalid verdict")?;
            let tokens = number(row, "tokens")?;
            if tokens == 0 || tokens > max_tokens || rows.insert(key, (passed, tokens)).is_some() {
                return Err("empty or repeated trial".into());
            }
        }
        if rows.keys().ne(required.iter()) {
            return Err(format!("incomplete paired trials for {role}"));
        }
        output[*role] = metrics(&rows);
        maps.insert(role, rows);
    }
    if mode == "three_arm" {
        let a = &input["arms"]["matched"]["training"];
        let b = &input["arms"]["looped"]["training"];
        if a != b
            || number(a, "trainable_params")? == 0
            || number(a, "sft_tokens")? == 0
            || number(a, "policy_tokens")? == 0
        {
            return Err("unmatched training budgets, recipes or parameters".into());
        }
        hash(a, "train_split_sha256")?;
    }
    let candidate = roles[2];
    let control = roles[1];
    let rate = |r: &str| output[r]["pass_at_1"].as_f64().unwrap();
    let spread = |r: &str| output[r]["seed_spread"].as_f64().unwrap();
    let delta = rate(candidate) - rate(control);
    let vs_stock = rate(candidate) - rate("stock");
    let noise = 2.0 * spread(control).max(spread(candidate));
    let canary_regressions = maps[control]
        .iter()
        .filter(|(k, v)| k.0 == "canary" && v.0 && !maps[candidate][*k].0)
        .count();
    let all_canaries = output[candidate]["canary_pass_rate"] == json!(1.0);
    let mut reasons = Vec::new();
    if !all_canaries || canary_regressions > 0 {
        reasons.push("canary failure");
    }
    if vs_stock <= 0.0 {
        reasons.push("no gain over stock");
    }
    if delta <= noise {
        reasons.push("gain over matched control does not exceed twice observed seed spread");
    }
    let verdict = match (mode, reasons.is_empty()) {
        ("nightly", true) => "promote",
        ("nightly", false) => "retain",
        (_, true) => "improvement",
        (_, false) => "improvement_not_demonstrated",
    };
    Ok(
        json!({"mode":mode,"verdict":verdict,"reasons":reasons,"metrics":output,
        "delta_vs_stock":vs_stock,"delta_vs_control":delta,"noise_floor":noise,
        "canary_regressions":canary_regressions,
        "length_vs_control":paired_lengths(&maps[control], &maps[candidate])}),
    )
}

pub fn report(path: &str) -> Result<Value, String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    let input = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    evaluate(&input)
}

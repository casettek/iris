//! The local three-path regression gate: the pipeline through Raster and natively,
//! checked against native generation position by position. Every worker owns its
//! runtime state.
mod challenge;
pub mod compare;
mod consensus;
mod relay;
mod source;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use inference_manifest::{file_sha256, ModelManifest};
use procedure_definition::{read_json, write_json, InferenceResult};
use procedure_native::{NativeInferenceConfig, NativeInferenceExecutor};
use procedure_pipeline::pipeline_runner::NativeStageBackend;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use blockchain_host::claim::{build_posted_claim, prepare_claim_run, ClaimBuildOptions};
use compare::{
    check_inventory, compare, final_record, read_boundaries, teacher_forced_names, with_result,
    Boundary, RangedShape,
};

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    prompt: String,
    raw_prompt: bool,
    tokens: u32,
    input_token_ids: Vec<u32>,
}

pub fn run(skip_challenges: bool, bundle: &str) -> Result<()> {
    ensure!(
        !cfg!(debug_assertions),
        "the parity gate requires a release build; run `just test-parity`"
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .canonicalize()?;
    let run_dir = root.join("target/parity").join(format!(
        "{}-{}",
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
        std::process::id()
    ));
    fs::create_dir_all(&run_dir)?;
    println!("Three-path parity artifacts: {}", run_dir.display());
    // Claims and challenges post to a stand-in layer of the gate's own, which
    // every command it starts inherits.
    if std::env::var_os("IWEBS_DA_DIR").is_none() {
        std::env::set_var("IWEBS_DA_DIR", run_dir.join("stub-celestia"));
    }
    let started = Instant::now();
    let mut report = json!({"version": 1, "mode": "host_no_auth", "passed": false, "cases": []});
    report["challenge_scenario"] = json!(if skip_challenges { "skipped" } else { "run" });
    report["bundle"] = json!(bundle);
    let result = run_suite(&root, &run_dir, &mut report, skip_challenges, bundle);
    report["elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
    report["passed"] = json!(result.is_ok());
    if let Err(error) = &result {
        report["error"] = json!(format!("{error:#}"));
    }
    report["outcomes"] = outcomes(&report);
    write_json(&run_dir.join("report.json"), &report)?;
    result
        .with_context(|| format!("parity failed; artifacts and report: {}", run_dir.display()))?;
    println!(
        "PASS: 3 cases, 3 independent paths, exact parity ({:.2}s total).",
        started.elapsed().as_secs_f64()
    );
    for line in outcome_lines(&report["outcomes"]) {
        println!("  {line}");
    }
    Ok(())
}

/// The Raster program that runs a pipeline stage, from the stage's name and the
/// layer program of the model's family.
fn stage_program<'a>(stage: &str, layer_program: &'a str) -> &'a str {
    [
        ("prompt_bind_", "prompt-bind"),
        ("prompt_check_", "prompt-check"),
        ("embed_", "input-embedding"),
        ("aux_", "prefill-prepare-aux"),
        ("range_", layer_program),
        ("check_", "sequence-check"),
        ("result", "claim-result"),
    ]
    .iter()
    .find(|(prefix, _)| stage.starts_with(prefix))
    .map_or("unknown", |(_, program)| program)
}

/// What a run covered, by what each part of the gate is there to show. One
/// `PASS` says nothing about which stage programs a falsified claim was
/// replayed through, and on this model most stages are too short to replay.
fn outcomes(report: &Value) -> Value {
    let cases = report["cases"].as_array().cloned().unwrap_or_default();
    let sum = |field: &str| -> u64 {
        cases
            .iter()
            .filter_map(|case| case["comparison"][field].as_u64())
            .sum()
    };
    let listed = |field: &str| -> usize {
        cases
            .iter()
            .filter_map(|case| case["comparison"][field].as_array())
            .map(Vec::len)
            .sum()
    };
    let layer_program = report["layer_program"]
        .as_str()
        .unwrap_or(inference_manifest::ModelFamily::GemmaDense.layer_program());
    let mut replayed = BTreeMap::<&str, u64>::new();
    let mut found_only = BTreeMap::<&str, u64>::new();
    let mut rejected = 0u64;
    for entry in cases
        .iter()
        .filter_map(|case| case["comparison"]["challenges"].as_array())
        .flatten()
    {
        if let Some(stage) = entry["stage"].as_str() {
            let by_program = if entry["replayed"] == json!(true) {
                &mut replayed
            } else {
                &mut found_only
            };
            *by_program
                .entry(stage_program(stage, layer_program))
                .or_default() += 1;
        } else if entry["rejected"] == json!(true) {
            rejected += 1;
        }
    }
    let caught = if report["challenge_scenario"] == json!("run") {
        json!({
            "found_at_expected_stage":
                replayed.values().sum::<u64>() + found_only.values().sum::<u64>(),
            "replayed_through_authenticated_raster": replayed,
            "found_but_too_short_to_replay": found_only,
            "consistent_executions_rejected_on_their_record": rejected,
        })
    } else {
        json!("skipped")
    };
    json!({
        "honest_runs_agree": {
            "cases": cases.iter().filter(|case| case["passed"] == json!(true)).count(),
            "checkpoints": sum("checkpoints"),
            "rows_compared": sum("rows_compared"),
            "kv_entries_compared": sum("kv_entries_compared"),
        },
        "faults_are_published": {
            "prompt_cases": listed("prompt_faults"),
            "pipeline_cases": listed("pipeline_faults"),
        },
        "a_source_is_held": {
            "checkpoints": report["source"]["claim"]["checkpoints"],
            // Every case but the untampered one.
            "bad_sources": report["source"]["faults"]
                .as_array()
                .map_or(0, |faults| faults.len().saturating_sub(1)),
        },
        "two_models_agree": {
            "checkpoints": report["consensus"]["checkpoints"],
            "replayed": report["consensus"]["replayed"],
        },
        "an_output_is_relayed": {
            "checkpoints": report["relay"]["checkpoints"],
            "replayed": report["relay"]["replayed"],
        },
        "cheating_is_caught": caught,
    })
}

/// [`outcomes`] as the lines printed under the final `PASS`.
fn outcome_lines(outcomes: &Value) -> Vec<String> {
    let by_program = |value: &Value| -> String {
        let counts: Vec<String> = value
            .as_object()
            .into_iter()
            .flatten()
            .map(|(program, count)| format!("{program} {count}"))
            .collect();
        if counts.is_empty() {
            "none".into()
        } else {
            counts.join(", ")
        }
    };
    let honest = &outcomes["honest_runs_agree"];
    let faults = &outcomes["faults_are_published"];
    let mut lines = vec![
        format!(
            "honest runs agree: {} cases, {} checkpoints the same through Raster and natively, {} rows and {} cache entries the same as the native run",
            honest["cases"], honest["checkpoints"], honest["rows_compared"], honest["kv_entries_compared"]
        ),
        format!(
            "faults are published: {} bad prompts and {} bad pipelines finish through both and record the fault",
            faults["prompt_cases"], faults["pipeline_cases"]
        ),
    ];
    let source = &outcomes["a_source_is_held"];
    if source["checkpoints"].is_u64() {
        lines.push(format!(
            "a source is held: 1 claim with a source, {} checkpoints the same through Raster and natively and its record the same as the native run; {} bad sources finish through both and record the fault",
            source["checkpoints"], source["bad_sources"]
        ));
    }
    let consensus = &outcomes["two_models_agree"];
    if consensus["checkpoints"].is_u64() {
        lines.push(format!(
            "two models agree: 1 consensus claim with this model and the other family's, {} checkpoints the same through Raster and natively and its results the same as the native run; a false checkpoint in the second inference found and replayed ({})",
            consensus["checkpoints"],
            consensus["replayed"].as_str().unwrap_or_default()
        ));
    }
    let relayed = &outcomes["an_output_is_relayed"];
    if relayed["checkpoints"].is_u64() {
        lines.push(format!(
            "an output is relayed: 1 relay claim with this model's output in the other family's prompt, {} checkpoints the same through Raster and natively and its results the same as the native run; a false checkpoint in each inference found and replayed ({})",
            relayed["checkpoints"],
            relayed["replayed"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let caught = &outcomes["cheating_is_caught"];
    if caught.is_object() {
        lines.push(format!(
            "cheating is caught: {} claims found at the expected stage; {} executions that agree but are dishonest rejected on their record",
            caught["found_at_expected_stage"], caught["consistent_executions_rejected_on_their_record"]
        ));
        lines.push(format!(
            "  replayed through authenticated Raster: {}",
            by_program(&caught["replayed_through_authenticated_raster"])
        ));
        lines.push(format!(
            "  found, but the stage is too short to replay here: {}",
            by_program(&caught["found_but_too_short_to_replay"])
        ));
    } else {
        lines.push("cheating is caught: not run (--skip-challenges)".into());
    }
    lines
}

#[cfg(test)]
mod outcome_tests {
    use super::*;

    #[test]
    fn challenges_are_counted_by_the_program_that_runs_the_stage() {
        let report = json!({
            "challenge_scenario": "run",
            "cases": [
                {"passed": true, "comparison": {"checkpoints": 21, "rows_compared": 45, "kv_entries_compared": 40}},
                {"passed": true, "comparison": {
                    "checkpoints": 86, "rows_compared": 369, "kv_entries_compared": 678,
                    "prompt_faults": [{}, {}], "pipeline_faults": [{}],
                    "challenges": [
                        {"case": "a", "stage": "range_p1_l2", "replayed": true},
                        {"case": "b", "stage": "prompt_check_p0", "replayed": true},
                        {"case": "c", "stage": "prompt_bind_p0", "replayed": false},
                        {"case": "d", "stage": "check_c0", "replayed": false},
                        {"case": "e", "stage": "embed_c0", "replayed": false},
                        {"case": "f", "stage": "aux_p0_l0", "replayed": false},
                        {"name": "g", "rejected": true, "matching_checkpoints": 86},
                    ],
                }},
            ],
        });
        let found = outcomes(&report);
        assert_eq!(found["honest_runs_agree"]["checkpoints"], 107);
        assert_eq!(
            found["faults_are_published"],
            json!({"prompt_cases": 2, "pipeline_cases": 1})
        );
        let caught = &found["cheating_is_caught"];
        assert_eq!(caught["found_at_expected_stage"], 6);
        assert_eq!(
            caught["replayed_through_authenticated_raster"],
            json!({"prefill-range": 1, "prompt-check": 1})
        );
        assert_eq!(
            caught["found_but_too_short_to_replay"],
            json!({"input-embedding": 1, "prefill-prepare-aux": 1, "prompt-bind": 1, "sequence-check": 1})
        );
        assert_eq!(caught["consistent_executions_rejected_on_their_record"], 1);
        assert_eq!(outcome_lines(&found).len(), 5);

        let mut skipped = report.clone();
        skipped["challenge_scenario"] = json!("skipped");
        let found = outcomes(&skipped);
        assert_eq!(found["cheating_is_caught"], "skipped");
        assert_eq!(outcome_lines(&found).len(), 3);
    }
}

fn run_suite(
    root: &Path,
    run_dir: &Path,
    report: &mut Value,
    skip_challenges: bool,
    bundle: &str,
) -> Result<()> {
    // Before anything runs: no stage program may read a value its schema does
    // not pin. Raster's own checks do not see one.
    crate::stage_bindings::check_stage_programs(root)?;
    ensure!(
        inference_manifest::ModelFamily::ALL
            .iter()
            .any(|family| family.parity_bundle() == bundle),
        "`{bundle}` is not a family's parity bundle"
    );
    let model_bundle = root.join("model-bundles").join(bundle);
    let checksums: BTreeMap<String, String> = read_json(&model_bundle.join("checksums.json"))?;
    ensure!(
        checksums.keys().cloned().collect::<BTreeSet<_>>()
            == [
                "model.detwgt",
                "config.json",
                "tokenizer.json",
                "cases.json"
            ]
            .map(str::to_string)
            .into_iter()
            .collect(),
        "invalid model bundle checksum inventory"
    );
    for (name, expected) in &checksums {
        ensure!(
            file_sha256(&model_bundle.join(name))? == *expected,
            "model bundle checksum mismatch: {name}"
        );
    }
    report["model_bundle_sha256"] = json!(checksums);
    let exe = std::env::current_exe()?;
    let raster_root = root
        .join("../raster")
        .canonicalize()
        .context("the sibling Raster checkout is required")?;
    let tools_dir = root.join("target/parity-tools");
    let build_started = Instant::now();
    println!("Building release binaries and checking arithmetic vectors...");
    let mut build = command("cargo", root);
    build
        .args([
            "build",
            "--release",
            "--locked",
            "-p",
            "raster-cli",
            "--manifest-path",
        ])
        .arg(raster_root.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(&tools_dir);
    logged(build, &run_dir.join("build-raster.log"))?;
    let raster = tools_dir.join("release/cargo-raster");
    let mut build = command("cargo", root);
    build.args(["build", "--release", "--locked", "--workspace", "--bins"]);
    logged(build, &run_dir.join("build-inference.log"))?;
    let mut vectors = command("cargo", root);
    vectors.args([
        "test",
        "--release",
        "--locked",
        "-p",
        "inference-numerics",
        "--test",
        "golden_vectors",
    ]);
    logged(vectors, &run_dir.join("arithmetic.log"))?;
    report["build_and_arithmetic_seconds"] = json!(build_started.elapsed().as_secs_f64());
    report["executables"] = json!({
        "inference": {"path": exe, "sha256": file_sha256(&exe)?},
        "raster": {"path": raster, "sha256": file_sha256(&raster)?},
        "inference_lock_sha256": file_sha256(&root.join("Cargo.lock"))?,
        "raster_lock_sha256": file_sha256(&raster_root.join("Cargo.lock"))?
    });
    report["build_configuration"] =
        json!({"profile": "release", "incremental": true, "proof_guests": false});

    let import_started = Instant::now();
    let artifact_root = run_dir.join("model-artifacts");
    let mut import = command(&exe, root);
    import
        .args(["model", "import", "--model"])
        .arg(&model_bundle)
        .arg("--artifact-root")
        .arg(&artifact_root)
        .args(["--model-id", bundle, "--no-stage-fixtures"])
        // Small enough that every case's prompt and 8-token outputs split into
        // several ranges.
        .args(["--range-size", "6"]);
    logged(import, &run_dir.join("import.log"))?;
    report["import_seconds"] = json!(import_started.elapsed().as_secs_f64());
    let model_dir = artifact_root.join(bundle);
    let model_path = model_dir.join("manifest.json");
    let model = ModelManifest::load_verified(&model_path)?;
    let family = model.family()?;
    ensure!(
        family.parity_bundle() == bundle,
        "`{bundle}` imported as a {} model",
        family.name()
    );
    report["layer_program"] = json!(family.layer_program());
    validate_model_bundle(&model_bundle, &model_dir, &model)?;
    let cases: Vec<Case> = read_json(&model_bundle.join("cases.json"))?;
    ensure!(
        cases.len() == 3
            && cases
                .iter()
                .map(|c| c.name.as_str())
                .eq(["short", "near-window", "over-window"]),
        "invalid case inventory"
    );
    ensure!(
        cases[0].raw_prompt && cases[0].tokens == 1 && cases[0].input_token_ids.len() < 16,
        "invalid short case"
    );
    // One token short of Gemma's sliding window. A family without one only
    // needs the case to stay shorter than the next.
    let near = cases[1].input_token_ids.len();
    ensure!(
        cases[1].raw_prompt
            && cases[1].tokens == 8
            && if family.has_auxiliary_stages() {
                near == 15
            } else {
                near < 16
            },
        "invalid near-window case"
    );
    ensure!(
        !cases[2].raw_prompt && cases[2].tokens == 8 && cases[2].input_token_ids.len() > 16,
        "invalid over-window case"
    );
    // First, because it is the quickest scenario to fail.
    println!("Running the source scenario...");
    report["source"] =
        source::run_source_scenario(root, run_dir, &exe, &raster, &model_path, &model)
            .context("source scenario")?;
    write_json(&run_dir.join("report.json"), report)?;
    // Their challengers replay a stage through authenticated Raster, as the
    // challenge scenario does.
    if skip_challenges {
        report["relay"] = json!("skipped");
        report["consensus"] = json!("skipped");
    } else {
        println!("Running the relay scenario...");
        report["relay"] =
            relay::run_relay_scenario(root, run_dir, &exe, &raster, &model_path, &model)
                .context("relay scenario")?;
        write_json(&run_dir.join("report.json"), report)?;
        println!("Running the consensus scenario...");
        report["consensus"] =
            consensus::run_consensus_scenario(root, run_dir, &exe, &raster, &model_path, &model)
                .context("consensus scenario")?;
    }
    write_json(&run_dir.join("report.json"), report)?;
    let mut selected = BTreeSet::new();
    let mut logit_vectors = BTreeSet::new();
    for case in cases {
        println!(
            "Running {} ({} input tokens → {} tokens)...",
            case.name,
            case.input_token_ids.len(),
            case.tokens
        );
        let case_dir = run_dir.join(&case.name);
        fs::create_dir(&case_dir)?;
        let mut case_report = json!({"case": case.name, "input_tokens": case.input_token_ids.len(), "generated_tokens": case.tokens, "passed": false});
        let result = run_case(
            root,
            &case_dir,
            &case,
            &model_path,
            &model,
            &exe,
            &raster,
            &mut case_report,
            &mut selected,
            &mut logit_vectors,
            skip_challenges,
        );
        case_report["passed"] = json!(result.is_ok());
        if let Err(error) = &result {
            case_report["error"] = json!(format!("{error:#}"));
        }
        report["cases"].as_array_mut().unwrap().push(case_report);
        write_json(&run_dir.join("report.json"), report)?;
        result.with_context(|| format!("case {}", case.name))?;
    }
    ensure!(
        selected.len() > 1,
        "degenerate model bundle: every selection produced the same token"
    );
    ensure!(
        logit_vectors.len() > 3,
        "degenerate model bundle: logit vectors do not vary across decode steps"
    );
    report["distinct_selected_tokens"] = json!(selected.len());
    report["distinct_logit_vectors"] = json!(logit_vectors.len());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    root: &Path,
    dir: &Path,
    case: &Case,
    model_path: &Path,
    model: &ModelManifest,
    exe: &Path,
    raster: &Path,
    report: &mut Value,
    selected: &mut BTreeSet<u32>,
    logit_vectors: &mut BTreeSet<String>,
    skip_challenges: bool,
) -> Result<()> {
    let started = Instant::now();
    let specification = dir.join(procedure_definition::SPECIFICATION_TOML);
    write_specification(&specification, model_path, case)?;
    write_case(&specification, case)?;
    // Preparation discovers the claimed ids with native decode.
    let prepared = prepare_claim_run(&ClaimBuildOptions {
        base_dir: dir.to_path_buf(),
        case_path: Some(case_beside(&specification)),
        specification_path: specification.clone(),
        current_exe: exe.to_path_buf(),
        native_stage_backend: NativeStageBackend::InProcess,
        claimed_token_ids: None,
        native_output_ids: None,
        claimer: None,
    })?;
    let claimed = prepared.claimed_token_ids.clone();
    let raster_dir = dir.join("raster");
    fs::create_dir(&raster_dir)?;
    let run = raster_pipeline_run(raster, root, &prepared.manifest_path, &raster_dir)?;
    let duration = logged(run, &dir.join("raster.log")).context("pipeline-raster execution")?;
    report["raster_seconds"] = json!(duration);

    for (name, native_run) in [("pipeline-native", false), ("native-run", true)] {
        let mut run = command(exe, root);
        run.args(["parity-worker", "--specification"])
            .arg(&specification)
            .arg("--case")
            .arg(case_beside(&specification))
            .arg("--output")
            .arg(dir.join(name));
        if native_run {
            run.arg("--native-run");
        }
        let duration = logged(run, &dir.join(format!("{name}.log")))
            .with_context(|| format!("{name} execution"))?;
        report[format!("{name}_seconds")] = json!(duration);
    }
    let native_info: Value = read_json(&dir.join("pipeline-native/result.json"))?;
    let native_dir = PathBuf::from(
        native_info["pipeline_dir"]
            .as_str()
            .context("missing native pipeline directory")?,
    );
    let native_run_dir = dir.join("native-run");
    report["procedure-run_seconds"] = json!(run_with_no_blockchain(
        root,
        exe,
        &dir.join("procedure-run"),
        &specification,
        &native_dir,
    )?);

    // Raster and pipeline-native, byte for byte, in the expected order.
    let order = procedure_definition::read_stage_order(&native_dir)?
        .context("native pipeline recorded no stage inventory")?;
    let shape = RangedShape::from_names(&order);
    ensure!(
        shape.layers == model.shape.num_hidden_layers(),
        "the pipeline has {} layers per range, the model has {}",
        shape.layers,
        model.shape.num_hidden_layers()
    );
    let names = teacher_forced_names(shape);
    let raster_outputs =
        read_boundaries(&raster_dir, &names, false).context("pipeline-raster artifacts")?;
    let native =
        read_boundaries(&native_dir, &names, false).context("pipeline-native artifacts")?;
    for name in &names {
        compare(name, &raster_outputs[name], &native[name])
            .context("pipeline-raster ↔ pipeline-native")?;
    }
    // Only Gemma's layers borrow another layer's cache.
    if model.shape.gemma().is_ok() {
        validate_donor_bindings(&raster_dir, &raster_outputs, shape)?;
        validate_donor_bindings(&native_dir, &native, shape)?;
    }

    // Native generation: its own coverage, then the pipeline position by position.
    ensure!(
        claimed.len() == case.tokens as usize,
        "native decode produced {} of {} tokens; the pinned corpus fills its budget",
        claimed.len(),
        case.tokens
    );
    let native_run_names = inference_generation::diagnostics::boundary_names(
        model.shape.num_hidden_layers(),
        case.tokens,
        shape.auxiliary,
    );
    let native_run = read_boundaries(&native_run_dir, &native_run_names, true)
        .context("native-run artifacts")?;
    validate_case(case, model, &native_run).context("native-run coverage")?;
    for token in &claimed {
        selected.insert(*token);
    }
    for step in 0..case.tokens {
        let stage = logits_stage(step);
        logit_vectors.insert(serde_json::to_string(&native_run[&stage].value["logits"])?);
    }
    let mut comparison = compare_teacher_forced(&native_dir, &native_run_dir)?;
    ensure!(
        comparison["prompt_token_ids"] == json!(case.input_token_ids),
        "the prompt ranges' ids differ from the pinned ids"
    );
    ensure!(
        comparison["generated_token_ids"] == json!(claimed),
        "the pipeline's output differs from the claimed ids"
    );
    let checkpoints = procedure_definition::read_checkpoint_hashes(
        &native_dir.join(procedure_definition::CHECKPOINT_HASHES_TXT),
    )?;
    comparison["checkpoints"] = json!(names.len());
    comparison["final_checkpoint_sha256"] = json!(checkpoints.last());

    // The last prompt context is the pipeline's record of what it was given.
    let last = shape
        .prompt_ranges
        .checked_sub(1)
        .context("the pipeline has no prompt ranges")?;
    let context = &native[&format!("prompt_check_p{last}")].value["context"];
    ensure!(
        context["fault"] == json!(0) && context["complete"] == json!(true),
        "an honest prompt recorded a preparation fault: {context}"
    );
    ensure!(
        context["input_text_sha256"]
            == json!(format!("{:x}", Sha256::digest(case.prompt.as_bytes())))
            && context["model_id"] == json!(model.model_id)
            && context["prompt_tokens"] == json!(case.input_token_ids.len()),
        "the prompt context does not identify the run: {context}"
    );
    // The final record is what a contract reads: the context it reports is the
    // one the prompt stages established, and its commitment hashes its own text.
    let last_check = format!("check_c{}", shape.claimed_ranges - 1);
    let record = &with_result(
        final_record(&raster_outputs[&last_check].value)?,
        &raster_outputs["result"].value,
    )?;
    // A run that names no forms has no code, and its forms hash says so.
    ensure!(
        record["result_code"] == json!(0)
            && record["result_forms_sha256"] == json!(procedure_prepare::source::no_forms_id()),
        "a run without forms states a result: {record}"
    );
    // Every check states a record, and only the last range's is a claim's:
    // an earlier one carries a fault, so it cannot be presented as final.
    for earlier in 0..shape.claimed_ranges - 1 {
        let stage = format!("check_c{earlier}");
        ensure!(
            raster_outputs[&stage].value["record"]["model_fault"] != json!(0),
            "{stage} is not the last claimed range and states a clean output record"
        );
    }
    ensure!(
        record["model_fault"] == json!(0),
        "the final record carries a model fault: {record}"
    );
    for (field, source) in [
        ("input_text_sha256", "input_text_sha256"),
        ("model_id", "model_id"),
        ("raw_prompt", "raw_prompt"),
        ("max_new_tokens", "max_new_tokens"),
        ("range_size", "range_size"),
        ("prompt_tokens", "prompt_tokens"),
        ("prompt_complete", "complete"),
        ("prompt_fault", "fault"),
        ("prompt_fault_position", "fault_position"),
    ] {
        ensure!(
            record[field] == context[source],
            "the final record's {field} is {}; the prompt context says {}",
            record[field],
            context[source]
        );
    }
    ensure!(
        record["max_new_tokens"] == json!(case.tokens),
        "the final record does not report the run's token budget"
    );
    let text = record["generated_text"]
        .as_str()
        .context("the final record has no text")?;
    ensure!(
        record["output_text_sha256"] == json!(format!("{:x}", Sha256::digest(text.as_bytes()))),
        "the output commitment is not the hash of the emitted text"
    );
    ensure!(
        record["check_fault"] == json!(0)
            && record["output_fault"] == json!(0)
            && record["model_fault"] == json!(0)
            && record["claim_mismatches"] == json!(0)
            && record["valid"] == json!(true),
        "an honest claim published a fault: {record}"
    );
    // What a contract would check on the native claim, and that each of its
    // checkpoints is the boundary the Raster run of the same pipeline committed:
    // the program id, the input manifest and the output.
    let contract = blockchain_host::claim_check::check_claim(
        blockchain_host::claim_check::ClaimCheckOptions {
            base_dir: dir.to_path_buf(),
            specification_path: specification.clone(),
            submission_path: native_dir.join(blockchain_rules::checks::CLAIM_SUBMISSION_JSON),
            raster_run: Some(raster_dir.clone()),
            pins_path: None,
            registry_path: None,
            da_dir: None,
            submitted_at: None,
        },
    )
    .context("contract checks")?;
    for line in &contract.lines {
        ensure!(
            line.rejection.is_none(),
            "a contract would reject an honest claim at `{}`: {}",
            line.check,
            line.rejection.as_deref().unwrap_or_default()
        );
    }
    ensure!(
        contract.lines.len() == 11,
        "the contract checks did not reach the Raster run"
    );
    comparison["contract_checks"] = json!(contract.lines.len());
    comparison["availability_cases"] = run_availability_cases(
        dir,
        &specification,
        &native_dir.join(blockchain_rules::checks::CLAIM_SUBMISSION_JSON),
    )
    .context("availability cases")?;
    ensure!(
        native_info["result"] == *record,
        "the result artifact is not the pipeline's final record"
    );
    let native_result: Value = read_json(&native_run_dir.join("result.json"))?;
    ensure!(
        native_result == *record,
        "native generation's result is not the pipeline's final record"
    );

    // Only the templated case has a safe first cut to build these from.
    if !case.raw_prompt {
        comparison["prompt_faults"] =
            run_prompt_fault_scenario(root, dir, exe, raster, model_path, model, &prepared)?;
        comparison["pipeline_faults"] = run_pipeline_fault_scenario(
            root, dir, exe, raster, model_path, model, case, &prepared, &claimed,
        )?;
    }
    if !case.raw_prompt && skip_challenges {
        comparison["challenges"] = json!("skipped");
    } else if !case.raw_prompt {
        comparison["challenges"] = challenge::run_challenge_scenario(&challenge::Scenario {
            root,
            dir: dir.join("challenges"),
            exe,
            raster,
            model_path,
            model,
            case,
            prepared: &prepared,
            claimed: &claimed,
        })
        .context("challenge scenario")?;
    }
    println!(
        "  PASS: {} checkpoints, {} native boundaries, {} complete logit vectors, {} rows in {} prompt + {} claimed ranges ({:.2}s)",
        names.len(),
        native_run_names.len(),
        case.tokens,
        comparison["rows_compared"],
        comparison["prompt_ranges"],
        comparison["claimed_ranges"],
        started.elapsed().as_secs_f64()
    );
    report["checkpoints"] = json!(names.len());
    report["native_boundaries"] = json!(native_run_names.len());
    report["logit_vectors_compared"] = json!(case.tokens);
    report["result"] = record.clone();
    report["comparison"] = comparison;
    report["elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
    Ok(())
}

/// A false claim must reach the final record. Runs whole pipelines through Raster
/// and pipeline-native over wrong preparations and wrong claims, and checks that
/// every stage finishes, both agree byte for byte, and the record says which.
#[allow(clippy::too_many_arguments)]
fn run_pipeline_fault_scenario(
    root: &Path,
    case_dir: &Path,
    exe: &Path,
    raster: &Path,
    model_path: &Path,
    model: &ModelManifest,
    case: &Case,
    prepared: &blockchain_host::claim::PreparedPipelineRun,
    claimed: &[u32],
) -> Result<Value> {
    let prompt = &prepared.prepared_run.first()?.prompt;
    let range_size = model.range_size;
    let model_dir = model_path
        .parent()
        .context("model manifest has no parent directory")?;
    let tokenizer: Value = read_json(&model_dir.join(&model.bundle.tokenizer_path))?;
    let ranges = inference_prompt::marked_ranges(
        &prompt.initial_pieces,
        range_size as usize,
        &inference_prompt::prompt_tokenizer(&tokenizer)?,
    )?;
    let canonical: Vec<Vec<u32>> = ranges.iter().map(|range| range.marks.clone()).collect();
    // Every piece's mark, and the first place after the start where a token begins.
    let all: Vec<u32> = canonical.concat();
    let second_token = all
        .iter()
        .skip(1)
        .position(|mark| *mark != 0)
        .map(|index| index + 1)
        .context("the pinned case's prompt is a single token")?;
    let (template_path, segment) = model.verified_raster_template(model_path)?;
    let template =
        procedure_definition::ProcedureKind::verify_single().pipeline_template(&[&segment])?;
    let template_dir = template_path
        .parent()
        .context("manifest template has no parent directory")?;

    let greedy = claimed
        .get(..2)
        .context("the pinned case claims too few tokens")?;
    let not_greedy = [(greedy[0] + 1) % model.shape.vocab_size() as u32, greedy[1]];
    // Just past the tables, and far enough past that its page does not exist.
    let unknown = [model.shape.vocab_size() as u32, u32::MAX];
    let positions = case.input_token_ids.len() as u32;
    // Name, marks, claimed ids, budget, what the record must say, then what to
    // add to the schedule's three counts.
    // Invalid prompt histories suppress downstream rows and retain the fault.
    let cases = [
        (
            "empty-middle-range",
            vec![
                all[..second_token].to_vec(),
                Vec::new(),
                all[second_token..].to_vec(),
            ],
            greedy,
            2,
            true,
            inference_prompt::CHECK_FAULT_NO_CLAIMED_TOKENS,
            positions,
            [0, 0],
        ),
        (
            "empty-last-range",
            vec![all.clone(), Vec::new()],
            greedy,
            2,
            true,
            inference_prompt::CHECK_FAULT_NO_CLAIMED_TOKENS,
            positions,
            [0, 0],
        ),
        (
            "not-greedy",
            canonical.clone(),
            &not_greedy[..],
            2,
            false,
            0,
            0,
            [0, 0],
        ),
        (
            "unknown-ids",
            canonical.clone(),
            &unknown[..],
            2,
            false,
            0,
            0,
            [0, 0],
        ),
        (
            "short-of-budget",
            canonical.clone(),
            greedy,
            8,
            false,
            0,
            0,
            [0, 0],
        ),
        // A run that does not follow its schedule: the schedule names counts the
        // manifest's stages do not run. The last is refused when it is bound, the
        // others by the stages that reach the difference.
        (
            "schedule-extra-prompt-range",
            canonical.clone(),
            greedy,
            2,
            false,
            0,
            0,
            [1, 0],
        ),
        (
            "schedule-extra-claimed-range",
            canonical,
            greedy,
            2,
            false,
            0,
            0,
            [0, 1_i64],
        ),
    ];

    let mut report = Vec::new();
    for (name, marks, ids, budget, prompt_fault, check_fault, check_position, skew) in cases {
        let dir = case_dir.join("pipeline-faults").join(name);
        let files = dir.join("prompt");
        let manifest = dir.join("Raster.toml");
        let mark_files = procedure_prepare::write_marks(&marks, &files)?;
        let claimed_files =
            procedure_prepare::write_claimed_ranges(ids, range_size as usize, &files)?;
        let (slices, text_digest) = inference_prompt::text_for_ranges(
            &prompt.resolved_prompt,
            case.raw_prompt,
            range_size as usize,
            &inference_prompt::prompt_tokenizer(&tokenizer)?,
            marks.len(),
        )?;
        let rendered = blockchain_host::claim::render_ranged_manifest(
            &template,
            template_dir,
            &procedure_prepare::write_text_slices(&slices, &files)?,
            &procedure_prepare::write_run_config(
                &inference_prompt::RunConfig {
                    model_id: model.model_id.clone(),
                    raw_prompt: case.raw_prompt,
                    max_new_tokens: budget,
                    range_size,
                },
                &files,
            )?,
            &procedure_prepare::write_run_schedule(
                (mark_files.len() as i64 + skew[0]) as usize,
                (claimed_files.len() as i64 + skew[1]) as usize,
                &files,
            )?,
            &procedure_prepare::write_text_digest(&text_digest, &files)?,
            None,
            &procedure_prepare::write_result_forms(&[], &files)?,
            &mark_files,
            &claimed_files,
        )?;
        rendered.write(&manifest)?;

        let raster_dir = dir.join("raster");
        fs::create_dir(&raster_dir)?;
        let run = raster_pipeline_run(raster, root, &manifest, &raster_dir)?;
        logged(run, &dir.join("raster.log"))
            .with_context(|| format!("pipeline fault `{name}`: a Raster stage did not finish"))?;
        let pipeline_native_run = procedure_pipeline::CheckpointedInferenceExecutor
            .run(procedure_pipeline::CheckpointedInferenceConfig {
                base_dir: dir.clone(),
                manifest_path: manifest.clone(),
                current_exe: exe.to_path_buf(),
                native_stage_backend: NativeStageBackend::InProcess,
                parity_policy: procedure_pipeline::ParityPolicy::Skip,
            })
            .with_context(|| format!("pipeline fault `{name}`: a native stage did not finish"))?;

        let order = procedure_definition::read_stage_order(&raster_dir)?
            .with_context(|| format!("pipeline fault `{name}`: no stage inventory"))?;
        let raster_outputs = read_boundaries(&raster_dir, &order, false)?;
        let native = read_boundaries(&pipeline_native_run.pipeline_dir, &order, false)?;
        for stage in &order {
            compare(stage, &raster_outputs[stage], &native[stage])
                .with_context(|| format!("pipeline fault `{name}`"))?;
        }

        // The record is the last check's. The result stage after it restates
        // the claim record whatever that record says.
        let (last, result) = match order.as_slice() {
            [.., last, result] if result == "result" => (last, result),
            _ => bail!(
                "pipeline fault `{name}`: the pipeline does not end in a check and the result"
            ),
        };
        let record = &with_result(
            final_record(&raster_outputs[last].value)?,
            &raster_outputs[result].value,
        )?;
        ensure!(
            (record["prompt_fault"] != json!(0)) == prompt_fault,
            "pipeline fault `{name}`: expected a prompt fault: {prompt_fault}; got {record}"
        );
        if skew == [0, 0] {
            ensure!(
                record["check_fault"] == json!(check_fault)
                    && record["check_fault_position"] == json!(check_position),
                "pipeline fault `{name}`: expected check fault {check_fault} at {check_position}; got {record}"
            );
        } else {
            ensure!(
                record["model_fault"] != json!(0),
                "pipeline fault `{name}`: a run that left its schedule kept a clean record: {record}"
            );
        }
        if prompt_fault {
            ensure!(
                record["model_fault"] != json!(0),
                "pipeline fault `{name}` lost its execution fault"
            );
        }
        match name {
            "not-greedy" => ensure!(
                record["claim_mismatches"].as_u64().unwrap_or(0) > 0
                    && record["first_claim_mismatch_position"] == json!(positions),
                "pipeline fault `{name}`: the verdict does not name the changed token: {record}"
            ),
            "unknown-ids" => ensure!(
                record["claim_mismatches"] == json!(2)
                    && record["first_claim_mismatch_position"] == json!(positions),
                "pipeline fault `{name}`: the verdict does not reject both ids: {record}"
            ),
            "short-of-budget" => ensure!(
                record["claim_mismatches"] == json!(0)
                    && record["output_fault"]
                        == json!(inference_prompt::OUTPUT_FAULT_SHORT_WITHOUT_EOS),
                "pipeline fault `{name}`: the output fault is not published: {record}"
            ),
            _ => {}
        }
        let result: InferenceResult = serde_json::from_value(record.clone())?;
        ensure!(
            pipeline_native_run.results.first() == Some(&result),
            "pipeline fault `{name}`: the native result is not the final record"
        );
        report.push(json!({
            "case": name,
            "stages": order.len(),
            "model_fault": record["model_fault"],
            "prompt_fault": record["prompt_fault"],
            "check_fault": record["check_fault"],
            "claim_mismatches": record["claim_mismatches"],
            "output_fault": record["output_fault"],
        }));
    }
    Ok(json!(report))
}

/// A wrong preparation must not stop a prompt stage: an aborting stage has no
/// output to compare or replay. Runs the prompt stages over wrong marks through
/// Raster and pipeline-native, and checks that both finish, agree byte for byte,
/// and record the fault.
fn run_prompt_fault_scenario(
    root: &Path,
    case_dir: &Path,
    exe: &Path,
    raster: &Path,
    model_path: &Path,
    model: &ModelManifest,
    prepared: &blockchain_host::claim::PreparedPipelineRun,
) -> Result<Value> {
    use inference_prompt::{
        FAULT_CUT_BEYOND_TEXT, FAULT_EMPTY_RANGE, FAULT_NONE, FAULT_NOT_THE_MERGE,
        FAULT_TEXT_DIGEST,
    };
    use procedure_prepare::RunFile;
    let pieces = &prepared.prepared_run.first()?.prompt.initial_pieces;
    let tokenizer: Value = read_json(
        &model_path
            .parent()
            .context("model manifest has no parent directory")?
            .join(&model.bundle.tokenizer_path),
    )?;
    // The merge's own marks, range by range.
    let canonical: Vec<Vec<u32>> = inference_prompt::marked_ranges(
        pieces,
        model.range_size as usize,
        &inference_prompt::prompt_tokenizer(&tokenizer)?,
    )?
    .into_iter()
    .map(|range| range.marks)
    .collect();
    let first = canonical[0].clone();
    let with_first = |first: Vec<u32>| {
        let mut ranges = canonical.clone();
        ranges[0] = first;
        ranges
    };
    let second_token = first
        .iter()
        .skip(1)
        .position(|mark| *mark != 0)
        .map(|index| index + 1)
        .context("the pinned case's first range is a single token")?;
    let mut past_the_end = canonical.clone();
    past_the_end
        .last_mut()
        .context("the prompt has no range")?
        .extend([1; 5]);
    let mut empty_range = canonical.clone();
    empty_range.insert(1, Vec::new());
    let mut cases = vec![
        ("past-the-end", past_the_end, FAULT_CUT_BEYOND_TEXT, true),
        ("empty-range", empty_range, FAULT_EMPTY_RANGE, true),
        (
            "left-out",
            vec![first[..second_token].to_vec()],
            FAULT_NONE,
            false,
        ),
    ];
    // A token claimed as two: its pieces are vocabulary entries, and the merge
    // joins them, so the claim is not the merge's result.
    let inside = canonical.iter().enumerate().find_map(|(range, marks)| {
        marks
            .iter()
            .position(|mark| *mark == 0)
            .map(|index| (range, index))
    });
    if let Some((range, index)) = inside {
        let mut split = canonical.clone();
        split[range][index] = 1;
        cases.push(("split-token", split, FAULT_NOT_THE_MERGE, true));
    }
    // Two neighbouring tokens of one segment, claimed as one token and as the
    // ends of two ranges.
    let same_segment = (1..first.len())
        .find(|&index| first[index] != 0 && pieces[index - 1].segment == pieces[index].segment);
    if let Some(boundary) = same_segment {
        let mut joined = first.clone();
        joined[boundary] = 0;
        cases.push((
            "joined-tokens",
            with_first(joined),
            FAULT_NOT_THE_MERGE,
            true,
        ));
        // A range may end between any two tokens, even inside a word.
        let mut ranges = vec![first[..boundary].to_vec(), first[boundary..].to_vec()];
        ranges.extend(canonical[1..].iter().cloned());
        cases.push(("cut-inside-a-segment", ranges, FAULT_NONE, true));
    }

    // The merge's own marks over a text that is not what was claimed, or
    // not all there. A wrong hash is found where the text ends. A length the
    // text never reaches, and a text whose last slice is withheld, never end:
    // the pieces the end would have released are marked and missing.
    cases.push(("claimed-hash", canonical.clone(), FAULT_TEXT_DIGEST, false));
    cases.push((
        "claimed-length",
        canonical.clone(),
        FAULT_CUT_BEYOND_TEXT,
        false,
    ));
    cases.push((
        "text-withheld",
        canonical.clone(),
        FAULT_CUT_BEYOND_TEXT,
        false,
    ));

    let template = run_pipeline_text(&prepared.manifest_path)?;
    let prompt_tokenizer = inference_prompt::prompt_tokenizer(&tokenizer)?;
    let text = &prepared.prepared_run.first()?.prompt.resolved_prompt;
    let raw_prompt = prepared.prepared_run.raw_prompt;
    let mut report = Vec::new();
    for (name, marks, fault, complete) in cases {
        let dir = case_dir.join("prompt-faults").join(name);
        let files: Vec<RunFile> = procedure_prepare::write_marks(&marks, &dir.join("prompt"))?;
        // The same text and the same digest of it, for however many ranges
        // these marks make.
        let (mut slices, mut text_digest) = inference_prompt::text_for_ranges(
            text,
            raw_prompt,
            model.range_size as usize,
            &prompt_tokenizer,
            marks.len(),
        )?;
        let other_digest = match name {
            "claimed-hash" => {
                text_digest.input_text_sha256 = "00".repeat(32);
                true
            }
            "claimed-length" => {
                text_digest.total += 1;
                true
            }
            "text-withheld" => {
                let last = slices
                    .iter()
                    .rposition(|slice| !slice.chunks.is_empty())
                    .filter(|last| *last > 0)
                    .context("the pinned case's text is all in its first range")?;
                slices[last] = Default::default();
                false
            }
            _ => false,
        };
        let texts = procedure_prepare::write_text_slices(&slices, &dir.join("prompt"))?;
        let text_digest = other_digest
            .then(|| procedure_prepare::write_text_digest(&text_digest, &dir.join("prompt")))
            .transpose()?;
        let manifest = dir.join("Raster.toml");
        prompt_only_manifest(&template, &texts, &files, text_digest.as_ref(), None)?
            .write(&manifest)?;

        let raster_dir = dir.join("raster");
        fs::create_dir(&raster_dir)?;
        let run = raster_pipeline_run(raster, root, &manifest, &raster_dir)?;
        logged(run, &dir.join("raster.log"))
            .with_context(|| format!("prompt fault `{name}`: a Raster stage did not finish"))?;
        let native_dir = procedure_pipeline::CheckpointedInferenceExecutor
            .run(procedure_pipeline::CheckpointedInferenceConfig {
                base_dir: dir.clone(),
                manifest_path: manifest.clone(),
                current_exe: exe.to_path_buf(),
                native_stage_backend: NativeStageBackend::InProcess,
                parity_policy: procedure_pipeline::ParityPolicy::Skip,
            })
            .with_context(|| format!("prompt fault `{name}`: a native stage did not finish"))?
            .pipeline_dir;

        let order = procedure_definition::read_stage_order(&raster_dir)?
            .with_context(|| format!("prompt fault `{name}`: no stage inventory"))?;
        let raster_outputs = read_boundaries(&raster_dir, &order, false)?;
        let native = read_boundaries(&native_dir, &order, false)?;
        for stage in &order {
            compare(stage, &raster_outputs[stage], &native[stage])
                .with_context(|| format!("prompt fault `{name}`"))?;
        }
        let last = format!("prompt_check_p{}", marks.len() - 1);
        let context = &raster_outputs[&last].value["context"];
        ensure!(
            context["fault"] == json!(fault) && context["complete"] == json!(complete),
            "prompt fault `{name}`: expected fault {fault}, complete {complete}; got {context}"
        );
        report.push(json!({"case": name, "stages": order.len(), "context": context}));
    }
    report.push(run_long_text_case(
        root,
        case_dir,
        exe,
        raster,
        &template,
        raw_prompt,
        &prompt_tokenizer,
    )?);
    Ok(json!(report))
}

/// The most a prompt-stage tile writes per chunk of text: one single-byte atom
/// per byte. Raster limits that and native does not, so only running it through
/// Raster shows that the chunk size fits.
fn run_long_text_case(
    root: &Path,
    case_dir: &Path,
    exe: &Path,
    raster: &Path,
    template: &str,
    raw_prompt: bool,
    tokenizer: &inference_prompt::PromptTokenizer,
) -> Result<Value> {
    let dir = case_dir.join("prompt-faults/long-text");
    let files = dir.join("prompt");
    let text = "ab ".repeat(1024);
    // All of it in one range, with what is true of it claimed.
    let (slices, text_digest) =
        inference_prompt::text_for_ranges(&text, raw_prompt, usize::MAX, tokenizer, 1)?;
    let texts = procedure_prepare::write_text_slices(&slices, &files)?;
    let text_digest = procedure_prepare::write_text_digest(&text_digest, &files)?;
    let manifest = dir.join("Raster.toml");
    prompt_only_manifest(template, &texts, &[], Some(&text_digest), None)?.write(&manifest)?;

    let raster_dir = dir.join("raster");
    fs::create_dir(&raster_dir)?;
    let run = raster_pipeline_run(raster, root, &manifest, &raster_dir)?;
    logged(run, &dir.join("raster.log")).context("a long text did not finish through Raster")?;
    let native_dir = procedure_pipeline::CheckpointedInferenceExecutor
        .run(procedure_pipeline::CheckpointedInferenceConfig {
            base_dir: dir.clone(),
            manifest_path: manifest,
            current_exe: exe.to_path_buf(),
            native_stage_backend: NativeStageBackend::InProcess,
            parity_policy: procedure_pipeline::ParityPolicy::Skip,
        })
        .context("a long text did not finish natively")?
        .pipeline_dir;
    let names = vec![String::from("prompt_bind_p0")];
    let bound = read_boundaries(&raster_dir, &names, false)?;
    let native = read_boundaries(&native_dir, &names, false)?;
    for name in &names {
        compare(name, &bound[name], &native[name]).context("a long text")?;
    }
    let output = &bound["prompt_bind_p0"].value;
    let context = &output["context"];
    ensure!(
        context["fault"] == json!(0)
            && output["bind"]["done"] == json!(true)
            && context["input_text_sha256"]
                == json!(format!("{:x}", Sha256::digest(text.as_bytes()))),
        "a long text was not bound: {output}"
    );
    Ok(json!({"case": "long-text", "stages": names.len(), "context": context}))
}

/// A manifest's lines, split at each table header.
fn manifest_blocks(manifest: &str) -> Vec<Vec<&str>> {
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    for line in manifest.lines() {
        if line.trim_start().starts_with('[') || blocks.is_empty() {
            blocks.push(Vec::new());
        }
        blocks.last_mut().expect("a block was pushed").push(line);
    }
    blocks
}

/// The name a manifest table gives its stage or repeat.
fn block_name(block: &[&str]) -> String {
    block
        .iter()
        .find_map(|line| line.trim().strip_prefix("name = \""))
        .map(|name| name.trim_end_matches('"').to_string())
        .unwrap_or_default()
}

/// A run's pipeline, read whole: its manifest with the values its inputs file
/// gives, as one text. What [`prompt_only_manifest`] cuts down.
fn run_pipeline_text(manifest_path: &Path) -> Result<String> {
    let inputs = procedure_definition::pipeline_manifest::inputs_path(manifest_path);
    Ok(fs::read_to_string(manifest_path)? + "\n" + &fs::read_to_string(inputs)?)
}

/// A run pipeline's prompt stages alone: a bind of each of these slices of
/// text, and a check of each range over these marks. With no marks, only the
/// binds. `claim`, when given, replaces what the run claims of the text.
///
/// `template` is a run's pipeline as [`run_pipeline_text`] reads it. Every
/// other value a kept stage is given is the run's own.
///
/// `source`, when given, keeps the source stage in front, on these inputs, and
/// the first bind takes its record. Without it the first bind is given the
/// constant, as in a run whose text is taken as given.
fn prompt_only_manifest(
    template: &str,
    texts: &[procedure_prepare::RunFile],
    cuts: &[procedure_prepare::RunFile],
    text_digest: Option<&procedure_prepare::RunFile>,
    source: Option<&procedure_definition::PreparedSourceInputs>,
) -> Result<blockchain_host::claim::RenderedPipeline> {
    use procedure_definition::pipeline_manifest::{
        lens, render_declarations, render_inputs, BindingDecl, InputValue, PipelineManifest,
    };
    // These pipelines have no source stage: the first bind is given the constant.
    let plain;
    let template = if source.is_none() && template.contains("name = \"source\"") {
        plain = blockchain_host::claim::without_source_stage(template)?;
        plain.as_str()
    } else {
        template
    };
    ensure!(!texts.is_empty(), "a prompt needs at least one range");
    ensure!(
        cuts.is_empty() || cuts.len() == texts.len(),
        "each range needs its own text and its own marks"
    );
    // Range 0's stages are plain stages; the later ranges' are the prompt
    // repeat's.
    let prompt_stage =
        |block: &[&str], in_prompt: bool| in_prompt || block[0].trim() == "[[pipeline.stage]]";
    let mut header = String::new();
    let mut stages = String::new();
    let mut in_prompt = false;
    for block in &manifest_blocks(template) {
        let name = block_name(block);
        let keep = match block[0].trim() {
            "[pipeline]" => {
                for line in block
                    .iter()
                    .filter(|line| !line.trim().starts_with("result ="))
                {
                    header.push_str(line);
                    header.push('\n');
                }
                false
            }
            "[[pipeline.repeat]]" => {
                in_prompt = name == "prompt";
                in_prompt
            }
            "[[pipeline.stage]]" if name == "source" => {
                ensure!(
                    source.is_some(),
                    "the pipeline has a source stage and no source"
                );
                true
            }
            "[[pipeline.stage]]" | "[[pipeline.repeat.stage]]"
                if prompt_stage(block, in_prompt) =>
            {
                name.starts_with("prompt_bind_p")
                    || (!cuts.is_empty() && name.starts_with("prompt_check_p"))
            }
            _ => false,
        };
        if keep {
            stages.push_str(&(block.join("\n") + "\n"));
        }
    }
    // The last range's last stage is the pipeline's result.
    let last = if cuts.is_empty() {
        "prompt_bind_p"
    } else {
        "prompt_check_p"
    };
    let header = format!(
        "{}result = \"{last}{{last(prompt_text)}}\"\n",
        header.trim_end().to_string() + "\n"
    );

    // Only what a kept stage is given is declared, and given.
    let whole = PipelineManifest::parse(template)?;
    let kept = PipelineManifest::parse(&format!(
        "{header}{}{stages}",
        render_declarations(&whole.inputs)
    ))?;
    let bound: std::collections::BTreeSet<&str> = kept
        .stage_decls()
        .flat_map(|(_, stage)| stage.inputs.values())
        .filter_map(|binding| match binding {
            BindingDecl::Input { input, .. } => Some(input.as_str()),
            BindingDecl::From { .. } => None,
        })
        .collect();
    let declared = whole
        .inputs
        .iter()
        .filter(|(name, _)| bound.contains(name.as_str()))
        .map(|(name, len)| (name.clone(), *len))
        .collect();
    let manifest = format!("{header}{}{stages}", render_declarations(&declared));

    let value = |path: &Path, index_path: &Path, commitment: &str| InputValue {
        path: path.to_string_lossy().into_owned(),
        index_path: Some(index_path.to_string_lossy().into_owned()),
        commitment: commitment.to_string(),
    };
    let files = |files: &[procedure_prepare::RunFile]| -> Vec<InputValue> {
        files
            .iter()
            .map(|file| value(&file.path, &file.index_path, &file.commitment))
            .collect()
    };
    let mut values = whole.values.clone();
    values.retain(|name, _| bound.contains(name.as_str()));
    values.insert("prompt_text".to_string(), files(texts));
    if !cuts.is_empty() {
        values.insert("prompt_marks".to_string(), files(cuts));
    }
    if let Some(text_digest) = text_digest {
        values.insert(
            "text_digest".to_string(),
            files(std::slice::from_ref(text_digest)),
        );
    }
    if let Some(source) = source {
        for (name, file) in [
            ("source_signer", &source.signer),
            ("source_recipe", &source.recipe),
            ("source_documents", &source.documents),
        ] {
            values.insert(
                name.to_string(),
                vec![value(&file.path, &file.index_path, &file.commitment)],
            );
        }
    }
    PipelineManifest::parse(&manifest)?
        .expand(&lens(&values))
        .context("the prompt stages alone are no pipeline")?;
    Ok(blockchain_host::claim::RenderedPipeline {
        manifest,
        inputs: render_inputs(&values),
    })
}

/// Compares a pipeline with native generation for the same prompt and output, bit
/// for bit and position by position.
///
/// The prompt ranges' token ids must concatenate to the native run's tokenization.
/// Stitching each layer's ranges together, row `i` of every embedding, PLE and
/// layer stage must equal the native run's prefill row `i` (`i < prompt_len`) or decode
/// step `i - prompt_len`'s single row, and every K/V entry a range publishes,
/// inherited or its own, the native run's entry at the same position. The native run never runs a
/// pass for its last token, so the pipeline's row for it has no reference; nothing
/// is scored from that row. The last range's check must be the native run's final edge and record, and the
/// last range's check the same edge as the native run's last selection.
///
/// Stages are read one layer at a time, so real-model pipelines with hundreds of
/// rows fit in memory.
pub fn compare_teacher_forced(tf_dir: &Path, native_run_dir: &Path) -> Result<Value> {
    let load = |dir: &Path, stage: &str| -> Result<Boundary> {
        let boundary = compare::read_boundary(&dir.join(stage))
            .with_context(|| format!("{stage} in {}", dir.display()))?;
        compare::validate_errors(stage, &boundary.value)?;
        Ok(boundary)
    };
    let tf_names = procedure_definition::read_stage_order(tf_dir)?
        .with_context(|| format!("{}: missing recorded stage inventory", tf_dir.display()))?;
    let shape = RangedShape::from_names(&tf_names);
    ensure!(
        tf_names == teacher_forced_names(shape),
        "{}: not a pipeline run",
        tf_dir.display()
    );
    let native_run_names: Vec<String> = read_json(&native_run_dir.join("boundary-order.json"))?;

    let prompt_ids = load(native_run_dir, "prompt_prepare")?.value["token_ids"].clone();
    let generated = load(native_run_dir, "output_finalize")?.value["generated_token_ids"].clone();
    let prompt_len = prompt_ids.as_array().context("missing prompt ids")?.len();
    let tokens = generated.as_array().context("missing generated ids")?.len();
    ensure!(tokens > 0, "native generation produced no tokens");
    check_inventory(
        &inference_generation::diagnostics::boundary_names(
            shape.layers,
            tokens as u32,
            shape.auxiliary,
        ),
        &native_run_names,
    )
    .with_context(|| format!("{}: not a native run", native_run_dir.display()))?;

    let mut ranged_prompt = Vec::new();
    for j in 0..shape.prompt_ranges {
        let ids = load(tf_dir, &format!("prompt_check_p{j}"))?.value["token_ids"].clone();
        ranged_prompt.extend(ids.as_array().cloned().unwrap_or_default());
    }
    ensure!(
        json!(ranged_prompt) == prompt_ids,
        "prompt ranges tokenize differently from the whole prompt"
    );
    // The last check publishes the final edge with the output record, and
    // native generation's final boundary is the same bytes.
    let last_check = format!("check_c{}", shape.claimed_ranges - 1);
    compare(
        &last_check,
        &load(tf_dir, &last_check)?,
        &load(native_run_dir, "output_finalize")?,
    )
    .with_context(|| format!("pipeline {last_check} ↔ native final edge and record"))?;

    // The same family of stages, ranged and native.
    let ranges = (0..shape.prompt_ranges)
        .map(|j| format!("p{j}"))
        .chain((0..shape.claimed_ranges).map(|k| format!("c{k}")))
        .collect::<Vec<_>>();
    let passes = tokens - 1;
    let mut families = vec![(
        ranges
            .iter()
            .map(|r| format!("embed_{r}"))
            .collect::<Vec<_>>(),
        String::from("input_embedding"),
        (0..passes)
            .map(|t| format!("decode_embed_t{t}"))
            .collect::<Vec<_>>(),
    )];
    for layer in 0..shape.layers {
        if shape.auxiliary {
            families.push((
                ranges.iter().map(|r| format!("aux_{r}_l{layer}")).collect(),
                format!("prefill_prepare_aux_l{layer}"),
                (0..passes)
                    .map(|t| format!("decode_aux_t{t}_l{layer}"))
                    .collect(),
            ));
        }
        families.push((
            ranges
                .iter()
                .map(|r| format!("range_{r}_l{layer}"))
                .collect(),
            format!("prefill_range_l{layer}"),
            (0..passes)
                .map(|t| format!("decode_range_t{t}_l{layer}"))
                .collect(),
        ));
    }
    let mut rows_compared = 0;
    let mut keys_compared = 0;
    for (ranged, prefill, decode) in &families {
        // Position `prompt_len + t` comes from decode step `t`, which embeds
        // the token selected at step `t`.
        let prefill_boundary = load(native_run_dir, prefill)?;
        let decode_boundaries = decode
            .iter()
            .map(|stage| load(native_run_dir, stage))
            .collect::<Result<Vec<_>>>()?;
        let source = |position: usize| {
            if position < prompt_len {
                Some((&prefill_boundary, position))
            } else {
                decode_boundaries
                    .get(position - prompt_len)
                    .map(|boundary| (boundary, 0))
            }
        };
        let mut position = 0;
        for stage in ranged {
            let teacher = load(tf_dir, stage)?;
            // PLE inputs carry no position; activations must start where the
            // previous range ended.
            if let Some(start) = teacher.value.get("start_position") {
                ensure!(
                    *start == json!(position),
                    "{stage}: starts at {start}, expected {position}"
                );
            }
            let rows = teacher.value["rows"]
                .as_array()
                .with_context(|| format!("{stage}: missing rows"))?;
            for row in rows {
                ensure!(
                    position < prompt_len + tokens,
                    "{stage}: more rows than prompt ‖ output positions"
                );
                if let Some((source, index)) = source(position) {
                    ensure!(
                        source.value["rows"][index] == *row,
                        "{stage}: position {position} differs from the native run's row"
                    );
                    rows_compared += 1;
                }
                position += 1;
            }
            if !prefill.starts_with("prefill_range_") {
                continue;
            }
            for key in teacher.value["kv"]
                .as_array()
                .with_context(|| format!("{stage}: missing KV"))?
            {
                let key_position = key["position"]
                    .as_u64()
                    .with_context(|| format!("{stage}: KV entry without a position"))?
                    as usize;
                ensure!(
                    key_position < position,
                    "{stage}: publishes K/V for position {key_position}, not yet reached"
                );
                let Some((source, _)) = source(key_position) else {
                    continue;
                };
                let expected = source.value["kv"]
                    .as_array()
                    .with_context(|| format!("{stage}: the native run's source has no KV"))?
                    .iter()
                    .find(|entry| entry["position"] == key["position"])
                    .with_context(|| {
                        format!("{stage}: no native K/V entry for position {key_position}")
                    })?;
                ensure!(
                    expected == key,
                    "{stage}: K/V at position {key_position} differs from the native run's entry"
                );
                keys_compared += 1;
            }
        }
        ensure!(
            position == prompt_len + tokens,
            "{prefill}: ranges cover {position} positions, expected {}",
            prompt_len + tokens
        );
    }
    Ok(json!({
        "layers": shape.layers,
        "prompt_ranges": shape.prompt_ranges,
        "claimed_ranges": shape.claimed_ranges,
        "prompt_token_ids": prompt_ids,
        "generated_token_ids": generated,
        "rows_compared": rows_compared,
        "kv_entries_compared": keys_compared,
    }))
}

fn logits_stage(step: u32) -> String {
    if step == 0 {
        "prefill_finalize".into()
    } else {
        format!("decode_finalize_t{}", step - 1)
    }
}

/// Native generation's own coverage: active PLE, full logit vectors whose argmax
/// is the selection, and K/V growth and eviction over its decode passes.
fn validate_case(
    case: &Case,
    model: &ModelManifest,
    outputs: &BTreeMap<String, Boundary>,
) -> Result<()> {
    ensure!(
        outputs["prompt_prepare"].value["token_ids"] == json!(case.input_token_ids),
        "tokenized input IDs differ from pinned IDs"
    );
    for (stage, output) in outputs {
        if stage.starts_with("prefill_prepare_aux_l") || stage.starts_with("decode_aux_") {
            let rows = output.value["rows"]
                .as_array()
                .context("missing PLE rows")?;
            let count = if stage.starts_with("prefill_") {
                case.input_token_ids.len()
            } else {
                1
            };
            ensure!(
                rows.len() == count && has_nonzero_payload(&output.value["rows"]),
                "{stage}: PLE is inactive or has the wrong row count"
            );
        }
    }
    let result: InferenceResult =
        serde_json::from_value(final_record(&outputs["output_finalize"].value)?)?;
    ensure!(
        result.generated_token_count == case.tokens
            && result.generated_token_ids.len() == case.tokens as usize,
        "incorrect final token count"
    );
    ensure!(
        result.generated_token_ids_sha256
            == format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&result.generated_token_ids)?)
            ),
        "incorrect generated token hash"
    );
    for step in 0..case.tokens {
        let stage = logits_stage(step);
        let value = &outputs[&stage].value;
        ensure!(
            value["decode_position"] == json!(case.input_token_ids.len() + step as usize),
            "{stage}: incorrect position"
        );
        let logits = value["logits"].as_array().context("missing logits")?;
        ensure!(
            logits.len() == model.shape.vocab_size() as usize,
            "{stage}: incomplete logit vector"
        );
        let mut best: Option<(usize, i64)> = None;
        for (id, entry) in logits.iter().enumerate() {
            ensure!(
                entry["token_id"] == json!(id),
                "{stage}: incorrect logit token ID {id}"
            );
            let value = entry["value"]
                .as_i64()
                .context("invalid fixed-point logit")?;
            i32::try_from(value)?;
            // Only Gemma caps its logits.
            if let Ok(shape) = model.shape.gemma() {
                ensure!(
                    value.abs() <= i64::from(shape.final_logit_softcap),
                    "{stage}: logit {id} exceeds the configured softcap"
                );
            }
            if best.is_none_or(|(_, maximum)| value > maximum) {
                best = Some((id, value));
            }
        }
        ensure!(
            logits
                .iter()
                .map(|entry| entry["value"].clone().to_string())
                .collect::<BTreeSet<_>>()
                .len()
                > 1,
            "{stage}: constant logits"
        );
        let edge = &outputs[&format!("decode_select_t{step}")].value;
        ensure!(
            edge["generated_token_ids"] == json!(&result.generated_token_ids[..=step as usize]),
            "step {step}: incorrect selected-token history"
        );
        ensure!(
            edge["token_id"] == json!(best.unwrap().0) && edge["value"] == json!(best.unwrap().1),
            "step {step}: selection does not match full-vector argmax"
        );
    }
    for token in 0..case.tokens.saturating_sub(1) {
        let position = case.input_token_ids.len() as u32 + token;
        for layer in 0..model.shape.num_hidden_layers() {
            let stage = format!("decode_range_t{token}_l{layer}");
            let value = &outputs[&stage].value;
            ensure!(
                value["start_position"] == json!(position),
                "{stage}: activation position did not advance"
            );
            ensure!(
                value["rows"]
                    .as_array()
                    .context("missing activation rows")?
                    .len()
                    == 1,
                "{stage}: decode must contain one row"
            );
            // A sliding layer evicts; every other layer keeps the whole prefix.
            let first = match model.shape.gemma() {
                Ok(shape) if shape.layer_types[layer as usize] == "sliding_attention" => {
                    (position + 1).saturating_sub(shape.sliding_window)
                }
                _ => 0,
            };
            let positions = value["kv"]
                .as_array()
                .context("missing KV cache")?
                .iter()
                .map(|key| key["position"].as_u64().context("missing KV position"))
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                positions == (first..=position).map(u64::from).collect::<Vec<_>>(),
                "{stage}: incorrect KV growth or eviction, positions={positions:?}"
            );
        }
    }
    Ok(())
}

fn has_nonzero_payload(value: &Value) -> bool {
    match value {
        Value::Object(fields) => {
            fields
                .get("bytes")
                .and_then(Value::as_str)
                .is_some_and(|bytes| bytes.chars().any(|ch| ch != '0'))
                || fields.values().any(has_nonzero_payload)
        }
        Value::Array(values) => values.iter().any(has_nonzero_payload),
        _ => false,
    }
}

/// Layers 2 and 3 of every range borrow layers 0 and 1 of the same range.
fn validate_donor_bindings(
    dir: &Path,
    outputs: &BTreeMap<String, Boundary>,
    shape: RangedShape,
) -> Result<()> {
    let ranges = (0..shape.prompt_ranges)
        .map(|j| format!("p{j}"))
        .chain((0..shape.claimed_ranges).map(|k| format!("c{k}")));
    for range in ranges {
        let stage = |layer| format!("range_{range}_l{layer}");
        for layer in [2, 3] {
            let input: Value = read_json(&dir.join(stage(layer)).join("input_manifest.json"))?;
            ensure!(
                input["donor_a_kv"]["commitment"] == json!(outputs[&stage(0)].commitment),
                "{}: incorrect sliding donor binding",
                stage(layer)
            );
            ensure!(
                input["donor_b_kv"]["commitment"] == json!(outputs[&stage(1)].commitment),
                "{}: incorrect full-attention donor binding",
                stage(layer)
            );
        }
    }
    Ok(())
}

/// The `mistral-dense` bundle's shape, as the cases and the pages count on it.
fn validate_mistral_bundle(model: &ModelManifest) -> Result<()> {
    let shape = model.shape.mistral()?;
    ensure!(
        shape.num_hidden_layers == 4
            && shape.hidden_size == 128
            && shape.num_attention_heads == 4
            && shape.num_key_value_heads == 2
            && shape.head_dim == 32
            && shape.intermediate_size == 2048
            && shape.vocab_size == 512
            && shape.norm_eps > 0
            && shape.tied_head,
        "model bundle shape or active numerics changed"
    );
    Ok(())
}

fn validate_model_bundle(
    model_bundle: &Path,
    model_dir: &Path,
    model: &ModelManifest,
) -> Result<()> {
    if model.shape.mistral().is_ok() {
        return validate_mistral_bundle(model);
    }
    let shape = model.shape.gemma()?;
    ensure!(
        shape.num_hidden_layers == 4
            && shape.hidden_size == 128
            && shape.num_attention_heads == 4
            && shape.num_key_value_heads == 2
            && shape.head_dim == 32
            && shape.hidden_size_per_layer_input == 32
            && shape.sliding_window == 16
            && shape.num_kv_shared_layers == 2
            && shape.vocab_size == 512
            && shape.norm_eps > 0
            && shape.final_logit_softcap > 0,
        "model bundle shape or active numerics changed"
    );
    let weights = inference_generation::inference_weights::MmapDetwgt::open(
        &model_bundle.join("model.detwgt"),
    )?;
    for layer in 0..4 {
        for tensor in [
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            let matrix =
                weights.q8_matrix(&format!("model.language_model.layers.{layer}.{tensor}"))?;
            let bytes =
                matrix.rows() * inference_numerics::q8::row_bytes(matrix.cols()).unwrap_or(0);
            ensure!(
                matrix.rows() * matrix.cols() == 128 * 2048
                    && bytes > 195_840
                    && bytes % 195_840 != 0,
                "model bundle does not cross a Q8_0 page with a partial tail"
            );
            let values = (0..matrix.rows())
                .map(|row| matrix.row_dequantized(row))
                .collect::<Result<Vec<_>>>()?
                .concat();
            ensure!(
                values.iter().any(|v| *v < 0)
                    && values.iter().any(|v| *v > 0)
                    && values.iter().any(|v| v % 65536 != 0),
                "model bundle weights are not dense signed fractional values"
            );
        }
        let path = model_dir.join(format!("raster/prefill-range/layer{layer}"));
        let artifact = raster_runtime::read_raster_artifact(
            &path.with_extension("rastered"),
            &path.with_extension("rindex"),
            &raster_runtime::ReadLimits::unbounded(),
        )?;
        ensure!(
            artifact.roots_agree(),
            "imported layer index commitment mismatch"
        );
        let value = compare::value_json(&artifact.value)?;
        for name in ["w_gate", "w_up", "w_down"] {
            let matrix = &value[name];
            let pages = matrix["pages"]
                .as_array()
                .context("missing imported matrix pages")?;
            ensure!(
                matrix["page_size"] == json!(195_840)
                    && matrix["byte_len"] == json!(278_528)
                    && pages.len() == 2
                    && pages[0]["bytes"].as_str().map(str::len) == Some(195_840 * 2)
                    && pages[1]["bytes"].as_str().map(str::len) == Some(82_688 * 2),
                "layer{layer}.{name}: imported matrix must contain a full page and a partial tail"
            );
        }
        let params = &value["params"];
        ensure!(
            params["ffn_size"] == json!(2048) && params["ple_width"] == json!(32),
            "incorrect imported FFN or PLE shape"
        );
        ensure!(
            params["kv_donor_layer"] == json!(if layer < 2 { -1 } else { layer - 2 }),
            "incorrect imported KV donor"
        );
        ensure!(
            params["rotary_dim"] == json!(if layer % 2 == 0 { 32 } else { 16 }),
            "incorrect partial RoPE configuration"
        );
    }
    Ok(())
}

/// What a contract refuses of an honest claim's submission when its data is
/// not all there: nothing posted, another procedure named, blobs gone
/// before the challenge period ends, a procedure nobody registered, only
/// the checkpoints posted and not the prompt the statement names, and another
/// prompt posted in its place.
fn run_availability_cases(
    dir: &Path,
    specification: &Path,
    submission_path: &Path,
) -> Result<Value> {
    use blockchain_host::claim_check::{check_claim, ClaimCheckOptions};
    use blockchain_rules::checks::ClaimSubmission;

    let claim_dir = submission_path
        .parent()
        .context("the submission has no directory")?;
    let honest: ClaimSubmission = read_json(submission_path)?;
    let procedure = blockchain_host::claim_check::spec_procedure(specification, None)?;
    let registry_path = dir.join("registry.json");
    let mut registry = blockchain_rules::registry::Registry::default();
    ensure!(
        registry.register(procedure.clone()) == honest.procedure,
        "the claim does not name its run's procedure"
    );
    registry.write(&registry_path)?;
    let empty_registry = dir.join("empty-registry.json");
    blockchain_rules::registry::Registry::default().write(&empty_registry)?;

    let check = |name: &str,
                 submission: &ClaimSubmission,
                 registry: Option<&Path>,
                 submitted_at: Option<u64>|
     -> Result<Option<String>> {
        let path = claim_dir.join(format!("{name}.claim_submission.json"));
        write_json(&path, submission)?;
        let report = check_claim(ClaimCheckOptions {
            base_dir: dir.to_path_buf(),
            specification_path: specification.to_path_buf(),
            submission_path: path,
            raster_run: None,
            pins_path: None,
            registry_path: registry.map(Path::to_path_buf),
            da_dir: None,
            submitted_at,
        })?;
        Ok(report.rejection())
    };
    let refused_at = |name: &str, rejection: Option<String>, check: &str| -> Result<Value> {
        let rejection =
            rejection.with_context(|| format!("a contract accepts the `{name}` submission"))?;
        ensure!(
            rejection.starts_with(check),
            "the `{name}` submission is refused elsewhere than at `{check}`: {rejection}"
        );
        Ok(json!({"case": name, "refused": rejection}))
    };

    let mut cases = Vec::new();
    ensure!(
        check("registered", &honest, Some(&registry_path), None)?.is_none(),
        "a contract refuses an honest claim of a registered procedure"
    );
    cases.push(refused_at(
        "unregistered",
        check("unregistered", &honest, Some(&empty_registry), None)?,
        "submission: procedure",
    )?);
    let mut other = honest.clone();
    other.procedure = "00".repeat(32);
    cases.push(refused_at(
        "other-procedure",
        check("other-procedure", &other, None, None)?,
        "submission: procedure",
    )?);
    let mut unposted = honest.clone();
    unposted.availability.clear();
    cases.push(refused_at(
        "nothing-posted",
        check("nothing-posted", &unposted, None, None)?,
        "submission: data posted",
    )?);
    // Submitted so late that the blobs are gone before the period ends.
    let late =
        blockchain_host::posting::now()? + blockchain_rules::availability::DEFAULT_RETENTION_SECS;
    cases.push(refused_at(
        "expires",
        check("expires", &honest, None, Some(late))?,
        "submission: data posted",
    )?);
    // A claim that posts its checkpoints and none of its run's inputs is not
    // refused when it arrives: which inputs a claim must have posted is not
    // judged there. Every checkpoint of it that names a run input is at
    // fault, which a challenger shows with no replay
    // (`CheckpointHashes::check_link`; the challenge scenario's `corrupted-posted`
    // case is a claim with one such checkpoint).
    let layer = blockchain_host::posting::open_layer(None)?;
    let layer = layer.as_ref();
    let mut unavailable = honest.clone();
    unavailable.availability =
        blockchain_host::posting::post_claim(layer, claim_dir, &honest.claimer, None)?;
    ensure!(
        unavailable.posted_run_inputs().is_empty() && !honest.posted_run_inputs().is_empty(),
        "the honest claim posted no run inputs, or a posting without them states some"
    );
    // A proof that states no records: the blobs hold the claim's data, and
    // nothing says what its checkpoints commit to.
    let mut unstated = honest.clone();
    for blob in &mut unstated.availability {
        blob.contents.records.clear();
        blob.proof = blockchain_rules::availability::AvailabilityProof::host_checked();
    }
    cases.push(refused_at(
        "records-not-stated",
        check("records-not-stated", &unstated, None, None)?,
        "submission: records and results",
    )?);
    // The same blobs under another address: a copied claim.
    let mut copied = honest.clone();
    copied.claimer = String::from("0x00000000000000000000000000000000000c0b1e");
    cases.push(refused_at(
        "copied",
        check("copied", &copied, None, None)?,
        "submission: data posted",
    )?);
    Ok(json!(cases))
}

pub fn worker(specification: &Path, case: &Path, output: &Path, native_run: bool) -> Result<()> {
    fs::create_dir_all(output)?;
    if native_run {
        let config = NativeInferenceConfig {
            base_dir: std::env::current_dir()?,
            specification_path: specification.to_path_buf(),
            case_path: case.to_path_buf(),
            inference: 0,
            relayed: None,
        };
        let diagnostic = NativeInferenceExecutor.run_with_diagnostics(config.clone())?;
        let names = diagnostic
            .boundaries
            .iter()
            .map(|record| record.stage.clone())
            .collect::<Vec<_>>();
        for record in diagnostic.boundaries {
            let dir = output.join(&record.stage);
            fs::create_dir(&dir)?;
            fs::write(dir.join("output.bin"), record.output_bytes)?;
            fs::write(dir.join("output.rindex"), record.output_index)?;
            write_json(
                &dir.join("output_manifest.json"),
                &json!({"output": {"commitment": record.output_commitment}}),
            )?;
        }
        write_json(&output.join("boundary-order.json"), &names)?;
        write_json(&output.join("result.json"), &diagnostic.report.result)?;
        let ordinary = NativeInferenceExecutor.run(config)?;
        ensure!(
            ordinary == diagnostic.report.result,
            "ordinary and diagnostic native execution differ"
        );
    } else {
        let result = build_posted_claim(ClaimBuildOptions {
            base_dir: output.to_path_buf(),
            case_path: Some(case.to_path_buf()),
            specification_path: specification.to_path_buf(),
            current_exe: std::env::current_exe()?,
            native_stage_backend: NativeStageBackend::InProcess,
            claimed_token_ids: None,
            native_output_ids: None,
            claimer: None,
        })?;
        write_json(
            &output.join("result.json"),
            &json!({"pipeline_dir": result.pipeline_dir, "result": result.results.first().context("pipeline-native did not finalize")?}),
        )?;
    }
    Ok(())
}

/// A claim's case run with no blockchain, as anyone runs one: the procedure
/// that finds the output, then the procedure that verifies it, each through
/// `iwebs run` and each in a directory of its own.
///
/// The generation's specification is the claim's with the kind that
/// generates. Its run writes its record, and `iwebs record check` makes the
/// generation again from that record and fails unless the result is the
/// record's. The output it found is then stated in the case, and the claim's
/// own specification is run on that case: the command fails unless every one
/// of its checkpoints is the one the claim's pipeline run left in
/// `claim_pipeline`. So the run a claim is built on is the run anyone makes
/// without one. That run writes its record too, and `iwebs record check`
/// makes it again and fails unless every checkpoint and the result are the
/// record's.
fn run_with_no_blockchain(
    root: &Path,
    exe: &Path,
    dir: &Path,
    specification: &Path,
    claim_pipeline: &Path,
) -> Result<f64> {
    use procedure_definition::{CaseOutput, ProcedureKind};
    fs::create_dir(dir)?;
    let verifying = procedure_definition::read_specification(specification)?;
    let mut generating = verifying.clone();
    generating.procedure_kind = ProcedureKind::named(&verifying.procedure_kind.name().replacen(
        "verify-",
        "generate-",
        1,
    ))?;
    let generation = dir.join("generation.toml");
    fs::write(&generation, toml::to_string(&generating)?)?;
    let case_path = case_beside(specification);
    let found = dir.join("generation-record");
    let mut generate = command(exe, root);
    generate
        .current_dir(dir)
        .args(["run", "--specification"])
        .arg(&generation)
        .arg("--case")
        .arg(&case_path)
        .arg("--record")
        .arg(&found);
    let mut seconds = logged(generate, &dir.join("generation.log"))
        .context("`iwebs run`, of the procedure that finds the output")?;
    let mut check = command(exe, root);
    check
        .current_dir(dir)
        .args(["record", "check", "--record"])
        .arg(&found)
        .arg("--specification")
        .arg(&generation);
    logged(check, &dir.join("generation-record-check.log"))
        .context("`iwebs record check`, on the record of the generation")?;

    // The case a verification is given: the same case, with the output the
    // generation found stated in it.
    let mut case = procedure_definition::read_case(&case_path)?;
    let case_dir = case_path.parent().context("the case has no directory")?;
    for document in &mut case.documents {
        document.file = case_dir.join(&document.file);
        document.attestation = case_dir.join(&document.attestation);
    }
    if let Some(file) = case.prompt_file.take() {
        case.prompt_file = Some(case_dir.join(file));
    }
    case.outputs = procedure_definition::run_record::RunRecord::read(&found)?
        .results
        .iter()
        .map(|result| CaseOutput {
            ids: result.generated_token_ids.clone(),
        })
        .collect();
    let stated = dir.join(procedure_definition::CASE_TOML);
    fs::write(&stated, toml::to_string(&case)?)?;

    let record = dir.join("record");
    let mut run = command(exe, root);
    run.current_dir(dir)
        .args(["run", "--specification"])
        .arg(specification)
        .arg("--case")
        .arg(&stated)
        .arg("--compare")
        .arg(claim_pipeline.join(procedure_definition::CHECKPOINT_LIST_JSON))
        .arg("--record")
        .arg(&record);
    seconds += logged(run, &dir.join("run.log"))
        .context("`iwebs run`, held to the claim's checkpoints")?;
    // The record that run left, checked as another party checks one: the run
    // made again from the record's inputs alone and held to its checkpoints.
    let mut check = command(exe, root);
    check
        .current_dir(dir)
        .args(["record", "check", "--record"])
        .arg(&record)
        .arg("--specification")
        .arg(specification);
    logged(check, &dir.join("record-check.log"))
        .context("`iwebs record check`, on the record `iwebs run` wrote")?;
    Ok(seconds)
}

/// The case file of a gate run: `case.toml` beside its specification.
fn case_beside(specification: &Path) -> PathBuf {
    specification.with_file_name(procedure_definition::CASE_TOML)
}

/// Writes a specification of one model with a pinned case's parameters.
fn write_specification(path: &Path, model_path: &Path, case: &Case) -> Result<()> {
    fs::write(
        path,
        format!(
            "raw_prompt = {}\nmax_new_tokens = {}\n\n[[model]]\nmanifest = {}\n",
            case.raw_prompt,
            case.tokens,
            serde_json::to_string(model_path)?,
        ),
    )?;
    Ok(())
}

/// Writes a pinned case's prompt as the case beside a specification.
fn write_case(specification: &Path, case: &Case) -> Result<()> {
    // JSON basic strings are valid TOML strings for these pinned corpus values.
    fs::write(
        case_beside(specification),
        format!("prompt = {}\n", serde_json::to_string(&case.prompt)?),
    )?;
    Ok(())
}

/// Raster's own run of a pipeline, unauthenticated, into `raster_dir`.
///
/// Raster runs a pipeline it has pinned, so the manifest is locked first: the
/// lock is written beside it. The structure IWEBS derives from the manifest
/// and the stage projects' locks is then held to the one Raster pinned, so a
/// reader of the manifest here that differs from Raster's fails the gate.
pub(crate) fn raster_pipeline_run(
    raster: impl AsRef<std::ffi::OsStr> + Copy,
    root: &Path,
    manifest: &Path,
    raster_dir: &Path,
) -> Result<Command> {
    let mut lock = command(raster, root);
    lock.args(["raster", "pipeline", "lock"]).arg(manifest);
    let locked = lock
        .output()
        .context("failed to start `cargo raster pipeline lock`")?;
    ensure!(
        locked.status.success(),
        "Raster could not pin the pipeline of {}:\n{}{}",
        manifest.display(),
        String::from_utf8_lossy(&locked.stdout),
        String::from_utf8_lossy(&locked.stderr)
    );
    let base = manifest.parent().context("the manifest has no directory")?;
    let lock_path = base.join("Pipeline.lock");
    let pinned: toml::Value = toml::from_str(&fs::read_to_string(&lock_path)?)
        .with_context(|| format!("failed to parse {}", lock_path.display()))?;
    let name = manifest.file_name().and_then(|name| name.to_str());
    let pinned = pinned
        .get("pipeline")
        .and_then(toml::Value::as_array)
        .into_iter()
        .flatten()
        .find(|entry| entry.get("manifest").and_then(toml::Value::as_str) == name)
        .and_then(|entry| entry.get("structure_digest"))
        .and_then(toml::Value::as_str)
        .with_context(|| format!("{} pins no structure for the manifest", lock_path.display()))?;
    let derived = hex::encode(
        procedure_definition::pipeline_manifest::PipelineManifest::parse(&fs::read_to_string(
            manifest,
        )?)?
        .structure_digest(base)?,
    );
    ensure!(
        derived == pinned,
        "IWEBS derives the structure {derived} from {}, and Raster pins {pinned}",
        manifest.display()
    );
    let mut run = command(raster, root);
    run.args(["raster", "pipeline", "run"])
        .arg(manifest)
        .args(["--no-auth", "--run"])
        .arg(raster_dir);
    Ok(run)
}

fn command(program: impl AsRef<std::ffi::OsStr>, root: &Path) -> Command {
    let mut command = Command::new(program);
    command.current_dir(root);
    // These binaries only execute host code. Keep their build cache separate
    // from ordinary inference/proving builds. RISC Zero otherwise regenerates
    // guest metadata on every per-stage Cargo invocation, even on a warm run.
    command.env("CARGO_TARGET_DIR", root.join("target/parity-host"));
    command.env("RISC0_SKIP_BUILD", "1");
    command.env("CARGO_PROFILE_RELEASE_INCREMENTAL", "true");
    // `cargo run` exports its package directory. It must not become an input
    // to the nested dependency build scripts (notably cc/ring).
    command.env_remove("CARGO_MANIFEST_DIR");
    command.env_remove("CARGO_MANIFEST_PATH");
    // Do not inherit debugging instrumentation or cache-disable settings into
    // the canonical gate. Each worker installs its own stage input environment.
    for name in [
        "IWEBS_NATIVE_RUN_TRACE_COMMITMENTS",
        "IWEBS_PIPELINE_MATERIALIZATION_CACHE_ENTRIES",
        "IWEBS_PIPELINE_PREFILL_WEIGHT_CACHE_ENTRIES",
        "IWEBS_PIPELINE_AUX_PARALLELISM",
        "RASTER_OUTPUT_DIR",
        "RASTER_TRACE_PATH",
    ] {
        command.env_remove(name);
    }
    command
}

fn logged(mut command: Command, log: &Path) -> Result<f64> {
    let file = File::create(log)?;
    command
        .stdout(Stdio::from(file.try_clone()?))
        .stderr(Stdio::from(file));
    let started = Instant::now();
    let status = command
        .status()
        .with_context(|| format!("failed to start command; log: {}", log.display()))?;
    ensure!(
        status.success(),
        "command failed ({status}); log: {}",
        log.display()
    );
    Ok(started.elapsed().as_secs_f64())
}

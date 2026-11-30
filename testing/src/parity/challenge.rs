//! The challenge scenario: a claim that differs from honest execution is found by a
//! challenger's own recomputation, and the stage it differs at replays through
//! authenticated Raster. Runs the `challenge build` command a challenger runs.
//!
//! A stage too short for the replay window cannot be challenged yet (see
//! `docs/issues/short-stage-fault-window.md`), so the scenario only checks that
//! recomputation finds it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use blockchain_rules::checks::{dismissal, dispute_digest, stage_challenge, Dismissal};
use inference_manifest::{file_sha256, ModelManifest};
use inference_prompt::RunConfig;
use procedure_definition::pipeline_manifest::{self, InputValue, PipelineManifest};
use procedure_definition::{
    build_checkpoint_list, checkpoint_hashes, read_checkpoint_list, read_json,
    write_checkpoint_hashes, CheckpointList,
};
use procedure_pipeline::pipeline_runner::NativeStageBackend;
use procedure_pipeline::{
    CheckpointedInferenceConfig, CheckpointedInferenceExecutor, ParityPolicy,
};
use raster_prover::commitment_file::CommitmentFile;
use serde_json::{json, Value};

use super::{
    block_name, case_beside, command, logged, manifest_blocks, write_case, write_specification,
    Case,
};
use blockchain_host::challenge::locate_divergence;
use blockchain_host::claim::{
    build_posted_claim, corrupt_checkpoint_hashes, render_ranged_manifest, ClaimBuildOptions,
    ClaimBuildResult, CorruptCheckpointHashesOptions, CorruptCheckpointSelection,
    PreparedPipelineRun,
};

/// The window a challenge replays at.
const REPLAY_WINDOW: usize = 128;

/// Checkpoints to falsify in an otherwise honest claim, one per family of stage
/// long enough to challenge.
const FALSIFIED_STAGES: [&str; 4] = [
    "prompt_check_p0",
    "prompt_check_p1",
    "range_p1_l2",
    "range_c1_l3",
];

/// Whether this stage's trace exceeds the replay window on the pinned templated
/// case.
fn long_enough_to_challenge(stage: &str) -> bool {
    // A bind stage covers one range, and a range of the pinned model is six
    // tokens: about 110 steps, where a 512-token range of a real model is
    // about 28,000.
    stage.starts_with("prompt_check_p")
        || stage.starts_with("range_p")
        || stage.starts_with("range_c")
}

pub(super) struct Scenario<'a> {
    pub root: &'a Path,
    pub dir: PathBuf,
    pub exe: &'a Path,
    pub raster: &'a Path,
    pub model_path: &'a Path,
    pub model: &'a ModelManifest,
    pub case: &'a Case,
    pub prepared: &'a PreparedPipelineRun,
    pub claimed: &'a [u32],
}

/// What one run binds besides the model.
#[derive(Clone)]
struct RunInputs {
    text: String,
    config: RunConfig,
    marks: Vec<Vec<u32>>,
    ids: Vec<u32>,
    /// Added to the schedule's two counts. Zero for a schedule matching the run.
    schedule_skew: [i64; 2],
    /// Claim another hash for the text than the text's.
    other_text_hash: bool,
}

pub(super) fn run_challenge_scenario(scenario: &Scenario) -> Result<Value> {
    fs::create_dir_all(&scenario.dir)?;
    let specification = scenario.dir.join(procedure_definition::SPECIFICATION_TOML);
    write_specification(&specification, scenario.model_path, scenario.case)?;
    write_case(&specification, scenario.case)?;
    let inputs = honest_inputs(scenario)?;
    let (other_path, other) = import_other_model(scenario)?;
    let honest_manifest = render(
        scenario.model_path,
        scenario.model,
        &inputs,
        &scenario.dir.join("honest-run"),
    )?;
    let other_manifest = render(
        &other_path,
        &other,
        &inputs,
        &scenario.dir.join("other-run"),
    )?;

    let honest = claim(
        scenario,
        "honest",
        &specification,
        Some(scenario.claimed.to_vec()),
    )?;
    let context = honest.claim_bundle_path.as_path();
    let honest_trace = read_checkpoint_list(&honest.checkpoint_list_path)?;
    let mut replays = Vec::new();

    // An honest claim has nothing to dispute and nothing to reject.
    let log = challenge(
        scenario,
        "honest",
        &specification,
        context,
        &honest.checkpoint_hashes_path,
    )?;
    ensure!(
        has_line(&log, "no divergence found"),
        "an honest claim was disputed"
    );

    for stage in FALSIFIED_STAGES {
        let name = format!("falsified-{stage}");
        let dir = scenario.dir.join(&name);
        fs::create_dir_all(&dir)?;
        let hashes = dir.join("checkpoints.txt");
        corrupt_checkpoint_hashes(CorruptCheckpointHashesOptions {
            hashes_path: honest.checkpoint_hashes_path.clone(),
            list_path: Some(honest.checkpoint_list_path.clone()),
            output_path: Some(hashes.clone()),
            selection: CorruptCheckpointSelection::Stage(stage.to_string()),
        })?;
        let outcome = expect_divergence(scenario, &name, &specification, context, &hashes, stage)?;
        // The same replay, against a claimer that ran this stage on the honest
        // inputs and stated another output for it. A falsified hash has no
        // checkpoint behind it, so this is the claim a contract would see: a
        // replay settles it, and Raster must admit the challenge.
        let mut lying = honest_trace.clone();
        let stated = lying
            .checkpoints
            .iter_mut()
            .find(|checkpoint| checkpoint.stage == stage)
            .with_context(|| format!("the honest claim has no `{stage}`"))?;
        stated.output_sha256 = "5a".repeat(32);
        let outcome = dispute_tie(scenario, &name, &lying, &honest_trace, stage, outcome)?;
        ensure!(
            outcome["settled_by"] == "replay" && outcome["raster_admits"] == true,
            "`{name}`: a claim that states another output was not settled by a replay Raster admits"
        );
        let outcome = contract_challenge(
            scenario,
            &name,
            &specification,
            &honest,
            &lying,
            stage,
            stage == FALSIFIED_STAGES[0],
            outcome,
        )?;
        replays.push(outcome);
    }

    // The command that stages such a claim (`test corrupt-claim --submission`)
    // writes one a contract takes: the honest hashes with one changed,
    // posted for the liar. A lie about the result is refused there, since
    // the claim's records are read from that output and no proof would
    // state them.
    {
        let honest_submission = honest
            .claim_submission_path
            .as_ref()
            .context("the honest claim wrote no submission")?;
        let liar = "0x00000000000000000000000000000000000011a2";
        let corrupt = |stage: &str, out: &str| {
            crate::lies::corrupt_claim(crate::lies::CorruptClaimOptions {
                submission_path: honest_submission.clone(),
                selection: CorruptCheckpointSelection::Stage(stage.to_string()),
                fault: crate::lies::CorruptFault::Output,
                claimer: Some(liar.to_string()),
                out_dir: scenario.dir.join(out),
            })
        };
        let stage = FALSIFIED_STAGES[0];
        let lying = corrupt(stage, "corrupted-claim")?;
        let honest_hashes =
            procedure_definition::read_checkpoint_hashes(&honest.checkpoint_hashes_path)?;
        let lying_hashes = procedure_definition::read_checkpoint_hashes(&lying.hashes_path)?;
        ensure!(
            honest_hashes.len() == lying_hashes.len()
                && honest_hashes
                    .iter()
                    .zip(&lying_hashes)
                    .enumerate()
                    .all(|(index, (before, after))| (before != after)
                        == (index == lying.checkpoint_index)),
            "a corrupted claim's list differs from the honest one elsewhere than at `{stage}`"
        );
        let claim: blockchain_rules::checks::ClaimSubmission = read_json(&lying.submission_path)?;
        let posting =
            blockchain_host::posting::PreparedPosting::read(&scenario.dir.join("corrupted-claim"))?;
        ensure!(
            claim.claimer == liar
                && blockchain_rules::availability::check_holds(
                    &posting.contents()?,
                    &blockchain_rules::availability::RequiredPosting::of(&claim),
                )
                .is_ok(),
            "a corrupted claim's data is not the liar's own"
        );
        ensure!(
            corrupt("result", "corrupted-result").is_err(),
            "a claim that states another result was written as one a contract would take"
        );

        // The lies about how a stage is linked: a checkpoint that names a
        // program outside the approved set, one whose input is not its
        // producer's output, one that names other fixed data than the
        // import's, and one that names a run input the claim did not post. A
        // contract takes each claim, since nothing at arrival reads that
        // checkpoint, and none of them is a fault a contract judges itself.
        // A challenger sees only that the checkpoint's hash is not its own,
        // and challenges the stage with its own checkpoint like any other
        // (`challenge_posted_lie`).
        let layer = blockchain_host::posting::open_layer(None)?;
        let procedure = blockchain_host::claim_check::spec_procedure(&specification, None)?;
        for (fault, out) in [
            (crate::lies::CorruptFault::Program, "corrupted-program"),
            (crate::lies::CorruptFault::Input(None), "corrupted-input"),
            // An input the program is given from fixed data, here the
            // model's tokenizer: the stage checks it as it runs, but a
            // challenger has no such bytes to run the stage on.
            (
                crate::lies::CorruptFault::Input(Some(String::from("tokenizer"))),
                "corrupted-pinned",
            ),
            // An input the run gives, here the range's token marks: the
            // claim posted its real marks, and this checkpoint names others,
            // which nobody but the claimer has.
            (
                crate::lies::CorruptFault::Input(Some(String::from("marks"))),
                "corrupted-posted",
            ),
        ] {
            let lie = crate::lies::corrupt_claim(crate::lies::CorruptClaimOptions {
                submission_path: honest_submission.clone(),
                selection: CorruptCheckpointSelection::Stage(stage.to_string()),
                fault,
                claimer: Some(liar.to_string()),
                out_dir: scenario.dir.join(out),
            })?;
            let mut claim: blockchain_rules::checks::ClaimSubmission =
                read_json(&lie.submission_path)?;
            claim.availability =
                blockchain_host::posting::PreparedPosting::read(&scenario.dir.join(out))?
                    .post(layer.as_ref())
                    .with_context(|| format!("`{out}`: posting the lying claim's data"))?;
            procedure_definition::write_json(&lie.submission_path, &claim)?;
            let posted = blockchain_rules::availability::check_claim_availability(
                layer.as_ref(),
                blockchain_rules::availability::AvailabilityParameters::default(),
                &claim.availability,
                &blockchain_rules::availability::RequiredPosting::of(&claim),
                blockchain_host::posting::now()?,
            )
            .map_err(|rejection| {
                anyhow::anyhow!(
                    "`{out}`: a contract does not take the lying claim's data: {rejection}"
                )
            })?;
            blockchain_rules::checks::check_stated_records(&procedure.programs, &claim, &posted)
                .map_err(|rejection| {
                    anyhow::anyhow!(
                        "`{out}`: a contract does not take the lying claim: {rejection}"
                    )
                })?;
            let fetched =
                blockchain_host::posted::fetch_claim(blockchain_host::posted::FetchClaimOptions {
                    submission_path: lie.submission_path.clone(),
                    specification_path: specification.to_path_buf(),
                    pins_path: None,
                    da_dir: None,
                    out_dir: scenario.dir.join(format!("{out}-fetched")),
                })
                .with_context(|| format!("`{out}`: reading the lying claim back from the layer"))?;
            let audit =
                blockchain_host::audit::audit_claim(blockchain_host::audit::AuditClaimOptions {
                    submission_path: fetched.submission_path.clone(),
                    specification_path: specification.to_path_buf(),
                    pins_path: None,
                    wiring_proof_path: None,
                    checkpoints_dir: lie.submission_path.parent().map(Path::to_path_buf),
                })?;
            // Every input list can be read and every record is read from its
            // check: what a contract judges itself finds nothing.
            ensure!(
                audit.faults.is_empty(),
                "`{out}`: an audit found {} at checkpoint {}, and the lie is of the wiring",
                audit.faults[0].fault,
                audit.faults[0].checkpoint
            );
            replays.push(challenge_posted_lie(
                scenario,
                out,
                &format!("{out}-posted"),
                &specification,
                &procedure,
                &honest,
                &lie,
                &fetched.submission_path,
                layer.as_ref(),
            )?);
        }
    }

    // A false result. The result stage is a handful of steps, under the
    // replay window, so the scenario checks only that recomputation finds it.
    {
        let mut lying = honest_trace.clone();
        let stated = lying
            .checkpoints
            .last_mut()
            .filter(|checkpoint| checkpoint.stage == "result")
            .context("the honest claim does not end in the result stage")?;
        stated.output_sha256 = "5a".repeat(32);
        let found = locate_divergence(
            &honest.checkpoint_list_path,
            &lying,
            &honest.checkpoint_list_path,
            &honest_trace,
        )
        .context("a false result did not differ from honest execution")?;
        ensure!(
            found.stage == "result",
            "a false result first differs at `{}`",
            found.stage
        );
        replays.push(json!({"case": "falsified-result", "stage": "result", "replayed": false}));
    }

    // Correct execution over ids that are not the greedy output: every
    // checkpoint agrees, and the claim's own record refutes it.
    let not_greedy = not_greedy_ids(scenario)?;
    let refuted = claim(
        scenario,
        "not-greedy",
        &specification,
        Some(not_greedy.clone()),
    )?;
    let log = challenge(
        scenario,
        "not-greedy",
        &specification,
        &refuted.claim_bundle_path,
        &refuted.checkpoint_hashes_path,
    )?;
    ensure!(
        has_line(&log, "no divergence found; claimed output rejected"),
        "a non-greedy claim was not rejected on its final record"
    );

    replays.extend(posted_lies(scenario, &specification, &honest, &refuted)?);

    // An honest claimer that ran a different model. Nothing of that model is
    // available to the challenger, and the run differs at the first stage that
    // names it.
    // A second specification of the same case.
    let other_specification = scenario.dir.join("other-model.toml");
    write_specification(&other_specification, &other_path, scenario.case)?;
    let elsewhere = claim(scenario, "other-model", &other_specification, None)?;
    replays.push(expect_claim_found(
        scenario,
        "other-model",
        &specification,
        &elsewhere,
        &honest_trace,
        "prompt_bind_p0",
    )?);
    let log = fs::read_to_string(scenario.dir.join("other-model/challenge/challenge.log"))?;
    ensure!(
        log.contains("warning: the claim names model"),
        "the challenger did not report that the claim names another model"
    );

    // A claim of the honest run whose checkpoints came from something else:
    // its inputs, one model input at a time, or its stages' connections.
    // The first range claims its last piece the other way: a token starting
    // there, or not.
    let other_marks = {
        let mut marks = inputs.marks.clone();
        let last = marks[0]
            .last_mut()
            .context("the first prompt range has no pieces")?;
        *last ^= 1;
        marks
    };
    let mut other_budget = inputs.config.clone();
    other_budget.max_new_tokens += 1;
    let doctored = [
        (
            "other-text",
            "prompt_bind_p0",
            RunInputs {
                text: format!("{} ", inputs.text),
                ..inputs.clone()
            },
        ),
        (
            "other-config",
            "prompt_bind_p0",
            RunInputs {
                config: other_budget,
                ..inputs.clone()
            },
        ),
        (
            "other-schedule",
            "prompt_bind_p0",
            RunInputs {
                schedule_skew: [1, 0],
                ..inputs.clone()
            },
        ),
        (
            "other-text-digest",
            "prompt_bind_p0",
            RunInputs {
                other_text_hash: true,
                ..inputs.clone()
            },
        ),
        (
            "other-marks",
            "prompt_check_p0",
            RunInputs {
                marks: other_marks,
                ..inputs.clone()
            },
        ),
        (
            "other-ids",
            "embed_c0",
            RunInputs {
                ids: not_greedy,
                ..inputs.clone()
            },
        ),
    ];
    for (name, stage, run) in doctored {
        let manifest = render(
            scenario.model_path,
            scenario.model,
            &run,
            &scenario.dir.join(name).join("run"),
        )?;
        replays.push(expect_found(
            scenario,
            name,
            &specification,
            context,
            &honest_trace,
            &manifest,
            stage,
        )?);
    }

    // What range 0 is given where a later range takes the range before it.
    let empty = |stage, key| binding_value(&honest_manifest, stage, key);
    let take = |stage, key| take_binding(&honest_manifest, &other_manifest, stage, key);
    let table = |header| take_table(&honest_manifest, &other_manifest, header);
    let wire = |stage, key, line: &str| replace_binding(&honest_manifest, stage, key, line);
    // Sparse verification authenticates reads, not unused tokenizer content.
    // Change every bucket so each of these consuming stages sees a real mutation.
    let changed_tokenizer = tokenizer_substitution_binding(
        &honest_manifest,
        &scenario.dir.join("tokenizer-substitution-inputs"),
    )?;
    // A family whose layers take no per-layer input has no auxiliary stage to
    // give another model's table to, and none to bind to the wrong range.
    let auxiliary = scenario.model.family()?.has_auxiliary_stages();
    let mut substituted = vec![
        (
            "tokenizer-at-bind",
            "prompt_bind_p0",
            wire("prompt_bind_p{j}", "tokenizer", &changed_tokenizer)?,
        ),
        (
            "tokenizer-at-check",
            "prompt_check_p0",
            wire("prompt_check_p{j}", "tokenizer", &changed_tokenizer)?,
        ),
        (
            "embedding-in-prompt",
            "embed_p0",
            take("embed_p{j}", "embedding")?,
        ),
        (
            "embedding-in-claim",
            "embed_c0",
            take("embed_c{k}", "embedding")?,
        ),
        ("other-head", "check_c0", take("check_c{k}", "head")?),
        // The first check is the first stage to read the decoder table: every
        // check states the output record of the transcript so far.
        ("other-decoder", "check_c0", take("check_c{k}", "decoder")?),
    ];
    if auxiliary {
        substituted.push((
            "other-ple",
            "aux_p0_l0",
            table("[pipeline.input.aux_layer]")?,
        ));
    }
    substituted.push((
        "other-weights",
        "range_p0_l0",
        table("[pipeline.input.transformer_layer]")?,
    ));
    // Transformer layers have no such case: their caches differ by attention
    // type and donor, so a stage given another layer's weights stops, and
    // the claimer has no output to post.
    if auxiliary {
        substituted.push((
            "swapped-ple",
            "aux_p0_l0",
            swapped_ple(scenario, &honest_manifest)?,
        ));
    }
    substituted.extend([
        (
            "repeated-context",
            "prompt_check_p1",
            wire(
                "prompt_check_p{j}",
                "previous",
                &empty("prompt_check_p0", "previous")?,
            )?,
        ),
        (
            "dropped-verdict",
            "check_c1",
            wire("check_c{k}", "prior", &empty("check_c0", "prior")?)?,
        ),
        // No wiring presents an earlier range's record as the claim's: the
        // final record is the last check's own output, and the three-path
        // scenario checks that an earlier check's record carries a fault.
        (
            "first-prompt-context",
            "check_c0",
            wire("check_c{k}", "prompt", r#"{ from = "prompt_check_p0" }"#)?,
        ),
    ]);
    for (name, stage, manifest) in &substituted {
        replays.push(expect_found(
            scenario,
            name,
            &specification,
            context,
            &honest_trace,
            manifest,
            stage,
        )?);
    }

    for (name, _, manifest) in substituted
        .iter()
        .filter(|(name, _, _)| *name != "other-decoder")
    {
        replays.push(expect_semantic_rejection(
            scenario,
            &format!("{name}-self-replay"),
            manifest,
        )?);
    }

    // Self-replay the same dishonest model inputs. Agreement is expected;
    // rejection must come from the committed semantic fault.
    let (changed_decoder, changed_proof) = decoder_substitution_manifests(
        &honest_manifest,
        &scenario.dir.join("decoder-substitution-inputs"),
    )?;
    replays.push(expect_semantic_rejection(
        scenario,
        "decoder-self-replay",
        &changed_decoder,
    )?);
    replays.push(expect_semantic_rejection(
        scenario,
        "decoder-and-proof-self-replay",
        &changed_proof,
    )?);

    // Execute the dishonest wiring itself in both engines. Agreement must end
    // in a committed invalid verdict, even when the altered pipeline runs honestly.
    let mut rewired = vec![
        (
            "restarted-positions",
            wire("embed_p{j}", "previous", &empty("embed_p0", "previous")?)?,
        ),
        (
            "dropped-cache",
            wire(
                "range_p{j}_l{l}",
                "prior_kv",
                &empty("range_p0_l{l}", "prior_kv")?,
            )?,
        ),
    ];
    if auxiliary {
        rewired.push((
            "wrong-auxiliary-range",
            wire("range_c{k}_l{l}", "ple", r#"{ from = "aux_p0_l{l}" }"#)?,
        ));
    }
    rewired.extend([
        (
            "stale-cache-range",
            wire(
                "range_c{k}_l{l}",
                "prior_kv",
                r#"{ from = "range_p0_l{l}" }"#,
            )?,
        ),
        (
            "stale-predicting-row",
            wire("check_c{k}", "previous", r#"{ from = "range_p0_l3" }"#)?,
        ),
        (
            "claim-embedding-reset",
            wire("embed_c{k}", "previous", r#"{ from = "embed_p0" }"#)?,
        ),
    ]);
    for (name, manifest) in &rewired {
        replays.push(expect_semantic_rejection(
            scenario,
            &format!("{name}-self-replay"),
            manifest,
        )?);
    }

    Ok(json!(replays))
}

fn has_line(log: &str, wanted: &str) -> bool {
    log.lines().any(|line| line.trim() == wanted)
}

fn claim(
    scenario: &Scenario,
    name: &str,
    specification: &Path,
    ids: Option<Vec<u32>>,
) -> Result<ClaimBuildResult> {
    let base_dir = scenario.dir.join(name).join("claim");
    fs::create_dir_all(&base_dir)?;
    build_posted_claim(ClaimBuildOptions {
        base_dir,
        case_path: Some(case_beside(&specification)),
        specification_path: specification.to_path_buf(),
        current_exe: scenario.exe.to_path_buf(),
        native_stage_backend: NativeStageBackend::InProcess,
        claimed_token_ids: ids,
        native_output_ids: None,
        claimer: None,
    })
    .with_context(|| format!("claim `{name}`"))
}

/// Runs `challenge build` the way a challenger does and returns its output.
fn challenge(
    scenario: &Scenario,
    name: &str,
    specification: &Path,
    context: &Path,
    hashes: &Path,
) -> Result<String> {
    let (built, log) = attempt_challenge(scenario, name, specification, context, hashes)?;
    built.with_context(|| format!("challenge `{name}`"))?;
    Ok(log)
}

/// Runs `challenge build` and returns whether it built a challenge and what
/// it printed either way.
fn attempt_challenge(
    scenario: &Scenario,
    name: &str,
    specification: &Path,
    context: &Path,
    hashes: &Path,
) -> Result<(Result<f64>, String)> {
    let dir = scenario.dir.join(name).join("challenge");
    fs::create_dir_all(&dir)?;
    let log = dir.join("challenge.log");
    let mut run = command(scenario.exe, scenario.root);
    run.current_dir(&dir)
        .args(["challenge", "build", "--specification"])
        .arg(specification)
        .arg("--claim-context")
        .arg(context)
        .arg("--checkpoints")
        .arg(hashes);
    let built = logged(run, &log);
    Ok((built, fs::read_to_string(log)?))
}

/// A claim built somewhere else. Recomputation must first differ from its
/// checkpoints at this stage, and a stage long enough to challenge must also
/// replay. For a shorter one the challenger's command is still run, for what
/// it reports before the replay it cannot finish.
fn expect_claim_found(
    scenario: &Scenario,
    name: &str,
    specification: &Path,
    claim: &ClaimBuildResult,
    honest: &CheckpointList,
    stage: &str,
) -> Result<Value> {
    let claimed = read_checkpoint_list(&claim.checkpoint_list_path)?;
    let found = locate_divergence(
        &claim.checkpoint_list_path,
        &claimed,
        &claim.checkpoint_list_path,
        honest,
    )
    .with_context(|| format!("`{name}` did not differ from honest execution"))?;
    ensure!(
        found.stage == stage,
        "`{name}` first differs at `{}`, not `{stage}`",
        found.stage
    );
    let (context, hashes) = (&claim.claim_bundle_path, &claim.checkpoint_hashes_path);
    if long_enough_to_challenge(stage) {
        let outcome = expect_divergence(scenario, name, specification, context, hashes, stage)?;
        return dispute_tie(scenario, name, &claimed, honest, stage, outcome);
    }
    // The replay of a stage this short is refused, so whether the command
    // built a challenge is not this case's result.
    let (_built, _log) = attempt_challenge(scenario, name, specification, context, hashes)?;
    Ok(json!({"case": name, "stage": stage, "replayed": false}))
}

/// The challenge must name this stage. `challenge build` only succeeds once the
/// authenticated replay matches the challenger's native checkpoint and differs
/// from the claim's.
fn expect_divergence(
    scenario: &Scenario,
    name: &str,
    specification: &Path,
    context: &Path,
    hashes: &Path,
    stage: &str,
) -> Result<Value> {
    let started = Instant::now();
    let log = challenge(scenario, name, specification, context, hashes)?;
    ensure!(
        has_line(&log, &format!("divergence found: {stage}")),
        "challenge `{name}` did not find `{stage}`: {}",
        log.lines()
            .find(|line| line.starts_with("divergence found") || line.starts_with("no divergence"))
            .unwrap_or("it reported no outcome")
    );
    let replay = scenario
        .dir
        .join(name)
        .join("challenge/target/procedure-pipeline/runs");
    let run = fs::read_dir(&replay)?
        .next()
        .with_context(|| format!("challenge `{name}` recorded no run"))??
        .path();
    let commitment = CommitmentFile::read_memory(
        &run.join("challenge")
            .join(stage)
            .join("raster-replay")
            .join(stage)
            .join("commit.bin"),
    )?;
    ensure!(
        commitment.window_size() == REPLAY_WINDOW,
        "challenge `{name}` replayed at window {}",
        commitment.window_size()
    );
    Ok(json!({
        "case": name,
        "stage": stage,
        "replayed": true,
        "trace_steps": commitment.len(),
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

/// A claimer runs this manifest natively. Recomputation must first differ from
/// its checkpoints at this stage, and a stage long enough to challenge must
/// also replay.
#[allow(clippy::too_many_arguments)]
fn expect_found(
    scenario: &Scenario,
    name: &str,
    specification: &Path,
    context: &Path,
    honest: &CheckpointList,
    manifest: &str,
    stage: &str,
) -> Result<Value> {
    let (hashes, claimed) = claimed_run(scenario, name, manifest)?;
    let found = locate_divergence(&hashes, &claimed, &hashes, honest)
        .with_context(|| format!("`{name}` did not differ from honest execution"))?;
    ensure!(
        found.stage == stage,
        "`{name}` first differs at `{}`, not `{stage}`",
        found.stage
    );
    if long_enough_to_challenge(stage) {
        let outcome = expect_divergence(scenario, name, specification, context, &hashes, stage)?;
        return dispute_tie(scenario, name, &claimed, honest, stage, outcome);
    }
    Ok(json!({"case": name, "stage": stage, "replayed": false}))
}

/// Where the challenger's authenticated replay of `stage` was written.
fn replay_stage_dir(scenario: &Scenario, name: &str, stage: &str) -> Result<PathBuf> {
    let runs = scenario
        .dir
        .join(name)
        .join("challenge/target/procedure-pipeline/runs");
    let run = fs::read_dir(&runs)?
        .next()
        .with_context(|| format!("challenge `{name}` recorded no run"))??
        .path();
    Ok(run
        .join("challenge")
        .join(stage)
        .join("raster-replay")
        .join(stage))
}

/// Ties the challenger's replay to the challenge it makes of the stage: the
/// Raster stage challenge built from the challenger's own checkpoint and its
/// trace must be one Raster's rule admits, about that checkpoint. Records
/// which way the claim's defender would have to take to dismiss it, from the
/// claimed checkpoint and the honest one.
fn dispute_tie(
    scenario: &Scenario,
    name: &str,
    claimed: &CheckpointList,
    honest: &CheckpointList,
    stage: &str,
    mut outcome: Value,
) -> Result<Value> {
    let of = |list: &CheckpointList| list.checkpoints.iter().find(|c| c.stage == stage).cloned();
    let (Some(claimed), Some(honest)) = (of(claimed), of(honest)) else {
        outcome["settled_by"] = json!("missing checkpoint");
        return Ok(outcome);
    };
    outcome["settled_by"] = json!(match dismissal(&claimed, &honest) {
        Dismissal::Showing => "showing",
        Dismissal::FaultProof => "replay",
        Dismissal::LinkingProof => "linking",
    });
    let replay = replay_stage_dir(scenario, name, stage)?;
    let commitment = CommitmentFile::read_memory(&replay.join("commit.bin"))?;
    ensure!(
        file_sha256(&replay.join("output.bin"))? == honest.output_sha256,
        "`{name}`: the replay does not end in the output honest execution states"
    );
    let challenge = stage_challenge(&honest, commitment.header(), &honest.output_sha256)
        .with_context(|| {
            format!("`{name}`: no Raster challenge can be built from the challenger's checkpoint")
        })?;
    let admitted = blockchain_host::stage_challenge::verify_challenge(&challenge)
        .map_err(|refusal| anyhow::anyhow!("`{name}`: the challenge is refused: {refusal}"))?;
    ensure!(
        Some(admitted.pipeline_digest) == dispute_digest(&honest),
        "`{name}`: the admitted challenge is not about the challenger's checkpoint"
    );
    // A challenge states the output its own checkpoint holds, and no other.
    let misstated = stage_challenge(&honest, commitment.header(), &"5b".repeat(32))
        .context("no Raster challenge can be built from the challenger's checkpoint")?;
    ensure!(
        blockchain_host::stage_challenge::verify_challenge(&misstated).is_err(),
        "`{name}`: a challenge that states another output than its checkpoint was admitted"
    );
    outcome["raster_admits"] = json!(true);
    Ok(outcome)
}

/// A posted claim that lies about one checkpoint, as a challenger and the
/// claim's defender meet it.
///
/// The challenger has the claim's hashes and no checkpoint of it. Its build,
/// from the directory `claim fetch` wrote, first differs at the stage that
/// lies and replays it. The challenge it makes is of its own checkpoint of
/// the stage, with the input list its replay ran on, and a contract admits
/// it.
///
/// The defender has the claim's own checkpoint. Which way it would have to
/// take follows from the two ([`dismissal`]), and none dismisses an honest
/// challenge of a lie:
///
/// - another output on the same program and inputs: a fault proof of an
///   honest trace, which does not exist;
/// - another program or other inputs: Raster's proof that the challenger's
///   checkpoint is linked wrongly, and Raster's checks find it linked rightly;
/// - the same outputs: the claim's checkpoint shown, which a contract takes,
///   and the checkpoint shown is then one Raster's checks fault, so their
///   proof voids the claim.
///
/// Last, the lie the other way round, for a lie about linking: the lying
/// checkpoint given by a challenger of the claim it was made from. Raster's
/// checks fault it, so their proof dismisses that challenge.
///
/// `source` is the claim the lie was made from, whose checkpoints are the
/// ones honest execution makes. `case` names the directory the challenger
/// works in.
#[allow(clippy::too_many_arguments)]
fn challenge_posted_lie(
    scenario: &Scenario,
    name: &str,
    case: &str,
    specification: &Path,
    procedure: &blockchain_rules::registry::Procedure,
    source: &ClaimBuildResult,
    lie: &crate::lies::CorruptedClaim,
    fetched_submission: &Path,
    layer: &dyn blockchain_host::posting::PostingLayer,
) -> Result<Value> {
    use blockchain_host::posted::{parent, stage_dir_name, INPUT_MANIFEST_JSON};
    use blockchain_host::wiring::{Found, Wiring};
    use blockchain_rules::checks::{CheckpointHashes, ClaimSubmission};

    let stage = lie.stage.as_str();
    let challenge_dir = scenario.dir.join(case).join("challenge");
    fs::create_dir_all(&challenge_dir)?;
    let log = challenge_dir.join("challenge.log");
    let mut run = command(scenario.exe, scenario.root);
    run.current_dir(&challenge_dir)
        .args(["challenge", "build", "--specification"])
        .arg(specification)
        .arg("--submission")
        .arg(fetched_submission);
    let built = logged(run, &log);
    let text = fs::read_to_string(&log)?;
    let mut outcome = json!({
        "case": name,
        "stage": stage,
        "contract_takes_the_lying_claim": true,
        "replayed": false,
    });
    ensure!(
        has_line(&text, &format!("stage to replay: {stage}")),
        "`{name}`: the challenger did not go to replay `{stage}`: see {}",
        log.display()
    );
    // The last check is under the replay window on the pinned models, so its
    // replay does not commit.
    if let Err(error) = built {
        ensure!(
            !long_enough_to_challenge(stage)
                && text.contains("trace length outside commitment limits"),
            "`{name}`: challenge of the posted claim: {error:#}"
        );
        return Ok(outcome);
    }
    ensure!(
        has_line(&text, &format!("divergence found: {stage}")),
        "`{name}`: the challenge is not of `{stage}`"
    );

    // The challenge: the challenger's own checkpoint of the stage, which is
    // the one honest execution makes, with the list and trace of its replay.
    let index = lie.checkpoint_index;
    let honest_list = read_checkpoint_list(&source.checkpoint_list_path)?;
    let own = &honest_list.checkpoints[index];
    let replay = replay_stage_dir(scenario, case, stage)?;
    let own_list = fs::read(replay.join("input_manifest.json"))?;
    ensure!(
        file_sha256(&replay.join("input_manifest.json"))? == own.input_commitment
            && file_sha256(&replay.join("output.bin"))? == own.output_sha256,
        "`{name}`: the replay is not the run of `{stage}` honest execution makes"
    );
    let commitment = CommitmentFile::read_memory(&replay.join("commit.bin"))?;
    let challenge =
        stage_challenge(own, commitment.header(), &own.output_sha256).with_context(|| {
            format!("`{name}`: no Raster challenge can be built from the challenger's checkpoint")
        })?;
    let admitted = blockchain_host::stage_challenge::verify_challenge(&challenge)
        .map_err(|refusal| anyhow::anyhow!("`{name}`: the challenge is refused: {refusal}"))?;
    ensure!(
        Some(admitted.pipeline_digest) == dispute_digest(own),
        "`{name}`: the admitted challenge is not about the challenger's checkpoint"
    );
    let claim: ClaimSubmission = read_json(&lie.submission_path)?;
    let submission = blockchain_host::claim_check::challenge_submission(
        &claim.checkpoints_root,
        index as u32,
        own,
        &own_list,
        &replay.join("commit.bin"),
        "0x000000000000000000000000000000000000c4a2",
        layer,
    )?;
    let rejection = blockchain_host::claim_check::check_challenge(
        procedure,
        &lie.submission_path,
        &submission,
        layer,
        blockchain_host::posting::now()?,
    )?
    .rejection();
    ensure!(
        rejection.is_none(),
        "`{name}`: a contract refuses the challenge: {rejection:?}"
    );
    outcome["replayed"] = json!(true);
    outcome["raster_admits"] = json!(true);
    outcome["contract_admits"] = json!(true);

    // The claim's defender, which holds the lying checkpoint.
    let lie_dir = parent(&lie.submission_path)?;
    let lying = read_checkpoint_list(&lie_dir.join(procedure_definition::CHECKPOINT_LIST_JSON))?;
    let claimed = &lying.checkpoints[index];
    let claimed_list = fs::read(
        lie_dir
            .join(stage_dir_name(&claimed.stage)?)
            .join(INPUT_MANIFEST_JSON),
    )?;
    let run_manifest = blockchain_host::answer::run_manifest(&source.pipeline_dir)?;
    let way = dismissal(claimed, own);
    outcome["defender"] = json!(match way {
        Dismissal::FaultProof => "a fault proof of an honest trace: there is none",
        Dismissal::LinkingProof => {
            let swapped = Wiring::read_swapped(
                &run_manifest,
                &claim,
                procedure,
                &lying,
                lie_dir,
                index as u32,
                own,
                &own_list,
            )?;
            let found = swapped.stage(index as u32)?;
            ensure!(
                found.is_none(),
                "`{name}`: Raster's checks fault the checkpoint honest execution makes: {found:?}"
            );
            "a linking proof of a rightly linked checkpoint: there is none"
        }
        Dismissal::Showing => {
            CheckpointHashes::open(&claim, &fs::read(&lie.hashes_path)?)
                .and_then(|hashes| {
                    hashes.showing_dismisses(index as u32, claimed, &claimed_list, own)
                })
                .map_err(|refusal| {
                    anyhow::anyhow!(
                        "`{name}`: the claim's checkpoint is not one to show: {refusal}"
                    )
                })?;
            let shown = Wiring::read(&run_manifest, &claim, procedure, &lying, lie_dir)?.first()?;
            ensure!(
                shown.as_ref().and_then(Found::checkpoint) == Some(index as u32),
                "`{name}`: Raster's checks do not fault the checkpoint shown: {shown:?}"
            );
            "its checkpoint shown, which Raster's proof then voids the claim on"
        }
    });

    // The other way round: the lying checkpoint, given by a challenger of
    // the claim the lie was made from.
    if way != Dismissal::FaultProof {
        let honest_claim: ClaimSubmission = read_json(
            source
                .claim_submission_path
                .as_ref()
                .context("the source claim wrote no submission")?,
        )?;
        let reversed = Wiring::read_swapped(
            &run_manifest,
            &honest_claim,
            procedure,
            &honest_list,
            &source.pipeline_dir,
            index as u32,
            claimed,
            &claimed_list,
        )?
        .stage(index as u32)?;
        ensure!(
            matches!(reversed, Some(Found::Fault { .. })),
            "`{name}`: Raster's checks do not fault the lying checkpoint as a challenger's: \
             {reversed:?}"
        );
        outcome["as_a_challenge"] = json!("dismissed by a linking proof");
    }
    Ok(outcome)
}

/// The challenge of a lying checkpoint as a contract receives it. The liar
/// posts its own checkpoint list and submits its claim, which a contract
/// takes: nothing at arrival tells a false output from a true one. The
/// challenger posts its trace body and submits the Raster stage challenge
/// about its own checkpoint of the stage. A contract admits it; one whose
/// body was not posted, or is gone before a defender's window ends, it
/// refuses.
fn contract_challenge(
    scenario: &Scenario,
    name: &str,
    specification: &Path,
    honest: &ClaimBuildResult,
    lying: &CheckpointList,
    stage: &str,
    challenge_as_posted: bool,
    mut outcome: Value,
) -> Result<Value> {
    use blockchain_rules::checks::{ClaimSubmission, CLAIM_SUBMISSION_JSON};

    let dir = scenario.dir.join(name).join("contract");
    fs::create_dir_all(&dir)?;
    let list_path = dir.join(procedure_definition::CHECKPOINTS_TXT);
    write_checkpoint_hashes(&list_path, &checkpoint_hashes(lying)?)?;
    procedure_definition::write_json(&dir.join(procedure_definition::CHECKPOINT_LIST_JSON), lying)?;
    let mut claim: ClaimSubmission = read_json(
        honest
            .claim_submission_path
            .as_ref()
            .context("the honest claim wrote no submission")?,
    )?;
    claim.checkpoint_count = lying.checkpoints.len() as u32;
    claim.checkpoints_root = procedure_definition::checkpoints_root(&checkpoint_hashes(lying)?)?;
    if let Some(last) = lying.checkpoints.last() {
        claim.raster.result_payload = last.output_sha256.clone();
        claim.raster.result_structural = last.output_commitment.clone();
    }
    let claim_path = dir.join(CLAIM_SUBMISSION_JSON);
    let procedure = blockchain_host::claim_check::spec_procedure(specification, None)?;
    let layer = blockchain_host::posting::open_layer(None)?;
    let layer = layer.as_ref();
    let now = blockchain_host::posting::now()?;

    // What the liar posts: the honest claim's data, with the lying hashes in
    // place of the honest ones.
    let posting = blockchain_host::posting::PreparedPosting::read(&honest.pipeline_dir)?
        .with_checkpoints(&claim.claimer, lying)?;
    claim.availability = posting
        .post(layer)
        .with_context(|| format!("`{name}`: posting the lying claim's data"))?;
    procedure_definition::write_json(&claim_path, &claim)?;
    let posted = blockchain_rules::availability::check_claim_availability(
        layer,
        blockchain_rules::availability::AvailabilityParameters::default(),
        &claim.availability,
        &blockchain_rules::availability::RequiredPosting::of(&claim),
        now,
    )
    .map_err(|rejection| {
        anyhow::anyhow!("`{name}`: a contract does not take the lying claim's data: {rejection}")
    })?;
    blockchain_rules::checks::check_stated_records(&procedure.programs, &claim, &posted).map_err(
        |rejection| {
            anyhow::anyhow!("`{name}`: a contract does not take the lying claim: {rejection}")
        },
    )?;

    let index = lying
        .checkpoints
        .iter()
        .position(|checkpoint| checkpoint.stage == stage)
        .with_context(|| format!("the lying claim has no `{stage}`"))?;
    let replay = replay_stage_dir(scenario, name, stage)?;
    let challenger = "0x000000000000000000000000000000000000c4a1";
    let own = read_checkpoint_list(&honest.checkpoint_list_path)?.checkpoints[index].clone();
    let submission = blockchain_host::claim_check::challenge_submission(
        &claim.checkpoints_root,
        index as u32,
        &own,
        &fs::read(replay.join("input_manifest.json"))?,
        &replay.join("commit.bin"),
        challenger,
        layer,
    )?;
    procedure_definition::write_json(
        &dir.join(blockchain_rules::checks::CHALLENGE_SUBMISSION_JSON),
        &submission,
    )?;
    let check = |submission: &blockchain_rules::checks::ChallengeSubmission, at: u64| {
        blockchain_host::claim_check::check_challenge(
            &procedure,
            &claim_path,
            submission,
            layer,
            at,
        )
        .map(|report| report.rejection())
    };
    if let Some(rejection) = check(&submission, now)? {
        anyhow::bail!("`{name}`: a contract refuses the challenge: {rejection}");
    }
    let mut unposted = submission.clone();
    unposted.availability.clear();
    // The same challenge and body under another address: a copied challenge.
    let mut copied = submission.clone();
    copied.challenger = String::from("0x00000000000000000000000000000000000c0b1e");
    let late = now + blockchain_rules::availability::DEFAULT_RETENTION_SECS;
    for (case, rejection) in [
        ("unposted", check(&unposted, now)?),
        ("late", check(&submission, late)?),
        ("copied", check(&copied, now)?),
    ] {
        ensure!(
            rejection
                .as_deref()
                .is_some_and(|rejection| rejection.starts_with("challenge: trace body posted")),
            "`{name}`: a contract does not refuse the {case} challenge for its body: {rejection:?}"
        );
    }
    // The challenger's side of the same claim: read back from the layer into
    // a directory that holds nothing else, it is the liar's hashes exactly,
    // and none of its checkpoints or their input lists.
    let fetched =
        blockchain_host::posted::fetch_claim(blockchain_host::posted::FetchClaimOptions {
            submission_path: claim_path.clone(),
            specification_path: specification.to_path_buf(),
            pins_path: None,
            da_dir: None,
            out_dir: dir.join("fetched"),
        })
        .with_context(|| format!("`{name}`: reading the lying claim back from the layer"))?;
    let fetched_dir = fetched
        .submission_path
        .parent()
        .context("the fetched claim has no directory")?;
    ensure!(
        fs::read(fetched_dir.join(procedure_definition::CHECKPOINTS_TXT))?
            == fs::read(dir.join(procedure_definition::CHECKPOINTS_TXT))?,
        "`{name}`: the checkpoint hashes read back from the layer are not the ones posted"
    );
    ensure!(
        !fetched_dir
            .join(procedure_definition::CHECKPOINT_LIST_JSON)
            .exists()
            && lying
                .checkpoints
                .iter()
                .all(|checkpoint| !fetched_dir.join(&checkpoint.stage).exists()),
        "`{name}`: a checkpoint or an input list was read back from the layer, and a claim \
         posts neither"
    );
    // What the claim put on the layer, measured there: every byte of the
    // blobs it names, with the hashes and the checkpoints at the sizes of the
    // files that were posted.
    let measured = blockchain_host::measure::measure_posting(&claim_path, None)
        .with_context(|| format!("`{name}`: measuring what the lying claim posted"))?;
    let posted: blockchain_rules::checks::ClaimSubmission = read_json(&claim_path)?;
    ensure!(
        measured["bytes"].as_u64()
            == Some(posted.availability.iter().map(|blob| blob.length).sum()),
        "`{name}`: the bytes measured on the layer are not the blobs the claim names"
    );
    let checkpoints = measured["blobs"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|blob| blob["parts"].as_array().into_iter().flatten())
        .find(|part| part["kind"] == "checkpoints")
        .with_context(|| format!("`{name}`: no checkpoints were measured on the layer"))?;
    ensure!(
        checkpoints["checkpoint_hashes_bytes"].as_u64()
            == Some(fs::metadata(dir.join(procedure_definition::CHECKPOINTS_TXT))?.len())
            && checkpoints["bytes"].as_u64().is_some_and(|bytes| {
                bytes
                    < fs::metadata(dir.join(procedure_definition::CHECKPOINTS_TXT))
                        .map(|file| file.len() + 16)
                        .unwrap_or_default()
            }),
        "`{name}`: the checkpoints measured on the layer are more than the hashes posted"
    );
    outcome["posted_bytes"] = measured["bytes"].clone();
    // A lie about a stage's output is no fault to point at: every program is
    // approved and every input is its producer's output, so the claim is
    // challenged by a replay or not at all. A challenger asks of the
    // checkpoints it holds, which are its own run's where their hashes are
    // the claim's: all but the one that lies.
    let audit = blockchain_host::audit::audit_claim(blockchain_host::audit::AuditClaimOptions {
        submission_path: fetched.submission_path.clone(),
        specification_path: specification.to_path_buf(),
        pins_path: None,
        wiring_proof_path: None,
        checkpoints_dir: Some(honest.pipeline_dir.clone()),
    })?;
    ensure!(
        audit.faults.is_empty()
            && audit.known == lying.checkpoints.len() - 1
            && audit.input_lists_read == audit.known,
        "`{name}`: an audit of a claim that lies only about an output found {} fault(s) in {} \
         known checkpoints",
        audit.faults.len(),
        audit.known
    );
    outcome["audited_records"] = json!(audit.records_held);
    outcome["read_back_from_the_layer"] = json!(true);
    if challenge_as_posted {
        // And a challenge built from that directory alone, with nothing of
        // the claimer's run: the run is prepared from the case the claim
        // posted, and it finds and replays the same stage.
        let posted_dir = scenario.dir.join(name).join("posted-challenge");
        fs::create_dir_all(&posted_dir)?;
        let log = posted_dir.join("challenge.log");
        let mut run = command(scenario.exe, scenario.root);
        run.current_dir(&posted_dir)
            .args(["challenge", "build", "--specification"])
            .arg(specification)
            .arg("--submission")
            .arg(&fetched.submission_path);
        logged(run, &log).with_context(|| format!("`{name}`: challenge of the posted claim"))?;
        ensure!(
            has_line(
                &fs::read_to_string(&log)?,
                &format!("divergence found: {stage}")
            ),
            "`{name}`: a challenge built from the posted claim did not find `{stage}`"
        );
        outcome["challenged_from_the_layer"] = json!(true);
    }
    outcome["contract_takes_the_lying_claim"] = json!(true);
    outcome["contract_admits"] = json!(true);
    outcome["trace_body_bytes"] = json!(submission.availability[0].length);
    Ok(outcome)
}

/// The lying claims a contract takes and no rule it judges itself voids.
///
/// Four give a stage a value the claim is allowed to name, in a place the
/// pipeline does not give it: another layer's weights, another range's marks,
/// another stage's output, and the empty value where an earlier stage's
/// output belongs. Each states the output of a run that was given the right
/// value. A contract takes the claim and an audit finds nothing, since every
/// input is one a challenger holds. A challenger sees that the checkpoint's
/// hash is not its own and challenges the stage. The claim's checkpoint has
/// the challenger's outputs, so its defender can show it, and the checkpoint
/// shown is one Raster's proof voids the claim on.
///
/// The fifth is the lie of a claimer whose claimed output is not the
/// model's: its last check states a valid record, and the result stage is
/// run on that. It arrives with a valid record and is wired as the pipeline
/// is. The challenger differs at the check. The check of the pinned model is
/// under the replay window, so the scenario checks only that the challenger
/// goes to replay it.
fn posted_lies(
    scenario: &Scenario,
    specification: &Path,
    honest: &ClaimBuildResult,
    not_greedy: &ClaimBuildResult,
) -> Result<Vec<Value>> {
    use crate::lies::CorruptFault;
    use blockchain_rules::checks::ClaimSubmission;

    let layer = blockchain_host::posting::open_layer(None)?;
    let layer = layer.as_ref();
    let procedure = blockchain_host::claim_check::spec_procedure(specification, None)?;
    let now = blockchain_host::posting::now()?;
    let liar = "0x00000000000000000000000000000000000011a3";
    let submission_of = |claim: &ClaimBuildResult, what: &str| {
        claim
            .claim_submission_path
            .clone()
            .with_context(|| format!("the {what} claim wrote no submission"))
    };
    let honest_submission = submission_of(honest, "honest")?;
    let not_greedy_submission = submission_of(not_greedy, "not-greedy")?;
    let unforged: ClaimSubmission = read_json(&not_greedy_submission)?;
    ensure!(
        unforged
            .inferences
            .iter()
            .all(|inference| !inference.record.valid),
        "a claim of ids that are not the greedy output states a valid record as it is"
    );
    // The check the result stage reads.
    let last_check = {
        let list = read_checkpoint_list(&not_greedy.checkpoint_list_path)?;
        let result = list
            .checkpoints
            .last()
            .context("the not-greedy claim has no checkpoints")?;
        let position = *result
            .input_sources
            .values()
            .next()
            .context("the not-greedy claim's last stage reads no check")?;
        list.checkpoints[position as usize].stage.clone()
    };
    let arranged = |input: &str| CorruptFault::Arrangement(Some(input.to_string()));
    let cases = [
        (
            "arranged-pinned",
            &honest_submission,
            "range_p1_l2",
            arranged("layer"),
        ),
        (
            "arranged-posted",
            &honest_submission,
            "prompt_check_p1",
            arranged("marks"),
        ),
        (
            "arranged-piped",
            &honest_submission,
            "prompt_check_p1",
            arranged("bound"),
        ),
        (
            "arranged-empty",
            &honest_submission,
            "prompt_check_p1",
            arranged("previous"),
        ),
        (
            "forged-verdict",
            &not_greedy_submission,
            last_check.as_str(),
            CorruptFault::Verdict,
        ),
    ];

    let mut outcomes = Vec::new();
    for (name, source, stage, fault) in cases {
        let forged = fault == CorruptFault::Verdict;
        let dir = scenario.dir.join(name);
        let lie = crate::lies::corrupt_claim(crate::lies::CorruptClaimOptions {
            submission_path: source.clone(),
            selection: CorruptCheckpointSelection::Stage(stage.to_string()),
            fault,
            claimer: Some(liar.to_string()),
            out_dir: dir.join("claim"),
        })
        .with_context(|| format!("`{name}`: writing the lying claim"))?;
        let mut claim: ClaimSubmission = read_json(&lie.submission_path)?;
        claim.availability = blockchain_host::posting::PreparedPosting::read(&dir.join("claim"))?
            .post(layer)
            .with_context(|| format!("`{name}`: posting the lying claim's data"))?;
        procedure_definition::write_json(&lie.submission_path, &claim)?;
        let posted = blockchain_rules::availability::check_claim_availability(
            layer,
            blockchain_rules::availability::AvailabilityParameters::default(),
            &claim.availability,
            &blockchain_rules::availability::RequiredPosting::of(&claim),
            now,
        )
        .map_err(|rejection| {
            anyhow::anyhow!(
                "`{name}`: a contract does not take the lying claim's data: {rejection}"
            )
        })?;
        blockchain_rules::checks::check_stated_records(&procedure.programs, &claim, &posted)
            .map_err(|rejection| {
                anyhow::anyhow!("`{name}`: a contract does not take the lying claim: {rejection}")
            })?;
        ensure!(
            !forged
                || claim
                    .inferences
                    .iter()
                    .all(|inference| inference.record.valid),
            "`{name}`: the forged claim does not arrive with a valid record"
        );

        let fetched =
            blockchain_host::posted::fetch_claim(blockchain_host::posted::FetchClaimOptions {
                submission_path: lie.submission_path.clone(),
                specification_path: specification.to_path_buf(),
                pins_path: None,
                da_dir: None,
                out_dir: dir.join("fetched"),
            })
            .with_context(|| format!("`{name}`: reading the lying claim back from the layer"))?;
        let audit =
            blockchain_host::audit::audit_claim(blockchain_host::audit::AuditClaimOptions {
                submission_path: fetched.submission_path.clone(),
                specification_path: specification.to_path_buf(),
                pins_path: None,
                wiring_proof_path: None,
                checkpoints_dir: lie.submission_path.parent().map(Path::to_path_buf),
            })?;
        ensure!(
            audit.faults.is_empty(),
            "`{name}`: an audit voids a claim whose every input is one a challenger holds: {} at \
             checkpoint {}",
            audit.faults[0].fault,
            audit.faults[0].checkpoint
        );

        let source = if forged { not_greedy } else { honest };
        let mut outcome = challenge_posted_lie(
            scenario,
            name,
            name,
            specification,
            &procedure,
            source,
            &lie,
            &fetched.submission_path,
            layer,
        )?;
        outcome["audit_faults"] = json!(0);
        outcomes.push(outcome);
    }
    Ok(outcomes)
}

/// What the honest claim binds: the same text, procedure, cuts and ids a
/// claim's preparation wrote.
fn honest_inputs(scenario: &Scenario) -> Result<RunInputs> {
    let prompt = &scenario.prepared.prepared_run.first()?.prompt;
    let range_size = scenario.model.range_size;
    let model_dir = scenario
        .model_path
        .parent()
        .context("model manifest has no parent directory")?;
    let tokenizer: Value = read_json(&model_dir.join(&scenario.model.bundle.tokenizer_path))?;
    let ranges = inference_prompt::marked_ranges(
        &prompt.initial_pieces,
        range_size as usize,
        &inference_prompt::prompt_tokenizer(&tokenizer)?,
    )?;
    Ok(RunInputs {
        text: prompt.resolved_prompt.clone(),
        config: RunConfig {
            model_id: scenario.model.model_id.clone(),
            raw_prompt: scenario.case.raw_prompt,
            max_new_tokens: scenario.case.tokens,
            range_size,
        },
        marks: ranges.into_iter().map(|range| range.marks).collect(),
        ids: scenario.claimed.to_vec(),
        schedule_skew: [0; 2],
        other_text_hash: false,
    })
}

fn not_greedy_ids(scenario: &Scenario) -> Result<Vec<u32>> {
    let mut ids = scenario.claimed.to_vec();
    let first = ids
        .first_mut()
        .context("the pinned case claims no tokens")?;
    *first = (*first + 1) % scenario.model.shape.vocab_size() as u32;
    Ok(ids)
}

/// This model's pipeline over these inputs.
/// A run's pipeline as these scenarios edit it: the manifest and the values
/// of its inputs file, in one text. [`write_pipeline`] writes it as the two
/// files it is.
fn render(model_path: &Path, model: &ModelManifest, run: &RunInputs, dir: &Path) -> Result<String> {
    let (template_path, segment) = model.verified_raster_template(model_path)?;
    let template =
        procedure_definition::ProcedureKind::verify_single().pipeline_template(&[&segment])?;
    let range_size = run.config.range_size as usize;
    let mark_files = procedure_prepare::write_marks(&run.marks, dir)?;
    let claimed_files = procedure_prepare::write_claimed_ranges(&run.ids, range_size, dir)?;
    let tokenizer: Value = read_json(
        &model_path
            .parent()
            .context("model manifest has no parent directory")?
            .join(&model.bundle.tokenizer_path),
    )?;
    let (slices, mut text_digest) = inference_prompt::text_for_ranges(
        &run.text,
        run.config.raw_prompt,
        range_size,
        &inference_prompt::prompt_tokenizer(&tokenizer)?,
        run.marks.len(),
    )?;
    if run.other_text_hash {
        text_digest.input_text_sha256 = "00".repeat(32);
    }
    let rendered = render_ranged_manifest(
        &template,
        template_path
            .parent()
            .context("manifest template has no parent directory")?,
        &procedure_prepare::write_text_slices(&slices, dir)?,
        &procedure_prepare::write_run_config(&run.config, dir)?,
        &procedure_prepare::write_run_schedule(
            (mark_files.len() as i64 + run.schedule_skew[0]) as usize,
            (claimed_files.len() as i64 + run.schedule_skew[1]) as usize,
            dir,
        )?,
        &procedure_prepare::write_text_digest(&text_digest, dir)?,
        None,
        &procedure_prepare::write_result_forms(&[], dir)?,
        &mark_files,
        &claimed_files,
    )?;
    Ok(format!("{}\n{}", rendered.manifest, rendered.inputs))
}

/// The checkpoints a claimer gets from running this manifest natively.
fn claimed_run(
    scenario: &Scenario,
    name: &str,
    manifest: &str,
) -> Result<(PathBuf, CheckpointList)> {
    let dir = scenario.dir.join(name);
    fs::create_dir_all(&dir)?;
    let manifest_path = dir.join("Raster.toml");
    write_pipeline(&manifest_path, manifest)?;
    let run = CheckpointedInferenceExecutor
        .run(CheckpointedInferenceConfig {
            base_dir: dir.clone(),
            manifest_path: manifest_path.clone(),
            current_exe: scenario.exe.to_path_buf(),
            native_stage_backend: NativeStageBackend::InProcess,
            parity_policy: ParityPolicy::Skip,
        })
        .with_context(|| format!("substituted claim `{name}`"))?;
    let list = build_checkpoint_list(&run.pipeline_dir, &manifest_path)?;
    let hashes = dir.join("checkpoints.txt");
    write_checkpoint_hashes(&hashes, &checkpoint_hashes(&list)?)?;
    Ok((hashes, list))
}

/// Imports the pinned bundle with its weights and tokenizer changed, so every
/// model input commits to something else.
fn import_other_model(scenario: &Scenario) -> Result<(PathBuf, ModelManifest)> {
    let source = scenario
        .root
        .join("model-bundles")
        .join(scenario.model.family()?.parity_bundle());
    let bundle = scenario.dir.join("other-bundle");
    fs::create_dir_all(&bundle)?;
    fs::copy(source.join("config.json"), bundle.join("config.json"))?;
    let mut weights = fs::read(source.join("model.detwgt"))?;
    change_every_tensor(&mut weights)?;
    fs::write(bundle.join("model.detwgt"), weights)?;
    let mut tokenizer: Value = read_json(&source.join("tokenizer.json"))?;
    let vocab = &mut tokenizer["model"]["vocab"];
    let (a, b) = (vocab["a"].take(), vocab["b"].take());
    ensure!(
        a.is_u64() && b.is_u64(),
        "the pinned vocabulary lacks `a` and `b`"
    );
    (vocab["a"], vocab["b"]) = (b, a);
    fs::write(
        bundle.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer)?,
    )?;

    let artifact_root = scenario.dir.join("other-artifacts");
    let mut import = command(scenario.exe, scenario.root);
    import
        .args(["model", "import", "--model"])
        .arg(&bundle)
        .arg("--artifact-root")
        .arg(&artifact_root)
        .args(["--model-id", "other-model", "--no-stage-fixtures"])
        .args(["--range-size", &scenario.model.range_size.to_string()]);
    logged(import, &scenario.dir.join("other-import.log"))?;
    let path = artifact_root.join("other-model/manifest.json");
    let model = ModelManifest::load_verified(&path)?;
    Ok((path, model))
}

/// Flips the low bit of one weight in every tensor of a `.detwgt`. Byte 8 of a
/// payload is the low byte of a 16- or 32-bit value, and a value byte of a Q8
/// block. A tensor too small to have one changes at its first value.
fn change_every_tensor(bytes: &mut [u8]) -> Result<()> {
    const PAYLOAD_ALIGNMENT: usize = 64;
    fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
        let field = bytes.get(at..at + 4).context("weights ended mid-record")?;
        Ok(u32::from_le_bytes(field.try_into()?))
    }
    fn u64_at(bytes: &[u8], at: usize) -> Result<u64> {
        let field = bytes.get(at..at + 8).context("weights ended mid-record")?;
        Ok(u64::from_le_bytes(field.try_into()?))
    }
    let tensors = u64_at(bytes, 16)?;
    let mut at = 24;
    for _ in 0..tensors {
        let name = u32_at(bytes, at)? as usize;
        at += 4 + name;
        let rank = u32_at(bytes, at)? as usize;
        // Dimensions, element count, element width.
        at += 4 + 8 * rank + 8 + 4;
        let payload = u64_at(bytes, at)? as usize;
        // Payload length, largest row mass.
        at += 16;
        at = at.next_multiple_of(PAYLOAD_ALIGNMENT);
        let value = if payload > 8 { 8 } else { 0 };
        *bytes
            .get_mut(at + value)
            .context("weights ended mid-tensor")? ^= 1;
        at += payload;
    }
    ensure!(at == bytes.len(), "weights have trailing bytes");
    Ok(())
}

/// Writes a scenario's pipeline: the manifest, and beside it the inputs file
/// of the values the text gives.
fn write_pipeline(manifest_path: &Path, pipeline: &str) -> Result<()> {
    let values = PipelineManifest::parse(pipeline)?.values;
    fs::write(manifest_path, pipeline_manifest::without_values(pipeline))?;
    fs::write(
        pipeline_manifest::inputs_path(manifest_path),
        pipeline_manifest::render_inputs(&values),
    )?;
    Ok(())
}

/// The pipeline with these values as a run input of its own, and the input's
/// name: how a scenario gives one stage another value than the run does.
fn with_values(pipeline: &str, values: Vec<InputValue>) -> Result<(String, String)> {
    let name = format!("lie_{}", pipeline.matches("\n[input.lie_").count());
    let len = match values.len() {
        1 => String::new(),
        len => format!("len = {len}\n"),
    };
    let stages = pipeline
        .find("\n[[pipeline.")
        .context("the pipeline has no stages")?;
    let mut out = pipeline.to_string();
    out.insert_str(stages, &format!("\n[pipeline.input.{name}]\n{len}"));
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push('\n');
    out.push_str(&pipeline_manifest::render_inputs(&BTreeMap::from([(
        name.clone(),
        values,
    )])));
    Ok((out, name))
}

/// The value a binding states inline, `{ external = { path, index_path,
/// commitment } }`, if it states one. Raster reads no such binding: a
/// scenario writes one to say which file a stage is to be given, and
/// [`replace_binding`] names it as a run input.
fn inline_value(binding: &str) -> Result<Option<InputValue>> {
    let parsed: toml::Value = toml::from_str(&format!("binding = {binding}"))?;
    let Some(external) = parsed["binding"].get("external") else {
        return Ok(None);
    };
    let text = |key: &str| {
        external
            .get(key)
            .and_then(toml::Value::as_str)
            .map(String::from)
    };
    Ok(Some(InputValue {
        path: text("path").context("an inline value has no path")?,
        index_path: text("index_path"),
        commitment: text("commitment").context("an inline value has no commitment")?,
    }))
}

/// The run input this table binds `key` to, by name.
fn bound_input(pipeline: &str, table: &str, key: &str) -> Result<String> {
    let binding = binding_value(pipeline, table, key)?;
    let parsed: toml::Value = toml::from_str(&format!("binding = {binding}"))?;
    ensure!(
        parsed["binding"].get("index").is_none(),
        "`{table}` binds `{key}` to one value of a family"
    );
    parsed["binding"]
        .get("input")
        .and_then(toml::Value::as_str)
        .map(String::from)
        .with_context(|| format!("`{table}` binds `{key}` to no run input: {binding}"))
}

/// The file this table's `key` is given.
fn bound_value(pipeline: &str, table: &str, key: &str) -> Result<InputValue> {
    let input = bound_input(pipeline, table, key)?;
    PipelineManifest::parse(pipeline)?
        .values
        .get(&input)
        .and_then(|values| values.first())
        .cloned()
        .with_context(|| format!("the pipeline gives `{input}` no value"))
}

/// Whether a manifest table is this stage: the repeated entry of that name,
/// or the plain stage its range 0 is written out as.
fn is_stage(block: &[&str], stage: &str) -> bool {
    let name = block_name(block);
    name == stage || name == stage.replace("{j}", "0").replace("{k}", "0")
}

/// How this table binds `key`, as the manifest writes it.
fn binding_value(manifest: &str, table: &str, key: &str) -> Result<String> {
    let prefix = format!("inputs.{key} =");
    manifest_blocks(manifest)
        .iter()
        .filter(|block| block_name(block) == table)
        .flatten()
        .find_map(|line| line.trim_start().strip_prefix(&prefix))
        .map(|value| value.trim().to_string())
        .with_context(|| format!("no table `{table}` binds `{key}`"))
}

/// The manifest with `key`'s binding replaced in every block of this stage.
/// A value stated inline is given as a run input of its own.
fn replace_binding(manifest: &str, stage: &str, key: &str, value: &str) -> Result<String> {
    if let Some(value) = inline_value(value)? {
        let (manifest, input) = with_values(manifest, vec![value])?;
        let line = format!("inputs.{key} = {{ input = \"{input}\" }}");
        return replace_binding_line(&manifest, stage, key, &line);
    }
    let line = format!("inputs.{key} = {value}");
    replace_binding_line(manifest, stage, key, &line)
}

fn replace_binding_line(manifest: &str, stage: &str, key: &str, line: &str) -> Result<String> {
    let prefix = format!("inputs.{key} =");
    let mut replaced = 0;
    let mut out = Vec::new();
    for block in manifest_blocks(manifest) {
        let matches = is_stage(&block, stage);
        for &original in &block {
            if matches && original.trim_start().starts_with(&prefix) {
                replaced += 1;
                out.push(line);
            } else {
                out.push(original);
            }
        }
    }
    ensure!(replaced > 0, "no stage `{stage}` binds `{key}`");
    Ok(out.join("\n") + "\n")
}

/// The manifest with this stage's `key` given what another run gives it: the
/// other run's value of the input the stage binds, as an input of its own, so
/// no other stage is given it.
fn take_binding(manifest: &str, other: &str, stage: &str, key: &str) -> Result<String> {
    let table = manifest_blocks(manifest)
        .iter()
        .find(|block| is_stage(block, stage))
        .map(|block| block_name(block))
        .with_context(|| format!("no stage `{stage}`"))?;
    let input = bound_input(manifest, &table, key)?;
    let values = PipelineManifest::parse(other)?
        .values
        .get(&input)
        .cloned()
        .with_context(|| format!("the other run gives `{input}` no value"))?;
    let (manifest, input) = with_values(manifest, values)?;
    let line = format!("inputs.{key} = {{ input = \"{input}\" }}");
    replace_binding_line(&manifest, stage, key, &line)
}

/// The manifest with this run input's values taken from another run.
/// `header` names the input as its declaration does, `[pipeline.input.<name>]`.
fn take_table(manifest: &str, other: &str, header: &str) -> Result<String> {
    let name = header
        .strip_prefix("[pipeline.input.")
        .and_then(|name| name.strip_suffix(']'))
        .with_context(|| format!("{header} declares no run input"))?;
    let values = PipelineManifest::parse(other)?
        .values
        .get(name)
        .cloned()
        .with_context(|| format!("the other run gives `{name}` no value"))?;
    replace_values(manifest, name, values)
}

/// The pipeline with this run input given these values.
fn replace_values(pipeline: &str, name: &str, values: Vec<InputValue>) -> Result<String> {
    let header = format!("[input.{name}]");
    let table = pipeline_manifest::render_inputs(&BTreeMap::from([(name.to_string(), values)]));
    let mut replaced = 0;
    let mut out = String::new();
    for block in manifest_blocks(pipeline) {
        if block[0].trim() == header {
            replaced += 1;
            out.push_str(&table);
        } else {
            out.push_str(&(block.join("\n") + "\n"));
        }
    }
    ensure!(
        replaced == 1,
        "the pipeline gives `{name}` {replaced} tables of values"
    );
    Ok(out)
}

/// The manifest with layers 0 and 1 of the PLE table exchanged, weights and
/// commitments together, so each file still proves what the table says.
fn swapped_ple(scenario: &Scenario, manifest: &str) -> Result<String> {
    let model_dir = scenario
        .model_path
        .parent()
        .context("model manifest has no parent directory")?;
    let source = model_dir.join("raster/prefill-prepare-aux");
    let target = scenario.dir.join("swapped-ple/weights");
    fs::create_dir_all(&target)?;
    for layer in 0..scenario.model.shape.num_hidden_layers() {
        let read_as = match layer {
            0 => 1,
            1 => 0,
            other => other,
        };
        for extension in ["rastered", "rindex"] {
            fs::copy(
                source.join(format!("layer{read_as}.{extension}")),
                target.join(format!("layer{layer}.{extension}")),
            )?;
        }
    }
    // Each layer's entry names the file that now holds the other's weights,
    // with the commitment of what it holds.
    let honest = PipelineManifest::parse(manifest)?
        .values
        .get("aux_layer")
        .cloned()
        .context("the pipeline gives the PLE layers no values")?;
    let values = (0..honest.len())
        .map(|layer| {
            let read_as = match layer {
                0 => 1,
                1 => 0,
                other => other,
            };
            let file = |extension: &str| {
                target
                    .join(format!("layer{layer}.{extension}"))
                    .to_string_lossy()
                    .into_owned()
            };
            InputValue {
                path: file("rastered"),
                index_path: Some(file("rindex")),
                commitment: honest[read_as].commitment.clone(),
            }
        })
        .collect();
    let _ = source;
    replace_values(manifest, "aux_layer", values)
}

/// Change all complete buckets without changing any matching rule. This tests
/// membership even when the numerical/tokenization result happens to be equal.
fn tokenizer_substitution_binding(manifest: &str, dir: &Path) -> Result<String> {
    use sequence_check::prompt::{BpeMerge, PromptTokenizer, TokenEntry};
    let bound = bound_value(manifest, "prompt_bind_p{j}", "tokenizer")?;
    let data = Path::new(&bound.path);
    let index_path = bound.index_path.context("missing tokenizer index")?;
    let index = Path::new(&index_path);
    ensure!(
        data.is_absolute() && index.is_absolute(),
        "mutation fixture paths must be absolute"
    );
    let value =
        raster_runtime::read_raster_value(data, index, &raster_runtime::ReadLimits::unbounded())?;
    let mut tokenizer: PromptTokenizer =
        serde_json::from_value(super::compare::value_json(&value)?)?;
    for bucket in tokenizer.vocab_buckets.iter_mut() {
        let mut entries = bucket.entries.as_slice().to_vec();
        entries.push(TokenEntry {
            token: "\0iris-model-substitution".into(),
            id: u32::MAX,
        });
        bucket.entries = entries.into();
    }
    for bucket in tokenizer.merge_buckets.iter_mut() {
        let mut rules = bucket.rules.as_slice().to_vec();
        rules.push(BpeMerge {
            left: "\0iris-model-substitution".into(),
            right: "\0iris-model-substitution".into(),
            merged: "\0iris-model-substitution".into(),
            rank: u32::MAX,
        });
        bucket.rules = rules.into();
    }
    fs::create_dir_all(dir)?;
    let data = dir.join("tokenizer.rastered");
    let index = dir.join("tokenizer.rindex");
    let root = raster::write_raster_files(&tokenizer, &data, &index)?;
    Ok(format!(
        "{{ external = {{ path = {}, index_path = {}, commitment = {} }} }}",
        serde_json::to_string(&data)?,
        serde_json::to_string(&index)?,
        serde_json::to_string(&root)?
    ))
}

/// Change every entry, including hidden text, so every consumed token tests
/// membership. Changes confined to unread entries need not alter execution.
fn decoder_substitution_manifests(manifest: &str, dir: &Path) -> Result<(String, String)> {
    let bound = bound_value(manifest, "check_c0", "decoder")?;
    let data = Path::new(&bound.path);
    let index_path = bound.index_path.context("missing decoder index")?;
    let index = Path::new(&index_path);
    ensure!(
        data.is_absolute() && index.is_absolute(),
        "mutation fixture paths must be absolute"
    );
    let artifact =
        raster_runtime::read_raster_value(data, index, &raster_runtime::ReadLimits::unbounded())?;
    let table: sequence_check::input::DecoderTable =
        serde_json::from_value(super::compare::value_json(&artifact)?)?;
    let tokens = table
        .tokens
        .iter()
        .cloned()
        .map(|mut token| {
            token.token.push_str("model-identity-substitution");
            token
        })
        .collect::<Vec<_>>();
    let table = sequence_check::input::DecoderTable {
        tokens: tokens.into(),
    };
    let witness = sequence_check::decoder_witness(&table).map_err(|f| anyhow::anyhow!("{f:?}"))?;
    fs::create_dir_all(dir)?;
    let binding = |name: &str, root: String| -> Result<String> {
        Ok(format!(
            "{{ external = {{ path = {}, index_path = {}, commitment = {} }} }}",
            serde_json::to_string(&dir.join(format!("{name}.rastered")))?,
            serde_json::to_string(&dir.join(format!("{name}.rindex")))?,
            serde_json::to_string(&root)?
        ))
    };
    let decoder_root = raster::write_raster_files(
        &table,
        &dir.join("decoder.rastered"),
        &dir.join("decoder.rindex"),
    )?;
    let witness_root = raster::write_raster_files(
        &witness,
        &dir.join("witness.rastered"),
        &dir.join("witness.rindex"),
    )?;
    let changed = replace_binding(
        manifest,
        "check_c{k}",
        "decoder",
        &binding("decoder", decoder_root)?,
    )?;
    let changed_proof = replace_binding(
        &changed,
        "check_c{k}",
        "witness",
        &binding("witness", witness_root)?,
    )?;
    Ok((changed, changed_proof))
}

fn expect_semantic_rejection(scenario: &Scenario, name: &str, manifest: &str) -> Result<Value> {
    replay_semantic_rejection(
        scenario.root,
        scenario.dir.join(name),
        scenario.exe,
        scenario.raster,
        &scenario.model.model_id,
        name,
        manifest,
    )
}

fn replay_semantic_rejection(
    root: &Path,
    dir: PathBuf,
    exe: &Path,
    raster: &Path,
    expected_model_id: &str,
    name: &str,
    manifest: &str,
) -> Result<Value> {
    fs::create_dir_all(&dir)?;
    let manifest_path = dir.join("Raster.toml");
    write_pipeline(&manifest_path, manifest)?;
    let native = CheckpointedInferenceExecutor.run(CheckpointedInferenceConfig {
        base_dir: dir.clone(),
        manifest_path: manifest_path.clone(),
        current_exe: exe.to_path_buf(),
        native_stage_backend: NativeStageBackend::InProcess,
        parity_policy: ParityPolicy::Skip,
    })?;
    let raster_dir = dir.join("raster");
    fs::create_dir(&raster_dir)?;
    let run = super::raster_pipeline_run(raster, root, &manifest_path, &raster_dir)?;
    logged(run, &dir.join("raster.log"))?;
    let order =
        procedure_definition::read_stage_order(&raster_dir)?.context("missing stage inventory")?;
    let raster_outputs = super::read_boundaries(&raster_dir, &order, false)?;
    let native_outputs = super::read_boundaries(&native.pipeline_dir, &order, false)?;
    for stage in &order {
        super::compare(stage, &raster_outputs[stage], &native_outputs[stage])?;
    }
    let result = native
        .results
        .into_iter()
        .next()
        .context("missing final record")?;
    ensure!(
        result.model_id == expected_model_id,
        "substitution replaced the statement model ID"
    );
    ensure!(
        result.model_fault != 0,
        "substitution produced a clean model/execution binding verdict"
    );
    let rejection = blockchain_host::challenge::claimed_output_rejection(Some(&result))?
        .context("matching dishonest execution was accepted")?;
    ensure!(!rejection.is_empty(), "missing semantic rejection");
    Ok(
        json!({"name": name, "matching_checkpoints": order.len(), "model_fault": result.model_fault, "rejected": true}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires retained three-path parity fixtures; set IWEBS_PARITY_RUN"]
    fn decoder_self_replay_rejects_matching_dishonest_execution() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .canonicalize()
            .unwrap();
        let base = std::path::PathBuf::from(
            std::env::var_os("IWEBS_PARITY_RUN").expect("set IWEBS_PARITY_RUN"),
        );
        let model: inference_manifest::ModelManifest = procedure_definition::read_json(
            &base.join("model-artifacts/parity-gemma/manifest.json"),
        )
        .unwrap();
        let challenges = base.join("over-window/challenges");
        let changed =
            super::super::run_pipeline_text(&challenges.join("other-decoder/Raster.toml")).unwrap();
        let (changed, changed_proof) = super::decoder_substitution_manifests(
            &changed,
            &base.join(format!("decoder-mutation-inputs-{}", std::process::id())),
        )
        .unwrap();
        let cases = [
            ("decoder-self-replay", changed),
            ("decoder-and-proof-self-replay", changed_proof),
        ];
        for (name, manifest) in cases {
            let dir = base.join(format!("{name}-{}", std::process::id()));
            let result = super::replay_semantic_rejection(
                &root,
                dir,
                &root.join("target/release/iwebs"),
                &root.join("target/parity-tools/release/cargo-raster"),
                &model.model_id,
                name,
                &manifest,
            )
            .unwrap();
            assert_eq!(result["rejected"], true);
        }
    }

    #[test]
    #[ignore = "replays retained pipeline attacks through native and Raster; set IWEBS_PARITY_RUN"]
    fn pipeline_wiring_self_replays_reject_matching_execution() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .canonicalize()
            .unwrap();
        let base =
            PathBuf::from(std::env::var_os("IWEBS_PARITY_RUN").expect("set IWEBS_PARITY_RUN"));
        let model: ModelManifest =
            read_json(&base.join("model-artifacts/parity-gemma/manifest.json")).unwrap();
        for case in [
            "repeated-context",
            "dropped-verdict",
            "first-prompt-context",
            "restarted-positions",
            "dropped-cache",
            "wrong-auxiliary-range",
            "stale-cache-range",
            "stale-predicting-row",
            "claim-embedding-reset",
        ] {
            let name = format!("{case}-self-replay");
            let manifest = super::super::run_pipeline_text(
                &base
                    .join("over-window/challenges")
                    .join(&name)
                    .join("Raster.toml"),
            )
            .unwrap();
            let result = replay_semantic_rejection(
                &root,
                base.join(format!("binding-{case}-{}", std::process::id())),
                &root.join("target/release/iwebs"),
                &root.join("target/parity-tools/release/cargo-raster"),
                &model.model_id,
                &name,
                &manifest,
            )
            .unwrap();
            assert_eq!(result["rejected"], true);
        }
    }

    #[test]
    #[ignore = "requires retained parity fixtures; set IWEBS_PARITY_RUN"]
    fn tokenizer_substitutions_touch_consumed_buckets() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .canonicalize()
            .unwrap();
        let base =
            PathBuf::from(std::env::var_os("IWEBS_PARITY_RUN").expect("set IWEBS_PARITY_RUN"))
                .canonicalize()
                .unwrap();
        let model: ModelManifest =
            read_json(&base.join("model-artifacts/parity-gemma/manifest.json")).unwrap();
        let runs = base.join("over-window/target/iwebs/runs");
        let prepared = fs::read_dir(runs).unwrap().next().unwrap().unwrap().path();
        let manifest = super::super::run_pipeline_text(&prepared.join("Raster.toml")).unwrap();
        let work = base.join(format!("sparse-tokenizer-native-{}", std::process::id()));
        let binding = tokenizer_substitution_binding(&manifest, &work.join("inputs")).unwrap();
        for (name, stage) in [("bind", "prompt_bind_p{j}"), ("check", "prompt_check_p{j}")] {
            let dir = work.join(name);
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("Raster.toml");
            write_pipeline(
                &path,
                &replace_binding(&manifest, stage, "tokenizer", &binding).unwrap(),
            )
            .unwrap();
            let run = CheckpointedInferenceExecutor
                .run(CheckpointedInferenceConfig {
                    base_dir: dir,
                    manifest_path: path,
                    current_exe: root.join("target/release/iwebs"),
                    native_stage_backend: NativeStageBackend::InProcess,
                    parity_policy: ParityPolicy::Skip,
                })
                .unwrap();
            let result = run.results.into_iter().next().unwrap();
            assert_eq!(result.model_id, model.model_id);
            assert_ne!(
                result.model_fault, 0,
                "{name} must consume a mutated bucket"
            );
        }
    }

    const MANIFEST: &str = r#"[pipeline]
name = "iwebs"

[pipeline.input.layers]
len = 2

[pipeline.input.weights]

[[pipeline.stage]]
name = "first"
project = "p"
inputs.value = { from = "source" }
inputs.weights = { input = "weights" }

[[pipeline.repeat]]
name = "more"
index = "j"
count = 2

  [[pipeline.repeat.stage]]
name = "later_{j}"
project = "p"
inputs.value = { from = "first" }
inputs.other = { from = "first" }
inputs.weights = { input = "weights" }

[input.layers]
values = [
  { path = "a/layer0.rastered", commitment = "one" },
  { path = "a/layer1.rastered", commitment = "two" },
]

[input.weights]
path = "a/weights.rastered"
commitment = "w"
"#;

    #[test]
    fn a_binding_changes_in_the_named_stage_only() {
        let changed =
            replace_binding(MANIFEST, "later_{j}", "value", r#"{ from = "source" }"#).unwrap();
        assert_eq!(
            changed,
            MANIFEST.replace(
                "name = \"later_{j}\"\nproject = \"p\"\ninputs.value = { from = \"first\" }",
                "name = \"later_{j}\"\nproject = \"p\"\ninputs.value = { from = \"source\" }"
            )
        );
        assert!(replace_binding(MANIFEST, "absent", "value", "{}").is_err());
        assert!(replace_binding(MANIFEST, "first", "absent", "{}").is_err());

        // A value stated inline is a run input of that stage alone.
        let given = replace_binding(
            MANIFEST,
            "later_{j}",
            "weights",
            r#"{ external = { path = "b/weights.rastered", commitment = "x" } }"#,
        )
        .unwrap();
        let parsed = PipelineManifest::parse(&given).unwrap();
        assert_eq!(parsed.values["lie_0"][0].commitment, "x");
        assert_eq!(parsed.values["weights"][0].commitment, "w");
        assert_eq!(
            bound_input(&given, "later_{j}", "weights").unwrap(),
            "lie_0"
        );
        assert_eq!(bound_input(&given, "first", "weights").unwrap(), "weights");
        assert_eq!(
            bound_value(&given, "later_{j}", "weights").unwrap().path,
            "b/weights.rastered"
        );
    }

    #[test]
    fn a_table_and_a_binding_come_from_the_other_manifest() {
        let other = MANIFEST
            .replace("a/layer", "b/layer")
            .replace("commitment = \"w\"", "commitment = \"v\"");
        let table = take_table(MANIFEST, &other, "[pipeline.input.layers]").unwrap();
        let parsed = PipelineManifest::parse(&table).unwrap();
        assert_eq!(parsed.values["layers"][1].path, "b/layer1.rastered");
        assert_eq!(parsed.values["weights"][0].commitment, "w");

        // One stage is given the other run's value, and no other stage is.
        let binding = take_binding(MANIFEST, &other, "first", "weights").unwrap();
        let parsed = PipelineManifest::parse(&binding).unwrap();
        assert_eq!(
            bound_value(&binding, "first", "weights")
                .unwrap()
                .commitment,
            "v"
        );
        assert_eq!(
            bound_value(&binding, "later_{j}", "weights")
                .unwrap()
                .commitment,
            "w"
        );
        assert_eq!(parsed.values["weights"][0].commitment, "w");
    }

    #[test]
    fn every_tensor_changes_by_one_bit() {
        // Two tensors: header, then name, rank, dims, count, width, payload
        // length and row mass, padded to a 64-byte offset.
        let mut bytes = b"DNWGTV0\0".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(1_u32.to_le_bytes());
        bytes.extend(2_u64.to_le_bytes());
        for name in ["a", "bc"] {
            bytes.extend((name.len() as u32).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend(1_u32.to_le_bytes());
            bytes.extend(8_u64.to_le_bytes());
            bytes.extend(8_u64.to_le_bytes());
            bytes.extend(16_u32.to_le_bytes());
            bytes.extend(16_u64.to_le_bytes());
            bytes.extend(0_u64.to_le_bytes());
            bytes.resize(bytes.len().next_multiple_of(64), 0);
            bytes.extend([0_u8; 16]);
        }
        let original = bytes.clone();
        change_every_tensor(&mut bytes).unwrap();
        let changed: Vec<usize> = (0..bytes.len())
            .filter(|&i| bytes[i] != original[i])
            .collect();
        assert_eq!(changed.len(), 2);
        for at in changed {
            assert_eq!(bytes[at] ^ original[at], 1);
            assert_eq!(at % 64, 8);
        }
        bytes.push(0);
        assert!(change_every_tensor(&mut bytes).is_err());
    }
}

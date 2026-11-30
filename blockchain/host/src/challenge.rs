use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use procedure_pipeline::pipeline_runner::NativeStageBackend;
use procedure_pipeline::{CheckpointHashChallengeConfig, CheckpointedInferenceExecutor};

use blockchain_rules::{
    read_challenge_bundle, read_claim_bundle, write_challenge_artifacts, ChallengeBundle,
    ChallengeSourcePath, ReplayPackage,
};
use procedure_definition::pipeline_manifest::{self, PipelineManifest};
use procedure_definition::{
    read_checkpoint_hashes, write_checkpoint_list_artifact, Case, CheckpointList, Divergence,
    PreparedRun, Specification, CASE_TOML,
};
use raster_core::pipeline_structure::commitment::{PipelineClaim, StageCheckpoint};
use raster_runtime::{read_raster_artifact_from_bytes, ReadLimits};

use crate::raster_json::value_json;
pub use procedure_definition::divergence::locate_divergence;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChallengeInput {
    /// A claim's checkpoint list, with the bundle of the claimer's own build
    /// beside it for the run it was built from. Both are read from the
    /// claimer's directory, so this is for a test that has one: a challenger
    /// of a submitted claim starts from [`ChallengeInput::Posted`].
    CheckpointHashes {
        claim_context_path: PathBuf,
        checkpoint_hashes_path: PathBuf,
    },
    /// A submitted claim as `iwebs claim fetch` read it back from the layer:
    /// its `claim_submission.json`, with its `checkpoints.txt` and the inputs
    /// its run was given beside it. Nothing of the claimer's own run is read,
    /// and none of its checkpoints: a challenger sees their hashes. Every
    /// stage is run on the inputs the pipeline gives it, each of which the
    /// claim posted, the procedure pins or an earlier stage made, under the
    /// challenger's own specification and the `case.toml` that `claim fetch`
    /// wrote there. The first stage whose checkpoint here does not hash to
    /// the claim's is the one to challenge, with this run's own checkpoint
    /// of it.
    Posted { submission_path: PathBuf },
}

#[derive(Debug, Clone)]
pub struct ChallengeBuildOptions {
    pub base_dir: PathBuf,
    pub specification_path: PathBuf,
    pub current_exe: PathBuf,
    pub native_stage_backend: NativeStageBackend,
    pub input: ChallengeInput,
    /// The output ids the challenger's own native run of the fetched case produced,
    /// taken in place of running it again. Not used for a posted claim: its
    /// stages are run on the ids the claim posted, and the checks say whether
    /// they are the greedy output.
    pub native_output_ids: Option<Vec<u32>>,
    /// For a posted claim whose header Raster's checks fault, with every
    /// checkpoint it reads being this run's own: prove the fault and wrap
    /// the proof for a contract.
    pub prove_wiring: bool,
    /// For a posted claim whose defender showed its checkpoint of the stage
    /// this run first differs at: a directory that holds that checkpoint, in
    /// a `checkpoint_list.json`, and its input list. Raster's checks are
    /// given it, held to the claim's hash, in place of a replay of the
    /// stage.
    pub shown: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChallengeBuildResult {
    pub outcome: ChallengeBuildOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChallengeBuildOutcome {
    /// Raster's checks find a fault of the posted claim that a challenger
    /// proves from the claim's header and from checkpoints that are its
    /// own: a list of stages that is not the pipeline's, or a result that is
    /// not the result stage's. The claim is void by that proof, so nothing
    /// is challenged.
    WiringFault {
        /// What Raster's checks found, in their words.
        found: String,
        /// The checkpoint it is about and its stage, when it is about one.
        checkpoint: Option<(u32, String)>,
        /// Whether Raster's check program proves it. An input list nobody can
        /// read has no proof: a contract voids such a claim by its own rule.
        provable: bool,
        /// The wrapped proof, when it was asked for.
        proof_path: Option<PathBuf>,
    },
    NoDivergence {
        claimed_reference_path: PathBuf,
        recomputed_list_path: PathBuf,
        recomputed_pipeline_dir: PathBuf,
    },
    /// Every checkpoint matched, but the claim's own final record refutes it.
    ClaimedOutputRejected {
        reason: String,
        claimed_reference_path: PathBuf,
        recomputed_list_path: PathBuf,
        recomputed_pipeline_dir: PathBuf,
    },
    DivergenceBuilt {
        divergence: Divergence,
        divergence_path: PathBuf,
        replay_package: ReplayPackage,
        replay_package_path: PathBuf,
        challenge_trace_path: PathBuf,
        challenge_bundle_path: PathBuf,
        challenge_bundle: ChallengeBundle,
    },
}

pub fn build_challenge(options: ChallengeBuildOptions) -> Result<ChallengeBuildResult> {
    let checkpoint_list_started = Instant::now();
    challenge_progress("checkpoint-list", None, None)?;
    let claimed_input = load_claimed_input(&options.input)?;
    let (manifest_path, prepared_run) = challenge_run(&options, &claimed_input)?;
    // A posted claim's header is held to the pipeline before anything is
    // run: a list of stages that is not the pipeline's has no stage to
    // compare a run of this pipeline with.
    let posted = match &options.input {
        ChallengeInput::Posted { submission_path } => Some(submission_path.as_path()),
        _ => None,
    };
    if let Some(submission_path) = posted {
        let fault = judge_wiring(
            &manifest_path,
            submission_path,
            &options.specification_path,
            None,
            options.prove_wiring,
        )?;
        if let Some(outcome) = fault {
            return Ok(ChallengeBuildResult { outcome });
        }
    }
    let executor = CheckpointedInferenceExecutor;
    let recomputed = executor.run_until_hash_divergence(CheckpointHashChallengeConfig {
        base_dir: options.base_dir.clone(),
        manifest_path: manifest_path.clone(),
        current_exe: options.current_exe.clone(),
        native_stage_backend: options.native_stage_backend,
        claimed_hashes_path: claimed_input.hashes_path.clone(),
        claimed_hashes: claimed_input.hashes.clone(),
    })?;
    let (recomputed_pipeline_dir, recomputed_list, divergence, results, consensus) = (
        recomputed.pipeline_dir,
        recomputed.recomputed_list,
        recomputed.divergence,
        recomputed.results,
        recomputed.consensus,
    );
    let recomputed_list_path =
        write_checkpoint_list_artifact(&recomputed_pipeline_dir, &recomputed_list)?;
    let checkpoint_list_duration = checkpoint_list_started.elapsed();

    let Some(divergence) = divergence else {
        // Every checkpoint here hashes to the claim's, so the claim's
        // checkpoints are this run's own, and Raster's checks read them: a
        // result that is not the result stage's is void by their proof.
        if let Some(submission_path) = posted {
            let fault = judge_wiring(
                &manifest_path,
                submission_path,
                &options.specification_path,
                Some((&recomputed_list, &recomputed_pipeline_dir)),
                options.prove_wiring,
            )?;
            if let Some(outcome) = fault {
                return Ok(ChallengeBuildResult { outcome });
            }
        }
        // There is no stage to dispute. A claim can
        // still be refuted by its own final record: honest execution over
        // non-greedy ids commits a non-zero verdict.
        if let Some(prepared_run) = &prepared_run {
            // A claim of several inferences is refuted by any one's record.
            let rejection =
                claimed_outputs_rejection(prepared_run.procedure_kind, &results, consensus)?;
            if let Some(reason) = rejection {
                return Ok(ChallengeBuildResult {
                    outcome: ChallengeBuildOutcome::ClaimedOutputRejected {
                        reason,
                        claimed_reference_path: claimed_input.hashes_path.clone(),
                        recomputed_list_path,
                        recomputed_pipeline_dir,
                    },
                });
            }
        }
        return Ok(ChallengeBuildResult {
            outcome: ChallengeBuildOutcome::NoDivergence {
                claimed_reference_path: claimed_input.hashes_path.clone(),
                recomputed_list_path,
                recomputed_pipeline_dir,
            },
        });
    };

    let recomputed_checkpoint = divergence.recomputed.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "cannot build a Raster challenge for `{}` because the recomputed checkpoint list has no matching checkpoint",
            divergence.stage
        )
    })?;
    if recomputed_checkpoint.stage != divergence.stage {
        bail!(
            "cannot build a Raster challenge for stage-name divergence: claimed `{}`, recomputed `{}`",
            divergence.stage,
            recomputed_checkpoint.stage
        );
    }

    // A defender showed the claim's checkpoint of the stage: it is one
    // anybody can open now, and Raster's checks are given it.
    if let (Some(submission_path), Some(shown_dir)) = (posted, &options.shown) {
        let outcome = judge_shown(
            &manifest_path,
            submission_path,
            &options.specification_path,
            &claimed_input.hashes,
            (&recomputed_list, &recomputed_pipeline_dir),
            divergence.checkpoint_index,
            shown_dir,
            options.prove_wiring,
        )?;
        return Ok(ChallengeBuildResult { outcome });
    }

    // The challenge states this run's own checkpoint of the stage. Whether
    // the claim's differs in its program, its inputs or its output is not
    // known here, and is the claim's defender's to answer.
    let challenge_dir = recomputed_pipeline_dir
        .join("challenge")
        .join(sanitize_stage_name(&divergence.stage));
    let replay_run_dir = challenge_dir.join("raster-replay");
    println!("stage to replay: {}", divergence.stage);
    challenge_progress("replay-preparing", Some(checkpoint_list_duration), None)?;
    seed_replay_directory(
        &recomputed_pipeline_dir,
        &recomputed_list,
        divergence.checkpoint_index,
        &replay_run_dir,
    )?;
    let raster_replay_started = Instant::now();
    challenge_progress("raster-replay", Some(checkpoint_list_duration), None)?;
    let replay_package = run_raster_replay(
        &options.base_dir,
        &manifest_path,
        &recomputed_list,
        &replay_run_dir,
        &divergence.stage,
    )?;
    let raster_replay_duration = raster_replay_started.elapsed();
    challenge_progress(
        "validating",
        Some(checkpoint_list_duration),
        Some(raster_replay_duration),
    )?;
    let (divergence_path, replay_package_path, challenge_trace_path, challenge_bundle_path) =
        write_challenge_artifacts(
            &challenge_dir,
            ChallengeSourcePath::CheckpointHashes(&claimed_input.hashes_path),
            &recomputed_list_path,
            &divergence,
            &replay_package,
        )?;
    procedure_definition::write_json(
        &challenge_dir.join("challenge_timings.json"),
        &serde_json::json!({
            "version": 1,
            "stage": divergence.stage,
            "checkpoint_index": divergence.checkpoint_index,
            "checkpoint_list_duration_ms": checkpoint_list_duration.as_secs_f64() * 1000.0,
            "raster_replay_duration_ms": raster_replay_duration.as_secs_f64() * 1000.0,
        }),
    )?;
    let challenge_bundle = read_challenge_bundle(&challenge_bundle_path)?;
    // The bundle retains the commitment and replay inputs/outputs. Fault proving
    // records its own execution; this successful challenge's raw trace is unused.

    Ok(ChallengeBuildResult {
        outcome: ChallengeBuildOutcome::DivergenceBuilt {
            divergence,
            divergence_path,
            replay_package,
            replay_package_path,
            challenge_trace_path,
            challenge_bundle_path,
            challenge_bundle,
        },
    })
}

/// The file a wrapped wiring proof is written to, beside the run's manifest,
/// and the file that says what it proves.
pub const WIRING_PROOF: &str = "wiring_proof.bin";
pub const WIRING_PROOF_JSON: &str = "wiring_proof.json";

/// Hold a posted claim to the pipeline's structure with Raster's checks, and
/// say what they find: nothing, or the outcome the build ends in. `own` is
/// this run's checkpoints and the directory its stages are in, once every
/// one of them hashes to the claim's: then the claim's checkpoints are
/// these, and the checks read them. With none, only the claim's header is
/// read. With `prove`, a fault is proven with Raster's check program and the
/// wrapped proof is written beside the run's manifest.
fn judge_wiring(
    run_manifest_path: &Path,
    submission_path: &Path,
    specification_path: &Path,
    own: Option<(&CheckpointList, &Path)>,
    prove: bool,
) -> Result<Option<ChallengeBuildOutcome>> {
    use crate::wiring::Wiring;

    let submission: blockchain_rules::checks::ClaimSubmission =
        procedure_definition::read_json(submission_path)?;
    let procedure = crate::claim_check::spec_procedure(specification_path, None)?;
    let wiring = match own {
        Some((list, dir)) => Wiring::read(run_manifest_path, &submission, &procedure, list, dir)?,
        None => Wiring::read_header(run_manifest_path, &submission, &procedure)?,
    };
    let Some(found) = wiring.first()? else {
        if own.is_some() {
            println!("wiring: no fault");
        }
        return Ok(None);
    };
    let checkpoint = found.checkpoint().and_then(|checkpoint| {
        let (list, _) = own?;
        Some((
            checkpoint,
            list.checkpoints.get(checkpoint as usize)?.stage.clone(),
        ))
    });
    wiring_outcome(&wiring, found, checkpoint, run_manifest_path, prove).map(Some)
}

/// Hold the checkpoint a defender showed for stage `index` to the pipeline's
/// structure, and say what Raster's checks find wrong with it. The claim is
/// read as a challenger holds it: its hashes, this run's own checkpoints
/// before the stage, which hash to the claim's, and the one shown.
#[allow(clippy::too_many_arguments)]
fn judge_shown(
    run_manifest_path: &Path,
    submission_path: &Path,
    specification_path: &Path,
    hashes: &[String],
    own: (&CheckpointList, &Path),
    index: usize,
    shown_dir: &Path,
    prove: bool,
) -> Result<ChallengeBuildOutcome> {
    use crate::posted::{stage_dir_name, INPUT_MANIFEST_JSON};
    use crate::wiring::Wiring;

    let shown_list = procedure_definition::read_checkpoint_list(
        &shown_dir.join(procedure_definition::CHECKPOINT_LIST_JSON),
    )?;
    let shown = shown_list
        .checkpoints
        .get(index)
        .with_context(|| format!("{} holds no checkpoint {index}", shown_dir.display()))?;
    let list_path = shown_dir
        .join(stage_dir_name(&shown.stage)?)
        .join(INPUT_MANIFEST_JSON);
    let input_list =
        fs::read(&list_path).with_context(|| format!("failed to read {}", list_path.display()))?;
    let submission: blockchain_rules::checks::ClaimSubmission =
        procedure_definition::read_json(submission_path)?;
    let procedure = crate::claim_check::spec_procedure(specification_path, None)?;
    let (own_list, own_dir) = own;
    let mut known: Vec<(u32, &procedure_definition::Checkpoint)> = own_list
        .checkpoints
        .iter()
        .take(index)
        .enumerate()
        .map(|(position, checkpoint)| (position as u32, checkpoint))
        .collect();
    known.push((index as u32, shown));
    let wiring = Wiring::read_known(
        run_manifest_path,
        &submission,
        &procedure,
        hashes,
        &known,
        own_dir,
    )?
    .with_input_list(index as u32, &input_list);
    let Some(found) = wiring.stage(index as u32)? else {
        bail!(
            "the checkpoint shown for stage {index} (`{}`) is linked as the pipeline links it: \
             nothing voids the claim on it",
            shown.stage
        );
    };
    wiring_outcome(
        &wiring,
        found,
        Some((index as u32, shown.stage.clone())),
        run_manifest_path,
        prove,
    )
}

/// Report what Raster's checks found, and with `prove` prove it with
/// Raster's check program and write the wrapped proof beside the run's
/// manifest.
fn wiring_outcome(
    wiring: &crate::wiring::Wiring,
    found: crate::wiring::Found,
    checkpoint: Option<(u32, String)>,
    run_manifest_path: &Path,
    prove: bool,
) -> Result<ChallengeBuildOutcome> {
    use crate::wiring::Found;

    match &checkpoint {
        Some((checkpoint, stage)) => {
            println!("wiring fault at checkpoint {checkpoint} (`{stage}`): {found}")
        }
        None => println!("wiring fault: {found}"),
    }
    let outcome = |provable, proof_path| {
        Ok(ChallengeBuildOutcome::WiringFault {
            found: found.to_string(),
            checkpoint: checkpoint.clone(),
            provable,
            proof_path,
        })
    };
    let Found::Fault { scope, .. } = found.clone() else {
        // A list nobody can read has no proof: a contract voids the claim by
        // its own rule.
        return outcome(false, None);
    };
    if !prove {
        return outcome(true, None);
    }
    let started = Instant::now();
    let proven = wiring.prove(scope)?;
    let duration = started.elapsed();
    let dir = run_manifest_path
        .parent()
        .context("the run's manifest has no parent directory")?;
    let proof = postcard::to_allocvec(&proven.receipt).context("failed to encode the proof")?;
    let proof_path = dir.join(WIRING_PROOF);
    fs::write(&proof_path, &proof)
        .with_context(|| format!("failed to write {}", proof_path.display()))?;
    procedure_definition::write_json(
        &dir.join(WIRING_PROOF_JSON),
        &serde_json::json!({
            "version": 1,
            "fault": proven.journal.fault.to_string(),
            "claim_digest": hex::encode(proven.journal.claim_digest),
            "structure_digest": hex::encode(proven.journal.structure_digest),
            "check_image_id": hex::encode(raster_prover::pipeline_check::pipeline_check_guest_image_id()),
            "journal": hex::encode(&proven.receipt.journal.bytes),
            "proof_bytes": proof.len(),
            "proof_seal_bytes": proven.receipt.seal_size(),
            "duration_ms": duration.as_secs_f64() * 1000.0,
        }),
    )?;
    println!(
        "wiring proof: {} ({:.1}s)",
        proof_path.display(),
        duration.as_secs_f64()
    );
    outcome(true, Some(proof_path))
}

fn challenge_progress(
    phase: &str,
    checkpoint_list_duration: Option<Duration>,
    raster_replay_duration: Option<Duration>,
) -> Result<()> {
    let progress = serde_json::json!({
        "version": 1,
        "phase": phase,
        "started_at_ms": SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis(),
        "checkpoint_list_duration_ms": checkpoint_list_duration.map(|d| d.as_secs_f64() * 1000.0),
        "raster_replay_duration_ms": raster_replay_duration.map(|d| d.as_secs_f64() * 1000.0),
    });
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "IWEBS_CHALLENGE_PROGRESS {progress}")?;
    stdout.flush()?;
    Ok(())
}

/// The manifest a challenger recomputes, and the run a clean recomputation
/// judges the claim by.
fn challenge_run(
    options: &ChallengeBuildOptions,
    claimed: &ClaimedInput,
) -> Result<(PathBuf, Option<PreparedRun>)> {
    let specification_path = resolve_bundle_path(&options.base_dir, &options.specification_path);
    if let Some(prepared) = &claimed.prepared_run {
        let rebuilt = rebuild_teacher_forced_run(options, prepared)?;
        return Ok((rebuilt.manifest_path, Some(rebuilt.prepared_run)));
    }

    let build = crate::claim::ClaimBuildOptions {
        base_dir: options.base_dir.clone(),
        specification_path,
        case_path: None,
        current_exe: options.current_exe.clone(),
        native_stage_backend: options.native_stage_backend,
        claimed_token_ids: None,
        native_output_ids: options.native_output_ids.clone(),
        claimer: None,
    };
    let ChallengeInput::Posted { submission_path } = &options.input else {
        // The other input is a claimer's own build, which is read with its
        // prepared run and has returned above.
        bail!("the claim to challenge carries no prepared run")
    };
    // The run is on the inputs the claim posted: every stage is given what
    // the claimer's was. A run on inputs prepared here would differ from a
    // lying claim at the stage whose input the claimer changed, and a replay
    // of that stage on other inputs than the claimer's disputes nothing the
    // claimer did.
    let claim_dir = submission_path
        .parent()
        .context("the claim submission has no parent directory")?;
    let posted = crate::run_inputs::load(claim_dir).with_context(|| {
        format!(
            "{} holds no inputs of the claim's run: challenge the directory `iwebs claim fetch` \
             wrote",
            claim_dir.display()
        )
    })?;
    // The case is the one `claim fetch` wrote beside the posted inputs: the
    // claim's own prompt, or the documents it posted.
    let prepared = crate::claim::prepare_posted_run(
        &crate::claim::ClaimBuildOptions {
            case_path: Some(claim_dir.join(CASE_TOML)),
            native_output_ids: None,
            ..build
        },
        &posted,
    )?;
    // A posted claim is a claim: with no checkpoint to dispute it is judged
    // by its own final record.
    Ok((prepared.manifest_path, Some(prepared.prepared_run)))
}

/// Prepares the claim's prompt, token budget and claimed ids from the model the
/// challenger's `--specification` names, using the challenger's own template.
///
/// Recomputing the claimer's manifest would rerun the claimer's model and agree
/// with it. Preparing this run instead means a claim that used other weights, a
/// different cut or a different procedure differs at a stage's committed
/// inputs, which is a divergence to replay. Nothing from the claim beyond those
/// three things reaches the run, and none of them can stop the challenge.
fn rebuild_teacher_forced_run(
    options: &ChallengeBuildOptions,
    frozen: &PreparedRun,
) -> Result<crate::claim::PreparedPipelineRun> {
    let specification_path = resolve_bundle_path(&options.base_dir, &options.specification_path);
    let selected = procedure_definition::read_specification(&specification_path)?;
    // A challenger rebuilds the claim's own arrangement of stages, so its
    // specification has to name the procedure kind the claim is of.
    anyhow::ensure!(
        selected.procedure_kind == frozen.procedure_kind,
        "the claim is of the `{}` procedure kind, but --specification names `{}`",
        frozen.procedure_kind,
        selected.procedure_kind
    );
    let frozen_manifest = frozen
        .run_manifest_path
        .as_ref()
        .context("prepared run has no run_manifest_path")?;
    // The run's own text, source record and forms are in its first
    // inference.
    let claimed = frozen.first()?;
    // The claim's text is taken as given: its source record and forms are
    // handed over below, and no source is read again. The relay's recipe is
    // the challenger's own, as its models are: a claim that used another
    // differs at the relay stage's committed inputs.
    let specification = Specification {
        procedure_kind: frozen.procedure_kind,
        raw_prompt: frozen.raw_prompt,
        max_new_tokens: frozen.max_new_tokens,
        models: selected.models,
        source: None,
        forms: Vec::new(),
        relay: selected.relay,
    };
    let prompts: Vec<procedure_definition::PreparedPrompt> = frozen
        .inferences
        .iter()
        .map(|inference| inference.prompt.clone())
        .collect();
    let case = Case::of_prompt(claimed.prompt.resolved_prompt.clone());
    let ids = (0..frozen.inferences.len())
        .map(|inference| {
            frozen_claimed_ids(frozen_manifest, &frozen.procedure_kind.label(inference))
        })
        .collect::<Result<Vec<_>>>()?;
    let rebuilt = crate::claim::prepare_challenge_run(
        &crate::claim::ClaimBuildOptions {
            base_dir: options.base_dir.clone(),
            specification_path,
            case_path: None,
            current_exe: options.current_exe.clone(),
            native_stage_backend: options.native_stage_backend,
            claimed_token_ids: None,
            native_output_ids: None,
            claimer: None,
        },
        &specification,
        &case,
        claimed
            .prompt
            .source
            .as_ref()
            .zip(frozen.source_inputs.as_ref()),
        &claimed.prompt.forms,
        &ids,
        &prompts,
    )?;
    for (claimed, rebuilt) in frozen
        .inferences
        .iter()
        .zip(&rebuilt.prepared_run.inferences)
    {
        if rebuilt.model_id != claimed.model_id {
            eprintln!(
                "warning: the claim names model {}, but --specification names model {}; a divergence here means the claim did not run that model",
                claimed.model_id, rebuilt.model_id
            );
        }
    }
    Ok(rebuilt)
}

/// The claimed ids a frozen run binds for the inference with this label,
/// read from its inputs file and checked against its commitments.
fn frozen_claimed_ids(manifest_path: &Path, label: &str) -> Result<Vec<u32>> {
    let input_name = format!("{label}claimed_ids");
    let values = procedure_definition::pipeline_manifest::read_inputs(manifest_path)?;
    let ranges = values
        .get(&input_name)
        .with_context(|| format!("the frozen run gives no {input_name}"))?;
    let mut ids = Vec::new();
    for range in ranges {
        let path = PathBuf::from(&range.path);
        let bytes =
            fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let index_path = match &range.index_path {
            Some(index_path) => PathBuf::from(index_path),
            None => path.with_extension("rindex"),
        };
        let raster_index = fs::read(&index_path)
            .with_context(|| format!("failed to read {}", index_path.display()))?;
        let artifact =
            read_raster_artifact_from_bytes(&bytes, &raster_index, &ReadLimits::unbounded())?;
        if !artifact.roots_agree() || artifact.structural_root != range.commitment {
            bail!(
                "{} is not the claimed range the frozen run commits to",
                path.display()
            );
        }
        let range = value_json(&artifact.value)?;
        let range_ids = range["token_ids"]
            .as_array()
            .context("claimed range has no token ids")?;
        for id in range_ids {
            let id = id.as_u64().context("claimed id is not an integer")?;
            ids.push(u32::try_from(id).context("claimed id exceeds u32")?);
        }
    }
    Ok(ids)
}

/// The claim's checkpoint list, and the run the claimer built it from when
/// that is in hand.
struct ClaimedInput {
    hashes_path: PathBuf,
    hashes: Vec<String>,
    prepared_run: Option<PreparedRun>,
}

fn load_claimed_input(input: &ChallengeInput) -> Result<ClaimedInput> {
    match input {
        ChallengeInput::Posted { submission_path } => {
            let path = submission_path
                .parent()
                .context("the claim submission has no parent directory")?
                .join(procedure_definition::CHECKPOINTS_TXT);
            let hashes = read_checkpoint_hashes(&path)?;
            Ok(ClaimedInput {
                hashes_path: path,
                hashes,
                prepared_run: None,
            })
        }
        ChallengeInput::CheckpointHashes {
            claim_context_path,
            checkpoint_hashes_path,
        } => {
            let bundle = read_claim_bundle(claim_context_path)?;
            let bundle_dir = claim_context_path
                .parent()
                .ok_or_else(|| anyhow::anyhow!("claim context bundle has no parent directory"))?;
            let prepared_run = bundle
                .prepared_run_path
                .as_ref()
                .map(|path| read_prepared_run(&resolve_bundle_path(bundle_dir, path)))
                .transpose()?
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "claim context bundle has no prepared_run_path; rebuild the claim"
                    )
                })?;
            verify_prepared_run(&prepared_run)?;
            let hashes = read_checkpoint_hashes(checkpoint_hashes_path)?;
            Ok(ClaimedInput {
                hashes_path: checkpoint_hashes_path.clone(),
                hashes,
                prepared_run: Some(prepared_run),
            })
        }
    }
}

fn read_prepared_run(path: &Path) -> Result<PreparedRun> {
    let value: serde_json::Value = procedure_definition::read_json(path)?;
    if value["version"].as_u64() != Some(procedure_definition::PREPARED_RUN_VERSION as u64) {
        bail!("incompatible frozen prepared-run version: expected ranked-BPE version {}; preserve this claim and use its original implementation for replay", procedure_definition::PREPARED_RUN_VERSION);
    }
    serde_json::from_value(value).context("incompatible frozen ranked-BPE pieces")
}

/// A claim is recomputed from the challenger's own model, so the claimer's model
/// files are neither needed nor trusted here.
fn verify_prepared_run(prepared: &PreparedRun) -> Result<()> {
    if prepared.version != procedure_definition::PREPARED_RUN_VERSION {
        bail!(
            "incompatible frozen prepared-run version {}",
            prepared.version
        );
    }
    let manifest_path = prepared
        .run_manifest_path
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("prepared run has no run_manifest_path"))?;
    let manifest_sha256 = prepared
        .run_manifest_sha256
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("prepared run has no run_manifest_sha256"))?;
    verify_run_pipeline_sha256(manifest_path, manifest_sha256)
}

/// Hold a frozen run's pipeline, its manifest and its inputs file, to the
/// hash the claim fixed of them.
pub(crate) fn verify_run_pipeline_sha256(manifest_path: &Path, expected: &str) -> Result<()> {
    let found = procedure_definition::pipeline_manifest::run_pipeline_files_sha256(manifest_path)?;
    ensure!(
        found == expected,
        "frozen run pipeline hash mismatch for {}: expected {expected}, found {found}",
        manifest_path.display()
    );
    Ok(())
}

/// Why a claim whose every checkpoint matched is still rejected, if it is.
///
/// With no divergent stage to dispute, a claim stands or falls on its own
/// final record, in the order the pipeline established it: the prompt's
/// preparation, then the checks, the verdict, and the output's budget and EOS
/// rules. Every rule here reads only that record: a contract reading the same
/// committed output reaches the same answer.
///
/// Honest execution over non-greedy claimed ids publishes a non-zero verdict; a
/// claimer who wanted a clean one instead had to doctor a stage, which diverges
/// and is replayed rather than reaching this point.
pub fn claimed_output_rejection(
    final_result: Option<&procedure_definition::InferenceResult>,
) -> Result<Option<String>> {
    let result = final_result
        .context("recomputation produced no final output to check the claim against")?;
    Ok(final_record_rejection(result))
}

/// Why a claim of this procedure kind is refuted by the records a run of it
/// stated, if it is: a claim of several inferences is refuted by any one's
/// record, and the first found is named. An error when the run did not reach
/// every record the kind states.
pub fn claimed_outputs_rejection(
    procedure_kind: procedure_definition::ProcedureKind,
    results: &[procedure_definition::InferenceResult],
    consensus: Option<procedure_definition::ConsensusOutcome>,
) -> Result<Option<String>> {
    for inference in 0..procedure_kind.inferences() {
        let reason = claimed_output_rejection(results.get(inference))?;
        if let Some(reason) = reason {
            return Ok(Some(match inference {
                0 => reason,
                1 => format!("the second inference: {reason}"),
                later => format!("inference {later}: {reason}"),
            }));
        }
    }
    if procedure_kind.result().states_agreement() {
        consensus.context("recomputation produced no result to check the claim against")?;
    }
    Ok(None)
}

fn final_record_rejection(result: &procedure_definition::InferenceResult) -> Option<String> {
    if result.model_fault != 0 {
        return Some(format!(
            "consumed model data failed authentication (fault {})",
            result.model_fault
        ));
    }
    if result.prompt_fault != 0 {
        return Some(format!(
            "the prompt was not prepared correctly: {} (fault {}, at position {})",
            inference_prompt::fault_description(result.prompt_fault),
            result.prompt_fault,
            result.prompt_fault_position
        ));
    }
    if !result.prompt_complete {
        return Some(String::from(
            "the prompt was not prepared correctly: its ranges do not cover the whole prompt",
        ));
    }
    if result.check_fault != 0 {
        return Some(format!(
            "the claimed output was not checked: {} (fault {}, at sequence position {})",
            inference_prompt::check_fault_description(result.check_fault),
            result.check_fault,
            result.check_fault_position
        ));
    }
    if result.claim_mismatches > 0 {
        return Some(format!(
            "claimed output is not the greedy continuation: the committed verdict counts {} claimed token(s) that differ from the greedy selection, the first at sequence position {}",
            result.claim_mismatches, result.first_claim_mismatch_position
        ));
    }
    if result.output_fault != 0 {
        return Some(format!(
            "the claimed output breaks the run's rules: {} (fault {})",
            inference_prompt::output_fault_description(result.output_fault),
            result.output_fault
        ));
    }
    // The pipeline states one verdict over the same fields. It is what a contract
    // reads, so a record whose verdict disagrees with its fields is rejected
    // here too.
    if !result.valid {
        return Some(String::from(
            "the pipeline's own verdict on its run is not valid, though no fault field says why",
        ));
    }
    None
}

fn resolve_bundle_path(base: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

/// The claim a Raster run of this pipeline over these checkpoints would have
/// written: the header over the run's input values and the checkpoints.
///
/// Raster re-runs one stage only inside a directory that records the run it
/// is a stage of, and places the stage by that record: the structure, the
/// input values and nothing else of it. The structure digest is derived here
/// from the manifest and the stage projects' locks, and Raster holds it to
/// the one it pins itself.
pub fn raster_claim(manifest_path: &Path, list: &CheckpointList) -> Result<PipelineClaim> {
    let text = fs::read_to_string(manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let manifest = PipelineManifest::parse(&text)
        .with_context(|| format!("failed to read the pipeline of {}", manifest_path.display()))?;
    let base_dir = manifest_path.parent().unwrap_or(Path::new("."));
    let hash = |text: &str, what: &str| -> Result<[u8; 32]> {
        hex::decode(text)
            .ok()
            .and_then(|bytes| <[u8; 32]>::try_from(bytes.as_slice()).ok())
            .with_context(|| format!("{what} `{text}` is not a 32-byte hash"))
    };
    let mut inputs = BTreeMap::new();
    for (name, values) in pipeline_manifest::read_inputs(manifest_path)? {
        let commitments = values
            .iter()
            .map(|value| hash(&value.commitment, "an input commitment"))
            .collect::<Result<Vec<_>>>()?;
        inputs.insert(name, commitments);
    }
    let checkpoints = list
        .checkpoints
        .iter()
        .map(|checkpoint| {
            Ok(StageCheckpoint {
                name: checkpoint.stage.clone(),
                program_commitment: hash(&checkpoint.program_commitment, "a program")?.to_vec(),
                input_manifest_commitment: hash(&checkpoint.input_commitment, "an input list")?
                    .to_vec(),
                output_payload_commitment: hash(&checkpoint.output_sha256, "an output hash")?
                    .to_vec(),
                output_structural_commitment: hash(&checkpoint.output_commitment, "an output")?
                    .to_vec(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let last = u32::try_from(checkpoints.len())
        .ok()
        .and_then(|count| count.checked_sub(1))
        .context("a run with no checkpoint has no claim")?;
    PipelineClaim::new(
        manifest.structure_digest(base_dir)?,
        inputs,
        Vec::new(),
        last,
        checkpoints,
    )
    .context("the run's last checkpoint is its result")
}

fn run_raster_replay(
    base_dir: &Path,
    manifest_path: &Path,
    list: &CheckpointList,
    replay_run_dir: &Path,
    stage: &str,
) -> Result<ReplayPackage> {
    fs::create_dir_all(replay_run_dir)
        .with_context(|| format!("failed to create {}", replay_run_dir.display()))?;
    // Raster runs a pipeline it has pinned, and re-runs a stage in a
    // directory that records the run.
    let locked = Command::new("cargo")
        .current_dir(base_dir)
        .args(["raster", "pipeline", "lock"])
        .arg(manifest_path)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .context("failed to start `cargo raster pipeline lock`")?;
    if !locked.success() {
        bail!(
            "Raster could not pin the pipeline of {} ({locked})",
            manifest_path.display()
        );
    }
    let claim_path = replay_run_dir.join(procedure_definition::RASTER_PIPELINE_CLAIM);
    fs::write(
        &claim_path,
        postcard::to_allocvec(&raster_claim(manifest_path, list)?)
            .context("failed to encode the run's claim")?,
    )
    .with_context(|| format!("failed to write {}", claim_path.display()))?;
    let status = Command::new("cargo")
        .current_dir(base_dir)
        .args([
            "raster",
            "pipeline",
            "run",
            "--fault-proof-window-size",
            "128",
        ])
        .arg(manifest_path)
        .arg("--run")
        .arg(replay_run_dir)
        .arg("--stage")
        .arg(stage)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .context("failed to start authenticated Raster stage replay")?;
    if !status.success() {
        bail!("authenticated Raster stage replay for `{stage}` failed ({status})");
    }
    replay_package(stage, replay_run_dir)
}

fn replay_package(stage: &str, replay_run_dir: &Path) -> Result<ReplayPackage> {
    let stage_dir = replay_run_dir.join(stage);
    let package = ReplayPackage {
        version: 1,
        stage: stage.to_string(),
        replay_run_dir: replay_run_dir.to_path_buf(),
        stage_dir: stage_dir.clone(),
        input_path: stage_dir.join("input.json"),
        input_manifest_path: stage_dir.join("input_manifest.json"),
        output_path: stage_dir.join("output.bin"),
        output_index_path: stage_dir.join("output.rindex"),
        output_manifest_path: stage_dir.join("output_manifest.json"),
        commit_path: stage_dir.join("commit.bin"),
    };
    for path in [
        &package.input_path,
        &package.input_manifest_path,
        &package.output_path,
        &package.output_index_path,
        &package.output_manifest_path,
        &package.commit_path,
    ] {
        if !path.is_file() {
            bail!(
                "authenticated Raster replay did not write {}",
                path.display()
            );
        }
    }
    Ok(package)
}

pub fn seed_replay_directory(
    source_pipeline_dir: &Path,
    list: &CheckpointList,
    checkpoint_index: usize,
    replay_run_dir: &Path,
) -> Result<()> {
    if replay_run_dir.exists() {
        fs::remove_dir_all(replay_run_dir)
            .with_context(|| format!("failed to reset {}", replay_run_dir.display()))?;
    }
    fs::create_dir_all(replay_run_dir)
        .with_context(|| format!("failed to create {}", replay_run_dir.display()))?;
    for checkpoint in list.checkpoints.iter().take(checkpoint_index) {
        let source_stage_dir = source_pipeline_dir.join(&checkpoint.stage);
        copy_dir_recursive(&source_stage_dir, &replay_run_dir.join(&checkpoint.stage))
            .with_context(|| format!("failed to seed producer `{}`", checkpoint.stage))?;
    }
    Ok(())
}

fn copy_dir_recursive(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir_all(destination)
        .with_context(|| format!("failed to create {}", destination.display()))?;
    for entry in
        fs::read_dir(source).with_context(|| format!("failed to read {}", source.display()))?
    {
        let entry =
            entry.with_context(|| format!("failed to read entry in {}", source.display()))?;
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        let file_type = entry
            .file_type()
            .with_context(|| format!("failed to inspect {}", source_path.display()))?;
        if file_type.is_dir() {
            copy_dir_recursive(&source_path, &destination_path)?;
        } else if file_type.is_file() {
            fs::copy(&source_path, &destination_path).with_context(|| {
                format!(
                    "failed to copy {} to {}",
                    source_path.display(),
                    destination_path.display()
                )
            })?;
        }
    }
    Ok(())
}

fn sanitize_stage_name(stage: &str) -> String {
    stage
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

impl ChallengeBuildOptions {
    pub fn from_current_dir(
        current_exe: PathBuf,
        native_stage_backend: NativeStageBackend,
        input: ChallengeInput,
        specification_path: PathBuf,
    ) -> Result<Self> {
        let base_dir = std::env::current_dir().context("failed to read current directory")?;
        Ok(Self {
            specification_path,
            base_dir,
            current_exe,
            native_stage_backend,
            input,
            native_output_ids: None,
            prove_wiring: false,
            shown: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use procedure_definition::{Checkpoint, DivergenceReason};
    use sha2::Digest;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn commitment_only_challenge_has_complete_replay_artifacts() {
        let base = temp_dir("challenge-trace-cleanup");
        let stage = base.join("stage_a");
        fs::create_dir_all(&stage).unwrap();
        for name in [
            "input.json",
            "input_manifest.json",
            "output.bin",
            "output.rindex",
            "output_manifest.json",
            "commit.bin",
        ] {
            fs::write(stage.join(name), name.as_bytes()).unwrap();
        }
        let package = replay_package("stage_a", &base).unwrap();
        assert!(!stage.join("trace.bin").exists());
        // The same inputs/outputs and commitment remain sufficient for a replay package.
        replay_package("stage_a", &base).unwrap();
        assert_eq!(fs::read(&package.commit_path).unwrap(), b"commit.bin");
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn identical_lists_have_no_divergence() {
        let list = list(vec![checkpoint("stage_a", "aaa", "111")]);

        assert_eq!(
            locate_divergence(
                Path::new("claimed.json"),
                &list,
                Path::new("recomputed.json"),
                &list,
            ),
            None
        );
    }

    #[test]
    fn commitment_mismatch_is_first_divergence() {
        let claimed = list(vec![
            checkpoint("stage_a", "aaa", "111"),
            checkpoint("stage_b", "bbb", "222"),
        ]);
        let recomputed = list(vec![
            checkpoint("stage_a", "aaa", "111"),
            checkpoint("stage_b", "ccc", "222"),
        ]);

        let divergence = locate_divergence(
            Path::new("claimed.json"),
            &claimed,
            Path::new("recomputed.json"),
            &recomputed,
        )
        .unwrap();

        assert_eq!(divergence.checkpoint_index, 1);
        assert_eq!(divergence.stage, "stage_b");
        assert_eq!(divergence.reason, DivergenceReason::OutputCommitment);
    }

    #[test]
    fn a_stage_that_names_another_program_is_a_divergence() {
        let recomputed = list(vec![
            checkpoint("stage_a", "aaa", "111"),
            checkpoint("stage_b", "bbb", "222"),
        ]);
        // Same inputs and outputs: only the program the claim says ran differs.
        let mut claimed = recomputed.clone();
        claimed.checkpoints[1].program_commitment = String::from("another-program");

        let divergence = locate_divergence(
            Path::new("claimed.json"),
            &claimed,
            Path::new("recomputed.json"),
            &recomputed,
        )
        .unwrap();

        assert_eq!(divergence.checkpoint_index, 1);
        assert_eq!(divergence.stage, "stage_b");
        assert_eq!(divergence.reason, DivergenceReason::ProgramCommitment);
    }

    #[test]
    fn missing_checkpoint_is_divergence() {
        let claimed = list(vec![checkpoint("stage_a", "aaa", "111")]);
        let recomputed = list(vec![
            checkpoint("stage_a", "aaa", "111"),
            checkpoint("stage_b", "bbb", "222"),
        ]);

        let divergence = locate_divergence(
            Path::new("claimed.json"),
            &claimed,
            Path::new("recomputed.json"),
            &recomputed,
        )
        .unwrap();

        assert_eq!(divergence.checkpoint_index, 1);
        assert_eq!(
            divergence.reason,
            DivergenceReason::MissingClaimedCheckpoint
        );
    }

    #[test]
    fn replay_seed_copies_prior_stages_without_mutating_source() {
        let base = temp_dir("seed");
        let source_run = base.join("source");
        let replay_run = base.join("replay");
        fs::create_dir_all(&source_run).unwrap();
        write_stage_dir(&source_run, "stage_a");
        write_stage_dir(&source_run, "stage_b");
        let list = CheckpointList {
            checkpoints: vec![
                checkpoint("stage_a", "aaa", "111"),
                checkpoint("stage_b", "bbb", "222"),
            ],
        };

        seed_replay_directory(&source_run, &list, 1, &replay_run).unwrap();

        assert!(replay_run.join("stage_a").join("output.bin").is_file());
        assert!(!replay_run.join("stage_b").exists());
        assert!(source_run.join("stage_b").join("output.bin").is_file());

        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn legacy_frozen_runs_are_rejected_without_rewriting_them() {
        let base = temp_dir("legacy-prepared");
        fs::create_dir_all(&base).unwrap();
        let path = base.join("prepared_run.json");
        let legacy = br#"{"version":1,"prompt":{"initial_pieces":["h","</w>"]}}"#;
        fs::write(&path, legacy).unwrap();
        let error = read_prepared_run(&path).unwrap_err();
        assert!(error
            .to_string()
            .contains("incompatible frozen prepared-run version"));
        assert_eq!(fs::read(&path).unwrap(), legacy);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn prepared_run_hash_mismatch_is_rejected() {
        let base = temp_dir("prepared-hash");
        fs::create_dir_all(&base).unwrap();
        let model_manifest = base.join("model-artifacts").join("manifest.json");
        fs::create_dir_all(model_manifest.parent().unwrap()).unwrap();
        fs::write(&model_manifest, b"model").unwrap();
        let run_manifest = base.join("runs").join("Raster.toml");
        fs::create_dir_all(run_manifest.parent().unwrap()).unwrap();
        fs::write(&run_manifest, b"[pipeline]\nname = \"test\"\n").unwrap();
        fs::write(pipeline_manifest::inputs_path(&run_manifest), b"").unwrap();

        let prepared = PreparedRun {
            version: procedure_definition::PREPARED_RUN_VERSION,
            procedure_kind: procedure_definition::ProcedureKind::verify_single(),
            specification_path: base.join("specification.toml"),
            case_path: Some(base.join("case.toml")),
            inferences: vec![procedure_definition::PreparedInference {
                model_manifest_path: model_manifest.clone(),
                model_manifest_sha256: format!("{:x}", sha2::Sha256::digest(b"model")),
                model_id: String::from("model-id"),
                prompt: procedure_definition::PreparedPrompt {
                    resolved_prompt: String::from("hello"),
                    rendered_prompt: String::from("hello"),
                    initial_pieces: vec![procedure_definition::PreparedPiece {
                        text: String::from("hello"),
                        segment: 0,
                    }],
                    eos_token_ids: Vec::new(),
                    source: None,
                    forms: Vec::new(),
                },
            }],
            raw_prompt: false,
            max_new_tokens: 1,
            run_manifest_path: Some(run_manifest),
            run_manifest_sha256: Some(String::from("wrong")),
            source_inputs: None,
        };

        let error = verify_prepared_run(&prepared).unwrap_err();
        assert!(error.to_string().contains("run pipeline hash mismatch"));

        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn a_claim_is_judged_by_its_final_record() {
        let clean = procedure_definition::InferenceResult {
            prompt_complete: true,
            valid: true,
            ..Default::default()
        };
        let rejection = |result: procedure_definition::InferenceResult| {
            claimed_output_rejection(Some(&result)).unwrap()
        };

        assert_eq!(rejection(clean.clone()), None);

        for (result, expected) in [
            (
                procedure_definition::InferenceResult {
                    model_fault: 1,
                    ..clean.clone()
                },
                "model data failed authentication",
            ),
            (
                procedure_definition::InferenceResult {
                    prompt_fault: inference_prompt::FAULT_NOT_THE_MERGE,
                    prompt_fault_position: 7,
                    ..clean.clone()
                },
                "not what the merge produces",
            ),
            (
                procedure_definition::InferenceResult {
                    prompt_complete: false,
                    ..clean.clone()
                },
                "do not cover",
            ),
            (
                procedure_definition::InferenceResult {
                    check_fault: 1,
                    check_fault_position: 9,
                    ..clean.clone()
                },
                "could not be scored",
            ),
            (
                procedure_definition::InferenceResult {
                    claim_mismatches: 2,
                    first_claim_mismatch_position: 9,
                    ..clean.clone()
                },
                "counts 2 claimed token(s)",
            ),
            (
                procedure_definition::InferenceResult {
                    output_fault: 3,
                    ..clean.clone()
                },
                "without reaching EOS",
            ),
            (
                procedure_definition::InferenceResult {
                    valid: false,
                    ..clean.clone()
                },
                "own verdict",
            ),
        ] {
            let reason = rejection(result).expect("the record is not clean");
            assert!(reason.contains(expected), "{reason}");
        }

        // A claim must have a final record to be judged by.
        assert!(claimed_output_rejection(None).is_err());
    }

    fn teacher_forced_claim(base: &Path, model: &str, ids: Vec<u32>) -> PreparedRun {
        let specification_path = crate::test_support::specification(base, model);
        let prepared = crate::claim::prepare_claim_run(&crate::claim::ClaimBuildOptions {
            base_dir: base.to_path_buf(),
            case_path: Some(crate::test_support::case_beside(&specification_path)),
            specification_path,
            current_exe: PathBuf::from("unused"),
            native_stage_backend: NativeStageBackend::InProcess,
            claimed_token_ids: Some(ids),
            native_output_ids: None,
            claimer: None,
        })
        .unwrap();
        prepared.prepared_run
    }

    /// The commitments a run gives one of its inputs, in order.
    fn bound_commitments(manifest: &Path, input: &str) -> Vec<String> {
        pipeline_manifest::read_inputs(manifest).unwrap()[input]
            .iter()
            .map(|value| value.commitment.clone())
            .collect()
    }

    /// The commitment of an input a run gives one value.
    fn bound_external(manifest: &Path, input: &str) -> String {
        let commitments = bound_commitments(manifest, input);
        assert_eq!(commitments.len(), 1, "{input}");
        commitments[0].clone()
    }

    /// The commitments of a run's text, range by range.
    fn text_commitments(manifest: &Path) -> Vec<String> {
        bound_commitments(manifest, "prompt_text")
    }

    #[test]
    fn a_challenger_rebuilds_a_claim_from_its_own_model_and_finds_the_input_that_differs() {
        use crate::test_support::{model_fixture, specification};
        let base = temp_dir("rebuild-other-model");
        model_fixture(&base, "claimers-model");
        let selected = model_fixture(&base, "challengers-model");
        let frozen = teacher_forced_claim(&base, "claimers-model", vec![0, 0, 0]);
        let frozen_manifest = frozen.run_manifest_path.clone().unwrap();
        verify_prepared_run(&frozen).unwrap();

        let specification_path = specification(&base, "challengers-model");
        let claimed = ClaimedInput {
            hashes_path: base.join("checkpoints.txt"),
            hashes: Vec::new(),
            prepared_run: Some(frozen.clone()),
        };
        let options = ChallengeBuildOptions {
            base_dir: base.clone(),
            specification_path,
            current_exe: PathBuf::from("unused"),
            native_stage_backend: NativeStageBackend::InProcess,
            input: ChallengeInput::CheckpointHashes {
                claim_context_path: base.join("claim_bundle.json"),
                checkpoint_hashes_path: base.join("checkpoints.txt"),
            },
            native_output_ids: None,
            prove_wiring: false,
            shown: None,
        };
        // The claimer's model files are not needed to challenge the claim.
        fs::remove_dir_all(base.join("models/claimers-model")).unwrap();
        verify_prepared_run(&frozen).unwrap();

        let (manifest, rebuilt) = challenge_run(&options, &claimed).unwrap();
        let rebuilt = rebuilt.unwrap();
        assert_ne!(manifest, frozen_manifest);
        assert!(fs::read_to_string(&manifest)
            .unwrap()
            .contains("name = \"challengers-model\""));
        assert_eq!(
            fs::canonicalize(&rebuilt.inferences[0].model_manifest_path).unwrap(),
            fs::canonicalize(&selected).unwrap()
        );
        assert_ne!(
            rebuilt.inferences[0].model_id,
            frozen.inferences[0].model_id
        );

        // Same text, so every range's text and the text digest agree; the
        // procedure names a different model, so the bind's committed
        // inputs differ.
        assert_eq!(
            text_commitments(&manifest),
            text_commitments(&frozen_manifest)
        );
        assert_eq!(
            bound_external(&manifest, "text_digest"),
            bound_external(&frozen_manifest, "text_digest")
        );
        assert_ne!(
            bound_external(&manifest, "config"),
            bound_external(&frozen_manifest, "config")
        );
        // The claim's ids and its prompt carried over.
        assert_eq!(
            rebuilt.inferences[0].prompt.resolved_prompt,
            frozen.inferences[0].prompt.resolved_prompt
        );
        assert_eq!(rebuilt.max_new_tokens, frozen.max_new_tokens);
        assert_eq!(
            bound_commitments(&manifest, "claimed_ids"),
            bound_commitments(&frozen_manifest, "claimed_ids")
        );
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn a_challenger_on_the_same_model_rebuilds_the_same_committed_inputs() {
        let base = temp_dir("rebuild-same-model");
        crate::test_support::model_fixture(&base, "model");
        let frozen = teacher_forced_claim(&base, "model", vec![0, 0, 0]);
        let frozen_manifest = frozen.run_manifest_path.clone().unwrap();
        let options = ChallengeBuildOptions {
            base_dir: base.clone(),
            specification_path: crate::test_support::specification(&base, "model"),
            current_exe: PathBuf::from("unused"),
            native_stage_backend: NativeStageBackend::InProcess,
            input: ChallengeInput::CheckpointHashes {
                claim_context_path: base.join("claim_bundle.json"),
                checkpoint_hashes_path: base.join("checkpoints.txt"),
            },
            native_output_ids: None,
            prove_wiring: false,
            shown: None,
        };
        let claimed = ClaimedInput {
            hashes_path: base.join("checkpoints.txt"),
            hashes: Vec::new(),
            prepared_run: Some(frozen),
        };
        // A case beside the challenger's specification plays no part.
        fs::write(
            crate::test_support::case_beside(&options.specification_path),
            "prompt = \"hh\"\n",
        )
        .unwrap();
        let (manifest, _) = challenge_run(&options, &claimed).unwrap();
        assert_eq!(
            text_commitments(&manifest),
            text_commitments(&frozen_manifest)
        );
        for parameter in ["text_digest", "config"] {
            assert_eq!(
                bound_external(&manifest, parameter),
                bound_external(&frozen_manifest, parameter),
            );
        }
        for input in ["prompt_marks", "claimed_ids"] {
            assert_eq!(
                bound_commitments(&manifest, input),
                bound_commitments(&frozen_manifest, input),
            );
        }
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn a_tampered_claimed_range_is_not_read_as_the_claim() {
        let base = temp_dir("tampered-claimed");
        crate::test_support::model_fixture(&base, "model");
        let frozen = teacher_forced_claim(&base, "model", vec![0, 0, 0]);
        let manifest = frozen.run_manifest_path.unwrap();
        assert_eq!(frozen_claimed_ids(&manifest, "").unwrap(), [0, 0, 0]);
        let claimed = manifest.parent().unwrap().join("prompt/claimed_0.rastered");
        let other = manifest.parent().unwrap().join("other");
        let file = procedure_prepare::write_claimed_ranges(&[0, 0, 1], 4, &other)
            .unwrap()
            .remove(0);
        fs::copy(&file.path, &claimed).unwrap();
        fs::copy(&file.index_path, claimed.with_extension("rindex")).unwrap();
        assert!(frozen_claimed_ids(&manifest, "")
            .unwrap_err()
            .to_string()
            .contains("is not the claimed range"));
        fs::remove_dir_all(base).unwrap();
    }

    fn list(checkpoints: Vec<Checkpoint>) -> CheckpointList {
        CheckpointList { checkpoints }
    }

    fn checkpoint(stage: &str, commitment: &str, sha: &str) -> Checkpoint {
        Checkpoint {
            stage: stage.to_string(),
            program_commitment: String::from("program"),
            input_sources: Default::default(),
            input_commitment: String::from("input"),
            output_commitment: commitment.to_string(),
            output_sha256: sha.to_string(),
        }
    }

    fn write_stage_dir(base: &Path, stage: &str) {
        let stage_dir = base.join(stage);
        fs::create_dir_all(&stage_dir).unwrap();
        fs::write(stage_dir.join("input.json"), b"{}").unwrap();
        fs::write(stage_dir.join("input_manifest.json"), b"{}").unwrap();
        fs::write(stage_dir.join("output.bin"), b"output").unwrap();
        fs::write(stage_dir.join("output.rindex"), b"index").unwrap();
        fs::write(stage_dir.join("output_manifest.json"), b"manifest").unwrap();
    }

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "iwebs-cli-challenge-{label}-{}-{nanos}",
            std::process::id()
        ))
    }
}

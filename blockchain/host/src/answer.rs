//! A challenge answered by whoever defends the claim.
//!
//! Under the 1-round non-interactive settlement flow, every admitted challenge
//! is answered by one Groth16 proof of Raster's `pipeline_defence` guest:
//! - A `Pipeline` challenge is answered with `DefenceReason::Consistent` over
//!   `Scope::Pipeline`.
//! - A `Stage(i)` challenge where the challenger claimed the claim's own
//!   honest output (`O' == C_i.output_sha256`) is answered with
//!   `DefenceReason::Consistent` over `Scope::Stage(i)` plus the opened
//!   checkpoint.
//! - A `Stage(i)` challenge where `O' != C_i.output_sha256` is answered by
//!   composing canonical consistency of stage `i` with a transition window
//!   receipt (`fault.receipt`) into `DefenceReason::Refuted` or
//!   `DefenceReason::Mislabelled`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use blockchain_rules::checks::{ChallengeScope, ChallengeSubmission, ClaimSubmission};
use blockchain_rules::CLAIM_BUNDLE_JSON;
use procedure_definition::encoding::parse_hash;
use procedure_definition::{read_checkpoint_list, read_json, PreparedRun, CHECKPOINT_LIST_JSON};
use raster_core::pipeline_structure::challenge::DefenceReason;
use raster_core::transition::TransitionJournal;

use crate::posted::parent;
use crate::wiring::{ProvenDefence, Wiring};

/// The file a wrapped defence proof is written to, and the file that says what
/// it proves.
pub const DEFENCE_PROOF: &str = "defence_proof.bin";
pub const DEFENCE_PROOF_JSON: &str = "defence_proof.json";

#[derive(Debug, Clone)]
pub struct AnswerOptions {
    /// A specification of the procedure the claim names.
    pub specification_path: PathBuf,
    pub pins_path: Option<PathBuf>,
    /// The claim's `claim_submission.json`, in the directory its claim was
    /// built in: the one that holds its checkpoints and `claim_bundle.json`.
    pub submission_path: PathBuf,
    /// The `challenge_submission.json` as it was submitted.
    pub challenge_path: PathBuf,
    /// For a stage execution dispute (`O' != C_i.output_sha256`): the
    /// transition window receipt (`fault.receipt`) from `iwebs fault prove` to
    /// compose into the `pipeline_defence` proof.
    pub window_proof_path: Option<PathBuf>,
    /// Prove the defence with Raster's `pipeline_defence` guest and wrap the
    /// proof to Groth16 for `IwebsClaims.defendChallenge`.
    pub prove: bool,
    /// Where a proof is written.
    pub out_dir: PathBuf,
}

/// How an admitted challenge is answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// A `Pipeline` challenge answered by proving pipeline-level consistency.
    PipelineConsistent { proof_path: Option<PathBuf> },
    /// A `Stage` challenge where the challenger claimed the claim's own honest
    /// output (`O' == C_i.output_sha256`), answered by proving stage
    /// consistency and opening the checkpoint.
    StageConsistent {
        stage: u32,
        proof_path: Option<PathBuf>,
    },
    /// A `Stage` challenge with a differing output (`O' != C_i.output_sha256`),
    /// answered by composing stage consistency with a transition window proof
    /// (`Refuted` or `Mislabelled`). When `proof_path` is `None`, run
    /// `iwebs fault prove` first and pass `--window-proof` with `--prove`.
    StageExecution {
        stage: u32,
        reason: Option<String>,
        proof_path: Option<PathBuf>,
    },
    /// The claim itself fails Raster's canonical consistency check for the
    /// challenged scope, so no valid defence proof exists.
    CannotDefend { reason: String },
}

/// The pipeline the claim's run was prepared as: the one its
/// `claim_bundle.json` names, through its frozen run.
pub fn run_manifest(claim_dir: &Path) -> Result<PathBuf> {
    let bundle_path = claim_dir.join(CLAIM_BUNDLE_JSON);
    let bundle = blockchain_rules::read_claim_bundle(&bundle_path)?;
    let prepared_path = bundle
        .prepared_run_path
        .with_context(|| format!("{} names no frozen run", bundle_path.display()))?;
    let prepared_path = if prepared_path.is_absolute() {
        prepared_path
    } else {
        claim_dir.join(prepared_path)
    };
    let prepared: PreparedRun = read_json(&prepared_path)?;
    prepared
        .run_manifest_path
        .with_context(|| format!("{} names no pipeline", prepared_path.display()))
}

fn write_defence_proof(
    out_dir: &Path,
    stage: Option<u32>,
    proven: &ProvenDefence,
    duration: std::time::Duration,
) -> Result<PathBuf> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create {}", out_dir.display()))?;
    let proof = postcard::to_allocvec(&proven.receipt).context("failed to encode the proof")?;
    let proof_path = out_dir.join(DEFENCE_PROOF);
    fs::write(&proof_path, &proof)
        .with_context(|| format!("failed to write {}", proof_path.display()))?;
    let reason = match proven.journal.reason {
        DefenceReason::Consistent => "consistent",
        DefenceReason::Refuted => "refuted",
        DefenceReason::Mislabelled => "mislabelled",
    };
    procedure_definition::write_json(
        &out_dir.join(DEFENCE_PROOF_JSON),
        &serde_json::json!({
            "version": 1,
            "stage": stage,
            "reason": reason,
            "challenge_digest": hex::encode(proven.journal.challenge_digest),
            "claim_digest": hex::encode(proven.journal.claim_digest),
            "structure_digest": hex::encode(proven.journal.structure_digest),
            "defence_image_id":
                hex::encode(raster_prover::pipeline_check::pipeline_defence_guest_image_id()),
            "journal": hex::encode(&proven.receipt.journal.bytes),
            "proof_bytes": proof.len(),
            "proof_seal_bytes": proven.receipt.seal_size(),
            "duration_ms": duration.as_secs_f64() * 1000.0,
        }),
    )?;
    println!(
        "defence proof ({reason}): {} ({:.1}s)",
        proof_path.display(),
        duration.as_secs_f64()
    );
    Ok(proof_path)
}

/// Determine how to answer a challenge of a claim built here, and with `prove`
/// build the wrapped Groth16 `pipeline_defence` proof.
pub fn answer_challenge(options: AnswerOptions) -> Result<Answer> {
    let submission: ClaimSubmission = read_json(&options.submission_path)?;
    let challenge: ChallengeSubmission = read_json(&options.challenge_path)?;
    let claim_dir = parent(&options.submission_path)?;
    let list = read_checkpoint_list(&claim_dir.join(CHECKPOINT_LIST_JSON))?;
    let procedure = crate::claim_check::spec_procedure(
        &options.specification_path,
        options.pins_path.as_deref(),
    )?;
    let wiring = Wiring::read(&run_manifest(claim_dir)?, &submission, &procedure, &list)?;

    match challenge.scope {
        ChallengeScope::Pipeline => {
            if let Some(found) = wiring.first()? {
                return Ok(Answer::CannotDefend {
                    reason: found.to_string(),
                });
            }
            if !options.prove {
                return Ok(Answer::PipelineConsistent { proof_path: None });
            }
            let started = Instant::now();
            let proven = wiring.defend_pipeline()?;
            let proof_path =
                write_defence_proof(&options.out_dir, None, &proven, started.elapsed())?;
            Ok(Answer::PipelineConsistent {
                proof_path: Some(proof_path),
            })
        }
        ChallengeScope::Stage => {
            let stage = challenge.stage;
            let claimed = list
                .checkpoints
                .get(stage as usize)
                .with_context(|| format!("the claim has no stage {stage}"))?;
            if let Some(found) = wiring.stage(stage)? {
                return Ok(Answer::CannotDefend {
                    reason: found.to_string(),
                });
            }
            if claimed.output_sha256 == challenge.claimed_output {
                if !options.prove {
                    return Ok(Answer::StageConsistent {
                        stage,
                        proof_path: None,
                    });
                }
                let started = Instant::now();
                let proven = wiring.defend_stage_consistent(stage)?;
                let proof_path =
                    write_defence_proof(&options.out_dir, Some(stage), &proven, started.elapsed())?;
                return Ok(Answer::StageConsistent {
                    stage,
                    proof_path: Some(proof_path),
                });
            }
            let Some(window_path) = options.window_proof_path.as_deref() else {
                return Ok(Answer::StageExecution {
                    stage,
                    reason: None,
                    proof_path: None,
                });
            };
            if !options.prove {
                return Ok(Answer::StageExecution {
                    stage,
                    reason: None,
                    proof_path: None,
                });
            }
            let trace_header = challenge
                .trace_header
                .clone()
                .context("the stage challenge carries no trace header")?;
            let claimed_output = parse_hash(&challenge.claimed_output)
                .context("the stage challenge's claimed_output is not a 32-byte hash")?;
            let window_bytes = fs::read(window_path)
                .with_context(|| format!("failed to read {}", window_path.display()))?;
            let window_receipt: risc0_zkvm::Receipt = postcard::from_bytes(&window_bytes)
                .context("the window proof is not a RISC Zero receipt")?;
            let window_journal: TransitionJournal = window_receipt
                .journal
                .decode()
                .context("the window proof's journal is not a transition journal")?;
            let started = Instant::now();
            let proven = wiring.defend_stage_execution(
                stage,
                trace_header,
                claimed_output,
                window_receipt,
                window_journal,
            )?;
            let reason = match proven.journal.reason {
                DefenceReason::Consistent => "consistent",
                DefenceReason::Refuted => "refuted",
                DefenceReason::Mislabelled => "mislabelled",
            }
            .to_string();
            let proof_path =
                write_defence_proof(&options.out_dir, Some(stage), &proven, started.elapsed())?;
            Ok(Answer::StageExecution {
                stage,
                reason: Some(reason),
                proof_path: Some(proof_path),
            })
        }
    }
}

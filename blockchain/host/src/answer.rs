//! A challenge answered by whoever defends the claim.
//!
//! A challenge gives the challenger's own checkpoint of a stage. A defender
//! holds the claim's own, and from the two knows which way dismisses the
//! challenge, if any does ([`blockchain_rules::checks::dismissal`]): the
//! claim's checkpoint shown, a fault proof of the challenger's trace, or
//! Raster's proof that the challenger's checkpoint is linked wrongly. This
//! module says which, and makes the last.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use blockchain_rules::checks::{dismissal, ChallengeSubmission, ClaimSubmission, Dismissal};
use blockchain_rules::CLAIM_BUNDLE_JSON;
use procedure_definition::{read_checkpoint_list, read_json, PreparedRun, CHECKPOINT_LIST_JSON};

use crate::posted::parent;
use crate::wiring::{Found, Wiring};

/// The file a wrapped linking proof is written to, and the file that says
/// what it proves.
pub const LINKING_PROOF: &str = "linking_proof.bin";
pub const LINKING_PROOF_JSON: &str = "linking_proof.json";

#[derive(Debug, Clone)]
pub struct AnswerOptions {
    /// A specification of the procedure the claim names.
    pub specification_path: PathBuf,
    pub pins_path: Option<PathBuf>,
    /// The claim's `claim_submission.json`, in the directory its claim was
    /// built in: the one that holds its checkpoints, their input lists and
    /// its `claim_bundle.json`.
    pub submission_path: PathBuf,
    /// The `challenge_submission.json` as it was submitted.
    pub challenge_path: PathBuf,
    /// For a challenger's checkpoint that is linked wrongly: prove it with
    /// Raster's check program and wrap the proof for a contract.
    pub prove: bool,
    /// Where a proof is written.
    pub out_dir: PathBuf,
}

/// What dismisses a challenge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// The claim's own checkpoint has the challenger's outputs: it is shown.
    Showing { stage: u32 },
    /// The challenger ran the claim's program on the claim's inputs to
    /// another output: `iwebs fault prove` makes the proof of its trace.
    FaultProof { stage: u32 },
    /// The challenger's checkpoint is linked wrongly.
    Linking {
        stage: u32,
        /// What Raster's checks found, in their words.
        found: String,
        /// The wrapped proof, when it was asked for.
        proof_path: Option<PathBuf>,
    },
    /// The challenger's checkpoint is linked as the pipeline links the
    /// stage, and the claim's own names another program or other inputs.
    /// Nothing dismisses the challenge unless its trace is false.
    Nothing { stage: u32 },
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

/// Say which way dismisses a challenge of a claim built here, and with
/// `prove` make the proof of the one way that needs a proof made here.
pub fn answer_challenge(options: AnswerOptions) -> Result<Answer> {
    let submission: ClaimSubmission = read_json(&options.submission_path)?;
    let challenge: ChallengeSubmission = read_json(&options.challenge_path)?;
    let claim_dir = parent(&options.submission_path)?;
    let list = read_checkpoint_list(&claim_dir.join(CHECKPOINT_LIST_JSON))?;
    let stage = challenge.stage;
    let claimed = list
        .checkpoints
        .get(stage as usize)
        .with_context(|| format!("the claim has no stage {stage}"))?;
    let challenged = challenge
        .checkpoint()
        .context("the challenge's commitment is not one stage's checkpoint")?;
    match dismissal(claimed, &challenged) {
        Dismissal::Showing => return Ok(Answer::Showing { stage }),
        Dismissal::FaultProof => return Ok(Answer::FaultProof { stage }),
        Dismissal::LinkingProof => {}
    }

    // Raster's checks hold the challenger's checkpoint to the claim's own
    // earlier ones: the claim, with that one checkpoint in the stage's place.
    let procedure = crate::claim_check::spec_procedure(
        &options.specification_path,
        options.pins_path.as_deref(),
    )?;
    let wiring = Wiring::read_swapped(
        &run_manifest(claim_dir)?,
        &submission,
        &procedure,
        &list,
        claim_dir,
        stage,
        &challenged,
        challenge.input_manifest.as_bytes(),
    )?;
    let Some(found) = wiring.stage(stage)? else {
        return Ok(Answer::Nothing { stage });
    };
    let Found::Fault { scope, .. } = found.clone() else {
        // A contract admits no challenge whose input list cannot be read.
        anyhow::bail!("the challenge gives an input list that cannot be read: {found}");
    };
    if !options.prove {
        return Ok(Answer::Linking {
            stage,
            found: found.to_string(),
            proof_path: None,
        });
    }
    let started = Instant::now();
    let proven = wiring.prove(scope)?;
    let duration = started.elapsed();
    fs::create_dir_all(&options.out_dir)
        .with_context(|| format!("failed to create {}", options.out_dir.display()))?;
    let proof = postcard::to_allocvec(&proven.receipt).context("failed to encode the proof")?;
    let proof_path = options.out_dir.join(LINKING_PROOF);
    fs::write(&proof_path, &proof)
        .with_context(|| format!("failed to write {}", proof_path.display()))?;
    procedure_definition::write_json(
        &options.out_dir.join(LINKING_PROOF_JSON),
        &serde_json::json!({
            "version": 1,
            "stage": stage,
            "fault": proven.journal.fault.to_string(),
            "claim_digest": hex::encode(proven.journal.claim_digest),
            "structure_digest": hex::encode(proven.journal.structure_digest),
            "check_image_id":
                hex::encode(raster_prover::pipeline_check::pipeline_check_guest_image_id()),
            "journal": hex::encode(&proven.receipt.journal.bytes),
            "proof_bytes": proof.len(),
            "proof_seal_bytes": proven.receipt.seal_size(),
            "duration_ms": duration.as_secs_f64() * 1000.0,
        }),
    )?;
    println!(
        "linking proof: {} ({:.1}s)",
        proof_path.display(),
        duration.as_secs_f64()
    );
    Ok(Answer::Linking {
        stage,
        found: found.to_string(),
        proof_path: Some(proof_path),
    })
}

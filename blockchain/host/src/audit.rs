//! What is wrong with a fetched claim that no replay shows: the faults a
//! contract can be shown on the spot, each as the call that shows it, with
//! what the contract is expected to answer.

use std::fs;
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use blockchain_rules::checks::ClaimSubmission;
use procedure_definition::checkpoint::checkpoint_hash;
use procedure_definition::{
    read_checkpoint_hashes, read_checkpoint_list, read_json, CheckpointList, CHECKPOINTS_TXT,
    CHECKPOINT_LIST_JSON,
};

use crate::posted::{parent, stage_dir_name, INPUT_MANIFEST_JSON};

#[derive(Debug, Clone)]
pub struct AuditClaimOptions {
    /// The claim's `claim_submission.json`, in a directory that holds its
    /// `checkpoints.txt`: the one `fetch_claim` wrote, or the claim's own.
    pub submission_path: PathBuf,
    /// A directory that holds checkpoints of the claim, each at its position
    /// in a `checkpoint_list.json`, with their input lists. A claim posts
    /// none, so these are a challenger's own run, where its hashes are the
    /// claim's, or what a defender showed, or the claim's own directory.
    /// Only the checkpoints that hash to the claim's are asked about. With
    /// none, the submission's directory when it holds a list.
    pub checkpoints_dir: Option<PathBuf>,
    /// A specification of the procedure the claim names.
    pub specification_path: PathBuf,
    pub pins_path: Option<PathBuf>,
    /// A wiring proof of the claim, as `challenge build --prove-wiring`
    /// wrote it: Raster's check program's proof of a fault, wrapped.
    pub wiring_proof_path: Option<PathBuf>,
}

/// One thing wrong with a claim that no replay shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditFault {
    /// The position in [`ClaimAudit::calls`] of the call that shows it.
    pub call: usize,
    /// The checkpoint it is about. For a wiring proof, the stage its fault
    /// names, or zero for a fault of the pipeline as a whole.
    pub checkpoint: u32,
    pub stage: String,
    /// The input, for a fault of an input.
    pub input: Option<String>,
    /// The fault a contract records: `IwebsClaims.ClaimFault`.
    pub fault: String,
}

#[derive(Debug, Clone)]
pub struct ClaimAudit {
    pub checkpoints: usize,
    /// The checkpoints whose contents were given, and hash to the claim's.
    pub known: usize,
    /// The stages whose input list can be read.
    pub input_lists_read: usize,
    /// The records a contract takes from the check the result stage read.
    pub records_held: usize,
    pub faults: Vec<AuditFault>,
    /// Every fault a contract can be shown of the claim with no replay, each
    /// as the contract call with `expected`: the fault it records (`void`)
    /// or the error it reverts with (`revert`). For each checkpoint, whether
    /// its input list can be read; for each input a record is read through,
    /// whether the check the claim's records name is the one the result
    /// stage read; and the wiring proof, when one is given.
    pub calls: Vec<serde_json::Value>,
}

/// What is wrong with a claim that no replay shows.
///
/// How the claim's stages are wired is Raster's to judge, and its proof is
/// what voids a claim wired wrongly: `challenge build --prove-wiring` makes
/// one, and it is asked about here when it is given. Two things a contract
/// judges itself, of the claim's own checkpoints: that a stage's input list
/// can be read, and that each record is read from the check the result stage
/// read. A claim posts the hashes of its checkpoints and not the
/// checkpoints, so these are asked of the ones that are given and hash to
/// the claim's. Nothing is run. A fault found here is shown with
/// `voidClaim`, and the claim is void: there is no challenge to post and
/// nothing to answer.
pub fn audit_claim(options: AuditClaimOptions) -> Result<ClaimAudit> {
    use blockchain_evm::{abi_encode, claim_id, shown_fault_token, Shown};
    use blockchain_rules::checks::CheckpointHashes;
    use raster_core::pipeline_structure::checks::PipelineFaultKind;

    let submission: ClaimSubmission = read_json(&options.submission_path)?;
    let procedure = crate::claim_check::spec_procedure(
        &options.specification_path,
        options.pins_path.as_deref(),
    )?;
    ensure!(
        procedure.id() == submission.procedure,
        "the claim is of procedure {}, and {} describes {}: give the specification of the \
         procedure the claim names",
        submission.procedure,
        options.specification_path.display(),
        procedure.id()
    );
    let dir = parent(&options.submission_path)?;
    let hashes_path = dir.join(CHECKPOINTS_TXT);
    let opened = CheckpointHashes::open(
        &submission,
        &fs::read(&hashes_path)
            .with_context(|| format!("failed to read {}", hashes_path.display()))?,
    )
    .map_err(|refusal| anyhow::anyhow!("{}: {refusal}", hashes_path.display()))?;
    let hashes = read_checkpoint_hashes(&hashes_path)?;
    // The checkpoints given, when a directory holds any.
    let known_dir = match &options.checkpoints_dir {
        Some(given) => Some(given.as_path()),
        None => dir.join(CHECKPOINT_LIST_JSON).is_file().then_some(dir),
    };
    let list = match known_dir {
        Some(known_dir) => read_checkpoint_list(&known_dir.join(CHECKPOINT_LIST_JSON))?,
        None => CheckpointList {
            checkpoints: Vec::new(),
        },
    };
    // A checkpoint is one of the claim's when it hashes to the claim's hash
    // at its position, and is asked about when its input list is there too.
    let input_list = |stage: &str| -> Option<Vec<u8>> {
        fs::read(
            known_dir?
                .join(stage_dir_name(stage).ok()?)
                .join(INPUT_MANIFEST_JSON),
        )
        .ok()
    };
    let known = |index: usize| -> Option<(&procedure_definition::Checkpoint, Vec<u8>)> {
        let checkpoint = list.checkpoints.get(index)?;
        (checkpoint_hash(checkpoint).ok().as_ref() == hashes.get(index))
            .then(|| input_list(&checkpoint.stage))
            .flatten()
            .map(|manifest| (checkpoint, manifest))
    };
    let claim = claim_id(&submission)?;

    let mut audit = ClaimAudit {
        checkpoints: hashes.len(),
        known: (0..hashes.len())
            .filter(|index| known(*index).is_some())
            .count(),
        input_lists_read: 0,
        records_held: 0,
        faults: Vec::new(),
        calls: Vec::new(),
    };
    let expected = |verdict: &std::result::Result<
        Option<blockchain_rules::checks::ClaimFault>,
        blockchain_rules::checks::ChallengeRefusal,
    >| match verdict {
        Ok(None) => serde_json::json!({ "revert": "NoFault" }),
        Ok(Some(fault)) => serde_json::json!({ "void": fault.name() }),
        Err(refusal) => serde_json::json!({ "revert": refusal.name() }),
    };

    // Every known stage's input list can be read.
    for index in 0..hashes.len() {
        let Some((checkpoint, manifest)) = known(index) else {
            continue;
        };
        let position = index as u32;
        let path = procedure_definition::checkpoint_opening(&hashes, index)?;
        let verdict = opened.check_readable(position, checkpoint, &manifest);
        let mut asked = crate::blockchain::evm::call(
            "voidClaim",
            &abi_encode(&shown_fault_token(
                &claim,
                &Shown::UnreadableInputs {
                    stage: position,
                    checkpoint,
                    path: &path,
                    input_manifest: &manifest,
                },
            )?),
        );
        asked["checkpoint"] = serde_json::json!(position);
        asked["stage"] = serde_json::json!(checkpoint.stage);
        asked["input"] = serde_json::Value::Null;
        asked["expected"] = expected(&verdict);
        match verdict {
            Ok(None) => audit.input_lists_read += 1,
            Ok(Some(fault)) => audit.faults.push(AuditFault {
                call: audit.calls.len(),
                checkpoint: position,
                stage: checkpoint.stage.clone(),
                input: None,
                fault: fault.name().to_string(),
            }),
            Err(_) => {}
        }
        audit.calls.push(asked);
    }

    // Each record is read from the check the result stage read.
    let stated = submission
        .availability
        .iter()
        .flat_map(|blob| &blob.contents.records)
        .find(|stated| stated.checkpoints_root == submission.checkpoints_root);
    let last = hashes.len().saturating_sub(1);
    if let (Some(stated), Some((result, manifest))) = (stated, known(last)) {
        let result_path = procedure_definition::checkpoint_opening(&hashes, last)?;
        for (input, position) in &stated.result_inputs {
            // The checkpoint the records name is asked about when it is
            // known too.
            let Some((producer, _)) = known(*position as usize) else {
                continue;
            };
            let producer_path =
                procedure_definition::checkpoint_opening(&hashes, *position as usize)?;
            let verdict = opened.check_read_check(stated, result, &manifest, input, producer);
            let mut asked = crate::blockchain::evm::call(
                "voidClaim",
                &abi_encode(&shown_fault_token(
                    &claim,
                    &Shown::NotTheReadCheck {
                        stated,
                        result,
                        path: &result_path,
                        input_manifest: &manifest,
                        input,
                        producer,
                        producer_path: &producer_path,
                    },
                )?),
            );
            asked["checkpoint"] = serde_json::json!(last);
            asked["stage"] = serde_json::json!(result.stage);
            asked["input"] = serde_json::json!(input);
            asked["expected"] = expected(&verdict);
            match verdict {
                Ok(None) => audit.records_held += 1,
                Ok(Some(fault)) => audit.faults.push(AuditFault {
                    call: audit.calls.len(),
                    checkpoint: last as u32,
                    stage: result.stage.clone(),
                    input: Some(input.clone()),
                    fault: fault.name().to_string(),
                }),
                Err(_) => {}
            }
            audit.calls.push(asked);
        }
    }

    // Raster's proof of how the claim is wired, when one was made.
    if let Some(path) = &options.wiring_proof_path {
        let proof = crate::blockchain::evm::sealed_wiring_proof(path)?;
        let voids = blockchain_rules::checks::wiring_proof_is_of(
            &procedure.structure_digest,
            &procedure.inputs,
            &submission,
            &proof.decoded,
        );
        let (checkpoint, input) = match &proof.decoded.fault {
            PipelineFaultKind::Identity { stage } => (*stage, None),
            PipelineFaultKind::Input { stage, parameter } => (*stage, Some(parameter.clone())),
            PipelineFaultKind::Layout { .. } | PipelineFaultKind::Result => (0, None),
        };
        let stage = list
            .checkpoints
            .get(checkpoint as usize)
            .map(|checkpoint| checkpoint.stage.clone())
            .unwrap_or_default();
        let mut asked = crate::blockchain::evm::call(
            "voidClaim",
            &abi_encode(&shown_fault_token(
                &claim,
                &Shown::Wiring {
                    journal: &proof.journal,
                    seal: &proof.seal,
                },
            )?),
        );
        asked["checkpoint"] = serde_json::json!(checkpoint);
        asked["stage"] = serde_json::json!(stage);
        asked["input"] = serde_json::json!(input);
        asked["proves"] = serde_json::json!(proof.decoded.fault.to_string());
        asked["expected"] = if voids {
            audit.faults.push(AuditFault {
                call: audit.calls.len(),
                checkpoint,
                stage,
                input,
                fault: blockchain_rules::checks::ClaimFault::Wiring
                    .name()
                    .to_string(),
            });
            serde_json::json!({ "void": "Wiring" })
        } else {
            serde_json::json!({ "revert": "AnotherClaim" })
        };
        audit.calls.push(asked);
    }
    Ok(audit)
}

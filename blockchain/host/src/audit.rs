//! What is wrong with a fetched claim that no replay shows: the faults a
//! contract can be shown on the spot, each as the call that shows it, with
//! what the contract is expected to answer.

use std::fs;
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use blockchain_rules::checks::ClaimSubmission;
use procedure_definition::{
    read_checkpoint_hashes, read_checkpoint_list, read_json, CHECKPOINTS_TXT, CHECKPOINT_LIST_JSON,
};

use crate::posted::{parent, stage_dir_name, INPUT_MANIFEST_JSON};

#[derive(Debug, Clone)]
pub struct AuditClaimOptions {
    /// The claim's `claim_submission.json`, in a directory that holds its
    /// checkpoint list, checkpoints and input lists: the one `fetch_claim`
    /// wrote.
    pub submission_path: PathBuf,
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
/// judges itself, from the claim's own files: that every stage's input list
/// can be read, and that each record is read from the check the result stage
/// read. Nothing is run. A fault found here is shown with `voidClaim`, and
/// the claim is void: there is no challenge to post and nothing to answer.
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
    let list = read_checkpoint_list(&dir.join(CHECKPOINT_LIST_JSON))?;
    ensure!(
        list.checkpoints.len() == hashes.len(),
        "{} lists {} checkpoints, and {CHECKPOINT_LIST_JSON} holds {}",
        hashes_path.display(),
        hashes.len(),
        list.checkpoints.len()
    );
    let claim = claim_id(&submission)?;
    let input_list = |stage: &str| -> Result<Vec<u8>> {
        let path = dir.join(stage_dir_name(stage)?).join(INPUT_MANIFEST_JSON);
        fs::read(&path).with_context(|| {
            format!(
                "failed to read {}: audit the directory `iwebs claim fetch` wrote",
                path.display()
            )
        })
    };

    let mut audit = ClaimAudit {
        checkpoints: hashes.len(),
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

    // Every stage's input list can be read.
    for (index, checkpoint) in list.checkpoints.iter().enumerate() {
        let position = index as u32;
        let path = procedure_definition::checkpoint_opening(&hashes, index)?;
        let manifest = input_list(&checkpoint.stage)?;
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
    if let (Some(stated), Some(result)) = (stated, list.checkpoints.last()) {
        let last = list.checkpoints.len() - 1;
        let result_path = procedure_definition::checkpoint_opening(&hashes, last)?;
        let manifest = input_list(&result.stage)?;
        for (input, position) in &stated.result_inputs {
            // The records were read from the list, so the checkpoint they
            // name is one of it.
            let producer = list
                .checkpoints
                .get(*position as usize)
                .with_context(|| format!("the claim's records name checkpoint {position}"))?;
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

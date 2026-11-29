//! How a claim's stages are wired, judged by Raster.
//!
//! Raster pins a pipeline as a structure: for each stage its program, and
//! for each input the one earlier stage or the one run input value it is.
//! Its checks hold a claim's checkpoints to that structure, and its check
//! program proves the first one that fails. Nothing here judges anything:
//! this module gives Raster's checks a fetched claim, and wraps the proof
//! for a contract.
//!
//! One thing Raster's proof cannot show. Its checks read a stage's input list
//! through its authorization program, which stops on a list it cannot read,
//! so no proof can be made of such a stage. A claim that commits to such a
//! list is void by a contract's own rule, and is reported here as
//! [`Found::Unreadable`].

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use blockchain_rules::checks::ClaimSubmission;
use blockchain_rules::registry::Procedure;
use procedure_definition::pipeline_manifest::{self, PipelineManifest};
use procedure_definition::CheckpointList;
use raster_core::authorization::{AuthorizationJournal, ManifestedInputs};
use raster_core::pipeline_structure::challenge::{
    CheckInput, CheckJournal, CheckMode, CheckScope, PipelineFaultJournal,
};
use raster_core::pipeline_structure::checks::{
    check_pipeline, check_stage, ClaimView, PipelineEvidence, PipelineFaultKind, Scope,
    StageEvidence, Verdict,
};
use raster_core::pipeline_structure::commitment::PipelineClaim;
use raster_core::pipeline_structure::PipelineStructure;
use raster_prover::authorization::{
    authorization_guest_image_id, authorize_external_inputs, journal_of_manifest,
};
use raster_prover::pipeline_check::{prove_check, verify_check_receipt};
use risc0_zkvm::{InnerReceipt, LocalProver, Prover, ProverOpts, Receipt};
use sha2::{Digest, Sha256};

use crate::posted::{stage_dir_name, INPUT_MANIFEST_JSON};

/// What is wrong with how a claim is wired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Found {
    /// A fault Raster's check shows, and its check program proves.
    Fault {
        scope: Scope,
        fault: PipelineFaultKind,
    },
    /// A stage whose input list Raster's authorization program cannot read.
    Unreadable { stage: u32, reason: String },
}

impl Found {
    /// The checkpoint the finding is about, when it is about one.
    pub fn checkpoint(&self) -> Option<u32> {
        match self {
            Self::Fault {
                fault: PipelineFaultKind::Identity { stage },
                ..
            }
            | Self::Fault {
                fault: PipelineFaultKind::Input { stage, .. },
                ..
            }
            | Self::Unreadable { stage, .. } => Some(*stage),
            Self::Fault { .. } => None,
        }
    }
}

impl std::fmt::Display for Found {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fault { fault, .. } => write!(f, "{fault}"),
            Self::Unreadable { stage, reason } => {
                write!(
                    f,
                    "the input list of stage {stage} cannot be read: {reason}"
                )
            }
        }
    }
}

/// A claim as Raster reads it: its header and checkpoints, the structure it
/// is of, and where each stage's input list is.
pub struct Wiring {
    claim: PipelineClaim,
    header: Vec<u8>,
    structure: PipelineStructure,
    claim_dir: PathBuf,
}

/// A wiring fault proven and wrapped: one Groth16 proof of Raster's check
/// program.
pub struct Proven {
    pub receipt: Receipt,
    pub journal: PipelineFaultJournal,
}

impl Wiring {
    /// The claim as a contract holds it, with every leaf its header commits
    /// to.
    ///
    /// The header is the one a contract makes of the submission: of the
    /// procedure's structure and registered inputs, and over the values the
    /// claim posted. `run_manifest` is the pipeline prepared here for the
    /// same procedure, with its inputs file: it gives the structure itself
    /// and the values of the inputs an import gives. `claim_dir` holds each
    /// stage's input list as the claim posted it.
    pub fn read(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        list: &CheckpointList,
        claim_dir: &Path,
    ) -> Result<Self> {
        let text = fs::read_to_string(run_manifest)
            .with_context(|| format!("failed to read {}", run_manifest.display()))?;
        let structure = PipelineManifest::parse(&text)
            .with_context(|| format!("failed to read the pipeline of {}", run_manifest.display()))?
            .locked_structure(run_manifest.parent().unwrap_or(Path::new(".")))?;
        ensure!(
            hex::encode(structure.digest()) == procedure.structure_digest,
            "the pipeline prepared at {} is of structure {}, and the procedure's is {}",
            run_manifest.display(),
            hex::encode(structure.digest()),
            procedure.structure_digest
        );
        let header = submission
            .header(
                &procedure.structure_digest,
                &procedure.inputs,
                &submission.posted_run_inputs(),
            )
            .map_err(|rejection| anyhow!("a contract makes no header of the claim: {rejection}"))?;
        // The leaves: a run's own input as the claim states it, and an
        // import's from the import here.
        let own = pipeline_manifest::read_inputs(run_manifest)?;
        let mut inputs = std::collections::BTreeMap::new();
        for stated in &submission.raster.inputs {
            let registered = procedure
                .inputs
                .iter()
                .any(|pinned| pinned.name == stated.name);
            let values: Vec<String> = if registered {
                own.get(&stated.name)
                    .with_context(|| {
                        format!(
                            "the pipeline prepared here gives no `{}`, which the procedure \
                             registers",
                            stated.name
                        )
                    })?
                    .iter()
                    .map(|value| value.commitment.clone())
                    .collect()
            } else {
                stated.values.clone()
            };
            let values = values
                .iter()
                .map(|value| {
                    procedure_definition::encoding::parse_hash(value)
                        .with_context(|| format!("`{value}` is no 32-byte commitment"))
                })
                .collect::<Result<Vec<_>>>()?;
            inputs.insert(stated.name.clone(), values);
        }
        let checkpoints = list
            .checkpoints
            .iter()
            .map(procedure_definition::checkpoint::raster_checkpoint)
            .collect::<Result<Vec<_>>>()?;
        let claim = PipelineClaim {
            header,
            checkpoints,
            inputs,
        };
        claim.leaves_match_header().map_err(|why| {
            anyhow!("the claim's files are not what its header commits to: {why}")
        })?;
        let header = postcard::to_allocvec(&claim.header).context("failed to encode the header")?;
        Ok(Self {
            claim,
            header,
            structure,
            claim_dir: claim_dir.to_path_buf(),
        })
    }

    /// Raster's claim digest: the SHA-256 of the header.
    pub fn claim_digest(&self) -> [u8; 32] {
        Sha256::digest(&self.header).into()
    }

    fn view(&self) -> Result<ClaimView<'_>> {
        ClaimView::new(&self.claim.header, &self.structure).map_err(|e| anyhow!("{e}"))
    }

    /// The input list stage `stage`'s checkpoint commits to.
    fn input_list(&self, stage: u32) -> Result<Vec<u8>> {
        let checkpoint = &self.claim.checkpoints[stage as usize];
        let path = self
            .claim_dir
            .join(stage_dir_name(&checkpoint.name)?)
            .join(INPUT_MANIFEST_JSON);
        let list = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        ensure!(
            Sha256::digest(&list).as_slice() == checkpoint.input_manifest_commitment.as_slice(),
            "{} is not the input list checkpoint {stage} (`{}`) commits to",
            path.display(),
            checkpoint.name
        );
        Ok(list)
    }

    /// The first thing wrong, looked for in Raster's order: the pipeline as
    /// a whole, then each stage. Nothing is proven.
    pub fn first(&self) -> Result<Option<Found>> {
        let view = self.view()?;
        let fault = |scope, fault| Ok(Some(Found::Fault { scope, fault }));
        let Ok(layout) = &view.layout else {
            return fault(Scope::Pipeline, PipelineFaultKind::Layout { repeat: None });
        };
        if let Verdict::Fault(kind) = check_pipeline(&view, &self.claim.pipeline_evidence(layout))
            .map_err(|e| anyhow!("the pipeline: {e}"))?
        {
            return fault(Scope::Pipeline, kind);
        }
        for stage in 0..self.claim.header.stage_count {
            let journal = match journal_of_manifest(&self.input_list(stage)?) {
                Ok(journal) => journal,
                Err(reason) => {
                    return Ok(Some(Found::Unreadable {
                        stage,
                        reason: reason.to_string(),
                    }))
                }
            };
            let evidence = self.stage_evidence(stage, Some(journal))?;
            if let Verdict::Fault(kind) =
                check_stage(&view, stage, &evidence).map_err(|e| anyhow!("stage {stage}: {e}"))?
            {
                return fault(Scope::Stage(stage), kind);
            }
        }
        Ok(None)
    }

    fn stage_evidence(
        &self,
        stage: u32,
        journal: Option<AuthorizationJournal>,
    ) -> Result<StageEvidence> {
        let view = self.view()?;
        match &view.layout {
            Ok(layout) => self.claim.stage_evidence(layout, stage, journal),
            // With no layout the check reads the opened checkpoint and
            // nothing else.
            Err(_) => self
                .claim
                .open_checkpoint(stage)
                .map(|checkpoint| StageEvidence {
                    checkpoint,
                    authorization: None,
                    producers: Default::default(),
                    inputs: Default::default(),
                }),
        }
        .with_context(|| format!("the claim has no stage {stage}"))
    }

    /// Prove the fault in `scope` with Raster's check program, and wrap the
    /// proof for a contract. A stage that takes inputs is proven on its
    /// input list as Raster's authorization program reads it.
    pub fn prove(&self, scope: Scope) -> Result<Proven> {
        let view = self.view()?;
        let (scope, authorization) = match scope {
            Scope::Pipeline => {
                let evidence = match &view.layout {
                    Ok(layout) => self.claim.pipeline_evidence(layout),
                    Err(_) => PipelineEvidence {
                        count_producers: Default::default(),
                        result: None,
                    },
                };
                (CheckScope::Pipeline(evidence), None)
            }
            Scope::Stage(stage) => {
                let takes_inputs = view
                    .layout
                    .as_ref()
                    .ok()
                    .and_then(|layout| layout.stages.get(stage as usize))
                    .is_some_and(|expected| !expected.inputs.is_empty());
                let (receipt, journal) = if takes_inputs {
                    let (receipt, journal) = authorize_external_inputs(&ManifestedInputs {
                        manifest_bytes: self.input_list(stage)?,
                    });
                    (Some(receipt), Some(journal))
                } else {
                    (None, None)
                };
                let evidence = self.stage_evidence(stage, journal)?;
                (CheckScope::Stage { stage, evidence }, receipt)
            }
        };
        let input = CheckInput {
            header: self.header.clone(),
            structure: postcard::to_allocvec(&self.structure)
                .context("failed to encode the structure")?,
            mode: CheckMode::Fault,
            scope,
            authorization_image_id: authorization
                .as_ref()
                .map(|_| authorization_guest_image_id()),
        };
        let (receipt, _) = prove_check(&input, authorization).map_err(|e| anyhow!("{e}"))?;
        let receipt = wrap(&receipt)?;
        let CheckJournal::Fault(journal) =
            verify_check_receipt(&receipt).map_err(|e| anyhow!("{e}"))?
        else {
            anyhow::bail!("the wrapped proof states no fault");
        };
        ensure!(
            journal.claim_digest == self.claim_digest(),
            "the wrapped proof is of another claim"
        );
        Ok(Proven { receipt, journal })
    }
}

/// One Groth16 proof in place of a proof made of several. Raster's own
/// wrapping takes only a fault proof of a trace, so this calls RISC Zero's.
/// The prover is the local one whatever the environment selects, as Raster's
/// is.
fn wrap(receipt: &Receipt) -> Result<Receipt> {
    if matches!(receipt.inner, InnerReceipt::Groth16(_)) {
        return Ok(receipt.clone());
    }
    raster_prover::compression::compression_ready().map_err(|e| anyhow!("{e}"))?;
    let prover = LocalProver::new("iwebs-wiring");
    let succinct = prover
        .compress(&ProverOpts::succinct(), receipt)
        .context("failed to compress the wiring proof")?;
    let wrapped = prover
        .compress(&ProverOpts::groth16(), &succinct)
        .context("failed to wrap the wiring proof")?;
    ensure!(
        matches!(wrapped.inner, InnerReceipt::Groth16(_)),
        "the wrapping did not return a Groth16 proof"
    );
    Ok(wrapped)
}

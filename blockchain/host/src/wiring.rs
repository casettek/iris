//! How a claim's stages are wired, judged by Raster.
//!
//! Raster pins a pipeline as a structure: for each stage its program, and
//! for each input the one earlier stage or the one run input value it is.
//! Its checks hold a claim's checkpoints to that structure, and its check
//! program proves the first one that fails. Nothing here judges anything:
//! this module gives Raster's checks a claim, and wraps the proof for a
//! contract.
//!
//! A claim posts the hashes of its checkpoints and not the checkpoints. A
//! check reads a few checkpoints, each opened under the claim's root, so
//! whoever holds the hashes and those few checkpoints can make it. The
//! checks are given a claim in one of four readings:
//!
//! - its header alone ([`Wiring::read_header`]): what a challenger holds
//!   before it has run anything;
//! - its header with every checkpoint ([`Wiring::read`]): a claimer's, or a
//!   challenger's own once its run made the same ones;
//! - its hashes with the checkpoints a challenger knows
//!   ([`Wiring::read_known`]): its own where their hashes are the claim's,
//!   and one a defender showed;
//! - its header with one checkpoint swapped for a challenger's
//!   ([`Wiring::read_swapped`]): what a defender holds that checkpoint to.
//!
//! One thing Raster's proof cannot show. Its checks read a stage's input list
//! through its authorization program, which stops on a list it cannot read,
//! so no proof can be made of such a stage. A claim that commits to such a
//! list is void by a contract's own rule, and is reported here as
//! [`Found::Unreadable`].

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use blockchain_rules::checks::ClaimSubmission;
use blockchain_rules::registry::Procedure;
use procedure_definition::checkpoint::{checkpoint_hashes, checkpoints_root, raster_checkpoint};
use procedure_definition::encoding::parse_hash;
use procedure_definition::pipeline_manifest::{self, PipelineManifest};
use procedure_definition::{Checkpoint, CheckpointList};
use raster_core::authorization::{AuthorizationJournal, ManifestedInputs};
use raster_core::pipeline_structure::challenge::{
    CheckInput, CheckJournal, CheckMode, CheckScope, PipelineFaultJournal,
};
use raster_core::pipeline_structure::checks::{
    check_pipeline, check_stage, ClaimView, PipelineEvidence, PipelineFaultKind, Scope,
    StageEvidence, Verdict,
};
use raster_core::pipeline_structure::commitment::{
    OpenedCheckpoint, PipelineClaim, StageCheckpoint,
};
use raster_core::pipeline_structure::{tree, Expected, Layout, PipelineStructure};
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

/// A claim as Raster reads it: its header, the hashes of its checkpoints,
/// the checkpoints that are known, the structure it is of, and where each
/// known stage's input list is.
pub struct Wiring {
    /// The header and the run inputs' values. Its checkpoints are not read:
    /// the known ones are in `known`.
    claim: PipelineClaim,
    header: Vec<u8>,
    structure: PipelineStructure,
    /// The hash of every checkpoint of the claim. Empty for a header alone.
    leaves: Vec<[u8; 32]>,
    /// The checkpoints whose contents are known, each hashing to its leaf.
    known: BTreeMap<u32, StageCheckpoint>,
    claim_dir: Option<PathBuf>,
    /// An input list given in place of the directory's, by stage.
    lists: BTreeMap<u32, Vec<u8>>,
}

/// A wiring fault proven and wrapped: one Groth16 proof of Raster's check
/// program.
pub struct Proven {
    pub receipt: Receipt,
    pub journal: PipelineFaultJournal,
}

impl Wiring {
    /// The claim as a contract holds it, with every checkpoint its header
    /// commits to.
    ///
    /// The header is the one a contract makes of the submission: of the
    /// procedure's structure and registered inputs, and over the values the
    /// claim posted. `run_manifest` is the pipeline prepared here for the
    /// same procedure, with its inputs file: it gives the structure itself
    /// and the values of the inputs an import gives. `list` is checkpoints
    /// that hash to the claim's, and `claim_dir` holds each one's input list.
    pub fn read(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        list: &CheckpointList,
        claim_dir: &Path,
    ) -> Result<Self> {
        let hashes = checkpoint_hashes(list)?;
        let known: Vec<(u32, &Checkpoint)> = list
            .checkpoints
            .iter()
            .enumerate()
            .map(|(index, checkpoint)| (index as u32, checkpoint))
            .collect();
        Self::build(
            run_manifest,
            submission,
            procedure,
            &hashes,
            &known,
            Some(claim_dir),
        )
    }

    /// The claim's header alone. Raster's checks say of it whether its list
    /// of stages is the pipeline's and whether its result is at the result
    /// stage, and read no checkpoint for either.
    pub fn read_header(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
    ) -> Result<Self> {
        Self::build(run_manifest, submission, procedure, &[], &[], None)
    }

    /// The claim as a challenger holds it: `hashes` are the hashes it
    /// posted, and `known` the checkpoints whose contents the challenger
    /// has, by position. Those are its own where their hashes are the
    /// claim's, whose input lists `claim_dir` holds, and a checkpoint a
    /// defender showed, whose input list is given with
    /// [`Self::with_input_list`].
    pub fn read_known(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        hashes: &[String],
        known: &[(u32, &Checkpoint)],
        claim_dir: &Path,
    ) -> Result<Self> {
        Self::build(
            run_manifest,
            submission,
            procedure,
            hashes,
            known,
            Some(claim_dir),
        )
    }

    /// The claim with the checkpoint at `stage` swapped for a challenger's,
    /// which commits to `input_list`: what a contract holds a linking proof
    /// to. `list` is the claim's own checkpoints and `claim_dir` holds their
    /// input lists, so this is a defender's reading. Raster's checks then
    /// hold the challenger's checkpoint to the claim's own earlier ones.
    #[allow(clippy::too_many_arguments)]
    pub fn read_swapped(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        list: &CheckpointList,
        claim_dir: &Path,
        stage: u32,
        checkpoint: &Checkpoint,
        input_list: &[u8],
    ) -> Result<Self> {
        let mut list = list.clone();
        *list
            .checkpoints
            .get_mut(stage as usize)
            .with_context(|| format!("the claim has no stage {stage}"))? = checkpoint.clone();
        let mut submission = submission.clone();
        submission.checkpoints_root = checkpoints_root(&checkpoint_hashes(&list)?)?;
        Ok(
            Self::read(run_manifest, &submission, procedure, &list, claim_dir)?
                .with_input_list(stage, input_list),
        )
    }

    /// Read stage `stage`'s input list from these bytes, in place of the
    /// directory's.
    pub fn with_input_list(mut self, stage: u32, input_list: &[u8]) -> Self {
        self.lists.insert(stage, input_list.to_vec());
        self
    }

    fn build(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        hashes: &[String],
        known: &[(u32, &Checkpoint)],
        claim_dir: Option<&Path>,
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
        let mut inputs = BTreeMap::new();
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
                    parse_hash(value).with_context(|| format!("`{value}` is no 32-byte commitment"))
                })
                .collect::<Result<Vec<_>>>()?;
            inputs.insert(stated.name.clone(), values);
        }

        let leaves = hashes
            .iter()
            .map(|hash| parse_hash(hash).with_context(|| format!("`{hash}` is no checkpoint hash")))
            .collect::<Result<Vec<_>>>()?;
        if !leaves.is_empty() {
            ensure!(
                u32::try_from(leaves.len()).ok() == Some(header.stage_count)
                    && tree::root(&leaves) == header.checkpoints_root,
                "the checkpoint hashes are not the ones the claim's header commits to"
            );
        }
        let mut opened = BTreeMap::new();
        for (stage, checkpoint) in known {
            let checkpoint = raster_checkpoint(checkpoint)?;
            ensure!(
                leaves.get(*stage as usize) == Some(&checkpoint.leaf()),
                "the checkpoint given for stage {stage} (`{}`) does not hash to the claim's",
                checkpoint.name
            );
            opened.insert(*stage, checkpoint);
        }
        // The run inputs' values are the ones the header's roots name.
        for (name, values) in &inputs {
            let reference = header
                .inputs
                .get(name)
                .with_context(|| format!("the header names no run input `{name}`"))?;
            let input_leaves: Vec<_> = values.iter().map(tree::input_leaf).collect();
            ensure!(
                u32::try_from(values.len()).ok() == Some(reference.len)
                    && tree::root(&input_leaves) == reference.root,
                "the values of run input `{name}` do not hash to the header's root for it"
            );
        }
        let encoded = postcard::to_allocvec(&header).context("failed to encode the header")?;
        Ok(Self {
            claim: PipelineClaim {
                header,
                checkpoints: Vec::new(),
                inputs,
            },
            header: encoded,
            structure,
            leaves,
            known: opened,
            claim_dir: claim_dir.map(Path::to_path_buf),
            lists: BTreeMap::new(),
        })
    }

    /// Raster's claim digest: the SHA-256 of the header.
    pub fn claim_digest(&self) -> [u8; 32] {
        Sha256::digest(&self.header).into()
    }

    fn view(&self) -> Result<ClaimView<'_>> {
        ClaimView::new(&self.claim.header, &self.structure).map_err(|e| anyhow!("{e}"))
    }

    /// A known checkpoint with its path under the claim's root. `None` for
    /// one whose contents are not known: Raster's check then says which
    /// checkpoint it was not given.
    fn open_checkpoint(&self, stage: u32) -> Option<OpenedCheckpoint> {
        Some(OpenedCheckpoint {
            checkpoint: self.known.get(&stage)?.clone(),
            opening: tree::open(&self.leaves, stage),
        })
    }

    /// The input list stage `stage`'s checkpoint commits to.
    fn input_list(&self, stage: u32) -> Result<Vec<u8>> {
        let checkpoint = self
            .known
            .get(&stage)
            .with_context(|| format!("the checkpoint of stage {stage} is not known here"))?;
        let (list, from) = match self.lists.get(&stage) {
            Some(list) => (list.clone(), String::from("the input list given")),
            None => {
                let path = self
                    .claim_dir
                    .as_ref()
                    .context("no directory holds the claim's input lists")?
                    .join(stage_dir_name(&checkpoint.name)?)
                    .join(INPUT_MANIFEST_JSON);
                let list = fs::read(&path)
                    .with_context(|| format!("failed to read {}", path.display()))?;
                (list, path.display().to_string())
            }
        };
        ensure!(
            Sha256::digest(&list).as_slice() == checkpoint.input_manifest_commitment.as_slice(),
            "{from} is not the input list checkpoint {stage} (`{}`) commits to",
            checkpoint.name
        );
        Ok(list)
    }

    /// The first thing wrong, looked for in Raster's order: the pipeline as
    /// a whole, then each stage whose checkpoint is known. Nothing is
    /// proven. Of a header alone, only what the header shows by itself is
    /// looked for.
    pub fn first(&self) -> Result<Option<Found>> {
        let view = self.view()?;
        let fault = |scope, fault| Ok(Some(Found::Fault { scope, fault }));
        let Ok(layout) = &view.layout else {
            return fault(Scope::Pipeline, PipelineFaultKind::Layout { repeat: None });
        };
        match check_pipeline(&view, &self.pipeline_evidence(layout)) {
            Ok(Verdict::Fault(kind)) => return fault(Scope::Pipeline, kind),
            Ok(Verdict::Consistent) => {}
            // A checkpoint the check reads is not known here: the header
            // alone has none, and a challenger has those that are its own.
            Err(_) if self.known.len() < self.claim.header.stage_count as usize => {}
            Err(error) => return Err(anyhow!("the pipeline: {error}")),
        }
        for stage in self.known.keys() {
            if let Some(found) = self.stage(*stage)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// What is wrong with stage `stage`: its program, or an input it
    /// loaded. Nothing is proven.
    pub fn stage(&self, stage: u32) -> Result<Option<Found>> {
        let view = self.view()?;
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
        Ok(
            match check_stage(&view, stage, &evidence).map_err(|e| anyhow!("stage {stage}: {e}"))? {
                Verdict::Fault(fault) => Some(Found::Fault {
                    scope: Scope::Stage(stage),
                    fault,
                }),
                Verdict::Consistent => None,
            },
        )
    }

    /// The evidence a check of the pipeline as a whole reads: the
    /// checkpoints of the stages that decided run-time counts, and the
    /// result's. One that is not known is left out, and the check says so.
    fn pipeline_evidence(&self, layout: &Layout) -> PipelineEvidence {
        PipelineEvidence {
            count_producers: layout
                .runtime_counts
                .iter()
                .filter_map(|count| {
                    Some((
                        count.source_stage,
                        self.open_checkpoint(count.source_stage)?,
                    ))
                })
                .collect(),
            result: self.open_checkpoint(self.claim.header.result.stage),
        }
    }

    /// The evidence a check of stage `stage` reads: its checkpoint, its
    /// producers' checkpoints and the run input values it loads, as the
    /// layout names them. With no layout the check reads the checkpoint and
    /// nothing else.
    fn stage_evidence(
        &self,
        stage: u32,
        journal: Option<AuthorizationJournal>,
    ) -> Result<StageEvidence> {
        let view = self.view()?;
        let mut evidence = StageEvidence {
            checkpoint: self
                .open_checkpoint(stage)
                .with_context(|| format!("the checkpoint of stage {stage} is not known here"))?,
            authorization: None,
            producers: Default::default(),
            inputs: Default::default(),
        };
        let Ok(layout) = &view.layout else {
            return Ok(evidence);
        };
        evidence.authorization = journal;
        if let Some(expected) = layout.stages.get(stage as usize) {
            for source in expected.inputs.values() {
                match source {
                    Expected::Output(producer) => {
                        if let Some(opened) = self.open_checkpoint(*producer) {
                            evidence.producers.insert(*producer, opened);
                        }
                    }
                    Expected::Input { input, index } => {
                        if let Some(opened) = self.claim.open_input(input, *index) {
                            evidence
                                .inputs
                                .entry(input.clone())
                                .or_default()
                                .insert(*index, opened);
                        }
                    }
                }
            }
        }
        Ok(evidence)
    }

    /// Prove the fault in `scope` with Raster's check program, and wrap the
    /// proof for a contract. A stage that takes inputs is proven on its
    /// input list as Raster's authorization program reads it.
    pub fn prove(&self, scope: Scope) -> Result<Proven> {
        let view = self.view()?;
        let (scope, authorization) = match scope {
            Scope::Pipeline => {
                let evidence = match &view.layout {
                    Ok(layout) => self.pipeline_evidence(layout),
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

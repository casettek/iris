//! How a claim's stages are wired and defended, judged by Raster.
//!
//! Every honest stage has one canonical checkpoint leaf (display name excluded)
//! and one canonical `input_manifest.json` commitment determined purely by its
//! expected producers and run inputs. `pipeline_check` verifies wiring and
//! canonical manifests without reading manifest files or verifying an
//! authorization proof, and `pipeline_defence` composes consistency (+ an
//! optional transition window) into one Groth16 proof for `IwebsClaims.defendChallenge`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{anyhow, ensure, Context, Result};
use blockchain_rules::checks::ClaimSubmission;
use blockchain_rules::registry::Procedure;
use procedure_definition::checkpoint::{checkpoint_hashes, raster_checkpoint};
use procedure_definition::encoding::parse_hash;
use procedure_definition::pipeline_manifest::{self, PipelineManifest};
use procedure_definition::{Checkpoint, CheckpointList};
use raster_core::pipeline_structure::challenge::{
    CheckInput, CheckJournal, CheckMode, CheckScope, DefenceInput, DefenceJournal,
    ExecutionDispute, PipelineChallenge, PipelineFaultJournal, WindowEvidence,
};
use raster_core::pipeline_structure::checks::{
    check_pipeline, check_stage, ClaimView, PipelineEvidence, PipelineFaultKind, Scope,
    StageEvidence, Verdict,
};
use raster_core::pipeline_structure::commitment::{
    OpenedCheckpoint, PipelineClaim, StageCheckpoint,
};
use raster_core::pipeline_structure::{tree, Expected, Layout, PipelineStructure};
use raster_core::transition::{TraceCommitmentHeader, TransitionJournal};
use raster_prover::pipeline_check::{
    pipeline_check_guest_image_id, prove_check, prove_pipeline_defence, transition_guest_image_id,
    verify_check_receipt, verify_pipeline_defence,
};
use risc0_zkvm::{InnerReceipt, LocalProver, Prover, ProverOpts, Receipt};
use sha2::{Digest, Sha256};

/// What is wrong with how a claim is wired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Found {
    /// A fault Raster's check shows, and its check program proves.
    Fault {
        scope: Scope,
        fault: PipelineFaultKind,
    },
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
                fault: PipelineFaultKind::Input { stage },
                ..
            } => Some(*stage),
            Self::Fault { .. } => None,
        }
    }
}

impl std::fmt::Display for Found {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fault { fault, .. } => write!(f, "{fault}"),
        }
    }
}

/// A claim as Raster reads it: its header, the canonical hashes of its
/// checkpoints, the checkpoints that are known, and the structure it is of.
pub struct Wiring {
    claim: PipelineClaim,
    header: Vec<u8>,
    structure: PipelineStructure,
    leaves: Vec<[u8; 32]>,
    known: BTreeMap<u32, StageCheckpoint>,
}

/// A wiring fault proven and wrapped: one Groth16 proof of Raster's check
/// program.
pub struct Proven {
    pub receipt: Receipt,
    pub journal: PipelineFaultJournal,
}

/// A defence proven and wrapped: one Groth16 proof of Raster's defence program.
pub struct ProvenDefence {
    pub receipt: Receipt,
    pub journal: DefenceJournal,
}

impl Wiring {
    /// The claim as a contract holds it, with every checkpoint its header
    /// commits to.
    pub fn read(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        list: &CheckpointList,
    ) -> Result<Self> {
        let hashes = checkpoint_hashes(list)?;
        let known: Vec<(u32, &Checkpoint)> = list
            .checkpoints
            .iter()
            .enumerate()
            .map(|(index, checkpoint)| (index as u32, checkpoint))
            .collect();
        Self::build(run_manifest, submission, procedure, &hashes, &known)
    }

    /// The claim's header alone. Raster's checks say of it whether its list
    /// of stages is the pipeline's and whether its result is at the result
    /// stage, and read no checkpoint for either.
    pub fn read_header(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
    ) -> Result<Self> {
        Self::build(run_manifest, submission, procedure, &[], &[])
    }

    /// The claim as a challenger holds it: `hashes` are the hashes it posted,
    /// and `known` the checkpoints whose contents the challenger knows (its
    /// own where their canonical hashes match the claim's).
    pub fn read_known(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        hashes: &[String],
        known: &[(u32, &Checkpoint)],
    ) -> Result<Self> {
        Self::build(run_manifest, submission, procedure, hashes, known)
    }

    fn build(
        run_manifest: &Path,
        submission: &ClaimSubmission,
        procedure: &Procedure,
        hashes: &[String],
        known: &[(u32, &Checkpoint)],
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
        })
    }

    /// Raster's claim digest: the SHA-256 of the header.
    pub fn claim_digest(&self) -> [u8; 32] {
        Sha256::digest(&self.header).into()
    }

    fn view(&self) -> Result<ClaimView<'_>> {
        ClaimView::new(&self.claim.header, &self.structure).map_err(|e| anyhow!("{e}"))
    }

    fn open_checkpoint(&self, stage: u32) -> Option<OpenedCheckpoint> {
        Some(OpenedCheckpoint {
            checkpoint: self.known.get(&stage)?.clone(),
            opening: tree::open(&self.leaves, stage),
        })
    }

    /// The first thing wrong, looked for in Raster's order: the pipeline as
    /// a whole, then each stage whose checkpoint is known. Nothing is proven.
    pub fn first(&self) -> Result<Option<Found>> {
        let view = self.view()?;
        let fault = |scope, fault| Ok(Some(Found::Fault { scope, fault }));
        let Ok(layout) = &view.layout else {
            return fault(Scope::Pipeline, PipelineFaultKind::Layout { repeat: None });
        };
        match check_pipeline(&view, &self.pipeline_evidence(layout)) {
            Ok(Verdict::Fault(kind)) => return fault(Scope::Pipeline, kind),
            Ok(Verdict::Consistent) => {}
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

    /// What is wrong with stage `stage`: its program or canonical input
    /// manifest. Nothing is proven.
    pub fn stage(&self, stage: u32) -> Result<Option<Found>> {
        let view = self.view()?;
        let evidence = self.stage_evidence(stage)?;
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

    fn stage_evidence(&self, stage: u32) -> Result<StageEvidence> {
        let view = self.view()?;
        let mut evidence = StageEvidence {
            checkpoint: self
                .open_checkpoint(stage)
                .with_context(|| format!("the checkpoint of stage {stage} is not known here"))?,
            producers: Default::default(),
            inputs: Default::default(),
        };
        let Ok(layout) = &view.layout else {
            return Ok(evidence);
        };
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

    fn check_input(&self, scope: Scope, mode: CheckMode) -> Result<CheckInput> {
        let view = self.view()?;
        let check_scope = match scope {
            Scope::Pipeline => {
                let evidence = match &view.layout {
                    Ok(layout) => self.pipeline_evidence(layout),
                    Err(_) => PipelineEvidence {
                        count_producers: Default::default(),
                        result: None,
                    },
                };
                CheckScope::Pipeline(evidence)
            }
            Scope::Stage(stage) => CheckScope::Stage {
                stage,
                evidence: self.stage_evidence(stage)?,
            },
        };
        Ok(CheckInput {
            header: self.header.clone(),
            structure: postcard::to_allocvec(&self.structure)
                .context("failed to encode the structure")?,
            mode,
            scope: check_scope,
        })
    }

    /// Prove a wiring fault in `scope` with Raster's check program, and wrap
    /// the proof to Groth16 for `IwebsClaims.voidClaim`.
    pub fn prove(&self, scope: Scope) -> Result<Proven> {
        let input = self.check_input(scope, CheckMode::Fault)?;
        let (receipt, _) = prove_check(&input).map_err(|e| anyhow!("{e}"))?;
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

    /// Prove a `Pipeline` consistency defence (`DefenceReason::Consistent`),
    /// wrapped to Groth16 for `IwebsClaims.defendChallenge`.
    pub fn defend_pipeline(&self) -> Result<ProvenDefence> {
        let challenge = PipelineChallenge::Pipeline {
            header: self.header.clone(),
        };
        self.prove_defence(Scope::Pipeline, &challenge, None)
    }

    /// Prove a `Stage` consistency defence (`DefenceReason::Consistent`) when
    /// a malicious challenger claimed the claim's own honest output `O'`,
    /// wrapped to Groth16 for `IwebsClaims.defendChallenge`.
    pub fn defend_stage_consistent(&self, stage: u32) -> Result<ProvenDefence> {
        let checkpoint = self
            .open_checkpoint(stage)
            .with_context(|| format!("the checkpoint of stage {stage} is not known here"))?;
        let challenge = PipelineChallenge::Stage {
            header: self.header.clone(),
            stage,
            checkpoint,
            execution: None,
        };
        self.prove_defence(Scope::Stage(stage), &challenge, None)
    }

    /// Prove a `Stage` execution defence (`DefenceReason::Refuted` or
    /// `DefenceReason::Mislabelled`), composing canonical consistency of
    /// `stage` with `window_receipt` and wrapping to Groth16 for
    /// `IwebsClaims.defendChallenge`.
    pub fn defend_stage_execution(
        &self,
        stage: u32,
        trace_header: TraceCommitmentHeader,
        claimed_output: [u8; 32],
        window_receipt: Receipt,
        window_journal: TransitionJournal,
    ) -> Result<ProvenDefence> {
        let checkpoint = self
            .open_checkpoint(stage)
            .with_context(|| format!("the checkpoint of stage {stage} is not known here"))?;
        let challenge = PipelineChallenge::Stage {
            header: self.header.clone(),
            stage,
            checkpoint,
            execution: Some(ExecutionDispute {
                trace_commitment_header: trace_header,
                claimed_output: claimed_output.to_vec(),
            }),
        };
        let window = WindowEvidence {
            journal: window_journal,
            transition_image_id: transition_guest_image_id(),
        };
        self.prove_defence(
            Scope::Stage(stage),
            &challenge,
            Some((window, window_receipt)),
        )
    }

    fn prove_defence(
        &self,
        scope: Scope,
        challenge: &PipelineChallenge,
        window: Option<(WindowEvidence, Receipt)>,
    ) -> Result<ProvenDefence> {
        let check_input = self.check_input(scope, CheckMode::Consistency)?;
        let (check_receipt, check_journal) =
            prove_check(&check_input).map_err(|e| anyhow!("{e}"))?;
        let CheckJournal::Consistent(consistency) = check_journal else {
            anyhow::bail!("consistency proof did not commit a ConsistencyJournal");
        };
        let (window_evidence, window_receipt) = match window {
            Some((evidence, receipt)) => (Some(evidence), Some(receipt)),
            None => (None, None),
        };
        let defence_input = DefenceInput {
            challenge_bytes: postcard::to_allocvec(challenge)
                .context("failed to encode the Raster challenge")?,
            consistency,
            consistency_image_id: pipeline_check_guest_image_id(),
            window: window_evidence,
        };
        let (receipt, _) = prove_pipeline_defence(&defence_input, check_receipt, window_receipt)
            .map_err(|e| anyhow!("{e}"))?;
        let receipt = wrap(&receipt)?;
        let journal = verify_pipeline_defence(&receipt).map_err(|e| anyhow!("{e}"))?;
        ensure!(
            journal.claim_digest == self.claim_digest(),
            "the wrapped defence is of another claim"
        );
        Ok(ProvenDefence { receipt, journal })
    }
}

/// One Groth16 proof in place of a composite/succinct proof.
fn wrap(receipt: &Receipt) -> Result<Receipt> {
    if matches!(receipt.inner, InnerReceipt::Groth16(_)) {
        return Ok(receipt.clone());
    }
    raster_prover::compression::compression_ready().map_err(|e| anyhow!("{e}"))?;
    let prover = LocalProver::new("iwebs-wiring");
    let succinct = prover
        .compress(&ProverOpts::succinct(), receipt)
        .context("failed to compress the proof")?;
    let wrapped = prover
        .compress(&ProverOpts::groth16(), &succinct)
        .context("failed to wrap the proof")?;
    ensure!(
        matches!(wrapped.inner, InnerReceipt::Groth16(_)),
        "the wrapping did not return a Groth16 proof"
    );
    Ok(wrapped)
}

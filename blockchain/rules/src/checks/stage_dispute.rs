//! The stage challenge and the rule for answering one, as a contract holds
//! them.
//!
//! These were Raster's (`raster_core::pipeline`) until Raster replaced its
//! pipeline commitment with a header over Merkle trees and its stage defence
//! with one that also proves the stage's place in a pinned structure. A
//! contract here checks neither yet: `IwebsChallenge` holds the checkpoint a
//! challenge gives and makes the refutation checks of [`defend`] itself. So
//! the encodings and the rule are kept here, as they were, and are IWEBS's
//! own.
//!
//! One thing is not as it was. A challenge's commitment was the claimer's
//! checkpoint, and a challenge had to state another output than it held. A
//! claim posts the hashes of its checkpoints now, so the commitment is the
//! challenger's own checkpoint, which holds the output the challenger states.
//! That a challenge disputes something is a contract's to say, from the hash
//! the claim has at the stage
//! ([`super::CheckpointHashes::admit_challenge`]).
//!
//! The encoding is postcard and must not change: a fault proof is held to
//! what these bytes name.

use std::collections::BTreeMap;

use raster_core::input::IndexWidth;
use raster_core::transition::{
    OutputAuthorization, TraceCommitmentHeader, TransitionJournal, TransitionState,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Where a stage's input came from. A dispute's one-stage commitment lists
/// none.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum InputBindingSource {
    External,
    Piped { stage: usize },
}

/// One stage's boundary: its program, its committed inputs and its output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageCheckpoint {
    pub name: String,
    pub program_commitment: Vec<u8>,
    pub input_manifest_commitment: Vec<u8>,
    pub input_bindings: BTreeMap<String, InputBindingSource>,
    pub output_payload_commitment: Vec<u8>,
    pub output_structural_commitment: Vec<u8>,
}

/// The commitment a stage challenge names: for a dispute, one stage and
/// nothing else.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineCommitment {
    pub stages: Vec<StageCheckpoint>,
    pub shape: PipelineShape,
}

impl PipelineCommitment {
    pub fn digest(&self) -> [u8; 32] {
        let bytes = postcard::to_allocvec(self).expect("a pipeline commitment is serializable");
        Sha256::digest(bytes).into()
    }
}

/// Empty in a dispute's commitment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineShape {
    pub spec_digest: Vec<u8>,
    pub repeats: Vec<RepeatResolution>,
}

/// Kept so the encoding stays what it was. A dispute's commitment has none.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepeatResolution {
    pub name: String,
    pub source_stage: Option<u32>,
    pub source_commitment: Vec<u8>,
    pub selector: String,
    pub width: IndexWidth,
    pub max: u32,
    pub resolved_count: u32,
}

/// A challenge to one stage: the commitment of the challenger's own
/// checkpoint of it, the challenger's trace of the stage, and the output that
/// trace ends in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageChallenge {
    #[serde(with = "serde_bytes")]
    pub pipeline_commitment_bytes: Vec<u8>,
    pub challenged_stage: u32,
    pub trace_commitment_header: TraceCommitmentHeader,
    #[serde(with = "serde_bytes")]
    pub claimed_output: Vec<u8>,
}

/// Why a challenge is false. Decided from the window's final state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DefenceReason {
    /// The challenger's trace is not an honest, complete execution of the
    /// stage.
    Refuted,
    /// The trace is honest, but ends in another output than the challenger
    /// stated.
    Mislabelled,
}

/// What [`defend`] reads: the challenge as posted, and the journal of a
/// transition receipt the caller has verified against `transition_image_id`.
#[derive(Clone, Serialize, Deserialize)]
pub struct DefenceInput {
    #[serde(with = "serde_bytes")]
    pub challenge_bytes: Vec<u8>,
    pub transition_journal: TransitionJournal,
    #[serde(with = "serde_bytes")]
    pub transition_image_id: Vec<u8>,
}

/// "Challenge `challenge_digest`, against stage `challenged_stage` of the
/// commitment `pipeline_commitment_digest`, is false."
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefenceJournal {
    pub challenge_digest: [u8; 32],
    pub pipeline_commitment_digest: [u8; 32],
    pub challenged_stage: u32,
    #[serde(with = "serde_bytes")]
    pub trace_commitment: Vec<u8>,
    pub reason: DefenceReason,
    /// The output honest execution of the trace ends in: `Some` exactly for
    /// [`DefenceReason::Mislabelled`].
    pub attested_output: Option<Vec<u8>>,
    #[serde(with = "serde_bytes")]
    pub transition_image_id: Vec<u8>,
    #[serde(with = "serde_bytes")]
    pub authorization_image_id: Vec<u8>,
}

/// Why a transition journal does not answer a challenge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefenceRefusal {
    UndecodableChallenge(String),
    UndecodablePipelineCommitment(String),
    StageOutOfRange {
        stage: u32,
        stages: usize,
    },
    /// The journal names another transition program than the one it was
    /// verified against.
    TransitionImageIdMismatch,
    /// The window was proven against another trace than the challenger's.
    AnotherTraceCommitment,
    /// The window runs another program than the challenged stage's.
    AnotherProgram,
    /// The window runs on other inputs than the challenged stage's.
    AnotherInputManifest,
    /// The window has not ended.
    WindowNotEnded,
    /// A window that matched the trace to its end but is not terminal.
    NotTerminal,
    /// A mislabel proof whose output is not established.
    OutputNotEstablished,
    /// The trace is honest and ends in the output the challenger stated: the
    /// challenge is true.
    OutputIsTheClaimed,
}

impl core::fmt::Display for DefenceRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UndecodableChallenge(e) => write!(f, "the challenge does not decode: {e}"),
            Self::UndecodablePipelineCommitment(e) => {
                write!(
                    f,
                    "the challenge's pipeline commitment does not decode: {e}"
                )
            }
            Self::StageOutOfRange { stage, stages } => {
                write!(
                    f,
                    "the challenge names stage {stage} of a {stages}-stage pipeline"
                )
            }
            Self::TransitionImageIdMismatch => write!(
                f,
                "the transition journal names a different transition image id than it was \
                 verified against"
            ),
            Self::AnotherTraceCommitment => {
                write!(
                    f,
                    "the window was proven against another trace commitment, not H_C"
                )
            }
            Self::AnotherProgram => {
                write!(
                    f,
                    "the window executes another program than the challenged stage's"
                )
            }
            Self::AnotherInputManifest => {
                write!(
                    f,
                    "the window executes on other inputs than the challenged stage's"
                )
            }
            Self::WindowNotEnded => write!(f, "the window has not ended"),
            Self::NotTerminal => write!(f, "a TerminalMatch window that is not terminal"),
            Self::OutputNotEstablished => {
                write!(f, "the mislabel proof establishes no output")
            }
            Self::OutputIsTheClaimed => write!(
                f,
                "H_C ends in the claimed output: the challenge is true, and no defence exists"
            ),
        }
    }
}

/// Whether a proven transition window answers a posted challenge, and the
/// journal that says so.
///
/// The window must be about this challenge: proven against the challenger's
/// trace, on the challenged stage's program and committed inputs. Then by its
/// final state: `Finished` is a refutation, the trace is not an honest and
/// complete execution; `TerminalMatch` is a mislabel proof, the trace is
/// honest and ends in an established output that is not the one stated.
pub fn defend(input: &DefenceInput) -> Result<DefenceJournal, DefenceRefusal> {
    let challenge_digest: [u8; 32] = Sha256::digest(&input.challenge_bytes).into();
    let challenge: StageChallenge = postcard::from_bytes(&input.challenge_bytes)
        .map_err(|e| DefenceRefusal::UndecodableChallenge(e.to_string()))?;
    let pipeline_commitment_digest: [u8; 32] =
        Sha256::digest(&challenge.pipeline_commitment_bytes).into();
    let pipeline: PipelineCommitment =
        postcard::from_bytes(&challenge.pipeline_commitment_bytes)
            .map_err(|e| DefenceRefusal::UndecodablePipelineCommitment(e.to_string()))?;
    let stage = usize::try_from(challenge.challenged_stage)
        .ok()
        .and_then(|index| pipeline.stages.get(index))
        .ok_or(DefenceRefusal::StageOutOfRange {
            stage: challenge.challenged_stage,
            stages: pipeline.stages.len(),
        })?;

    let journal = &input.transition_journal;
    if journal.transition_image_id != input.transition_image_id {
        return Err(DefenceRefusal::TransitionImageIdMismatch);
    }
    let trace_commitment = challenge.trace_commitment_header.digest();
    if journal.refuted_trace_commitment != trace_commitment {
        return Err(DefenceRefusal::AnotherTraceCommitment);
    }
    if journal.program_commitment != stage.program_commitment {
        return Err(DefenceRefusal::AnotherProgram);
    }
    if journal.input_manifest_commitment != stage.input_manifest_commitment {
        return Err(DefenceRefusal::AnotherInputManifest);
    }

    let (reason, attested_output) = match &journal.current_state {
        TransitionState::Finished => (DefenceReason::Refuted, None),
        TransitionState::TerminalMatch => {
            if !journal.window_is_terminal {
                return Err(DefenceRefusal::NotTerminal);
            }
            let OutputAuthorization::Established { output_commitment } =
                &journal.output_authorization
            else {
                return Err(DefenceRefusal::OutputNotEstablished);
            };
            if *output_commitment == challenge.claimed_output {
                return Err(DefenceRefusal::OutputIsTheClaimed);
            }
            (DefenceReason::Mislabelled, Some(output_commitment.clone()))
        }
        TransitionState::Init(_) | TransitionState::Next(_) => {
            return Err(DefenceRefusal::WindowNotEnded)
        }
    };

    Ok(DefenceJournal {
        challenge_digest,
        pipeline_commitment_digest,
        challenged_stage: challenge.challenged_stage,
        trace_commitment,
        reason,
        attested_output,
        transition_image_id: input.transition_image_id.clone(),
        authorization_image_id: journal.authorization_image_id.clone(),
    })
}

/// A challenge as a challenger's host admits one before posting it: it
/// decodes, it names a stage of its commitment, and that stage commits an
/// output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedChallenge {
    /// The digest of the commitment the challenge names.
    pub pipeline_digest: [u8; 32],
    pub challenged_stage: u32,
    /// The digest of the challenger's trace commitment header.
    pub trace_commitment: Vec<u8>,
}

/// Why a challenge is not one to post.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmissionRefusal {
    UndecodablePipelineCommitment(String),
    StageOutOfRange {
        stage: u32,
        stages: usize,
    },
    /// The disputed stage commits no output.
    UnitOutputStage,
    /// The challenger states another output than its own checkpoint holds.
    AnotherOutput,
}

impl core::fmt::Display for AdmissionRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UndecodablePipelineCommitment(e) => {
                write!(
                    f,
                    "the challenge's pipeline commitment does not decode: {e}"
                )
            }
            Self::StageOutOfRange { stage, stages } => {
                write!(
                    f,
                    "the challenge names stage {stage} of a {stages}-stage pipeline"
                )
            }
            Self::UnitOutputStage => write!(f, "the stage commits no output to dispute"),
            Self::AnotherOutput => write!(
                f,
                "the challenge states another output than the checkpoint it gives holds"
            ),
        }
    }
}

/// Whether a stage challenge is one to post: it is about a stage of its
/// commitment, which commits the output the challenge states.
pub fn admit(challenge: &StageChallenge) -> Result<AdmittedChallenge, AdmissionRefusal> {
    let pipeline: PipelineCommitment =
        postcard::from_bytes(&challenge.pipeline_commitment_bytes)
            .map_err(|e| AdmissionRefusal::UndecodablePipelineCommitment(e.to_string()))?;
    let stage = usize::try_from(challenge.challenged_stage)
        .ok()
        .and_then(|index| pipeline.stages.get(index))
        .ok_or(AdmissionRefusal::StageOutOfRange {
            stage: challenge.challenged_stage,
            stages: pipeline.stages.len(),
        })?;
    if stage.output_payload_commitment.is_empty() {
        return Err(AdmissionRefusal::UnitOutputStage);
    }
    if stage.output_payload_commitment != challenge.claimed_output {
        return Err(AdmissionRefusal::AnotherOutput);
    }
    Ok(AdmittedChallenge {
        pipeline_digest: Sha256::digest(&challenge.pipeline_commitment_bytes).into(),
        challenged_stage: challenge.challenged_stage,
        trace_commitment: challenge.trace_commitment_header.digest(),
    })
}

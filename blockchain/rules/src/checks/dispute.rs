//! One-round non-interactive challenge and defence rules using Raster's
//! `pipeline_defence` guest.

use ::common_identity::context::parse_id;
use raster_core::pipeline_structure::challenge::{DefenceJournal, DefenceReason};
use raster_core::pipeline_structure::checks::Scope;
use raster_core::pipeline_structure::commitment::PipelineClaim;
use raster_core::transition::TraceCommitmentHeader;
use serde::{Deserialize, Serialize};

use crate::availability::PostedBlob;
use procedure_definition::checkpoint::{checkpoint_hash, Checkpoint, CheckpointList};

/// Where a claim's checkpoints are not the boundaries a Raster pipeline run of
/// the same claim committed, or `None` when every one is.
pub fn raster_boundary_mismatch(list: &CheckpointList, pipeline: &PipelineClaim) -> Option<String> {
    let stages = &pipeline.checkpoints;
    if list.checkpoints.len() != stages.len() {
        return Some(format!(
            "the claim has {} checkpoints, the Raster run {} stages",
            list.checkpoints.len(),
            stages.len()
        ));
    }
    for (index, (checkpoint, stage)) in list.checkpoints.iter().zip(stages).enumerate() {
        for (field, claimed, raster) in [
            ("stage name", checkpoint.stage.clone(), stage.name.clone()),
            (
                "program",
                checkpoint.program_commitment.clone(),
                hex::encode(&stage.program_commitment),
            ),
            (
                "input manifest commitment",
                checkpoint.input_commitment.clone(),
                hex::encode(&stage.input_manifest_commitment),
            ),
            (
                "output structural commitment",
                checkpoint.output_commitment.clone(),
                hex::encode(&stage.output_structural_commitment),
            ),
            (
                "output hash",
                checkpoint.output_sha256.clone(),
                hex::encode(&stage.output_payload_commitment),
            ),
        ] {
            if claimed != raster {
                return Some(format!(
                    "stage {index} ({}): the checkpoint's {field} is {claimed}, the Raster \
                     run's is {raster}",
                    checkpoint.stage
                ));
            }
        }
    }
    None
}

/// Written beside a challenge's `challenge_bundle.json`.
pub const CHALLENGE_SUBMISSION_JSON: &str = "challenge_submission.json";

pub const CHALLENGE_SUBMISSION_VERSION: u32 = 4;

/// What a challenge disputes: one stage of the claim, or the pipeline header
/// as a whole (layout, stage count, or result).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChallengeScope {
    Stage,
    Pipeline,
}

/// What a challenger submits on chain (`IwebsClaims.submitChallenge`).
///
/// For `ChallengeScope::Stage`: names the first stage whose canonical
/// checkpoint hash differs from the challenger's honest run, gives only the
/// challenger's claimed output (`O'`), execution trace header (`H_C`), and the
/// posted Celestia trace body (`availability`). Neither a checkpoint nor an
/// input manifest is submitted on chain.
///
/// For `ChallengeScope::Pipeline`: disputes the pipeline header as a whole
/// (layout, stage count, or result) with no trace or blobs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChallengeSubmission {
    pub version: u32,
    pub challenger: String,
    pub checkpoints_root: String,
    pub scope: ChallengeScope,
    #[serde(default)]
    pub stage: u32,
    /// `sha256(output.bin)` of the challenger's run of `stage` (`O'`). Empty
    /// for `ChallengeScope::Pipeline`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub claimed_output: String,
    /// Header of the challenger's trace commitment (`H_C`). `None` for
    /// `ChallengeScope::Pipeline`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_header: Option<TraceCommitmentHeader>,
    /// Posted trace body blobs for `ChallengeScope::Stage`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub availability: Vec<PostedBlob>,
}

impl ChallengeSubmission {
    /// The digest of the challenger's trace commitment header, for a stage
    /// challenge.
    pub fn trace_header_digest(&self) -> Option<String> {
        self.trace_header
            .as_ref()
            .map(|header| hex::encode(header.digest()))
    }
}

/// The Raster guest image IDs a defence proof's inner verifications are held to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedDefencePrograms<'a> {
    pub transition_image_id: &'a [u8],
    pub authorization_image_id: &'a [u8],
    pub pipeline_check_image_id: &'a [u8],
}

/// Why a Raster `pipeline_defence` proof does not dismiss an admitted
/// challenge. Each variant is the error of the same name in
/// `IwebsChallenge.defend`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefenceRejection {
    AnotherClaim,
    ConsistencyImageIdMismatch,
    AuthorizationImageIdMismatch,
    TransitionImageIdMismatch,
    AnotherScope,
    InvalidDefenceReason,
    AnotherTraceCommitment,
    OutputIsTheClaimed,
    NotTheCheckpoint,
    AnotherOutput,
}

impl DefenceRejection {
    pub fn name(&self) -> &'static str {
        match self {
            Self::AnotherClaim => "AnotherClaim",
            Self::ConsistencyImageIdMismatch => "ConsistencyImageIdMismatch",
            Self::AuthorizationImageIdMismatch => "AuthorizationImageIdMismatch",
            Self::TransitionImageIdMismatch => "TransitionImageIdMismatch",
            Self::AnotherScope => "AnotherScope",
            Self::InvalidDefenceReason => "InvalidDefenceReason",
            Self::AnotherTraceCommitment => "AnotherTraceCommitment",
            Self::OutputIsTheClaimed => "OutputIsTheClaimed",
            Self::NotTheCheckpoint => "NotTheCheckpoint",
            Self::AnotherOutput => "AnotherOutput",
        }
    }
}

impl std::fmt::Display for DefenceRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Self::AnotherClaim => "the defence proof is of another claim",
            Self::ConsistencyImageIdMismatch => {
                "the defence proof verified another pipeline-check program"
            }
            Self::AuthorizationImageIdMismatch => {
                "the defence proof verified another authorization program"
            }
            Self::TransitionImageIdMismatch => {
                "the defence proof verified another transition program"
            }
            Self::AnotherScope => "the defence proof covers another scope than the challenge",
            Self::InvalidDefenceReason => "the defence reason does not answer this challenge",
            Self::AnotherTraceCommitment => {
                "the defence refutes another trace than the challenge posted"
            }
            Self::OutputIsTheClaimed => {
                "the mislabel proof attests the exact output the challenger claimed"
            }
            Self::NotTheCheckpoint => {
                "the opened checkpoint does not match the claim's hash at this stage"
            }
            Self::AnotherOutput => {
                "the claim's consistent checkpoint has another output than the challenger claimed"
            }
        };
        write!(f, "{text} ({})", self.name())
    }
}

/// Whether a verified Raster `DefenceJournal` dismisses an admitted challenge,
/// as `IwebsChallenge.defend` decides it.
///
/// For a `Stage` challenge answered with `DefenceReason::Consistent` (when a
/// malicious challenger submitted `O' == C_i.output_sha256` on a consistent
/// stage), `opened` must be `(claimed_hash, claim_checkpoint)` so the rule can
/// verify the checkpoint opens to `claimed_hash` and its `output_sha256` equals
/// `challenge.claimed_output`.
pub fn check_defence_journal(
    claim_digest: &[u8; 32],
    challenge: &ChallengeSubmission,
    journal: &DefenceJournal,
    programs: PinnedDefencePrograms<'_>,
    opened: Option<(&str, &Checkpoint)>,
) -> Result<(), DefenceRejection> {
    if journal.claim_digest != *claim_digest {
        return Err(DefenceRejection::AnotherClaim);
    }
    if journal.consistency_image_id != programs.pipeline_check_image_id {
        return Err(DefenceRejection::ConsistencyImageIdMismatch);
    }
    if let Some(id) = &journal.authorization_image_id {
        if id != programs.authorization_image_id {
            return Err(DefenceRejection::AuthorizationImageIdMismatch);
        }
    }
    if let Some(id) = &journal.transition_image_id {
        if id != programs.transition_image_id {
            return Err(DefenceRejection::TransitionImageIdMismatch);
        }
    }

    match challenge.scope {
        ChallengeScope::Pipeline => {
            if journal.scope != Scope::Pipeline {
                return Err(DefenceRejection::AnotherScope);
            }
            if journal.reason != DefenceReason::Consistent {
                return Err(DefenceRejection::InvalidDefenceReason);
            }
        }
        ChallengeScope::Stage => {
            if journal.scope != Scope::Stage(challenge.stage) {
                return Err(DefenceRejection::AnotherScope);
            }
            let expected_trace = challenge
                .trace_header
                .as_ref()
                .map(|header| header.digest());
            let expected_output = parse_id(&challenge.claimed_output);
            match journal.reason {
                DefenceReason::Refuted => {
                    if journal.transition_image_id.is_none()
                        || journal.authorization_image_id.is_none()
                    {
                        return Err(DefenceRejection::InvalidDefenceReason);
                    }
                    if journal.trace_commitment != expected_trace {
                        return Err(DefenceRejection::AnotherTraceCommitment);
                    }
                }
                DefenceReason::Mislabelled => {
                    if journal.transition_image_id.is_none()
                        || journal.authorization_image_id.is_none()
                    {
                        return Err(DefenceRejection::InvalidDefenceReason);
                    }
                    if journal.trace_commitment != expected_trace {
                        return Err(DefenceRejection::AnotherTraceCommitment);
                    }
                    let Some(attested) = &journal.attested_output else {
                        return Err(DefenceRejection::OutputIsTheClaimed);
                    };
                    if expected_output.is_some_and(|claimed| attested.as_slice() == claimed) {
                        return Err(DefenceRejection::OutputIsTheClaimed);
                    }
                }
                DefenceReason::Consistent => {
                    let Some((claimed_hash, checkpoint)) = opened else {
                        return Err(DefenceRejection::NotTheCheckpoint);
                    };
                    if checkpoint_hash(checkpoint).ok().as_deref() != Some(claimed_hash) {
                        return Err(DefenceRejection::NotTheCheckpoint);
                    }
                    if checkpoint.output_sha256 != challenge.claimed_output {
                        return Err(DefenceRejection::AnotherOutput);
                    }
                }
            }
        }
    }

    Ok(())
}

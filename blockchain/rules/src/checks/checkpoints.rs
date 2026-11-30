//! A claim's checkpoint list, and what a contract reads from it with no
//! replay.
//!
//! How a claim's stages are wired is Raster's to judge: its checks hold each
//! checkpoint to the pipeline's structure, and a proof of its check program
//! voids a claim that fails one ([`wiring_proof_is_of`]). Two things a
//! contract judges itself after a claim arrives, because Raster's proof
//! cannot: that a stage's input list can be read, and that the check a
//! claim's record is read from is the one its result stage read.

use std::collections::BTreeMap;

use ::common_identity::context::parse_id;
use raster_core::pipeline_structure::challenge::PipelineFaultJournal;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::availability::StatedRecords;
use procedure_definition::checkpoint::{
    checkpoint_hash, checkpoints_root, Checkpoint, CheckpointList,
};

use super::*;

/// Why a challenge is not about this claim, or not one this check can rule
/// on. Not a verdict on the claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChallengeRefusal {
    /// The hashes presented are not those of the checkpoint list the
    /// submission stored.
    AnotherCheckpointHashes {
        stored: String,
        presented: String,
    },
    /// The hashes are not one 32-byte hash per line.
    MalformedCheckpointHashes,
    /// There are no hashes, so no checkpoint, no stage and no last output.
    EmptyCheckpointHashes,
    UnknownStage {
        challenged: u32,
        stages: usize,
    },
    /// The checkpoint presented for a stage is not the one the list holds.
    NotTheCheckpoint {
        stage: u32,
        listed: String,
        presented: String,
    },
    /// The input list presented is not the one the stage's checkpoint commits
    /// to.
    NotTheInputManifest {
        stage: u32,
        committed: String,
        presented: String,
    },
    /// The input list holds no such input. Whether the stage takes it is
    /// Raster's to judge.
    NotAnInput {
        stage: u32,
        input: String,
    },
    /// The stage is not the claim's last, which is the one a record is read
    /// through.
    NotTheResultStage {
        stage: u32,
    },
    /// The claim's records name no check for the input.
    NoStatedCheck {
        input: String,
    },
    /// The records presented are not the ones the claim stated.
    NotTheStatedRecords,
    /// The checkpoint a challenge gives for a stage is the one the claim
    /// lists there: it disputes nothing.
    NotDisputed {
        stage: u32,
    },
    /// The input list a challenge gives is not in the form a list has, so
    /// no proof could be made of the stage it states.
    UnreadableInputList {
        stage: u32,
    },
    /// A linking proof states another fault than one of the challenged
    /// stage's program or inputs.
    NotALinkingFault,
    /// A linking proof is of another header than the claim's with the
    /// challenger's checkpoint in the challenged stage's place.
    AnotherClaim,
    /// The claim's own checkpoint, shown, has another output than the
    /// challenger's: the two do dispute the stage.
    AnotherOutput {
        stage: u32,
    },
}

impl ChallengeRefusal {
    /// The contract error this is. A list or a checkpoint that is not the
    /// claim's is one error there: the contract holds only the root, and a
    /// checkpoint either opens against it or does not.
    pub fn name(&self) -> &'static str {
        match self {
            Self::AnotherCheckpointHashes { .. }
            | Self::MalformedCheckpointHashes
            | Self::EmptyCheckpointHashes
            | Self::UnknownStage { .. }
            | Self::NotTheCheckpoint { .. } => "NotTheCheckpoint",
            Self::NotTheInputManifest { .. } => "NotTheInputManifest",
            Self::NotAnInput { .. } => "NotAnInput",
            Self::NotTheResultStage { .. } => "NotTheResultStage",
            Self::NoStatedCheck { .. } => "NoStatedCheck",
            Self::NotTheStatedRecords => "NotTheStatedRecords",
            Self::NotDisputed { .. } => "NotDisputed",
            Self::UnreadableInputList { .. } => "UnreadableInputList",
            Self::NotALinkingFault => "NotALinkingFault",
            Self::AnotherClaim => "AnotherClaim",
            Self::AnotherOutput { .. } => "AnotherOutput",
        }
    }
}

impl std::fmt::Display for ChallengeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AnotherCheckpointHashes { stored, presented } => write!(
                f,
                "the checkpoint hashes presented have root {presented}, the submission stored \
                 {stored}"
            ),
            Self::MalformedCheckpointHashes => {
                write!(f, "the checkpoint hashes are not one 32-byte hash per line")
            }
            Self::EmptyCheckpointHashes => write!(f, "there are no checkpoint hashes"),
            Self::UnknownStage { challenged, stages } => {
                write!(f, "stage {challenged} is not one of the claim's {stages}")
            }
            Self::NotTheCheckpoint {
                stage,
                listed,
                presented,
            } => write!(
                f,
                "the checkpoint presented for stage {stage} hashes to {presented}, the claim \
                 lists {listed}"
            ),
            Self::NotTheInputManifest {
                stage,
                committed,
                presented,
            } => write!(
                f,
                "the input list presented for stage {stage} hashes to {presented}, its \
                 checkpoint commits to {committed}"
            ),
            Self::NotAnInput { stage, input } => {
                write!(f, "the input list of stage {stage} holds no `{input}`")
            }
            Self::NotTheResultStage { stage } => write!(
                f,
                "stage {stage} is not the claim's last, and a record is read through that one"
            ),
            Self::NoStatedCheck { input } => {
                write!(f, "the claim's records name no check for `{input}`")
            }
            Self::NotTheStatedRecords => {
                write!(f, "the records presented are not the ones the claim stated")
            }
            Self::NotDisputed { stage } => write!(
                f,
                "the checkpoint given for stage {stage} is the one the claim lists there"
            ),
            Self::UnreadableInputList { stage } => write!(
                f,
                "the input list given for stage {stage} is not in the form a list has"
            ),
            Self::NotALinkingFault => write!(
                f,
                "the proof states no fault of the challenged stage's program or inputs"
            ),
            Self::AnotherClaim => write!(
                f,
                "the proof is not of the claim's header with the challenger's checkpoint in \
                 the stage's place"
            ),
            Self::AnotherOutput { stage } => write!(
                f,
                "the claim's checkpoint of stage {stage} has another output than the \
                 challenger's"
            ),
        }
    }
}

/// What a contract concludes about the checkpoint a challenge gives for a
/// stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageAdmission {
    /// The checkpoint names an approved program: the challenge is one a
    /// defender must answer.
    Disputed { program_commitment: String },
    /// The checkpoint names a program outside the approved set, or none. No
    /// stage of the procedure runs it, so the challenge is refused with no
    /// proof asked of anyone.
    UnapprovedProgram { program_commitment: String },
}

/// How a challenge is dismissed: the three ways a contract takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dismissal {
    /// The claim's own checkpoint has the challenger's outputs. It is shown,
    /// with no proof: the two dispute nothing.
    Showing,
    /// The same program on the same inputs, and another output: a fault
    /// proof of the challenger's trace.
    FaultProof,
    /// Another program or other inputs, and another output: Raster's proof
    /// that the challenger's checkpoint is linked wrongly, when it is.
    LinkingProof,
}

/// The way a challenge is dismissed, if it can be, from the claim's own
/// checkpoint of the stage and the one the challenger gave.
pub fn dismissal(claimed: &Checkpoint, challenged: &Checkpoint) -> Dismissal {
    if claimed.output_commitment == challenged.output_commitment
        && claimed.output_sha256 == challenged.output_sha256
    {
        Dismissal::Showing
    } else if claimed.program_commitment == challenged.program_commitment
        && claimed.input_commitment == challenged.input_commitment
    {
        Dismissal::FaultProof
    } else {
        Dismissal::LinkingProof
    }
}

/// Why a claim is void with no replay: `IwebsClaims.ClaimFault`, one of
/// [`CLAIM_FAULTS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimFault {
    /// A proof of Raster's check program states a fault of the claim: a
    /// stage ran another program, loaded an input from somewhere other than
    /// the structure says, the stage list is not the pipeline's, or the
    /// result is not the result stage's output.
    Wiring,
    /// A stage's committed input list cannot be read one way only. Raster's
    /// proofs begin from reading it, so no proof can be made of such a stage.
    UnreadableInputs,
    /// The check the claim's records name for an input of its result stage
    /// is not the stage whose output the result stage loaded.
    NotTheReadCheck,
}

impl ClaimFault {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Wiring => "Wiring",
            Self::UnreadableInputs => "UnreadableInputs",
            Self::NotTheReadCheck => "NotTheReadCheck",
        }
    }
}

impl std::fmt::Display for ClaimFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Wiring => write!(f, "Raster's check program proves a fault of its wiring"),
            Self::UnreadableInputs => write!(
                f,
                "the input list the checkpoint commits to is not in the form a list has"
            ),
            Self::NotTheReadCheck => write!(
                f,
                "the check its records name is not the stage whose output its result stage \
                 loaded"
            ),
        }
    }
}

/// `IwebsClaims.ClaimFault` in the contract's order: the number the contract
/// holds for a void claim names the fault at that place. The first is no
/// fault, and the rest are what [`ClaimFault::name`] gives.
pub const CLAIM_FAULTS: [&str; 4] = ["None", "Wiring", "UnreadableInputs", "NotTheReadCheck"];

/// Whether a proof of Raster's check program, already verified against that
/// program's id, voids this claim: its journal states a fault, and names the
/// digest of the header a contract makes of the claim. Which fault it states
/// is not read.
///
/// The check program holds a claim to the structure its own header names, so
/// a journal of this claim's digest is of the procedure's structure.
pub fn wiring_proof_is_of(
    structure_digest: &str,
    registered: &[PinnedInput],
    submission: &ClaimSubmission,
    journal: &PipelineFaultJournal,
) -> bool {
    parse_id(structure_digest) == Some(journal.structure_digest)
        && submission.claim_digest(
            structure_digest,
            registered,
            &submission.posted_run_inputs(),
        ) == Ok(journal.claim_digest)
}

/// One entry of a stage's `input_manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct ManifestEntry {
    commitment: String,
    encoding: String,
    r#type: String,
}

/// Text a contract reads as it stands: printable ASCII with no quote and no
/// backslash, so that nothing in it is escaped.
/// Blockchain-specific: the limit is there so that the EVM contract can read
/// an input manifest's bytes itself.
fn plain(text: &str) -> bool {
    text.bytes()
        .all(|byte| (0x20..0x7f).contains(&byte) && byte != b'"' && byte != b'\\')
}

/// The commitment each input of a stage was loaded by, read from the bytes of
/// its `input_manifest.json`. `None` unless the bytes are exactly the
/// canonical encoding of what they hold, so that no two readers can take the
/// same bytes for different inputs: a repeated name, an extra field or other
/// spacing is refused. So is a name or a field that is not plain text: a
/// contract reads the list byte by byte (`InputManifest.sol`) and unescapes
/// nothing.
pub fn read_input_manifest(bytes: &[u8]) -> Option<BTreeMap<String, String>> {
    let entries: BTreeMap<String, ManifestEntry> = serde_json::from_slice(bytes).ok()?;
    let canonical = serde_json::to_vec_pretty(&serde_json::to_value(&entries).ok()?).ok()?;
    let all_plain = entries.iter().all(|(name, entry)| {
        plain(name) && plain(&entry.commitment) && plain(&entry.encoding) && plain(&entry.r#type)
    });
    (canonical == bytes && all_plain).then(|| {
        entries
            .into_iter()
            .map(|(name, entry)| (name, entry.commitment))
            .collect()
    })
}

/// Whether a stage's input list is one every reader takes the same way, and
/// one Raster's authorization program reads: the canonical encoding of what
/// it holds, each entry a SHA-256 commitment in an encoding Raster has.
pub fn readable_input_manifest(bytes: &[u8]) -> bool {
    let Ok(entries) = serde_json::from_slice::<BTreeMap<String, ManifestEntry>>(bytes) else {
        return false;
    };
    read_input_manifest(bytes).is_some()
        && entries.values().all(|entry| {
            entry.r#type == "sha256" && matches!(entry.encoding.as_str(), "postcard" | "raster")
        })
}

/// The hashes of a claim's checkpoint list, held to the root its submission
/// stored. Every challenge-time comparison starts from them.
///
/// The host holds every hash. A contract holds only the root and opens
/// one checkpoint with a path
/// ([`procedure_definition::checkpoint::verify_checkpoint_opening`]); every comparison
/// here reads a checkpoint through [`CheckpointHashes::opened`], which is that
/// opening with the hashes in hand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointHashes {
    hashes: Vec<String>,
}

impl CheckpointHashes {
    /// Open the list a challenge presents: `checkpoints_txt` is the bytes of
    /// the claim's `checkpoints.txt`.
    pub fn open(
        submission: &ClaimSubmission,
        checkpoints_txt: &[u8],
    ) -> std::result::Result<Self, ChallengeRefusal> {
        let text = std::str::from_utf8(checkpoints_txt)
            .map_err(|_| ChallengeRefusal::MalformedCheckpointHashes)?;
        let hashes = text
            .lines()
            .map(|line| parse_id(line).map(|_| line.to_string()))
            .collect::<Option<Vec<_>>>()
            .ok_or(ChallengeRefusal::MalformedCheckpointHashes)?;
        if hashes.is_empty() {
            return Err(ChallengeRefusal::EmptyCheckpointHashes);
        }
        let presented =
            checkpoints_root(&hashes).map_err(|_| ChallengeRefusal::MalformedCheckpointHashes)?;
        if submission.checkpoints_root != presented
            || submission.checkpoint_count as usize != hashes.len()
        {
            return Err(ChallengeRefusal::AnotherCheckpointHashes {
                stored: submission.checkpoints_root.clone(),
                presented,
            });
        }
        Ok(Self { hashes })
    }

    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    /// Hold a presented checkpoint to the hash the list has at `stage`.
    fn opened<'a>(
        &self,
        stage: u32,
        checkpoint: &'a Checkpoint,
    ) -> std::result::Result<&'a Checkpoint, ChallengeRefusal> {
        let listed = self
            .hashes
            .get(stage as usize)
            .ok_or(ChallengeRefusal::UnknownStage {
                challenged: stage,
                stages: self.hashes.len(),
            })?;
        // A checkpoint that is not hashes throughout is none the list holds.
        let presented = checkpoint_hash(checkpoint).unwrap_or_default();
        if *listed != presented {
            return Err(ChallengeRefusal::NotTheCheckpoint {
                stage,
                listed: listed.clone(),
                presented,
            });
        }
        Ok(checkpoint)
    }

    /// Hold a presented input list to the hash a stage's checkpoint commits
    /// to.
    fn listed<'a>(
        &self,
        stage: u32,
        checkpoint: &Checkpoint,
        input_manifest: &'a [u8],
    ) -> std::result::Result<&'a [u8], ChallengeRefusal> {
        let checkpoint = self.opened(stage, checkpoint)?;
        let presented = hex::encode(Sha256::digest(input_manifest));
        if checkpoint.input_commitment != presented {
            return Err(ChallengeRefusal::NotTheInputManifest {
                stage,
                committed: checkpoint.input_commitment.clone(),
                presented,
            });
        }
        Ok(input_manifest)
    }

    /// The hash the list has at `stage`.
    pub fn listed_hash(&self, stage: u32) -> std::result::Result<&str, ChallengeRefusal> {
        self.hashes
            .get(stage as usize)
            .map(String::as_str)
            .ok_or(ChallengeRefusal::UnknownStage {
                challenged: stage,
                stages: self.hashes.len(),
            })
    }

    /// What a contract reads when a challenge arrives. A challenger does not
    /// open the claim's checkpoint of the stage, which it cannot see: it
    /// gives its own, with the input list that one commits to. The
    /// checkpoint is not the one the claim lists there, it names an approved
    /// program, and its input list is one a proof can be made of.
    ///
    /// Nothing here says the checkpoint is the right one. Whoever defends
    /// the claim shows that it is not: its execution by a fault proof, its
    /// program or inputs by Raster's check program
    /// ([`Self::linking_proof_dismisses`]), or that it disputes nothing by
    /// showing the claim's own ([`Self::showing_dismisses`]).
    pub fn admit_challenge(
        &self,
        pins: &ProgramPins,
        stage: u32,
        own: &Checkpoint,
        input_manifest: &[u8],
    ) -> std::result::Result<StageAdmission, ChallengeRefusal> {
        let listed = self.listed_hash(stage)?;
        // A checkpoint that is not hashes throughout is none the list holds.
        if checkpoint_hash(own).unwrap_or_default() == listed {
            return Err(ChallengeRefusal::NotDisputed { stage });
        }
        let program_commitment = own.program_commitment.clone();
        if !pins.approves(&program_commitment) {
            return Ok(StageAdmission::UnapprovedProgram { program_commitment });
        }
        let presented = hex::encode(Sha256::digest(input_manifest));
        if own.input_commitment != presented {
            return Err(ChallengeRefusal::NotTheInputManifest {
                stage,
                committed: own.input_commitment.clone(),
                presented,
            });
        }
        if !readable_input_manifest(input_manifest) {
            return Err(ChallengeRefusal::UnreadableInputList { stage });
        }
        Ok(StageAdmission::Disputed { program_commitment })
    }

    /// The root of the claim's list with the checkpoint at `stage` swapped
    /// for `own`: what a contract makes from the path a challenge gave.
    /// Raster's check program reads a header and judges the checkpoints
    /// under its root, so a proof of the claim's header over this root is a
    /// verdict on the challenger's checkpoint, held to the claim's own
    /// earlier ones.
    pub fn swapped_root(
        &self,
        stage: u32,
        own: &Checkpoint,
    ) -> std::result::Result<String, ChallengeRefusal> {
        self.listed_hash(stage)?;
        let mut hashes = self.hashes.clone();
        hashes[stage as usize] =
            checkpoint_hash(own).map_err(|_| ChallengeRefusal::MalformedCheckpointHashes)?;
        checkpoints_root(&hashes).map_err(|_| ChallengeRefusal::MalformedCheckpointHashes)
    }

    /// Whether a proof of Raster's check program, already verified against
    /// that program's id, dismisses a challenge: it states that the
    /// challenger's checkpoint ran another program than the stage's or
    /// loaded a wrong input, and it is of the claim's header with that
    /// checkpoint in the stage's place.
    ///
    /// Any other fault is refused. A header with one checkpoint swapped can
    /// have a fault that is not of that checkpoint's making: a result that
    /// is no longer the result stage's, when that is the stage swapped.
    pub fn linking_proof_dismisses(
        &self,
        structure_digest: &str,
        registered: &[PinnedInput],
        submission: &ClaimSubmission,
        stage: u32,
        own: &Checkpoint,
        journal: &PipelineFaultJournal,
    ) -> std::result::Result<(), ChallengeRefusal> {
        use raster_core::pipeline_structure::checks::PipelineFaultKind;
        match &journal.fault {
            PipelineFaultKind::Identity { stage: faulted }
            | PipelineFaultKind::Input { stage: faulted, .. }
                if *faulted == stage => {}
            _ => return Err(ChallengeRefusal::NotALinkingFault),
        }
        let mut swapped = submission.clone();
        swapped.checkpoints_root = self.swapped_root(stage, own)?;
        if !wiring_proof_is_of(structure_digest, registered, &swapped, journal) {
            return Err(ChallengeRefusal::AnotherClaim);
        }
        Ok(())
    }

    /// Whether the claim's own checkpoint of a stage, shown with its input
    /// list, dismisses a challenge of that stage: its outputs are the
    /// challenger's, so the two dispute nothing.
    ///
    /// A hash covers a stage's label, which Raster does not judge, so a
    /// challenger can give the right checkpoint under another label with an
    /// honest trace, and no proof refutes a right checkpoint. A shown
    /// checkpoint is then held to every rule a claim's checkpoints are.
    pub fn showing_dismisses(
        &self,
        stage: u32,
        shown: &Checkpoint,
        input_manifest: &[u8],
        own: &Checkpoint,
    ) -> std::result::Result<(), ChallengeRefusal> {
        self.listed(stage, shown, input_manifest)?;
        if shown.output_commitment != own.output_commitment
            || shown.output_sha256 != own.output_sha256
        {
            return Err(ChallengeRefusal::AnotherOutput { stage });
        }
        Ok(())
    }

    /// Whether a stage's input list can be read. `input_manifest` is the
    /// bytes of the stage's `input_manifest.json`.
    ///
    /// Raster's wiring proof and its fault proof both begin from its
    /// authorization program reading this list. That program stops on a list
    /// it cannot read, and then nothing can be proven of the stage, so a
    /// claim that commits to one is void by rule.
    pub fn check_readable(
        &self,
        stage: u32,
        checkpoint: &Checkpoint,
        input_manifest: &[u8],
    ) -> std::result::Result<Option<ClaimFault>, ChallengeRefusal> {
        let list = self.listed(stage, checkpoint, input_manifest)?;
        Ok((!readable_input_manifest(list)).then_some(ClaimFault::UnreadableInputs))
    }

    /// Whether the check a claim's records name for one input of its result
    /// stage is the stage whose output the result stage loaded.
    ///
    /// A contract takes a claim's record from that check, at the position
    /// the records name. The result stage is too short to be disputed, so
    /// the position is held here: `result` is the claim's last checkpoint,
    /// `input_manifest` its input list, and `producer` the checkpoint at the
    /// position the records name for `input`. Raster's proof holds the
    /// result stage to the stage the structure gives it, so a position that
    /// passes here is a stage with that stage's output.
    pub fn check_read_check(
        &self,
        stated: &StatedRecords,
        result: &Checkpoint,
        input_manifest: &[u8],
        input: &str,
        producer: &Checkpoint,
    ) -> std::result::Result<Option<ClaimFault>, ChallengeRefusal> {
        let stage = self.hashes.len() as u32 - 1;
        let list = self.listed(stage, result, input_manifest)?;
        let position =
            *stated
                .result_inputs
                .get(input)
                .ok_or_else(|| ChallengeRefusal::NoStatedCheck {
                    input: input.to_string(),
                })?;
        if !readable_input_manifest(list) {
            return Ok(Some(ClaimFault::UnreadableInputs));
        }
        let inputs = read_input_manifest(list).unwrap_or_default();
        let loaded = inputs
            .get(input)
            .ok_or_else(|| ChallengeRefusal::NotAnInput {
                stage,
                input: input.to_string(),
            })?;
        let producer = self.opened(position, producer)?;
        Ok((producer.output_commitment != *loaded).then_some(ClaimFault::NotTheReadCheck))
    }
}

/// The first stage of a claim that names a program outside the approved set,
/// which is the stage a challenger would point a contract at.
pub fn first_unapproved_stage(pins: &ProgramPins, list: &CheckpointList) -> Option<u32> {
    list.checkpoints
        .iter()
        .position(|checkpoint| !pins.approves(&checkpoint.program_commitment))
        .map(|index| index as u32)
}

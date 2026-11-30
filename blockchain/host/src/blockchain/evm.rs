//! What IWEBS hands to whoever sends transactions: the calldata of the calls
//! its contracts take, and the attester's signature over each posted blob.
//!
//! IWEBS holds no wallet. Every command here reads files and prints bytes;
//! iris-backend sends them, or `iwebs test devstack submit` on the local stack,
//! through an account the development node keeps unlocked.
//! The one key IWEBS uses is the attester's, read from `IWEBS_ATTESTER_KEY`: the
//! trusted host's, standing in for an availability proof.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use blockchain_evm::{
    abi_encode, attestation_digest, call_with_bytes, challenge_id, challenge_token, claim_id,
    claim_token, defence_token, procedure_token, read_defence_journal, DefenceVerdict,
};
use blockchain_rules::availability::{AvailabilityProof, HostAttestation, PostedBlob};
use blockchain_rules::checks::{
    check_defence_journal, ChallengeScope, ChallengeSubmission, ClaimSubmission,
    PinnedDefencePrograms,
};
use procedure_definition::{
    checkpoint_opening, read_checkpoint_hashes, read_checkpoint_list, read_json, CHECKPOINTS_TXT,
    CHECKPOINT_LIST_JSON,
};
use raster_core::pipeline_structure::challenge::{DefenceJournal, DefenceReason};
use raster_core::pipeline_structure::checks::Scope;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::posting::PostingLayer;

/// The attester's secret key: 32 bytes of hex, with or without `0x`.
pub const ATTESTER_KEY_ENV: &str = "IWEBS_ATTESTER_KEY";

pub fn hex0x(bytes: &[u8]) -> String {
    format!("0x{}", hex::encode(bytes))
}

/// A call as a sender needs it: what the contract decodes, and the whole
/// calldata of `name(bytes)` over it.
pub fn call(name: &str, encoded: &[u8]) -> Value {
    json!({
        "function": format!("{name}(bytes)"),
        "argument": hex0x(encoded),
        "calldata": hex0x(&call_with_bytes(name, encoded)),
    })
}

/// The call that registers a procedure, with the id it will have.
pub fn procedure_call(procedure: &blockchain_rules::registry::Procedure) -> Result<Value> {
    let mut call = call("register", &abi_encode(&procedure_token(procedure)?));
    call["procedure"] = json!(format!("0x{}", procedure.id()));
    Ok(call)
}

/// The call that submits a claim, with the id the contract will give it.
pub fn claim_call(submission_path: &Path) -> Result<Value> {
    let submission: ClaimSubmission = read_json(submission_path)?;
    let mut call = call("submitClaim", &abi_encode(&claim_token(&submission)?));
    call["claim"] = json!(hex0x(&claim_id(&submission)?));
    call["heights"] = json!(heights(&submission.availability));
    Ok(call)
}

/// The call that submits a challenge of a claim. For a stage challenge, the
/// hash the claim has at the disputed stage and the path that opens it are
/// read from the claim's `checkpoints.txt`, in the directory its submission is
/// in.
pub fn challenge_call(challenge_path: &Path, claim_submission_path: &Path) -> Result<Value> {
    let opened = OpenedChallenge::read(challenge_path, claim_submission_path)?;
    let mut call = call("submitChallenge", &abi_encode(&opened.token()?));
    call["claim"] = json!(hex0x(&opened.claim_id));
    call["challenge"] = json!(hex0x(&opened.id()?));
    call["heights"] = json!(heights(&opened.challenge.availability));
    Ok(call)
}

/// A challenge with (for stage challenges) the hash the claim has at the stage
/// it disputes and the path that opens it, read from the claim's directory.
struct OpenedChallenge {
    claim_id: [u8; 32],
    claim: ClaimSubmission,
    challenge: ChallengeSubmission,
    claimed: Option<String>,
    path: Vec<String>,
}

impl OpenedChallenge {
    fn token(&self) -> Result<blockchain_evm::Token> {
        challenge_token(
            &self.claim_id,
            &self.challenge,
            self.claimed.as_deref(),
            &self.path,
        )
    }

    /// The id the contract gives the challenge.
    fn id(&self) -> Result<[u8; 32]> {
        challenge_id(
            &self.claim_id,
            &self.challenge,
            self.claimed.as_deref(),
            &self.path,
        )
    }

    fn read(challenge_path: &Path, claim_submission_path: &Path) -> Result<Self> {
        let challenge: ChallengeSubmission = read_json(challenge_path)?;
        let claim: ClaimSubmission = read_json(claim_submission_path)?;
        ensure!(
            challenge.checkpoints_root == claim.checkpoints_root,
            "the challenge is of checkpoint list {}, and the claim's is {}",
            challenge.checkpoints_root,
            claim.checkpoints_root
        );
        let (claimed, path) = match challenge.scope {
            ChallengeScope::Stage => {
                let dir = claim_submission_path
                    .parent()
                    .context("the claim submission has no directory")?;
                let hashes_path = dir.join(CHECKPOINTS_TXT);
                let hashes = read_checkpoint_hashes(&hashes_path)?;
                let stage = challenge.stage as usize;
                let claimed = hashes
                    .get(stage)
                    .with_context(|| format!("the claim has no checkpoint {stage}"))?
                    .clone();
                let path = checkpoint_opening(&hashes, stage)?;
                (Some(claimed), path)
            }
            ChallengeScope::Pipeline => (None, Vec::new()),
        };
        Ok(Self {
            claim_id: claim_id(&claim)?,
            claimed,
            path,
            claim,
            challenge,
        })
    }
}

/// The ids of Raster's proof programs, which a contract pins: the transition
/// program a stage execution fault window is a proof of, the authorization
/// program its input manifest is checked by, the check program a wiring proof
/// or consistency proof is a proof of, and the defence program that composes
/// them into one Groth16 proof.
pub fn proof_programs() -> Value {
    json!({
        "transition_image_id": hex0x(&raster_prover::pipeline_check::transition_guest_image_id()),
        "authorization_image_id":
            hex0x(&raster_prover::authorization::authorization_guest_image_id()),
        "pipeline_check_image_id":
            hex0x(&raster_prover::pipeline_check::pipeline_check_guest_image_id()),
        "pipeline_defence_image_id":
            hex0x(&raster_prover::pipeline_check::pipeline_defence_guest_image_id()),
    })
}

/// A wiring proof as a contract is given it.
pub struct SealedWiringProof {
    /// The journal's bytes as RISC Zero wrote them.
    pub journal: Vec<u8>,
    /// The verifier's selector, then the Groth16 proof.
    pub seal: Vec<u8>,
    /// The fault the proof states.
    pub decoded: raster_core::pipeline_structure::challenge::PipelineFaultJournal,
}

/// Read a wiring proof (`wiring_proof.bin`) and lay it out for a contract.
/// Only a Groth16 proof is verified on chain, and only one this build of
/// Raster verifies, of a fault, is worth sending.
pub fn sealed_wiring_proof(receipt_path: &Path) -> Result<SealedWiringProof> {
    use raster_core::pipeline_structure::challenge::CheckJournal;

    let bytes = std::fs::read(receipt_path)
        .with_context(|| format!("reading the wiring proof {}", receipt_path.display()))?;
    let receipt: risc0_zkvm::Receipt =
        postcard::from_bytes(&bytes).context("the wiring proof is not a RISC Zero receipt")?;
    let risc0_zkvm::InnerReceipt::Groth16(inner) = &receipt.inner else {
        anyhow::bail!("the wiring proof is not a Groth16 proof, the one kind a contract verifies");
    };
    let CheckJournal::Fault(decoded) =
        raster_prover::pipeline_check::verify_check_receipt(&receipt)
            .map_err(|error| anyhow::anyhow!("the wiring proof does not verify: {error}"))?
    else {
        anyhow::bail!("the proof states no fault of the claim's wiring");
    };
    let journal = receipt.journal.bytes.clone();
    // The contract finds its fields by walking the journal's bytes. That
    // reading is held to the decoded journal here, so a journal laid out
    // another way is caught before anything is sent.
    let read = blockchain_evm::read_check_journal(&journal)
        .flatten()
        .context("the journal's bytes are not laid out as the contract reads them")?;
    use raster_core::pipeline_structure::checks::PipelineFaultKind;
    let (kind, stage) = match &decoded.fault {
        PipelineFaultKind::Identity { stage } => (0, *stage),
        PipelineFaultKind::Input { stage } => (1, *stage),
        PipelineFaultKind::Layout { .. } => (2, 0),
        PipelineFaultKind::Result => (3, 0),
    };
    ensure!(
        read.claim_digest == decoded.claim_digest
            && read.structure_digest == decoded.structure_digest
            && read.kind == kind
            && read.stage == stage,
        "the contract would read other fields from the journal than it holds"
    );
    let mut seal = inner.verifier_parameters.as_bytes()[..4].to_vec();
    seal.extend(&inner.seal);
    Ok(SealedWiringProof {
        journal,
        seal,
        decoded,
    })
}

/// A wiring proof's journal and seal as a contract takes them, and what the
/// contract reads from the journal. Of no claim: this is the proof alone.
pub fn wiring_proof_parts(receipt_path: &Path) -> Result<Value> {
    let proof = sealed_wiring_proof(receipt_path)?;
    Ok(json!({
        "journal": hex0x(&proof.journal),
        "seal": hex0x(&proof.seal),
        "proves": proof.decoded.fault.to_string(),
        "verdict": {
            "claim_digest": hex0x(&proof.decoded.claim_digest),
            "structure_digest": hex0x(&proof.decoded.structure_digest),
            "pipeline_check_image_id":
                hex0x(&raster_prover::pipeline_check::pipeline_check_guest_image_id()),
        },
    }))
}

/// A defence proof (`pipeline_defence`) as a contract is given it.
pub struct SealedDefenceProof {
    /// The journal's bytes as RISC Zero wrote them.
    pub journal: Vec<u8>,
    /// The verifier's selector, then the Groth16 proof.
    pub seal: Vec<u8>,
    /// The defence journal decoded by RISC Zero.
    pub decoded: DefenceJournal,
    /// The journal as `RasterJournal.readDefence` reads it.
    pub verdict: DefenceVerdict,
}

fn defence_reason_name(reason: DefenceReason) -> &'static str {
    match reason {
        DefenceReason::Consistent => "consistent",
        DefenceReason::Refuted => "refuted",
        DefenceReason::Mislabelled => "mislabelled",
    }
}

/// Read a defence proof (`defence_proof.bin`) and lay it out for a contract.
/// Only a Groth16 proof is verified on chain, and only one this build of
/// Raster verifies is worth sending.
pub fn sealed_defence_proof(receipt_path: &Path) -> Result<SealedDefenceProof> {
    let bytes = std::fs::read(receipt_path)
        .with_context(|| format!("reading the defence proof {}", receipt_path.display()))?;
    let receipt: risc0_zkvm::Receipt =
        postcard::from_bytes(&bytes).context("the defence proof is not a RISC Zero receipt")?;
    let risc0_zkvm::InnerReceipt::Groth16(inner) = &receipt.inner else {
        anyhow::bail!("the defence proof is not a Groth16 proof, the one kind a contract verifies");
    };
    let decoded = raster_prover::pipeline_check::verify_pipeline_defence(&receipt)
        .map_err(|error| anyhow::anyhow!("the defence proof does not verify: {error}"))?;
    let journal = receipt.journal.bytes.clone();
    let verdict = read_defence_journal(&journal)
        .context("the defence journal's bytes are not laid out as the contract reads them")?;
    let (is_pipeline, stage) = match decoded.scope {
        Scope::Stage(stage) => (false, stage),
        Scope::Pipeline => (true, 0),
    };
    let reason = match decoded.reason {
        DefenceReason::Consistent => 0,
        DefenceReason::Refuted => 1,
        DefenceReason::Mislabelled => 2,
    };
    ensure!(
        verdict.challenge_digest == decoded.challenge_digest
            && verdict.claim_digest == decoded.claim_digest
            && verdict.structure_digest == decoded.structure_digest
            && verdict.is_pipeline == is_pipeline
            && verdict.stage == stage
            && verdict.reason == reason
            && verdict.trace_commitment.map(|id| id.to_vec()) == decoded.trace_commitment
            && verdict.attested_output.map(|id| id.to_vec()) == decoded.attested_output
            && verdict.consistency_image_id.as_slice() == decoded.consistency_image_id
            && verdict.authorization_image_id.map(|id| id.to_vec())
                == decoded.authorization_image_id
            && verdict.transition_image_id.map(|id| id.to_vec()) == decoded.transition_image_id,
        "the contract would read other fields from the defence journal than it holds"
    );
    let mut seal = inner.verifier_parameters.as_bytes()[..4].to_vec();
    seal.extend(&inner.seal);
    Ok(SealedDefenceProof {
        journal,
        seal,
        decoded,
        verdict,
    })
}

fn defence_proof_fields(proof: &SealedDefenceProof) -> Value {
    json!({
        "journal": hex0x(&proof.journal),
        "seal": hex0x(&proof.seal),
        "reason": defence_reason_name(proof.decoded.reason),
        "verdict": {
            "challenge_digest": hex0x(&proof.verdict.challenge_digest),
            "claim_digest": hex0x(&proof.verdict.claim_digest),
            "structure_digest": hex0x(&proof.verdict.structure_digest),
            "scope": if proof.verdict.is_pipeline {
                json!("pipeline")
            } else {
                json!({ "stage": proof.verdict.stage })
            },
            "reason": defence_reason_name(proof.decoded.reason),
            "trace_commitment": proof.verdict.trace_commitment.as_ref().map(|h| hex0x(h)),
            "attested_output": proof.verdict.attested_output.as_ref().map(|h| hex0x(h)),
            "consistency_image_id": hex0x(&proof.verdict.consistency_image_id),
            "authorization_image_id": proof.verdict.authorization_image_id.as_ref().map(|h| hex0x(h)),
            "transition_image_id": proof.verdict.transition_image_id.as_ref().map(|h| hex0x(h)),
            "pipeline_defence_image_id":
                hex0x(&raster_prover::pipeline_check::pipeline_defence_guest_image_id()),
        },
    })
}

/// A defence proof's journal and seal as a contract takes them, and what the
/// contract reads from the journal. Of no challenge: this is the proof alone.
pub fn defence_proof_parts(receipt_path: &Path) -> Result<Value> {
    Ok(defence_proof_fields(&sealed_defence_proof(receipt_path)?))
}

/// The call that dismisses a challenge with a `pipeline_defence` Groth16 proof.
///
/// `rejection` is the contract error the proof would be refused with, by the
/// checks `IwebsChallenge.defend` makes of the journal, or null. The call is
/// written either way: whether a contract agrees is the contract's to say.
pub fn defence_call(
    challenge_path: &Path,
    claim_submission_path: &Path,
    procedure: &blockchain_rules::registry::Procedure,
    receipt_path: &Path,
) -> Result<Value> {
    let opened = OpenedChallenge::read(challenge_path, claim_submission_path)?;
    let proof = sealed_defence_proof(receipt_path)?;
    let header = opened
        .claim
        .header(
            &procedure.structure_digest,
            &procedure.inputs,
            &opened.claim.posted_run_inputs(),
        )
        .map_err(|rejection| {
            anyhow::anyhow!("a contract makes no header of the claim: {rejection}")
        })?;
    let claim_digest: [u8; 32] =
        Sha256::digest(postcard::to_allocvec(&header).context("failed to encode the header")?)
            .into();

    // A Stage challenge answered with `Consistent` (challenger claimed the
    // honest output on a consistent stage) opens the claim's checkpoint so
    // `IwebsChallenge.defend` can verify `C_i.outputSha256 == claimedOutput`.
    let opened_checkpoint = if opened.challenge.scope == ChallengeScope::Stage
        && proof.decoded.reason == DefenceReason::Consistent
    {
        let dir = claim_submission_path
            .parent()
            .context("the claim submission has no directory")?;
        let list = read_checkpoint_list(&dir.join(CHECKPOINT_LIST_JSON))?;
        let stage = opened.challenge.stage as usize;
        let checkpoint = list
            .checkpoints
            .get(stage)
            .with_context(|| format!("the claim has no checkpoint {stage}"))?
            .clone();
        Some(checkpoint)
    } else {
        None
    };

    let transition_id = raster_prover::pipeline_check::transition_guest_image_id();
    let authorization_id = raster_prover::authorization::authorization_guest_image_id();
    let pipeline_check_id = raster_prover::pipeline_check::pipeline_check_guest_image_id();
    let rejection = check_defence_journal(
        &claim_digest,
        &opened.challenge,
        &proof.decoded,
        PinnedDefencePrograms {
            transition_image_id: &transition_id,
            authorization_image_id: &authorization_id,
            pipeline_check_image_id: &pipeline_check_id,
        },
        opened_checkpoint
            .as_ref()
            .zip(opened.claimed.as_deref())
            .map(|(checkpoint, claimed)| (claimed, checkpoint)),
    )
    .err();

    let id = opened.id()?;
    let mut call = call(
        "defendChallenge",
        &abi_encode(&defence_token(
            &id,
            &proof.journal,
            &proof.seal,
            opened_checkpoint
                .as_ref()
                .map(|checkpoint| (checkpoint, opened.path.as_slice())),
        )?),
    );
    call["challenge"] = json!(hex0x(&id));
    call["claim"] = json!(hex0x(&opened.claim_id));
    call["reason"] = json!(defence_reason_name(proof.decoded.reason));
    call["rejection"] = json!(rejection.as_ref().map(|rejection| rejection.name()));
    call["proof"] = defence_proof_fields(&proof);
    Ok(call)
}

/// The heights of the blocks a submission's blobs are in: the ones a
/// contract's oracle has to know before the submission arrives.
fn heights(blobs: &[PostedBlob]) -> Vec<u64> {
    let mut heights: Vec<u64> = blobs.iter().map(|blob| blob.pointer.height).collect();
    heights.sort_unstable();
    heights.dedup();
    heights
}

/// Sign a 32-byte digest with a secp256k1 key, as the EVM recovers it: `r`,
/// `s` and a recovery byte of 27 or 28, in hex.
pub fn sign_digest(key_hex: &str, digest: &[u8; 32]) -> Result<String> {
    let key = hex::decode(key_hex.trim().trim_start_matches("0x"))
        .context("the attester's key is not hex")?;
    let key = k256::ecdsa::SigningKey::from_slice(&key)
        .map_err(|_| anyhow::anyhow!("the attester's key is not a secp256k1 key"))?;
    let (signature, recovery) = key
        .sign_prehash_recoverable(digest)
        .map_err(|error| anyhow::anyhow!("failed to sign: {error}"))?;
    let mut bytes = signature.to_bytes().to_vec();
    bytes.push(27 + recovery.to_byte());
    Ok(hex::encode(bytes))
}

/// Attest each blob as the trusted host: check that it is in its block and
/// holds what it states, then sign where it is, its block's root and what it
/// holds. A blob that does not check is not signed, and nothing is.
pub fn attest_blobs(
    layer: &dyn PostingLayer,
    blobs: &mut [PostedBlob],
    key_hex: &str,
) -> Result<()> {
    for (index, blob) in blobs.iter().enumerate() {
        ensure!(
            layer.included_at(&blob.pointer, blob.length).is_some(),
            "blob {index} is not in the block it names"
        );
        ensure!(
            layer.proves(blob),
            "blob {index} does not hold what it states"
        );
    }
    for blob in blobs.iter_mut() {
        let root = layer.block_root(blob.pointer.height)?;
        let signature = sign_digest(key_hex, &attestation_digest(blob, &root.data_root)?)?;
        let AvailabilityProof::HostChecked { attestation, .. } = &mut blob.proof;
        *attestation = Some(HostAttestation {
            data_root: root.data_root,
            signature,
        });
    }
    Ok(())
}

/// Attest the blobs of a claim's or a challenge's submission, in place.
pub fn attest_submission(path: &Path, layer: &dyn PostingLayer) -> Result<usize> {
    let key = std::env::var(ATTESTER_KEY_ENV)
        .with_context(|| format!("{ATTESTER_KEY_ENV} is not set: the attester's key, in hex"))?;
    // A claim's submission, or else a challenge's.
    if let Ok(mut claim) = read_json::<ClaimSubmission>(path) {
        attest_blobs(layer, &mut claim.availability, &key)?;
        procedure_definition::write_json(path, &claim)?;
        return Ok(claim.availability.len());
    }
    let mut challenge: ChallengeSubmission = read_json(path)
        .with_context(|| format!("{} is no claim or challenge submission", path.display()))?;
    attest_blobs(layer, &mut challenge.availability, &key)?;
    procedure_definition::write_json(path, &challenge)?;
    Ok(challenge.availability.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signature_is_65_bytes_and_the_same_each_time() {
        // A test key of the local EVM node, published with it.
        let key = "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d";
        let signature = sign_digest(key, &[7; 32]).unwrap();
        assert_eq!(signature.len(), 130);
        assert!(signature.ends_with("1b") || signature.ends_with("1c"));
        assert_eq!(sign_digest(key, &[7; 32]).unwrap(), signature);
        assert_ne!(sign_digest(key, &[8; 32]).unwrap(), signature);
        assert!(sign_digest("zz", &[7; 32]).is_err());
    }
}

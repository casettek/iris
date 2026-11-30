//! One-round non-interactive challenge and `pipeline_defence` rules.

use super::*;

#[test]
fn a_checkpoint_is_the_boundary_a_raster_run_commits() {
    let list = Claim::honest().list;
    use raster_core::pipeline_structure::commitment::{PipelineClaim, StageCheckpoint};
    let stage = |checkpoint: &Checkpoint| StageCheckpoint {
        name: checkpoint.stage.clone(),
        program_commitment: hex::decode(&checkpoint.program_commitment).unwrap(),
        input_manifest_commitment: hex::decode(&checkpoint.input_commitment).unwrap(),
        output_payload_commitment: hex::decode(&checkpoint.output_sha256).unwrap(),
        output_structural_commitment: hex::decode(&checkpoint.output_commitment).unwrap(),
    };
    let pipeline = |stages: Vec<StageCheckpoint>| {
        let last = stages.len() as u32 - 1;
        PipelineClaim::new([9; 32], Default::default(), Vec::new(), last, stages).unwrap()
    };
    let raster = pipeline(list.checkpoints.iter().map(stage).collect());
    assert_eq!(raster_boundary_mismatch(&list, &raster), None);

    let mut other_program = raster.clone();
    other_program.checkpoints[2].program_commitment = vec![3; 32];
    assert!(raster_boundary_mismatch(&list, &other_program)
        .unwrap()
        .contains("stage 2 (check_c0): the checkpoint's program"));

    let mut other_input = raster.clone();
    other_input.checkpoints[0].input_manifest_commitment = vec![3; 32];
    assert!(raster_boundary_mismatch(&list, &other_input)
        .unwrap()
        .contains("input manifest commitment"));

    let mut other_output = raster.clone();
    other_output.checkpoints[1].output_payload_commitment = vec![3; 32];
    assert!(raster_boundary_mismatch(&list, &other_output)
        .unwrap()
        .contains("output hash"));

    let shorter = pipeline(vec![stage(&list.checkpoints[0])]);
    assert!(raster_boundary_mismatch(&list, &shorter)
        .unwrap()
        .contains("4 checkpoints"));
}

const TRANSITION_ID: [u8; 32] = [0x7a; 32];
const AUTHORIZATION_ID: [u8; 32] = [0xa0; 32];
const PIPELINE_CHECK_ID: [u8; 32] = [0x5c; 32];

fn pinned() -> PinnedDefencePrograms<'static> {
    PinnedDefencePrograms {
        transition_image_id: &TRANSITION_ID,
        authorization_image_id: &AUTHORIZATION_ID,
        pipeline_check_image_id: &PIPELINE_CHECK_ID,
    }
}

fn trace_header() -> TraceCommitmentHeader {
    TraceCommitmentHeader {
        bits_packer: BitPacker::new(1),
        fingerprint_len: 200,
        fingerprint_root: vec![1; 32],
        revealed_items_commitment: vec![2; 32],
        window_size: 128,
        revealed_tail_roots_commitment: vec![3; 32],
    }
}

fn stage_submission(claim: &Claim, stage: u32, claimed_output: &str) -> ChallengeSubmission {
    ChallengeSubmission {
        version: CHALLENGE_SUBMISSION_VERSION,
        challenger: NO_ADDRESS.to_string(),
        checkpoints_root: claim.submission.checkpoints_root.clone(),
        scope: ChallengeScope::Stage,
        stage,
        claimed_output: claimed_output.to_string(),
        trace_header: Some(trace_header()),
        availability: Vec::new(),
    }
}

fn pipeline_submission(claim: &Claim) -> ChallengeSubmission {
    ChallengeSubmission {
        version: CHALLENGE_SUBMISSION_VERSION,
        challenger: NO_ADDRESS.to_string(),
        checkpoints_root: claim.submission.checkpoints_root.clone(),
        scope: ChallengeScope::Pipeline,
        stage: 0,
        claimed_output: String::new(),
        trace_header: None,
        availability: Vec::new(),
    }
}

fn defence_journal(
    claim_digest: [u8; 32],
    scope: Scope,
    reason: DefenceReason,
    trace_commitment: Option<[u8; 32]>,
    attested_output: Option<Vec<u8>>,
    with_window_ids: bool,
) -> DefenceJournal {
    DefenceJournal {
        challenge_digest: [0x11; 32],
        claim_digest,
        structure_digest: STRUCTURE,
        scope,
        reason,
        trace_commitment: trace_commitment.map(|h| h.to_vec()),
        attested_output,
        consistency_image_id: PIPELINE_CHECK_ID.to_vec(),
        authorization_image_id: with_window_ids.then(|| AUTHORIZATION_ID.to_vec()),
        transition_image_id: with_window_ids.then(|| TRANSITION_ID.to_vec()),
    }
}

#[test]
fn a_pipeline_challenge_is_dismissed_only_by_pipeline_consistency() {
    let claim = Claim::honest();
    let digest = claim
        .submission
        .claim_digest(
            &structure(),
            &registered(),
            &claim.submission.posted_run_inputs(),
        )
        .unwrap();
    let challenge = pipeline_submission(&claim);

    let ok_journal = defence_journal(
        digest,
        Scope::Pipeline,
        DefenceReason::Consistent,
        None,
        None,
        false,
    );
    assert_eq!(
        check_defence_journal(&digest, &challenge, &ok_journal, pinned(), None),
        Ok(())
    );

    // Wrong claim digest.
    let mut wrong_claim = ok_journal.clone();
    wrong_claim.claim_digest = [0x99; 32];
    assert_eq!(
        check_defence_journal(&digest, &challenge, &wrong_claim, pinned(), None),
        Err(DefenceRejection::AnotherClaim)
    );

    // Wrong pipeline_check image ID.
    let mut wrong_check = ok_journal.clone();
    wrong_check.consistency_image_id = vec![0x99; 32];
    assert_eq!(
        check_defence_journal(&digest, &challenge, &wrong_check, pinned(), None),
        Err(DefenceRejection::ConsistencyImageIdMismatch)
    );

    // Stage scope cannot dismiss a Pipeline challenge.
    let mut wrong_scope = ok_journal.clone();
    wrong_scope.scope = Scope::Stage(0);
    assert_eq!(
        check_defence_journal(&digest, &challenge, &wrong_scope, pinned(), None),
        Err(DefenceRejection::AnotherScope)
    );

    // Refuted cannot dismiss a Pipeline challenge.
    let mut wrong_reason = ok_journal.clone();
    wrong_reason.reason = DefenceReason::Refuted;
    assert_eq!(
        check_defence_journal(&digest, &challenge, &wrong_reason, pinned(), None),
        Err(DefenceRejection::InvalidDefenceReason)
    );
}

#[test]
fn a_stage_challenge_is_dismissed_by_refuted_mislabelled_or_matching_consistent() {
    let claim = Claim::honest();
    let digest = claim
        .submission
        .claim_digest(
            &structure(),
            &registered(),
            &claim.submission.posted_run_inputs(),
        )
        .unwrap();
    let stage = 1u32;
    let checkpoint = &claim.list.checkpoints[stage as usize];
    let claimed_hash = procedure_definition::checkpoint::checkpoint_hash(checkpoint).unwrap();
    let challenger_output = hex::encode([0x13; 32]);
    let trace_digest: [u8; 32] = trace_header().digest().try_into().unwrap();
    let challenge = stage_submission(&claim, stage, &challenger_output);

    // 1. Refuted (trace diverges from honest execution of stage 1).
    let refuted = defence_journal(
        digest,
        Scope::Stage(stage),
        DefenceReason::Refuted,
        Some(trace_digest),
        None,
        true,
    );
    assert_eq!(
        check_defence_journal(&digest, &challenge, &refuted, pinned(), None),
        Ok(())
    );

    // Wrong stage or trace or image IDs are rejected.
    let mut other_stage = refuted.clone();
    other_stage.scope = Scope::Stage(2);
    assert_eq!(
        check_defence_journal(&digest, &challenge, &other_stage, pinned(), None),
        Err(DefenceRejection::AnotherScope)
    );
    let mut other_trace = refuted.clone();
    other_trace.trace_commitment = Some(vec![0x99; 32]);
    assert_eq!(
        check_defence_journal(&digest, &challenge, &other_trace, pinned(), None),
        Err(DefenceRejection::AnotherTraceCommitment)
    );
    let mut wrong_trans = refuted.clone();
    wrong_trans.transition_image_id = Some(vec![0x99; 32]);
    assert_eq!(
        check_defence_journal(&digest, &challenge, &wrong_trans, pinned(), None),
        Err(DefenceRejection::TransitionImageIdMismatch)
    );
    let mut wrong_auth = refuted.clone();
    wrong_auth.authorization_image_id = Some(vec![0x99; 32]);
    assert_eq!(
        check_defence_journal(&digest, &challenge, &wrong_auth, pinned(), None),
        Err(DefenceRejection::AuthorizationImageIdMismatch)
    );
    let mut missing_window = refuted.clone();
    missing_window.transition_image_id = None;
    assert_eq!(
        check_defence_journal(&digest, &challenge, &missing_window, pinned(), None),
        Err(DefenceRejection::InvalidDefenceReason)
    );

    // 2. Mislabelled (terminal match attesting an output != challenger's claimed_output).
    let honest_output = hex::decode(&checkpoint.output_sha256).unwrap();
    let mislabelled = defence_journal(
        digest,
        Scope::Stage(stage),
        DefenceReason::Mislabelled,
        Some(trace_digest),
        Some(honest_output),
        true,
    );
    assert_eq!(
        check_defence_journal(&digest, &challenge, &mislabelled, pinned(), None),
        Ok(())
    );
    // Attesting the exact output the challenger claimed is rejected.
    let mut same_output = mislabelled.clone();
    same_output.attested_output = Some(vec![0x13; 32]);
    assert_eq!(
        check_defence_journal(&digest, &challenge, &same_output, pinned(), None),
        Err(DefenceRejection::OutputIsTheClaimed)
    );

    // 3. Consistent on a Stage challenge: only allowed when challenger claimed
    // the claim's own output (`O' == C_i.output_sha256`) and checkpoint opens.
    let consistent = defence_journal(
        digest,
        Scope::Stage(stage),
        DefenceReason::Consistent,
        None,
        None,
        false,
    );
    // Rejects when challenger claimed a differing output.
    assert_eq!(
        check_defence_journal(
            &digest,
            &challenge,
            &consistent,
            pinned(),
            Some((&claimed_hash, checkpoint))
        ),
        Err(DefenceRejection::AnotherOutput)
    );
    // Accepts when a malicious challenger claimed the claim's own output.
    let same_output_challenge = stage_submission(&claim, stage, &checkpoint.output_sha256);
    assert_eq!(
        check_defence_journal(
            &digest,
            &same_output_challenge,
            &consistent,
            pinned(),
            Some((&claimed_hash, checkpoint))
        ),
        Ok(())
    );
    // Rejects without an opened checkpoint or with a wrong checkpoint.
    assert_eq!(
        check_defence_journal(&digest, &same_output_challenge, &consistent, pinned(), None),
        Err(DefenceRejection::NotTheCheckpoint)
    );
    assert_eq!(
        check_defence_journal(
            &digest,
            &same_output_challenge,
            &consistent,
            pinned(),
            Some((&claimed_hash, &claim.list.checkpoints[2]))
        ),
        Err(DefenceRejection::NotTheCheckpoint)
    );
}

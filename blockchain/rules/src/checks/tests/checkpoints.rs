//! What a contract reads from a claim's checkpoints with no replay.

use super::*;

#[test]
fn canonical_checkpoint_hashes_ignore_display_name() {
    let claim = Claim::honest();
    let original = &claim.list.checkpoints[1];
    let mut renamed = original.clone();
    renamed.stage = String::from("a_different_display_label");
    renamed.input_sources.clear();
    assert_eq!(
        procedure_definition::checkpoint::checkpoint_hash(original).unwrap(),
        procedure_definition::checkpoint::checkpoint_hash(&renamed).unwrap()
    );
    assert_eq!(first_unapproved_stage(&pins().programs, &claim.list), None);
}

#[test]
fn the_hashes_presented_are_the_list_the_claim_committed() {
    let claim = Claim::honest();
    let mut other = claim.hashes.clone();
    other.extend_from_slice(claim.hashes.split(|byte| *byte == b'\n').next().unwrap());
    other.push(b'\n');
    assert!(matches!(
        CheckpointHashes::open(&claim.submission, &other),
        Err(ChallengeRefusal::AnotherCheckpointHashes { .. })
    ));

    let opened = claim.opened();
    assert_eq!(opened.len(), 4);
    assert_eq!(
        opened.listed_hash(4),
        Err(ChallengeRefusal::UnknownStage {
            challenged: 4,
            stages: 4
        })
    );
    // A checkpoint that is not the claim's opens nowhere in its list.
    let mut forged = claim.list.checkpoints[1].clone();
    forged.program_commitment = hex::encode([3; 32]);

    // Something that is not a hash list, and a list of nothing.
    assert_eq!(
        CheckpointHashes::open(&claim.submission, b"not hashes\n"),
        Err(ChallengeRefusal::MalformedCheckpointHashes)
    );
    assert_eq!(
        CheckpointHashes::open(&claim.submission, b""),
        Err(ChallengeRefusal::EmptyCheckpointHashes)
    );
    // The same root over another count is another list.
    let mut miscounted = claim.submission.clone();
    miscounted.checkpoint_count += 1;
    assert!(matches!(
        CheckpointHashes::open(&miscounted, &claim.hashes),
        Err(ChallengeRefusal::AnotherCheckpointHashes { .. })
    ));

    // What a contract does with the root alone: open one checkpoint
    // with its path.
    let hashes = procedure_definition::checkpoint::checkpoint_hashes(&claim.list).unwrap();
    let root = &claim.submission.checkpoints_root;
    let count = claim.submission.checkpoint_count;
    for (index, checkpoint) in claim.list.checkpoints.iter().enumerate() {
        let path = procedure_definition::checkpoint::checkpoint_opening(&hashes, index).unwrap();
        let opens = |index: u32, checkpoint: &Checkpoint, count: u32| {
            procedure_definition::checkpoint::verify_checkpoint_opening(
                root, count, index, checkpoint, &path,
            )
        };
        assert!(opens(index as u32, checkpoint, count));
        assert!(!opens(index as u32, &forged, count));
        assert!(!opens(index as u32 ^ 1, checkpoint, count));
        assert!(!opens(index as u32, checkpoint, count + 1));
    }
    assert!(is_address(NO_ADDRESS));
    assert!(!is_address("0xABCDEF0000000000000000000000000000000000"));
    assert!(!is_address("0000000000000000000000000000000000000000"));
}

#[test]
fn nothing_voids_an_honest_claim() {
    let claim = Claim::honest();
    assert_eq!(claim.read_check("check"), Ok(None));
    assert_eq!(
        check_header(
            &structure(),
            &registered(),
            &claim.submission,
            &claim.submission.posted_run_inputs()
        ),
        Ok(())
    );
}

#[test]
fn a_record_read_from_another_check_voids_the_claim() {
    // The cheat: the result stage reads the real check, whose record is not
    // valid, and the claim's records point at another stage for it. The
    // result stage is too short to dispute, so the pointer is held to what
    // the stage loaded.
    let honest = Claim::honest();
    let mut checkpoints = honest.list.checkpoints.clone();
    checkpoints[3]
        .input_sources
        .insert(String::from("check"), 1);
    let lying = Claim::of(checkpoints, honest.manifests.clone());
    assert_eq!(
        lying.read_check("check"),
        Ok(Some(ClaimFault::NotTheReadCheck))
    );

    let opened = honest.opened();
    let stated = stated_records(&honest);
    let result = &honest.list.checkpoints[3];
    let read = |stated: &crate::availability::StatedRecords,
                result: &Checkpoint,
                manifest: &[u8],
                input: &str,
                producer: &Checkpoint| {
        opened.check_read_check(stated, result, manifest, input, producer)
    };
    let check = &honest.list.checkpoints[2];
    assert_eq!(
        read(&stated, result, &honest.manifests[3], "check", check),
        Ok(None)
    );
    // Another stage than the last, another list, another producer than the
    // one the records name, an input the records name no check for, and one
    // the list does not hold.
    assert!(matches!(
        read(&stated, check, &honest.manifests[2], "check", check),
        Err(ChallengeRefusal::NotTheCheckpoint { stage: 3, .. })
    ));
    assert!(matches!(
        read(&stated, result, &honest.manifests[2], "check", check),
        Err(ChallengeRefusal::NotTheInputManifest { stage: 3, .. })
    ));
    assert!(matches!(
        read(
            &stated,
            result,
            &honest.manifests[3],
            "check",
            &honest.list.checkpoints[1]
        ),
        Err(ChallengeRefusal::NotTheCheckpoint { stage: 2, .. })
    ));
    assert_eq!(
        read(&stated, result, &honest.manifests[3], "forms", check),
        Err(ChallengeRefusal::NoStatedCheck {
            input: String::from("forms")
        })
    );
    let mut misnamed = stated.clone();
    misnamed.result_inputs.insert(String::from("other"), 2);
    assert_eq!(
        read(&misnamed, result, &honest.manifests[3], "other", check),
        Err(ChallengeRefusal::NotAnInput {
            stage: 3,
            input: String::from("other")
        })
    );
}

#[test]
fn a_header_is_made_from_the_procedure_and_what_the_claim_posted() {
    use raster_core::pipeline_structure::challenge::PipelineFaultJournal;
    use raster_core::pipeline_structure::checks::PipelineFaultKind;
    use raster_core::pipeline_structure::commitment::{PipelineClaim, StageCheckpoint};

    let claim = Claim::honest();
    let header = |submission: &ClaimSubmission| {
        submission.header(&structure(), &registered(), &submission.posted_run_inputs())
    };
    // The header is the one Raster makes of the same run: the same
    // structure, the same values of every input, the same checkpoints.
    let hash = |text: &str| ::common_identity::context::parse_id(text).unwrap();
    let rasters = PipelineClaim::new(
        STRUCTURE,
        run_inputs()
            .into_iter()
            .map(|(name, values)| {
                (
                    name.to_string(),
                    values.iter().map(|value| hash(value)).collect(),
                )
            })
            .collect(),
        Vec::new(),
        3,
        claim
            .list
            .checkpoints
            .iter()
            .map(|checkpoint| {
                procedure_definition::checkpoint::raster_checkpoint(checkpoint).unwrap()
            })
            .collect::<Vec<StageCheckpoint>>(),
    )
    .unwrap();
    assert_eq!(header(&claim.submission), Ok(rasters.header.clone()));
    assert_eq!(
        claim.submission.claim_digest(
            &structure(),
            &registered(),
            &claim.submission.posted_run_inputs()
        ),
        Ok(rasters.header.digest())
    );
    // What a claimer writes from Raster's claim, with the import's inputs
    // left to the procedure, is what the claim states.
    let mut stated = RasterHeader::of(&rasters);
    assert_eq!(stated.inputs[1].values, layer_values());
    stated.leave_to(&registered());
    assert_eq!(stated, claim.submission.raster);

    let changed = |change: fn(&mut ClaimSubmission)| {
        let mut submission = claim.submission.clone();
        change(&mut submission);
        header(&submission)
    };
    // The cheat: post the real prompt, and state another text for the run.
    // A challenger has only the hash of that text, so it cannot run a stage
    // on it. The header holds nothing for a run's own input but a posted
    // value.
    assert_eq!(
        changed(|claim| claim.raster.inputs[2].values = vec![hex::encode([0x77; 32])]),
        Err(SubmissionRejection::InputNotPosted {
            input: String::from("text")
        })
    );
    // A claim that posted nothing holds no run input at all.
    assert_eq!(
        changed(|claim| claim.availability.clear()),
        Err(SubmissionRejection::InputNotPosted {
            input: String::from("forms")
        })
    );
    // The import's data is the procedure's to state: a claim that leaves it
    // out, or gives values of its own for it, states no header.
    assert_eq!(
        changed(|claim| {
            claim.raster.inputs.remove(1);
        }),
        Err(SubmissionRejection::MissingPinnedInput {
            input: String::from("layer")
        })
    );
    assert_eq!(
        changed(|claim| claim.raster.inputs[1].values = layer_values()),
        Err(SubmissionRejection::MalformedHeader)
    );
    // A header lists its inputs one way, and its fields are hashes.
    assert_eq!(
        changed(|claim| claim.raster.inputs.swap(0, 2)),
        Err(SubmissionRejection::MalformedHeader)
    );
    assert_eq!(
        changed(|claim| claim.raster.inputs[0].name = String::from("layer")),
        Err(SubmissionRejection::MalformedHeader)
    );
    assert_eq!(
        changed(|claim| claim.raster.result_payload = String::from("not a hash")),
        Err(SubmissionRejection::MalformedHeader)
    );
    // A posted value in another place is a header, of another run: Raster's
    // checks say whether its stages loaded what it holds.
    let moved = changed(|claim| {
        let forms = claim.raster.inputs[0].values.clone();
        claim.raster.inputs[2].values = forms;
    })
    .unwrap();
    assert_ne!(moved.digest(), rasters.header.digest());

    // A proof of Raster's check program voids the claim it names, under the
    // procedure's structure.
    let journal = |claim_digest, structure_digest| PipelineFaultJournal {
        claim_digest,
        structure_digest,
        fault: PipelineFaultKind::Identity { stage: 1 },
    };
    let is_of = |journal: &PipelineFaultJournal| {
        wiring_proof_is_of(&structure(), &registered(), &claim.submission, journal)
    };
    assert!(is_of(&journal(rasters.header.digest(), STRUCTURE)));
    assert!(!is_of(&journal([3; 32], STRUCTURE)));
    assert!(!is_of(&journal(rasters.header.digest(), [3; 32])));
    assert!(!is_of(&journal(moved.digest(), STRUCTURE)));
}

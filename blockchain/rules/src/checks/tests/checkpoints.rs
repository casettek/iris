//! What a contract reads from a claim's checkpoints with no replay.

use super::*;

#[test]
fn a_challenge_gives_a_checkpoint_of_its_own() {
    let claim = Claim::honest();
    let opened = claim.opened();
    let admit = |stage: u32, own: &Checkpoint, list: &[u8]| {
        opened.admit_challenge(&pins().programs, stage, own, list)
    };
    // A challenger whose run of the layer ended in another output.
    let own = checkpoint("range_p0_l0", LAYER, &claim.manifests[1], &[], b"another");
    assert_eq!(
        admit(1, &own, &claim.manifests[1]),
        Ok(StageAdmission::Disputed {
            program_commitment: hex::encode(LAYER)
        })
    );
    assert_eq!(first_unapproved_stage(&pins().programs, &claim.list), None);

    // The claim's own checkpoint disputes nothing, whoever gives it. The
    // producers a checkpoint names are no part of what it commits to.
    assert_eq!(
        admit(1, &claim.list.checkpoints[1], &claim.manifests[1]),
        Err(ChallengeRefusal::NotDisputed { stage: 1 })
    );
    let mut pointed = claim.list.checkpoints[1].clone();
    pointed.input_sources.clear();
    assert_eq!(
        admit(1, &pointed, &claim.manifests[1]),
        Err(ChallengeRefusal::NotDisputed { stage: 1 })
    );
    // It is a checkpoint of that stage and no other.
    assert!(matches!(
        admit(2, &claim.list.checkpoints[1], &claim.manifests[1]),
        Ok(StageAdmission::Disputed { .. })
    ));
    assert_eq!(
        admit(4, &own, &claim.manifests[1]),
        Err(ChallengeRefusal::UnknownStage {
            challenged: 4,
            stages: 4
        })
    );

    // A program no stage of the procedure runs, or none.
    for program in [hex::encode([3; 32]), String::new()] {
        let mut unapproved = own.clone();
        unapproved.program_commitment = program.clone();
        assert_eq!(
            admit(1, &unapproved, &claim.manifests[1]),
            Ok(StageAdmission::UnapprovedProgram {
                program_commitment: program
            })
        );
    }

    // The input list is the one the checkpoint commits to, in the form a
    // proof can be made of.
    assert!(matches!(
        admit(1, &own, &claim.manifests[2]),
        Err(ChallengeRefusal::NotTheInputManifest { stage: 1, .. })
    ));
    let unreadable = checkpoint("range_p0_l0", LAYER, b"not a list", &[], b"another");
    assert_eq!(
        admit(1, &unreadable, b"not a list"),
        Err(ChallengeRefusal::UnreadableInputList { stage: 1 })
    );
}

#[test]
fn a_challenge_is_dismissed_by_a_linking_proof_or_by_a_showing() {
    use raster_core::pipeline_structure::challenge::PipelineFaultJournal;
    use raster_core::pipeline_structure::checks::PipelineFaultKind;

    let claim = Claim::honest();
    let opened = claim.opened();
    let claimed = &claim.list.checkpoints[1];
    // A challenger's checkpoint of the layer: on other inputs, to another
    // output.
    let own = checkpoint("range_p0_l0", LAYER, &claim.manifests[2], &[], b"another");

    // The header a linking proof is of: the claim's, with the challenger's
    // checkpoint in the stage's place.
    let mut swapped = claim.submission.clone();
    swapped.checkpoints_root = opened.swapped_root(1, &own).unwrap();
    assert_ne!(swapped.checkpoints_root, claim.submission.checkpoints_root);
    assert_eq!(
        opened.swapped_root(1, claimed).unwrap(),
        claim.submission.checkpoints_root
    );
    let digest = |submission: &ClaimSubmission| {
        submission
            .claim_digest(&structure(), &registered(), &submission.posted_run_inputs())
            .unwrap()
    };
    let journal = |claim_digest, structure_digest, fault| PipelineFaultJournal {
        claim_digest,
        structure_digest,
        fault,
        authorization_image_id: None,
    };
    let dismisses = |journal: &PipelineFaultJournal| {
        opened.linking_proof_dismisses(
            &structure(),
            &registered(),
            &claim.submission,
            1,
            &own,
            journal,
        )
    };
    let input = || PipelineFaultKind::Input {
        stage: 1,
        parameter: String::from("activations"),
    };
    assert_eq!(
        dismisses(&journal(digest(&swapped), STRUCTURE, input())),
        Ok(())
    );
    assert_eq!(
        dismisses(&journal(
            digest(&swapped),
            STRUCTURE,
            PipelineFaultKind::Identity { stage: 1 }
        )),
        Ok(())
    );
    // A fault of another stage, or of no stage: a header with one checkpoint
    // swapped can have a fault its challenger did not make.
    for fault in [
        PipelineFaultKind::Identity { stage: 2 },
        PipelineFaultKind::Input {
            stage: 3,
            parameter: String::from("check"),
        },
        PipelineFaultKind::Layout { repeat: None },
        PipelineFaultKind::Result,
    ] {
        assert_eq!(
            dismisses(&journal(digest(&swapped), STRUCTURE, fault)),
            Err(ChallengeRefusal::NotALinkingFault)
        );
    }
    // A proof of the claim's own header is a fault of the claim, and one of
    // another structure is of another pipeline.
    assert_eq!(
        dismisses(&journal(digest(&claim.submission), STRUCTURE, input())),
        Err(ChallengeRefusal::AnotherClaim)
    );
    assert_eq!(
        dismisses(&journal(digest(&swapped), [3; 32], input())),
        Err(ChallengeRefusal::AnotherClaim)
    );

    // The cheat a showing answers: the claim's own checkpoint under another
    // label, with an honest trace. No proof refutes a right checkpoint.
    let mut relabelled = claimed.clone();
    relabelled.stage = String::from("range");
    assert!(matches!(
        opened.admit_challenge(&pins().programs, 1, &relabelled, &claim.manifests[1]),
        Ok(StageAdmission::Disputed { .. })
    ));
    let shows = |shown: &Checkpoint, list: &[u8], own: &Checkpoint| {
        opened.showing_dismisses(1, shown, list, own)
    };
    assert_eq!(shows(claimed, &claim.manifests[1], &relabelled), Ok(()));
    // A challenger with another output is not answered by a showing.
    assert_eq!(
        shows(claimed, &claim.manifests[1], &own),
        Err(ChallengeRefusal::AnotherOutput { stage: 1 })
    );
    // What is shown is the claim's own checkpoint and its own list.
    assert!(matches!(
        shows(&relabelled, &claim.manifests[1], &relabelled),
        Err(ChallengeRefusal::NotTheCheckpoint { stage: 1, .. })
    ));
    assert!(matches!(
        shows(claimed, &claim.manifests[2], &relabelled),
        Err(ChallengeRefusal::NotTheInputManifest { stage: 1, .. })
    ));

    // Which way a defender takes, from its own checkpoint and the
    // challenger's.
    assert_eq!(dismissal(claimed, &relabelled), Dismissal::Showing);
    assert_eq!(dismissal(claimed, &own), Dismissal::LinkingProof);
    let mut another_program = claimed.clone();
    another_program.program_commitment = hex::encode([3; 32]);
    another_program.output_sha256 = hex::encode([3; 32]);
    assert_eq!(
        dismissal(claimed, &another_program),
        Dismissal::LinkingProof
    );
    let mut another_output = claimed.clone();
    another_output.output_sha256 = hex::encode([3; 32]);
    assert_eq!(dismissal(claimed, &another_output), Dismissal::FaultProof);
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
    for stage in 0..4 {
        assert_eq!(claim.readable(stage), Ok(None));
    }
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
fn an_input_list_that_cannot_be_read_voids_the_claim() {
    let real = output_commitment(b"layered");
    let made_up = output_commitment(b"activations nobody computed");
    let entry = |commitment: &str, encoding: &str, kind: &str| {
        format!(
            "{{\n    \"commitment\": \"{commitment}\",\n    \"encoding\": \"{encoding}\",\n    \"type\": \"{kind}\"\n  }}"
        )
    };
    let raster = |commitment: &str| entry(commitment, "raster", "sha256");
    // The same name twice: one reader takes the first, another the last.
    let twice = format!(
        "{{\n  \"activations\": {},\n  \"activations\": {},\n  \"prior\": {}\n}}",
        raster(&real),
        raster(&made_up),
        raster(&empty_edge())
    );
    // Honest content, another spelling.
    let respaced = String::from_utf8(manifest(&[
        ("activations", &real),
        ("prior", &empty_edge()),
    ]))
    .unwrap()
    .replace("\n  \"prior\"", "\n\n  \"prior\"");
    // Canonical, but with text a reader would have to unescape or decode:
    // a contract reads the list byte by byte and takes only plain text.
    let escaped = manifest(&[("activations", &real), ("pri\"r", &empty_edge())]);
    let beyond_ascii = manifest(&[("activations", &real), ("pri\u{f6}r", &empty_edge())]);
    // Canonical, and an entry Raster's authorization program stops on:
    // another kind of commitment, or an encoding it has none of.
    let of = |encoding: &str, kind: &str| {
        format!(
            "{{\n  \"activations\": {},\n  \"prior\": {}\n}}",
            entry(&real, encoding, kind),
            raster(&empty_edge())
        )
    };
    for bytes in [
        twice.into_bytes(),
        respaced.into_bytes(),
        escaped,
        beyond_ascii,
        of("raster", "sha512").into_bytes(),
        of("json", "sha256").into_bytes(),
        b"not a list".to_vec(),
    ] {
        let honest = Claim::honest();
        let mut manifests = honest.manifests;
        manifests[2] = bytes;
        let mut checkpoints = honest.list.checkpoints;
        checkpoints[2] = checkpoint(
            "check_c0",
            CHECK,
            &manifests[2],
            &[("activations", 1)],
            b"last",
        );
        let claim = Claim::of(checkpoints, manifests);
        assert_eq!(claim.readable(2), Ok(Some(ClaimFault::UnreadableInputs)));
        // The stages around it are read as they are.
        assert_eq!(claim.readable(1), Ok(None));
    }
    // Both encodings Raster has are read.
    assert!(readable_input_manifest(of("postcard", "sha256").as_bytes()));
    assert!(readable_input_manifest(b"{}"));

    // A challenger presents the list the checkpoint commits to, and no
    // other.
    let claim = Claim::honest();
    assert!(matches!(
        claim
            .opened()
            .check_readable(2, &claim.list.checkpoints[2], &claim.manifests[1]),
        Err(ChallengeRefusal::NotTheInputManifest { stage: 2, .. })
    ));
    assert!(matches!(
        claim
            .opened()
            .check_readable(2, &claim.list.checkpoints[1], &claim.manifests[1]),
        Err(ChallengeRefusal::NotTheCheckpoint { stage: 2, .. })
    ));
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
        authorization_image_id: None,
    };
    let is_of = |journal: &PipelineFaultJournal| {
        wiring_proof_is_of(&structure(), &registered(), &claim.submission, journal)
    };
    assert!(is_of(&journal(rasters.header.digest(), STRUCTURE)));
    assert!(!is_of(&journal([3; 32], STRUCTURE)));
    assert!(!is_of(&journal(rasters.header.digest(), [3; 32])));
    assert!(!is_of(&journal(moved.digest(), STRUCTURE)));
}

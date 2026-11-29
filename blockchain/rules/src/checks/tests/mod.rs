//! The contract rules' tests, by subject, over one set of fixtures: a
//! contract's pins and a small claim with its checkpoints.

use super::*;

use std::path::PathBuf;

use super::stage_dispute::{DefenceRefusal, PipelineCommitment};
use raster_core::transition::{TraceCommitmentHeader, TransitionJournal};

use sha2::{Digest, Sha256};

use crate::availability::{BlobContents, PostedBlob};
use inference_manifest::native_run::{model_id_of, ModelCommitment, ModelManifest};
use procedure_definition::checkpoint::{checkpoints_root, Checkpoint, CheckpointList};

use super::stage_dispute::DefenceReason;
use procedure_definition::procedure_kind::ProcedureKind;
use raster_core::fingerprint::{BitPacker, Fingerprint};
use raster_core::transition::{
    EntrypointAuthorization, InitTransition, OutputAuthorization, SerializableFrontier,
    TransitionState,
};

mod checkpoints;
mod dispute;
mod pins;
mod submission;

const REQUIRED: RequiredParameters = RequiredParameters {
    raw_prompt: true,
    max_new_tokens: 8,
};

const BIND: [u8; 32] = [1; 32];

const CHECK: [u8; 32] = [2; 32];

const RESULT: [u8; 32] = [0x1e; 32];

const LAYER: [u8; 32] = [4; 32];

fn empty_edge() -> String {
    hex::encode([0xee; 32])
}

/// The structure the fixture's pipeline is pinned as.
const STRUCTURE: [u8; 32] = [0x5d; 32];

/// The layer weights the fixture's import gives, one per layer.
fn layer_values() -> Vec<String> {
    vec![hex::encode([8; 32]), hex::encode([0x1b; 32])]
}

/// The run inputs of the fixture's pipeline with the values a run gives
/// them, in name order: the forms and the text are the run's own, and the
/// layer weights are the import's.
fn run_inputs() -> Vec<(&'static str, Vec<String>)> {
    vec![
        ("forms", vec![hex::encode([6; 32])]),
        ("layer", layer_values()),
        ("text", vec![hex::encode([9; 32])]),
    ]
}

/// Four programs: the first takes nothing from the pipeline, a layer takes
/// `activations` from a bind or another layer, the check takes
/// `activations` from a layer and `prior` from a check or the empty edge,
/// and the result takes `check` from a check. The pins hold none of that:
/// the structure does, and the pins hold its digest.
fn pins() -> ContractPins {
    let model_commitments = vec![ModelCommitment {
        role: String::from("tokenizer"),
        commitment: hex::encode([7; 32]),
    }];
    let program = |stage: &str, id: [u8; 32]| StageProgram {
        stage: stage.to_string(),
        program_commitment: hex::encode(id),
    };
    ContractPins {
        version: CONTRACT_PINS_VERSION,
        procedure_kind: ProcedureKind::verify_single(),
        programs: ProgramPins {
            family: String::from("gemma-dense"),
            stage_programs: vec![
                program("prompt-bind", BIND),
                program("prefill-range", LAYER),
                program("sequence-check", CHECK),
                program("claim-result", RESULT),
            ],
        },
        models: vec![ModelPins {
            model_id: model_id_of(&model_commitments),
            model_commitments,
            range_size: 512,
        }],
    }
}

/// The inputs the fixture's procedure registers: the layer weights, which
/// the import gives.
fn registered() -> Vec<PinnedInput> {
    vec![PinnedInput {
        name: String::from("layer"),
        len: 2,
        root: input_root(&layer_values()).unwrap(),
    }]
}

fn structure() -> String {
    hex::encode(STRUCTURE)
}

/// What an inference on this model submits for this output of the
/// fixture's input.
fn inference(model: &ModelPins, input: &str, output: &str) -> SubmittedInference {
    SubmittedInference {
        output_text: output.to_string(),
        record: SubmittedRecord {
            statement_sha256: hex::encode(
                expected_statement(model, REQUIRED, input, &"00".repeat(32)).unwrap(),
            ),
            output_text_sha256: hex::encode(Sha256::digest(output.as_bytes())),
            valid: true,
        },
        result: no_source(forms()).result_of(output),
    }
}

/// A stage's input list as the pipeline writes it.
fn manifest(inputs: &[(&str, &str)]) -> Vec<u8> {
    let entries = inputs
            .iter()
            .map(|(name, commitment)| {
                (
                    name.to_string(),
                    serde_json::json!({"type": "sha256", "encoding": "raster", "commitment": commitment}),
                )
            })
            .collect::<serde_json::Map<_, _>>();
    serde_json::to_vec_pretty(&serde_json::Value::Object(entries)).unwrap()
}

fn output_commitment(output: &[u8]) -> String {
    hex::encode(Sha256::digest([b"structural:".as_slice(), output].concat()))
}

fn checkpoint(
    stage: &str,
    program: [u8; 32],
    inputs: &[u8],
    sources: &[(&str, u32)],
    output: &[u8],
) -> Checkpoint {
    Checkpoint {
        stage: stage.to_string(),
        program_commitment: hex::encode(program),
        input_commitment: hex::encode(Sha256::digest(inputs)),
        input_sources: sources
            .iter()
            .map(|(input, index)| (input.to_string(), *index))
            .collect(),
        output_commitment: output_commitment(output),
        output_sha256: hex::encode(Sha256::digest(output)),
    }
}

fn checkpoints_txt(list: &CheckpointList) -> Vec<u8> {
    let mut text = procedure_definition::checkpoint::checkpoint_hashes(list)
        .unwrap()
        .join("\n");
    text.push('\n');
    text.into_bytes()
}

/// An honest claim of four stages, bind then layer then check then
/// result, with each stage's input list.
struct Claim {
    submission: ClaimSubmission,
    list: CheckpointList,
    hashes: Vec<u8>,
    manifests: Vec<Vec<u8>>,
}

impl Claim {
    fn of(checkpoints: Vec<Checkpoint>, manifests: Vec<Vec<u8>>) -> Self {
        let pins = pins();
        let input = hex::encode([5; 32]);
        let list = CheckpointList { checkpoints };
        let hashes = checkpoints_txt(&list);
        let last = list.checkpoints.last().unwrap();
        // The claim names every input, and gives the values of its own: the
        // layer weights are the import's.
        let raster = RasterHeader {
            inputs: run_inputs()
                .into_iter()
                .map(|(name, values)| HeaderInput {
                    name: name.to_string(),
                    values: if name == "layer" { Vec::new() } else { values },
                })
                .collect(),
            result_stage: list.checkpoints.len() as u32 - 1,
            result_payload: last.output_sha256.clone(),
            result_structural: last.output_commitment.clone(),
        };
        let submission = ClaimSubmission {
            version: CLAIM_SUBMISSION_VERSION,
            procedure_kind: ProcedureKind::verify_single(),
            procedure: String::new(),
            claimer: NO_ADDRESS.to_string(),
            inferences: vec![inference(&pins.models[0], &input, "ZK")],
            consensus: None,
            input_text_sha256: input,
            source_sha256: "00".repeat(32),
            source: None,
            relays: Vec::new(),
            checkpoint_count: list.checkpoints.len() as u32,
            checkpoints_root: checkpoints_root(
                &procedure_definition::checkpoint::checkpoint_hashes(&list).unwrap(),
            )
            .unwrap(),
            raster,
            // The run inputs the claim posted: its text and its forms.
            availability: vec![PostedBlob {
                pointer: crate::availability::BlobPointer {
                    height: 1,
                    namespace: "00".repeat(29),
                    commitment: "00".repeat(32),
                },
                length: 1,
                contents: crate::availability::BlobContents {
                    submitter: NO_ADDRESS.to_string(),
                    run_inputs: vec![hex::encode([9; 32]), hex::encode([6; 32])],
                    ..Default::default()
                },
                proof: crate::availability::AvailabilityProof::host_checked(),
            }],
        };
        Self {
            submission,
            list,
            hashes,
            manifests,
        }
    }

    fn honest() -> Self {
        let manifests = vec![
            manifest(&[("text", &hex::encode([9; 32]))]),
            manifest(&[
                ("activations", &output_commitment(b"bound")),
                ("layer", &hex::encode([8; 32])),
            ]),
            manifest(&[
                ("activations", &output_commitment(b"layered")),
                ("prior", &empty_edge()),
            ]),
            manifest(&[
                ("check", &output_commitment(b"last")),
                ("forms", &hex::encode([6; 32])),
            ]),
        ];
        Self::of(
            vec![
                checkpoint("prompt_bind_p0", BIND, &manifests[0], &[], b"bound"),
                checkpoint(
                    "range_p0_l0",
                    LAYER,
                    &manifests[1],
                    &[("activations", 0)],
                    b"layered",
                ),
                checkpoint(
                    "check_c0",
                    CHECK,
                    &manifests[2],
                    &[("activations", 1)],
                    b"last",
                ),
                checkpoint("result", RESULT, &manifests[3], &[("check", 2)], b"result"),
            ],
            manifests,
        )
    }

    fn opened(&self) -> CheckpointHashes {
        CheckpointHashes::open(&self.submission, &self.hashes).unwrap()
    }

    /// Whether stage `stage`'s input list can be read, as a challenger
    /// pointing at it would have a contract say.
    fn readable(&self, stage: u32) -> std::result::Result<Option<ClaimFault>, ChallengeRefusal> {
        self.opened().check_readable(
            stage,
            &self.list.checkpoints[stage as usize],
            &self.manifests[stage as usize],
        )
    }

    /// Whether the check the claim's records name for `input` of its result
    /// stage is the one that stage read.
    fn read_check(&self, input: &str) -> std::result::Result<Option<ClaimFault>, ChallengeRefusal> {
        let stated = stated_records(self);
        let last = self.list.checkpoints.len() - 1;
        let producer = stated
            .result_inputs
            .get(input)
            .and_then(|position| self.list.checkpoints.get(*position as usize))
            .unwrap_or(&self.list.checkpoints[0]);
        self.opened().check_read_check(
            &stated,
            &self.list.checkpoints[last],
            &self.manifests[last],
            input,
            producer,
        )
    }
}

/// What a proof states of a claim: what its last stage states, taken to
/// be the submission's, and each record in the checks that stage names,
/// taken in the order of the procedure kind's inferences.
fn stated_records(claim: &Claim) -> crate::availability::StatedRecords {
    let last = claim.list.checkpoints.last().unwrap();
    let procedure_kind = claim.submission.procedure_kind;
    crate::availability::StatedRecords {
        checkpoints_root: claim.submission.checkpoints_root.clone(),
        result_program: last.program_commitment.clone(),
        result_inputs: last.input_sources.clone(),
        results: claim.submission.stated(),
        checks: (0..procedure_kind.inferences())
            .filter_map(|inference| {
                let input = procedure_kind.result_input_of(inference)?;
                let position = *last.input_sources.get(input)?;
                Some(crate::availability::StatedCheck {
                    checkpoint: position,
                    program: claim.list.checkpoints[position as usize]
                        .program_commitment
                        .clone(),
                    record: claim.submission.inferences.get(inference)?.record.clone(),
                })
            })
            .collect(),
    }
}

fn posted(records: crate::availability::StatedRecords) -> BlobContents {
    BlobContents {
        records: vec![records],
        ..BlobContents::default()
    }
}

const OTHER_CHECK_OUTPUT: &[u8] = b"second last";

const CONSENSUS: [u8; 32] = [0x2e; 32];

/// The second model of a consensus contract, and the programs of the
/// consensus procedure kind: the single one's without its result program, and
/// the consensus result, which takes `first` and `second` from a check.
fn consensus_pins() -> (ProgramPins, [ModelPins; 2]) {
    let single = pins();
    let model_commitments = vec![ModelCommitment {
        role: String::from("tokenizer"),
        commitment: hex::encode([0x17; 32]),
    }];
    let second = ModelPins {
        model_id: model_id_of(&model_commitments),
        model_commitments,
        range_size: 512,
    };
    let mut programs = single.programs;
    programs
        .stage_programs
        .retain(|program| program.stage != "claim-result");
    programs.stage_programs.push(StageProgram {
        stage: String::from("consensus-result"),
        program_commitment: hex::encode(CONSENSUS),
    });
    (programs, [single.models[0].clone(), second])
}

/// An honest consensus claim: the single fixture's three stages for each
/// of two models, then the consensus result reading both checks. The
/// first inference answers `ZK` and the second ` ZK`, the same form.
fn consensus_claim(second_output: &str) -> Claim {
    let (_, models) = consensus_pins();
    let single = Claim::honest();
    let mut manifests = single.manifests[..3].to_vec();
    manifests.extend(single.manifests[..3].iter().cloned());
    manifests.push(manifest(&[
        ("first", &output_commitment(b"last")),
        ("second", &output_commitment(OTHER_CHECK_OUTPUT)),
        ("forms", &hex::encode([6; 32])),
    ]));
    let mut checkpoints = single.list.checkpoints[..3].to_vec();
    for (stage, name) in ["prompt_bind_p0", "range_p0_l0", "check_c0"]
        .iter()
        .enumerate()
    {
        checkpoints[stage].stage = format!("m0_{name}");
    }
    checkpoints.extend([
        checkpoint("m1_prompt_bind_p0", BIND, &manifests[3], &[], b"bound"),
        checkpoint(
            "m1_range_p0_l0",
            LAYER,
            &manifests[4],
            &[("activations", 3)],
            b"layered",
        ),
        checkpoint(
            "m1_check_c0",
            CHECK,
            &manifests[5],
            &[("activations", 4)],
            OTHER_CHECK_OUTPUT,
        ),
        checkpoint(
            "result",
            CONSENSUS,
            &manifests[6],
            &[("first", 2), ("second", 5)],
            b"agreed",
        ),
    ]);
    let mut claim = Claim::of(checkpoints, manifests);
    let input = claim.submission.input_text_sha256.clone();
    claim.submission.procedure_kind = ProcedureKind::named("verify-consensus").unwrap();
    claim
        .submission
        .inferences
        .push(inference(&models[1], &input, second_output));
    claim.submission.consensus = Some(no_source(forms()).consensus_of("ZK", second_output));
    claim
}

/// The fixture's forms: its output, `ZK`, is the second.
fn forms() -> Vec<result_phase::Form> {
    [("no", 2), ("ZK", 1)]
        .into_iter()
        .map(|(text, code)| result_phase::Form {
            text: text.to_string(),
            code,
        })
        .collect()
}

fn no_source(forms: Vec<result_phase::Form>) -> RequiredOrigin {
    RequiredOrigin {
        source: None,
        forms,
        relay_recipe_sha256: None,
    }
}

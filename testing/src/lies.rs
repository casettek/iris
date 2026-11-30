//! The claims a lying claimer would submit, for tests of the paths that
//! catch them. Nothing here is anything an honest party runs.
//!
//! [`corrupt_claim`] takes an honest claim and makes one checkpoint of it
//! false, in one of the ways a claim can be: another output, an unapproved
//! program, an input from nowhere, a held value in the wrong place, a stage
//! left out, an input list nobody can read, a record read from another check,
//! or a verdict the check did not reach. The claim it writes is ready to
//! post.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use blockchain_rules::availability::{check_holds, RequiredPosting};
use blockchain_rules::checks::{is_address, ClaimSubmission, CLAIM_SUBMISSION_JSON};
use procedure_definition::{
    checkpoint_hashes, checkpoints_root, read_checkpoint_hashes, read_checkpoint_list, read_json,
    write_checkpoint_hashes, write_json, CHECKPOINTS_TXT, CHECKPOINT_LIST_JSON,
};
use sha2::{Digest, Sha256};

use blockchain_host::claim::{corrupt_hash, select_checkpoint_index, CorruptCheckpointSelection};
use blockchain_host::posted::{fresh_dir, parent, stage_dir_name, INPUT_MANIFEST_JSON};
use blockchain_host::posting::PreparedPosting;

/// The file `corrupt_claim` writes beside the lying claim: which checkpoint
/// it changed, in the form `test corrupt-checkpoints --checkpoints` writes.
pub const CORRUPTION_JSON: &str = "checkpoints.corruption.json";

/// What a lying claim says falsely of the checkpoint it lies about.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CorruptFault {
    /// Another output than the stage's: a lie about the stage's execution,
    /// which a replay of the stage shows.
    #[default]
    Output,
    /// A program outside the approved set.
    Program,
    /// An input that is not from where the procedure says it comes: not
    /// what its producer made, not a pinned commitment, or not a value the
    /// claim posted, by the kind of input. The named input, or the first the
    /// checkpoint names a producer for.
    Input(Option<String>),
    /// An input the claim is allowed to name, in a place the pipeline does not
    /// give it: the value an earlier stage of the same program is given for
    /// that input, such as another layer's weights, another range's marks or
    /// another stage's output. Every such value is one a challenger holds,
    /// so no comparison of the claim's values voids it, and the checkpoint
    /// states the output of a run that was given the right value. Raster's
    /// checks hold the stage to the one value the pipeline gives it, and
    /// their proof voids the claim. The named input, or the first that an
    /// earlier stage of the program is given another value for.
    Arrangement(Option<String>),
    /// The list of stages: the checkpoint is left out, so the claim has one
    /// stage fewer than the pipeline. Raster's checks state it as a fault of
    /// the layout, and their proof voids the claim.
    Stages,
    /// The input list: the checkpoint commits to its stage's list cut short,
    /// which is no list. Raster's proofs begin from reading a stage's list, so
    /// none can be made of this stage, and a contract voids the claim by its
    /// own rule.
    Unreadable,
    /// The check a record is read from: a part of the output claimed as the
    /// whole. The claim's records name this checkpoint, an earlier stage of
    /// the check its last stage reads, and the claim states the output text
    /// as far as that stage had it. Such a stage's own record is never valid,
    /// and a contract takes no claim whose record is not, so the record in
    /// this checkpoint's output is stated valid, as in [`Self::Verdict`]. The
    /// last stage's output is that of a run on this output, and its input
    /// list still names the last check's, as the pipeline wires it. The last
    /// stage is too short to replay, so a contract holds the position by its
    /// own rule. The claim is wrong in two more ways that follow from the
    /// forged record: this checkpoint's output is false, and the next check
    /// stage did not load it.
    ReadCheck,
    /// The verdict: the check's record states that every claimed token is
    /// the greedy selection and that the record is valid, where the check
    /// run on the claim's own inputs does not, and the last stage is run on
    /// that record. It is the lie of a claimer whose claimed output is not
    /// the model's: every other stage is run as it is, so the claim arrives
    /// with a valid record, and a replay of the check shows it.
    Verdict,
}

#[derive(Debug, Clone)]
pub struct CorruptClaimOptions {
    /// The honest claim's `claim_submission.json`, in its directory.
    pub submission_path: PathBuf,
    pub selection: CorruptCheckpointSelection,
    pub fault: CorruptFault,
    /// The address the lying claim is attributed to. With none, the honest
    /// claim's.
    pub claimer: Option<String>,
    pub out_dir: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorruptedClaim {
    pub submission_path: PathBuf,
    pub hashes_path: PathBuf,
    pub manifest_path: PathBuf,
    pub checkpoint_index: usize,
    pub stage: String,
    pub original_hash: String,
    pub corrupted_hash: String,
}

/// The claim a lying claimer submits in place of an honest one: the same run
/// and the same results, with one checkpoint false. By default it states
/// another output. It can instead name a program outside the approved set,
/// or commit to an input list in which one input is not its producer's
/// output; neither is a lie a replay shows, and a contract takes the claim
/// all the same unless the checkpoint is one its records are read from.
///
/// Checkpoint hashes are posted with the checkpoints they name, so a changed
/// hash alone is no claim: the lie is a checkpoint that states something
/// false, and the hashes and their root follow from it. The directory
/// written is ready for `claim post`: the submission, the hashes, the
/// checkpoints, and the honest claim's blobs with the lying hashes and
/// checkpoints in place of the honest ones.
pub fn corrupt_claim(options: CorruptClaimOptions) -> Result<CorruptedClaim> {
    let honest: ClaimSubmission = read_json(&options.submission_path)?;
    let dir = parent(&options.submission_path)?;
    let honest_hashes_path = dir.join(CHECKPOINTS_TXT);
    let honest_hashes = read_checkpoint_hashes(&honest_hashes_path)?;
    let mut list = read_checkpoint_list(&dir.join(CHECKPOINT_LIST_JSON))?;
    ensure!(
        honest_hashes.len() == list.checkpoints.len(),
        "{} lists {} checkpoints, and {CHECKPOINT_LIST_JSON} holds {}",
        honest_hashes_path.display(),
        honest_hashes.len(),
        list.checkpoints.len()
    );
    let index = select_checkpoint_index(&options.selection, &honest_hashes, Some(&list))?;
    let stage = list.checkpoints[index].stage.clone();
    // Input lists the lying claim posts beside the honest ones, each with
    // its stage, and the input the lie is about.
    let mut lying_manifests: Vec<(String, Vec<u8>)> = Vec::new();
    let mut lied_input = None;
    // Outputs the lying claim's records are read from, in place of the
    // honest ones at those checkpoints.
    let mut forged_outputs: Vec<(usize, procedure_pipeline::artifact_io::EncodedArtifact)> =
        Vec::new();
    let list_bytes = |checkpoint: &procedure_definition::Checkpoint,
                      position: usize|
     -> Result<Vec<u8>> {
        let path = dir
            .join(stage_dir_name(&checkpoint.stage)?)
            .join(INPUT_MANIFEST_JSON);
        let list = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        ensure!(
            hex::encode(Sha256::digest(&list)) == checkpoint.input_commitment,
            "{} is not the input list checkpoint {position} commits to",
            path.display()
        );
        Ok(list)
    };
    let read_list = |checkpoint: &procedure_definition::Checkpoint,
                     position: usize|
     -> Result<BTreeMap<String, BTreeMap<String, String>>> {
        serde_json::from_slice(&list_bytes(checkpoint, position)?).with_context(|| {
            format!(
                "failed to parse the input list of checkpoint {position} (`{}`)",
                checkpoint.stage
            )
        })
    };
    // The outputs of the last checkpoint and of a check, stated as a
    // checkpoint's own.
    let stated = |checkpoint: &mut procedure_definition::Checkpoint,
                  output: &procedure_pipeline::artifact_io::EncodedArtifact| {
        checkpoint.output_commitment = output.structural_commitment.clone();
        checkpoint.output_sha256 = hex::encode(Sha256::digest(&output.data));
    };
    // The position of a checkpoint the lie leaves out.
    let mut left_out = None;
    match &options.fault {
        CorruptFault::Output => {
            list.checkpoints[index].output_sha256 =
                corrupt_hash(&list.checkpoints[index].output_sha256);
        }
        CorruptFault::Program => {
            list.checkpoints[index].program_commitment =
                corrupt_hash(&list.checkpoints[index].program_commitment);
        }
        CorruptFault::Input(named) => {
            let checkpoint = &mut list.checkpoints[index];
            let input = match named {
                Some(input) => input.clone(),
                None => checkpoint
                    .input_sources
                    .keys()
                    .next()
                    .cloned()
                    .with_context(|| {
                        format!(
                        "checkpoint {index} (`{stage}`) names no producer for any input: pick a \
                         later stage, or name the input"
                    )
                    })?,
            };
            let manifest_path = dir.join(stage_dir_name(&stage)?).join(INPUT_MANIFEST_JSON);
            let honest_manifest = fs::read(&manifest_path)
                .with_context(|| format!("failed to read {}", manifest_path.display()))?;
            ensure!(
                hex::encode(Sha256::digest(&honest_manifest)) == checkpoint.input_commitment,
                "{} is not the input list checkpoint {index} commits to",
                manifest_path.display()
            );
            let mut entries: BTreeMap<String, BTreeMap<String, String>> =
                serde_json::from_slice(&honest_manifest)
                    .with_context(|| format!("failed to parse {}", manifest_path.display()))?;
            let loaded = entries
                .get_mut(&input)
                .and_then(|entry| entry.get_mut("commitment"))
                .with_context(|| format!("stage `{stage}` has no input `{input}`"))?;
            *loaded = corrupt_hash(loaded);
            let lying = serde_json::to_vec_pretty(&entries)?;
            checkpoint.input_commitment = hex::encode(Sha256::digest(&lying));
            lying_manifests.push((stage.clone(), lying));
            lied_input = Some(input);
        }
        CorruptFault::Arrangement(named) => {
            let mut entries = read_list(&list.checkpoints[index], index)?;
            let program = &list.checkpoints[index].program_commitment;
            // The nearest earlier stage of the same program that is given
            // another value for an input.
            let mut found = None;
            'donors: for donor in (0..index).rev() {
                if &list.checkpoints[donor].program_commitment != program {
                    continue;
                }
                let given = read_list(&list.checkpoints[donor], donor)?;
                for (input, entry) in &entries {
                    if named.as_ref().is_some_and(|named| named != input) {
                        continue;
                    }
                    let other = given.get(input).and_then(|entry| entry.get("commitment"));
                    if other.is_some() && other != entry.get("commitment") {
                        found = Some((donor, input.clone(), other.cloned().expect("checked")));
                        break 'donors;
                    }
                }
            }
            let (donor, input, value) = found.with_context(|| {
                format!(
                    "no earlier stage of the program of checkpoint {index} (`{stage}`) is given \
                     another value for {}: pick a later stage, or another input",
                    named
                        .as_ref()
                        .map_or(String::from("any input"), |input| format!("`{input}`"))
                )
            })?;
            *entries
                .get_mut(&input)
                .and_then(|entry| entry.get_mut("commitment"))
                .expect("found above") = value;
            // The pointer goes with the value: the stage the donor took it
            // from, or none for a value no stage made.
            let pointer = list.checkpoints[donor].input_sources.get(&input).copied();
            let checkpoint = &mut list.checkpoints[index];
            match pointer {
                Some(producer) => checkpoint.input_sources.insert(input.clone(), producer),
                None => checkpoint.input_sources.remove(&input),
            };
            let lying = serde_json::to_vec_pretty(&entries)?;
            checkpoint.input_commitment = hex::encode(Sha256::digest(&lying));
            lying_manifests.push((stage.clone(), lying));
            lied_input = Some(input);
        }
        CorruptFault::Stages => {
            let last = list.checkpoints.len() - 1;
            ensure!(
                index != last
                    && list.checkpoints[last]
                        .input_sources
                        .values()
                        .all(|producer| *producer as usize != index),
                "checkpoint {index} (`{stage}`) is one the claim's records are read from: leave \
                 out another"
            );
            list.checkpoints.remove(index);
            // The pointers follow the stages they name.
            for checkpoint in &mut list.checkpoints {
                checkpoint
                    .input_sources
                    .retain(|_, producer| *producer as usize != index);
                for producer in checkpoint.input_sources.values_mut() {
                    if *producer as usize > index {
                        *producer -= 1;
                    }
                }
            }
            left_out = Some(index);
        }
        CorruptFault::Unreadable => {
            let mut lying = list_bytes(&list.checkpoints[index], index)?;
            lying.truncate(lying.len() / 2);
            ensure!(
                serde_json::from_slice::<serde_json::Value>(&lying).is_err(),
                "half the input list of checkpoint {index} (`{stage}`) still reads as one"
            );
            list.checkpoints[index].input_commitment = hex::encode(Sha256::digest(&lying));
            lying_manifests.push((stage.clone(), lying));
        }
        CorruptFault::ReadCheck => {
            let last = list.checkpoints.len() - 1;
            let program = &list.checkpoints[index].program_commitment;
            let input = list.checkpoints[last]
                .input_sources
                .iter()
                .find(|(_, read)| {
                    let read = **read as usize;
                    read != index && &list.checkpoints[read].program_commitment == program
                })
                .map(|(input, _)| input.clone())
                .with_context(|| {
                    format!(
                        "checkpoint {index} (`{stage}`) is no other stage of a check the claim's \
                         last stage reads: pick an earlier stage of that check"
                    )
                })?;
            let result_stage = list.checkpoints[last].stage.clone();
            let run = check_and_result(
                &dir.join(stage_dir_name(&stage)?),
                &dir.join(stage_dir_name(&result_stage)?),
            )?;
            stated(&mut list.checkpoints[index], &run.check);
            stated(&mut list.checkpoints[last], &run.result);
            // The last stage's input list stays: it names the check the
            // pipeline gives it. Only the records' pointer moves.
            list.checkpoints[last]
                .input_sources
                .insert(input.clone(), index as u32);
            forged_outputs.push((index, run.check));
            forged_outputs.push((last, run.result));
            lied_input = Some(input);
        }
        CorruptFault::Verdict => {
            let last = list.checkpoints.len() - 1;
            let reads: Vec<String> = list.checkpoints[last]
                .input_sources
                .iter()
                .filter(|(_, producer)| **producer as usize == index)
                .map(|(input, _)| input.clone())
                .collect();
            ensure!(
                index != last && !reads.is_empty(),
                "checkpoint {index} (`{stage}`) is not a check the claim's last stage reads: \
                 pick the last check"
            );
            ensure!(
                list.checkpoints[..last].iter().all(|checkpoint| checkpoint
                    .input_sources
                    .values()
                    .all(|producer| *producer as usize != index)),
                "a stage before the last reads the output of checkpoint {index} (`{stage}`), \
                 and only the last stage is run again here"
            );
            let result_stage = list.checkpoints[last].stage.clone();
            let forged = check_and_result(
                &dir.join(stage_dir_name(&stage)?),
                &dir.join(stage_dir_name(&result_stage)?),
            )?;
            let mut entries = read_list(&list.checkpoints[last], last)?;
            for input in &reads {
                *entries
                    .get_mut(input)
                    .and_then(|entry| entry.get_mut("commitment"))
                    .with_context(|| format!("stage `{result_stage}` has no input `{input}`"))? =
                    forged.check.structural_commitment.clone();
            }
            let lying = serde_json::to_vec_pretty(&entries)?;
            stated(&mut list.checkpoints[index], &forged.check);
            stated(&mut list.checkpoints[last], &forged.result);
            list.checkpoints[last].input_commitment = hex::encode(Sha256::digest(&lying));
            lying_manifests.push((result_stage, lying));
            forged_outputs.push((index, forged.check));
            forged_outputs.push((last, forged.result));
        }
    }
    let hashes = checkpoint_hashes(&list)?;

    let claimer = options.claimer.unwrap_or_else(|| honest.claimer.clone());
    ensure!(
        is_address(&claimer),
        "`{claimer}` is not an address: give `0x` and 40 lowercase hex digits"
    );
    let mut claim = honest;
    claim.claimer = claimer.clone();
    claim.checkpoint_count = hashes.len() as u32;
    claim.checkpoints_root = checkpoints_root(&hashes)?;
    // A liar states the result stage's outputs as its own list has them, so
    // that the claim is wrong in the one way it was made wrong.
    if let Some(last) = list.checkpoints.last() {
        claim.raster.result_payload = last.output_sha256.clone();
        claim.raster.result_structural = last.output_commitment.clone();
    }
    // With a stage left out, every later stage is one place earlier.
    if left_out.is_some_and(|left_out| claim.raster.result_stage as usize > left_out) {
        claim.raster.result_stage -= 1;
    }
    claim.availability.clear();

    fresh_dir(&options.out_dir)?;
    let hashes_path = options.out_dir.join(CHECKPOINTS_TXT);
    write_checkpoint_hashes(&hashes_path, &hashes)?;
    let list_path = options.out_dir.join(CHECKPOINT_LIST_JSON);
    write_json(&list_path, &list)?;
    for (stage, manifest) in &lying_manifests {
        let stage_dir = options.out_dir.join(stage_dir_name(stage)?);
        fs::create_dir_all(&stage_dir)
            .with_context(|| format!("failed to create {}", stage_dir.display()))?;
        fs::write(stage_dir.join(INPUT_MANIFEST_JSON), manifest)?;
    }
    // The directory holds every stage's input list, as a claim's own does:
    // the lying ones above, and the rest as the claim the lie is made from
    // has them. A claim's defender reads them there.
    for checkpoint in &list.checkpoints {
        let stage = stage_dir_name(&checkpoint.stage)?;
        let from = dir.join(stage).join(INPUT_MANIFEST_JSON);
        let to = options.out_dir.join(stage).join(INPUT_MANIFEST_JSON);
        if to.exists() || !from.exists() {
            continue;
        }
        fs::create_dir_all(options.out_dir.join(stage))
            .with_context(|| format!("failed to create the directory of `{stage}`"))?;
        fs::copy(&from, &to).with_context(|| format!("failed to copy {}", from.display()))?;
    }
    let mut posting = PreparedPosting::read(dir)?;
    for given in &mut posting.outputs {
        if left_out.is_some_and(|left_out| given.checkpoint as usize > left_out) {
            given.checkpoint -= 1;
        }
    }
    // An output the lie is told with is given to the proof, in place of the
    // honest one at its position when there is one, and the submission states
    // what it holds.
    for (position, output) in &forged_outputs {
        let payload = hex::encode(&output.data);
        let index = hex::encode(&output.index);
        match posting
            .outputs
            .iter_mut()
            .find(|given| given.checkpoint as usize == *position)
        {
            Some(given) => {
                given.payload = payload;
                given.index = index;
            }
            None => posting
                .outputs
                .push(blockchain_rules::availability::WitnessedOutput {
                    checkpoint: *position as u32,
                    stated: list.checkpoints[*position].clone(),
                    payload,
                    index,
                }),
        }
    }
    // The liar posts the hashes of its own list, and gives its proof each
    // checkpoint as that list has it.
    let mut posting = posting.with_checkpoints(&claimer, &list)?;
    if let Some((_, result)) = forged_outputs.last() {
        let stated = blockchain_host::posting::stated_results(&result.data, &result.index)
            .context("the forged result is not a result record")?;
        ensure!(
            stated.inferences.len() == claim.inferences.len(),
            "the forged result states {} inferences, and the claim has {}",
            stated.inferences.len(),
            claim.inferences.len()
        );
        for (inference, stated) in claim.inferences.iter_mut().zip(stated.inferences) {
            inference.record = stated.record;
            inference.result = stated.result;
        }
        claim.consensus = stated.consensus;
    }
    // An earlier stage of a check has the output as far as it went, and its
    // record is of that much. A claim states the text its record is of.
    if options.fault == CorruptFault::ReadCheck {
        for inference in &mut claim.inferences {
            let text = inference.output_text.as_bytes();
            let cut = (0..=text.len())
                .find(|cut| {
                    hex::encode(Sha256::digest(&text[..*cut]))
                        == inference.record.output_text_sha256
                })
                .with_context(|| {
                    format!(
                        "the record in checkpoint {index} (`{stage}`) is of no part of the \
                         claim's output text"
                    )
                })?;
            inference.output_text = String::from_utf8(text[..cut].to_vec())
                .context("the part of the output text the record is of is not text")?;
        }
    }
    // The proof of a claim's checkpoints reads its records out of the last
    // stage's output and the checks', each held to its checkpoint's hash. A
    // lie about one of those has no output behind it, so no proof states it
    // and no contract takes the claim.
    let contents = posting.contents().with_context(|| {
        format!(
            "checkpoint {index} (`{stage}`) is one the claim's records are read from: a claim \
             that states another output for it is refused when it arrives, so there is nothing \
             to challenge"
        )
    })?;
    check_holds(&contents, &RequiredPosting::of(&claim)).map_err(|rejection| {
        anyhow::anyhow!("the lying claim's data is not its own: {rejection}")
    })?;
    posting.write(&options.out_dir)?;
    let submission_path = options.out_dir.join(CLAIM_SUBMISSION_JSON);
    write_json(&submission_path, &claim)?;

    let manifest_path = options.out_dir.join(CORRUPTION_JSON);
    write_json(
        &manifest_path,
        &serde_json::json!({
            "version": 1,
            "source_hashes_path": honest_hashes_path,
            "corrupted_hashes_path": hashes_path,
            "checkpoint_index": index,
            "checkpoint_number": index + 1,
            "stage": stage,
            "fault": match &options.fault {
                CorruptFault::Output => "output",
                CorruptFault::Program => "program",
                CorruptFault::Input(_) => "input",
                CorruptFault::Arrangement(_) => "arrangement",
                CorruptFault::Stages => "stages",
                CorruptFault::Unreadable => "unreadable",
                CorruptFault::ReadCheck => "read-check",
                CorruptFault::Verdict => "verdict",
            },
            "input": lied_input,
            "original_hash": honest_hashes[index],
            "corrupted_hash": hashes[index],
        }),
    )?;
    Ok(CorruptedClaim {
        submission_path,
        hashes_path,
        manifest_path,
        checkpoint_index: index,
        stage,
        original_hash: honest_hashes[index].clone(),
        corrupted_hash: hashes[index].clone(),
    })
}

/// The outputs of a claimer who states a valid verdict a check did not
/// reach: the check's own output with nothing claimed differing and the
/// record valid, and the last stage's output on that.
struct CheckAndResult {
    check: procedure_pipeline::artifact_io::EncodedArtifact,
    result: procedure_pipeline::artifact_io::EncodedArtifact,
}

/// Run the check in `check_dir` on its own inputs and state its verdict as
/// valid, then run the result stage in `result_dir` on that record, whichever
/// check its input list names. Both directories are the claimer's own, with
/// the files each stage was given.
fn check_and_result(check_dir: &Path, result_dir: &Path) -> Result<CheckAndResult> {
    use procedure_pipeline::artifact_io::encode_output;
    use procedure_pipeline::segments::{claim_result, result, sequence_check, StageKind};

    ensure!(
        StageKind::from_stage_dir(result_dir)? == StageKind::Result(result::Stage::ClaimResult),
        "{} is not the result stage of a procedure kind of one inference: a forged verdict is \
         built for that procedure kind only",
        result_dir.display()
    );
    let files = |dir: &Path| (dir.join("input.json"), dir.join(INPUT_MANIFEST_JSON));
    let cached = procedure_pipeline::cache::CachedInputs::new();
    let (input, list) = files(check_dir);
    let mut edge = sequence_check::run_native(&sequence_check::load_inputs_from_paths(
        &input, &list, &cached,
    )?)?;
    ensure!(
        !edge.claim.valid,
        "the check in {} states a valid record as it is, so there is no verdict to forge: \
         corrupt a claim whose claimed output is not the model's, or an earlier stage of a check",
        check_dir.display()
    );
    edge.claim_mismatches = 0;
    edge.first_claim_mismatch_position = 0;
    edge.claim.valid = true;
    let check = encode_output(&edge)?;

    let (input, list) = files(result_dir);
    let mut inputs = claim_result::load_inputs_from_paths_with_cache(&input, &list, &cached, None)?;
    // The two stages declare the edge field for field: one encoding.
    inputs.check = postcard::from_bytes(&postcard::to_allocvec(&edge)?)
        .context("the check's output is not the result stage's input")?;
    let result = encode_output(&claim_result::run_native(&inputs)?)?;
    Ok(CheckAndResult { check, result })
}

#[derive(Debug, Clone)]
pub struct LyingChallengeOptions {
    /// The challenged claim's `claim_submission.json`, in the directory the
    /// claim was built in.
    pub submission_path: PathBuf,
    /// The stage the challenge is of.
    pub stage: String,
    /// A lying claim's directory, as [`corrupt_claim`] wrote it from the
    /// challenged claim: its checkpoint of the stage, with the input list
    /// that commits to, is the one the challenge gives. With none, the
    /// challenge gives the claim's own checkpoint under another label.
    pub from_claim: Option<PathBuf>,
    /// A trace commitment of a run of the stage (`commit.bin`).
    pub commitment_path: PathBuf,
    /// The address the challenge is attributed to.
    pub challenger: String,
    pub da_dir: Option<PathBuf>,
    /// Where the challenge submission is written.
    pub out_path: PathBuf,
}

/// The challenge a lying challenger submits of an honest claim, with its
/// trace body posted: one a contract admits and the claim's defender
/// dismisses.
///
/// With a lying claim to take a checkpoint from, the challenge gives a
/// checkpoint that is linked wrongly, or runs another program, as that claim
/// lies, and states another output than the stage's, as a run so linked
/// would give: Raster's proof of the linking dismisses the challenge. With
/// none, it gives the claim's own checkpoint under another label, which
/// hashes to something else and is wrong in nothing: the claim's checkpoint,
/// shown, dismisses it.
///
/// The trace is of a run of the stage, in the shape a contract takes. It is
/// not held to the checkpoint here, and neither dismissal reads it.
pub fn lying_challenge(options: LyingChallengeOptions) -> Result<PathBuf> {
    ensure!(
        is_address(&options.challenger),
        "`{}` is not an address: give `0x` and 40 lowercase hex digits",
        options.challenger
    );
    let claim: ClaimSubmission = read_json(&options.submission_path)?;
    let claim_dir = parent(&options.submission_path)?;
    let list = read_checkpoint_list(&claim_dir.join(CHECKPOINT_LIST_JSON))?;
    let index = list
        .checkpoints
        .iter()
        .position(|checkpoint| checkpoint.stage == options.stage)
        .with_context(|| format!("the claim has no stage `{}`", options.stage))?;
    let input_list = |dir: &Path, stage: &str| -> Result<Vec<u8>> {
        let path = dir.join(stage_dir_name(stage)?).join(INPUT_MANIFEST_JSON);
        fs::read(&path).with_context(|| format!("failed to read {}", path.display()))
    };
    let (checkpoint, input_manifest) = match &options.from_claim {
        Some(lying_dir) => {
            let lying = read_checkpoint_list(&lying_dir.join(CHECKPOINT_LIST_JSON))?;
            let checkpoint = lying
                .checkpoints
                .get(index)
                .filter(|checkpoint| checkpoint.stage == options.stage)
                .with_context(|| {
                    format!(
                        "{} has no `{}` at checkpoint {index}",
                        lying_dir.display(),
                        options.stage
                    )
                })?
                .clone();
            let input_manifest = input_list(lying_dir, &checkpoint.stage)?;
            // A lying claim states the honest output for the stage, which a
            // showing answers. A challenger that linked the stage wrongly
            // has the output of that run, which is another.
            let mut checkpoint = checkpoint;
            checkpoint.output_sha256 = corrupt_hash(&checkpoint.output_sha256);
            checkpoint.output_commitment = corrupt_hash(&checkpoint.output_commitment);
            (checkpoint, input_manifest)
        }
        None => {
            let mut checkpoint = list.checkpoints[index].clone();
            let input_manifest = input_list(claim_dir, &checkpoint.stage)?;
            checkpoint.stage.push_str("_relabelled");
            (checkpoint, input_manifest)
        }
    };
    let layer = blockchain_host::posting::open_layer(options.da_dir.as_deref())?;
    let submission = blockchain_host::claim_check::challenge_submission(
        &claim.checkpoints_root,
        index as u32,
        &checkpoint,
        &input_manifest,
        &options.commitment_path,
        &options.challenger,
        layer.as_ref(),
    )?;
    write_json(&options.out_path, &submission)?;
    Ok(options.out_path)
}

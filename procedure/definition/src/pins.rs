//! What a procedure pins: the programs of a procedure kind, the structure
//! Raster pins its pipeline as, the inputs an import gives it, the models, the
//! parameters a run must have been made under, and what it requires of the
//! run's source and result. Read from a pipeline template and the stage
//! projects' locks.
//!
//! A contract is configured with these before any claim arrives, which is
//! where the names `ContractPins` and `contract_pins.json` come from. Nothing
//! here needs a blockchain.

use std::path::{Path, PathBuf};

use ::common_identity::context::parse_id;
use anyhow::{Context, Result};
use raster_core::pipeline_structure::tree;
use serde::{Deserialize, Serialize};

use crate::checkpoint::locked_program_commitment;
use crate::pipeline_manifest::PipelineManifest;
use crate::procedure_kind::ProcedureKind;
use inference_manifest::native_run::{model_id_of, ModelCommitment, ModelManifest};

/// Written beside a model import's `manifest.json`.
pub const CONTRACT_PINS_JSON: &str = "contract_pins.json";

pub const CONTRACT_PINS_VERSION: u32 = 9;

/// What a contract pins before any claim arrives: the procedure kind it accepts
/// claims of, that procedure kind's stage programs, and the model of each inference
/// the procedure kind makes, in order.
///
/// A model import writes the pins of the `single` procedure kind over that model.
/// `iwebs claim pins` writes those of any procedure kind over the models a specification
/// names.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ContractPins {
    pub version: u32,
    pub procedure_kind: ProcedureKind,
    pub programs: ProgramPins,
    pub models: Vec<ModelPins>,
}

/// What is true of the stage programs whatever model they run: which
/// programs a claim may name.
///
/// The program ids are the ones locked in each stage's `Raster.lock` at
/// import time, so re-locking a stage means importing again.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProgramPins {
    /// The model family the stage programs belong to.
    pub family: String,
    /// The approved stage programs. A set: which stage runs where is the
    /// schedule's to enforce, inside the programs.
    pub stage_programs: Vec<StageProgram>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StageProgram {
    /// The stage project's directory name.
    pub stage: String,
    /// The program's identity from its `Raster.lock`, in lowercase hex.
    pub program_commitment: String,
}

/// One run input an import gives, as Raster's claim header states a run
/// input: how many values it has, and Raster's root over their commitments.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PinnedInput {
    pub name: String,
    /// One for a plain input, and one per layer for a family.
    pub len: u32,
    /// Raster's root over the values' commitments, in order, in lowercase
    /// hex.
    pub root: String,
}

/// What is true of one model: its identity and the range size it is imported
/// with.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelPins {
    /// The model id, in lowercase hex.
    pub model_id: String,
    /// What the model id is a hash of: every committed model input by role.
    pub model_commitments: Vec<ModelCommitment>,
    pub range_size: u32,
}

/// The inference parameters a contract requires besides the model's own. They
/// are the contract's choice, so no import records them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequiredParameters {
    pub raw_prompt: bool,
    pub max_new_tokens: u32,
}

/// What a contract requires of where a claim's prompt came from and of how
/// its output was read. Its own choice, like [`RequiredParameters`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequiredOrigin {
    /// The source the prompt must be built from, or `None` for a prompt taken
    /// as given, when the claim must name no source.
    pub source: Option<RequiredSource>,
    /// The forms the output must be read by, in order. A contract holds them
    /// and not only their hash: the result step is a comparison per form, so
    /// a contract takes it on the submitted output itself and does not rest
    /// on the result stage, which is too short to be replayed in a dispute.
    pub forms: Vec<result_phase::Form>,
    /// The hash over the recipe a relay must build its prompt with: the text
    /// before and after the earlier output. `None` in a procedure that
    /// relays nothing, and one that accepts any recipe.
    pub relay_recipe_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RequiredSource {
    /// The key every attestation must be signed by.
    pub signer: String,
    /// The hash over the recipe the prompt must be built with: its base
    /// prompt, its documents' servers and paths, and its fields. `None`
    /// accepts any recipe. The claim's statement still names the recipe it
    /// used, through the source record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe_sha256: Option<String>,
}

impl ContractPins {
    /// The pins of an import: its model, and the procedure kind its pipeline template
    /// describes, with the program id each stage project has locked.
    pub fn from_import(manifest: &ModelManifest, segment: &str) -> Result<Self> {
        Self::of(ProcedureKind::verify_single(), &[(manifest, segment)])
    }

    /// The pins of a procedure kind over imported models: each model as its import
    /// identifies it, and the stage programs of the procedure kind's pipeline over the
    /// imports' segments, with the program id each stage project has locked now.
    pub fn of(procedure_kind: ProcedureKind, imports: &[(&ModelManifest, &str)]) -> Result<Self> {
        let segments: Vec<&str> = imports.iter().map(|(_, segment)| *segment).collect();
        let template = procedure_kind.pipeline_template(&segments)?;
        let mut families: Vec<&str> = Vec::new();
        for (manifest, _) in imports {
            if !families.contains(&manifest.family.as_str()) {
                families.push(&manifest.family);
            }
        }
        Ok(Self {
            version: CONTRACT_PINS_VERSION,
            procedure_kind,
            programs: ProgramPins::from_template(families.join("+"), &template)?,
            models: imports
                .iter()
                .map(|(manifest, _)| ModelPins::of(manifest))
                .collect(),
        })
    }

    /// Why these are not the pins of this procedure kind over these models, if they
    /// are not: another version, another procedure kind, or other models.
    pub fn mismatch(
        &self,
        procedure_kind: ProcedureKind,
        models: &[&ModelManifest],
    ) -> Option<String> {
        if self.version != CONTRACT_PINS_VERSION {
            return Some(format!(
                "they are version {}, and this build reads version {CONTRACT_PINS_VERSION}",
                self.version
            ));
        }
        if self.procedure_kind != procedure_kind {
            return Some(format!(
                "they are of the `{}` procedure kind, not `{procedure_kind}`",
                self.procedure_kind
            ));
        }
        let same = self.models.len() == models.len()
            && self.models.iter().zip(models).all(|(pinned, manifest)| {
                pinned.model_id == manifest.model_id && pinned.range_size == manifest.range_size
            });
        (!same).then(|| String::from("they pin other models, or the same in another order"))
    }
}

impl ModelPins {
    /// What a contract pins of an imported model.
    pub fn of(manifest: &ModelManifest) -> Self {
        Self {
            model_id: manifest.model_id.clone(),
            model_commitments: manifest.model_commitments.clone(),
            range_size: manifest.range_size,
        }
    }
}

impl ModelPins {
    /// The model id is the hash of the commitments it is pinned with.
    pub fn is_consistent(&self) -> bool {
        parse_id(&self.model_id).is_some() && model_id_of(&self.model_commitments) == self.model_id
    }
}

impl ProgramPins {
    /// The stage programs a pipeline template names, with the program id each
    /// stage project has locked. `family` names the model families whose
    /// programs these are.
    pub fn from_template(family: String, template: &str) -> Result<Self> {
        let stage_programs = pipeline_projects(template)?
            .into_iter()
            .map(|project| {
                Ok(StageProgram {
                    stage: project_name(&project)?,
                    program_commitment: locked_program_commitment(&project)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            family,
            stage_programs,
        })
    }

    /// Whether this program id is the approved program of this stage
    /// project.
    pub fn runs(&self, program_commitment: &str, stage: &str) -> bool {
        self.program(program_commitment)
            .is_some_and(|program| program.stage == stage)
    }

    /// The approved program with this id, in lowercase hex.
    pub fn program(&self, program_commitment: &str) -> Option<&StageProgram> {
        self.stage_programs
            .iter()
            .find(|approved| approved.program_commitment == program_commitment)
    }

    pub fn approves(&self, program_commitment: &str) -> bool {
        self.program(program_commitment).is_some()
    }
}

fn project_name(project: &Path) -> Result<String> {
    Ok(project
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("stage project {} has no name", project.display()))?
        .to_string())
}

/// Each stage project a pipeline template names, in the order the pins list
/// them: those of the stages outside any block, then those of the blocks'
/// stages, each where the template first names it.
pub fn pipeline_projects(template: &str) -> Result<Vec<PathBuf>> {
    let manifest = PipelineManifest::parse(template).context("the pipeline template")?;
    let mut projects: Vec<PathBuf> = Vec::new();
    for outside in [true, false] {
        for (block, stage) in manifest.stage_decls() {
            let project = PathBuf::from(&stage.project);
            if block.is_none() == outside && !projects.contains(&project) {
                projects.push(project);
            }
        }
    }
    Ok(projects)
}

/// Raster's root over a run input's values, as a claim's header states it:
/// the values' commitments in order, each 32 bytes of hex.
pub fn input_root(commitments: &[String]) -> Result<String> {
    let leaves = commitments
        .iter()
        .map(|commitment| {
            parse_id(commitment)
                .map(|value| tree::input_leaf(&value))
                .with_context(|| format!("`{commitment}` is no 32-byte commitment"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(hex::encode(tree::root(&leaves)))
}

/// How a procedure's pipeline is wired, from the pipeline its runs are made
/// of: the template of its kind over its models' segments, without the source
/// stage for a procedure that takes its prompt as given.
///
/// Raster's digest of the pipeline's structure: for each stage its program,
/// and for each input the one earlier stage or the one run input value it is.
/// It is the same for every run of the procedure, and Raster's checks hold a
/// claim's checkpoints to it. And the run inputs an import gives: the models'
/// data and the values a pipeline starts from, each as a claim's header
/// states it. Every other run input is a run's own, and a claim posts it.
pub fn pipeline_wiring(pipeline: &str) -> Result<(String, Vec<PinnedInput>)> {
    let manifest = PipelineManifest::parse(pipeline).context("the procedure's pipeline")?;
    Ok((
        hex::encode(manifest.structure_digest(Path::new(""))?),
        pinned_inputs(&manifest)?,
    ))
}

/// The run inputs a pipeline gives values for: what an import wrote once. In
/// name order, which is the order a claim's header lists its inputs in.
fn pinned_inputs(manifest: &PipelineManifest) -> Result<Vec<PinnedInput>> {
    manifest
        .values
        .iter()
        .map(|(name, values)| {
            let commitments: Vec<String> = values
                .iter()
                .map(|value| value.commitment.clone())
                .collect();
            Ok(PinnedInput {
                name: name.clone(),
                len: u32::try_from(commitments.len())
                    .with_context(|| format!("the input `{name}` has too many values"))?,
                root: input_root(&commitments)
                    .with_context(|| format!("the input `{name}` of the pipeline template"))?,
            })
        })
        .collect()
}

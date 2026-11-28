//! What a procedure pins: the programs of a procedure kind and where each of
//! their inputs comes from, the models, the parameters a run must have been
//! made under, and what it requires of the run's source and result. Read from
//! a pipeline template and the stage projects' locks.
//!
//! A contract is configured with these before any claim arrives, which is
//! where the names `ContractPins` and `contract_pins.json` come from. Nothing
//! here needs a blockchain.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use ::common_identity::context::parse_id;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::checkpoint::locked_program_commitment;
use crate::pipeline_manifest::{BindingDecl, PipelineManifest};
use crate::procedure_kind::ProcedureKind;
use inference_manifest::native_run::{model_id_of, ModelCommitment, ModelManifest};

/// Written beside a model import's `manifest.json`.
pub const CONTRACT_PINS_JSON: &str = "contract_pins.json";

pub const CONTRACT_PINS_VERSION: u32 = 8;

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
/// programs a claim may name, and which of their inputs must be the output of
/// an earlier stage.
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
pub struct StageProgram {
    /// The stage project's directory name.
    pub stage: String,
    /// The program's identity from its `Raster.lock`, in lowercase hex.
    pub program_commitment: String,
    /// The inputs this program takes from earlier stages. Every other input
    /// is model data or a run input, which the program checks itself.
    pub piped_inputs: Vec<PipedInput>,
    /// The inputs a run gives this program: the prompt, the claimed tokens,
    /// the run's configuration and schedule, the source and the forms. Each
    /// is made from the run's new information, the procedure and the
    /// model, so a challenger makes its own. One a challenger cannot make the
    /// same is a matter for a later step, in which the claimer posts it on
    /// request.
    #[serde(default)]
    pub run_inputs: Vec<String>,
    /// The inputs this program is given from fixed data: the model's, and
    /// whatever else an import writes once. The program checks what it loads
    /// against a pinned identity as it runs. A check inside a stage holds
    /// only for an input a challenger also has, so a checkpoint may name
    /// nothing for such an input but a commitment listed here.
    #[serde(default)]
    pub pinned_inputs: Vec<PinnedInput>,
}

/// One input a stage program is given from fixed data.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinnedInput {
    pub name: String,
    /// Every commitment the pipeline template binds the input to: one for an
    /// input every stage of the program takes the same way, and one per
    /// layer for an input that differs by layer.
    pub values: Vec<String>,
}

/// One input a stage program takes from an earlier stage.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PipedInput {
    pub name: String,
    /// The stage programs whose output this input may be, by `stage` name.
    /// It keeps an output of the wrong shape out of a stage, which the stage
    /// could not decode and so could not record a fault about.
    pub producers: Vec<String>,
    /// The commitments of the empty values this input may hold in place of an
    /// earlier output, where the pipeline starts. The stages accept them only
    /// there.
    pub empty_values: Vec<String>,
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
    /// stage project has locked and the inputs each takes from earlier
    /// stages. `family` names the model families whose programs these are.
    pub fn from_template(family: String, template: &str) -> Result<Self> {
        let mut run_inputs = pipeline_run_inputs(template)?;
        let mut pinned_inputs = pipeline_pinned_inputs(template)?;
        let stage_programs = pipeline_wiring(template)?
            .into_iter()
            .map(|(project, piped_inputs)| {
                // A piped input's fixed values are its empty values.
                let pinned_inputs = pinned_inputs
                    .remove(&project)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|(name, _)| !piped_inputs.iter().any(|input| input.name == *name))
                    .map(|(name, values)| PinnedInput {
                        name,
                        values: values.into_iter().collect(),
                    })
                    .collect();
                Ok(StageProgram {
                    stage: project_name(&project)?,
                    program_commitment: locked_program_commitment(&project)?,
                    piped_inputs,
                    run_inputs: run_inputs
                        .remove(&project)
                        .unwrap_or_default()
                        .into_iter()
                        .collect(),
                    pinned_inputs,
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

impl StageProgram {
    pub fn piped_input(&self, name: &str) -> Option<&PipedInput> {
        self.piped_inputs.iter().find(|input| input.name == name)
    }

    pub fn pinned_input(&self, name: &str) -> Option<&PinnedInput> {
        self.pinned_inputs.iter().find(|input| input.name == name)
    }
}

fn project_name(project: &Path) -> Result<String> {
    Ok(project
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("stage project {} has no name", project.display()))?
        .to_string())
}

/// A stage name with its indexes blanked, so `range_p3_l{l-1}` and
/// `range_p{j}_l{l}` name the same kind of stage. The label of the inference
/// a stage belongs to is kept as it is: two inferences of one pipeline may run
/// different programs for stages of one name.
fn stage_shape(name: &str) -> String {
    let (mut shape, name) = match crate::procedure_kind::labelled_name(name) {
        Some((inference, name)) => (crate::procedure_kind::inference_label(inference), name),
        None => (String::new(), name),
    };
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        let close = match c {
            '{' => Some('}'),
            '@' => Some('@'),
            _ => None,
        };
        if let Some(close) = close {
            for inner in chars.by_ref() {
                if inner == close {
                    break;
                }
            }
            shape.push('#');
        } else if c.is_ascii_digit() {
            while chars.peek().is_some_and(char::is_ascii_digit) {
                chars.next();
            }
            shape.push('#');
        } else {
            shape.push(c);
        }
    }
    shape
}

/// Each stage project a pipeline template names, with the inputs it takes from
/// earlier stages: for each, the projects that may produce it and the empty
/// values it holds where the pipeline starts. Projects are in the order the
/// template first names them.
///
/// An input is piped when any stage of the project binds it `from` another
/// stage. Where another stage of the same project binds it to a fixed
/// external instead, that external is the input's empty value.
pub fn pipeline_wiring(template: &str) -> Result<Vec<(PathBuf, Vec<PipedInput>)>> {
    let manifest = PipelineManifest::parse(template).context("the pipeline template")?;
    // Which project runs each kind of stage.
    let mut project_of_shape = BTreeMap::new();
    for (_, stage) in manifest.stage_decls() {
        project_of_shape.insert(stage_shape(&stage.name), PathBuf::from(&stage.project));
    }

    let mut producers: BTreeMap<(PathBuf, String), BTreeSet<String>> = BTreeMap::new();
    let mut fixed: BTreeMap<(PathBuf, String), BTreeSet<String>> = BTreeMap::new();
    for (_, stage) in manifest.stage_decls() {
        let project = PathBuf::from(&stage.project);
        for (param, binding) in &stage.inputs {
            let key = (project.clone(), param.clone());
            match binding {
                BindingDecl::From { from, first } => {
                    for producer in std::iter::once(from).chain(first) {
                        let producer_project = project_of_shape
                            .get(&stage_shape(producer))
                            .with_context(|| {
                                format!("the pipeline template binds `{param}` from `{producer}`, which is no stage of it")
                            })?;
                        producers
                            .entry(key.clone())
                            .or_default()
                            .insert(project_name(producer_project)?);
                    }
                }
                BindingDecl::Input { input, .. } => {
                    if let Some(values) = manifest.values.get(input) {
                        fixed
                            .entry(key)
                            .or_default()
                            .extend(values.iter().map(|value| value.commitment.clone()));
                    }
                }
            }
        }
    }

    // Projects in the order the pins have always listed them, which a
    // procedure's id is over: those of the stages outside any block, then
    // those of the blocks' stages.
    let mut projects: Vec<PathBuf> = Vec::new();
    for outside in [true, false] {
        for (block, stage) in manifest.stage_decls() {
            let project = PathBuf::from(&stage.project);
            if block.is_none() == outside && !projects.contains(&project) {
                projects.push(project);
            }
        }
    }
    Ok(projects
        .into_iter()
        .map(|project| {
            let piped_inputs = producers
                .iter()
                .filter(|((of, _), _)| *of == project)
                .map(|(key, producers)| PipedInput {
                    name: key.1.clone(),
                    producers: producers.iter().cloned().collect(),
                    empty_values: fixed
                        .get(key)
                        .map(|values| values.iter().cloned().collect())
                        .unwrap_or_default(),
                })
                .collect();
            (project, piped_inputs)
        })
        .collect())
}

/// The inputs a run gives each stage project a pipeline template names: those
/// bound to a run input the template gives no value. Everything else a stage
/// loads is an earlier output or what an import wrote once.
pub fn pipeline_run_inputs(template: &str) -> Result<BTreeMap<PathBuf, BTreeSet<String>>> {
    let manifest = PipelineManifest::parse(template).context("the pipeline template")?;
    let mut run_inputs: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    for (_, stage) in manifest.stage_decls() {
        for (param, binding) in &stage.inputs {
            let BindingDecl::Input { input, .. } = binding else {
                continue;
            };
            if !manifest.values.contains_key(input) {
                run_inputs
                    .entry(PathBuf::from(&stage.project))
                    .or_default()
                    .insert(param.clone());
            }
        }
    }
    Ok(run_inputs)
}

/// The inputs each stage project a pipeline template names is given from fixed
/// data, with every commitment the template gives each: a run input whose
/// values are in the template, one for a plain input and one per layer for a
/// family. These are the model's data and whatever else an import writes
/// once.
pub fn pipeline_pinned_inputs(
    template: &str,
) -> Result<BTreeMap<PathBuf, BTreeMap<String, BTreeSet<String>>>> {
    let manifest = PipelineManifest::parse(template).context("the pipeline template")?;
    let mut pinned: BTreeMap<PathBuf, BTreeMap<String, BTreeSet<String>>> = BTreeMap::new();
    for (_, stage) in manifest.stage_decls() {
        for (param, binding) in &stage.inputs {
            let BindingDecl::Input { input, .. } = binding else {
                continue;
            };
            if let Some(values) = manifest.values.get(input) {
                pinned
                    .entry(PathBuf::from(&stage.project))
                    .or_default()
                    .entry(param.clone())
                    .or_default()
                    .extend(values.iter().map(|value| value.commitment.clone()));
            }
        }
    }
    Ok(pinned)
}

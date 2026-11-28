//! A pipeline manifest and a run's inputs file, in Raster's grammar.
//!
//! The manifest declares each run input and how the stages are wired, and
//! holds no value: a run's values are in its inputs file. One manifest is
//! every run of a procedure, whatever its prompt's length, because a block's
//! count is an input's length and the last range is `{last(<input>)}`.
//!
//! The expansion is Raster's own (`raster_core::pipeline_structure::expand`),
//! so a stage list read here is the one `cargo raster pipeline run` runs. The
//! structure built here is held to the one `cargo raster pipeline lock` pins
//! by the parity gate.
//!
//! A model import's segment, and the template a procedure kind makes of
//! segments, are manifests that also hold `[input.<name>]` tables: the values
//! the import gives. A run's manifest holds none.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use raster_core::pipeline_structure::{
    expand, Binding, Count, Expected, Export, InnerFan, Len, PipelineInput, PipelineStructure,
    RepeatTemplate, StageTemplate, StructureItem, STRUCTURE_VERSION,
};
use serde::Deserialize;

use crate::checkpoint::locked_program_commitment;

/// A run's inputs file, beside its manifest: `Raster.toml` has
/// `Raster.inputs.toml`.
pub fn inputs_path(manifest_path: &Path) -> PathBuf {
    let stem = manifest_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    manifest_path.with_file_name(format!("{stem}.inputs.toml"))
}

/// What a claim fixes of its run's pipeline: one hash over the manifest and
/// the inputs file, each with its length before it.
pub fn run_pipeline_sha256(manifest: &[u8], inputs: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for bytes in [manifest, inputs] {
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    format!("{:x}", hasher.finalize())
}

/// [`run_pipeline_sha256`] of a manifest file and the inputs file beside it.
pub fn run_pipeline_files_sha256(manifest_path: &Path) -> Result<String> {
    let read = |path: &Path| {
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))
    };
    Ok(run_pipeline_sha256(
        &read(manifest_path)?,
        &read(&inputs_path(manifest_path))?,
    ))
}

/// One value of a run input: its files and its commitment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputValue {
    pub path: String,
    pub index_path: Option<String>,
    pub commitment: String,
}

/// Each run input's values, in index order. A plain input has one.
pub type InputValues = BTreeMap<String, Vec<InputValue>>;

/// A manifest as read.
#[derive(Debug, Clone)]
pub struct PipelineManifest {
    /// Every declared run input and how many values a run gives it.
    pub inputs: BTreeMap<String, Len>,
    items: Vec<Item>,
    /// The result stage's name, as a template.
    pub result: Option<String>,
    /// The values the document itself gives: an import's, in a segment or a
    /// template. A run's manifest gives none.
    pub values: InputValues,
}

/// A stage of a manifest with its blocks expanded: the stage as it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestStage {
    pub name: String,
    pub project: String,
    pub inputs: BTreeMap<String, ManifestInput>,
}

/// What an expanded stage's input is bound to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestInput {
    /// The output of the stage with this name.
    From(String),
    /// One value of a run input.
    Input { input: String, index: u32 },
}

/// A stage as the manifest writes it, in a block or out of one.
#[derive(Debug, Clone)]
pub struct StageDecl {
    pub name: String,
    pub project: String,
    pub inputs: BTreeMap<String, BindingDecl>,
    fan: Option<InnerFan>,
}

/// What a stage's parameter is bound to, as the manifest writes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingDecl {
    From {
        from: String,
        first: Option<String>,
    },
    Input {
        input: String,
        index: Option<String>,
    },
}

#[derive(Debug, Clone)]
enum Item {
    Stage(StageDecl),
    Repeat {
        name: String,
        index: String,
        start: u32,
        count: Count,
        stages: Vec<StageDecl>,
        exports: BTreeMap<String, Export>,
    },
}

#[derive(Deserialize)]
struct Document {
    pipeline: Table,
    #[serde(default)]
    input: BTreeMap<String, ValuesSpec>,
}

#[derive(Deserialize)]
struct Table {
    #[serde(default)]
    result: Option<String>,
    #[serde(default, rename = "input")]
    inputs: BTreeMap<String, InputDecl>,
    #[serde(default, rename = "stage")]
    stages: Vec<toml::Spanned<StageSpec>>,
    #[serde(default, rename = "repeat")]
    repeats: Vec<toml::Spanned<RepeatSpec>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputDecl {
    #[serde(default)]
    len: Option<u32>,
    #[serde(default)]
    max_len: Option<u32>,
}

#[derive(Deserialize)]
struct StageSpec {
    name: String,
    project: String,
    #[serde(default)]
    index: Option<String>,
    #[serde(default)]
    start: u32,
    #[serde(default)]
    count: Option<CountSpec>,
    #[serde(default)]
    inputs: BTreeMap<String, BindingSpec>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum BindingSpec {
    From {
        from: String,
        #[serde(default)]
        first: Option<String>,
    },
    Input {
        input: String,
        #[serde(default)]
        index: Option<String>,
    },
    /// Raster no longer reads it: refused, with what replaced it.
    External {
        #[allow(dead_code)]
        external: toml::Value,
    },
}

#[derive(Deserialize)]
struct RepeatSpec {
    name: String,
    index: String,
    #[serde(default)]
    start: u32,
    count: CountSpec,
    #[serde(default, rename = "stage")]
    stages: Vec<StageSpec>,
    #[serde(default)]
    exports: BTreeMap<String, ExportSpec>,
}

/// `count = 35` or `count = { len = "<input>" }`. A count a stage decides at
/// run time is Raster's too, and no pipeline here has one.
#[derive(Deserialize)]
#[serde(untagged)]
enum CountSpec {
    Literal(u32),
    Len { len: String },
}

impl CountSpec {
    fn count(&self) -> Count {
        match self {
            CountSpec::Literal(count) => Count::Literal(*count),
            CountSpec::Len { len } => Count::InputLen { input: len.clone() },
        }
    }
}

#[derive(Deserialize)]
struct ExportSpec {
    stage: String,
    entry: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputsDocument {
    #[serde(default)]
    input: BTreeMap<String, ValuesSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ValueSpec {
    path: String,
    #[serde(default)]
    index_path: Option<String>,
    commitment: String,
}

/// One input's values: a path template over an index, a list, or one file.
#[derive(Deserialize)]
#[serde(untagged)]
enum ValuesSpec {
    Template {
        index: String,
        path: String,
        #[serde(default)]
        index_path: Option<String>,
        len: u32,
        commitments: Vec<String>,
    },
    Values {
        values: Vec<ValueSpec>,
    },
    Single(ValueSpec),
}

impl PipelineManifest {
    pub fn parse(text: &str) -> Result<Self> {
        let document: Document = toml::from_str(text).context("failed to read the manifest")?;
        let table = document.pipeline;
        let mut inputs = BTreeMap::new();
        for (name, decl) in table.inputs {
            let len = match (decl.len, decl.max_len) {
                (None, None) => Len::Exact(1),
                (Some(len), None) => Len::Exact(len),
                (None, Some(len)) => Len::Max(len),
                (Some(_), Some(_)) => {
                    bail!("[pipeline.input.{name}] declares both `len` and `max_len`")
                }
            };
            inputs.insert(name, len);
        }
        let mut items: Vec<(usize, Item)> = Vec::new();
        for stage in table.stages {
            let at = stage.span().start;
            let stage = stage.into_inner();
            ensure!(
                stage.index.is_none() && stage.count.is_none(),
                "stage `{}` is in no block, so it has no index and no count",
                stage.name
            );
            items.push((at, Item::Stage(stage_decl(stage)?)));
        }
        for repeat in table.repeats {
            let at = repeat.span().start;
            let repeat = repeat.into_inner();
            let stages = repeat
                .stages
                .into_iter()
                .map(stage_decl)
                .collect::<Result<Vec<_>>>()
                .with_context(|| format!("block `{}`", repeat.name))?;
            items.push((
                at,
                Item::Repeat {
                    name: repeat.name,
                    index: repeat.index,
                    start: repeat.start,
                    count: repeat.count.count(),
                    stages,
                    exports: repeat
                        .exports
                        .into_iter()
                        .map(|(name, export)| {
                            (
                                name,
                                Export {
                                    stage: export.stage,
                                    entry: export.entry,
                                },
                            )
                        })
                        .collect(),
                },
            ));
        }
        // A manifest's stages and blocks run in the order it writes them.
        items.sort_by_key(|(at, _)| *at);
        let manifest = Self {
            inputs,
            items: items.into_iter().map(|(_, item)| item).collect(),
            result: table.result,
            values: resolve_values(document.input)?,
        };
        for name in manifest.values.keys() {
            ensure!(
                manifest.inputs.contains_key(name),
                "[input.{name}] gives values for a run input the manifest does not declare"
            );
        }
        Ok(manifest)
    }

    /// Every stage as the manifest writes it, with the block it is in.
    pub fn stage_decls(&self) -> impl Iterator<Item = (Option<&str>, &StageDecl)> {
        self.items.iter().flat_map(|item| match item {
            Item::Stage(stage) => vec![(None, stage)],
            Item::Repeat { name, stages, .. } => stages
                .iter()
                .map(|stage| (Some(name.as_str()), stage))
                .collect(),
        })
    }

    /// The stage projects the manifest names, each once, in the order it
    /// first names them.
    pub fn projects(&self) -> Vec<&str> {
        let mut projects: Vec<&str> = Vec::new();
        for (_, stage) in self.stage_decls() {
            if !projects.contains(&stage.project.as_str()) {
                projects.push(&stage.project);
            }
        }
        projects
    }

    /// The structure Raster pins: the manifest with each project's program in
    /// its place.
    pub fn structure(
        &self,
        program: &dyn Fn(&str) -> Result<[u8; 32]>,
    ) -> Result<PipelineStructure> {
        let template = |stage: &StageDecl| -> Result<StageTemplate> {
            Ok(StageTemplate {
                name: stage.name.clone(),
                program: program(&stage.project)
                    .with_context(|| format!("stage `{}`", stage.name))?,
                inner: stage.fan.clone(),
                inputs: stage
                    .inputs
                    .iter()
                    .map(|(param, binding)| {
                        let binding = match binding.clone() {
                            BindingDecl::From { from, first } => {
                                Binding::From { stage: from, first }
                            }
                            BindingDecl::Input { input, index } => Binding::Input { input, index },
                        };
                        (param.clone(), binding)
                    })
                    .collect(),
            })
        };
        let mut items = Vec::new();
        for item in &self.items {
            items.push(match item {
                Item::Stage(stage) => StructureItem::Stage(template(stage)?),
                Item::Repeat {
                    name,
                    index,
                    start,
                    count,
                    stages,
                    exports,
                } => StructureItem::Repeat(RepeatTemplate {
                    name: name.clone(),
                    index: index.clone(),
                    start: *start,
                    count: count.clone(),
                    stages: stages.iter().map(template).collect::<Result<_>>()?,
                    exports: exports.clone(),
                }),
            });
        }
        Ok(PipelineStructure {
            version: STRUCTURE_VERSION,
            inputs: self
                .inputs
                .iter()
                .map(|(name, len)| (name.clone(), PipelineInput { len: *len }))
                .collect(),
            items,
            result: self
                .result
                .clone()
                .context("the manifest names no result stage: `[pipeline] result`")?,
        })
    }

    /// The structure, with each project's program read from its
    /// `Raster.lock`. `base_dir` is the manifest's directory: a project's path
    /// is relative to it.
    pub fn locked_structure(&self, base_dir: &Path) -> Result<PipelineStructure> {
        self.structure(&|project| {
            let commitment = locked_program_commitment(&base_dir.join(project))?;
            common_identity::context::parse_id(&commitment)
                .with_context(|| format!("{project} locks no 32-byte program commitment"))
        })
    }

    /// The digest of [`Self::locked_structure`].
    pub fn structure_digest(&self, base_dir: &Path) -> Result<[u8; 32]> {
        Ok(self.locked_structure(base_dir)?.digest())
    }

    /// The stages the manifest runs on inputs of these lengths, in order.
    pub fn expand(&self, lens: &BTreeMap<String, u32>) -> Result<Vec<ManifestStage>> {
        // Raster's expansion places a program at each position. Which
        // program a project locks changes nothing of the layout, so each
        // project stands for itself here by its place in the manifest.
        let projects = self.projects();
        let structure = self.structure(&|project| {
            let at = projects
                .iter()
                .position(|known| *known == project)
                .expect("every stage's project is one of the manifest's");
            let mut id = [0_u8; 32];
            id[..8].copy_from_slice(&(at as u64).to_le_bytes());
            Ok(id)
        })?;
        let layout = expand(&structure, lens, &BTreeMap::new())
            .map_err(|error| anyhow::anyhow!("the manifest does not expand: {error}"))?;
        ensure!(
            layout.is_complete(),
            "the manifest leaves a count to a stage, which no pipeline here does"
        );
        let names: Vec<&str> = layout
            .stages
            .iter()
            .map(|stage| stage.name.as_str())
            .collect();
        Ok(layout
            .stages
            .iter()
            .map(|stage| {
                let at = u64::from_le_bytes(stage.program[..8].try_into().expect("eight bytes"));
                ManifestStage {
                    name: stage.name.clone(),
                    project: projects[at as usize].to_string(),
                    inputs: stage
                        .inputs
                        .iter()
                        .map(|(param, expected)| {
                            let input = match expected {
                                Expected::Output(producer) => {
                                    ManifestInput::From(names[*producer as usize].to_string())
                                }
                                Expected::Input { input, index } => ManifestInput::Input {
                                    input: input.clone(),
                                    index: *index,
                                },
                            };
                            (param.clone(), input)
                        })
                        .collect(),
                }
            })
            .collect())
    }
}

fn stage_decl(stage: StageSpec) -> Result<StageDecl> {
    let fan = match (stage.index, stage.count) {
        (None, None) => None,
        (Some(index), Some(count)) => Some(InnerFan {
            index,
            start: stage.start,
            count: count.count(),
        }),
        _ => bail!(
            "stage `{}` declares one of `index` and `count`: a fan needs both",
            stage.name
        ),
    };
    let mut inputs = BTreeMap::new();
    for (param, binding) in stage.inputs {
        let binding = match binding {
            BindingSpec::From { from, first } => BindingDecl::From { from, first },
            BindingSpec::Input { input, index } => BindingDecl::Input { input, index },
            BindingSpec::External { .. } => bail!(
                "stage `{}`: parameter `{param}` is bound to an inline `external`, which Raster \
                 no longer reads. Declare a run input and give its file in the inputs file",
                stage.name
            ),
        };
        inputs.insert(param, binding);
    }
    Ok(StageDecl {
        name: stage.name,
        project: stage.project,
        inputs,
        fan,
    })
}

fn resolve_values(specs: BTreeMap<String, ValuesSpec>) -> Result<InputValues> {
    let mut values = InputValues::new();
    for (name, spec) in specs {
        let of = |value: ValueSpec| InputValue {
            path: value.path,
            index_path: value.index_path,
            commitment: value.commitment,
        };
        let resolved = match spec {
            ValuesSpec::Single(value) => vec![of(value)],
            ValuesSpec::Values { values } => values.into_iter().map(of).collect(),
            ValuesSpec::Template {
                index,
                path,
                index_path,
                len,
                commitments,
            } => {
                let placeholder = format!("{{{index}}}");
                ensure!(
                    path.contains(&placeholder),
                    "[input.{name}]: path '{path}' does not mention '{placeholder}'"
                );
                ensure!(
                    commitments.len() == len as usize,
                    "[input.{name}]: {} commitment(s) for {len} value(s)",
                    commitments.len()
                );
                commitments
                    .into_iter()
                    .enumerate()
                    .map(|(at, commitment)| {
                        let at = at.to_string();
                        InputValue {
                            path: path.replace(&placeholder, &at),
                            index_path: index_path
                                .as_deref()
                                .map(|index_path| index_path.replace(&placeholder, &at)),
                            commitment,
                        }
                    })
                    .collect()
            }
        };
        values.insert(name, resolved);
    }
    Ok(values)
}

/// A run's inputs file, read.
pub fn parse_inputs(text: &str) -> Result<InputValues> {
    let document: InputsDocument =
        toml::from_str(text).context("failed to read the inputs file")?;
    resolve_values(document.input)
}

/// The inputs file of a manifest, read. Its paths are as written: a run
/// writes them absolute.
pub fn read_inputs(manifest_path: &Path) -> Result<InputValues> {
    let path = inputs_path(manifest_path);
    let text = std::fs::read_to_string(&path).with_context(|| {
        format!(
            "failed to read {}: a run's input values are in it",
            path.display()
        )
    })?;
    parse_inputs(&text).with_context(|| format!("{}", path.display()))
}

/// How many values each input has: what a manifest is expanded on.
pub fn lens(values: &InputValues) -> BTreeMap<String, u32> {
    values
        .iter()
        .map(|(name, values)| (name.clone(), values.len() as u32))
        .collect()
}

/// An inputs file of these values.
pub fn render_inputs(values: &InputValues) -> String {
    let value = |value: &InputValue| match &value.index_path {
        Some(index_path) => format!(
            "path = {:?}, index_path = {index_path:?}, commitment = {:?}",
            value.path, value.commitment
        ),
        None => format!(
            "path = {:?}, commitment = {:?}",
            value.path, value.commitment
        ),
    };
    let mut out = String::new();
    for (name, values) in values {
        out.push_str(&format!("[input.{name}]\n"));
        if let [only] = values.as_slice() {
            out.push_str(&value(only).replace(", ", "\n"));
            out.push('\n');
        } else {
            out.push_str("values = [\n");
            for one in values {
                out.push_str(&format!("  {{ {} }},\n", value(one)));
            }
            out.push_str("]\n");
        }
        out.push('\n');
    }
    out
}

/// A declaration of each of these run inputs, as a manifest writes them.
pub fn render_declarations(inputs: &BTreeMap<String, Len>) -> String {
    let mut out = String::new();
    for (name, len) in inputs {
        out.push_str(&format!("\n[pipeline.input.{name}]\n"));
        match len {
            Len::Exact(1) => {}
            Len::Exact(len) => out.push_str(&format!("len = {len}\n")),
            Len::Max(len) => out.push_str(&format!("max_len = {len}\n")),
        }
    }
    out
}

/// The manifest's text without its `[input.<name>]` tables: what Raster
/// reads. The values are the inputs file's.
pub fn without_values(text: &str) -> String {
    let mut out = String::new();
    let mut in_values = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_values = trimmed.starts_with("[input.");
        }
        if !in_values {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"[pipeline]
name = "test"
result = "check_c{last(claimed)}"

[pipeline.input.layer]
len = 2

[pipeline.input.text]
max_len = 8

[pipeline.input.claimed]
max_len = 8

[pipeline.input.empty]

[[pipeline.stage]]
name = "bind_p0"
project = "bind"
inputs.text = { input = "text", index = "0" }
inputs.previous = { input = "empty" }

[[pipeline.repeat]]
name = "prompt"
index = "j"
start = 1
count = { len = "text" }

  [[pipeline.repeat.stage]]
  name = "bind_p{j}"
  project = "bind"
  inputs.text = { input = "text", index = "{j}" }
  inputs.previous = { from = "bind_p{j-1}", first = "bind_p0" }

[[pipeline.repeat]]
name = "layers"
index = "l"
count = 2

  [[pipeline.repeat.stage]]
  name = "range_c{k}_l{l}"
  index = "k"
  count = { len = "claimed" }
  project = "range"
  inputs.prior = { from = "range_c{k-1}_l{l}", first = "bind_p{last(text)}" }
  inputs.layer = { input = "layer", index = "{l}" }

[[pipeline.stage]]
name = "check_c0"
project = "check"
inputs.rows = { from = "range_c0_l1" }

[input.layer]
index = "l"
path = "model/layer{l}.rastered"
len = 2
commitments = ["a0", "a1"]

[input.empty]
path = "model/empty.rastered"
index_path = "model/empty.rindex"
commitment = "e0"
"#;

    fn lens_of(text: u32, claimed: u32) -> BTreeMap<String, u32> {
        [
            ("layer", 2),
            ("text", text),
            ("claimed", claimed),
            ("empty", 1),
        ]
        .into_iter()
        .map(|(name, len)| (name.to_string(), len))
        .collect()
    }

    #[test]
    fn a_block_runs_once_for_each_value_of_its_input() {
        let manifest = PipelineManifest::parse(MANIFEST).unwrap();
        let stages = manifest.expand(&lens_of(3, 1)).unwrap();
        let names: Vec<&str> = stages.iter().map(|stage| stage.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "bind_p0",
                "bind_p1",
                "bind_p2",
                "range_c0_l0",
                "range_c0_l1",
                "check_c0"
            ]
        );
        assert_eq!(stages[2].project, "bind");
        assert_eq!(
            stages[2].inputs["text"],
            ManifestInput::Input {
                input: "text".to_string(),
                index: 2
            }
        );
        assert_eq!(
            stages[2].inputs["previous"],
            ManifestInput::From("bind_p1".to_string())
        );
        // The claimed side continues the last prompt range, whichever it is.
        assert_eq!(
            stages[3].inputs["prior"],
            ManifestInput::From("bind_p2".to_string())
        );
        let one = manifest.expand(&lens_of(1, 1)).unwrap();
        assert_eq!(
            one[1].inputs["prior"],
            ManifestInput::From("bind_p0".to_string())
        );
    }

    #[test]
    fn a_manifest_is_one_structure_whatever_a_run_gives_it() {
        let manifest = PipelineManifest::parse(MANIFEST).unwrap();
        let program = |project: &str| -> Result<[u8; 32]> { Ok([project.len() as u8; 32]) };
        let digest = manifest.structure(&program).unwrap().digest();
        assert_eq!(digest, manifest.structure(&program).unwrap().digest());
        // Another program at a stage is another structure.
        let other = |project: &str| -> Result<[u8; 32]> { Ok([project.len() as u8 + 1; 32]) };
        assert_ne!(digest, manifest.structure(&other).unwrap().digest());
    }

    #[test]
    fn an_inputs_file_is_read_as_it_was_written() {
        let manifest = PipelineManifest::parse(MANIFEST).unwrap();
        assert_eq!(manifest.values["layer"].len(), 2);
        assert_eq!(manifest.values["layer"][1].path, "model/layer1.rastered");
        assert_eq!(manifest.values["layer"][1].commitment, "a1");
        assert_eq!(
            manifest.values["empty"][0].index_path.as_deref(),
            Some("model/empty.rindex")
        );
        let written = render_inputs(&manifest.values);
        assert_eq!(parse_inputs(&written).unwrap(), manifest.values);
        assert_eq!(lens(&manifest.values)["layer"], 2);
    }

    #[test]
    fn the_text_raster_reads_holds_no_value() {
        let text = without_values(MANIFEST);
        assert!(!text.contains("[input."));
        assert!(text.contains("[pipeline.input.layer]"));
        assert!(PipelineManifest::parse(&text).unwrap().values.is_empty());
    }

    #[test]
    fn what_raster_no_longer_reads_is_refused() {
        let inline =
            "[pipeline]\nname = \"t\"\n[[pipeline.stage]]\nname = \"a\"\nproject = \"p\"\n\
                      inputs.x = { external = { path = \"x\", commitment = \"00\" } }\n";
        let refusal = format!("{:#}", PipelineManifest::parse(inline).unwrap_err());
        assert!(refusal.contains("inline `external`"), "{refusal}");
        let undeclared = "[pipeline]\nname = \"t\"\n[input.x]\npath = \"x\"\ncommitment = \"00\"\n";
        let refusal = format!("{:#}", PipelineManifest::parse(undeclared).unwrap_err());
        assert!(refusal.contains("does not declare"), "{refusal}");
        // A length the declaration does not admit.
        let manifest = PipelineManifest::parse(MANIFEST).unwrap();
        assert!(manifest.expand(&lens_of(9, 1)).is_err());
        assert!(manifest.expand(&lens_of(1, 0)).is_err());
    }
}

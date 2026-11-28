//! Preparing a pipeline run: from a specification and a case, or from what a
//! claim fixed or posted, to the files each stage loads and the pipeline the
//! stages are run from.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use inference_manifest::{file_sha256 as sha256_file, ModelManifest};
use procedure_definition::pipeline_manifest::{self, BindingDecl, InputValue, PipelineManifest};
use procedure_definition::run_inputs::PostedRun;
use procedure_definition::{
    read_json, write_json, Case, InferenceResult, PreparedRun, Specification, PREPARED_RUN_JSON,
};
use sha2::{Digest, Sha256};

/// A prepared pipeline run: the frozen record of what it runs on, and the
/// pipeline its stages are run from.
pub struct PreparedPipelineRun {
    pub prepared_run: PreparedRun,
    pub manifest_path: PathBuf,
    /// The ids written into the run's `claimed_ids` externals: the first
    /// inference's, which are all of them in a procedure kind of one. Kept for the
    /// claimer's own tooling only: the claim posts no copy of them, because its
    /// output is the pipeline's final record.
    pub claimed_token_ids: Vec<u32>,
}

/// A claim's source as a challenger is given it: the record, and the files
/// the source stage ran on.
pub type FrozenSource<'a> = (
    &'a crate::source::SourceRecord,
    &'a procedure_definition::PreparedSourceInputs,
);

/// What a claim fixed of its run, for a challenger to rebuild it under.
pub struct Frozen<'a> {
    pub source: Option<FrozenSource<'a>>,
    pub forms: &'a [crate::source::Form],
    pub ids: &'a [Vec<u32>],
    /// Each inference's prompt as the claim prepared it. Read for an
    /// inference a relay gives its prompt: its text is the claim's, as the
    /// run's own text is.
    pub prompts: &'a [procedure_definition::PreparedPrompt],
}

/// One inference of a run being prepared: its model, and the prompt as that
/// model's tokenizer prepares it.
struct RunModel {
    manifest_path: PathBuf,
    manifest: ModelManifest,
    template_path: PathBuf,
    /// The model's segment of a pipeline, as its import wrote it.
    segment: String,
    tokenizer: serde_json::Value,
    prompt: procedure_definition::PreparedPrompt,
    /// The inference's result as the native run found it, when its output
    /// was not given.
    discovered: Option<InferenceResult>,
}

/// The files written for one inference of a run.
struct WrittenInference {
    label: String,
    files: crate::run_inputs::InferenceRunFiles,
}

/// What a pipeline run is prepared from.
pub struct PipelineRun<'a> {
    /// Where the run's directory is made, under `target/iwebs/runs`.
    pub base_dir: &'a Path,
    pub specification_path: PathBuf,
    pub specification: &'a Specification,
    /// The file the case was read from, when it is one. A case's paths are
    /// relative to it.
    pub case_path: Option<PathBuf>,
    pub case: &'a Case,
    /// What a claim fixed of its run, for a challenger rebuilding it.
    pub frozen: Option<Frozen<'a>>,
    /// The inputs a claim posted, for a challenger of that claim: they are
    /// the run's inputs, in place of the ones this would prepare.
    pub given: Option<&'a PostedRun>,
    /// The output ids of the run's one inference, when they are given.
    pub given_ids: Option<&'a Vec<u32>>,
    /// Whether an output is held to the run's token budget here.
    pub check_claimed_length: bool,
    /// Finds the output of an inference whose ids no one gave: the native
    /// run, which this crate does not make. It is given which inference, and
    /// for one whose prompt holds an earlier inference's output, that
    /// inference's result.
    pub discover: &'a Discover<'a>,
}

/// See [`PipelineRun::discover`].
pub type Discover<'a> = dyn Fn(usize, Option<&InferenceResult>) -> Result<InferenceResult> + 'a;

/// `case` is the case, with the file it was read from when it is one.
/// `given` is the inputs a claim posted, for a challenger of that claim:
/// they are the run's inputs, in place of the ones this would prepare.
pub fn prepare_run(run: PipelineRun<'_>) -> Result<PreparedPipelineRun> {
    let PipelineRun {
        base_dir,
        specification_path,
        specification,
        case_path,
        case,
        frozen,
        given,
        given_ids,
        check_claimed_length,
        discover,
    } = run;
    use procedure_definition::run_inputs::{PostedInference, PostedSourceInputs};
    let specification_dir = specification_path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("specification has no parent directory"))?;
    // A case's paths are relative to its file. A case that is no file names
    // none.
    let case_dir = match &case_path {
        Some(path) => path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("case has no parent directory"))?,
        None => specification_dir,
    };
    let procedure_kind = specification.procedure_kind;
    // Ids given for the run are one inference's.
    anyhow::ensure!(
        given_ids.is_none() || procedure_kind.inferences() == 1,
        "output ids can be given for a procedure kind of one inference, and the `{procedure_kind}` procedure kind \
         makes {}",
        procedure_kind.inferences()
    );
    if let Some(frozen) = &frozen {
        anyhow::ensure!(
            frozen.ids.len() == procedure_kind.inferences(),
            "the claim holds the ids of {} inference(s), and the `{procedure_kind}` procedure kind makes {}",
            frozen.ids.len(),
            procedure_kind.inferences()
        );
    }

    // Each inference's model, and its prompt as its tokenizer prepares it:
    // the run's own text, or for an inference a relay gives its prompt, the
    // text built around the earlier inference's output. The forms are the
    // same in all.
    //
    // An output no one gave is found here, in order, because a later
    // inference's prompt may be made of it.
    let discovering = frozen.is_none() && given.is_none() && given_ids.is_none();
    let mut models: Vec<RunModel> = Vec::new();
    for (inference, manifest) in specification.model_manifests().into_iter().enumerate() {
        let manifest_path = absolute(specification_dir, manifest);
        let manifest = ModelManifest::load_verified(&manifest_path)?;
        let (template_path, segment) = manifest.verified_raster_template(&manifest_path)?;
        let model_manifest_dir = manifest_path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("model manifest has no parent directory"))?;
        let tokenizer_path = absolute(model_manifest_dir, &manifest.bundle.tokenizer_path);
        let tokenizer: serde_json::Value = read_json(&tokenizer_path)?;
        let relayed_from = procedure_kind.relayed_from(inference);
        // The output a relayed prompt is built around, when it is found here.
        let relayed = match relayed_from {
            Some(earlier) if discovering => Some(
                models[earlier]
                    .discovered
                    .clone()
                    .with_context(|| format!("inference {earlier} has no output yet"))?,
            ),
            _ => None,
        };
        let mut prompt = match (relayed_from, &frozen, given) {
            // The run's own prompt, or one built here around an output found
            // here.
            (None, ..) | (Some(_), None, None) => {
                anyhow::ensure!(
                    relayed_from.is_none() || discovering,
                    "inference {inference} of the `{procedure_kind}` procedure kind has its \
                     prompt from an earlier output, which given output ids do not hold"
                );
                crate::prepare_prompt(
                    &tokenizer,
                    specification,
                    case_dir,
                    case,
                    &manifest,
                    relayed.as_ref(),
                )?
            }
            // A claim's own text for the prompt a relay gave: what the claim
            // fixed, or what it posted. The relay stage states the record of
            // the text its own run gives, and the bind holds this text to it.
            (Some(_), Some(frozen), _) => {
                let claimed = frozen.prompts.get(inference).with_context(|| {
                    format!("the claim fixed no prompt for inference {inference}")
                })?;
                crate::rendered_prompt(
                    &tokenizer,
                    specification,
                    &manifest,
                    claimed.resolved_prompt.clone(),
                    claimed.source.clone(),
                    frozen.forms.to_vec(),
                )?
            }
            (Some(_), None, Some(given)) => {
                let posted = given.inferences.get(inference).with_context(|| {
                    format!("the claim posted no inputs for inference {inference}")
                })?;
                crate::rendered_prompt(
                    &tokenizer,
                    specification,
                    &manifest,
                    crate::run_inputs::text_of(posted),
                    None,
                    specification.forms(),
                )?
            }
        };
        let discovered = if discovering {
            Some(discover(inference, relayed.as_ref())?)
        } else {
            None
        };
        if let (Some(frozen), None) = (&frozen, relayed_from) {
            if let Some((record, _)) = frozen.source {
                prompt.source = Some(record.clone());
            }
            prompt.forms = frozen.forms.to_vec();
        }
        models.push(RunModel {
            manifest_path,
            manifest,
            template_path,
            segment,
            tokenizer,
            prompt,
            discovered,
        });
    }
    let first = models.first().context("the run names no model")?;

    let run_dir = base_dir
        .join("target")
        .join("iwebs")
        .join("runs")
        .join(run_id(
            &specification_path,
            &first.prompt.rendered_prompt,
            specification.max_new_tokens,
        ));
    let prompt_dir = run_dir.join("prompt");
    if let Some(given) = given {
        anyhow::ensure!(
            given.inferences.len() == procedure_kind.inferences(),
            "the claim posted the inputs of {} inference(s), and the `{procedure_kind}` procedure kind makes {}",
            given.inferences.len(),
            procedure_kind.inferences()
        );
    }
    // The source stage's inputs: the claim's own for a challenger, or written
    // from the run's source. A run without a source has no such stage. The
    // values are kept beside the files: they are what a claim posts. A
    // challenger given only the files of a claim built here posts nothing.
    let frozen_source = frozen.as_ref().and_then(|frozen| frozen.source);
    let source_values = match given {
        Some(given) => given.source.clone(),
        None => crate::source::load_source(specification, case_dir, case)?.map(|loaded| {
            PostedSourceInputs {
                signer: loaded.specification.signer.clone(),
                recipe: loaded.specification.recipe(),
                documents: loaded.documents(),
            }
        }),
    };
    let source_inputs = match (&source_values, frozen_source) {
        (Some(source), _) => Some(crate::run_inputs::write_source(source, &prompt_dir)?),
        (None, Some((_, inputs))) if given.is_none() => Some(inputs.clone()),
        _ => None,
    };
    let postable = given.is_some() || source_values.is_some() == source_inputs.is_some();
    // The imports wrote each model's segment of a pipeline. The procedure kind makes the
    // pipeline's template from them.
    let segments: Vec<&str> = models.iter().map(|model| model.segment.as_str()).collect();
    let template = procedure_kind.pipeline_template(&segments)?;
    let template_dir = first
        .template_path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("manifest template has no parent directory"))?;
    let form_values = match given {
        Some(given) => given.forms.clone(),
        None => result_phase::ResultForms {
            forms: first.prompt.forms.to_vec().into(),
        },
    };
    let forms = crate::write_run_input(
        procedure_definition::run_inputs::RunInput::Forms(&form_values),
        &prompt_dir,
        "result_forms",
    )?;
    // The relay stage's recipe, in a procedure kind that relays an output:
    // the claim's own for a challenger of what it posted, or the
    // specification's.
    let relay_values = match given {
        Some(given) => given.relay.clone(),
        None => specification
            .relay
            .as_ref()
            .map(procedure_definition::SpecificationRelay::recipe),
    };
    anyhow::ensure!(
        relay_values.is_some() == procedure_kind.relays(),
        "a run of the `{procedure_kind}` procedure kind {} a relay recipe, and this one {}",
        if procedure_kind.relays() {
            "has"
        } else {
            "has no"
        },
        if relay_values.is_some() {
            "has one"
        } else {
            "has none"
        }
    );
    let relay_recipe = relay_values
        .as_ref()
        .map(|recipe| {
            crate::write_run_input(
                procedure_definition::run_inputs::RunInput::RelayRecipe(recipe),
                &prompt_dir,
                RELAY_RECIPE,
            )
        })
        .transpose()?;
    let run_files: Vec<(&str, &crate::RunFile)> = relay_recipe
        .iter()
        .map(|file| (RELAY_RECIPE, file))
        .collect();

    let mut written = Vec::new();
    let mut values = Vec::new();
    let mut claimed_ids = Vec::new();
    for (inference, model) in models.iter().enumerate() {
        let label = procedure_kind.label(inference);
        // A procedure kind of one inference keeps its run files where they have
        // always been. Each inference of several has a directory of its own.
        let dir = if label.is_empty() {
            prompt_dir.clone()
        } else {
            prompt_dir.join(label.trim_end_matches('_'))
        };
        if let Some(given) = given {
            // The claim's own values: nothing is prepared.
            let posted = given.inferences[inference].clone();
            claimed_ids.push(posted.claimed.concat());
            written.push(WrittenInference {
                files: crate::run_inputs::write_inference(&posted, &dir)?,
                label,
            });
            values.push(posted);
            continue;
        }
        let ids = match (&frozen, given_ids) {
            (Some(frozen), _) => frozen.ids[inference].clone(),
            (None, Some(ids)) => ids.clone(),
            // Discovery is the only autoregression left: the claim posts what
            // native decode produced and the pipeline checks it.
            (None, None) => model
                .discovered
                .as_ref()
                .with_context(|| format!("inference {inference} has no output"))?
                .generated_token_ids
                .clone(),
        };
        if check_claimed_length {
            inference_prompt::validate_claimed_length(
                &ids,
                specification.max_new_tokens,
                &model.prompt.eos_token_ids,
            )?;
        }
        let range_size = model.manifest.range_size;
        let bound = inference_prompt::bound_ranges(
            &model.prompt.resolved_prompt,
            specification.raw_prompt,
            range_size as usize,
            &inference_prompt::prompt_tokenizer(&model.tokenizer)?,
        )?;
        // A claim's ids are cut as `claimed_ranges` cuts them, which also
        // refuses a claim of no ids.
        inference_prompt::claimed_ranges(&ids, range_size as usize)?;
        let claimed: Vec<Vec<u32>> = ids
            .chunks(range_size as usize)
            .map(<[u32]>::to_vec)
            .collect();
        // The values a stage is given, which are what the claim posts. Each
        // file is written from its value, so the two cannot differ.
        let posted = PostedInference {
            config: inference_tokenizer::RunConfig {
                model_id: model.manifest.model_id.clone(),
                raw_prompt: specification.raw_prompt,
                max_new_tokens: specification.max_new_tokens,
                range_size,
            },
            schedule: inference_tokenizer::RunSchedule {
                prompt_ranges: u32::try_from(bound.ranges.len())
                    .context("prompt range count exceeds u32")?,
                claimed_ranges: u32::try_from(claimed.len())
                    .context("claimed range count exceeds u32")?,
            },
            text_digest: crate::run_inputs::recast(&bound.text_digest)?,
            text: bound
                .ranges
                .iter()
                .map(|range| crate::run_inputs::recast(&range.text))
                .collect::<Result<_>>()?,
            marks: bound
                .ranges
                .iter()
                .map(|range| range.marks.clone())
                .collect(),
            claimed,
        };
        written.push(WrittenInference {
            files: crate::run_inputs::write_inference(&posted, &dir)?,
            label,
        });
        values.push(posted);
        claimed_ids.push(ids);
    }
    let inferences: Vec<InferenceFiles<'_>> = written
        .iter()
        .map(|written| InferenceFiles {
            label: &written.label,
            text: &written.files.text,
            config: &written.files.config,
            schedule: &written.files.schedule,
            text_digest: &written.files.text_digest,
            marks: &written.files.marks,
            claimed: &written.files.claimed,
        })
        .collect();
    let run_manifest = render_pipeline(
        &template,
        template_dir,
        &inferences,
        source_inputs.as_ref(),
        &forms,
        &run_files,
    )?;
    let manifest_path = run_dir.join("Raster.toml");
    fs::create_dir_all(&run_dir)
        .with_context(|| format!("failed to create {}", run_dir.display()))?;
    run_manifest.write(&manifest_path)?;
    let run_manifest_sha256 = run_manifest.sha256();
    let prepared_run = PreparedRun {
        version: procedure_definition::PREPARED_RUN_VERSION,
        procedure_kind,
        specification_path,
        case_path,
        inferences: models
            .into_iter()
            .map(|model| {
                Ok(procedure_definition::PreparedInference {
                    model_manifest_sha256: sha256_file(&model.manifest_path)?,
                    model_manifest_path: model.manifest_path,
                    model_id: model.manifest.model_id,
                    prompt: model.prompt,
                })
            })
            .collect::<Result<Vec<_>>>()?,
        raw_prompt: specification.raw_prompt,
        max_new_tokens: specification.max_new_tokens,
        run_manifest_path: Some(manifest_path.clone()),
        run_manifest_sha256: Some(run_manifest_sha256),
        source_inputs,
    };
    write_json(&run_dir.join(PREPARED_RUN_JSON), &prepared_run)?;
    // The run's inputs as values, for the claim to post.
    if postable {
        crate::run_inputs::save(
            &PostedRun {
                source: source_values,
                forms: form_values,
                inferences: values,
                relay: relay_values,
            },
            &run_dir,
        )?;
    }

    Ok(PreparedPipelineRun {
        prepared_run,
        manifest_path,
        claimed_token_ids: claimed_ids.into_iter().next().unwrap_or_default(),
    })
}

/// The name the relay stage's recipe goes by among a run's files.
const RELAY_RECIPE: &str = "relay_recipe";

/// The pipeline of a run whose text is taken as given: the template without its
/// source stage, each inference's first bind given the constant its later
/// binds are, and no declaration of what only the source stage was given.
pub fn without_source_stage(template: &str) -> Result<String> {
    let lines: Vec<&str> = template.lines().collect();
    let takes_record = |line: &str| line.trim() == "inputs.source = { from = \"source\" }";
    let mut out = Vec::new();
    let (mut dropped, mut rebound) = (0, 0);
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        let is_source_stage = line.trim() == "[[pipeline.stage]]"
            && lines
                .get(index + 1)
                .is_some_and(|next| next.trim() == "name = \"source\"");
        if is_source_stage {
            index += 1;
            while lines
                .get(index)
                .is_some_and(|next| !next.trim_start().starts_with('['))
            {
                index += 1;
            }
            dropped += 1;
            continue;
        }
        if takes_record(line) {
            // The constant is the one the same inference's later binds are
            // given: theirs is the next bind stage in the template.
            let constant = lines[index..]
                .iter()
                .map(|line| line.trim_start())
                .find(|line| line.starts_with("inputs.source = { input"))
                .context("pipeline template gives no later bind a constant source")?;
            out.push(constant.to_string());
            rebound += 1;
        } else {
            out.push(line.to_string());
        }
        index += 1;
    }
    anyhow::ensure!(
        dropped == 1 && rebound >= 1,
        "incompatible pipeline template: expected one source stage and a first bind that takes its record; found {dropped} and {rebound}"
    );
    out.push(String::new());
    let plain = out.join("\n");

    // A run gives every declared input a value, so what only the source
    // stage was given is declared no longer.
    let bound = |text: &str| -> Result<BTreeSet<String>> {
        Ok(PipelineManifest::parse(text)?
            .stage_decls()
            .flat_map(|(_, stage)| stage.inputs.values())
            .filter_map(|binding| match binding {
                BindingDecl::Input { input, .. } => Some(input.clone()),
                BindingDecl::From { .. } => None,
            })
            .collect())
    };
    let still_bound = bound(&plain)?;
    let unbound: BTreeSet<String> = bound(template)?.difference(&still_bound).cloned().collect();
    let mut kept = String::new();
    let mut dropping = false;
    for line in plain.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            dropping = trimmed
                .strip_prefix("[pipeline.input.")
                .or_else(|| trimmed.strip_prefix("[input."))
                .and_then(|name| name.strip_suffix(']'))
                .is_some_and(|name| unbound.contains(name));
        }
        if !dropping {
            kept.push_str(line);
            kept.push('\n');
        }
    }
    Ok(kept)
}

/// The run files of one inference, and the label its names carry in the
/// template: empty in a pipeline of one inference.
pub struct InferenceFiles<'a> {
    pub label: &'a str,
    /// One slice of the text per prompt range.
    pub text: &'a [crate::RunFile],
    pub config: &'a crate::RunFile,
    pub schedule: &'a crate::RunFile,
    pub text_digest: &'a crate::RunFile,
    /// One set of token marks per prompt range.
    pub marks: &'a [crate::RunFile],
    /// One set of claimed ids per claimed range.
    pub claimed: &'a [crate::RunFile],
}

/// A run's pipeline: the manifest, which is every run's of the procedure, and
/// the inputs file, which is this run's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPipeline {
    /// `Raster.toml`.
    pub manifest: String,
    /// `Raster.inputs.toml`.
    pub inputs: String,
}

impl RenderedPipeline {
    /// Writes both files, the inputs file beside the manifest.
    pub fn write(&self, manifest_path: &Path) -> Result<()> {
        let inputs_path = pipeline_manifest::inputs_path(manifest_path);
        for (path, text) in [
            (manifest_path, &self.manifest),
            (&inputs_path, &self.inputs),
        ] {
            fs::write(path, text).with_context(|| format!("failed to write {}", path.display()))?;
        }
        Ok(())
    }

    /// What a claim fixes of its pipeline: one hash over both files.
    pub fn sha256(&self) -> String {
        pipeline_manifest::run_pipeline_sha256(self.manifest.as_bytes(), self.inputs.as_bytes())
    }
}

/// The pipeline of a run of one inference. See [`render_pipeline`].
#[allow(clippy::too_many_arguments)]
pub fn render_ranged_manifest(
    template: &str,
    template_dir: &Path,
    text: &[crate::RunFile],
    config: &crate::RunFile,
    schedule: &crate::RunFile,
    text_digest: &crate::RunFile,
    source: Option<&procedure_definition::PreparedSourceInputs>,
    forms: &crate::RunFile,
    prompt: &[crate::RunFile],
    claimed: &[crate::RunFile],
) -> Result<RenderedPipeline> {
    render_pipeline(
        template,
        template_dir,
        &[InferenceFiles {
            label: "",
            text,
            config,
            schedule,
            text_digest,
            marks: prompt,
            claimed,
        }],
        source,
        forms,
        &[],
    )
}

/// A pipeline template's pipeline for one run.
///
/// The manifest is the template's, with no value in it: its counts are the
/// lengths of the run's inputs and its last ranges are read from them, so
/// nothing of it is the run's. A run without a source gets a pipeline
/// without the source stage.
///
/// The inputs file gives every declared run input its values: the ones the
/// imports wrote, and the run's. For each inference those are the
/// configuration, the stage schedule and the text digest, and each range's
/// text, marks or claimed ids. For the run they are the source stage's
/// inputs and the result stage's forms. `run_files` are the run's other
/// files, each by the name the template declares it by. Every declared input
/// is given once, and nothing is given that is not declared.
pub fn render_pipeline(
    template: &str,
    template_dir: &Path,
    inferences: &[InferenceFiles<'_>],
    source: Option<&procedure_definition::PreparedSourceInputs>,
    forms: &crate::RunFile,
    run_files: &[(&str, &crate::RunFile)],
) -> Result<RenderedPipeline> {
    anyhow::ensure!(!inferences.is_empty(), "a run needs at least one inference");
    for files in inferences {
        anyhow::ensure!(
            !files.marks.is_empty() && !files.claimed.is_empty(),
            "a run needs at least one prompt range and one claimed range"
        );
        anyhow::ensure!(
            files.text.len() == files.marks.len(),
            "a run needs one slice of text for each prompt range"
        );
    }
    let template = inference_manifest::resolve_raster_manifest_paths(template, template_dir)?;
    let template = match source {
        Some(_) => template,
        None => without_source_stage(&template)?,
    };
    let manifest = PipelineManifest::parse(&template).context("incompatible pipeline template")?;

    let value_of = |path: &Path, index_path: &Path, commitment: &str| InputValue {
        path: path.to_string_lossy().into_owned(),
        index_path: Some(index_path.to_string_lossy().into_owned()),
        commitment: commitment.to_string(),
    };
    let value = |file: &crate::RunFile| value_of(&file.path, &file.index_path, &file.commitment);
    let mut run_values: Vec<(String, Vec<InputValue>)> = Vec::new();
    for files in inferences {
        let label = files.label;
        for (name, of) in [
            ("prompt_text", files.text),
            ("prompt_marks", files.marks),
            ("claimed_ids", files.claimed),
        ] {
            run_values.push((format!("{label}{name}"), of.iter().map(value).collect()));
        }
        for (name, file) in [
            ("config", files.config),
            ("schedule", files.schedule),
            ("text_digest", files.text_digest),
        ] {
            run_values.push((format!("{label}{name}"), vec![value(file)]));
        }
    }
    if let Some(source) = source {
        for (name, file) in [
            ("source_signer", &source.signer),
            ("source_recipe", &source.recipe),
            ("source_documents", &source.documents),
        ] {
            run_values.push((
                name.to_string(),
                vec![value_of(&file.path, &file.index_path, &file.commitment)],
            ));
        }
    }
    run_values.push(("result_forms".to_string(), vec![value(forms)]));
    for (name, file) in run_files {
        run_values.push((name.to_string(), vec![value(file)]));
    }

    let mut values = manifest.values.clone();
    for (name, given) in run_values {
        anyhow::ensure!(
            manifest.inputs.contains_key(&name),
            "incompatible pipeline template: this run wrote `{name}`, which the template declares \
             no run input for"
        );
        anyhow::ensure!(
            values.insert(name.clone(), given).is_none(),
            "incompatible pipeline template: `{name}` is given a value twice"
        );
    }
    for name in manifest.inputs.keys() {
        anyhow::ensure!(
            values.contains_key(name),
            "incompatible pipeline template: it declares the run input `{name}`, which this run \
             did not write"
        );
    }
    // The run's inputs are ones the manifest runs on.
    manifest
        .expand(&pipeline_manifest::lens(&values))
        .context("the run's inputs do not fit its pipeline")?;
    Ok(RenderedPipeline {
        manifest: pipeline_manifest::without_values(&template),
        inputs: pipeline_manifest::render_inputs(&values),
    })
}

fn absolute(base: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

fn run_id(specification_path: &Path, rendered_prompt: &str, max_new_tokens: u32) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let digest = Sha256::digest(format!(
        "{}\0{}\0{}\0{}",
        specification_path.display(),
        rendered_prompt,
        max_new_tokens,
        nanos
    ));
    hex::encode(digest)[..16].to_string()
}

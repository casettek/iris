//! What a contract's pins are read from.

use super::*;

#[test]
fn pins_are_of_one_procedure_kind_over_its_models_in_order() {
    let manifest = |pins: &ModelPins| -> ModelManifest {
        serde_json::from_value(serde_json::json!({
            "version": inference_manifest::MODEL_MANIFEST_VERSION,
            "model_id": pins.model_id,
            "model_commitments": pins.model_commitments,
            "range_size": pins.range_size,
            "bundle": {
                "model_detwgt_path": "m", "model_detwgt_sha256": "",
                "config_path": "c", "config_sha256": "",
                "tokenizer_path": "t", "tokenizer_sha256": ""
            },
            "shape": {
                "hidden_size": 2, "num_hidden_layers": 0, "num_attention_heads": 1,
                "num_key_value_heads": 1, "head_dim": 2, "global_head_dim": 2,
                "vocab_size": 1, "hidden_size_per_layer_input": 1, "sliding_window": 0,
                "layer_types": [], "num_kv_shared_layers": 0, "norm_eps": 0,
                "rope_base_sliding": 0, "rope_base_full": 0,
                "full_partial_rotary_factor_q16": 0, "embedding_scale": 0,
                "ple_embedding_scale": 0, "ple_projection_scalar": 0,
                "ple_input_scale": 0, "final_logit_softcap": 0
            },
            "eos_token_ids": []
        }))
        .unwrap()
    };
    let single = pins();
    let first = manifest(&single.models[0]);
    assert_eq!(
        single.mismatch(ProcedureKind::verify_single(), &[&first]),
        None
    );
    // The file says which procedure kind it is of and which models, in order.
    let written = serde_json::to_value(&single).unwrap();
    assert_eq!(written["version"], 9);
    assert_eq!(written["procedure_kind"], "verify-single");
    assert_eq!(written["models"].as_array().unwrap().len(), 1);
    assert!(written["programs"]["stage_programs"].is_array());
    assert_eq!(
        serde_json::from_value::<ContractPins>(written.clone()).unwrap(),
        single
    );
    // A file of the version before, which named one `model`, is not read
    // as this one.
    let mut older = written.clone();
    let fields = older.as_object_mut().unwrap();
    let models = fields.remove("models").unwrap();
    fields.insert("model".into(), models[0].clone());
    assert!(serde_json::from_value::<ContractPins>(older).is_err());

    let (programs, models) = consensus_pins();
    let consensus = ContractPins {
        version: CONTRACT_PINS_VERSION,
        procedure_kind: ProcedureKind::named("verify-consensus").unwrap(),
        programs,
        models: models.to_vec(),
    };
    let second = manifest(&models[1]);
    assert_eq!(
        consensus.mismatch(
            ProcedureKind::named("verify-consensus").unwrap(),
            &[&first, &second]
        ),
        None
    );
    // Another procedure kind, the models the other way round, one model, or a
    // file of another version: not this contract's pins.
    for (procedure_kind, models) in [
        (ProcedureKind::verify_single(), vec![&first, &second]),
        (
            ProcedureKind::named("verify-consensus").unwrap(),
            vec![&second, &first],
        ),
        (
            ProcedureKind::named("verify-consensus").unwrap(),
            vec![&first],
        ),
        (
            ProcedureKind::named("verify-consensus").unwrap(),
            vec![&first, &first],
        ),
    ] {
        assert!(consensus.mismatch(procedure_kind, &models).is_some());
    }
    assert!(single
        .mismatch(ProcedureKind::named("verify-consensus").unwrap(), &[&first])
        .is_some());
    let mut other_range = manifest(&single.models[0]);
    other_range.range_size = 256;
    assert!(single
        .mismatch(ProcedureKind::verify_single(), &[&other_range])
        .is_some());
    let mut old = single.clone();
    old.version = 3;
    assert!(old
        .mismatch(ProcedureKind::verify_single(), &[&first])
        .is_some());
}

#[test]
fn the_programs_are_listed_in_the_templates_order() {
    let template = r#"
[pipeline]
name = "iwebs"

[pipeline.input.prompt_text]
max_len = 8

[pipeline.input.transformer_layer]
len = 2

[[pipeline.repeat]]
name = "layers"
index = "l"
count = 2

  [[pipeline.repeat.stage]]
name = "range_p0_l{l}"
project = "/repo/raster-stages/prefill-range"
inputs.activations = { from = "range_p0_l{l-1}", first = "prompt_bind_p0" }
inputs.layer = { input = "transformer_layer", index = "{l}" }

[[pipeline.stage]]
name = "prompt_bind_p0"
project = "/repo/raster-stages/prompt-bind"
inputs.text = { input = "prompt_text", index = "0" }

[[pipeline.stage]]
name = "check_c0"
project = "/repo/raster-stages/sequence-check"
inputs.activations = { from = "range_p0_l1" }
"#;
    // The stages outside any block first, then the blocks', each project
    // once: the order a procedure's id is over.
    assert_eq!(
        pipeline_projects(template).unwrap(),
        [
            "/repo/raster-stages/prompt-bind",
            "/repo/raster-stages/sequence-check",
            "/repo/raster-stages/prefill-range",
        ]
        .map(PathBuf::from)
    );
}

#[test]
fn a_pinned_inputs_root_is_the_one_rasters_header_states() {
    use raster_core::pipeline_structure::commitment::{PipelineClaim, StageCheckpoint};

    // Raster's own claim over the fixture's run inputs states each input's
    // length and root as the pins and a submission do.
    let hash = |text: &str| ::common_identity::context::parse_id(text).unwrap();
    let inputs = run_inputs()
        .into_iter()
        .map(|(name, values)| {
            (
                name.to_string(),
                values.iter().map(|value| hash(value)).collect(),
            )
        })
        .collect();
    let claim = PipelineClaim::new(
        STRUCTURE,
        inputs,
        Vec::new(),
        0,
        vec![StageCheckpoint {
            name: String::from("result"),
            program_commitment: RESULT.to_vec(),
            input_manifest_commitment: vec![1; 32],
            output_payload_commitment: vec![2; 32],
            output_structural_commitment: vec![3; 32],
        }],
    )
    .unwrap();
    let pinned = &registered()[0];
    let stated = &claim.header.inputs[&pinned.name];
    assert_eq!(
        (stated.len, hex::encode(stated.root)),
        (pinned.len, pinned.root.clone())
    );
    assert!(input_root(&[String::from("not a hash")]).is_err());

    // A checkpoint's hash is Raster's leaf for it.
    let checkpoint = &Claim::honest().list.checkpoints[2];
    assert_eq!(
        procedure_definition::checkpoint::checkpoint_hash(checkpoint).unwrap(),
        hex::encode(
            StageCheckpoint {
                name: checkpoint.stage.clone(),
                program_commitment: CHECK.to_vec(),
                input_manifest_commitment: hash(&checkpoint.input_commitment).to_vec(),
                output_payload_commitment: hash(&checkpoint.output_sha256).to_vec(),
                output_structural_commitment: hash(&checkpoint.output_commitment).to_vec(),
            }
            .leaf()
        )
    );
}

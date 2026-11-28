# Artifact Formats

The stable format types and filenames live in `procedure/definition` and `blockchain/rules`.

## Models, Specifications And Cases

`runtime/model-artifacts/<model-id>/manifest.json` records reusable model setup:

- `family`, the [model family](model-families.md) it is run as. A manifest without the field is `gemma-dense`, and one naming a family this build does not have is refused when it is loaded.
- The model's commitments by role and `model_id`, their hash.
- `range_size`, the largest range a run cuts its prompt or output into.
- Model, config, and tokenizer paths plus SHA-256 hashes.
- Model shape and fixed-point scaling parameters.
- EOS token ids.
- Optional provenance pointing back to the model's prompt-free segment of a pipeline, written during import. A [procedure kind](procedure-kinds.md) makes a pipeline template from it.

The same model-scoped directory owns the imported Raster externals under
`runtime/model-artifacts/<model-id>/raster/`. Stage program directories remain
under `raster-stages/*`. A pipeline manifest binds those programs to run
inputs by name and holds no file: the import's `Raster.toml` lists each of its
files and its commitment in `[input.<name>]` tables after its stages, and a
run's inputs file (`Raster.inputs.toml`) gives every input its file.

Run-specific inputs are not model artifacts. The original text, the configuration,
each range's cut and each claimed range are written under
`target/iwebs/runs/<run-id>/prompt/`. A pipeline template declares them as run
inputs and gives them no value: the run's inputs file does.

A run is described by two files. `specification.toml` defines the procedure:

- `procedure_kind`: optional, `verify-single` when absent. A procedure that finds its output names a kind that generates, such as `generate-single`. See [Procedure kinds](procedure-kinds.md)
- `raw_prompt`
- `max_new_tokens`
- One `[[model]]` table per model, in the order the procedure kind runs them, each with a `manifest`
- `[source]`: optional. The recipe a prompt is built by from signed documents, and the signer's key
- `[[form]]`: optional, only with a `[source]`. The texts the output is read by, each with its `code`
- `[relay]`: in a specification of a procedure kind that relays an output, and only there. The text `before` and `after` the earlier inference's output in the prompt of the next. See [the relay procedure kind](procedure-kinds.md#the-relay-procedure-kind)

```toml
procedure_kind = "verify-consensus"
raw_prompt = false
max_new_tokens = 4

[[model]]
manifest = "runtime/model-artifacts/gemma-4-E2B-q8/manifest.json"

[[model]]
manifest = "runtime/model-artifacts/ministral-3b-q8/manifest.json"

[source]
base = "Is mag 5 or more?\n"
tail = "\n"

[source.signer]
scheme = 1
key = "02989c0b76cb563971fdc9bef31ec06c3560f3249d6ee9e5d83c57625596e05f6f"

[[source.document]]
server = "example.org"
target = "/event/us1.json"

[[source.field]]
lead = "id: "
document = 0
path = ["id"]

[[source.field]]
lead = "\nlink: "
path = ["properties", "products", "losspager", 1, "contents", "comments.json", "url"]

[[form]]
text = "yes"
code = 1
```

A field's `document` is which of the source's documents its value is in, the
first when absent. In its `path` a quoted step is a key and a bare number an
index into an array. `[source.signer]` holds the two values of the
`signer.json` that `iwebs attest keygen` writes.

`case.toml` holds one case's own inputs. For a specification with no source,
exactly one of `prompt` or `prompt_file`:

```toml
prompt = "say ciao"
```

For one with a source, a `[[document]]` table per document, in the order the
source names them:

```toml
[[document]]
file = "event.bin"
attestation = "event.attestation.json"
```

A case of a procedure that verifies also states the output each model is held
to, one `[[output]]` table for each model in order, with the ids of its tokens.
A case of a procedure that generates states none:

```toml
[[output]]
ids = [4443, 106]
```

Paths in a specification are relative to the specification, and paths in a
case to the case. A key neither file knows is refused. Stage inputs are built
from the values the files hold and not from their bytes, so two files that
say the same thing give the same commitments.

A `[[model]]` table's `manifest` must name a version 4 manifest. Older manifests are refused with
an instruction to re-import.

`prepared_run.json` freezes the resolved prompt, rendered prompt, initial pieces, EOS ids, model manifest hash, the run manifest's path, one hash over the run's manifest and its inputs file, and the token count, for claim/challenge reproducibility.

## Checkpoints

A checkpoint list is an ordered list of per-stage records:

- Stage name.
- The stage program's id, as its project's `Raster.lock` holds it. The native runner records it in the stage directory as `program.json`; a stage whose project is not locked names none.
- SHA-256 of `input_manifest.json`.
- For each input taken from an earlier stage, that stage's position in the trace. The native runner records it in `program.json` too.
- Output structural commitment from `output_manifest.json`.
- SHA-256 of `output.bin`.

Every checkpointed stage directory must include:

- `input.json`
- `input_manifest.json`
- `output.bin`
- `output.rindex`
- `output_manifest.json`

## Claims

`claim build` writes:

- `checkpoint_list.json`
- `checkpoints.txt`
- `claim_bundle.json`
- `claim_submission.json`

The claim bundle records the first checkpoint input commitment, final checkpoint output commitment, checkpoint list path, and prepared-run metadata path.

The claim submission is what a claimer would post to a [contract](checks.md): the procedure kind, the input text hash, the source record of a run that has one, for each inference its output text, its last check's claim record (statement digest, output text hash, valid flag) and its result code, for a consensus the agreement, the claimer's address, and the root of the checkpoint list, which commits to every stage boundary. A model import's `contract_pins.json` is the other side: what a contract of the `verify-single` procedure kind over that model pins, as the procedure kind's name, a program entry (the stage programs and the inputs each takes from earlier stages) and a model entry. `iwebs claim pins` writes the same file for any procedure kind over the models a specification names.

## Challenges

`challenge build` writes these files for a divergent stage:

- `divergence.json`
- `replay_package.json`
- `challenge_trace.json`
- `challenge_bundle.json`

The challenge bundle indexes the source trace, recomputed trace, divergence record, replay package, Raster commit path, and challenge trace.

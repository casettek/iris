# Three-path parity

Run the local regression gate from the repository root:

```sh
just test-parity
# Equivalent:
cargo run --release --locked -p iwebs-cli -- test parity
```

Add `--skip-challenges` to leave out the [challenge scenario](#challenge-scenario), whose
authenticated replays take about an hour. The report records that it was skipped,
so such a run is not the full gate.

The gate runs one family's small model. `--bundle parity-mistral` runs it on the
`mistral-dense` bundle in place of `parity-gemma`: that family's layer program, and what
the shared programs do for a byte-level tokenizer. A model with no per-layer inputs has no
auxiliary stages, so the cases built on them are left out. `just test-full` runs both.

The command runs the pinned synthetic Gemma model through the complete Raster
pipeline (`--no-auth`), the checkpointed pipeline on native stages, and the native run's
generation. Each execution owns its intermediate outputs and runtime state.
All three fixed cases run every time. There are no numerical tolerances.

Independent exact-ID tokenizer references are in `tests/tokenizer/`, checked by
`procedure/pipeline/tests/tokenizer.rs`.

The sibling `../raster` checkout and its normal Rust/RISC Zero build prerequisites
must be available, as required by this workspace's path dependencies. The gate
builds that checkout's Raster CLI into `target/parity-tools`; it does not use the
installed `cargo-raster`. It builds inference stage binaries in release mode
under `target/parity-host` and runs `inference-numerics`'s independent arithmetic vectors.
These isolated host builds use RISC Zero's `RISC0_SKIP_BUILD=1` option to omit
unused proof guests and enable incremental compilation. Normal inference and
proving build settings are unaffected; the report records these build settings.

The first invocation includes compilation. A warmed invocation reuses compiled
binaries, but still imports the model bundle freshly and reruns every inference path.
Elapsed time is informational; there is no timing threshold or CI integration.

Before it builds anything the gate reads every stage program's control-flow
schema and stops if a tile reads a value the schema does not pin: a literal
argument, or a recur seed selected out of a larger value. See
[Raster stage checks](../protocol/development.md#raster-stage-checks).

## What must agree

The gate imports with `--range-size 6` (six tokens per range), so every case's
prompt and output split into several ranges, including ranges inside and past the
16-token sliding window. Preparation discovers each output with native decode, and
the pipeline then checks it.

- Raster/pipeline-native: every expected checkpoint's canonical output bytes and
  structural commitment, with recorded payload/index roots checked independently.
- The native run's own coverage: pinned input IDs, every complete fixed-point logit vector
  used for selection, argmax selection, selected-token history, active PLE, cache
  growth/eviction, and position advancement.
- The pipeline and native: the prompt ranges' token ids concatenate to the native run's
  tokenization; the last range's check, its edge and its output record, is
  byte-identical to the native run's final boundary; and an earlier range's check states a
  record that carries a fault, so it cannot stand as a claim's.
- Position by position, stitching each layer's ranges together: every
  `embed_*`, `aux_*_l*` and `range_*_l*` row at position `i` equals the native run's
  prefill row (`i < prompt_len`) or decode step `i - prompt_len`'s single row, and
  every range starts where the previous one ended. Every K/V entry a range publishes,
  inherited or its own, equals the native run's entry at the same position. The native run runs no
  pass for its last token, so the pipeline's row for it has no reference. Nothing is
  scored from that row, and it still matches between Raster and pipeline-native.
- `iwebs run` and the claim: the claim's case is [run with no blockchain](run.md), as
  anyone runs one. The procedure that finds the output runs first, writes its
  [record](run.md#the-record-of-a-run), and `iwebs record check` makes the generation again and
  finds the record's result. The output it found is stated in the case, and the claim's own
  procedure verifies it: that run leaves the checkpoints the claim's pipeline-native run left,
  at every stage. The consensus claim and the relay claim are held to the same. The
  verification writes its record too, and `iwebs record check` makes it again from the record
  alone: every checkpoint and the result are the record's.
- Layers 2 and 3 of every range borrow layers 0 and 1 of the same range.
- The last prompt context: no fault, complete, and holding the prompt's SHA-256, the
  model id and the prompt's token count.
- The final record: its context is the last prompt context's, its
  `output_text_sha256` is the SHA-256 of its own text, its faults and verdict are
  clean, and the native result artifact and the native run's result are exactly this record
  with what the `result` stage states: code 0 and the hash of no forms, beside the
  same claim record.
- The [contract checks](../protocol/checks.md): the native claim's submission
  passes the submission checks against the import's pins, every checkpoint names
  an approved program, every input a stage takes from an earlier stage is that
  stage's committed output, and the submitted record and result are the ones
  its proof read out of the last check's output and the last stage's. Every
  checkpoint of the native claim is also the boundary the
  Raster run committed: the same program id, input manifest commitment, producers
  and output commitments at every stage. The submission names its run's
  procedure and lists the blobs `claim build` posted to the gate's own
  stand-in data-availability layer (`stub-celestia` under the run directory).
- The [availability cases](../protocol/availability.md) on the same claim: it
  is accepted when judged by a registry holding its procedure, and refused
  at the procedure check when the registry does not hold it or the
  submission names another one, and at the availability check when nothing
  is posted, the blobs expire before the challenge period ends, or the
  submission names another address than its blobs; and at the records check
  when its proof states no records. A claim that posts its checkpoints and
  none of its run's inputs is not refused there: its checkpoints are at
  fault, which the challenge scenario shows.
- For each falsified claim whose stage replays: which rule settles the
  difference between the claimed checkpoint and the honest one. Where that is a
  replay, the Raster stage challenge built from the claimer's checkpoint and the
  challenger's trace is one Raster's own admission accepts, about that
  checkpoint, and the same trace against the honest checkpoint is refused.
  The same challenge as a contract receives it (challenge scenario only): the lying
  claim posts its own checkpoint list, and a contract takes its data and its
  stated records, since nothing at arrival tells a false output from a true
  one. The challenge, its trace body posted, is admitted against that claim,
  and refused when its body is not posted, expires before the fault-proof
  window ends, or was posted for another address. Each lying claim is then
  read back from the layer into an empty directory (`iwebs claim fetch`): its
  checkpoint hashes must be the posted ones byte for byte, and no checkpoint
  or input manifest is there. For the first of them a challenge is built from that directory alone
  (`challenge build --submission`), and must find and replay the same stage.
  A lying claim is also made of each kind no replay shows, a checkpoint that
  names an unapproved program, one whose input is not its producer's output,
  one that names another tokenizer than the import's, and one that names
  token marks the claim did not post: a contract takes each claim, an audit
  of it read back (`iwebs claim audit`) must find nothing, since none is a
  fault a contract judges itself, and `challenge build --submission` must
  report that Raster's checks find the wiring wrong at that checkpoint and
  end there, with no stage run. An audit of a claim that lies only about an
  output must find none.
  Four lying claims give a stage a value every challenger holds, in a place
  the pipeline does not give it: another layer's weights (`arranged-pinned`),
  another range's marks (`arranged-posted`), another stage's output
  (`arranged-piped`) and the empty value where an earlier stage's output
  belongs (`arranged-empty`). A contract takes each, an audit of it must find
  nothing, and Raster's checks must find each at the checkpoint that lies.
  `challenge build --submission` must end there, with no stage run: the
  blockchain tier proves such a fault and has the contract void the claim on
  the proof.
  A fifth is a claim of ids that are not the model's with its verdict forged
  (`forged-verdict`): it must arrive with a valid record, an audit must find
  nothing, Raster's checks must find its wiring right, and the challenger must
  go to replay the last check. That check
  is under the replay window on the pinned model, so the replay itself is
  not run here.
  The claim with a source is read back the same way (source scenario): the
  documents must be the posted ones, and the case written over them must
  give the source record the claim names.
  Run against a Celestia node
  (`IWEBS_CELESTIA_RPC`), the gate leaves both posted there, and
  `iwebs test devstack replay` takes them to the contracts
  ([the blockchains](../blockchain/overview.md)).
- Over wrong token marks, on the templated case: the prompt stages finish through
  both Raster and pipeline-native, agree byte for byte, and record the expected fault.
  This includes marks past the end of the prompt, a range with no marks, a token
  claimed as two, two tokens claimed as one, and a range left out. Marks that
  split or join tokens spell the prompt with vocabulary entries and are refused
  because they are not what the merge produces. A range that ends inside a word
  records no fault.
- Over the merge's own marks and a text that is not what the run claimed of it
  (another hash, or a length the text never reaches), or whose last slice is
  withheld: the prompt stages finish through both, agree byte for byte, and the
  prompt is not complete.
- Over a 3 KiB text of single-byte atoms in one range: `prompt_bind_p0` finishes
  through both and agrees byte for byte. Raster limits what a tile may write per
  text chunk and native does not, so only this run shows that the chunk size fits.
- Over empty prompt ranges, non-greedy claimed ids, claimed ids outside the
  vocabulary and an output short of its budget, on the templated case: the whole pipeline finishes through both Raster and
  pipeline-native, agrees byte for byte, and the final record names the failure.
- Over a stage schedule that disagrees with the run, on the templated case (one
  prompt range or one claimed range more than the manifest runs):
  the whole pipeline finishes through both, agrees byte for byte, and the final record
  carries a model fault.
- Missing, duplicate, unexpected, malformed, or error-bearing outputs fail.

Raster's ordered stage inventory comes from its public `pipeline-claim` file;
this metadata does not imply authenticated execution. A pipeline run on native stages and older
Raster runs can supply the inventory through `execution-times.json`. Timing JSON
is not required from the current Raster CLI. A malformed commitment fails instead
of falling back to timing metadata, and the recorded stage order must still match
the independently expected pipeline.

`iwebs compare-teacher-forced --teacher-forced <pipeline-dir> --native-run <parity-worker --native-run output>`
(hidden) runs the same position-by-position comparison on any pipeline, reading one
layer at a time.

Batched prefill over `N` rows and single-row decode must be bit-identical, or an
honest claimer would convict itself.

## Source scenario

Before the three cases, the gate builds one claim whose prompt comes from two signed
documents (`testing/src/parity/source.rs`). The documents, the recipe and
the signing key are made in the run. The recipe takes values from both documents, one of
them through an array and a key with a dot in it.

The gate first asks the native run alone for the answer to that prompt and adds the
answer to the recipe as its second form. The forms are no part of the prompt, so the
answer stays what it was, and the claim's `result` stage has one form to pass by and one
to stop at.

The claim is run three ways, as each case is. Its pipeline starts at the `source` stage and
ends at the `result` stage, and every stage's output must be the same bytes through Raster
and natively. The record of the native run must be the claim's, its source digest the
one the source step gives, and its result code the second form's. A contract's checks must
pass with every native checkpoint held to the Raster run's boundary: those include the
source record's signer and recipe and the result code, each against what the specification
names.

Then the source stage and the binds are run, through Raster and natively, on sources that
are wrong. Each must finish, give the same bytes both ways, and record its fault: the
source stage's own, and the bind's fault that its source has one.

| Case | The source records | The bind records |
| --- | --- | --- |
| `untampered` | no fault | no fault |
| `altered-document` | a document is not the attested one | the source has a fault |
| `other-signer` | the signature is not the signer's | the source has a fault |
| `swapped-documents`, `missing-document` | the documents are not the recipe's | the source has a fault |
| `missing-field` | no member at a field's path | the source has a fault |
| `object-for-a-value` | a field's value is not a scalar | the source has a fault |
| `other-text` | no fault | the text is not the one its source gives |

The challenge scenario has no case that falsifies the source stage. On this model the stage is
shorter than the replay window. It has one for the result stage, which is shorter than the
window on any model: a false `result` checkpoint must be where recomputation first differs,
and no replay is asked for.

## Relay scenario

After the source scenario the gate builds one claim of the `verify-relay`
[procedure kind](../protocol/procedure-kinds.md#the-relay-procedure-kind)
(`testing/src/parity/relay.rs`). Its first model is the gate's own and its
second the other family's bundle, imported into the run. The first prompt is
the source scenario's, built from its two signed documents, so the pipeline has
both source programs: `prompt-source` before the first inference and
`prompt-relay` between the two.

The claim is run directly, natively and through Raster:

- The claim states every field of both inferences' results as native
  inference does, and `iwebs run` leaves the same checkpoints.
- The second inference ran the recipe's text around the first output, exactly.
- The pipeline is the `source` stage, the first model's stages, the `relay` stage,
  the second model's and the `result` stage, and every stage's output is the
  same bytes through Raster and natively.
- The relay stage's record is the one native run computes, is of the
  prompt the second inference ran, and is the record the second statement
  names. The first statement names the run's source.
- The result stage is of the second inference alone.
- A contract's checks pass, with every native checkpoint held to the Raster
  run's boundary. A copy of the submission with another first output is
  refused at the source-record check: the relay's record names the output it
  was built on.
- `challenge build` finds nothing to dispute in the honest claim, and finds a
  falsified `m0_prompt_check_p0` and a falsified `m1_prompt_check_p0` and
  replays each through authenticated Raster. The challenger's run is rebuilt
  from what the claim fixed: the first prompt, and the second prompt's text.
- A false `relay` or `result` checkpoint is where the list first differs from
  honest execution. Both stages are under the replay window on these models.

The scenario is skipped with the challenge scenario, because it replays a
stage. The stage ladder runs `prompt-relay` on this scenario's `relay` stage.

## Consensus scenario

After the source scenario the gate builds one claim of the `verify-consensus`
[procedure kind](../protocol/procedure-kinds.md) (`testing/src/parity/consensus.rs`).
Its first model is the gate's own. Its second is the other family's bundle,
imported into the run, so one pipeline holds both families' stage programs under
their labels. The prompt is the source scenario's, built from its two signed
documents.

The gate first asks the native run for each model's answer and names both as
forms with one code. The forms are no part of the prompt, so the answers stay
what they were, and the claim's result stage finds two different texts that
stand for the same thing.

The claim is then run directly, natively and through Raster:

- The pipeline is the `source` stage, the first model's stages, the second model's
  and the `result` stage, and every stage's output is the same bytes through
  Raster and natively.
- The claim states what the native run does: each inference's result and that
  the two agree.
- The result stage states both answers' codes, that they agree, and each
  inference's own statement.
- A contract's checks pass, with every native checkpoint held to the Raster
  run's boundary. A copy of the submission that denies the agreement is refused
  at the submission check.
- `challenge build` finds nothing to dispute in the honest claim, finds a
  falsified `m1_prompt_check_p0` and replays it through authenticated Raster,
  and recomputation finds a false `result`.

The scenario is skipped with the challenge scenario, because it replays a stage.

## Challenge scenario

On the templated case the gate then runs `challenge build`, the command a
challenger runs, under `<case>/challenges/`:

- An honest claim reports no divergence, and a claim over non-greedy ids reports
  no divergence and is rejected on its final record.
- A falsified checkpoint in each stage family long enough to challenge is found at
  that stage and replays through authenticated Raster.
- An honest claim from another model, the pinned bundle with one weight changed in
  every tensor and two vocabulary ids exchanged, is found at `prompt_bind_p0`. The
  challenger never reads that model, and says the claim names another.
- A claim of the honest run whose checkpoints came from elsewhere must first differ
  at the stage named: other text, text digest, configuration or stage schedule (`prompt_bind_p0`), other marks
  (`prompt_check_p0`), other ids (`embed_c0`), that model's tokenizer at each prompt
  stage, its embedding, PLE, weights, head and decoder at the first stage reading
  each, PLE layers exchanged, and stages wired to the wrong predecessor.

A stage [too short for the replay window](../issues/short-stage-fault-window.md)
cannot be challenged yet, so for those the scenario checks only that recomputation finds
it. Each case's result in `report.json` says whether it `replayed`. A bind stage is
one of them here: a range of the pinned model is six tokens and its bind about 110
steps, so no case replays `prompt-bind` through authenticated Raster. On a real
model a 512-token bind range is about 28,000 steps and replays.

Two wirings stop a layer stage through both Raster and pipeline-native, because
positions no longer line up with the cache: restarting positions at a later range,
and dropping a range's cache. The claimer has no output to post, and only a manifest
the claimer rewired reaches this. The same holds for transformer layers exchanged,
whose caches differ by attention type and donor.

This scenario needs `cargo raster` on the path, because `challenge build` calls it. Fault
proving is not part of the gate.

## Results and failures

Each invocation creates `target/parity/<run-id>/report.json` and prints its path.
The versioned report records model-bundle checksums, executable hashes, comparison
counts, results, timings, and any failure. Case directories contain their
specification and case file, preparation artifacts, independent execution outputs, and separate logs.
Build/import logs are at the run root. Files are retained on success and failure.

Under the final `PASS` the command prints what the run covered, and the report
holds the same as `outcomes`: how many honest checkpoints, rows and cache entries
agreed; how many bad prompts and bad pipelines published their fault; how many
checkpoints the claim with a source had and how many bad sources recorded theirs; and,
for the challenge scenario, how many claims were found at the expected stage, which stage
programs a falsified claim was replayed through authenticated Raster, and which
were found only because the stage is shorter than the replay window. See
[testing](testing.md) for where this gate sits among the other checks.

The command exits nonzero on any failed build, execution, coverage assertion, or
comparison. Numerical differences identify the execution pair, case, semantic
stage, first differing value where available, and byte offset. Execution failures
identify the corresponding log. Tests never rewrite existing model imports or
`Raster.lock` files.

A normal generation remains free of diagnostic serialization. Library users can opt
into `NativeInferenceExecutor::run_with_diagnostics` to receive canonical boundary
bytes, indexes, and commitments alongside the ordinary inference report.

## Model Bundle Maintenance

`model-bundles/parity-gemma` and `model-bundles/parity-mistral` each contain the committed
weights, config, tokenizer, corpus, checksums, and standard-library-only generator. To
verify provenance without changing any bundle files:

```sh
python3 model-bundles/parity-gemma/generate.py --check
python3 model-bundles/parity-mistral/generate.py --check
```

To deliberately update the bundle, edit the generator and run it without
`--check`, review all changed inputs and checksums, then rerun the gate. The
generator supplies independently calculated tokenization expectations; the gate
does not bless current implementation outputs as new expected values.

The model uses four layers, hidden width 128, FFN width 2048, four query heads,
two KV heads, head width 32, PLE width 32, and vocabulary size 512. Sliding/full
attention alternates, layers 2/3 borrow from layers 0/1, and the sliding window is
16 tokens. The embedding tables, head, and attention and MLP matrices are dense
signed `Q8_0` blocks; each MLP matrix spans a full and a partial Raster page.

The short raw prompt has 5 input tokens and generates 1 token. The second raw
prompt has 15 input tokens and generates 8. The wrapped prompt has 33 input
tokens, including punctuation, repeated spaces, Unicode and byte fallback, and
generates 8. The corpus exercises competing ranked BPE merges and both prompt modes. Nonconstant
logits and multiple selected token IDs prevent a degenerate bundle from passing.

This gate checks host computational parity. Proof generation and native/zkVM
equivalence are separate from this local command.

## Selective PLE loading in the pipeline run

Pipeline `aux_*_l*` stages default to selective PLE
loading. They verify the parameters, projection, and embedding metadata against
the declared Raster input commitment, retain those small static values within
the existing weight-cache budget, and read each required embedding page once per
invocation. Pages are not retained across stages. The projection is still prepared
for each invocation. Artifact files must remain immutable during a run.

The implementation lives in `procedure-pipeline`. It uses Raster's existing public
selection/witness APIs, including explicit proof and typed-payload checks when
the pipeline process runs with `RASTER_AUTH=0`. Raster stage implementations,
Raster libraries, shared kernels, stage identities, and checkpoint formats are
unchanged. Postcard inputs retain eager loading; malformed Raster inputs fail.

`IWEBS_PIPELINE_PLE_LOADING=selective|eager` selects the path for pipeline execution,
persistent workers, and standalone pipeline execution. An unset variable means
`selective`; other values are errors. The requested mode is recorded as
`ple_loading` in `pipeline-performance.json`. For a real-model comparison, run the
same release binary, specification and case with `eager`, then `selective`, keeping the
weight-cache budget, worker count, and Rayon thread count identical. Compare
every entry in `checkpoint_list.json` and `checkpoints.txt`; repeat in reversed
order to assess OS-cache effects. On PowerShell, set the mode with:

```powershell
$env:IWEBS_PIPELINE_PLE_LOADING = 'eager'
# Run your normal iwebs claim build command.
$env:IWEBS_PIPELINE_PLE_LOADING = 'selective'
# Repeat the same command and compare the two pipeline directories.
```

Rust callers constructing auxiliary inputs from owned weights use
`segments::prefill_prepare_aux::Inputs::eager(embedded, layer)`; file loaders
choose the configured representation internally.

The focused regression and loading benchmark are in the pipeline crate:

```sh
RASTER_AUTH=0 cargo test --release --locked -p procedure-pipeline --lib ple::tests -- --test-threads=1
RASTER_AUTH=0 cargo test --release --locked -p procedure-pipeline --lib segments::inference::ple::tests::selective_loading_benchmark -- --ignored --exact --nocapture
cargo test --release --locked -p procedure-pipeline --test worker_parity -- --test-threads=1
```

With `IWEBS_PIPELINE_REPLAY_BIN_DIR` pointing at the built stage binaries, also run
`segments::inference::ple::tests::multi_page_matches_authenticated_raster_stage` with
`--lib -- --ignored --exact`, and the existing
`repeated_ranges_match_authenticated_raster_stage_execution` test with
`--test worker_parity -- --ignored --exact`. They cover authenticated multi-page
and saturation cases, and repeated-range worker execution, respectively.

For a full small-model gate, build `iwebs-cli`, `procedure-pipeline`, and all Raster
stage binaries in release mode into the same directory, with `RISC0_SKIP_BUILD=1`
for this host-only test. Then run (use the configured Python executable on Windows):

```sh
python procedure/pipeline/tests/selective_ple_parity.py \
  --bin-dir target/windows/release --output target/selective-ple-parity
```

The output directory must be new. This imports the pinned `parity-gemma` bundle
and runs all three cases through eager PLE execution, selective PLE execution with
zero/constrained/sufficient cache budgets and one/two workers, and the unchanged
Raster binaries with **authentication enabled**. Each execution consumes its own
preceding outputs. The test compares every output/index/manifest byte and every
checkpoint hash. The report records
binary hashes, elapsed times, and sampled process-tree memory. Timing has no pass
threshold: this model's PLE table fits in one page, so the separate multi-page
benchmark measures the loading reduction. This is native authenticated execution,
not a zkVM proof-generation test.


## Selective main embeddings and paged output head

These are the standard pipeline implementations for Raster inputs, not modes to
opt into. `embed_*` stages cache verified dimensions, scale,
and page metadata, then gather each needed page once per invocation.
`check_*` stages authenticate the complete projection
page count and score every vocabulary row in batches of at most 32 pages. The
head never creates a complete owned matrix. Only parameters and metadata enter
the existing run-owned cache; selected/streamed pages are invocation-local.

The verifier is pipeline-local and uses public Raster APIs. Scalar/struct values
are checked against proven typed payloads. Main embedding/head pages are parsed
directly from the proven raw payload using Raster's canonical parser, with
explicit root, selector, and geometry checks. Head page counts are authenticated
list metadata, including empty lists. This applies with `RASTER_AUTH=0` too.
Artifact files remain immutable during a run. Postcard and mixed-encoding inputs
retain eager compatibility; invalid Raster selections never trigger fallback.

No new environment switch is provided. `IWEBS_PIPELINE_PLE_LOADING` still controls
only PLE. The diagnostic performance report records `embedding_loading=selective`
and `head_loading=paged`. Head page loading and verification occur inside its
kernel-duration interval; focused benchmarks report those costs separately.
Canonical outputs, indexes, manifests, post-write verification, and checkpoint
hashes are unchanged. Eager constructors on the affected native stage's `Inputs`
types support comparisons from already-materialized test values.

Preserve release builds before editing and after embedding-only implementation.
Then run the complete pinned small-model gate against those builds:

```powershell
python procedure/pipeline/tests/paged_weights_parity.py `
  --baseline-bin target/pipeline-pages-validation/baseline-bin `
  --embedding-bin target/pipeline-pages-validation/embedding-bin `
  --bin-dir target/windows/release `
  --output target/pipeline-pages-parity
```

The output directory must be new. All three cases run through the three builds,
plus updated zero/constrained cache budgets and serial execution. Each pipeline
consumes its own prior outputs. The unchanged authenticated Raster binaries then
execute the complete declared sequence. The
harness compares output/index/input-manifest/output-manifest bytes, commitments,
and checkpoint hashes, and checks that the Raster binaries themselves did not
change. Its report includes wall times and sampled memory; the small-model
numbers are not estimates of Gemma speedup.

Focused tests live in `segments::inference::weight_tests` in the pipeline crate. Run them both normally
and in a separate process with `RASTER_AUTH=0`. With
`IWEBS_PIPELINE_REPLAY_BIN_DIR` pointing to `target/windows/release`, explicitly run
the ignored authenticated multi-page and standalone-publication tests. Run the
ignored `embedding_loading_benchmark` and `head_loading_benchmark` in release
mode with `--nocapture --test-threads=1` and no competing build. The fixtures
cover multiple batches, fixed-point boundaries, corruption, forged list lengths,
postcard compatibility, and rejection before output publication. Existing worker
parity tests cover persistent workers and per-stage subprocess execution.

### Manual Gemma comparison

Use a short specification first (for example four requested output tokens), with the
same case and model manifest for all builds. Invoke the CLI directly so the
backend request timeout does not obscure whether the pipeline completed. Keep
cache budget, worker count, Rayon threads, and PLE mode identical. For example,
from the IWEBS repository, using the retained budget from the earlier run:

```powershell
$env:IWEBS_PIPELINE_WEIGHT_CACHE_BYTES = '3584417792'
$env:IWEBS_PIPELINE_AUX_PARALLELISM = '4'
$env:RAYON_NUM_THREADS = '4'
$env:IWEBS_PIPELINE_PLE_LOADING = 'selective'
Remove-Item Env:RASTER_PARALLELISM -ErrorAction SilentlyContinue
& ./target/pipeline-pages-validation/baseline-bin/iwebs.exe parity-worker `
  --specification ./gemma-short.toml --case ./case.toml --output ./target/gemma-pages-before
& ./target/pipeline-pages-validation/embedding-bin/iwebs.exe parity-worker `
  --specification ./gemma-short.toml --case ./case.toml --output ./target/gemma-pages-embedding
& ./target/windows/release/iwebs.exe parity-worker `
  --specification ./gemma-short.toml --case ./case.toml --output ./target/gemma-pages-after
```

Use fresh output directories on repeats and reverse build order to assess OS
cache effects. Each `result.json` identifies its `pipeline_dir`. Compare every
entry of `checkpoint_list.json` and `checkpoints.txt`, not just final text or
EOS, and inspect `pipeline-performance.json` for embedding/check timings
and sampled process-tree memory. Then repeat the original full-length run.

## Model-fault self-replay

The challenge scenario also executes substituted tokenizer inputs at each prompt
stage, embedding inputs in prompt and claimed ranges, auxiliary layers,
transformer weights, and the output head through both implementations. It includes
exchanged auxiliary roles. Each case retains the original statement model ID
and uses coherent outer commitments for the substituted artifacts.

Two additional cases replace consumed decoder data: one retains the original
membership witness, and one supplies a rebuilt witness for the changed decoder.
These tests change consumed entries, including hidden special-token text.

Every checkpoint must agree between Raster and native execution, and final claim
acceptance must nevertheless reject the committed model fault. This is distinct
from the existing tests that deliberately falsify a checkpoint and require a
replay divergence.

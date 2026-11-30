# Claim Build Workflow

`claim build` reruns inference through the checkpointed pipeline path and writes the phase-two claim artifacts.

```bash
cargo run --release -p iwebs-cli -- claim build --specification specification.toml --case case.toml
# or
just claim specification.toml case.toml
```

Flow:

1. The CLI loads the specification, the case and the specification's model manifest, then verifies the weight, config, tokenizer, and model-specific template hashes once before preparing the run. Missing template provenance is an error. The run's [procedure kind](../protocol/procedure-kinds.md) makes the pipeline template from the model's segment: the `source` stage in front and its result stage behind.
2. The native run discovers the output ids. They must fill `max_new_tokens` unless the last one is EOS.
3. The prompt's pieces are tokenized natively and the tokens cut into ranges of at most the model's range size, and the ids into ranges of the same size. A prompt range may end between any two tokens. The text is cut to match: slice `j` is the bytes whose scan yields range `j`'s pieces, so each range's bind stage reads only its own part of the prompt.
4. Each prompt range's slice of the original text (`text_{j}`), the text digest (`text_digest`: the whole text's SHA-256, its length, and the first and last bytes the template's trim keeps), the run's configuration (`config`), its stage schedule (`schedule`), each prompt range's token marks (`marks_{j}`: one number per piece, 1 where a token starts) and each claimed range (`claimed_{k}`) are written under `target/iwebs/runs/<run>/prompt/`, and the run's inputs file (`Raster.inputs.toml`, beside its `Raster.toml`) commits to them. The `Raster.toml` holds nothing of the run: it is the procedure's. The configuration holds the model id, `raw_prompt`, `max_new_tokens` and the range size. The model id comes from the model manifest, which recomputes it from its commitments by role when it is loaded.
5. `procedure-pipeline` reads the run's manifest and inputs file and expands the [pipeline](../protocol/raster-pipeline.md).
6. Each stage synthesizes `input.json` and `input_manifest.json`, runs the host implementation, and writes Raster-compatible output artifacts.
7. Claim build applies the rule a challenger will. If the final record's committed verdict counts any claimed id that is not the greedy selection, claim build fails: native and teacher-forced inference are not in parity, and the claim would refute itself.
8. `blockchain-rules` scans the completed pipeline directory and writes the claim files.

`prepared_run.json` holds no copy of the ids: the claim's output is the record the last range's check states with its edge, which also holds the input text's SHA-256, the model id and the output text's SHA-256.

A claim is of a verification procedure, which is given the output it verifies: `claim build`
finds none. The case states each model's output as an `[[output]]` table with its `ids`
([run](run.md#a-verification)), or `--output-ids 1,2,3` states the one output of a kind of one
model. They are the ids a generation procedure printed, or ids from anywhere else: the claim
does not ask. A case that states no output is refused. The ids must fill `max_new_tokens`
unless the last is EOS, the pipeline re-derives every token, and ids that are not the model's
greedy output fail the build at step 7.

`iwebs test claim --ids 1,2,3` builds a claim of the given
ids instead of discovering them. A rejection is then a warning, and the claim is
written anyway. This builds deliberately false claims for challenge tests.

Per-stage checkpoint files live under `target/procedure-pipeline/runs/<run>/<stage>/`:

- `input.json`
- `input_manifest.json`
- `output.bin`
- `output.rindex`
- `output_manifest.json`
- `program.json`: the program id the stage's project has locked, and for each input taken from an earlier stage, that stage's position in the run. The stage's checkpoint commits to both.

Claim files live beside the generated checkpoint tree:

- `checkpoint_list.json`: ordered checkpoint records.
- `checkpoints.txt`: one SHA-256 per checkpoint record.
- `claim_bundle.json`: whole-claim input/output commitments plus the checkpoint list and prepared-run metadata references.
- `claim_submission.json`: what a claimer would submit to a [contract](../protocol/checks.md): the input text hash, the source record of a run that has one, for each inference its plaintext, its claim record and its result code with the hash of the forms it was read by, for a consensus the agreement, the address the claim is attributed to, and the root of the checkpoint list. Claim build fails if a contract holding the import's pins would not accept the claim: its statement, its output, its source and result against what the specification names, the program every checkpoint names, every input a stage takes from an earlier stage, each record in its inference's last check's output and the results in the last stage's. `iwebs claim check --specification <file> --submission <file>` makes the same checks afterwards. Before the checks, claim build names the run's procedure in the submission and prepares the data the claim has to post: the new information the run was given (its source's documents, attestations and recipe, or the prompt text of a run with no source) and the hashes of its checkpoints. The checkpoints and their input manifests are not posted. Every blob names the claimer's address (`--claimer`, or `IWEBS_CLAIMER`). No file a stage loads is posted ([availability](../protocol/availability.md)).
- `posting-blob-<n>.bin` and `posting-outputs.json`: the blobs to post, and the stage outputs their proof is given. Claim build posts nothing. `iwebs claim post --submission <file>` posts the blobs to the data-availability layer and lists where they are under the submission's `availability`; it can be run again if a post fails. The layer is the stand-in directory, or a Celestia node when `IWEBS_CELESTIA_RPC` is set ([the blockchains](../blockchain/overview.md)).

`checkpoints.txt` is the compact public checkpoint reference used by the hash-based challenge flow. For manual challenge testing, copy and corrupt one hash:

```bash
cargo run --release -p iwebs-cli -- test corrupt-checkpoints \
  --checkpoints target/procedure-pipeline/runs/.../checkpoints.txt \
  --random
# or
just corrupt target/procedure-pipeline/runs/.../checkpoints.txt
```

The helper writes a corrupted hash list plus a local `*.corruption.json` manifest that records the selected checkpoint for debugging. Stage-based selection is also available when `checkpoint_list.json` is beside the hash list:

```bash
cargo run --release -p iwebs-cli -- test corrupt-checkpoints \
  --checkpoints target/procedure-pipeline/runs/.../checkpoints.txt \
  --stage range_p0_l3
```

The claim path must preserve per-stage artifacts even if the host execution becomes faster internally. Those files are the surface the challenge path verifies.

## Weight reuse and auxiliary workers

Normal checkpointed execution retains immutable materialized weights and prepared
transformer matrices across stages. Auxiliary stages use a run-scoped process
pool; layer `l` always uses worker `l % worker_count`. Each worker executes jobs
serially with a fresh Raster input resolver and stage scope. Auxiliary-wave
barriers, deterministic kernels, output encoding, and post-write checkpoint
verification remain unchanged. Model artifacts must remain immutable during a run.

The total retained-weight budget defaults to 25% of available RAM at startup,
with a reported 1 GiB fallback if memory detection is unavailable. Override it
with `IWEBS_PIPELINE_WEIGHT_CACHE_BYTES`; zero disables retention. Half goes to the
main process and half is divided among workers; runs without auxiliary waves
use the whole budget in the main process. `IWEBS_PIPELINE_AUX_PARALLELISM` sets the
worker count (default up to four, capped by available parallelism and wave size).

The budget covers owned weight allocations, including spare capacities and
duplicate prepared representations, with a conservative per-entry metadata
allowance. It does **not** bound total RSS, active-stage scratch, output caches,
or OS file caches. Admission is stable first-fit: full caches bypass new entries
instead of evicting every layer during a cyclic scan. A small budget therefore
retains only a subset of weights. Existing entry-count cache settings belong to
the legacy uncheckpointed helper and do not override this run-owned byte budget.

`pipeline-performance.json` records the allocation, auxiliary process starts,
per-stage load/kernel/encode-write timings, cumulative cache counters, and a
100 ms sampled peak RSS for the runner and its descendants. Weight preparation
time is a subset of kernel time, not an additional phase to sum. Cache snapshots
are cumulative per process: use the final main snapshot and the final snapshot
for each worker instead of summing stage snapshots. Existing
`execution-times.json` readers remain compatible. Diagnostic single-stage
subprocesses also write `pipeline-timings.json`.

Worker errors fail the run, terminate peers, and reap the pool; jobs are never
silently retried. The hidden `--native-stage-subprocess` diagnostic backend retains its
per-stage process behavior. Authenticated Raster reference runs remain separate
from unauthenticated native checkpoint generation.

## Validation and benchmarking

`cargo test -p procedure-pipeline -p inference-kernels -p blockchain-host -p iwebs-cli` includes a two-layer,
three-claimed-range fixture that compares every checkpoint across cache
budgets, worker counts, and the diagnostic backend. To compare the same fixture
against actual authenticated Raster stage execution:

```bash
cargo build -p input-embedding -p prefill-prepare-aux \
  -p prefill-range -p sequence-check --bins
IWEBS_PIPELINE_REPLAY_BIN_DIR="$PWD/target/debug" cargo test -p procedure-pipeline \
  --test worker_parity repeated_ranges_match_authenticated_raster_stage_execution -- --ignored
```

Use an actual pre-change release binary for performance comparisons; comparing
against `--native-stage-subprocess` would also change the main-stage execution backend.
Keep the model artifacts, the specification and the case identical:

```bash
python scripts/benchmark-pipeline-reuse.py --baseline /path/to/old/iris \
  --candidate target/release/iwebs \
  --specification /path/to/specification.toml --case /path/to/300-in-128-out.toml \
  --output target/pipeline-benchmark
```

The harness saves both logs, timings, and trace/hash comparisons. It reports
measured speedup only after both runs complete; fixture parity alone is not a
production performance result. Repeat with reversed binary order to check for
OS-cache effects. Native Windows builds use `scripts/build-windows.ps1`.

A final record with a nonzero model fault is rejected even when native and
Raster checkpoints agree. Every model-consuming stage binds its actual component
to the descriptor carried by the expected model context. Transformer stages check
layer progression and prior/donor context; finalization requires a completed
same-model decode edge. Decoder text, special-token flags, and EOS flags are
authenticated at each consumed index, including entries after the first EOS.
Missing verification inputs or model context cannot produce an accepted record.

Sparse tokenizer/embedding reads authenticate selected complete buckets or pages.
Their separate witness files are inputs to the authorized stage programs; cache
hits do not bypass current witness checks. The tokenizer witness is kept for
the run beside the tokenizer, keyed by its commitment. Within one stage a merge
bucket is checked against the witness the first time it is read, and later
reads of that bucket in the same stage reuse the answer. Dense projections and transformer
weights retain complete sweeps.

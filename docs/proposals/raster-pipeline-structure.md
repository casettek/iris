# Following Raster's pipeline structure commitment

Proposed November 27, 2026. Only step 0 is built (branch `raster-pipeline-structure`). The rest
is a design to rule on.

## Goal

**IWEBS builds on Raster's `main` again, and a procedure pins one structure digest from Raster
where it now pins rules IWEBS derives from a template.**

Raster's `main` (`4e5f88a`) has two changes IWEBS does not build with:

- **risc0 3.1.0.** Raster's two proof programs have new ids, and RISC Zero's verifier
  contract is another one. No stage program's id changes.
- **The pipeline structure commitment.** Raster's own account is
  `raster/docs/proposals/pipeline-structure-commitment.md`, and what the code does is in
  `raster/docs/specs/core/4-verify/06-pipeline-claims-challenges-and-defences.md`.

What Raster's second change is, in short:

| Part | Before | Now |
| --- | --- | --- |
| The definition | A manifest with paths and per-run values | A `PipelineStructure`: programs and wiring, no paths, no values. Its hash is the structure digest, pinned by `cargo raster pipeline lock` in `Pipeline.lock` |
| A run's values | In the manifest: inline `external = { .. }` and `[pipeline.input]` paths | In an inputs file beside the manifest. Inline externals are refused |
| Repeat counts | Literals | A literal, the length of a run input (`count = { len = "..." }`), or a stage's output |
| The claim | Every checkpoint, with each input's binding | A header: the structure digest, one Merkle root per run input, a root over the checkpoints, and the result |
| Wiring faults | Checked by whoever holds the manifest | Proven in a guest: wrong program, wrong input, wrong layout, wrong result |
| A challenge | A stage and a trace | A stage, with or without a trace, or the pipeline as a whole. The defender proves the claim consistent |

## What does not change

- The stage programs' sources. They are re-locked for risc0 and for nothing else.
- The native run comes first and decides whether a claim is built.
- A wrong input never aborts a stage.
- The native runner runs the stages. Raster has no way yet to run a stage through IWEBS's
  kernels.
- The dispute on the blockchains: a challenger posts a trace, and a fault proof of that trace
  dismisses the challenge. Raster's transition journal is unchanged, so `RasterJournal.sol`
  reads it as before.
- Raster. Nothing here changes it. [What Raster would have to add](#what-raster-would-have-to-add)
  lists what the later steps wait on.

## What IWEBS has that Raster now has too

| IWEBS today | Raster's equivalent | In this proposal |
| --- | --- | --- |
| The template a run fills in: counts, `@LAST_PROMPT_RANGE@`, files under the run placeholder | A locked manifest and an inputs file | Replaced (step 1) |
| Absolute paths in an import's `Raster.toml` | None: the structure holds no paths | Gone (step 1). Moving the repository no longer needs an import |
| Contract pins: each program's piped, pinned and run inputs, read off the template | The structure digest, and a root per run input | Kept until the contract can check Raster's proofs (step 3) |
| `checkpoint_list.json`, `checkpoints.txt`, the checkpoints root | The claim's header and its checkpoint leaves | Kept until step 3 |
| `check_link`, the five faults of `voidClaim`, the replay of a claim as it is arranged | The `Identity`, `Input`, `Layout` and `Result` checks | Kept until step 3 |
| `dispute_commitment`: a one-stage commitment made so Raster's `defend` can judge a checkpoint | `PipelineChallenge::Stage` with an opened checkpoint | Replaced by IWEBS's own copy of the refutation rule (step 1), then by Raster's (step 3) |

## Step 0: risc0 3.1.0

Raster at `5a29e48`, the commit before the pipeline change. Built: every tier passes on it.

- Every stage is re-locked. Each lock's risc0 version and source fingerprint change and
  nothing else does: no program id and no tile id. So the imports, the manifest version (21),
  the contract pins and every procedure id stay as they are.
- Raster's transition and authorization programs do have new ids.
- `blockchain/contracts/lib/risc0-ethereum` goes from v3.0.1 to v3.1.0. Three files differ:
  `ControlID.sol`, `Groth16Verifier.sol` and `RiscZeroGroth16Verifier.sol`.
- `blockchain/contracts/test/fault_proof.json` is made again. The new verifier refuses a proof
  of the release before. Making one needs RISC Zero's new Groth16 prover image
  (`risczero/risc0-groth16-prover:v2026-10-20.1`).
- The contracts are deployed again, since the claims contract is deployed with the ids of
  those two proof programs.

## Step 1: the manifest, the lock and the inputs file

Raster at `main`. This is the least that builds there.

**One manifest for a procedure, written once.** Today an import writes a segment, a procedure
kind makes a template of segments, and a run fills the template in. After this step the
template is the manifest: it holds nothing of a run, so it is written and locked once and
every run of the procedure uses it.

- Every value a stage is given from outside is a declared run input. The model's files are
  families of a fixed length (`len = 35` for a model of 35 layers). The prompt's slices, the
  marks and the claimed ids are families with a largest length (`max_len`).
- Range counts are input lengths: `count = { len = "prompt_text" }`. The claimed side reads the
  last prompt range as `{last(prompt_text)}`.
- `result = "result"`.
- A manifest depends on the procedure kind, on each model's shape (its family and layer
  count) and on whether there is a source. It does not depend on a model's weights.

**The inputs file is the run's.** Run preparation writes it: the model's files from the
import, the constants (`no_source`, `empty_prompt`, `empty_sequence`, `no_claim`), and the
run's own values.

**What a pin is read from.** Today a pinned input is one the template binds to a file the
import wrote. The manifest no longer names files, so the import lists its own inputs and
their commitments, and the pins are read from the manifest (which inputs are piped, and from
which programs) and from that list. The contract's rules and encodings do not change.

**The defence rule.** `raster_core::pipeline::defend` and `StageChallenge` are gone. Raster's
new `defend` wants a consistency proof made against a structure, which the contract cannot
check yet. `blockchain/rules` keeps the refutation checks it has, as its own: they are the
ones `IwebsClaims.submitFaultProof` already makes in Solidity.

**The gates.** They lock the manifest, run `cargo raster pipeline run --inputs`, and read
Raster's checkpoints from `pipeline-claim`. A stage's producers are no longer in Raster's
checkpoint. The gate compares each stage's program, input manifest and outputs, and runs
`cargo raster pipeline audit` on Raster's run for the wiring.

Done when every tier passes on Raster's `main` and a run on the real models gives the outputs
it gave before.

## Step 2: IWEBS writes Raster's claim

The native runner writes `pipeline-commitment` and `pipeline-claim` beside its own list, with
`PipelineClaim::new`, and the parity gate holds them to the ones `cargo raster pipeline run`
writes, byte for byte. `iwebs run` prints the structure digest and the claim digest.

Nothing reads them yet. This step is small and shows that the two expansions agree: IWEBS's
runner expands the manifest itself.

## Step 3: Raster's claim is the claim

Not before Raster has [what it would have to add](#what-raster-would-have-to-add).

- A procedure registers the structure digest and the roots of the model's inputs and the
  constants. The per-program input rules leave the registry.
- A claim submits Raster's header. `checkpoints.txt`, the checkpoints root of IWEBS's own
  making and `input_sources` go.
- The five faults of `voidClaim` go. A wrong program or input is a proven `pipeline_check`
  fault, or a challenge the claimer cannot defend.
- `check_link`, the arrangement replay and IWEBS's copy of the refutation rule go.

Raster's on-chain proposal changes the header's and the leaf's encoding from postcard to a
fixed layout. Taking the claim on chain before that would mean taking it twice.

## What Raster would have to add

| What | Why IWEBS needs it | Step |
| --- | --- | --- |
| The structure, as bytes or through the library | `check_stage` and `check_pipeline` take a `PipelineStructure`. `derive_structure` is private to Raster's command, and `pipeline lock` writes only the digest | 3 |
| Fixed-layout encodings, and one wrapped proof for a defence or a fault | A contract cannot read postcard or verify a proof made of three | 3 |
| A clock for a disputed challenge | A challenge nobody defends has to condemn the claim at some time | 3 |
| A stage executor Raster calls | `cargo raster pipeline run` could then drive IWEBS's kernels, and `pipeline_runner.rs` could go | Later |

The first three are in Raster's `pipeline-onchain-verification` and `settlement-layer`
proposals, neither scheduled.

## To rule on

1. **Stop after step 2 until Raster moves?** I recommend it. Steps 1 and 2 are needed or cheap.
   Step 3 off chain alone would give IWEBS two claims, one for its rules and one for the
   contract.
2. **The constants.** Raster's advice is that a value the pipeline's meaning rests on lives in
   code: a start stage with no inputs outputs it. Keeping them as run inputs changes no stage,
   and a procedure then pins their roots beside the model's. I recommend run inputs now.
3. **The largest prompt.** `max_len` is a limit a procedure pins. A large one costs nothing
   until it is used: Raster measured 18.5M cycles for a consistency check at 1,420 stages, and
   the cost grows with the stages a run has.
4. **Where a procedure's manifest and lock are kept**: with the procedure's file under
   `procedures/`, or written on demand beside the imports.

## Open

- The schedule and descriptor checks inside the stages repeat part of what a structure digest
  now binds. They stay: removing them is a stage change with nothing to verify it against
  until step 3.
- [Short stages](../issues/short-stage-fault-window.md) are as before.

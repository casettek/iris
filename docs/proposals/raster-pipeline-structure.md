# Following Raster's pipeline structure commitment

Proposed November 27, 2026. Steps 0 and 1 are built (branch `raster-pipeline-structure`), on
the understanding that Raster stays as it is for the foreseeable future. Steps 2 and 3 are not
planned: they are kept below as what is left untaken, and why.

## Goal

**IWEBS builds on Raster's `main` again, with Raster's manifest and its structure, and keeps
its own claim, contracts and dispute.**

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
  lists what the untaken steps would need.

## What IWEBS has that Raster now has too

| IWEBS today | Raster's equivalent | In this proposal |
| --- | --- | --- |
| The template a run fills in: counts, `@LAST_PROMPT_RANGE@`, files under the run placeholder | A locked manifest and an inputs file | Replaced (step 1) |
| Absolute paths in an import's `Raster.toml` | None: the structure holds no paths | Out of the stages (step 1). They are in the `[input.<name>]` tables an import lists its files in, so moving the repository still needs an import |
| Contract pins: each program's piped, pinned and run inputs, read off the template | The structure digest, and a root per run input | Kept here. Replaced since ([adapters](raster-claim-adapters.md)) |
| `checkpoint_list.json`, `checkpoints.txt`, the checkpoints root | The claim's header and its checkpoint leaves | Kept here. The root and the leaves are Raster's since |
| `check_link`, the five faults of `voidClaim`, the replay of a claim as it is arranged | The `Identity`, `Input`, `Layout` and `Result` checks | Kept here. Replaced since, but for the replay |
| `dispute_commitment`: a one-stage commitment made so Raster's `defend` can judge a checkpoint | `PipelineChallenge::Stage` with an opened checkpoint | Kept, with IWEBS's own copy of the stage challenge and its defence rule (step 1) |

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

Raster at `main` (`4e5f88a`). Built: every tier passes on it.

**One manifest for a procedure.** An import writes a segment, a procedure kind makes a
template of segments, and a run writes its pipeline from the template. The run's manifest
holds nothing of the run, so it is the same text for every run of the procedure and Raster
pins it as one structure.

- Every value a stage is given from outside is a declared run input. The model's files by
  layer are families of a fixed length (`len = 35` for a model of 35 layers). The prompt's
  slices, the marks and the claimed ids are families with a largest length (`max_len`).
- Range counts are input lengths: `count = { len = "prompt_text" }`. The claimed side reads
  the last prompt range as `{last(prompt_text)}`.
- `result = "result"`.
- A manifest depends on the procedure kind, on each model's shape (its family and layer
  count) and on whether there is a source. It does not depend on a model's weights.
- `max_len` is 65,536 ranges. A range holds many tokens, so this is far past any run made
  today.

**Where the values are.** An import's segment and a procedure's template are manifests that
also hold `[input.<name>]` tables: the files the import wrote, each with its commitment. A
run's inputs file (`Raster.inputs.toml`) gives every declared input: those, and the run's own.
A claim fixes its manifest and its inputs file with one hash.

**The constants are run inputs.** `no_source`, `empty_prompt`, `empty_sequence` and `no_claim`
are inputs the import gives, named for the stage project they are written under
(`prompt_bind_no_source`). Raster's advice is a start stage that takes nothing. Run inputs
change no stage program, and a procedure pins their commitments as before.

**The expansion is Raster's.** `procedure/definition/src/pipeline_manifest.rs` reads the
manifest, builds Raster's `PipelineStructure` from it and calls Raster's `expand`. The native
runner's own expander is gone. The same module derives the structure digest from the manifest
and the stage projects' locks, and the parity gate holds it to the one
`cargo raster pipeline lock` writes.

**What a pin is read from.** A pinned input is one bound to a run input whose values the
template gives. A run input is one the template gives no value. The pins of the three
imported models are byte for byte what they were, so no procedure id changes.

**The stage challenge and its defence rule.** `raster_core::pipeline::defend` and
`StageChallenge` are gone from Raster. Raster's new defence proves a claim consistent with a
structure, which no contract here can check. `blockchain/rules/src/checks/stage_dispute.rs`
keeps the old types and the old rule, with the same bytes, as IWEBS's own: they are what
`IwebsClaims.submitFaultProof` rebuilds and checks.

**A stage replay.** `cargo raster pipeline run --stage` re-runs a stage only in a directory
that records the run. So a challenge locks the pipeline and writes Raster's claim
(`pipeline-claim`) into the replay directory, from the checkpoints its own run made and the
structure digest IWEBS derives. Raster refuses the replay if that digest is not the one it
pinned.

**The gates.** They lock the manifest, run `cargo raster pipeline run`, and read Raster's
checkpoints from `pipeline-claim`. A stage's producers are no longer in Raster's checkpoint:
the gate compares each stage's program, input manifest and outputs.

**Formats.** Imports are version 22 and a prepared run is version 23. The contract pins, the
contracts and every stage program are as they were.

## Step 2: IWEBS writes Raster's claim (not planned)

The native runner would write `pipeline-commitment` and `pipeline-claim` beside its own list
on every run, and the parity gate would hold them to Raster's byte for byte. Part of it is
built, because a stage replay needs it: `raster_claim` builds Raster's claim from a run's
checkpoints. Nothing else reads Raster's claim, so writing it on every run would add a file
with no reader.

## Step 3: Raster's claim is the claim (not planned)

It was left because it needs [what Raster would have to add](#what-raster-would-have-to-add),
and Raster stays as it is. Since then it is settled that what a contract needs of Raster is
IWEBS's to write, so this step no longer waits on Raster:
[Raster's claim on the blockchains, read by adapters in IWEBS](raster-claim-adapters.md)
proposes it. What follows is the step as it was first written.

- A procedure would register the structure digest and the roots of the model's inputs and the
  constants. The per-program input rules would leave the registry.
- A claim would submit Raster's header. `checkpoints.txt`, the checkpoints root of IWEBS's own
  making and `input_sources` would go.
- The five faults of `voidClaim` would go. A wrong program or input would be a proven
  `pipeline_check` fault, or a challenge the claimer cannot defend.
- `check_link`, the arrangement replay and IWEBS's copy of the stage defence rule would go.

## What Raster would have to add

| What | Why IWEBS needs it | Step |
| --- | --- | --- |
| The structure, as bytes or through the library | `check_stage` and `check_pipeline` take a `PipelineStructure`. `derive_structure` is private to Raster's command, and `pipeline lock` writes only the digest | 3 |
| Fixed-layout encodings, and one wrapped proof for a defence or a fault | A contract cannot read postcard or verify a proof made of three | 3 |
| A clock for a disputed challenge | A challenge nobody defends has to condemn the claim at some time | 3 |
| A stage executor Raster calls | `cargo raster pipeline run` could then drive IWEBS's kernels, and `pipeline_runner.rs` could go | Later |

The first three are in Raster's `pipeline-onchain-verification` and `settlement-layer`
proposals, neither scheduled. The first is no longer needed off chain: IWEBS builds the
structure from the manifest itself.

## Decided

- Raster is taken as it is for the foreseeable future, so nothing here waits on it: steps 2
  and 3 are not planned.
- The constants are run inputs.
- `max_len` is 65,536 ranges.
- A procedure's manifest and lock are not kept in the repository. A run writes the manifest
  into its own directory, the same text each time, and whoever needs Raster to run it locks
  it there.

## Open

- The schedule and descriptor checks inside the stages repeat part of what a structure digest
  binds. They stay: no contract reads the structure digest, so they are what holds a run to
  its schedule.
- [Short stages](../issues/short-stage-fault-window.md) are as before.

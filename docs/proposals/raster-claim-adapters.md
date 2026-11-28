# Raster's claim on the blockchains, read by adapters in IWEBS

Proposed November 28, 2026. Nothing here is built. It replaces step 3 of
[Following Raster's pipeline structure commitment](raster-pipeline-structure.md), which was left
waiting on Raster.

## Goal

**A claim on the blockchains is Raster's claim, a wrongly wired claim is voided by Raster's
proof, and IWEBS's own wiring rules go. Raster does not change.**

Raster does not concern itself with blockchains. So what a contract needs in order to read
Raster's claim and check Raster's proofs is IWEBS's to write, as adapters: code that reads
Raster's bytes as they are. `RasterJournal.sol` already is one, for the fault proof.

## Why

IWEBS and Raster each say what a claim is and how a stage's wiring is judged.

| | IWEBS today | Raster |
| --- | --- | --- |
| The claim | A list of checkpoints, each naming where its inputs came from, under a root of IWEBS's own making | A header over two kinds of Merkle tree: the checkpoints, and each run input's values. It names the structure digest |
| What is pinned | For each program, each input's rule: the stages that may produce it, or the commitments it may hold, or "the run gives it" | The structure: for each stage, its program, and for each input the one stage or the one run input value it is |
| A wiring fault | The contract applies the rules to an opened checkpoint (`voidClaim`, five faults). No proof | A proof of one check: wrong program, wrong input, wrong layout or wrong result |
| An output dispute | A challenger posts a trace. A fault proof of that trace dismisses the challenge | The same, with the fault proof inside a defence proof |

Three things follow from the difference in what is pinned.

- **Raster's wiring is exact.** IWEBS pins a set of values an input may hold. Another layer's
  weights are in that set, so the contract's rules pass them, and only a replay of the stage
  shows the lie. Raster pins which value. The four rearranged lies of the blockchain tier
  (another layer's weights, another range's marks, another stage's output, the empty value)
  would each be a proven input fault, with no replay.
- **Raster judges the list of stages.** A claim whose stages are not the pipeline's is a layout
  fault. Today the stages' own schedule checks leave such a run without a valid record, and
  no command or contract rule shows it ([what is open](../protocol/open.md)).
- **The rules exist three times.** In Rust (`blockchain/rules/src/checks/`), in Solidity
  (`IwebsClaims.sol`, `IwebsEncoding.sol`, `InputManifest.sol`), and in Raster.

## What does not change

- Raster, and the stage programs.
- The native run comes first, and the native runner runs the stages.
- What a claim posts to Celestia, beyond the claim's own bytes: the run inputs and each stage's
  input manifest are posted as today.
- How the result and the records are read: the attester's stand-in, as today.
- An output dispute: a challenger posts a trace, and a fault proof of it dismisses the
  challenge. `submitFaultProof` and the rule it applies are as they are.
- What follows a claim. There is no clock today and this adds none.

## The adapters

| A contract needs | The adapter | Where |
| --- | --- | --- |
| Raster's header: the structure digest, each input's length and root, the result, the checkpoints root | A reader of the header's encoding (postcard). One pass over about 25 inputs for one inference | Solidity, new |
| A checkpoint under the checkpoints root | A reader of Raster's checkpoint leaf, and Raster's rule for a tree's inner nodes | Solidity, in place of IWEBS's own leaf and root |
| What a wiring proof says | A reader of the check's journal, written the way the fault proof's is | Solidity, beside `RasterJournal.sol` |
| One proof per call | Raster's check proof wrapped to Groth16. Raster's own wrapping takes only a fault proof, so IWEBS calls RISC Zero's compression itself | `blockchain/host` |
| The wiring proof itself | `raster_prover::pipeline_check::prove_check`, given the structure IWEBS already builds from the manifest | `blockchain/host` |

The contract pins one more program id at deployment: Raster's `pipeline_check`.

## What a contract holds and checks

**A procedure registers** its structure digest, and for each input the model's import gives
(the model's files and the constants) its name, length and root. The per-program input rules
leave the registry. The programs' names stay, because the reading of records asks which
program a stage ran.

**A claim submits** Raster's header. The contract checks:

- the structure digest is the procedure's;
- each input the import gives has the registered length and root;
- every other input is one the claim posted. Today that is a fault found later at a
  checkpoint (`NotAPostedValue`). Here it is a check at submission;
- the records the claim states are of the header's checkpoints root, as today they are of
  IWEBS's own;
- the blobs hold the claim, as today.

The claim's id is the hash of the header.

**A wiring fault** is one call with one proof: `voidClaim` takes a wrapped check proof whose
journal names this claim and its structure and states a fault. The claim is void at once. The
five faults of today's `voidClaim` go.

**A challenge of an output** opens the checkpoint under Raster's root and is admitted as
today.

**Raster's unproven challenges are not taken.** Raster also lets a challenger dispute a
stage's wiring with no proof, which condemns the claim if nobody answers in time. That needs
a clock. A challenger here proves the fault.

## What goes

- The link rules in `blockchain/rules/src/checks/checkpoints.rs`, and their copy in
  `IwebsClaims.sol`.
- The input rules in the registry and their encodings, in Rust and in `IwebsEncoding.sol`.
- `InputManifest.sol`, which only `voidClaim` reads an input manifest with.
- IWEBS's checkpoint list as the claim, its root, and `input_sources`.
- The replay of a rearranged claim as the way a wiring lie is found
  (`blockchain/host/src/arrangement.rs`). It stays only if a test still wants it.
- The contract pins (`contract_pins.json`), replaced by the structure digest and the roots.

`blockchain/rules/src/checks/stage_dispute.rs` stays. It is the rule `submitFaultProof`
applies, and it goes only with [Raster's defence proof](#later-rasters-defence-proof).

## What it costs

- **A wiring fault needs a proof.** Today a challenger sends one transaction with an opened
  checkpoint. Here the challenger proves a check and wraps the proof, which needs a prover
  and Docker. Raster measures the check at about 18.5 million cycles for a pipeline of 1,420
  stages. It has not been run from IWEBS, and the wrapped proof has not been made.
- **The adapters read Rust encodings.** A change in Raster to the header, the leaf or the
  journal breaks them. `RASTER_REVISION` makes such a change a deliberate step.
- **Every procedure id changes**, and the contracts are deployed again.

## Steps

Each step ends with every tier passing.

1. **The runner writes Raster's claim on every run.** `raster_claim` already builds it for a
   stage replay. The parity gate holds it to the one Raster writes, byte for byte. The claim
   is posted beside today's checkpoint list.
2. **The wiring proof, off the blockchains.** `iwebs claim audit` judges a claim with
   Raster's checks. A new command proves the first fault and wraps the proof. The rearranged
   lies are found this way, on the small model. This step measures the cost above.
3. **The contracts.** The three readers, the registry's new contents, `submitClaim` on the
   header, `voidClaim` on a proof. One kept wiring proof for the contracts' own tests, as
   `fault_proof.json` is kept.
4. **What goes, goes.**

Steps 1 and 2 change no contract and can be judged on their own.

## Later: Raster's defence proof

Raster's defence wraps the fault proof together with a proof that the stage's wiring is
right, and has a second outcome: the challenger's trace is honest and ends in another output
than the challenger stated. Taking it would close
[a true trace with a false label](../protocol/open.md) and let `stage_dispute.rs` go. It is
three proofs wrapped as one, which costs more to make. It is not part of the steps above.

## Open

- **Who signs that the run's inputs are posted.** The header holds one root per run input. The
  attester would sign, for a claim, the roots whose every value it found in the blobs.
  Whether that is one more line of what the attester signs today, or a new shape, is not
  decided.
- **Two commitments to one output** is as before: Raster's leaf holds both, and its wiring
  check reads one while a dispute reads the other.
- **Short stages** are as before.
- **A consensus or a relay** has two inferences in one structure, so about twice the inputs
  in its header. The header reader's cost on those has to be measured.

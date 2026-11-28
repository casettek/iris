# Raster's claim on the blockchains, read by adapters in IWEBS

Proposed November 28, 2026, and taken the same day: IWEBS adopts Raster's rules for how a
pipeline is wired in place of its own. Nothing here is built yet. It replaces step 3 of
[Following Raster's pipeline structure commitment](raster-pipeline-structure.md).

Two conditions hold the design:

- **No lie becomes harder to catch.** What a claim states to a contract stays as it is, and
  every wrong claim a contract voids today is voided after.
- **The simplest way that does it.** Raster's own commands and proofs are used as they are.
  IWEBS writes only what a contract needs in order to read them.

## Goal

**Raster judges how a claim's stages are wired, by its proof. IWEBS judges only what Raster
cannot see: that a claim's data is posted, and that a stage's input list can be read. Raster
does not change.**

Raster does not concern itself with blockchains. What a contract needs in order to read
Raster's claim and check Raster's proof is IWEBS's to write, as adapters.
`RasterJournal.sol` already is one, for the fault proof.

## What a claim states

Unchanged, with the same checks when it is submitted: the procedure, the hash of the input
text, the source and its record, the relays, each inference's output text with its record and
result, the consensus, and the blobs with the attester's signature.

What changes is the commitment under it. Today a claim carries a root of IWEBS's own making
over its checkpoints. After, it carries Raster's header: the structure digest, a root for
each run input, the result, and Raster's root over the checkpoints.

## What catches each wrong claim

| The claim | Today | After |
| --- | --- | --- |
| A stage's output is not what its program gives | A challenger posts a trace. Only a fault proof dismisses it | The same |
| A stage ran a program the procedure does not have | A contract rule | Raster's proof |
| An input is not the output of an earlier stage | A contract rule | Raster's proof |
| An input is not the model's | A contract rule: it must be one of the commitments the procedure pins | The header's root for that input must be the one the procedure registers, checked at submission. Raster's proof shows a stage that loaded another value |
| An input is another allowed value: another layer's weights, another range's marks | The rules pass it. A replay and a challenge of the output show it | Raster's proof. Raster pins which value, not a set |
| The list of stages is not the pipeline's | Nothing on a blockchain shows it | Raster's proof |
| A run input was not posted | A contract rule | A contract rule, kept |
| A stage's input list cannot be read | A contract rule | A contract rule, kept |

The last two stay because Raster's proof cannot make them.

- **Posted.** Raster does not know what is on Celestia. The rule today compares the value a
  stage loaded with the values the blobs hold. After, it compares a value under one of the
  header's input roots with them. Raster's proof ties the stage to that value, so the two
  together say what the rule says today. The attester signs what it signs today.
- **Readable.** Raster's wiring proof and its fault proof both begin from its authorization
  program reading the stage's input list. That program stops on a list it cannot read, and
  then there is no proof of anything about the stage. So such a claim has to be void by
  rule, as it is today.

## On the blockchains

**A procedure registers** its structure digest and, for each input the model's import gives,
its name, length and root. The per-program input rules leave the registry. The programs'
names stay: the reading of records asks which program a stage ran.

**A claim submits** the fields of Raster's header. The contract encodes them as Raster does
and hashes them, which gives Raster's claim digest, and checks:

- the structure digest is the procedure's;
- each input the procedure registers has that length and root;
- the records the claim states are of the header's checkpoints root, as today they are of
  IWEBS's own.

The claim's id is made as it is today. The claim digest is held beside it.

**A claim is voided** in one of three ways. Anyone may do it.

- **A wiring proof.** One proof of Raster's check program, wrapped for a contract. The
  contract checks the proof, that it states a fault, and that it names this claim's digest.
  It does not read which fault.
- **An input not posted.** A value opened under one of the header's input roots, of an input
  the procedure does not register, that none of the claim's blobs holds.
- **An input list not readable.** A stage's checkpoint opened under the header's checkpoints
  root, and the bytes its input list commits to, which are not a list in the one form a
  list has.

**A challenge of an output** opens the checkpoint under Raster's root. The rest is as today:
the trace, the fault proof that dismisses it, and the rule `submitFaultProof` applies.

**A challenge with no proof is not taken.** Raster also lets a challenger dispute a stage's
wiring with nothing but the claim, which condemns the claim if nobody answers in time. That
needs a clock, and there is none. A challenger here proves the fault.

## Off the blockchains

Raster's commands do the work, on a run directory that holds Raster's claim:

- `cargo raster pipeline audit` judges every stage and the pipeline, with no proof.
- `cargo raster pipeline challenge --prove` finds the first fault and proves it.

A stage replay already writes Raster's claim into a directory for one stage. The runner
writes it for every run. IWEBS adds one thing: the proof wrapped for a contract, with RISC
Zero's own compression. Raster's wrapping takes only a fault proof.

## The adapters

| A contract needs | The adapter |
| --- | --- |
| Raster's claim digest from the header's fields | The header's encoding, written in Solidity. `IwebsEncoding.sol` already writes Raster's trace header this way |
| A checkpoint under the checkpoints root, and a value under an input root | Raster's checkpoint leaf, its input leaf, and its rule for a tree. In place of IWEBS's own leaf and root |
| That a wiring proof states a fault of this claim | The first words of the check's journal, beside `RasterJournal.sol` |
| One proof in a call | The wrapping, in `blockchain/host` |

The claims contract pins one more program id when it is deployed: Raster's check program.

## What goes

- The link rules in `blockchain/rules/src/checks/checkpoints.rs`, and their copy in
  `IwebsClaims.sol`: the program rule, the earlier-output rule and the pinned-value rule.
- The input rules in the registry and their encodings, in Rust and in Solidity.
- IWEBS's checkpoint list as the claim, its root, and `input_sources`.
- The contract pins (`contract_pins.json`). The structure digest and the roots replace them.
- The replay of a rearranged claim as the way a wiring lie is found
  (`blockchain/host/src/arrangement.rs`). It stays only if a test still wants it.

What stays of IWEBS's own: `InputManifest.sol`, for the readable rule;
`blockchain/rules/src/checks/stage_dispute.rs`, which is the rule `submitFaultProof` applies.

## What it costs

- **A wiring fault needs a proof.** Today a challenger sends one transaction. After, the
  challenger proves two programs, Raster's authorization program and its check program, and
  wraps the result, which needs a prover and Docker. Raster measures the check at about 18.5
  million cycles for a pipeline of 1,420 stages. Step 2 measures it here.
- **The adapters follow Raster's encodings.** A change in Raster to the header, a leaf or
  the journal breaks them. `RASTER_REVISION` makes such a change a deliberate step.
- **Every procedure id changes**, and the contracts are deployed again.

## Steps

Each step ends with every tier passing.

1. **Raster's claim in every run directory.** The parity gate holds it to the one Raster
   writes, byte for byte. `iwebs claim audit` is Raster's audit.
2. **The wiring proof, off the blockchains.** Raster's command proves the first fault, and
   IWEBS wraps the proof. This step is the test of the first condition: every wrong claim
   the blockchain tier voids today is found here, on the small model, before a contract is
   touched. It also measures the cost.
3. **The contracts.** The registry's new contents, the claim on the header, the three ways a
   claim is voided, and the adapters. One kept wiring proof for the contracts' own tests, as
   `fault_proof.json` is kept.
4. **What goes, goes.**

Steps 1 and 2 change no contract.

## Later: Raster's defence proof

Raster's defence wraps the fault proof together with a proof that the stage's wiring is
right, and has a second outcome: the challenger's trace is honest and ends in another output
than the challenger stated. Taking it would close
[a true trace with a false label](../protocol/open.md) and let `stage_dispute.rs` go. It is
three proofs wrapped as one. It is not part of the steps above.

## Open

- **Two commitments to one output** is as before: Raster's leaf holds both, its wiring check
  reads one and a dispute reads the other.
- **Short stages** are as before.
- **A consensus or a relay** has two inferences in one structure, so about twice the inputs
  in its header. What the header costs a contract on those has to be measured.

# Raster's claim on the blockchains, read by adapters in IWEBS

Proposed November 28, 2026, and taken the same day: IWEBS adopts Raster's rules for how a
pipeline is wired in place of its own. Steps 1 and 2 are built, and no contract has changed
yet. It replaces step 3 of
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
| The check a claim's record is read from is not the one the result stage read | A contract rule: the input is not an earlier stage's output | A contract rule, kept for that one input |

The last three stay because Raster's proof cannot make them.

- **Posted.** Raster does not know what is on Celestia. The rule today compares the value a
  stage loaded with the values the blobs hold. After, it compares a value under one of the
  header's input roots with them. Raster's proof ties the stage to that value, so the two
  together say what the rule says today. The attester signs what it signs today.
- **Readable.** Raster's wiring proof and its fault proof both begin from its authorization
  program reading the stage's input list. That program stops on a list it cannot read, and
  then there is no proof of anything about the stage. So such a claim has to be void by
  rule, as it is today.
- **The check a record is read from.** A checkpoint of IWEBS names the earlier stage each
  input came from. Raster's does not: the structure says it. A contract reads one such
  pointer itself, when it takes a claim's record from the check the result stage read, and
  it cannot expand a structure to find that stage. The result stage is too short to be
  disputed, so the pointer has to be held to something. The rule stays for it: the stage a
  claim names as that check must be the one whose output the result stage loaded. Raster's
  proof says the result stage loaded what the structure gives it, so the two together say
  what the rule says today.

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

**A claim is voided** in one of four ways. Anyone may do it.

- **A wiring proof.** One proof of Raster's check program, wrapped for a contract. The
  contract checks the proof, that it states a fault, and that it names this claim's digest.
  It does not read which fault.
- **An input not posted.** A value opened under one of the header's input roots, of an input
  the procedure does not register, that none of the claim's blobs holds.
- **An input list not readable.** A stage's checkpoint opened under the header's checkpoints
  root, and the bytes its input list commits to, which are not a list in the one form a
  list has.
- **A record read from another check.** The result stage's checkpoint and its input list, and
  the checkpoint the claim's records name for one of its inputs, whose output is not what
  the list holds for that input.

A contract holds Raster's claim digest and the digest of the claim's stated records. Whoever
voids a claim presents the header or the records again, and they are held to those.

**A challenge of an output** opens the checkpoint under Raster's root. The rest is as today:
the trace, the fault proof that dismisses it, and the rule `submitFaultProof` applies.

**A challenge with no proof is not taken.** Raster also lets a challenger dispute a stage's
wiring with nothing but the claim, which condemns the claim if nobody answers in time. That
needs a clock, and there is none. A challenger here proves the fault.

## Off the blockchains

Raster's own functions do the work: `check_pipeline` and `check_stage` judge a claim with no
proof, and `prove_check` proves the first fault. `blockchain/host/src/wiring.rs` gives them a
fetched claim and nothing else. `iwebs challenge build --submission` prints what they find,
and with `--prove-wiring` proves it.

Raster's commands are not used. `cargo raster pipeline audit` reads every stage's output,
and `pipeline challenge` runs the stages again when the wiring is right. A challenger of a
posted claim has neither the outputs nor a reason to run anything for this.

IWEBS adds one thing: the proof wrapped for a contract, with RISC Zero's own compression.
Raster's wrapping takes only a fault proof.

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
  `IwebsClaims.sol`: the program rule, the pinned-value rule, and the earlier-output rule
  for every input but the one a record is read through.
- The input rules in the registry and their encodings, in Rust and in Solidity.
- IWEBS's own hash of a checkpoint and its own root over them. The checkpoint list stays as
  a file, and its `input_sources` are no longer committed to.
- The contract pins (`contract_pins.json`). The structure digest and the roots replace them.
- The replay of a rearranged claim as the way a wiring lie is found
  (`blockchain/host/src/arrangement.rs`). It stays only if a test still wants it.

What stays of IWEBS's own: `InputManifest.sol`, for the readable rule;
`blockchain/rules/src/checks/stage_dispute.rs`, which is the rule `submitFaultProof` applies.

## What it costs

- **A wiring fault needs a proof.** Today a challenger sends one transaction. After, the
  challenger proves two programs, Raster's authorization program and its check program, and
  wraps the result, which needs a prover and Docker. On the small test model, with 87
  checkpoints, finding the fault, proving it and wrapping the proof took 38 seconds, and the
  proof is 256 bytes. Raster measures the check at about 18.5 million cycles for a pipeline
  of 1,420 stages. No proof of a real model's claim has been made.
- **The adapters follow Raster's encodings.** A change in Raster to the header, a leaf or
  the journal breaks them. `RASTER_REVISION` makes such a change a deliberate step.
- **Every procedure id changes**, and the contracts are deployed again.

## Steps

Each step ends with every tier passing.

1. **Raster's checks on a fetched claim.** Built. A challenger's build makes Raster's claim
   from the claim's checkpoints and the pipeline prepared from its posted inputs, and says
   what Raster's checks find.
2. **The wiring proof, off the blockchains.** Built. This step was the test of the first
   condition, before a contract is touched. The parity gate makes eight claims that are
   wired wrongly: a program outside the approved set, an input that is not its producer's
   output, one that is not the model's, one that was not posted, and the four values in
   another place. Raster's checks find each at the checkpoint that lies, on both model
   families, and find nothing in the two claims that lie only about an output.
3. **The contracts.** The registry's new contents, the claim on the header, the four ways a
   claim is voided, and the adapters. One kept wiring proof for the contracts' own tests, as
   `fault_proof.json` is kept.
4. **What goes, goes.**

Steps 1 and 2 change no contract.

**The Groth16 wrap is RISC Zero's Docker one.** The host build turned on all of
`risc0-zkvm`'s `cuda`, which replaces that wrapper with a native one that needs a component
this machine does not have. Raster leaves it off and names the provers one by one. The host
build now takes Raster's `cuda` alone.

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

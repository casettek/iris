# Raster's claim on the blockchains, read by adapters in IWEBS

Proposed and taken November 28, 2026: IWEBS adopts Raster's rules for how a pipeline is wired
in place of its own. All four steps are built. It replaces step 3 of
[Following Raster's pipeline structure commitment](raster-pipeline-structure.md).

Two conditions hold the design:

- **No lie becomes harder to catch.** What a claim states to a contract stays as it is, and
  every wrong claim a contract voided before is voided or refused after.
- **The simplest way that does it.** Raster's own functions and proofs are used as they are.
  IWEBS writes only what a contract needs in order to use them.

## Goal

**Raster judges how a claim's stages are wired, by its proof. IWEBS judges only what Raster
cannot see. Raster does not change.**

Raster does not concern itself with blockchains. What a contract needs in order to make
Raster's claim and check Raster's proof is IWEBS's to write, as adapters.
`RasterJournal.sol` already was one, for the fault proof.

## What a claim states

Unchanged, with the same checks when it is submitted: the procedure, the hash of the input
text, the source and its record, the relays, each inference's output text with its record and
result, the consensus, and the blobs with the attester's signature.

What changed is the commitment under it. A claim carried a root of IWEBS's own making over
its checkpoints. It now carries Raster's root over them, and a contract makes Raster's header
over that.

## What catches each wrong claim

| The claim | Before | Now |
| --- | --- | --- |
| A stage's output is not what its program gives | A challenger posts a trace. Only a fault proof dismisses it | The same |
| A stage ran a program the procedure does not have | A contract rule | Raster's proof |
| An input is not the output of an earlier stage | A contract rule | Raster's proof |
| An input is not the model's | A contract rule: one of the commitments the procedure pins | The header holds the procedure's own root for that input, so the claim cannot state another. Raster's proof shows a stage that loaded another value |
| An input is another allowed value: another layer's weights, another range's marks | The rules passed it. A replay and a challenge of the output showed it | Raster's proof. Raster pins which value, not a set |
| The list of stages is not the pipeline's | Nothing on a blockchain showed it | Raster's proof |
| A run input was not posted | A contract rule, shown after | The header is made over posted values only, so the claim cannot state one. Raster's proof shows a stage that loaded another value |
| A stage's input list cannot be read | A contract rule | A contract rule, kept |
| The check a claim's record is read from is not the one the result stage read | A contract rule: the input is not an earlier stage's output | A contract rule, kept for that one input |

The last two stay because Raster's proof cannot make them.

- **Readable.** Raster's wiring proof and its fault proof both begin from its authorization
  program reading the stage's input list. That program stops on a list it cannot read, and
  then there is no proof of anything about the stage. So such a claim is void by rule.
- **The check a record is read from.** A checkpoint of IWEBS named the earlier stage each
  input came from. Raster's does not: the structure says it. A contract reads one such
  pointer itself, when it takes a claim's record from the check the result stage read, and
  it cannot expand a structure to find that stage. The result stage is too short to be
  disputed, so the pointer has to be held to something. The rule stays for it: the stage a
  claim names as that check must be the one whose output the result stage loaded. Raster's
  proof says the result stage loaded what the structure gives it, so the two together say
  what the rule said before.

## A contract makes the header

The first design had a claim submit Raster's header and a contract check it. That is not
enough. Raster's check opens a value under each of the header's input roots, so whoever
proves a fault has to know every value under them. A claimer that states its own roots is
the only one who does, and a stage wired to a value nobody else knows could not be proven
wrong.

So a claim states no header. A contract makes it:

| Part of the header | Where a contract takes it from |
| --- | --- |
| The structure digest | The procedure |
| An input the import gives | The procedure, which registers its name, length and root |
| Any other input | The values the claim names among the run inputs it posted |
| The result stage and its outputs | The claim. Raster's proof shows a wrong one |
| The checkpoint count and root | The claim, as before |

Everything under the header is then something a challenger holds: the import, the posted
run inputs, and the posted checkpoint list. That a run input is posted is no longer a fault
shown after: a claim cannot state one that is not.

## On the blockchains

**A procedure registers** its structure digest and, for each input the model's import gives,
its name, length and root. The per-program input rules left the registry and the procedure's
id. The programs' names stay: the reading of records asks which program a stage ran.

The structure depends on whether the procedure requires a source, since a run with none has
no source stage. So it is made where the procedure is, from the pipeline its runs are made
of, and not in the pins an import writes.

**A claim** names every run input, and for a run's own, where each of its values is among
the run inputs it posted. The contract makes the header, keeps its hash, which is Raster's
claim digest, and keeps the digest of the records the claim stated. The claim's id is made
as before.

**A claim is voided** in one of three ways, in one call. Anyone may do it.

- **A wiring proof.** One proof of Raster's check program, wrapped for a contract. The
  contract checks the proof, that it states a fault, that it names this claim's digest, and
  that a stage's input list was read by Raster's authorization program. It does not read
  which fault.
- **An input list not readable.** A stage's checkpoint opened under the claim's root, and
  the bytes its input list commits to, which are not a list in the one form a list has.
- **A record read from another check.** The result stage's checkpoint and its input list, and
  the checkpoint the claim's records name for one of its inputs, whose output is not what
  the list holds for that input.

**A challenge of an output** opens the checkpoint under Raster's root. The rest is as
before: the trace, the fault proof that dismisses it, and the rule `submitFaultProof`
applies.

**A challenge with no proof is not taken.** Raster also lets a challenger dispute a stage's
wiring with nothing but the claim, which condemns the claim if nobody answers in time. That
needs a clock, and there is none. A challenger here proves the fault.

## Off the blockchains

Raster's own functions do the work: `check_pipeline` and `check_stage` judge a claim with no
proof, and `prove_check` proves the first fault. `blockchain/host/src/wiring.rs` gives them a
fetched claim, as a contract holds it, and nothing else. `iwebs challenge build --submission`
prints what they find, and with `--prove-wiring` proves it.

Raster's commands are not used. `cargo raster pipeline audit` reads every stage's output,
and `pipeline challenge` runs the stages again when the wiring is right. A challenger of a
posted claim has neither the outputs nor a reason to run anything for this.

IWEBS adds one thing: the proof wrapped for a contract, with RISC Zero's own compression.
Raster's wrapping takes only a fault proof. The wrap is RISC Zero's Docker one, as Raster's
is: the host build takes Raster's `cuda` alone, since all of `risc0-zkvm`'s replaces that
wrapper with a native one.

## The adapters

| A contract needs | The adapter |
| --- | --- |
| Raster's claim digest | `RasterClaim.sol` writes the header's encoding from the procedure and the posted values. `IwebsEncoding.sol` already wrote Raster's trace header this way |
| A checkpoint under the checkpoints root, and a run input's root | Raster's checkpoint leaf, its input leaf and its rule for a tree, in `RasterClaim.sol`. In place of IWEBS's own leaf and root |
| That a wiring proof states a fault of this claim | `RasterJournal.readCheck` walks the check's journal |
| One proof in a call | The wrapping, in `blockchain/host/src/wiring.rs` |

The claims contract pins one more program id when it is deployed: Raster's check program.

## What went

Gone:

- The link rules in `blockchain/rules/src/checks/checkpoints.rs` and their copy in
  `IwebsClaims.sol`: the program rule, the pinned-value rule, the posted-value rule, and the
  earlier-output rule for every input but the one a record is read through.
- The input rules in the registry, in a procedure's id and in the pins, in Rust and in
  Solidity.
- IWEBS's own hash of a checkpoint and its own root over them. The checkpoint list stays as
  a file, and its `input_sources` are no longer committed to.

Gone with step 4:

- `challenge build` ends at a wiring fault. It went on to run and replay the claim as its
  checkpoints arranged it. `blockchain/host/src/arrangement.rs`, which bound every stage to
  what its checkpoint named, went with that, and so did the expanded stages and the claimed
  producers it read in `procedure/pipeline`. A claim that passes Raster's checks gives every
  stage what the pipeline gives it, so the run prepared from its posted inputs is the run to
  compare.
- IWEBS's own tree in `procedure_definition::encoding`, which nothing called.

`InputManifest.sol` stays, for the readable rule, and
`blockchain/rules/src/checks/stage_dispute.rs`, which is the rule `submitFaultProof`
applies.

## What it costs

- **A wiring fault needs a proof.** Before, a challenger sent one transaction. Now the
  challenger proves two programs, Raster's authorization program and its check program, and
  wraps the result, which needs a prover and Docker. On the small test models, with 87 and
  262 checkpoints, finding the fault, proving it and wrapping the proof takes 22 to 42
  seconds. The proof is 256 bytes, and a contract takes it for about 380,000 gas. Raster
  measures the check at about 18.5 million cycles for a pipeline of 1,420 stages. The proof
  opens a few checkpoints of the list and reads one stage's input list, and nothing of the
  model: of a claim of gemma E2B on a short prompt, with 146 checkpoints, it took 35
  seconds, and the contract took it for the same gas.
- **A claim costs more to submit.** The small model's claim takes about 1,181,000 gas, and
  a relay's, with twice the inputs, about 2,300,000.
- **The adapters follow Raster's encodings.** A change in Raster to the header, a leaf or
  the journal breaks them. `RASTER_REVISION` makes such a change a deliberate step.
- **Every procedure id changed**, the contracts are deployed again, and an import's pins are
  written again (`iwebs claim pins`).
- **The claims contract is 138 bytes under the size a contract may be.**

## Steps

1. **Raster's checks on a fetched claim.** Built.
2. **The wiring proof, off the blockchains.** Built. This step was the test of the first
   condition, before a contract was touched. The parity gate makes eight claims that are
   wired wrongly: a program outside the approved set, an input that is not its producer's
   output, one that is not the model's, one that was not posted, and the four values in
   another place. Raster's checks find each at the checkpoint that lies, on both model
   families, and find nothing in the two claims that lie only about an output.
3. **The contracts.** Built. The blockchain tier takes five such claims of the small model
   and one of a relay through the contracts: each is accepted, Raster's proof of it is made,
   and the contract voids it on the proof. The contracts' own tests hold a kept proof
   (`wiring_proof.json`) and the two rules a contract judges itself.
4. **What was left to go.** Built. The parity gate holds `challenge build` to ending at
   each of the eight wiring faults with no stage run, and the blockchain tier to proving
   six of them from there, and a seventh of its own: a stage left out.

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

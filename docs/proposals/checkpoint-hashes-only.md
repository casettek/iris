# A claim posts only its checkpoint hashes

Proposed November 29, 2026, taken that day, and built: the challenge and the three ways to
dismiss one, and the blob, which holds a claim's run inputs and the hashes of its checkpoints
and nothing else of them ([what is built](#what-is-built)). It follows
[Raster's claim on the blockchains](raster-claim-adapters.md) and keeps its two conditions:

- **No lie becomes harder to catch.** What a claim states to a contract stays as it is.
- **The simplest way that does it.** Raster's functions and proofs are used as they are.
  Raster does not change.

## Goal

**A claim posts its run's inputs and one hash for each checkpoint to Celestia. It posts
neither its checkpoint list nor any stage's input list. Every challenge is of one kind: the
challenger gives its own checkpoint of a stage, and the claimer refutes it.**

| Part | Today | Proposed | E2B, 146 checkpoints |
| --- | --- | --- | --- |
| The run's inputs | Posted | Posted | a few hundred bytes |
| The checkpoint hashes | Posted | Posted | 9.5 KB |
| The checkpoint list | Posted | Not posted | 70 KB |
| Every stage's input list | Posted | Not posted | 102 KB |

For its checkpoints that claim posts 9.5 KB where it posts 182 KB today.

## Why the hashes are enough

A challenger runs the whole pipeline on the claim's posted inputs, because a stage's inputs
are earlier stages' outputs and those are never posted. Its run makes every checkpoint and
every input list. It already finds where a claim is wrong by comparing hashes, not lists.

- **Where a posted hash is the challenger's own**, the claim's checkpoint and input list are
  the challenger's own.
- **Where a posted hash is not the challenger's own**, the challenger cannot see what the
  claim's checkpoint says, and does not need to. It has the right one.

A challenger cannot tell from a hash whether a stage was linked wrongly or executed wrongly.
So it does not say which. It gives its own checkpoint, and the claimer has to refute it.

## One kind of challenge

A challenge names a claim and the first stage whose posted hash is not the challenger's own.
It gives:

- **the challenger's checkpoint** of that stage. A contract holds that its hash is not the
  one the claim has at that place;
- **the bytes of its input list**, which hash to that checkpoint's input commitment;
- **its fingerprint**: the trace of its run of the stage, posted to Celestia as today.

It carries no proof. What it says is: built on the claim's own earlier checkpoints, this is
the stage's right checkpoint, and the claim's is another.

## Three ways to dismiss it

Anyone may dismiss a challenge, in one of three ways:

1. **Its execution is wrong.** A fault proof of the fingerprint, as today, held to the
   challenger's program and input list.
2. **Its linking is wrong.** Raster's proof that the challenger's checkpoint ran another
   program or loaded a wrong input. It is the proof a challenger makes of a claim today:
   the same program, in the same mode, wrapped the same way. It is made of the claim's
   header with that one hash swapped for the challenger's, and a contract makes the swapped
   root from the path the challenge gave.
3. **There is no dispute.** The claim's own checkpoint and input list are shown, and its
   outputs are the challenger's. This carries no proof. It answers a challenger whose
   checkpoint is right and differs from the claim's only in the stage's label, which a hash
   covers and Raster does not judge.

A challenge nothing dismisses stands, as one does today.

## What stays

A claim is still void at once, with nothing to answer, where a challenger sees the fault
without the claimer's hidden checkpoint:

- **A wrong count of stages, or a result that is not the result stage's**, by Raster's
  proof, when the hashes it reads are the challenger's own.
- **The record read from another check**, by the contract rule.
- **A checkpoint that was shown** (the third way above) and is linked wrongly or has a list
  that cannot be read, by Raster's proof or the contract rule, as today.

## A stage too short to dispute

A contract refuses a fingerprint under a set length, because no fault proof can be made of
one. The result stage is that short today. Such a stage is not challenged, as before. That
now covers one that is linked wrongly, where a wiring proof voided it before. Nothing is
built for it here: short stages are being worked on apart from this.

## What catches each wrong claim

| The claim | Today | Proposed |
| --- | --- | --- |
| A stage's output is not what its program gives | A challenge. Only a fault proof dismisses it | A challenge. Nothing dismisses it |
| A stage ran another program, or loaded a wrong input | Raster's proof, void at once | A challenge. Nothing dismisses it |
| A stage's input list cannot be read | A contract rule, void at once | A challenge. Nothing dismisses it |
| The count of stages is not the pipeline's | Raster's proof, void at once | The same |
| The result is not the result stage's | Raster's proof, void at once | The same |
| The check a record is read from is not the one the result stage read | A contract rule, void at once | The same |
| A short stage linked wrongly | Raster's proof, void at once | Not challenged, until short stages can be |

## What it costs

- **A wrongly linked stage is no longer void at once.** It is a challenge nothing dismisses,
  as a wrongly executed one is today. What closes such a challenge is not built
  ([what is open](../protocol/open.md)), so until it is, that claim stands challenged where
  today it is void.
- **A contract reads which fault a linking proof states.** It did not before. The proof has
  to be of the challenged stage's program or inputs, and no other fault of the swapped
  header.
- **A contract keeps one more hash for each claim**: of its header up to the checkpoints
  root, which the header with one checkpoint swapped starts with too. A dismissal gives
  those bytes.
- **The claims contract was 138 bytes from the size a contract may be.** A challenge's
  checks and each dismissal's are in a library linked into it.
- **A false challenge costs what it does today**: the challenger posts a trace, and an
  honest claimer answers with a proof or a showing. There are no bonds.
- **The host code that reads a fetched list** changes: `claim fetch`, `challenge build`,
  `wiring.rs`, the audit, and the backend's measured numbers.

## The records a claim states

The attester reads the records a claim must state from the outputs of its last stage and of
the checks that stage read, and holds each output to the checkpoint list. With no list
posted, the claimer gives those few checkpoints beside the outputs it already gives, not
posted, and the attester holds each to its posted hash.

## What is built

The order changed in building. The challenge and its dismissals are one piece, since the
rules, the contracts and the tests of them stand or fall together, and the blob is the other.

1. **The challenge and the three dismissals. Built.**
   - The rules: `admit_challenge`, `linking_proof_dismisses`, `showing_dismisses` and
     `dismissal` in `blockchain/rules/src/checks/checkpoints.rs`.
   - The contracts: a linked library, `IwebsChallenge.sol`, holds a challenge's checks and
     each dismissal's. `IwebsClaims` gained `dismissChallenge` and went from 138 bytes of
     room to 3,477. A claim's record keeps the hash of its header's start, so that the header
     with one checkpoint swapped is made from the start a dismissal gives and the root kept
     with the challenge.
   - The host: `challenge build` reads the claim's hashes and no checkpoint of it,
     `challenge answer` says which way dismisses a challenge and makes the linking proof, and
     `challenge build --shown` gives Raster's checks a checkpoint that was shown.
   - The tests: the parity gate challenges each lying claim with the challenger's own
     checkpoint and holds what its defender could answer. The blockchain tier takes five
     linking lies through a challenge, a showing and the void by Raster's proof, and an honest
     claim through a dismissal by a linking proof and one by a showing.
2. **The list and the input lists leave the blob. Built.**
   - The blob (`iris/blob/v5`) holds the hashes alone. The small model's claim of 87
     checkpoints posts 5,960 bytes where it posted 114,068.
   - The attester reads a claim's records from the few checkpoints and outputs the claimer
     gives it, and holds each checkpoint to the hash posted for its position.
   - `claim fetch` writes the hashes and no checkpoint. `iwebs claim audit --checkpoints
     <dir>` asks a contract's own rules of the checkpoints that are known: a challenger's
     own, where their hashes are the claim's, or what a defender showed.
   - No contract changed in this step.
   - Not done: the backend's measured numbers, which read the old parts of a blob.

**What was found in building:**

- **A record read from another check is no longer caught on the small model.** The rule
  needs the claim's last checkpoint and the one its records name, and with no list posted a
  challenger has neither: in this lie both differ from its own. The forged check stage is
  challenged by a replay where it is long enough, as on a real model. On the small model it
  is too short, so the lie stands there. It is the short-stage gap again.

- **A lie about a stage's linking that keeps the honest output is shown, then voided.** The
  claim's checkpoint has the challenger's outputs, so its defender can dismiss the challenge
  by showing it. The checkpoint shown is then linked wrongly for anyone to prove, and
  `voidClaim` takes that proof as it did. Every such lie in the tests ends void, as before.
- **A challenge costs more to admit**: about 770,000 to 870,000 gas on the small model's
  claims, where it was about 278,000 on another claim before. A contract reads the
  challenger's input list when the challenge arrives.
- **A dismissal's cost**: about 412,000 gas on a linking proof, which took 18 seconds to
  find, prove and wrap, and about 119,000 gas by a showing.

## Not in this proposal

- **The hashes off Celestia too**, with only their root on the EVM chain. A challenger would
  then know a claim is wrong and not where.
- **The hashes as 32 bytes each.** They are lines of hex today. It would halve them.
- **Raster's defence proof.** As in [the note it follows](raster-claim-adapters.md).

## Open

- **What closes a challenge nothing dismisses.** It is open today, and this proposal puts
  wrongly linked stages behind it.
- **More than one right checkpoint for a stage.** A hash covers the stage's label, which
  Raster does not judge. A showing answers a challenge that gives such a checkpoint. Whether
  a claim that states one should be refused is not looked into.

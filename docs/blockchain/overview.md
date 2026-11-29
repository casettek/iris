# Blockchain: Celestia and the EVM contracts

A claim's data goes to Celestia, and the claim itself to a contract on an EVM
blockchain. This page says what IWEBS does on each, what the contracts check, and
which parts are still a trusted host in place of a proof.

What is built: a claim arrives and is accepted or refused, a claim with a
fault a contract can read is void on the spot, a challenge arrives and is
admitted or refused, and a fault proof dismisses a challenge whose trace is
wrong. What follows from any of those (clocks, bonds, finality) is not built
([what is open](../protocol/open.md)).

Both blockchains run locally from [`blockchain/devstack/`](../../blockchain/devstack/README.md).

## Who does what

| Step | Who | Command |
| --- | --- | --- |
| Build the claim and the blobs to post | IWEBS | `iwebs claim build` |
| Post the blobs to Celestia | IWEBS | `iwebs claim post` |
| Sign what each blob holds, as the attester | IWEBS, with the attester's key | `iwebs da attest` |
| Read a block's root for the relayer | IWEBS | `iwebs da block-root` |
| Write the bytes of each contract call | IWEBS | `iwebs evm procedure`, `iwebs evm claim`, `iwebs evm challenge`, `iwebs evm fault-proof` |
| Name Raster's proof programs for a deployment | IWEBS | `iwebs evm proof-programs` |
| Measure what a submission put on Celestia | IWEBS | `iwebs da contents` |
| Read a submitted claim's data back, as a challenger | IWEBS | `iwebs claim fetch` |
| Ask of a claim what no replay shows, and write the call for each fault | IWEBS | `iwebs claim audit` |
| Read a submitted challenge's trace back, as a defender | IWEBS | `iwebs challenge fetch` |
| Send the transactions, relay the roots, keep the results | the caller | `iwebs test devstack submit`, or iris-backend |

IWEBS holds no account and sends nothing to the EVM. Each command does one
thing, given the addresses it needs, and can be run again. Keys for sending,
waiting for receipts, retries and records are the caller's.

## Posting is its own step

`iwebs claim build` no longer posts. It writes the blobs beside the submission
(`posting-blob-<n>.bin`) with the outputs their proof is given
(`posting-outputs.json`), and makes every check a contract would on the claim
as it will be once they are posted. `iwebs claim post --submission <file>`
posts them and writes where they are into the submission's `availability`.
A post that fails is run again without building the claim again.

They are plain files in the claim's directory, because every subdirectory
there is a stage.

## The layer

IWEBS reaches a data-availability layer through one interface (`PostingLayer`):
post a blob, read it back, read a block's root and time. Which one is used:

1. `--da-dir <dir>`: the stand-in directory.
2. Otherwise, `IWEBS_CELESTIA_RPC=http://host:port`: a celestia-node, through
   its JSON-RPC (`blob.Submit`, `blob.Get`, `header.GetByHeight`).
3. Otherwise the default stand-in directory.

Every command that touches posted data follows that rule, including the
parity gate.

A blob is named by its height, namespace and commitment. The commitment is
Celestia's own: the blob split into 512-byte shares, a namespaced Merkle tree
over them in subtrees, and a Merkle root over the subtree roots. IWEBS computes
it itself (`blockchain_celestia::blob_commitment`), so a pointer can
be checked before anything is posted. The tests reproduce seven commitments
the local node gave.

### What a submission posts

`iwebs da contents --submission <claim or challenge submission>` reads every
blob the submission names back from the layer and says what each holds:

```json
{
  "bytes": 216927,
  "blobs": [
    {
      "height": 19220,
      "commitment": "149f...",
      "bytes": 216927,
      "framing_bytes": 57,
      "parts": [
        {
          "kind": "run_inputs",
          "bytes": 187,
          "inferences": 1,
          "values": 7,
          "text_bytes": 12,
          "marks_bytes": 27,
          "claimed_bytes": 5,
          "documents": 0,
          "document_bytes": 0,
          "other_bytes": 143
        },
        {
          "kind": "checkpoints",
          "bytes": 216683,
          "list_bytes": 11310,
          "trace_bytes": 83462,
          "input_manifests": 174,
          "input_manifest_bytes": 121555
        }
      ]
    }
  ]
}
```

`bytes` is everything posted: the whole of every blob. A part's `bytes` is
its size as the blob encodes it, and `framing_bytes` is the rest of the blob
(the magic, the submitter and the lengths), so a blob's parts and framing add
up to it. A claim posts its run's inputs (`kind: "run_inputs"`, with the text,
the token marks, the claimed ids and a source's documents each apart from the
rest) and its checkpoints: the list, the checkpoints and every input manifest.
A challenge
posts the challenger's trace of the stage (`kind: "trace_body"`).

The numbers above are a one-token claim of Gemma 4 E4B: 174 checkpoints. The
input manifests are over half of it, and the run's inputs are 187 bytes. On
the local blockchains that claim took about 1,074,000 gas to submit, and a
challenge of it, with a 38 KB trace posted, about 278,000. Both were measured
before a contract made Raster's header of a claim. With the header, the small
test model's claim of 87 checkpoints and 24 run inputs takes about 1,181,000
gas to submit, and a relay's of 262 checkpoints and 49 run inputs about
2,300,000.

## The contracts

Four contracts, in [`blockchain/contracts/src`](../../blockchain/contracts/src):

| Contract | Holds | Entry points |
| --- | --- | --- |
| `IwebsRegistry` | Each registered procedure, under its id | `register(bytes)`, by the owner |
| `DataRootOracle` | Each Celestia block's data root and time, by height | `post(height, dataRoot, time)`, by the relayer |
| `IwebsClaims` | Each accepted claim, whether a challenger showed it void, each admitted challenge, and whether a fault proof dismissed it | `submitClaim(bytes)`, `voidClaim(bytes)`, `submitChallenge(bytes)`, `submitFaultProof(bytes)` |
| `RasterVerifier` | Nothing: RISC Zero's verifier of a Groth16 proof | `verify(seal, imageId, journalDigest)`, called by `IwebsClaims` |

Three libraries are deployed beside them and linked into `IwebsClaims`, whose
own code is near the size a contract may be: `RasterClaim` writes Raster's
header, its leaves and its tree as Raster does, `RasterJournal` reads the
journals of Raster's proof programs, and `InputManifest` reads a stage's input
list.

Each entry point takes one `bytes` argument, the ABI encoding of one struct
(`IwebsTypes.sol`), and decodes it itself. IWEBS writes that encoding
(`blockchain_evm`), with its own ABI encoder: no ABI library is
involved on either side of the format.

**The registry** recomputes a procedure's id from what it is given, with
the same encoding as `Procedure::id()`, and stores it under that id. A
claim names an id; the contract judges it by what is stored there.

**A claim's id** is the SHA-256 of its ABI encoding. The contract encodes the
claim again after decoding it, so the same claim has one id however the bytes
it arrived in were laid out. `iwebs evm claim` prints the same id, and the
replay below compares the two.

### What `submitClaim` checks

In the order of `iwebs claim check`. Each error has the name of the Rust
rejection it is.

1. The procedure is registered, and the claim has the shape its procedure
   states: one inference per model, an agreement exactly when the result
   states one, and a relay record per inference a relay gives its prompt.
2. Each inference's statement is the procedure's model and parameters
   over the claimed input, or for an inference a relay gives its prompt, over
   that relay's record; its text is the one its record commits to; its record
   is valid.
3. The source record is the one the statement names and meets what the
   procedure requires; each result code is what the procedure's forms
   give the submitted text; so is the agreement.
4. Every blob is under a root the oracle holds, stays retrievable through the
   challenge period, carries the attester's signature, and names the claimer.
   Together they hold the claim's checkpoint list.
5. The records and results the blobs' proofs state are the ones the claim
   submits. The contract keeps their digest.
6. Raster's header of the claim is made (`RasterClaim.claimDigest`): of the
   procedure's structure, with each input the procedure registers as the
   procedure states it, and each other input over the values the claim names
   among the run inputs its blobs hold. A claim that names its inputs out of
   order, gives values for an input the procedure registers, leaves one of
   those out, or names a value it did not post makes no header and is refused.
   The contract keeps the header's hash, which is Raster's claim digest.

The contract recomputes every hash these checks compare: the statement, the
source record's digest, the forms and their result, the stated records.

### The ways to challenge a claim

[How IWEBS works](../protocol/overview.md#what-catches-each-way-a-claim-can-be-wrong) has
the table: a claim whose stages are wired otherwise than its pipeline, whose
input list cannot be read, or whose record is read from another check is void
on the spot (`voidClaim`), and a claim whose stage output is wrong is
challenged with a replay (`submitChallenge`), which the claimer can answer
with a fault proof (`submitFaultProof`). The sections below say what each
call checks.

A challenger of a fetched claim first holds it to the pipeline's structure
with Raster's checks, with nothing run: `iwebs challenge build --submission
<fetched>/claim_submission.json --specification <file>` prints what they find,
and with `--prove-wiring` proves it and wraps the proof
([challenge build](../workflows/challenge-build.md#from-a-posted-claim)).
`iwebs claim audit --submission <fetched>/claim_submission.json --specification <file>`
asks what a contract judges itself, of every checkpoint's input list and of
every record, and with `--wiring-proof <wiring_proof.bin>` whether that proof
is of this claim. With `--calls <file>` it writes every call a contract can
be asked, each with what the contract is expected to answer, and the ones
that show a fault are the ones to send
(`iwebs test devstack submit fault --calls <file> --call <n>`).

### What `voidClaim` checks

The call takes a fault and what shows it (`ShownFault`). Nothing in it is the
challenger's word. It reverts with `NoFault` when the claim is as it should be
there, and otherwise the claim is void of one of three faults.

**`Wiring`: a proof of Raster's check program.** The caller gives the proof's
journal and its Groth16 seal.

1. The journal states a fault (`NotAFaultVerdict` otherwise), and names the
   claim digest the contract kept when the claim arrived (`AnotherClaim`).
   That digest is of a header the contract made of the procedure's structure,
   and the check program holds a claim to the structure its header names, so
   the proof is of that structure.
2. Where the journal names the program a stage's input list was read by, it
   is Raster's authorization program, which the contract pins
   (`AuthorizationImageIdMismatch`).
3. RISC Zero's verifier takes the seal for Raster's check program, which the
   contract pins, and this journal (`ProofNotVerified`).

Which fault the proof states is not read: a stage that ran another program, a
stage that loaded an input from somewhere other than the structure says, a
list of stages that is not the pipeline's, or a result that is not the result
stage's output. `RasterJournal.readCheck` walks the journal past it.

**`UnreadableInputs`: an input list that cannot be read.** The caller gives the
claim's checkpoint at a stage, opened against the claim's checkpoint root as a
challenge opens it, and the bytes of the stage's input list, which the
checkpoint commits to by hash (`NotTheInputManifest`). The claim is void when
the list is not in the form below.

**`NotTheReadCheck`: a record read from another check.** The caller gives the
records the claim stated, which the contract holds to the digest it kept
(`NotTheStatedRecords`); the claim's last checkpoint, opened, with its input
list; an input of it the records name a check for (`NoStatedCheck`); and the
checkpoint at the position they name, opened. The claim is void when that
checkpoint's output commitment is not what the list holds for the input. A
list that cannot be read voids it as above, and an input the list does not
hold is not this question's (`NotAnInput`): Raster's proof shows a stage that
did not load an input it takes.

A commitment is 32 bytes. An input list writes it as 64 lowercase hex digits,
and the contract reads it back to bytes once and compares bytes. Text that is
not 64 lowercase hex digits is no commitment and equals none.

A void claim is recorded with its fault, the stage and the time
(`voided(claimId)`), and cannot be voided again. Nothing reads that record
yet.

**The input list.** A checkpoint commits to its stage's
`input_manifest.json` by the SHA-256 of its bytes, so for those bytes to say
one thing to every reader they must be exactly the canonical encoding of what
they hold: two spaces of indent, the entries in ascending order of their
names with none repeated, the three fields in order, and nothing else. Every
name and field is plain text, printable ASCII with no quote and no backslash,
so nothing is escaped. And every entry is a SHA-256 commitment in an encoding
Raster has, because Raster's proofs begin from its authorization program
reading the list, and that program stops on any other. `InputManifest.sol`
reads the list byte by byte in that form, and `readable_input_manifest` in
Rust holds the same rule.

**The registered inputs.** The procedure registers every run input the
pipeline binds to a file the import wrote, each with its length and Raster's
root over its values: the tokenizer, the embedding, the model's descriptor,
the witness each stage checks its data with, the decoder and the head, the
values a pipeline starts from, and one value per layer for the weights. They
are read from the pipeline as its stages are, so nothing about them is
particular to a model. Which layer's weights a stage loads is the
structure's, and Raster's proof shows a stage that loaded another.

**Cost.** Voiding a claim on a wiring proof used about 380,000 gas, with
2,148 bytes of call data, on the small model's 87-checkpoint claim and on a
relay's of 262 checkpoints alike: the proof is one size whatever it is of.
Finding the fault, proving it and wrapping the proof took 22 to 42 seconds on
those claims. No proof of a real model's claim has been made.

### What `submitChallenge` checks

1. The claim is one the contract accepted, and its challenge period is open.
2. The checkpoint the challenge gives is the claim's at that stage: its hash,
   with the Merkle path given, makes the claim's checkpoint root.
3. The stage names a program the procedure approves. A stage that does
   not is a matter for a wiring proof, and no replay of it is admitted.
4. The challenge disputes that checkpoint's output.
5. The challenger's trace is in the one shape the protocol fixes for its
   length: Raster's own admission of a challenge
   (`raster_prover::challenge::verify_challenge`). The window is 128 items,
   or for a shorter trace the largest power of two below its length, and the
   fingerprint is packed at the bits per item that window reveals 128 bits
   with. A window the challenger chose, or another packing, is a trace no
   defender is held to answer.
6. The trace body is posted under a root the oracle holds, stays retrievable
   through the fault-proof period, carries the attester's signature, and names
   the challenger.

A challenge gives the header of its trace whole, and the contract makes the
digest the posted body is found by from it. Only that header goes on chain.
The body is on Celestia.

On chain a challenge is of the checkpoint it opens. It carries no commitment
of its own that could name another one: Raster's one-stage commitment is made
from the checkpoint, not submitted. `iwebs evm challenge` refuses to encode a
challenge that was built about another checkpoint, since those bytes would
state a challenge nobody made. Whether the trace is a run of that
checkpoint's program on its inputs is what a fault proof settles.

The same claim, or the same challenge, is refused a second time.

### What `submitFaultProof` checks

A challenge says that honest execution of the disputed checkpoint's program
on its inputs gives another output, and posts the trace of that execution. A
Raster fault proof answers it: a window of that trace re-executed in RISC
Zero, ending at a step the trace gets wrong. `iwebs fault prove` writes it as
a Groth16 proof of Raster's transition program, and that proof, as it is, is
what the contract takes. Nothing else is proven for the blockchain.

1. The challenge is one the contract admitted and has not dismissed.
2. The proof's journal says the window reached the fault verdict.
3. The journal names the transition and authorization programs the contract
   was deployed with. A journal says which programs checked the window's
   earlier steps and its inputs, and a proof that names others was checked by
   nothing the contract knows.
4. The trace the window refutes is the one the challenge posted: its header
   digest is the one stored when the challenge was admitted.
5. The window runs the disputed checkpoint's program, on the disputed
   checkpoint's inputs. Both are stored when the challenge is admitted.
6. The Groth16 seal verifies over the whole journal, as a proof of the
   transition program.

Steps 2 to 5 are the checks `defend` makes for a refutation
(`blockchain/rules/src/checks/stage_dispute.rs`: Raster's stage defence as it
was before its pipeline structure commitment, kept here because the contract
makes these checks). Step 4 is there because a real proof that some other trace is
false would otherwise dismiss an honest challenge. Step 5 is there because a
real proof that the trace is not a run of some other program, or on other
inputs, is true of every trace.

The challenge is then marked dismissed, with the time. Anyone may send the
proof: it says the same whoever holds it. No clock is read, and nothing
follows from a dismissal yet (see [what is open](../protocol/open.md)).

**The journal.** A fault proof's journal is Raster's `TransitionJournal` as
RISC Zero wrote it, and it begins with the window's opening state, whose size
depends on where the window opens. `RasterJournal.sol` finds the fields above
by walking it. `iwebs evm fault-proof` makes the same reading of the bytes
(`blockchain_evm::read_fault_journal`) and holds it to the decoded
journal every time it writes a call, and a unit test holds it to RISC Zero's
own encoding, so a change of Raster's journal is caught before a contract
reads one wrongly.

**The verifier.** `RasterVerifier` is RISC Zero's `RiscZeroGroth16Verifier`,
unchanged, from `risc0-ethereum` v3.1.0 (`blockchain/contracts/lib`, with the one
OpenZeppelin file it imports). That release takes proofs of the RISC Zero
circuits Raster is built with. A deployment also pins the ids of Raster's
three proof programs, which `iwebs evm proof-programs` prints: the transition
program a fault proof is of, the check program a wiring proof is of, and the
authorization program both read a stage's input list by. So it takes proofs
of one build of Raster: after a Raster update, build IWEBS and deploy again.

## Starting from the blockchains

A challenger has the procedure and the models, and nothing of the
claimer's. A defender has its own run of the disputed stage, and nothing of
the challenger's. Each reads the rest back from Celestia.

**`iwebs claim fetch --submission <claim_submission.json> --specification <file> --out <dir>`**
reads every blob the submission names and writes a new directory:

| File | What it is |
| --- | --- |
| `claim_submission.json` | The submission, as given |
| `checkpoints.txt`, `checkpoint_list.json` | The claim's checkpoint hashes and its checkpoint list, byte for byte as posted |
| `<stage>/input_manifest.json` | Each stage's input manifest |
| `posted_run.bin` | The inputs the claim's run was given, as it posted them |
| `case.toml` | The case the claim posted, for the reader's specification to run |

`--specification` is the reader's own specification of the procedure: the
procedure kind, the models, the parameters, and for a claim with a source the
recipe and the signer's key. The command leaves it as it is. The case it
writes holds what was posted: the prompt text the posted slices concatenate
to, in the case itself, or the source's documents with their attestations as
files beside it.

Nothing is written unless the specification describes the procedure the claim
names, every blob was posted for the claimer, and together they hold the
checkpoint list the claim names and the inputs of one run. The
outputs that travel with the stand-in proof are not read: a challenger makes
its own.

The submission's bytes are the ones of the transaction. The command takes
them as a file, and whoever runs it asks the contract whether it holds a
claim with that id (`claims(bytes32)`), as iris-backend does.

**`iwebs challenge build --specification <file> --submission <dir>/claim_submission.json`**
builds the challenge from that directory and the challenger's own
specification. The case is the `case.toml` beside the submission. Before
any stage runs, Raster's checks hold the claim's checkpoints to the pipeline's
structure. A claim wired otherwise than the pipeline is void by their proof,
which `--prove-wiring` makes, and the command ends there with no stage run.
For a claim wired as the pipeline is, every stage is run on the inputs the
pipeline gives it, which are the ones its checkpoint names: nothing is
tokenized and no output is found by the native run, since the stages check
what they are given. The run is compared with the posted list hash by hash,
and the first stage whose output differs is replayed on those same inputs;
the command checks that the replay ran on the input list the checkpoint
commits to and ended in another output. `iwebs challenge post` and `iwebs evm
challenge` then take the same directory as the claim's.

**`iwebs challenge fetch --challenge <challenge_submission.json> --out <commit.bin>`**
reads the trace the challenge names. It is written only when it was posted
for the challenger and its header is the one the challenge names, and it is
the file `iwebs fault prove --commitment` takes.

### Staging a dispute

Two commands make the wrong submissions a test needs. Neither is anything an
honest party runs.

- `iwebs test corrupt-claim --submission <claim_submission.json> --stage <stage> --claimer <address> --output <dir>`
  writes the claim a lying claimer submits: the honest claim with another
  output stated for one checkpoint, under its own list and root, with the
  honest claim's blobs carrying that list. A changed hash alone is no claim,
  since a list is posted with the checkpoints it names. The command refuses a
  checkpoint the claim's records are read from (the last stage's and its
  checks'): a contract refuses that claim on arrival, so there is nothing to
  challenge.
- `--fault program` and `--fault input` on the same command write the two
  lies no replay shows in place of a false output: a checkpoint that names a
  program outside the approved set, and one that commits to an input list in
  which one input is not its producer's output. The second posts its own
  input list beside the honest ones. Raster's checks find both, and their
  proof voids the claim.
- `--fault arrangement [--input <name>]` writes a third lie about the wiring:
  the stage is given, for one input, the value an earlier stage of the same
  program is given (another layer's weights, another range's marks, another
  stage's output), and its checkpoint still states the output of a run that
  was given the right one. Every such value is one a challenger holds, and an
  audit finds nothing in it. Raster's checks find it, and their proof voids
  the claim.
- `--fault stages` leaves the stage out, so the claim has one stage fewer than
  the pipeline. Raster's checks state it as a fault of the layout, which is of
  no one stage, and their proof voids the claim.
- `--fault unreadable` and `--fault read-check` write the two lies a contract
  judges itself, which an audit finds and `voidClaim` is shown with no proof.
  The first commits the stage to its input list cut short, which is no list:
  `challenge build` ends at it with no proof to make. The second claims a part
  of the output as the whole: give it an earlier stage of the check the last
  stage reads. The claim states the output text as far as that stage had it
  and reads its record from there, where the last stage loaded the last
  check's output. Such a stage's own record is never valid, and a contract
  takes no claim whose record is not, so the record is stated valid and that
  stage's output is false as well. A claim cannot break this rule and nothing
  else.
- `--fault verdict --stage <the last check>` writes the lie of a claimer
  whose claimed output is not the model's. Give it a claim built with such
  ids (`claim build --output-ids`), whose own record is not valid. The
  check is run on the claim's inputs and its record stated valid, with no
  claimed token differing, and the result stage is run on that record. The
  claim arrives with a valid record, and a replay of the check shows it.
  Built for a procedure kind of one inference.
- `iwebs challenge post --commitment <corrupted_commit.bin> --out <file>` posts
  a challenge over the copy of a trace that `iwebs test corrupt-challenge` changed,
  in place of the bundle's own.

A contract takes both, as it must: nothing at arrival tells them from honest
ones.

The pipeline dispute then ends as a real one would. `iwebs fault prove` proves a
window of the corrupted trace, read back from Celestia, and `iwebs evm
fault-proof --receipt <fault.receipt> --challenge <challenge_submission.json>
--submission <claim_submission.json>` writes the call that answers the
corrupted challenge with it. The call also carries `rejection`: the contract
error IWEBS expects from the journal, or null.

## What a trusted host does in place of a proof

| Trusted part | What it does | What replaces it |
| --- | --- | --- |
| The attester | Reads each blob back from Celestia, works out what it holds, and signs where it is, its block's root, who submitted it and what it holds. The contract checks the signature | A receipt of a program that does the same, checked against its pinned id |
| The relayer | Posts each block's height, data root and time to `DataRootOracle` | A bridge that proves the roots. The oracle has the shape of a Blobstream contract. Celestia's own Blobstream deployments are reported as no longer maintained, so which bridge is open |

The attester's key is `IWEBS_ATTESTER_KEY`. `iwebs da attest` signs nothing it
has not read from the layer itself: a submission that states other contents
than its blob holds is refused, not signed.

## The contracts are held to IWEBS

`iwebs test devstack replay` is the contracts' test. It asks `iwebs claim check` (or
`iwebs challenge check`) and the contract about the same submission, then
about one changed copy after another, and fails unless the two give the same
answer: both take it, or both refuse it at the same check.

A few cases are the contract's alone, and the replay prints them as such:

- A blob with no signature. The signature is how the contract learns what the
  Rust model reads from the layer itself.
- A claim or a challenge submitted twice, a challenge of a claim the contract
  does not hold, and a challenge after the challenge period. The Rust model
  keeps no earlier submissions and no clock.
- A claim that names another checkpoint root. `iwebs claim check` reads the
  claim's directory and stops before its checks when the list there is not
  the one the submission names.

A fault proof is tested apart from the replay, since a real one takes a
prover to make. `blockchain/contracts/test/FaultProof.t.sol` (`just contracts-test`, a
few seconds, in the Foundry image) gives `submitFaultProof` a real Groth16
fault proof of a small stage, kept as `blockchain/contracts/test/fault_proof.json`:
RISC Zero's verifier takes it, the challenge it is about is dismissed once,
and the same proof is refused against a challenge of another trace, another
program or other inputs, under other pinned programs, and with its journal or
its seal changed. The proof names its own programs, so it stays one whatever
Raster's current programs are.

`iwebs test devstack replay faults` holds the on-the-spot call to IWEBS. It takes a claim
in the directory `iwebs claim fetch` wrote, asks the contract every question
`iwebs claim audit` asks (of each checkpoint whether its input list can be
read, of each record whether it is read from the check the result stage read,
and with `--wiring-proof` whether the proof is of this claim), and fails unless
the contract answers each as IWEBS does: it refuses to void an honest stage
with the same error, and takes a fault IWEBS found. A fault found is then
sent, and the claim must read as void of that fault. An honest claim is the
case that matters most: a rule a little stricter than what honest claims do
would let anyone void one. `blockchain/contracts/test/InputManifest.t.sol` holds the
input list's form, and the trace's shape, to the same cases as the Rust
tests.

The claims and challenges to replay come from the parity gate run against
Celestia (`IWEBS_CELESTIA_RPC=... just test-parity`), which leaves them posted:
a claim with a source, a consensus claim, and for each falsified checkpoint a
lying claim with the challenge of it
(`over-window/challenges/falsified-*/contract`). The lying claim posts its own
checkpoint list, so a contract takes it, as it must: nothing at arrival tells
a false output from a true one. The challenge is then admitted.

The gate also takes the challenger's side. Each lying claim is read back from
the layer into an empty directory and compared with what was posted: the
list, the checkpoints and every input manifest. For the first of them a
challenge is built from that directory alone, and must find and replay the
same stage. The claim with a source is read back too: its documents must be
the posted ones, and the case written over them must give the source
record the claim names.

## What is open

What is not built around these contracts, and every other known gap, is in
[one list](../protocol/open.md).

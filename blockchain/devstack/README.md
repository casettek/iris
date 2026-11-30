# Local blockchains

The two blockchains IWEBS integrates against, run locally with Docker: a
single-validator Celestia with a bridge node, and an EVM node with IWEBS's
contracts. Everything here is for development. Nothing is deployed anywhere.

This directory is the one definition of the stack. iris-backend does not run
its own: it is given the addresses below and connects to them.

## What runs

| Service | Image | Address | What it is for |
| --- | --- | --- | --- |
| `celestia-validator` | celestia-app 10.6.0 | `127.0.0.1:26657` | Produces blocks. |
| `celestia-bridge` | celestia-node 0.35.0 | `http://127.0.0.1:26658` | Takes and serves blobs. This is the address IWEBS uses (`IWEBS_CELESTIA_RPC`). |
| `evm` | Foundry 1.9.0 (anvil) | `http://127.0.0.1:8545` | Holds the contracts. |

The images are pinned by digest in `docker-compose.yml`. Foundry's `forge`
runs from the same image through `foundry.sh`, so nothing is installed on the
host besides Docker.

## Start it

```bash
just devstack-up        # start the three services and wait until they are healthy
just devstack-deploy    # build and deploy the contracts, write deployment.json
```

`just devstack-down` stops the services and deletes their state. The blockchains
start from nothing each time, so deploy again after starting.

`deployment.json` is what everything else reads: the EVM node's address, the
three contract addresses, the accounts, the three time parameters, and the
contracts' errors by selector. It is not committed.

## Who does what

The baseline has two trusted parts. Both are stand-ins for proofs, and both
are run by the same host here.

- **The attester** signs, for each blob, where it is on Celestia, the data
  root of its block, who submitted it and what it holds. The contract checks
  that signature in place of an availability proof. `iwebs da attest` signs
  with the key in `IWEBS_ATTESTER_KEY`, after reading the blob back from
  Celestia and working out its contents itself.
- **The relayer** posts each Celestia block's height, data root and time to
  the `DataRootOracle` contract. The contract takes a blob as included only
  under a root the oracle holds. The oracle has the shape of a Blobstream
  contract, so a bridge that proves the roots can take its place.

IWEBS holds no key of an account on either blockchain. It posts blobs to Celestia,
signs as the attester, and writes the bytes of each contract call (`iwebs evm
...`). Whoever runs it sends them: iris-backend for a service. Here, `IWEBS
devstack submit` sends them itself through the account the local EVM node
keeps unlocked, which works against a development node and nothing else.

## Accounts

`env.sh` names the accounts. They are the EVM node's first two test accounts,
whose keys are published with the node. They hold nothing outside it. Never
use them anywhere else.

| Account | Role |
| --- | --- |
| `0xf39F...2266` | Deploys, owns the registry, relays block roots, sends every transaction. |
| `0x7099...79C8` | The attester. |

## Run all of it as a test

```bash
just test-blockchain                              # about 3 minutes
just test-blockchain --real-model specification.toml  # with a real model's claim, a few minutes more
```

The blockchain tier makes an honest claim and a claim of each known lie, and holds
the contracts to what IWEBS says of each
([testing](../../docs/workflows/testing.md#the-blockchain-tier)). The sections below
are the same steps by hand.

## Submit a claim

```bash
source blockchain/devstack/env.sh
iwebs claim build --specification specification.toml --case case.toml --claimer 0x...   # builds the claim, posts nothing
iwebs claim post --submission <dir>/claim_submission.json   # posts its data to Celestia
iwebs test devstack submit claim --specification specification.toml --submission <dir>/claim_submission.json
```

`iwebs test devstack submit` attests the blobs, relays their block roots, registers the specification's
procedure if it is not registered, and submits the claim. It prints
whether the contract took it, or the error it refused it with.

A challenge goes the same way: `iwebs challenge post`, then `iwebs test devstack
submit challenge --submission <claim_submission.json> --challenge
<dir>/challenge_submission.json`.

The commands read where the contracts are from `blockchain/devstack/deployment.json`.
Run them from the repository's root, or name that file with
`IWEBS_BLOCKCHAIN_DEPLOYMENT`.

## Challenge a claim from the blockchains

A challenger starts from what Celestia holds, in a directory of its own:

```bash
# Read the claim's data back, with the case it posted.
iwebs claim fetch --submission <claim_submission.json> --specification specification.toml --out fetched
# Run its stages on the inputs it posted and replay the first whose output differs.
iwebs challenge build --specification specification.toml --submission fetched/claim_submission.json
# Post the trace, then submit.
iwebs challenge post --challenge <challenge_bundle.json> \
  --submission fetched/claim_submission.json --specification specification.toml --challenger 0x...
iwebs test devstack submit challenge --specification specification.toml \
  --submission fetched/claim_submission.json --challenge <dir>/challenge_submission.json
```

An honest claim has nothing to challenge. To have one, make the claim a lying
claimer would submit, and submit it as a claim of its own:

```bash
iwebs test corrupt-claim --submission <claim_submission.json> --stage <stage> \
  --claimer 0x... --output lying
iwebs claim post --submission lying/claim_submission.json
iwebs test devstack submit claim --specification specification.toml --submission lying/claim_submission.json
```

A defender reads a challenge's trace back the same way: `iwebs challenge fetch
--challenge <challenge_submission.json> --out commit.bin`.

`iwebs da contents --submission <submission>` measures what a claim or a
challenge put on Celestia: every blob read back, and its size split among
what it holds.
[The blockchains](../../docs/blockchain/overview.md#starting-from-the-blockchains) says what
each of these checks.

## Show a fault of a claim's header

A challenger's build holds the fetched claim's header to its pipeline's
structure with Raster's checks before it runs anything, and proves what they
find:

```bash
iwebs challenge build --specification specification.toml \
  --submission fetched/claim_submission.json --prove-wiring
iwebs claim audit --submission fetched/claim_submission.json \
  --specification specification.toml --wiring-proof <wiring_proof.bin> --calls calls.json
iwebs test devstack submit fault --calls calls.json --call <n>
```

A list of stages that is not the pipeline's is such a fault: `challenge build`
prints it and where the wrapped proof is. It needs a prover and Docker for
the proof. The contract verifies the proof and holds the claim void
(`voided(claimId)`); there is no challenge to post and nothing for the claimer
to answer. `iwebs evm wiring-proof --receipt <wiring_proof.bin>` alone prints
what a contract is given and what it reads from the journal. To have such a
claim, make the lie with `iwebs test corrupt-claim --submission ... --fault
stages`, then post and submit it as above.

The audit runs nothing: it asks what a contract judges itself (that each
record is read from the check the result stage read) and whether a wiring
proof is of this claim, and prints each fault with the number of the call that
shows it. `--fault read-check --stage <an earlier stage of the last check>`
makes the short-stage lie it finds, and `voidClaim` is shown it with no proof.

## Challenge a stage, and defend in one round

Every other lie is in one checkpoint, and a challenger sees only that its
canonical hash is not its own. `challenge build --submission` replays the stage
and builds a challenge with only its claimed output hash and execution trace
header (plus the posted trace body), which `challenge post` and `test devstack
submit challenge` take to the contract as above. Make such a claim with `iwebs
test corrupt-claim --submission ...` and one of:

- `--fault output` (the default): another output for a stage.
- `--fault verdict --stage <the last check>`, on a claim built with claimed
  ids that are not the model's (`claim build --output-ids`): its record
  stated valid.
- `--fault program`, `--fault input`, `--fault arrangement [--input <name>]`,
  or `--fault unreadable`: a stage whose program or canonical input manifest
  disagrees with the pipeline.

Whoever defends the claim answers the challenge in one round with a wrapped
Groth16 proof of Raster's `pipeline_defence` guest (`defendChallenge`):

```bash
# For an execution dispute (O' != C_i.output_sha256), first build fault.receipt
# with `iwebs fault prove`, then compose it into the defence proof:
iwebs challenge answer --specification specification.toml \
  --submission <dir>/claim_submission.json --challenge <dir>/challenge_submission.json \
  [--window-proof <fault.receipt>] --prove --out <dir>/answer
iwebs test devstack submit defence --specification specification.toml \
  --submission <dir>/claim_submission.json --challenge <dir>/challenge_submission.json \
  --receipt <dir>/answer/defence_proof.bin
```

For a lying claim, either canonical consistency fails for the stage (`answer:
cannot defend`) or the defender would have to refute an honest execution trace
(impossible), so the challenge stands unrefuted. For a false challenge against
an honest claim, `pipeline_defence` proves canonical consistency of the claim's
stage together with either `Refuted`, `Mislabelled`, or (if the challenger
claimed the honest output) `Consistent` + the opened checkpoint.

`iwebs evm defence --receipt <defence_proof.bin>` alone prints what a contract
is given and what it reads from the defence journal.

The claims contract is deployed with the ids of Raster's proof programs as the
IWEBS binary names them (`iwebs evm proof-programs`), so `deploy.sh` needs a
built IWEBS, and a deployment made before a Raster update refuses proofs made
after it. Deploy again.

`just contracts-test` runs the contract's own Foundry tests (`WiringProof.t.sol`,
`DefenceProof.t.sol`, `InputManifest.t.sol`), including real Groth16
verification through `RasterVerifier`. It needs Docker and no blockchain.

## Check the contracts against IWEBS

```bash
iwebs test devstack replay claim --specification specification.toml --submission <dir>/claim_submission.json
iwebs test devstack replay challenge --specification specification.toml \
  --submission <dir>/claim_submission.json --challenge <dir>/challenge_submission.json
```

`iwebs test devstack replay faults --specification specification.toml --submission
fetched/claim_submission.json [--wiring-proof <wiring_proof.bin>]` does the
same for the on-the-spot call: every question the audit asks, asked of the
contract.

`iwebs test devstack replay` is the contracts' test. It asks `iwebs claim check` (or `iwebs
challenge check`) and the contract about the same submission, then about one
changed copy after another, and fails unless the two give the same answer:
both take it, or both refuse it at the same check. A few cases are the
contract's alone and are printed as such: the attester's signature, and what
the contract already holds.

## Run the parity gate against Celestia

With `IWEBS_CELESTIA_RPC` set and no `--da-dir`, every IWEBS command uses the
Celestia node in place of the stand-in directory. That includes the gate:

```bash
IWEBS_TEST_CELESTIA=1 just test-parity
```

## Files

| File | What it is |
| --- | --- |
| `docker-compose.yml` | The three services. |
| `celestia/validator.sh`, `celestia/bridge.sh` | How the two Celestia services start. |
| `env.sh` | Addresses, accounts and time parameters. Source it. |
| `foundry.sh` | Runs a Foundry tool from the pinned image. |
| `deploy.sh` | Deploys the contracts and writes `deployment.json`. |

Two commands of the IWEBS binary drive the stack
(`blockchain/host/src/blockchain/devstack/`): `iwebs test devstack submit` sends a claim,
a challenge, a fault proof or a fault, and `iwebs test devstack replay` compares
the contracts with IWEBS, case by case. `deploy.sh` writes `deployment.json`
with `iwebs test devstack deployment`.

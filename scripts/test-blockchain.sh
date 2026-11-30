#!/usr/bin/env bash
# Blockchain tier, a few minutes: claims against the contracts on the local
# blockchains (blockchain/devstack/README.md). An honest claim must stand, and
# a claim that lies in each known way must be caught the way the protocol
# catches it:
#
#   - a claim with a stage linked otherwise than the pipeline (a checkpoint
#     that names an unapproved program, or an input that is not an earlier
#     stage's output, the import's or a posted value, or a value in another
#     place than the pipeline gives it): the contract takes the claim. A
#     challenger has its hashes and no checkpoint of it, and challenges the
#     stage with its own checkpoint. The claim's checkpoint has the
#     challenger's outputs, so its defender shows it, which dismisses the
#     challenge. Raster's checks fault the checkpoint shown, and the contract
#     voids the claim on their proof;
#   - a claim with a stage left out: Raster's checks fault its header with no
#     checkpoint read, and the contract voids the claim on their proof;
#   - a claim with an input list nobody can read: challenged and shown as a
#     linking lie is, and the contract voids the claim by its own rule on the
#     checkpoint shown, with no proof;
#   - a claim whose record is read from another check than the one the last
#     stage loaded: the contract voids it by its own rule when the claim's
#     checkpoints are shown, with no proof. The check stage is too short to
#     challenge on the small model, so here they are read from the claimer's
#     directory;
#   - another output than a stage's, and a verdict stated valid that the
#     check did not reach: the contract takes the claim and refuses every
#     on-the-spot question, and a challenger's replay of the stage on the
#     inputs its checkpoint names is a challenge the contract admits.
#
# An honest claim is then challenged falsely in the two ways no fault proof
# answers, and each challenge must be dismissed: one that gives a wrongly
# linked checkpoint, by Raster's proof of that, and one that gives the claim's
# own checkpoint under another label, by the claim's checkpoint shown.
#
# Before those, the contracts' own tests run (a real fault proof against
# `submitFaultProof`), and the contract is held to IWEBS on changed copies of
# the honest claim and of the first challenge.
#
# Last, a claim of the `relay` procedure kind, on the run the gate's relay
# scenario made: it must stand, and a lie in its second inference must be
# challenged by a replay of a run rebuilt from what the claim posted.
#
# usage: test-blockchain.sh [--deploy] [--real-model <specification>]
#   --deploy       build and deploy the contracts first (new addresses: claims
#                  made before are not on them)
#   --real-model   also build a claim of this specification's model, on the
#                  `case.toml` beside it, and make one wired lie and the two
#                  replayed lies of it. Its check stage is long enough to
#                  replay, which the small model's is not. A few minutes on a
#                  GPU build for a short prompt; the one proof made is of the
#                  wiring.
#
# Needs the local blockchains up (`just devstack-up`), the contracts deployed, and
# a parity run of the gemma family's small model for the small claims (`just
# test-parity`); reads the newest such run under target/parity, or the one
# IWEBS_PARITY_RUN names. The cases are written for that model: on the other
# family's small model a layer stage given another layer's weights is under
# the replay window, which `--real-model` covers at full size. Every run
# makes its claims for fresh addresses, so it can be repeated on one
# deployment. Everything is kept under target/blockchain-test/<run>.
# See docs/workflows/testing.md.
source "$(dirname "${BASH_SOURCE[0]}")/test-env.sh"
source "$repo_root/blockchain/devstack/env.sh"

deploy=0
real_specification=""
while [ $# -gt 0 ]; do
    case $1 in
    --deploy) deploy=1 ;;
    --real-model)
        real_specification=$(realpath "${2:?--real-model needs a specification}")
        shift
        ;;
    *)
        echo "usage: test-blockchain.sh [--deploy] [--real-model <specification>]" >&2
        exit 2
        ;;
    esac
    shift
done

echo "== blockchain tier"

rpc_answers() {
    curl -s -m 5 -o /dev/null -X POST -H 'content-type: application/json' \
        --data '{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}' "$IWEBS_EVM_RPC" &&
        curl -s -m 5 -o /dev/null "$IWEBS_CELESTIA_RPC"
}
if ! rpc_answers; then
    echo "the local blockchains do not answer at $IWEBS_EVM_RPC and $IWEBS_CELESTIA_RPC: run \`just devstack-up\`" >&2
    exit 1
fi
# The deployment file is written by the binary, so it is built first.
step blockchain-build "release binary built" \
    cargo build --release --locked -p iwebs-cli --bin iwebs "${features[@]}"
if [ $deploy -eq 1 ]; then
    step blockchain-deploy "contracts built and deployed" bash "$repo_root/blockchain/devstack/deploy.sh"
fi
# The EVM node keeps nothing across a restart, so a deployment file can
# outlive its contracts.
deployed() {
    local claims code
    claims=$(sed -n 's/.*"claims": *"\(0x[0-9a-fA-F]*\)".*/\1/p' "$repo_root/blockchain/devstack/deployment.json" 2> /dev/null | head -1)
    [ -n "$claims" ] || return 1
    code=$(curl -s -m 5 -X POST -H 'content-type: application/json' \
        --data "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"eth_getCode\",\"params\":[\"$claims\",\"latest\"]}" \
        "$IWEBS_EVM_RPC")
    [[ "$code" == *'"result":"0x'[0-9a-f]* ]]
}
if ! deployed; then
    echo "no claims contract is deployed on the local EVM node: run \`just devstack-deploy\`, or this tier with --deploy" >&2
    exit 1
fi

# The newest parity run of the gemma family's small model.
parity_run="${IWEBS_PARITY_RUN:-}"
if [ -z "$parity_run" ]; then
    for run in $(ls -td "$repo_root"/target/parity/*/ 2> /dev/null); do
        if [ -d "$run/model-artifacts/parity-gemma" ]; then
            parity_run="${run%/}"
            break
        fi
    done
fi
small_specification="$parity_run/over-window/specification.toml"
relay_specification="$parity_run/relay/run/specification.toml"
if [ -z "$parity_run" ] || [ ! -f "$small_specification" ]; then
    echo "no parity run of the gemma family's small model under target/parity: run the parity gate first (\`just test-parity\`)" >&2
    exit 1
fi

run_id=$(date +%s)
out="$repo_root/target/blockchain-test/$run_id"
mkdir -p "$out"
echo "   kept under target/blockchain-test/$run_id"
iwebs="$repo_root/target/release/iwebs"
export IWEBS_BINARY="$iwebs"
# The cases run in directories of their own.
export IWEBS_BLOCKCHAIN_DEPLOYMENT="$repo_root/blockchain/devstack/deployment.json"

# A fresh address per run and name: twenty bytes of the hash of both.
address() {
    printf '0x%s' "$(printf '%s' "$run_id $1" | sha256sum | cut -c1-40)"
}

# absent <file> <fixed text>: no line of the file contains the text.
absent() {
    if grep -qF -- "$2" "$1"; then
        echo "did not expect \`$2\` in $1" >&2
        return 1
    fi
}

# Each case below is a function whose body is a subshell that stops at the
# first failing command.

# expect <file> <fixed text>: the file has a line containing the text.
expect() {
    grep -qF -- "$2" "$1" || {
        echo "expected \`$2\` in $1" >&2
        return 1
    }
}

# The case of a specification here: `case.toml` beside it.
case_of() {
    printf '%s/case.toml' "$(dirname "$1")"
}

# build_claim <name> <specification> [ids]: a claim built in its own directory,
# of the model's own output or of the ids given; writes the submission's path
# to <name>.submission.
build_claim() (
    set -euo pipefail
    local name=$1 specification=$2 ids=${3:-}
    local build=(claim build) case
    case=$(case_of "$specification")
    [ -n "$ids" ] && build=(test claim --ids "$ids")
    mkdir -p "$out/$name"
    cd "$out/$name"
    # A claim states its output. For the model's own, the output is found
    # first, by the procedure that finds one.
    [ -n "$ids" ] || case=$(python3 "$repo_root/scripts/state-output.py" "$iwebs" "$specification" "$case" "$out/$name/stated")
    "$iwebs" "${build[@]}" --specification "$specification" --case "$case" --claimer "$(address "$name")" > build.log 2>&1 || {
        tail -5 build.log >&2
        exit 1
    }
    sed -n 's/^claim submission: //p' build.log | tail -1 > "$out/$name.submission"
    [ -s "$out/$name.submission" ]
)

# Ids that are not a model's output: as many as the specification's token budget.
other_ids() {
    local tokens
    tokens=$(sed -n 's/^max_new_tokens *= *\([0-9]*\).*/\1/p' "$1" | head -1)
    seq -s, 11 $((10 + ${tokens:-1}))
}

# The check stages of a claim, in order. The last is the stage its verdict is
# stated by.
checks() {
    grep -o '"stage": *"[A-Za-z0-9_.-]*check_c[0-9]*"' "$(dirname "$1")/checkpoint_list.json" |
        sed 's/.*"\([^"]*\)"$/\1/'
}
last_check() {
    checks "$1" | tail -1
}

# submitted <claim_submission.json> <specification>: posted, and taken by the
# contract.
submitted() {
    "$iwebs" claim post --submission "$1"
    "$iwebs" test devstack submit claim --specification "$2" --submission "$1" > "$1.arrival.json"
    expect "$1.arrival.json" '"accepted": true'
}

# audited <fetched dir> <specification> <faults> [wiring proof] [checkpoints]:
# every fault that can be shown of the claim with no replay asked of the
# contract, which answers each as IWEBS does and holds this many faults. A
# claim posts the hashes of its checkpoints and not the checkpoints, so the
# questions of a checkpoint are asked of the ones in the directory given:
# the claimer's own, standing for a challenger's run or for what a defender
# showed. With a wiring proof, that is one of the faults shown.
audited() {
    "$iwebs" test devstack replay faults --specification "$2" \
        --submission "$1/claim_submission.json" ${4:+--wiring-proof "$4"} \
        ${5:+--checkpoints "$5"} | tee "$1.faults.log"
    if [ "$3" = none ]; then
        expect "$1.faults.log" '"faults": 0}'
    else
        expect "$1.faults.log" "$3"
        absent "$1.faults.log" '"faults": 0}'
    fi
}

honest_claim() (
    set -euo pipefail
    local claim specification=$2
    claim=$(cat "$out/$1.submission")
    "$iwebs" claim post --submission "$claim"
    # IWEBS and the contract on the claim and on changed copies of it, then
    # the claim itself submitted.
    "$iwebs" test devstack replay claim --specification "$specification" --submission "$claim"
    "$iwebs" claim fetch --submission "$claim" --specification "$specification" --out "$out/$1-fetched"
    # What is read back is the hashes, and none of the claim's checkpoints.
    [ -f "$out/$1-fetched/checkpoints.txt" ]
    [ ! -e "$out/$1-fetched/checkpoint_list.json" ]
    audited "$out/$1-fetched" "$specification" none "" "$(dirname "$claim")"
)

# challenged <name> <specification> <stage> <hold the challenge to IWEBS: yes|no>:
# a challenger's build from the fetched claim $out/<name> first differs at
# the stage and replays it. Its challenge, of its own checkpoint of the stage,
# is posted and the contract admits it. Leaves the challenge's path in
# $out/<name>.challenge and its trace commitment's in $out/<name>.commitment.
challenged() {
    local name=$1 specification=$2 stage=$3 held=$4
    mkdir -p "$out/$name-challenge"
    cd "$out/$name-challenge"
    "$iwebs" challenge build --specification "$specification" \
        --submission "$out/$name/claim_submission.json" > build.log 2>&1 || {
        tail -5 build.log >&2
        return 1
    }
    expect build.log "stage to replay: $stage"
    challenge_posted "$name" "$specification" "$stage" "$held"
}

# challenge_posted <name> <specification> <stage> <hold the challenge to IWEBS:
# yes|no>: the challenge a build left in $out/<name>-challenge, posted and
# taken by the contract.
challenge_posted() {
    local name=$1 specification=$2 stage=$3 held=$4
    cd "$out/$name-challenge"
    expect build.log "divergence found: $stage"
    local bundle
    bundle=$(sed -n 's/^challenge bundle: //p' build.log | tail -1)
    sed -n 's/^raster fingerprint: //p' build.log | tail -1 > "$out/$name.commitment"
    "$iwebs" challenge post --challenge "$bundle" --submission "$out/$name/claim_submission.json" \
        --specification "$specification" --challenger "$(address "$name challenger")"
    local challenge
    challenge="$(dirname "$bundle")/challenge_submission.json"
    if [ "$held" = yes ]; then
        # IWEBS and the contract on the challenge and on changed copies of
        # it, then the challenge itself submitted.
        "$iwebs" test devstack replay challenge --specification "$specification" \
            --submission "$out/$name/claim_submission.json" --challenge "$challenge"
    else
        "$iwebs" test devstack submit challenge \
            --submission "$out/$name/claim_submission.json" --challenge "$challenge" | tee challenge.json
        expect challenge.json '"accepted": true'
    fi
    printf '%s' "$challenge" > "$out/$name.challenge"
}

# dismissed <log> <specification> <claim submission> <challenge> [receipt]:
# the contract takes the dismissal, as IWEBS expects it to.
dismissed() {
    "$iwebs" test devstack submit dismissal --specification "$2" \
        --submission "$3" --challenge "$4" ${5:+--receipt "$5"} | tee "$1"
    expect "$1" '"accepted": true'
    expect "$1" '"expected_rejection": null'
}

# wired_lie <name> <source claim> <specification> <stage> <corrupt arguments>:
# a claim with a stage linked otherwise than the pipeline links it, which
# states the output honest execution gives. The contract takes it, and nothing
# it judges itself is wrong with it. A challenger challenges the stage. The
# claim's defender shows the claim's own checkpoint, which has the
# challenger's outputs, and that dismisses the challenge. Raster's checks
# fault the checkpoint shown, their proof is made and wrapped, and the
# contract voids the claim on it.
wired_lie() (
    set -euo pipefail
    local name=$1 claim specification=$3 stage=$4
    claim=$(cat "$out/$2.submission")
    shift 4
    "$iwebs" test corrupt-claim --submission "$claim" --claimer "$(address "$name")" --output "$out/$name-lie" \
        --stage "$stage" "$@"
    submitted "$out/$name-lie/claim_submission.json" "$specification"
    "$iwebs" claim fetch --submission "$out/$name-lie/claim_submission.json" --specification "$specification" --out "$out/$name"
    challenged "$name" "$specification" "$stage" no
    local challenge
    challenge=$(cat "$out/$name.challenge")
    # The defender, in the directory the lying claim was written in.
    cd "$out/$name-challenge"
    "$iwebs" challenge answer --specification "$specification" \
        --submission "$out/$name-lie/claim_submission.json" --challenge "$challenge" | tee answer.log
    expect answer.log "answer: showing"
    dismissed dismissal.json "$specification" "$out/$name-lie/claim_submission.json" "$challenge"
    # The challenger again, with the checkpoint that was shown.
    mkdir -p "$out/$name-shown"
    cd "$out/$name-shown"
    "$iwebs" challenge build --specification "$specification" \
        --submission "$out/$name/claim_submission.json" --shown "$out/$name-lie" --prove-wiring > build.log 2>&1 || {
        tail -5 build.log >&2
        exit 1
    }
    grep '^wiring' build.log
    expect build.log "wiring fault at checkpoint"
    expect build.log "no stage is replayed"
    local proof
    proof=$(sed -n 's/^wiring proof: \(.*\) ([0-9.]*s)$/\1/p' build.log | tail -1)
    [ -f "$proof" ] || {
        echo "no wiring proof was written" >&2
        tail -5 build.log >&2
        exit 1
    }
    audited "$out/$name" "$specification" Wiring "$proof" "$out/$name-lie"
)

# header_lie <name> <source claim> <specification> <corrupt arguments>: a
# claim whose list of stages is not the pipeline's. The contract takes it.
# Raster's checks fault its header with no checkpoint read and no stage run,
# their proof is made and wrapped, and the contract voids the claim on it.
header_lie() (
    set -euo pipefail
    local name=$1 claim specification=$3
    claim=$(cat "$out/$2.submission")
    shift 3
    "$iwebs" test corrupt-claim --submission "$claim" --claimer "$(address "$name")" --output "$out/$name-lie" "$@"
    submitted "$out/$name-lie/claim_submission.json" "$specification"
    "$iwebs" claim fetch --submission "$out/$name-lie/claim_submission.json" --specification "$specification" --out "$out/$name"
    mkdir -p "$out/$name-challenge"
    cd "$out/$name-challenge"
    "$iwebs" challenge build --specification "$specification" \
        --submission "$out/$name/claim_submission.json" --prove-wiring > build.log 2>&1 || {
        tail -5 build.log >&2
        exit 1
    }
    grep '^wiring' build.log
    expect build.log "wiring fault"
    expect build.log "no stage is replayed"
    absent build.log "stage to replay"
    local proof
    proof=$(sed -n 's/^wiring proof: \(.*\) ([0-9.]*s)$/\1/p' build.log | tail -1)
    [ -f "$proof" ] || {
        echo "no wiring proof was written" >&2
        tail -5 build.log >&2
        exit 1
    }
    audited "$out/$name" "$specification" Wiring "$proof"
)

# false_challenge <name> <claim> <specification> <stage> <commitment> <answer>
#                 [lying claim's directory]: an honest claim challenged
# falsely, and the challenge dismissed. With a lying claim's directory the
# challenge gives that claim's checkpoint of the stage, which is linked
# wrongly: the defender proves it with Raster's check program, and the
# contract dismisses the challenge on the proof. Without one it gives the
# claim's own checkpoint under another label, and the claim's checkpoint
# shown dismisses it.
false_challenge() (
    set -euo pipefail
    local name=$1 claim specification=$3 stage=$4 commitment=$5 answer=$6 from=${7:-}
    claim=$(cat "$out/$2.submission")
    mkdir -p "$out/$name"
    cd "$out/$name"
    "$iwebs" test lying-challenge --submission "$claim" --stage "$stage" ${from:+--from-claim "$from"} \
        --commitment "$(cat "$commitment")" --challenger "$(address "$name challenger")" \
        --out "$out/$name/challenge_submission.json"
    if [ -n "$from" ]; then
        "$iwebs" test devstack submit challenge \
            --submission "$claim" --challenge "$out/$name/challenge_submission.json" | tee challenge.json
        expect challenge.json '"accepted": true'
    else
        # IWEBS and the contract on the challenge and on changed copies of
        # it, among them one that gives the claim's own checkpoint, which
        # only a directory with the claim's checkpoints can make.
        "$iwebs" test devstack replay challenge --specification "$specification" \
            --submission "$claim" --challenge "$out/$name/challenge_submission.json"
    fi
    "$iwebs" challenge answer --specification "$specification" --submission "$claim" \
        --challenge "$out/$name/challenge_submission.json" --prove --out "$out/$name/answer" | tee answer.log
    expect answer.log "answer: $answer"
    local proof="$out/$name/answer/linking_proof.bin"
    if [ -n "$from" ]; then
        [ -f "$proof" ] || {
            echo "no linking proof was written" >&2
            exit 1
        }
        dismissed dismissal.json "$specification" "$claim" "$out/$name/challenge_submission.json" "$proof"
    else
        dismissed dismissal.json "$specification" "$claim" "$out/$name/challenge_submission.json"
    fi
    # A challenge is dismissed once.
    "$iwebs" test devstack submit dismissal --specification "$specification" --submission "$claim" \
        --challenge "$out/$name/challenge_submission.json" ${from:+--receipt "$proof"} > again.json || true
    expect again.json "AlreadyDismissed"
)

# unreadable_lie <name> <source claim> <specification> <stage>: a claim with
# an input list nobody can read, which states the output honest execution
# gives. The contract takes it. A challenger challenges the stage, and the
# claim's defender shows its checkpoint, which dismisses the challenge.
# Raster's checks cannot read the list of the checkpoint shown, so there is
# no proof to make, and the contract voids the claim by its own rule.
unreadable_lie() (
    set -euo pipefail
    local name=$1 claim specification=$3 stage=$4
    claim=$(cat "$out/$2.submission")
    "$iwebs" test corrupt-claim --submission "$claim" --claimer "$(address "$name")" --output "$out/$name-lie" \
        --stage "$stage" --fault unreadable
    submitted "$out/$name-lie/claim_submission.json" "$specification"
    "$iwebs" claim fetch --submission "$out/$name-lie/claim_submission.json" --specification "$specification" --out "$out/$name"
    challenged "$name" "$specification" "$stage" no
    local challenge
    challenge=$(cat "$out/$name.challenge")
    cd "$out/$name-challenge"
    "$iwebs" challenge answer --specification "$specification" \
        --submission "$out/$name-lie/claim_submission.json" --challenge "$challenge" | tee answer.log
    expect answer.log "answer: showing"
    dismissed dismissal.json "$specification" "$out/$name-lie/claim_submission.json" "$challenge"
    mkdir -p "$out/$name-shown"
    cd "$out/$name-shown"
    "$iwebs" challenge build --specification "$specification" \
        --submission "$out/$name/claim_submission.json" --shown "$out/$name-lie" --prove-wiring > build.log 2>&1 || {
        tail -5 build.log >&2
        exit 1
    }
    grep '^wiring' build.log
    expect build.log "cannot be read"
    expect build.log "no stage is replayed"
    absent build.log "wiring proof:"
    audited "$out/$name" "$specification" UnreadableInputs "" "$out/$name-lie"
)

# read_check_lie <name> <source claim> <specification>: a part of the output
# claimed as the whole. The claim's record is read from the first stage of
# its check, forged valid, where its last stage loaded the last one's output.
# The contract takes it. A contract voids it by its own rule on the claim's
# last checkpoint and the one its records name. A challenger has neither:
# both differ from its own, and the check stage is too short to challenge on
# the small model. So they are read here from the claimer's directory, as
# they would be once shown.
read_check_lie() (
    set -euo pipefail
    local name=$1 claim specification=$3 check
    claim=$(cat "$out/$2.submission")
    check=$(checks "$claim" | head -1)
    "$iwebs" test corrupt-claim --submission "$claim" --claimer "$(address "$name")" --output "$out/$name-lie" \
        --stage "$check" --fault read-check
    submitted "$out/$name-lie/claim_submission.json" "$specification"
    "$iwebs" claim fetch --submission "$out/$name-lie/claim_submission.json" --specification "$specification" --out "$out/$name"
    audited "$out/$name" "$specification" NotTheReadCheck "" "$out/$name-lie"
)

# replayed_lie <name> <source claim> <specification> <stage> <must replay: yes|no>
#              <hold the challenge to IWEBS: yes|no> <corrupt arguments>
replayed_lie() (
    set -euo pipefail
    local name=$1 claim specification=$3 stage=$4 must_replay=$5 held=$6
    claim=$(cat "$out/$2.submission")
    shift 6
    "$iwebs" test corrupt-claim --submission "$claim" --claimer "$(address "$name")" --output "$out/$name-lie" \
        --stage "$stage" "$@"
    # A lie a replay shows arrives as any claim does, here with a valid record.
    expect "$out/$name-lie/claim_submission.json" '"valid": true'
    absent "$out/$name-lie/claim_submission.json" '"valid": false'
    submitted "$out/$name-lie/claim_submission.json" "$specification"
    "$iwebs" claim fetch --submission "$out/$name-lie/claim_submission.json" --specification "$specification" --out "$out/$name"
    audited "$out/$name" "$specification" none "" "$out/$name-lie"

    mkdir -p "$out/$name-challenge"
    cd "$out/$name-challenge"
    local built=0
    # The challenger's own specification. The case is the one `claim fetch`
    # wrote beside the submission.
    "$iwebs" challenge build --specification "$specification" \
        --submission "$out/$name/claim_submission.json" > build.log 2>&1 || built=$?
    grep -v '^IWEBS_CHALLENGE_PROGRESS' build.log | tail -12
    expect build.log "stage to replay: $stage"
    if [ $built -ne 0 ]; then
        # The one reason a replay may not be built here: the stage is under
        # the replay window on the small model
        # (docs/issues/short-stage-fault-window.md).
        if [ "$must_replay" = yes ]; then
            echo "no replay of $stage was built" >&2
            exit 1
        fi
        expect build.log "trace length outside commitment limits"
        echo "found at $stage, which is too short to replay on this model"
        exit 0
    fi
    challenge_posted "$name" "$specification" "$stage" "$held"
)

step blockchain-contracts "contracts' own tests, with a real fault proof" \
    bash "$repo_root/blockchain/devstack/foundry.sh" forge test

# build_claims <prefix> <specification>: an honest claim, and a claim of ids that
# are not the model's output.
build_claims() (
    set -euo pipefail
    build_claim "$1honest" "$2"
    build_claim "$1other-ids" "$2" "$(other_ids "$2")"
)
step blockchain-claims "small model: an honest claim and one of other ids built" \
    build_claims "" "$small_specification"
step blockchain-honest "honest claim: taken, and every question refused" \
    honest_claim honest "$small_specification"

stage=prompt_check_p1
step blockchain-wired-program "another program: challenged, shown, and voided by Raster's proof" \
    wired_lie wired-program honest "$small_specification" $stage --fault program
step blockchain-wired-piped "input not its producer's output: challenged, shown, and voided by Raster's proof" \
    wired_lie wired-piped honest "$small_specification" $stage --fault input
step blockchain-wired-pinned "input not the import's: challenged, shown, and voided by Raster's proof" \
    wired_lie wired-pinned honest "$small_specification" $stage --fault input --input tokenizer
step blockchain-wired-posted "input not a posted value: challenged, shown, and voided by Raster's proof" \
    wired_lie wired-posted honest "$small_specification" $stage --fault input --input marks
# A value every challenger holds, in another place. The old rules passed
# these and a replay had to show them. The other three of the kind (another
# range's marks, another stage's output, the empty value) are found by the
# same checks in the parity gate, and are not proven again here.
step blockchain-wired-layer "another layer's weights: challenged, shown, and voided by Raster's proof" \
    wired_lie wired-layer honest "$small_specification" range_p1_l2 --fault arrangement --input layer
# A list of stages that is not the pipeline's: a fault of the layout, which
# is of no one stage and is read from the claim's header.
step blockchain-wired-stages "a stage left out: voided by Raster's proof of its header" \
    header_lie wired-stages honest "$small_specification" --stage range_p1_l2 --fault stages

# The honest claim, challenged falsely in the two ways no fault proof
# answers. The trace is the one the challenger of the lying claim posted for
# the same stage.
step blockchain-false-linked "honest claim, a wrongly linked checkpoint given: dismissed by Raster's proof" \
    false_challenge false-linked honest "$small_specification" range_p1_l2 "$out/wired-layer.commitment" \
    "linking proof" "$out/wired-layer-lie"
step blockchain-false-relabelled "honest claim, its own checkpoint relabelled: dismissed by showing it" \
    false_challenge false-relabelled honest "$small_specification" range_p1_l2 "$out/wired-layer.commitment" \
    "showing"

# The two rules a contract judges itself, of a checkpoint that is known:
# Raster's proofs begin from reading a stage's input list, and the last stage
# is too short to replay.
step blockchain-unreadable "input list nobody can read: challenged, shown, and voided by the contract's rule" \
    unreadable_lie unreadable honest "$small_specification" $stage
step blockchain-read-check "part of the output read from an earlier check: voided by the contract's rule" \
    read_check_lie read-check honest "$small_specification"

# A lie about what a stage's program gives: wired as the pipeline is, and
# settled by a replay of the stage.
step blockchain-output "another output: challenged by a replay" \
    replayed_lie output honest "$small_specification" range_p1_l2 yes yes

forged_verdict() {
    local check
    check=$(last_check "$(cat "$out/$2.submission")")
    replayed_lie "$1" "$2" "$3" "$check" "$4" no --fault verdict
}
step blockchain-forged-verdict "forged verdict: arrives valid, found at the last check" \
    forged_verdict forged-verdict other-ids "$small_specification" no

# A relay: two models, the second on the first one's output. Its submission
# holds the relay's record, which the contract holds to the first inference's
# claim record and to the recipe the procedure pins.
if [ -f "$relay_specification" ]; then
    step blockchain-relay-claim "relay: an honest claim built" \
        build_claim relay-honest "$relay_specification"
    step blockchain-relay-honest "relay: taken, and every question refused" \
        honest_claim relay-honest "$relay_specification"
    step blockchain-relay-wired "relay, another range's marks in the second inference: challenged, shown, and voided by Raster's proof" \
        wired_lie relay-wired relay-honest "$relay_specification" m1_prompt_check_p1 --fault arrangement --input marks
else
    echo "the parity run has no relay scenario at $relay_specification: run the parity gate again" >&2
    failed=1
fi

if [ -n "$real_specification" ]; then
    step blockchain-real-claims "real model: an honest claim and one of other ids built" \
        build_claims real- "$real_specification"
    # One wiring proof of a real model's claim. The proof opens a few
    # checkpoints of the list and reads one stage's input list, and nothing
    # of the model.
    step blockchain-real-wired "real model, another layer's weights: challenged, shown, and voided by Raster's proof" \
        wired_lie real-wired real-honest "$real_specification" range_p0_l1 --fault arrangement --input layer
    step blockchain-real-output "real model, another output: challenged by a replay" \
        replayed_lie real-output real-honest "$real_specification" range_p0_l1 yes no
    step blockchain-real-verdict "real model, forged verdict: challenged by a replay" \
        forged_verdict real-verdict real-other-ids "$real_specification" yes
fi

exit $failed

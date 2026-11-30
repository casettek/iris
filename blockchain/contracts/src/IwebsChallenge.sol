// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "./IwebsTypes.sol";
import "./IwebsEncoding.sol";
import "./IwebsRegistry.sol";
import "./DataRootOracle.sol";
import "./RasterJournal.sol";
import "./RasterClaim.sol";
import "./InputManifest.sol";
import {IRiscZeroVerifier} from "risc0/IRiscZeroVerifier.sol";

/// A challenge of one stage of a claim, and the ways it is dismissed:
/// `blockchain_rules::checks`' `admit_challenge`, `check_fault_proof`,
/// `linking_proof_dismisses` and `showing_dismisses`. Every error is the Rust
/// refusal of the same name.
///
/// A claim posts the hashes of its checkpoints and not the checkpoints, so a
/// challenger does not see the claim's checkpoint of a stage whose hash is
/// not its own. It gives its own checkpoint of that stage, with the input
/// list it commits to and the trace of its run. Nothing here says that
/// checkpoint is the right one. Whoever defends the claim shows that it is
/// not, in one of three ways:
///
/// - its execution is wrong: a Raster fault proof of the trace
///   (`faultProof`);
/// - its linking is wrong: a proof of Raster's check program that it ran
///   another program than the stage's or loaded a wrong input (`dismiss`).
///   The proof is of the claim's header with the challenger's checkpoint in
///   the stage's place, so it holds that checkpoint to the claim's own
///   earlier ones;
/// - it disputes nothing: the claim's own checkpoint, shown, has the same
///   outputs (`dismiss`). A hash covers a stage's label, which Raster does
///   not judge, so a challenger can give the right checkpoint under another
///   label with an honest trace, and no proof refutes a right checkpoint.
///
/// A challenge nothing dismisses stands. What follows from that is not here.
///
/// Also here is the check of a posted blob, which a claim's arrival makes
/// too. Deployed by itself and linked into the claims contract, which works
/// on its own storage through it and is near the size a contract may be.
library IwebsChallenge {
    // What was posted.
    error NothingPosted();
    error NotIncluded(uint256 blob);
    error ExpiresTooSoon(uint256 blob);
    error NotProven(uint256 blob);
    error AnotherSubmitter(uint256 blob);
    error TraceBodyNotPosted();
    // A challenge.
    error UnknownClaim(bytes32 id);
    error AlreadySubmitted(bytes32 id);
    error ChallengePeriodOver();
    error NotTheCheckpoint();
    error NotDisputed();
    error UnapprovedProgram(bytes32 program);
    error NotTheInputManifest();
    error UnreadableInputList();
    // The shape of a challenger's trace: `raster_prover::challenge`'s
    // admission of it.
    error TraceTooShort();
    error WindowSizeNotProtocol();
    error NonCanonicalBitsPerItem();
    // A dismissal.
    error UnknownChallenge(bytes32 id);
    error AlreadyDismissed(bytes32 id);
    error NotAFaultVerdict();
    error TransitionImageIdMismatch();
    error AuthorizationImageIdMismatch();
    error AnotherTraceCommitment();
    error AnotherProgram();
    error AnotherInputManifest();
    error NotALinkingFault();
    error AnotherClaim();
    error AnotherOutput();
    error ProofNotVerified();

    /// `check_posted`: every blob is in a block whose root the oracle has, is
    /// retrievable until `neededUntil`, is attested, and was posted for
    /// `submitter`.
    function checkPosted(
        DataRootOracle oracle,
        address attester,
        uint64 retention,
        PostedBlob[] memory blobs,
        address submitter,
        uint64 neededUntil
    ) public view {
        if (blobs.length == 0) revert NothingPosted();
        for (uint256 i = 0; i < blobs.length; i++) {
            (bytes32 dataRoot, uint64 time) = oracle.blockOf(blobs[i].height);
            if (time == 0 || dataRoot != blobs[i].dataRoot) revert NotIncluded(i);
            if (time + retention < neededUntil) revert ExpiresTooSoon(i);
            if (_signer(IwebsEncoding.attestationDigest(blobs[i]), blobs[i].signature) != attester) {
                revert NotProven(i);
            }
            if (blobs[i].contents.submitter != submitter) revert AnotherSubmitter(i);
        }
    }

    function _signer(bytes32 digest, bytes memory signature) private pure returns (address) {
        if (signature.length != 65) {
            return address(0);
        }
        bytes32 r;
        bytes32 s;
        uint8 v;
        assembly {
            r := mload(add(signature, 0x20))
            s := mload(add(signature, 0x40))
            v := byte(0, mload(add(signature, 0x60)))
        }
        return ecrecover(digest, v, r, s);
    }

    /// What a contract is deployed with that a challenge is held to.
    struct Posting {
        IwebsRegistry registry;
        DataRootOracle oracle;
        address attester;
        uint64 retention;
        uint64 challengePeriod;
        uint64 faultProofPeriod;
    }

    /// Take a challenge, ABI-encoded, and admit it or revert with why not.
    /// It disputes one stage of an accepted claim: the challenger opens the
    /// hash the claim has at that stage, gives its own checkpoint of the
    /// stage with the input list that commits to, and has posted the body of
    /// its trace.
    function admit(
        mapping(bytes32 => Accepted) storage claims,
        mapping(bytes32 => Admitted) storage challenges,
        Posting memory posting,
        bytes calldata encoded
    ) public returns (bytes32 challengeId, bytes32 claimId, address challenger, uint32 stage) {
        Challenge memory challenge = abi.decode(encoded, (Challenge));
        Accepted memory claim = claims[challenge.claimId];
        if (claim.submittedAt == 0) revert UnknownClaim(challenge.claimId);
        if (block.timestamp > claim.submittedAt + posting.challengePeriod) revert ChallengePeriodOver();

        // The hash the claim has at the stage, and the root its list would
        // have with the challenger's checkpoint there.
        (bool placed, bytes32 root) =
            RasterClaim.rootFrom(claim.checkpointCount, challenge.claimed, challenge.stage, challenge.path);
        if (!placed || root != claim.checkpointsRoot) revert NotTheCheckpoint();
        bytes32 leaf = RasterClaim.checkpointLeaf(challenge.checkpoint);
        if (leaf == challenge.claimed) revert NotDisputed();
        // No stage of the procedure runs a program outside the approved
        // set, so no proof is asked of anyone for such a checkpoint.
        if (posting.registry.stageOf(claim.procedure, challenge.checkpoint.program) == bytes32(0)) {
            revert UnapprovedProgram(challenge.checkpoint.program);
        }
        // Raster's proofs begin from reading a stage's input list, so a
        // defender is given one it can make a proof of.
        if (sha256(challenge.manifest) != challenge.checkpoint.inputCommitment) revert NotTheInputManifest();
        (bool readable,,) = InputManifest.commitmentOf(challenge.manifest, "");
        if (!readable) revert UnreadableInputList();
        // The trace is in the one shape the protocol fixes for its length. A
        // window the challenger chose, or another packing of the fingerprint,
        // is a trace no defender is held to answer.
        uint64 window = IwebsEncoding.protocolWindow(challenge.header.fingerprintLen);
        if (window == 0) revert TraceTooShort();
        if (challenge.header.windowSize != window) revert WindowSizeNotProtocol();
        if (challenge.header.bitsPerItem != IwebsEncoding.protocolBitsPerItem(window)) {
            revert NonCanonicalBitsPerItem();
        }
        bytes32 traceHeaderDigest = IwebsEncoding.traceHeaderDigest(challenge.header);

        checkPosted(
            posting.oracle,
            posting.attester,
            posting.retention,
            challenge.availability,
            challenge.challenger,
            uint64(block.timestamp) + posting.faultProofPeriod
        );
        bool body;
        for (uint256 i = 0; i < challenge.availability.length && !body; i++) {
            bytes32[] memory bodies = challenge.availability[i].contents.traceBodies;
            for (uint256 j = 0; j < bodies.length && !body; j++) {
                body = bodies[j] == traceHeaderDigest;
            }
        }
        if (!body) revert TraceBodyNotPosted();

        challengeId = sha256(abi.encode(challenge));
        if (challenges[challengeId].challengedAt != 0) revert AlreadySubmitted(challengeId);
        (, root) = RasterClaim.rootFrom(claim.checkpointCount, leaf, challenge.stage, challenge.path);
        challenges[challengeId] = Admitted({
            claimId: challenge.claimId,
            challenger: challenge.challenger,
            stage: challenge.stage,
            traceHeaderDigest: traceHeaderDigest,
            claimedOutput: challenge.checkpoint.outputSha256,
            challengedAt: uint64(block.timestamp),
            program: challenge.checkpoint.program,
            inputCommitment: challenge.checkpoint.inputCommitment,
            dismissedAt: 0,
            outputCommitment: challenge.checkpoint.outputCommitment,
            swappedRoot: root
        });
        return (challengeId, challenge.claimId, challenge.challenger, challenge.stage);
    }

    /// Hold a Groth16 seal to a program and its journal. The verifier
    /// reverts on a proof it does not take, with its own errors or with
    /// none.
    function _verify(IRiscZeroVerifier verifier, bytes memory seal, bytes32 imageId, bytes memory journal)
        private
        view
    {
        try verifier.verify(seal, imageId, sha256(journal)) {}
        catch {
            revert ProofNotVerified();
        }
    }

    function _open(mapping(bytes32 => Admitted) storage challenges, bytes32 id)
        private
        view
        returns (Admitted storage challenge)
    {
        challenge = challenges[id];
        if (challenge.challengedAt == 0) revert UnknownChallenge(id);
        if (challenge.dismissedAt != 0) revert AlreadyDismissed(id);
    }

    /// Show a challenger's trace false: `encoded` is a `FaultProof`, a Raster
    /// fault proof as `iwebs fault prove` writes it.
    ///
    /// A challenge states that honest execution of its checkpoint's program
    /// on its inputs gives its output, and posts the trace of that
    /// execution. A fault proof is a window of that trace re-executed in
    /// RISC Zero, ending at a step the trace gets wrong. So the challenge is
    /// dismissed when the proof is one of Raster's transition program, has
    /// reached that verdict, and is about this challenge: the trace it
    /// posted, the checkpoint's program and the checkpoint's inputs. These
    /// are the checks of `raster_core::pipeline::defend` for a refutation,
    /// made here.
    ///
    /// Anyone may send it: the proof says the same whoever holds it. No
    /// clock is read, and nothing follows from a dismissal yet.
    function faultProof(
        mapping(bytes32 => Admitted) storage challenges,
        IRiscZeroVerifier verifier,
        bytes32 transitionImageId,
        bytes32 authorizationImageId,
        bytes calldata encoded
    ) public returns (bytes32, bytes32) {
        FaultProof memory proof = abi.decode(encoded, (FaultProof));
        Admitted storage challenge = _open(challenges, proof.challengeId);

        FaultVerdict memory verdict = RasterJournal.read(proof.journal);
        if (!verdict.finished) revert NotAFaultVerdict();
        // The journal names the programs its own earlier steps and its inputs
        // were checked by. A proof that names others was checked by nothing
        // this contract knows.
        if (verdict.transitionImageId != transitionImageId) revert TransitionImageIdMismatch();
        if (verdict.authorizationImageId != authorizationImageId) revert AuthorizationImageIdMismatch();
        if (verdict.refutedTrace != challenge.traceHeaderDigest) revert AnotherTraceCommitment();
        if (verdict.program != challenge.program) revert AnotherProgram();
        if (verdict.inputManifest != challenge.inputCommitment) revert AnotherInputManifest();

        _verify(verifier, proof.seal, transitionImageId, proof.journal);

        challenge.dismissedAt = uint64(block.timestamp);
        return (proof.challengeId, challenge.claimId);
    }

    /// Dismiss a challenge with no fault proof of its trace: `encoded` is a
    /// `Dismissal`, which says which way and gives what shows it.
    function dismiss(
        mapping(bytes32 => Accepted) storage claims,
        mapping(bytes32 => Admitted) storage challenges,
        IRiscZeroVerifier verifier,
        bytes32 authorizationImageId,
        bytes32 pipelineCheckImageId,
        bytes calldata encoded
    ) public returns (bytes32, bytes32) {
        Dismissal memory shown = abi.decode(encoded, (Dismissal));
        Admitted storage challenge = _open(challenges, shown.challengeId);
        Accepted memory claim = claims[challenge.claimId];

        if (shown.way == DismissalWay.Linking) {
            // `linking_proof_dismisses`: a proof of Raster's check program
            // that states a fault of the challenged stage's program or of an
            // input it loaded, of the claim's header over the root the
            // challenger's checkpoint gives. Any other fault is refused: a
            // header with one checkpoint swapped can have a fault that is
            // not of that checkpoint's making.
            CheckVerdict memory verdict = RasterJournal.readCheck(shown.journal);
            if (!verdict.fault) revert NotAFaultVerdict();
            if (verdict.kind > 1 || verdict.stage != challenge.stage) revert NotALinkingFault();
            // A header ends in its checkpoints root, so the claim's header
            // with another root is its start and that root.
            if (
                keccak256(shown.headerStart) != claim.headerStart
                    || verdict.claimDigest != sha256(abi.encodePacked(shown.headerStart, challenge.swappedRoot))
            ) revert AnotherClaim();
            if (verdict.authorized && verdict.authorizationImageId != authorizationImageId) {
                revert AuthorizationImageIdMismatch();
            }
            _verify(verifier, shown.seal, pipelineCheckImageId, shown.journal);
        } else {
            // `showing_dismisses`: the claim's own checkpoint of the stage,
            // with the input list it commits to, has the challenger's
            // outputs. It is then a checkpoint anyone can open, and every
            // rule of `voidClaim` holds it.
            if (
                !RasterClaim.opens(
                    claim.checkpointsRoot,
                    claim.checkpointCount,
                    RasterClaim.checkpointLeaf(shown.checkpoint),
                    challenge.stage,
                    shown.path
                )
            ) revert NotTheCheckpoint();
            if (sha256(shown.manifest) != shown.checkpoint.inputCommitment) revert NotTheInputManifest();
            if (
                shown.checkpoint.outputSha256 != challenge.claimedOutput
                    || shown.checkpoint.outputCommitment != challenge.outputCommitment
            ) revert AnotherOutput();
        }

        challenge.dismissedAt = uint64(block.timestamp);
        return (shown.challengeId, challenge.claimId);
    }
}

// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "./IwebsTypes.sol";
import "./IwebsEncoding.sol";
import "./IwebsRegistry.sol";
import "./DataRootOracle.sol";
import "./RasterJournal.sol";
import "./RasterClaim.sol";
import {IRiscZeroVerifier} from "risc0/IRiscZeroVerifier.sol";

/// One-round non-interactive challenge and defence of a claim:
///
/// - A claim posts only its run inputs and the canonical hashes of its
///   checkpoints (32 bytes per stage).
/// - A challenger runs the pipeline on the posted inputs and submits one
///   challenge (`admit`): either `Pipeline` (layout or result fault) or
///   `Stage` at the first stage whose canonical hash differs, giving only the
///   claim's opened hash, the challenger's trace header (`H_C`), its claimed
///   output (`O'`), and the posted trace body. No checkpoint or input list
///   is submitted or parsed on chain.
/// - Anyone refutes an admitted challenge in one call (`defend`) with a
///   Groth16 proof of Raster's `pipeline_defence` guest:
///     - `Pipeline`: `Consistent` over the pipeline scope.
///     - `Stage`: `Refuted` (trace diverged from honest execution of the
///       claim's canonical stage), `Mislabelled` (trace is honest but ends in
///       an output other than `O'`), or `Consistent` + opened checkpoint when
///       `O'` already equals the claim's consistent stage output.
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
    error EmptyClaimedOutput();
    error MalformedChallenge();
    // The shape of a challenger's trace: `raster_prover::challenge`'s
    // admission of it.
    error TraceTooShort();
    error WindowSizeNotProtocol();
    error NonCanonicalBitsPerItem();
    // A defence.
    error UnknownChallenge(bytes32 id);
    error AlreadyDismissed(bytes32 id);
    error AnotherClaim();
    error AnotherScope();
    error InvalidDefenceReason();
    error ConsistencyImageIdMismatch();
    error TransitionImageIdMismatch();
    error AuthorizationImageIdMismatch();
    error AnotherTraceCommitment();
    error OutputIsTheClaimed();
    error AnotherOutput();
    error ProofNotVerified();

    uint8 private constant REASON_CONSISTENT = 0;
    uint8 private constant REASON_REFUTED = 1;
    uint8 private constant REASON_MISLABELLED = 2;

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

    /// The pinned Raster proof program image IDs a defence is held to.
    struct Programs {
        bytes32 transitionImageId;
        bytes32 authorizationImageId;
        bytes32 pipelineCheckImageId;
        bytes32 pipelineDefenceImageId;
    }

    /// Take a challenge, ABI-encoded, and admit it or revert with why not.
    function admit(
        mapping(bytes32 => Accepted) storage claims,
        mapping(bytes32 => Admitted) storage challenges,
        Posting memory posting,
        bytes calldata encoded
    ) public returns (bytes32 challengeId, bytes32 claimId, address challenger, ChallengeScope scope, uint32 stage) {
        Challenge memory challenge = abi.decode(encoded, (Challenge));
        Accepted memory claim = claims[challenge.claimId];
        if (claim.submittedAt == 0) revert UnknownClaim(challenge.claimId);
        if (block.timestamp > claim.submittedAt + posting.challengePeriod) revert ChallengePeriodOver();

        bytes32 traceHeaderDigest;
        if (challenge.scope == ChallengeScope.Stage) {
            if (
                !RasterClaim.opens(
                    claim.checkpointsRoot, claim.checkpointCount, challenge.claimed, challenge.stage, challenge.path
                )
            ) revert NotTheCheckpoint();
            if (challenge.claimedOutput == bytes32(0)) revert EmptyClaimedOutput();

            uint64 window = IwebsEncoding.protocolWindow(challenge.header.fingerprintLen);
            if (window == 0) revert TraceTooShort();
            if (challenge.header.windowSize != window) revert WindowSizeNotProtocol();
            if (challenge.header.bitsPerItem != IwebsEncoding.protocolBitsPerItem(window)) {
                revert NonCanonicalBitsPerItem();
            }
            traceHeaderDigest = IwebsEncoding.traceHeaderDigest(challenge.header);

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
        } else {
            if (
                challenge.stage != 0 || challenge.claimed != bytes32(0) || challenge.path.length != 0
                    || challenge.claimedOutput != bytes32(0) || challenge.availability.length != 0
            ) revert MalformedChallenge();
        }

        challengeId = sha256(abi.encode(challenge));
        if (challenges[challengeId].challengedAt != 0) revert AlreadySubmitted(challengeId);
        challenges[challengeId] = Admitted({
            claimId: challenge.claimId,
            challenger: challenge.challenger,
            scope: challenge.scope,
            stage: challenge.stage,
            traceHeaderDigest: traceHeaderDigest,
            claimedOutput: challenge.claimedOutput,
            challengedAt: uint64(block.timestamp),
            dismissedAt: 0
        });
        return (challengeId, challenge.claimId, challenge.challenger, challenge.scope, challenge.stage);
    }

    /// Hold a Groth16 seal to a program and its journal.
    function _verify(IRiscZeroVerifier verifier, bytes memory seal, bytes32 imageId, bytes memory journal)
        private
        view
    {
        try verifier.verify(seal, imageId, sha256(journal)) {}
        catch {
            revert ProofNotVerified();
        }
    }

    /// Refute an admitted challenge in one call with a Groth16 proof of
    /// Raster's `pipeline_defence` guest.
    function defend(
        mapping(bytes32 => Accepted) storage claims,
        mapping(bytes32 => Admitted) storage challenges,
        IRiscZeroVerifier verifier,
        Programs memory programs,
        bytes calldata encoded
    ) public returns (bytes32, bytes32) {
        Defence memory defence = abi.decode(encoded, (Defence));
        Admitted storage challenge = challenges[defence.challengeId];
        if (challenge.challengedAt == 0) revert UnknownChallenge(defence.challengeId);
        if (challenge.dismissedAt != 0) revert AlreadyDismissed(defence.challengeId);
        Accepted memory claim = claims[challenge.claimId];

        DefenceVerdict memory verdict = RasterJournal.readDefence(defence.journal);
        if (verdict.claimDigest != claim.claimDigest) revert AnotherClaim();
        if (verdict.consistencyImageId != programs.pipelineCheckImageId) revert ConsistencyImageIdMismatch();
        if (verdict.authorized && verdict.authorizationImageId != programs.authorizationImageId) {
            revert AuthorizationImageIdMismatch();
        }
        if (verdict.hasTransition && verdict.transitionImageId != programs.transitionImageId) {
            revert TransitionImageIdMismatch();
        }

        if (challenge.scope == ChallengeScope.Pipeline) {
            if (!verdict.isPipeline) revert AnotherScope();
            if (verdict.reason != REASON_CONSISTENT) revert InvalidDefenceReason();
        } else {
            if (verdict.isPipeline || verdict.stage != challenge.stage) revert AnotherScope();
            if (verdict.reason == REASON_REFUTED) {
                if (!verdict.hasTransition || !verdict.authorized) revert InvalidDefenceReason();
                if (!verdict.hasTrace || verdict.traceCommitment != challenge.traceHeaderDigest) {
                    revert AnotherTraceCommitment();
                }
            } else if (verdict.reason == REASON_MISLABELLED) {
                if (!verdict.hasTransition || !verdict.authorized) revert InvalidDefenceReason();
                if (!verdict.hasTrace || verdict.traceCommitment != challenge.traceHeaderDigest) {
                    revert AnotherTraceCommitment();
                }
                if (!verdict.hasAttestedOutput || verdict.attestedOutput == challenge.claimedOutput) {
                    revert OutputIsTheClaimed();
                }
            } else if (verdict.reason == REASON_CONSISTENT) {
                // Malicious challenger submitted the claim's own output on a
                // consistent stage: the defence proved canonical consistency
                // of this stage, and opening the checkpoint confirms its
                // output already equals `challenge.claimedOutput`.
                if (
                    !RasterClaim.opens(
                        claim.checkpointsRoot,
                        claim.checkpointCount,
                        RasterClaim.checkpointLeaf(defence.checkpoint),
                        challenge.stage,
                        defence.path
                    )
                ) revert NotTheCheckpoint();
                if (defence.checkpoint.outputSha256 != challenge.claimedOutput) revert AnotherOutput();
            } else {
                revert InvalidDefenceReason();
            }
        }

        _verify(verifier, defence.seal, programs.pipelineDefenceImageId, defence.journal);
        challenge.dismissedAt = uint64(block.timestamp);
        return (defence.challengeId, challenge.claimId);
    }
}

// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "../src/IwebsClaims.sol";
import {IRiscZeroVerifier, Receipt} from "risc0/IRiscZeroVerifier.sol";

/// The part of Foundry's test host this file uses.
interface DefenceVm {
    function expectRevert(bytes4 selector) external;
    function expectRevert(bytes calldata data) external;
}

contract MockDefenceVerifier is IRiscZeroVerifier {
    error InvalidSeal();

    function validSeal(bytes32 imageId, bytes memory journal) external pure returns (bytes memory) {
        return abi.encodePacked(keccak256(abi.encode(imageId, sha256(journal))));
    }

    function verify(bytes calldata seal, bytes32 imageId, bytes32 journalDigest) external pure {
        bytes32 expected = keccak256(abi.encode(imageId, journalDigest));
        if (seal.length != 32 || bytes32(seal) != expected) revert InvalidSeal();
    }

    function verifyIntegrity(Receipt calldata) external pure {
        revert InvalidSeal();
    }
}

/// Claims contract helper that installs a claim and an admitted challenge
/// directly so `defendChallenge` can be tested across every scope and reason.
contract HeldDefenceClaims is IwebsClaims {
    constructor(
        IRiscZeroVerifier verifier_,
        bytes32 transition_,
        bytes32 authorization_,
        bytes32 check_,
        bytes32 defence_
    )
        IwebsClaims(
            IwebsRegistry(address(1)),
            DataRootOracle(address(1)),
            address(1),
            0,
            0,
            0,
            verifier_,
            transition_,
            authorization_,
            check_,
            defence_
        )
    {}

    function holdClaim(bytes32 claimId, uint32 count, bytes32 root, bytes32 claimDigest) external {
        claims[claimId] = Accepted({
            procedure: bytes32(uint256(1)),
            claimer: address(2),
            checkpointCount: count,
            checkpointsRoot: root,
            submittedAt: 1,
            claimDigest: claimDigest,
            statedDigest: bytes32(0)
        });
    }

    function holdChallenge(
        bytes32 challengeId,
        bytes32 claimId,
        ChallengeScope scope,
        uint32 stage,
        bytes32 traceHeaderDigest,
        bytes32 claimedOutput
    ) external {
        challenges[challengeId] = Admitted({
            claimId: claimId,
            challenger: address(3),
            scope: scope,
            stage: stage,
            traceHeaderDigest: traceHeaderDigest,
            claimedOutput: claimedOutput,
            challengedAt: 1,
            dismissedAt: 0
        });
    }
}

/// Tests `RasterJournal.readDefence` and `IwebsClaims.defendChallenge` across
/// all scopes (`Pipeline`, `Stage`) and reasons (`Consistent`, `Refuted`,
/// `Mislabelled`), plus every revert path.
contract DefenceProofTest {
    DefenceVm private constant vm = DefenceVm(address(uint160(uint256(keccak256("hevm cheat code")))));

    bytes32 private constant CLAIM_ID = bytes32(uint256(0xc1a13));
    bytes32 private constant CHALLENGE_ID = bytes32(uint256(0xc4a11e46e));
    bytes32 private constant CHALLENGE_DIGEST = bytes32(uint256(0x1111));
    bytes32 private constant CLAIM_DIGEST = bytes32(uint256(0x2222));
    bytes32 private constant STRUCTURE_DIGEST = bytes32(uint256(0x3333));
    bytes32 private constant TRACE_DIGEST = bytes32(uint256(0x4444));
    bytes32 private constant CLAIMED_OUTPUT = bytes32(uint256(0x5555));
    bytes32 private constant HONEST_OUTPUT = bytes32(uint256(0x6666));
    bytes32 private constant TRANSITION_ID = bytes32(uint256(0x7a7a));
    bytes32 private constant AUTHORIZATION_ID = bytes32(uint256(0xa0a0));
    bytes32 private constant CHECK_ID = bytes32(uint256(0x5c5c));
    bytes32 private constant DEFENCE_ID = bytes32(uint256(0xdefe));

    MockDefenceVerifier private verifier;
    Checkpoint private stage0;
    Checkpoint private stage1;
    bytes32 private root;
    bytes32[] private pathForStage1;

    function setUp() public {
        verifier = new MockDefenceVerifier();
        stage0 = Checkpoint({
            program: bytes32(uint256(0x10)),
            inputCommitment: bytes32(uint256(0x11)),
            outputCommitment: bytes32(uint256(0x12)),
            outputSha256: bytes32(uint256(0x13))
        });
        stage1 = Checkpoint({
            program: bytes32(uint256(0x20)),
            inputCommitment: bytes32(uint256(0x21)),
            outputCommitment: bytes32(uint256(0x22)),
            outputSha256: HONEST_OUTPUT
        });
        bytes32 leaf0 = RasterClaim.checkpointLeaf(stage0);
        bytes32 leaf1 = RasterClaim.checkpointLeaf(stage1);
        root = sha256(abi.encodePacked(uint8(0), leaf0, leaf1));
        pathForStage1 = new bytes32[](1);
        pathForStage1[0] = leaf0;
    }

    function _word(uint32 value) private pure returns (bytes memory) {
        return abi.encodePacked(uint8(value), uint8(value >> 8), uint8(value >> 16), uint8(value >> 24));
    }

    function _byteWords(bytes32 hash) private pure returns (bytes memory out) {
        out = new bytes(128);
        for (uint256 i = 0; i < 32; i++) {
            out[i * 4] = hash[i];
        }
    }

    function _byteVec32(bytes32 hash) private pure returns (bytes memory) {
        return abi.encodePacked(_word(32), _byteWords(hash));
    }

    function _optByteVec32(bool present, bytes32 hash) private pure returns (bytes memory) {
        if (!present) return _word(0);
        return abi.encodePacked(_word(1), _byteVec32(hash));
    }

    struct JournalParams {
        bytes32 claimDigest;
        bool isPipeline;
        uint32 stage;
        uint8 reason;
        bool hasTrace;
        bytes32 trace;
        bool hasAttested;
        bytes32 attested;
        bytes32 checkId;
        bool hasAuth;
        bytes32 authId;
        bool hasTrans;
        bytes32 transId;
    }

    function _encodeJournal(JournalParams memory p) private pure returns (bytes memory) {
        bytes memory scope = p.isPipeline ? _word(1) : abi.encodePacked(_word(0), _word(p.stage));
        return abi.encodePacked(
            _byteWords(CHALLENGE_DIGEST),
            _byteWords(p.claimDigest),
            _byteWords(STRUCTURE_DIGEST),
            scope,
            _word(p.reason),
            _optByteVec32(p.hasTrace, p.trace),
            _optByteVec32(p.hasAttested, p.attested),
            _byteVec32(p.checkId),
            _optByteVec32(p.hasAuth, p.authId),
            _optByteVec32(p.hasTrans, p.transId)
        );
    }

    function _claims() private returns (HeldDefenceClaims claims) {
        claims = new HeldDefenceClaims(verifier, TRANSITION_ID, AUTHORIZATION_ID, CHECK_ID, DEFENCE_ID);
        claims.holdClaim(CLAIM_ID, 2, root, CLAIM_DIGEST);
    }

    function _dismissedAt(HeldDefenceClaims claims) private view returns (uint64 dismissedAt) {
        (,,,,,,, dismissedAt) = claims.challenges(CHALLENGE_ID);
    }

    function _encodeDefence(bytes memory journal, bytes memory seal, Checkpoint memory cp, bytes32[] memory path)
        private
        pure
        returns (bytes memory)
    {
        return abi.encode(Defence({challengeId: CHALLENGE_ID, journal: journal, seal: seal, checkpoint: cp, path: path}));
    }

    function _encodeDefenceNoOpen(bytes memory journal, bytes memory seal) private pure returns (bytes memory) {
        Checkpoint memory empty;
        return _encodeDefence(journal, seal, empty, new bytes32[](0));
    }

    // ----------------------------------------------------------------- Pipeline

    function test_pipeline_consistent_dismisses_once() public {
        HeldDefenceClaims claims = _claims();
        claims.holdChallenge(CHALLENGE_ID, CLAIM_ID, ChallengeScope.Pipeline, 0, bytes32(0), bytes32(0));

        bytes memory journal = _encodeJournal(
            JournalParams({
                claimDigest: CLAIM_DIGEST,
                isPipeline: true,
                stage: 0,
                reason: 0,
                hasTrace: false,
                trace: bytes32(0),
                hasAttested: false,
                attested: bytes32(0),
                checkId: CHECK_ID,
                hasAuth: false,
                authId: bytes32(0),
                hasTrans: false,
                transId: bytes32(0)
            })
        );
        bytes memory seal = verifier.validSeal(DEFENCE_ID, journal);
        bytes memory encoded = _encodeDefenceNoOpen(journal, seal);

        require(_dismissedAt(claims) == 0, "dismissed before");
        claims.defendChallenge(encoded);
        require(_dismissedAt(claims) == uint64(block.timestamp), "not dismissed");

        vm.expectRevert(abi.encodeWithSelector(IwebsChallenge.AlreadyDismissed.selector, CHALLENGE_ID));
        claims.defendChallenge(encoded);
    }

    function _signedDefence(JournalParams memory p) private view returns (bytes memory) {
        bytes memory j = _encodeJournal(p);
        return _encodeDefenceNoOpen(j, verifier.validSeal(DEFENCE_ID, j));
    }

    function test_pipeline_rejects_wrong_scope_or_reason() public {
        HeldDefenceClaims claims = _claims();
        claims.holdChallenge(CHALLENGE_ID, CLAIM_ID, ChallengeScope.Pipeline, 0, bytes32(0), bytes32(0));

        // Stage scope on Pipeline challenge.
        bytes memory wrongScope = _signedDefence(
            JournalParams({
                claimDigest: CLAIM_DIGEST,
                isPipeline: false,
                stage: 0,
                reason: 0,
                hasTrace: false,
                trace: bytes32(0),
                hasAttested: false,
                attested: bytes32(0),
                checkId: CHECK_ID,
                hasAuth: false,
                authId: bytes32(0),
                hasTrans: false,
                transId: bytes32(0)
            })
        );
        vm.expectRevert(IwebsChallenge.AnotherScope.selector);
        claims.defendChallenge(wrongScope);

        // Refuted reason on Pipeline challenge.
        bytes memory wrongReason = _signedDefence(
            JournalParams({
                claimDigest: CLAIM_DIGEST,
                isPipeline: true,
                stage: 0,
                reason: 1,
                hasTrace: false,
                trace: bytes32(0),
                hasAttested: false,
                attested: bytes32(0),
                checkId: CHECK_ID,
                hasAuth: false,
                authId: bytes32(0),
                hasTrans: false,
                transId: bytes32(0)
            })
        );
        vm.expectRevert(IwebsChallenge.InvalidDefenceReason.selector);
        claims.defendChallenge(wrongReason);
    }

    // --------------------------------------------------------- Stage: Refuted

    function _refutedParams() private pure returns (JournalParams memory) {
        return JournalParams({
            claimDigest: CLAIM_DIGEST,
            isPipeline: false,
            stage: 1,
            reason: 1,
            hasTrace: true,
            trace: TRACE_DIGEST,
            hasAttested: false,
            attested: bytes32(0),
            checkId: CHECK_ID,
            hasAuth: true,
            authId: AUTHORIZATION_ID,
            hasTrans: true,
            transId: TRANSITION_ID
        });
    }

    function _mislabelledParams() private pure returns (JournalParams memory) {
        return JournalParams({
            claimDigest: CLAIM_DIGEST,
            isPipeline: false,
            stage: 1,
            reason: 2,
            hasTrace: true,
            trace: TRACE_DIGEST,
            hasAttested: true,
            attested: HONEST_OUTPUT,
            checkId: CHECK_ID,
            hasAuth: true,
            authId: AUTHORIZATION_ID,
            hasTrans: true,
            transId: TRANSITION_ID
        });
    }

    function test_stage_refuted_dismisses_and_checks_bindings() public {
        HeldDefenceClaims claims = _claims();
        claims.holdChallenge(CHALLENGE_ID, CLAIM_ID, ChallengeScope.Stage, 1, TRACE_DIGEST, CLAIMED_OUTPUT);

        // Wrong claim digest.
        JournalParams memory p = _refutedParams();
        p.claimDigest = ~CLAIM_DIGEST;
        bytes memory encoded = _signedDefence(p);
        vm.expectRevert(IwebsChallenge.AnotherClaim.selector);
        claims.defendChallenge(encoded);

        // Wrong stage.
        p = _refutedParams();
        p.stage = 0;
        encoded = _signedDefence(p);
        vm.expectRevert(IwebsChallenge.AnotherScope.selector);
        claims.defendChallenge(encoded);

        // Wrong trace commitment.
        p = _refutedParams();
        p.trace = ~TRACE_DIGEST;
        encoded = _signedDefence(p);
        vm.expectRevert(IwebsChallenge.AnotherTraceCommitment.selector);
        claims.defendChallenge(encoded);

        // Wrong consistency / authorization / transition image IDs.
        p = _refutedParams();
        p.checkId = ~CHECK_ID;
        encoded = _signedDefence(p);
        vm.expectRevert(IwebsChallenge.ConsistencyImageIdMismatch.selector);
        claims.defendChallenge(encoded);

        p = _refutedParams();
        p.authId = ~AUTHORIZATION_ID;
        encoded = _signedDefence(p);
        vm.expectRevert(IwebsChallenge.AuthorizationImageIdMismatch.selector);
        claims.defendChallenge(encoded);

        p = _refutedParams();
        p.transId = ~TRANSITION_ID;
        encoded = _signedDefence(p);
        vm.expectRevert(IwebsChallenge.TransitionImageIdMismatch.selector);
        claims.defendChallenge(encoded);

        // Missing window image ID on Refuted.
        p = _refutedParams();
        p.hasTrans = false;
        encoded = _signedDefence(p);
        vm.expectRevert(IwebsChallenge.InvalidDefenceReason.selector);
        claims.defendChallenge(encoded);

        // Bad seal.
        bytes memory j = _encodeJournal(_refutedParams());
        encoded = _encodeDefenceNoOpen(j, "");
        vm.expectRevert(IwebsChallenge.ProofNotVerified.selector);
        claims.defendChallenge(encoded);

        // Valid Refuted defence dismisses.
        claims.defendChallenge(_signedDefence(_refutedParams()));
        require(_dismissedAt(claims) == uint64(block.timestamp), "not dismissed");
    }

    // ----------------------------------------------------- Stage: Mislabelled

    function test_stage_mislabelled_dismisses_only_when_output_differs() public {
        HeldDefenceClaims claims = _claims();
        claims.holdChallenge(CHALLENGE_ID, CLAIM_ID, ChallengeScope.Stage, 1, TRACE_DIGEST, CLAIMED_OUTPUT);

        // Attested output equal to challenger's claimedOutput is rejected.
        JournalParams memory same = _mislabelledParams();
        same.attested = CLAIMED_OUTPUT;
        bytes memory encodedSame = _signedDefence(same);
        vm.expectRevert(IwebsChallenge.OutputIsTheClaimed.selector);
        claims.defendChallenge(encodedSame);

        // Attested output differing from challenger's claimedOutput dismisses.
        claims.defendChallenge(_signedDefence(_mislabelledParams()));
        require(_dismissedAt(claims) == uint64(block.timestamp), "not dismissed");
    }

    // ------------------------------------------------------ Stage: Consistent

    function test_stage_consistent_dismisses_only_when_challenger_claimed_honest_output() public {
        JournalParams memory p = JournalParams({
            claimDigest: CLAIM_DIGEST,
            isPipeline: false,
            stage: 1,
            reason: 0,
            hasTrace: false,
            trace: bytes32(0),
            hasAttested: false,
            attested: bytes32(0),
            checkId: CHECK_ID,
            hasAuth: false,
            authId: bytes32(0),
            hasTrans: false,
            transId: bytes32(0)
        });
        bytes memory j = _encodeJournal(p);
        bytes memory seal = verifier.validSeal(DEFENCE_ID, j);

        // When challenger claimed a differing output, Consistent alone cannot dismiss.
        HeldDefenceClaims differing = _claims();
        differing.holdChallenge(CHALLENGE_ID, CLAIM_ID, ChallengeScope.Stage, 1, TRACE_DIGEST, CLAIMED_OUTPUT);
        vm.expectRevert(IwebsChallenge.AnotherOutput.selector);
        differing.defendChallenge(_encodeDefence(j, seal, stage1, pathForStage1));

        // When a malicious challenger claimed the claim's own honest output:
        HeldDefenceClaims matching = _claims();
        matching.holdChallenge(CHALLENGE_ID, CLAIM_ID, ChallengeScope.Stage, 1, TRACE_DIGEST, HONEST_OUTPUT);

        // Wrong checkpoint / missing Merkle path is rejected.
        vm.expectRevert(IwebsChallenge.NotTheCheckpoint.selector);
        matching.defendChallenge(_encodeDefence(j, seal, stage0, pathForStage1));
        vm.expectRevert(IwebsChallenge.NotTheCheckpoint.selector);
        matching.defendChallenge(_encodeDefence(j, seal, stage1, new bytes32[](0)));

        // Valid opening dismisses.
        matching.defendChallenge(_encodeDefence(j, seal, stage1, pathForStage1));
        require(_dismissedAt(matching) == uint64(block.timestamp), "not dismissed");
    }

    // ----------------------------------------------------------- Malformed & Unknown

    function test_unknown_challenge_and_malformed_journal_revert() public {
        HeldDefenceClaims claims = _claims();
        vm.expectRevert(abi.encodeWithSelector(IwebsChallenge.UnknownChallenge.selector, CHALLENGE_ID));
        claims.defendChallenge(_encodeDefenceNoOpen("", ""));

        claims.holdChallenge(CHALLENGE_ID, CLAIM_ID, ChallengeScope.Pipeline, 0, bytes32(0), bytes32(0));
        vm.expectRevert(RasterJournal.MalformedJournal.selector);
        claims.defendChallenge(_encodeDefenceNoOpen("", ""));
        vm.expectRevert(RasterJournal.MalformedJournal.selector);
        claims.defendChallenge(_encodeDefenceNoOpen(new bytes(64), ""));
    }
}

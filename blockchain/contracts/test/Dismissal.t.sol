// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "../src/IwebsClaims.sol";
import "../src/RasterVerifier.sol";

/// The part of Foundry's test host this file uses.
interface Vm {
    function readFile(string calldata path) external view returns (string memory);
    function parseJsonBytes(string calldata json, string calldata key) external pure returns (bytes memory);
    function parseJsonBytes32(string calldata json, string calldata key) external pure returns (bytes32);
    function expectRevert(bytes4 selector) external;
    function expectRevert(bytes calldata data) external;
}

/// The claims contract with a way to hold a claim and a challenge of it that
/// never arrived, so that a dismissal can be judged against them without a
/// registry or a posting behind them.
contract HeldDispute is IwebsClaims {
    constructor(IRiscZeroVerifier verifier_, bytes32 authorization, bytes32 check)
        IwebsClaims(
            IwebsRegistry(address(1)),
            DataRootOracle(address(1)),
            address(1),
            0,
            0,
            0,
            verifier_,
            bytes32(0),
            authorization,
            check
        )
    {}

    function hold(
        bytes32 claimId,
        bytes32 challengeId,
        uint32 count,
        bytes32 root,
        bytes32 headerStart,
        uint32 stage,
        Checkpoint memory challenged,
        bytes32 swappedRoot
    ) external {
        claims[claimId] = Accepted({
            procedure: bytes32(uint256(1)),
            claimer: address(2),
            checkpointCount: count,
            checkpointsRoot: root,
            submittedAt: 1,
            claimDigest: bytes32(0),
            statedDigest: bytes32(0),
            headerStart: headerStart
        });
        challenges[challengeId] = Admitted({
            claimId: claimId,
            challenger: address(3),
            stage: stage,
            traceHeaderDigest: bytes32(0),
            claimedOutput: challenged.outputSha256,
            challengedAt: 1,
            program: challenged.program,
            inputCommitment: challenged.inputCommitment,
            dismissedAt: 0,
            outputCommitment: challenged.outputCommitment,
            swappedRoot: swappedRoot
        });
    }
}

/// `dismissChallenge`, the two ways that are no fault proof of a trace.
///
/// A showing is judged here in full. A linking proof is judged on
/// `test/wiring_proof.json`, a real proof of Raster's check program: it is
/// refused for every challenge it is not of. That the contract takes one for
/// the challenge it is of is held on the local blockchains
/// (`just test-blockchain`), where the header it is of is made.
contract DismissalTest {
    Vm private constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));
    bytes32 private constant CLAIM = bytes32(uint256(0xc1a13));
    bytes32 private constant ID = bytes32(uint256(0xc4a11e46e));
    bytes private constant LIST = "{}";

    RasterVerifier private verifier;
    bytes private journal;
    bytes private seal;
    bytes32 private authorization;
    bytes32 private check;

    function setUp() public {
        verifier = new RasterVerifier();
        string memory proof = vm.readFile("test/wiring_proof.json");
        journal = vm.parseJsonBytes(proof, ".journal");
        seal = vm.parseJsonBytes(proof, ".seal");
        authorization = vm.parseJsonBytes32(proof, ".verdict.authorization_image_id");
        check = vm.parseJsonBytes32(proof, ".verdict.pipeline_check_image_id");
    }

    function _checkpoint(string memory stage, bytes32 output) private pure returns (Checkpoint memory) {
        return Checkpoint({
            stage: stage,
            program: bytes32(uint256(7)),
            inputCommitment: sha256(LIST),
            outputCommitment: output,
            outputSha256: ~output
        });
    }

    /// A claim of two checkpoints, and a challenge of the second.
    function _held(Checkpoint memory challenged) private returns (HeldDispute claims, bytes32[] memory path) {
        path = new bytes32[](1);
        path[0] = RasterClaim.checkpointLeaf(_checkpoint("first", bytes32(uint256(1))));
        bytes32 own = RasterClaim.checkpointLeaf(_checkpoint("second", bytes32(uint256(2))));
        bytes32 root = sha256(abi.encodePacked(uint8(0), path[0], own));
        (, bytes32 swapped) = RasterClaim.rootFrom(2, RasterClaim.checkpointLeaf(challenged), 1, path);
        claims = new HeldDispute(verifier, authorization, check);
        claims.hold(CLAIM, ID, 2, root, keccak256("start"), 1, challenged, swapped);
    }

    function _showing(Checkpoint memory shown, bytes32[] memory path, bytes memory list)
        private
        pure
        returns (bytes memory)
    {
        Dismissal memory dismissal;
        dismissal.challengeId = ID;
        dismissal.way = DismissalWay.Showing;
        dismissal.checkpoint = shown;
        dismissal.path = path;
        dismissal.manifest = list;
        return abi.encode(dismissal);
    }

    function _linking(bytes memory journal_, bytes memory start) private view returns (bytes memory) {
        Dismissal memory dismissal;
        dismissal.challengeId = ID;
        dismissal.way = DismissalWay.Linking;
        dismissal.journal = journal_;
        dismissal.seal = seal;
        dismissal.headerStart = start;
        return abi.encode(dismissal);
    }

    function _dismissedAt(HeldDispute claims) private view returns (uint64 dismissedAt) {
        (,,,,,,,, dismissedAt,,) = claims.challenges(ID);
    }

    // The cheat a showing answers: the claim's own checkpoint under another
    // label. Its hash is another, and no proof refutes a right checkpoint.
    function test_the_claims_own_checkpoint_with_the_same_outputs_dismisses_once() public {
        Checkpoint memory own = _checkpoint("second", bytes32(uint256(2)));
        (HeldDispute claims, bytes32[] memory path) = _held(_checkpoint("relabelled", bytes32(uint256(2))));
        require(_dismissedAt(claims) == 0, "dismissed before the showing");
        claims.dismissChallenge(_showing(own, path, LIST));
        require(_dismissedAt(claims) == uint64(block.timestamp), "not dismissed");
        vm.expectRevert(abi.encodeWithSelector(IwebsChallenge.AlreadyDismissed.selector, ID));
        claims.dismissChallenge(_showing(own, path, LIST));
    }

    function test_a_challenge_never_admitted_is_unknown() public {
        HeldDispute claims = new HeldDispute(verifier, authorization, check);
        bytes memory showing = _showing(_checkpoint("second", bytes32(uint256(2))), new bytes32[](1), LIST);
        vm.expectRevert(abi.encodeWithSelector(IwebsChallenge.UnknownChallenge.selector, ID));
        claims.dismissChallenge(showing);
    }

    function test_a_showing_does_not_answer_another_output() public {
        Checkpoint memory own = _checkpoint("second", bytes32(uint256(2)));
        (HeldDispute claims, bytes32[] memory path) = _held(_checkpoint("second", bytes32(uint256(3))));
        vm.expectRevert(IwebsChallenge.AnotherOutput.selector);
        claims.dismissChallenge(_showing(own, path, LIST));
        require(_dismissedAt(claims) == 0, "dismissed");
    }

    function test_what_is_shown_is_the_claims_own_checkpoint_and_list() public {
        Checkpoint memory own = _checkpoint("second", bytes32(uint256(2)));
        Checkpoint memory relabelled = _checkpoint("relabelled", bytes32(uint256(2)));
        (HeldDispute claims, bytes32[] memory path) = _held(relabelled);
        // The challenger's checkpoint is no checkpoint of the claim's.
        vm.expectRevert(IwebsChallenge.NotTheCheckpoint.selector);
        claims.dismissChallenge(_showing(relabelled, path, LIST));
        vm.expectRevert(IwebsChallenge.NotTheCheckpoint.selector);
        claims.dismissChallenge(_showing(own, new bytes32[](0), LIST));
        vm.expectRevert(IwebsChallenge.NotTheInputManifest.selector);
        claims.dismissChallenge(_showing(own, path, "{ }"));
        require(_dismissedAt(claims) == 0, "dismissed");
    }

    function test_the_journal_names_its_fault_and_stage() public view {
        CheckVerdict memory verdict = RasterJournal.readCheck(journal);
        require(verdict.fault, "not a fault");
        // The proof is of an input a stage loaded.
        require(verdict.kind == 1, "kind");
    }

    // The cheat: a real proof of a wrongly linked stage, of another claim.
    function test_a_linking_proof_of_another_header_is_refused() public {
        CheckVerdict memory verdict = RasterJournal.readCheck(journal);
        Checkpoint memory challenged = _checkpoint("second", bytes32(uint256(3)));
        HeldDispute claims = new HeldDispute(verifier, authorization, check);
        claims.hold(CLAIM, ID, 2, bytes32(0), keccak256("start"), verdict.stage, challenged, bytes32(0));
        // The start given is the claim's, and the proof is of another header.
        vm.expectRevert(IwebsChallenge.AnotherClaim.selector);
        claims.dismissChallenge(_linking(journal, "start"));
        // A start that is not the claim's.
        vm.expectRevert(IwebsChallenge.AnotherClaim.selector);
        claims.dismissChallenge(_linking(journal, "another start"));
        require(_dismissedAt(claims) == 0, "dismissed");
    }

    // A header with one checkpoint swapped can have a fault its challenger
    // did not make: only a fault of the challenged stage dismisses.
    function test_a_fault_of_another_stage_is_refused() public {
        CheckVerdict memory verdict = RasterJournal.readCheck(journal);
        Checkpoint memory challenged = _checkpoint("second", bytes32(uint256(3)));
        HeldDispute claims = new HeldDispute(verifier, authorization, check);
        claims.hold(CLAIM, ID, 2, bytes32(0), keccak256("start"), verdict.stage + 1, challenged, bytes32(0));
        vm.expectRevert(IwebsChallenge.NotALinkingFault.selector);
        claims.dismissChallenge(_linking(journal, "start"));

        // The journal of a check that found nothing begins with the other
        // variant.
        bytes memory consistent = journal;
        consistent[0] = 0x00;
        vm.expectRevert(IwebsChallenge.NotAFaultVerdict.selector);
        claims.dismissChallenge(_linking(consistent, "start"));
        require(_dismissedAt(claims) == 0, "dismissed");
    }
}

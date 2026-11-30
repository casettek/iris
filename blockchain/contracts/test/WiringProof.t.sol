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

/// The claims contract with a way to hold a claim that never arrived, so that
/// a fault can be shown of it without a registry or a posting behind it.
contract HeldClaims is IwebsClaims {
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

    function hold(bytes32 id, uint32 count, bytes32 root, bytes32 claimDigest, bytes32 statedDigest) external {
        claims[id] = Accepted({
            procedure: bytes32(uint256(1)),
            claimer: address(2),
            checkpointCount: count,
            checkpointsRoot: root,
            submittedAt: 1,
            claimDigest: claimDigest,
            statedDigest: statedDigest,
            headerStart: bytes32(0)
        });
    }
}

/// `voidClaim` on a real proof: `test/wiring_proof.json` is a proof of
/// Raster's check program that a claim of the small test model loaded an
/// input from somewhere other than its pipeline's structure says, wrapped,
/// as `iwebs evm wiring-proof --receipt` prints it. The proof names its own
/// programs, so it stays a proof whatever Raster's current ones are; what
/// would break it is a change of RISC Zero's circuits, which is a change of
/// the vendored verifier.
contract WiringProofTest {
    Vm private constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));
    bytes32 private constant ID = bytes32(uint256(0xc1a13));

    RasterVerifier private verifier;
    bytes private journal;
    bytes private seal;
    bytes32 private claimDigest;
    bytes32 private structureDigest;
    bytes32 private authorization;
    bytes32 private check;

    function setUp() public {
        verifier = new RasterVerifier();
        string memory proof = vm.readFile("test/wiring_proof.json");
        journal = vm.parseJsonBytes(proof, ".journal");
        seal = vm.parseJsonBytes(proof, ".seal");
        claimDigest = vm.parseJsonBytes32(proof, ".verdict.claim_digest");
        structureDigest = vm.parseJsonBytes32(proof, ".verdict.structure_digest");
        authorization = vm.parseJsonBytes32(proof, ".verdict.authorization_image_id");
        check = vm.parseJsonBytes32(proof, ".verdict.pipeline_check_image_id");
    }

    function _held(bytes32 digest) private returns (HeldClaims claims) {
        claims = new HeldClaims(verifier, authorization, check);
        claims.hold(ID, 2, bytes32(0), digest, bytes32(0));
    }

    function _shown(bytes memory journal_, bytes memory seal_) private pure returns (bytes memory) {
        ShownFault memory shown;
        shown.claimId = ID;
        shown.fault = ClaimFault.Wiring;
        shown.journal = journal_;
        shown.seal = seal_;
        return abi.encode(shown);
    }

    function _fault(HeldClaims claims) private view returns (ClaimFault fault) {
        (fault,,) = claims.voided(ID);
    }

    function test_the_verifier_takes_the_proof() public view {
        verifier.verify(seal, check, sha256(journal));
    }

    function test_the_journal_is_read_as_iwebs_reads_it() public view {
        CheckVerdict memory verdict = RasterJournal.readCheck(journal);
        require(verdict.fault, "not a fault");
        require(verdict.claimDigest == claimDigest, "claim");
        require(verdict.structureDigest == structureDigest, "structure");
        require(verdict.authorized && verdict.authorizationImageId == authorization, "authorization");
    }

    function test_a_proof_of_the_claim_voids_it_once() public {
        HeldClaims claims = _held(claimDigest);
        require(_fault(claims) == ClaimFault.None, "void before the proof");
        claims.voidClaim(_shown(journal, seal));
        require(_fault(claims) == ClaimFault.Wiring, "not void");
        vm.expectRevert(abi.encodeWithSelector(IwebsClaims.AlreadyVoided.selector, ID));
        claims.voidClaim(_shown(journal, seal));
    }

    function test_a_claim_never_taken_is_unknown() public {
        HeldClaims claims = new HeldClaims(verifier, authorization, check);
        vm.expectRevert(abi.encodeWithSelector(IwebsClaims.UnknownClaim.selector, ID));
        claims.voidClaim(_shown(journal, seal));
    }

    // The cheat: a real proof that some other claim is wired wrongly.
    function test_a_proof_of_another_claim_is_refused() public {
        HeldClaims claims = _held(~claimDigest);
        vm.expectRevert(IwebsClaims.AnotherClaim.selector);
        claims.voidClaim(_shown(journal, seal));
        require(_fault(claims) == ClaimFault.None, "void");
    }

    // And a proof whose stage's input list was read by a program this
    // contract does not know: it could have been read as anything.
    function test_a_proof_read_by_a_program_not_pinned_is_refused() public {
        HeldClaims claims = new HeldClaims(verifier, ~authorization, check);
        claims.hold(ID, 2, bytes32(0), claimDigest, bytes32(0));
        vm.expectRevert(IwebsClaims.AuthorizationImageIdMismatch.selector);
        claims.voidClaim(_shown(journal, seal));

        // A proof of another program than Raster's check program is none.
        claims = new HeldClaims(verifier, authorization, ~check);
        claims.hold(ID, 2, bytes32(0), claimDigest, bytes32(0));
        vm.expectRevert(IwebsClaims.ProofNotVerified.selector);
        claims.voidClaim(_shown(journal, seal));
    }

    // Everything the contract reads from the journal can be right and the
    // proof still not be one: the seal is over the whole journal.
    function test_a_journal_or_a_seal_changed_is_not_verified() public {
        HeldClaims claims = _held(claimDigest);

        // The stage the fault names, which the contract walks past.
        bytes memory changed = journal;
        changed[4 * 66] ^= 0x01;
        vm.expectRevert(IwebsClaims.ProofNotVerified.selector);
        claims.voidClaim(_shown(changed, seal));

        changed = seal;
        changed[changed.length - 1] ^= 0x01;
        vm.expectRevert(IwebsClaims.ProofNotVerified.selector);
        claims.voidClaim(_shown(journal, changed));
        vm.expectRevert(IwebsClaims.ProofNotVerified.selector);
        claims.voidClaim(_shown(journal, ""));

        require(_fault(claims) == ClaimFault.None, "void");
    }

    function test_a_journal_that_states_no_fault_voids_nothing() public {
        HeldClaims claims = _held(claimDigest);
        // The journal of a check that found the claim consistent begins with
        // the other variant.
        bytes memory consistent = journal;
        consistent[0] = 0x00;
        vm.expectRevert(IwebsClaims.NotAFaultVerdict.selector);
        claims.voidClaim(_shown(consistent, seal));

        bytes memory cut = new bytes(64);
        for (uint256 i = 0; i < cut.length; i++) {
            cut[i] = journal[i];
        }
        vm.expectRevert(RasterJournal.MalformedJournal.selector);
        claims.voidClaim(_shown(cut, seal));
        vm.expectRevert(RasterJournal.MalformedJournal.selector);
        claims.voidClaim(_shown("", seal));
        // A digest's byte is one word: a word that is more is no journal.
        bytes memory wide = journal;
        wide[5] = 0x01;
        vm.expectRevert(RasterJournal.MalformedJournal.selector);
        claims.voidClaim(_shown(wide, seal));
    }
}

/// The two faults a contract judges itself, on a claim of two checkpoints
/// held by its root: a check and the result stage that reads it.
contract ShownFaultTest {
    Vm private constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));
    bytes32 private constant ID = bytes32(uint256(0xc1a13));

    bytes private constant CHECK_LIST = '{\n  "activations": {\n    "commitment": "aa11",\n    "encoding": "raster",\n'
        '    "type": "sha256"\n  }\n}';

    HeldClaims private claims;
    Checkpoint private checkStage;
    Checkpoint private resultStage;
    bytes private resultList;
    StatedRecords private stated;

    function _hex(bytes32 value) private pure returns (bytes memory out) {
        bytes16 digits = "0123456789abcdef";
        out = new bytes(64);
        for (uint256 i = 0; i < 32; i++) {
            out[2 * i] = digits[uint8(value[i]) >> 4];
            out[2 * i + 1] = digits[uint8(value[i]) & 0x0f];
        }
    }

    function _resultList(bytes32 loaded) private pure returns (bytes memory) {
        return abi.encodePacked(
            '{\n  "check": {\n    "commitment": "',
            _hex(loaded),
            '",\n    "encoding": "raster",\n    "type": "sha256"\n  }\n}'
        );
    }

    function _hold(bytes memory checkList, bytes memory resultList_) private {
        checkStage = Checkpoint({
            stage: "check_c0",
            program: bytes32(uint256(0xc)),
            inputCommitment: sha256(checkList),
            outputCommitment: bytes32(uint256(0x0c0c)),
            outputSha256: bytes32(uint256(0x5c5c))
        });
        resultStage = Checkpoint({
            stage: "result",
            program: bytes32(uint256(0xe)),
            inputCommitment: sha256(resultList_),
            outputCommitment: bytes32(uint256(0x0e0e)),
            outputSha256: bytes32(uint256(0x5e5e))
        });
        resultList = resultList_;
        delete stated.resultInputs;
        stated.resultInputs.push(NamedPosition({name: "check", position: 0}));
        claims = new HeldClaims(IRiscZeroVerifier(address(1)), bytes32(0), bytes32(0));
        claims.hold(ID, 2, _root(), bytes32(0), IwebsEncoding.statedRecordsDigest(stated));
    }

    /// Raster's root over two leaves: one node of level zero.
    function _root() private view returns (bytes32) {
        return sha256(
            abi.encodePacked(uint8(0), RasterClaim.checkpointLeaf(checkStage), RasterClaim.checkpointLeaf(resultStage))
        );
    }

    function _path(Checkpoint memory sibling) private pure returns (bytes32[] memory path) {
        path = new bytes32[](1);
        path[0] = RasterClaim.checkpointLeaf(sibling);
    }

    function _unreadable(uint32 stage, Checkpoint memory checkpoint, Checkpoint memory sibling, bytes memory list)
        private
        pure
        returns (bytes memory)
    {
        ShownFault memory shown;
        shown.claimId = ID;
        shown.fault = ClaimFault.UnreadableInputs;
        shown.stage = stage;
        shown.checkpoint = checkpoint;
        shown.path = _path(sibling);
        shown.manifest = list;
        return abi.encode(shown);
    }

    function _readCheck(Checkpoint memory producer, Checkpoint memory sibling, string memory input)
        private
        view
        returns (bytes memory)
    {
        ShownFault memory shown;
        shown.claimId = ID;
        shown.fault = ClaimFault.NotTheReadCheck;
        shown.checkpoint = resultStage;
        shown.path = _path(checkStage);
        shown.manifest = resultList;
        shown.stated = stated;
        shown.input = input;
        shown.producer = producer;
        shown.producerPath = _path(sibling);
        return abi.encode(shown);
    }

    function _fault() private view returns (ClaimFault fault, uint32 stage) {
        (fault, stage,) = claims.voided(ID);
    }

    function test_an_honest_claim_has_no_fault_to_show() public {
        _hold(CHECK_LIST, _resultList(bytes32(uint256(0x0c0c))));
        {
            bytes memory shown = _unreadable(0, checkStage, resultStage, CHECK_LIST);
            vm.expectRevert(IwebsClaims.NoFault.selector);
            claims.voidClaim(shown);
        }
        {
            bytes memory shown = _unreadable(1, resultStage, checkStage, resultList);
            vm.expectRevert(IwebsClaims.NoFault.selector);
            claims.voidClaim(shown);
        }
        {
            bytes memory shown = _readCheck(checkStage, resultStage, "check");
            vm.expectRevert(IwebsClaims.NoFault.selector);
            claims.voidClaim(shown);
        }
        (ClaimFault fault,) = _fault();
        require(fault == ClaimFault.None, "void");
    }

    function test_an_input_list_that_cannot_be_read_voids_the_claim() public {
        // The same list with a space after it: other bytes than its one form.
        bytes memory spaced = abi.encodePacked(CHECK_LIST, " ");
        _hold(spaced, _resultList(bytes32(uint256(0x0c0c))));
        // Another stage's list, or another checkpoint, is not what was asked.
        {
            bytes memory shown = _unreadable(0, checkStage, resultStage, CHECK_LIST);
            vm.expectRevert(IwebsClaims.NotTheInputManifest.selector);
            claims.voidClaim(shown);
        }
        {
            bytes memory shown = _unreadable(1, checkStage, resultStage, spaced);
            vm.expectRevert(IwebsClaims.NotTheCheckpoint.selector);
            claims.voidClaim(shown);
        }

        claims.voidClaim(_unreadable(0, checkStage, resultStage, spaced));
        (ClaimFault fault, uint32 stage) = _fault();
        require(fault == ClaimFault.UnreadableInputs && stage == 0, "not void");
    }

    function test_a_list_rasters_program_stops_on_voids_the_claim() public {
        // In its one form, with an entry that is no SHA-256 commitment.
        bytes memory other = '{\n  "activations": {\n    "commitment": "aa11",\n    "encoding": "raster",\n'
            '    "type": "sha512"\n  }\n}';
        _hold(other, _resultList(bytes32(uint256(0x0c0c))));
        claims.voidClaim(_unreadable(0, checkStage, resultStage, other));
        (ClaimFault fault,) = _fault();
        require(fault == ClaimFault.UnreadableInputs, "not void");
    }

    // The cheat: the result stage loaded another value than the output of the
    // check the claim's records are read from.
    function test_a_record_read_from_another_check_voids_the_claim() public {
        _hold(CHECK_LIST, _resultList(bytes32(uint256(0xbad))));
        // An input the records name no check for, and another checkpoint
        // than the one they name.
        {
            bytes memory shown = _readCheck(checkStage, resultStage, "forms");
            vm.expectRevert(IwebsClaims.NoStatedCheck.selector);
            claims.voidClaim(shown);
        }
        {
            bytes memory shown = _readCheck(resultStage, checkStage, "check");
            vm.expectRevert(IwebsClaims.NotTheCheckpoint.selector);
            claims.voidClaim(shown);
        }

        claims.voidClaim(_readCheck(checkStage, resultStage, "check"));
        (ClaimFault fault, uint32 stage) = _fault();
        require(fault == ClaimFault.NotTheReadCheck && stage == 1, "not void");
    }

    function test_other_records_than_the_claims_are_refused() public {
        _hold(CHECK_LIST, _resultList(bytes32(uint256(0xbad))));
        stated.resultInputs[0].position = 1;
        {
            bytes memory shown = _readCheck(resultStage, checkStage, "check");
            vm.expectRevert(IwebsClaims.NotTheStatedRecords.selector);
            claims.voidClaim(shown);
        }
    }
}

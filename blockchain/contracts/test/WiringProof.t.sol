// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "../src/IwebsClaims.sol";
import "../src/RasterVerifier.sol";
import {IRiscZeroVerifier, Receipt} from "risc0/IRiscZeroVerifier.sol";

/// The part of Foundry's test host this file uses.
interface Vm {
    function readFile(string calldata path) external view returns (string memory);
    function parseJsonBytes(string calldata json, string calldata key) external pure returns (bytes memory);
    function parseJsonBytes32(string calldata json, string calldata key) external pure returns (bytes32);
    function expectRevert(bytes4 selector) external;
    function expectRevert(bytes calldata data) external;
}

/// Deterministic verifier for unit-testing `IwebsClaims` journal and state
/// rules across all `CheckJournal` and `DefenceJournal` variants: accepts
/// seals equal to `keccak256(abi.encode(imageId, journalDigest))` and reverts
/// otherwise. Real Groth16 verification against `RasterVerifier` is tested
/// separately below.
contract MockRiscZeroVerifier is IRiscZeroVerifier {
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

/// The claims contract with a way to hold a claim that never arrived, so that
/// a fault can be shown of it without a registry or a posting behind it.
contract HeldClaims is IwebsClaims {
    constructor(IRiscZeroVerifier verifier_, bytes32 check)
        IwebsClaims(
            IwebsRegistry(address(1)),
            DataRootOracle(address(1)),
            address(1),
            0,
            0,
            0,
            verifier_,
            bytes32(0),
            bytes32(0),
            check,
            bytes32(0)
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
            statedDigest: statedDigest
        });
    }
}

/// `voidClaim` (`ClaimFault.Wiring`) on `CheckJournal` bytes encoded as RISC
/// Zero writes them, plus real Groth16 verification through `RasterVerifier`.
contract WiringProofTest {
    Vm private constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));
    bytes32 private constant ID = bytes32(uint256(0xc1a13));
    bytes32 private constant CLAIM_DIGEST = bytes32(uint256(0x2a6cc5417d003438));
    bytes32 private constant STRUCTURE_DIGEST = bytes32(uint256(0xea7f3561d3b5d180));
    bytes32 private constant CHECK_IMAGE_ID = bytes32(uint256(0xc12143ac57990e5f));

    MockRiscZeroVerifier private mockVerifier;
    bytes private journal;
    bytes private seal;

    function _word(uint32 value) private pure returns (bytes memory) {
        return abi.encodePacked(uint8(value), uint8(value >> 8), uint8(value >> 16), uint8(value >> 24));
    }

    function _byteWords(bytes32 hash) private pure returns (bytes memory out) {
        out = new bytes(128);
        for (uint256 i = 0; i < 32; i++) {
            out[i * 4] = hash[i];
        }
    }

    function _faultJournal(bytes32 claimDigest_, bytes32 structureDigest_, uint32 kind, uint32 stage)
        private
        pure
        returns (bytes memory)
    {
        if (kind == 0 || kind == 1) {
            return abi.encodePacked(
                _word(1), _byteWords(claimDigest_), _byteWords(structureDigest_), _word(kind), _word(stage)
            );
        }
        if (kind == 2) {
            return abi.encodePacked(
                _word(1), _byteWords(claimDigest_), _byteWords(structureDigest_), _word(2), _word(0)
            );
        }
        return abi.encodePacked(_word(1), _byteWords(claimDigest_), _byteWords(structureDigest_), _word(3));
    }

    function setUp() public {
        mockVerifier = new MockRiscZeroVerifier();
        journal = _faultJournal(CLAIM_DIGEST, STRUCTURE_DIGEST, 1, 4);
        seal = mockVerifier.validSeal(CHECK_IMAGE_ID, journal);
    }

    function _held(bytes32 digest) private returns (HeldClaims claims) {
        claims = new HeldClaims(mockVerifier, CHECK_IMAGE_ID);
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

    /// Real Groth16 verification through the vendored `RasterVerifier` using
    /// the pinned RISC Zero Groth16 fixture.
    function test_the_groth16_verifier_takes_a_real_proof() public {
        RasterVerifier realVerifier = new RasterVerifier();
        string memory proof = vm.readFile("test/fault_proof.json");
        bytes memory realJournal = vm.parseJsonBytes(proof, ".journal");
        bytes memory realSeal = vm.parseJsonBytes(proof, ".seal");
        bytes32 imageId = vm.parseJsonBytes32(proof, ".verdict.transition_image_id");
        realVerifier.verify(realSeal, imageId, sha256(realJournal));
    }

    function test_the_journal_is_read_across_all_fault_kinds() public view {
        CheckVerdict memory v0 = RasterJournal.readCheck(_faultJournal(CLAIM_DIGEST, STRUCTURE_DIGEST, 0, 7));
        require(v0.fault && v0.claimDigest == CLAIM_DIGEST && v0.structureDigest == STRUCTURE_DIGEST, "v0");
        require(v0.kind == 0 && v0.stage == 7, "v0 kind");

        CheckVerdict memory v1 = RasterJournal.readCheck(journal);
        require(v1.fault && v1.kind == 1 && v1.stage == 4, "v1");

        CheckVerdict memory v2 = RasterJournal.readCheck(_faultJournal(CLAIM_DIGEST, STRUCTURE_DIGEST, 2, 0));
        require(v2.fault && v2.kind == 2 && v2.stage == 0, "v2");

        CheckVerdict memory v3 = RasterJournal.readCheck(_faultJournal(CLAIM_DIGEST, STRUCTURE_DIGEST, 3, 0));
        require(v3.fault && v3.kind == 3 && v3.stage == 0, "v3");
    }

    function test_a_proof_of_the_claim_voids_it_once() public {
        HeldClaims claims = _held(CLAIM_DIGEST);
        require(_fault(claims) == ClaimFault.None, "void before the proof");
        claims.voidClaim(_shown(journal, seal));
        require(_fault(claims) == ClaimFault.Wiring, "not void");
        vm.expectRevert(abi.encodeWithSelector(IwebsClaims.AlreadyVoided.selector, ID));
        claims.voidClaim(_shown(journal, seal));
    }

    function test_a_claim_never_taken_is_unknown() public {
        HeldClaims claims = new HeldClaims(mockVerifier, CHECK_IMAGE_ID);
        vm.expectRevert(abi.encodeWithSelector(IwebsClaims.UnknownClaim.selector, ID));
        claims.voidClaim(_shown(journal, seal));
    }

    function test_a_proof_of_another_claim_is_refused() public {
        HeldClaims claims = _held(~CLAIM_DIGEST);
        vm.expectRevert(IwebsClaims.AnotherClaim.selector);
        claims.voidClaim(_shown(journal, seal));
        require(_fault(claims) == ClaimFault.None, "void");
    }

    function test_a_proof_of_another_program_is_refused() public {
        HeldClaims claims = new HeldClaims(mockVerifier, ~CHECK_IMAGE_ID);
        claims.hold(ID, 2, bytes32(0), CLAIM_DIGEST, bytes32(0));
        vm.expectRevert(IwebsClaims.ProofNotVerified.selector);
        claims.voidClaim(_shown(journal, seal));
    }

    function test_a_journal_or_a_seal_changed_is_not_verified() public {
        HeldClaims claims = _held(CLAIM_DIGEST);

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
        HeldClaims claims = _held(CLAIM_DIGEST);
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

        bytes memory wide = journal;
        wide[5] = 0x01;
        vm.expectRevert(RasterJournal.MalformedJournal.selector);
        claims.voidClaim(_shown(wide, seal));

        bytes memory trailing = abi.encodePacked(journal, _word(0));
        vm.expectRevert(RasterJournal.MalformedJournal.selector);
        claims.voidClaim(_shown(trailing, seal));
    }
}

/// The short-stage fault a contract judges itself (`NotTheReadCheck`), on a
/// claim of two checkpoints held by its root: a check and the result stage
/// that reads it.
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
            program: bytes32(uint256(0xc)),
            inputCommitment: sha256(checkList),
            outputCommitment: bytes32(uint256(0x0c0c)),
            outputSha256: bytes32(uint256(0x5c5c))
        });
        resultStage = Checkpoint({
            program: bytes32(uint256(0xe)),
            inputCommitment: sha256(resultList_),
            outputCommitment: bytes32(uint256(0x0e0e)),
            outputSha256: bytes32(uint256(0x5e5e))
        });
        resultList = resultList_;
        delete stated.resultInputs;
        stated.resultInputs.push(NamedPosition({name: "check", position: 0}));
        claims = new HeldClaims(IRiscZeroVerifier(address(1)), bytes32(0));
        claims.hold(ID, 2, _root(), bytes32(0), IwebsEncoding.statedRecordsDigest(stated));
    }

    function _root() private view returns (bytes32) {
        return sha256(
            abi.encodePacked(uint8(0), RasterClaim.checkpointLeaf(checkStage), RasterClaim.checkpointLeaf(resultStage))
        );
    }

    function _path(Checkpoint memory sibling) private pure returns (bytes32[] memory path) {
        path = new bytes32[](1);
        path[0] = RasterClaim.checkpointLeaf(sibling);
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
        bytes memory shown = _readCheck(checkStage, resultStage, "check");
        vm.expectRevert(IwebsClaims.NoFault.selector);
        claims.voidClaim(shown);
        (ClaimFault fault,) = _fault();
        require(fault == ClaimFault.None, "void");
    }

    function test_a_record_read_from_another_check_voids_the_claim() public {
        _hold(CHECK_LIST, _resultList(bytes32(uint256(0xbad))));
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
        bytes memory shown = _readCheck(resultStage, checkStage, "check");
        vm.expectRevert(IwebsClaims.NotTheStatedRecords.selector);
        claims.voidClaim(shown);
    }
}

// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "./IwebsTypes.sol";
import "./IwebsEncoding.sol";

/// The procedures claims are made of, each registered before any claim
/// arrives and named by its id: `blockchain_rules::registry`.
///
/// A procedure's id is computed here from the procedure itself, in
/// the encoding `Procedure::id` uses, so the id a claim names stands for
/// exactly one set of programs, one structure they are wired as, and one set
/// of models, inputs, parameters and requirements.
contract IwebsRegistry {
    address public immutable owner;
    mapping(bytes32 => bytes) private procedures;
    /// For a procedure, the stage project each approved program is of, as
    /// the hash of its name. Zero for a program the procedure does not
    /// approve.
    mapping(bytes32 => mapping(bytes32 => bytes32)) public stageOf;
    /// For a procedure, Raster's digest of its pipeline's structure.
    mapping(bytes32 => bytes32) public structureOf;
    /// For a procedure and the hash of a run input's name, what the
    /// procedure registers for it. Not registered for a run's own input,
    /// which a claim posts.
    mapping(bytes32 => mapping(bytes32 => Registered_)) private pinned;
    /// How many run inputs a procedure registers.
    mapping(bytes32 => uint256) public pinnedCount;

    struct Registered_ {
        bool registered;
        uint32 len;
        bytes32 root;
    }

    event Registered(bytes32 indexed id);

    error NotTheOwner();
    error NotRegistered(bytes32 id);
    error MalformedProcedure();

    constructor(address owner_) {
        owner = owner_;
    }

    /// Register a procedure, ABI-encoded, and return its id. Registering
    /// one twice changes nothing.
    function register(bytes calldata encoded) external returns (bytes32 id) {
        if (msg.sender != owner) revert NotTheOwner();
        Procedure memory procedure = abi.decode(encoded, (Procedure));
        id = IwebsEncoding.procedureId(procedure);
        if (procedures[id].length != 0) {
            return id;
        }
        procedures[id] = encoded;
        // The arrangement says something of every inference, a prompt holds
        // the output of an earlier inference only, and an agreement is of two.
        uint256 inferences = procedure.models.length;
        if (
            procedure.resultInputs.length != inferences || procedure.relayedFrom.length != inferences
                || (procedure.agreement && inferences != 2)
        ) revert MalformedProcedure();
        for (uint256 i = 0; i < inferences; i++) {
            if (
                procedure.relayedFrom[i] > i || !IwebsEncoding.wellFormedCommitments(procedure.models[i].commitments)
            ) {
                revert MalformedProcedure();
            }
        }
        _approve(id, procedure.programs);
        structureOf[id] = procedure.structureDigest;
        // Each registered input once: a claim's header holds one entry for a
        // name.
        for (uint256 i = 0; i < procedure.inputs.length; i++) {
            bytes32 name = keccak256(bytes(procedure.inputs[i].name));
            if (pinned[id][name].registered) revert MalformedProcedure();
            pinned[id][name] =
                Registered_({registered: true, len: procedure.inputs[i].len, root: procedure.inputs[i].root});
        }
        pinnedCount[id] = procedure.inputs.length;
        emit Registered(id);
    }

    /// What a procedure registers for the run input of this name: whether it
    /// registers it, and then its length and Raster's root over its values.
    function pinnedOf(bytes32 id, string calldata name)
        external
        view
        returns (bool registered, uint32 len, bytes32 root)
    {
        Registered_ memory input = pinned[id][keccak256(bytes(name))];
        return (input.registered, input.len, input.root);
    }

    /// Walk the programs as the id encodes them, and record each program's
    /// stage. The bytes must be exactly a list of programs: the id is a hash
    /// over them, so what is read here is what the id stands for.
    function _approve(bytes32 id, bytes memory programs) private {
        (uint256 items, uint256 at) = IwebsEncoding.readCount(programs, 0);
        for (uint256 i = 0; i < items; i++) {
            bytes memory stage;
            bytes32 program;
            (stage, at) = IwebsEncoding.readText(programs, at);
            (program, at) = IwebsEncoding.readHash(programs, at);
            stageOf[id][program] = keccak256(stage);
        }
        if (at != programs.length) revert MalformedProcedure();
    }

    function isRegistered(bytes32 id) external view returns (bool) {
        return procedures[id].length != 0;
    }

    function procedure(bytes32 id) external view returns (Procedure memory) {
        bytes memory encoded = procedures[id];
        if (encoded.length == 0) revert NotRegistered(id);
        return abi.decode(encoded, (Procedure));
    }

    /// The id of a procedure, registered or not.
    function idOf(bytes calldata encoded) external pure returns (bytes32) {
        return IwebsEncoding.procedureId(abi.decode(encoded, (Procedure)));
    }
}

// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "./IwebsTypes.sol";
import "./IwebsRegistry.sol";

/// Raster's claim of a pipeline run, written as Raster writes it:
/// `raster_core::pipeline_structure::commitment` and `::tree`.
///
/// A claim's header names the structure it ran, a root for each run input
/// over that input's values, the result stage with its outputs, and a root
/// over the checkpoints. Its SHA-256 is the claim digest, which a proof of
/// Raster's check program names. A contract makes the header itself, from a
/// procedure and from what a claim posted, and writes the encoding here.
///
/// The encoding is postcard's: a number as a varint, a string or a byte list
/// as its length and its bytes, a fixed 32-byte hash as its bytes alone. It
/// changes only with Raster, and a deployment is of one build of Raster.
///
/// Deployed by itself and linked into the claims contract, which is near the
/// size a contract may be.
library RasterClaim {
    /// What a claim states towards a header makes none: its inputs are not
    /// in order, each once, or it gives values for an input the procedure
    /// registers.
    error MalformedHeader();
    /// The claim does not name an input the procedure registers.
    error MissingPinnedInput();
    /// A value the claim gives for a run input is none it posted.
    error InputNotPosted();

    /// `ClaimSubmission::header`, and its digest: Raster's header of a claim,
    /// made from the procedure and from what the claim posted. It is of the
    /// procedure's structure. An input the procedure registers is stated as
    /// the procedure states it, and every other input is over the values the
    /// claim names among `posted`: the run inputs it posted, in the order its
    /// blobs state them.
    ///
    /// Raster's check program holds a claim to the structure its own header
    /// names and to the inputs its own header states, and judges neither. So
    /// both are taken from the procedure and from what was posted, and then a
    /// proof of that program is about the procedure's pipeline, run on the
    /// import's data and on values a challenger also holds.
    function claimDigest(
        IwebsRegistry registry,
        bytes32 procedure,
        RasterHeader memory raster,
        bytes32[] memory posted,
        uint32 stageCount,
        bytes32 checkpointsRoot
    ) public view returns (bytes32 digest, bytes32 start) {
        RunInput[] memory inputs = new RunInput[](raster.inputs.length);
        uint256 registered;
        for (uint256 i = 0; i < inputs.length; i++) {
            ClaimInput memory stated = raster.inputs[i];
            inputs[i].name = stated.name;
            bool pinned;
            (pinned, inputs[i].len, inputs[i].root) = registry.pinnedOf(procedure, stated.name);
            if (pinned) {
                if (stated.posted.length != 0) revert MalformedHeader();
                registered++;
                continue;
            }
            bytes32[] memory values = new bytes32[](stated.posted.length);
            for (uint256 j = 0; j < values.length; j++) {
                if (stated.posted[j] >= posted.length) revert InputNotPosted();
                values[j] = posted[stated.posted[j]];
            }
            inputs[i].len = uint32(values.length);
            inputs[i].root = inputRoot(values);
        }
        bool ordered;
        (ordered, digest, start) =
            headerDigest(registry.structureOf(procedure), inputs, raster, stageCount, checkpointsRoot);
        // The names are in order, each once, so every registered input the
        // claim names was counted once.
        if (!ordered) revert MalformedHeader();
        if (registered != registry.pinnedCount(procedure)) revert MissingPinnedInput();
    }

    /// A number as postcard writes it: seven bits a byte, low first.
    function varint(uint64 value) internal pure returns (bytes memory out) {
        while (value >= 0x80) {
            out = abi.encodePacked(out, bytes1(uint8(value & 0x7f) | 0x80));
            value >>= 7;
        }
        out = abi.encodePacked(out, bytes1(uint8(value)));
    }

    /// Whether `a` sorts before `b` by its bytes.
    function _less(bytes memory a, bytes memory b) private pure returns (bool) {
        uint256 shared = a.length < b.length ? a.length : b.length;
        for (uint256 i = 0; i < shared; i++) {
            if (a[i] != b[i]) return a[i] < b[i];
        }
        return a.length < b.length;
    }

    /// `PipelineCommitment::digest` of the header these fields are.
    /// `ordered` is false when the inputs are not in ascending order of their
    /// names' bytes, each once: a header lists them that way and no other, so
    /// such fields are no header.
    ///
    /// No pipeline here has a count a stage decides, so the header's list of
    /// those is empty.
    ///
    /// `start` is the Keccak-256 of the header up to its last field, the
    /// checkpoints root. The header of the same claim with one checkpoint
    /// swapped is those bytes and another root.
    function headerDigest(
        bytes32 structureDigest,
        RunInput[] memory inputs,
        RasterHeader memory raster,
        uint32 stageCount,
        bytes32 checkpointsRoot
    ) public pure returns (bool ordered, bytes32 digest, bytes32 start) {
        bytes memory encoded = abi.encodePacked(bytes1(0x01), structureDigest, varint(uint64(inputs.length)));
        for (uint256 i = 0; i < inputs.length; i++) {
            bytes memory name = bytes(inputs[i].name);
            if (i > 0 && !_less(bytes(inputs[i - 1].name), name)) return (false, bytes32(0), bytes32(0));
            encoded = abi.encodePacked(encoded, varint(uint64(name.length)), name, varint(inputs[i].len), inputs[i].root);
        }
        encoded = abi.encodePacked(
            encoded,
            bytes1(0x00),
            varint(raster.resultStage),
            bytes1(0x20),
            raster.resultPayload,
            bytes1(0x20),
            raster.resultStructural,
            varint(stageCount)
        );
        return (true, sha256(abi.encodePacked(encoded, checkpointsRoot)), keccak256(encoded));
    }

    /// Raster's empty leaf: `raster_core::merkle::EMPTY_LEAF`. A tree's odd
    /// node out is paired with the root of an empty tree of its level.
    bytes32 internal constant EMPTY_LEAF = 0x6d97a6c02676a41a9636c6cd4e5d2d47d14d27a35d18e608115fd93cd42e6b3a;

    /// `tree::root` over `tree::input_leaf` of each value: a run input's
    /// root as the header states it, from its values' commitments in order.
    function inputRoot(bytes32[] memory values) public pure returns (bytes32) {
        uint256 size = values.length;
        bytes32 empty = EMPTY_LEAF;
        if (size == 0) return empty;
        bytes32[] memory nodes = new bytes32[](size);
        for (uint256 i = 0; i < size; i++) {
            nodes[i] = sha256(abi.encodePacked("raster/pipeline/input/v1", values[i]));
        }
        for (uint8 level = 0; size > 1; level++) {
            uint256 half = (size + 1) / 2;
            for (uint256 i = 0; i < half; i++) {
                nodes[i] = sha256(abi.encodePacked(level, nodes[2 * i], 2 * i + 1 < size ? nodes[2 * i + 1] : empty));
            }
            empty = sha256(abi.encodePacked(level, empty, empty));
            size = half;
        }
        return nodes[0];
    }

    /// `StageCheckpoint::leaf`: a checkpoint as the checkpoints root commits
    /// to it.
    function checkpointLeaf(Checkpoint memory checkpoint) public pure returns (bytes32) {
        bytes memory stage = bytes(checkpoint.stage);
        return sha256(
            abi.encodePacked(
                "raster/pipeline/checkpoint/v1",
                varint(uint64(stage.length)),
                stage,
                bytes1(0x20),
                checkpoint.program,
                bytes1(0x20),
                checkpoint.inputCommitment,
                bytes1(0x20),
                checkpoint.outputSha256,
                bytes1(0x20),
                checkpoint.outputCommitment
            )
        );
    }

    /// `tree::verify`: whether `leaf` is at `index` of the tree of `size`
    /// leaves with this root. The path is one sibling per level, bottom up,
    /// and exactly as long as the size's depth, so a leaf has one opening.
    function opens(bytes32 root, uint32 size, bytes32 leaf, uint32 index, bytes32[] memory path)
        public
        pure
        returns (bool)
    {
        (bool placed, bytes32 node) = rootFrom(size, leaf, index, path);
        return placed && node == root;
    }

    /// The root of the tree of `size` leaves that has `leaf` at `index` and
    /// these siblings above it. `placed` is false when there is no such
    /// place or the path is not as long as the size's depth. The same path
    /// with another leaf gives the root of the tree with that one leaf
    /// swapped.
    function rootFrom(uint32 size, bytes32 leaf, uint32 index, bytes32[] memory path)
        public
        pure
        returns (bool placed, bytes32 node)
    {
        uint256 depth;
        if (size > 1) {
            for (uint256 rest = uint256(size) - 1; rest > 0; rest >>= 1) {
                depth++;
            }
        }
        if (index >= size || path.length != depth) return (false, bytes32(0));
        node = leaf;
        uint256 position = index;
        for (uint256 level = 0; level < depth; level++) {
            node = position & 1 == 0
                ? sha256(abi.encodePacked(uint8(level), node, path[level]))
                : sha256(abi.encodePacked(uint8(level), path[level], node));
            position >>= 1;
        }
        return (true, node);
    }
}

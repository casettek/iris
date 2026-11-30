// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// What a Raster fault proof says, read from its journal: the journal of
/// Raster's transition program (`raster_core::transition::TransitionJournal`).
struct FaultVerdict {
    /// The window's last item diverged from the trace commitment it names.
    /// The fields below are read only then.
    bool finished;
    /// The transition program the window's earlier steps were checked by.
    bytes32 transitionImageId;
    /// The program the window's input manifest was checked by.
    bytes32 authorizationImageId;
    /// The inputs the window ran on.
    bytes32 inputManifest;
    /// The program the window ran.
    bytes32 program;
    /// The digest of the trace commitment header the window refutes.
    bytes32 refutedTrace;
}

/// What a proof of Raster's check program says, read from its journal
/// (`raster_core::pipeline_structure::challenge::CheckJournal`).
struct CheckVerdict {
    /// The journal states a fault of a claim. The fields below are read only
    /// then.
    bool fault;
    /// The digest of the claim's header.
    bytes32 claimDigest;
    /// The structure the claim was held to: the one its header names.
    bytes32 structureDigest;
    /// Whether a stage's input list was read to find the fault, and the
    /// program it was read by.
    bool authorized;
    bytes32 authorizationImageId;
    /// Which fault: 0 a stage's program, 1 an input a stage loaded, 2 the
    /// list of stages, 3 the result. `stage` is the stage of the first two.
    uint8 kind;
    uint32 stage;
}

/// Reads a `TransitionJournal` as RISC Zero wrote it. Its encoding is a run
/// of little-endian 32-bit words, in field order:
///
/// ```text
/// u64, usize        two words, low first
/// bytes             the length in one word, then the bytes, padded to a word
/// a list            the count in one word, then each item
/// an enum           the variant in one word, then what it holds
/// ```
///
/// The journal begins with the window's opening state, whose size depends on
/// where the window opens, so the fields a contract wants are found by
/// walking it:
///
/// ```text
/// init_state
///   init_frontier            u64 position, bytes leaf, list of bytes ommers
///   init_storage_frontier    the same
///   init_storage_root        bytes
///   init_storage_index_root  bytes
///   fingerprint              usize bits per item, list of u64, usize length
/// current_state              2 is `Finished`, and holds nothing
/// transition_image_id        bytes
/// authorization_image_id     bytes
/// input_manifest_commitment  bytes
/// program_commitment         bytes
/// refuted_trace_commitment   bytes
/// ```
///
/// What follows is not read. The layout is the transition program's, so it
/// changes only with that program's id, which a contract pins.
///
/// Deployed by itself and linked into the claims contract, which is near the
/// size a contract may be.
library RasterJournal {
    error MalformedJournal();

    uint256 private constant FINISHED = 2;

    function read(bytes memory journal) public pure returns (FaultVerdict memory verdict) {
        uint256 at = _frontier(journal, 0);
        at = _frontier(journal, at);
        (, at) = _bytes(journal, at);
        (, at) = _bytes(journal, at);
        uint256 count;
        (count, at) = _word(journal, at + 8);
        uint256 state;
        (state, at) = _word(journal, at + 8 * count + 8);
        if (state != FINISHED) return verdict;
        verdict.finished = true;
        (verdict.transitionImageId, at) = _hash(journal, at);
        (verdict.authorizationImageId, at) = _hash(journal, at);
        (verdict.inputManifest, at) = _hash(journal, at);
        (verdict.program, at) = _hash(journal, at);
        (verdict.refutedTrace, at) = _hash(journal, at);
    }

    /// Reads a `CheckJournal`. Its encoding is the same run of words:
    ///
    /// ```text
    /// the journal            0 is `Consistent`, 1 is `Fault`
    /// claim_digest           32 words, one byte each
    /// structure_digest       32 words, one byte each
    /// fault                  the kind in one word, then what it holds:
    ///                          0, a stage: one word
    ///                          1, a stage and an input: one word, then bytes
    ///                          2, a count, when it names one: one word, or two
    ///                          3, the result: nothing
    /// authorization_image_id 0, or 1 and a list of 32 one-byte words
    /// ```
    ///
    /// Any fault voids the claim it is of. Which one it is, and of which
    /// stage, is read for a proof that dismisses a challenge. The whole
    /// journal is walked, so bytes that are not one are refused.
    function readCheck(bytes memory journal) public pure returns (CheckVerdict memory verdict) {
        (uint256 variant, uint256 at) = _word(journal, 0);
        if (variant == 0) return verdict;
        if (variant != 1) revert MalformedJournal();
        verdict.fault = true;
        (verdict.claimDigest, at) = _byteWords(journal, at);
        (verdict.structureDigest, at) = _byteWords(journal, at);
        uint256 kind;
        uint256 stage;
        (kind, at) = _word(journal, at);
        if (kind == 0) {
            (stage, at) = _word(journal, at);
        } else if (kind == 1) {
            (stage, at) = _word(journal, at);
            (, at) = _bytes(journal, at);
        } else if (kind == 2) {
            uint256 named;
            (named, at) = _word(journal, at);
            if (named > 1) revert MalformedJournal();
            if (named == 1) (, at) = _word(journal, at);
        } else if (kind != 3) {
            revert MalformedJournal();
        }
        verdict.kind = uint8(kind);
        verdict.stage = uint32(stage);
        uint256 authorized;
        (authorized, at) = _word(journal, at);
        if (authorized > 1) revert MalformedJournal();
        if (authorized == 1) {
            uint256 length;
            (length, at) = _word(journal, at);
            if (length != 32) revert MalformedJournal();
            verdict.authorized = true;
            (verdict.authorizationImageId, at) = _byteWords(journal, at);
        }
        if (at != journal.length) revert MalformedJournal();
    }

    /// A 32-byte hash written as 32 words of one byte each.
    function _byteWords(bytes memory journal, uint256 at) private pure returns (bytes32 value, uint256 next) {
        uint256 packed;
        next = at;
        for (uint256 i = 0; i < 32; i++) {
            uint256 word;
            (word, next) = _word(journal, next);
            if (word > 0xff) revert MalformedJournal();
            packed = (packed << 8) | word;
        }
        value = bytes32(packed);
    }

    function _frontier(bytes memory journal, uint256 at) private pure returns (uint256) {
        (, at) = _bytes(journal, at + 8);
        uint256 count;
        (count, at) = _word(journal, at);
        for (uint256 i = 0; i < count; i++) {
            (, at) = _bytes(journal, at);
        }
        return at;
    }

    /// One word, and where the next begins.
    function _word(bytes memory journal, uint256 at) private pure returns (uint256 value, uint256 next) {
        next = at + 4;
        if (next > journal.length) revert MalformedJournal();
        value = uint256(uint8(journal[at])) | (uint256(uint8(journal[at + 1])) << 8)
            | (uint256(uint8(journal[at + 2])) << 16) | (uint256(uint8(journal[at + 3])) << 24);
    }

    /// Where a byte string's bytes begin and how many there are, and where
    /// the field after it begins.
    function _bytes(bytes memory journal, uint256 at) private pure returns (uint256 length, uint256 next) {
        (length, at) = _word(journal, at);
        next = at + ((length + 3) / 4) * 4;
        if (next > journal.length) revert MalformedJournal();
    }

    /// A byte string that must be one 32-byte hash.
    function _hash(bytes memory journal, uint256 at) private pure returns (bytes32 value, uint256 next) {
        uint256 length;
        (length, next) = _bytes(journal, at);
        if (length != 32) revert MalformedJournal();
        assembly ("memory-safe") {
            value := mload(add(add(journal, 0x20), add(at, 4)))
        }
    }
}

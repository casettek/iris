// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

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
    /// Which fault: 0 a stage's program, 1 a stage's canonical input
    /// manifest, 2 the list of stages, 3 the result. `stage` is the stage of
    /// the first two.
    uint8 kind;
    uint32 stage;
}

/// What a proof of Raster's defence program says, read from its journal
/// (`raster_core::pipeline_structure::challenge::DefenceJournal`).
struct DefenceVerdict {
    bytes32 challengeDigest;
    bytes32 claimDigest;
    bytes32 structureDigest;
    /// `Scope::Pipeline` when true, `Scope::Stage(stage)` when false.
    bool isPipeline;
    uint32 stage;
    /// `DefenceReason`: 0 `Consistent`, 1 `Refuted`, 2 `Mislabelled`.
    uint8 reason;
    bool hasTrace;
    bytes32 traceCommitment;
    bool hasAttestedOutput;
    bytes32 attestedOutput;
    bytes32 consistencyImageId;
    bool authorized;
    bytes32 authorizationImageId;
    bool hasTransition;
    bytes32 transitionImageId;
}

/// Reads Raster's `CheckJournal` and `DefenceJournal` as RISC Zero wrote them.
///
/// The encoding is a run of little-endian 32-bit words, in field order:
///
/// ```text
/// [u8; 32]           32 words, one byte each
/// Vec<u8>            1 word length, then length words of one byte each
/// Option<T>          0 for None, or 1 followed by T
/// enum               variant in one word, then its fields
/// ```
///
/// Deployed by itself and linked into the claims contract.
library RasterJournal {
    error MalformedJournal();

    /// Reads a `CheckJournal`:
    ///
    /// ```text
    /// variant            0 is `Consistent`, 1 is `Fault`
    /// claim_digest       32 byte-words
    /// structure_digest   32 byte-words
    /// fault              0 (Identity) + stage word
    ///                    1 (Input)    + stage word
    ///                    2 (Layout)   + Option<u32>
    ///                    3 (Result)
    /// ```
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
        if (kind == 0 || kind == 1) {
            (stage, at) = _word(journal, at);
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
        if (at != journal.length) revert MalformedJournal();
    }

    /// Reads a `DefenceJournal`:
    ///
    /// ```text
    /// challenge_digest         32 byte-words
    /// claim_digest             32 byte-words
    /// structure_digest         32 byte-words
    /// scope                    0 + stage word (`Stage`) | 1 (`Pipeline`)
    /// reason                   0 (`Consistent`) | 1 (`Refuted`) | 2 (`Mislabelled`)
    /// trace_commitment         Option<Vec<u8>> (32 bytes when Some)
    /// attested_output          Option<Vec<u8>> (32 bytes when Some)
    /// consistency_image_id     Vec<u8> (32 bytes)
    /// authorization_image_id   Option<Vec<u8>> (32 bytes when Some)
    /// transition_image_id      Option<Vec<u8>> (32 bytes when Some)
    /// ```
    function readDefence(bytes memory journal) public pure returns (DefenceVerdict memory verdict) {
        uint256 at = 0;
        (verdict.challengeDigest, at) = _byteWords(journal, at);
        (verdict.claimDigest, at) = _byteWords(journal, at);
        (verdict.structureDigest, at) = _byteWords(journal, at);

        uint256 scope;
        (scope, at) = _word(journal, at);
        if (scope == 0) {
            uint256 stage;
            (stage, at) = _word(journal, at);
            verdict.stage = uint32(stage);
        } else if (scope == 1) {
            verdict.isPipeline = true;
        } else {
            revert MalformedJournal();
        }

        uint256 reason;
        (reason, at) = _word(journal, at);
        if (reason > 2) revert MalformedJournal();
        verdict.reason = uint8(reason);

        (verdict.hasTrace, verdict.traceCommitment, at) = _optByteVec32(journal, at);
        (verdict.hasAttestedOutput, verdict.attestedOutput, at) = _optByteVec32(journal, at);
        (verdict.consistencyImageId, at) = _byteVec32(journal, at);
        (verdict.authorized, verdict.authorizationImageId, at) = _optByteVec32(journal, at);
        (verdict.hasTransition, verdict.transitionImageId, at) = _optByteVec32(journal, at);

        if (at != journal.length) revert MalformedJournal();
    }

    function _optByteVec32(bytes memory journal, uint256 at)
        private
        pure
        returns (bool present, bytes32 value, uint256 next)
    {
        uint256 tag;
        (tag, next) = _word(journal, at);
        if (tag == 0) return (false, bytes32(0), next);
        if (tag != 1) revert MalformedJournal();
        (value, next) = _byteVec32(journal, next);
        return (true, value, next);
    }

    function _byteVec32(bytes memory journal, uint256 at) private pure returns (bytes32 value, uint256 next) {
        uint256 length;
        (length, next) = _word(journal, at);
        if (length != 32) revert MalformedJournal();
        return _byteWords(journal, next);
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

    /// One word, and where the next begins.
    function _word(bytes memory journal, uint256 at) private pure returns (uint256 value, uint256 next) {
        next = at + 4;
        if (next > journal.length) revert MalformedJournal();
        value = uint256(uint8(journal[at])) | (uint256(uint8(journal[at + 1])) << 8)
            | (uint256(uint8(journal[at + 2])) << 16) | (uint256(uint8(journal[at + 3])) << 24);
    }
}

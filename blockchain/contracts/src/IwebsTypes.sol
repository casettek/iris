// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

// The values the contracts take, as `blockchain_rules` states them in Rust.
// A 32-byte hash is `bytes32` here and 64 hex digits in the Rust files. The
// one digest the stages compute over hex text, a source record's, keeps its
// text here, so that it is hashed as the stages hash it.

// --- a procedure: `blockchain_rules::registry::Procedure` ---

// A model the procedure pins. `commitments` is the part of the id's
// encoding that lists what the model id hashes: a count, then each role and
// commitment.
struct Model {
    bytes32 modelId;
    bytes commitments;
    uint32 rangeSize;
}

struct Form {
    string text;
    uint32 code;
}

struct Procedure {
    uint32 version;
    string procedureKind;
    string family;
    // The part of the id's encoding that lists the approved programs: a
    // count, then each program's stage and id. The registry walks it for
    // each program's stage.
    bytes programs;
    // Raster's digest of the pipeline's structure: for each stage its
    // program, and for each input the one earlier stage or the one run input
    // value it is. A claim's header must name it.
    bytes32 structureDigest;
    // The run inputs an import gives: the models' data and the values a
    // pipeline starts from. A claim's header states each as it is here.
    // Every other run input is a run's own, and a claim posts it.
    RunInput[] inputs;
    Model[] models;
    bool rawPrompt;
    uint32 maxNewTokens;
    bool hasSource;
    string signer;
    bool hasRecipe;
    bytes32 recipe;
    Form[] forms;
    // How the procedure arranges its inferences into its result
    // (`blockchain_rules::registry::Arrangement`). The contracts read these,
    // and `procedureKind` is a label. There is one inference per model.
    //
    // The stage program that states the result, by its name.
    string resultProgram;
    // For each inference, the result stage's input that reads its last check.
    // Empty for an inference the result does not read.
    string[] resultInputs;
    // Whether the result states an agreement of two inferences.
    bool agreement;
    // For each inference, one more than the inference whose output its prompt
    // holds. Zero for an inference whose prompt is the claim's own.
    uint32[] relayedFrom;
    // The recipe a relay must build its prompt with, when one is pinned.
    bool hasRelayRecipe;
    bytes32 relayRecipe;
}

// One run input as Raster's claim header states it: how many values a run
// gives it, and Raster's root over their commitments.
struct RunInput {
    string name;
    uint32 len;
    bytes32 root;
}

// One run input of a claim, by its name. For a run's own input, `posted` is
// where each of its values is among the run inputs the claim posted, in the
// order its blobs state them. For an input the procedure registers it is
// empty: the procedure says what that input holds.
struct ClaimInput {
    string name;
    uint32[] posted;
}

// What a claim states towards Raster's header of it:
// `blockchain_rules::checks::RasterHeader`. A contract makes the header from
// these, the procedure and the claim's checkpoints, so a claim cannot state
// one of another structure, of other model data, or over a value it did not
// post.
struct RasterHeader {
    // In ascending order of their names' bytes.
    ClaimInput[] inputs;
    uint32 resultStage;
    bytes32 resultPayload;
    bytes32 resultStructural;
}

// --- a claim: `blockchain_rules::checks::ClaimSubmission` ---

struct Record {
    bytes32 statement;
    bytes32 outputTextSha256;
    bool valid;
}

struct Result {
    uint32 code;
    bytes32 formsSha256;
}

struct Inference {
    string outputText;
    Record record;
    Result result;
}

struct Consensus {
    bool sameInput;
    bool agree;
    uint32 code;
}

// A source record, with its hashes as the hex text the stages hash.
struct SourceRecord {
    bool present;
    string textSha256;
    uint64 textTotal;
    string recipeSha256;
    uint32 documents;
    string documentsSha256;
    string signer;
    uint32 fault;
    uint64 faultPosition;
}

// What a relay stage states of the prompt it gives an inference: the hash of
// the prompt's text, and the record that text's hash is in.
struct Relay {
    bytes32 inputTextSha256;
    SourceRecord record;
}

struct NamedPosition {
    string name;
    uint32 position;
}

struct StatedInference {
    Record record;
    Result result;
}

struct StatedCheck {
    uint32 checkpoint;
    bytes32 program;
    Record record;
}

// `blockchain_rules::availability::StatedRecords`
struct StatedRecords {
    bytes32 checkpointsRoot;
    bytes32 resultProgram;
    NamedPosition[] resultInputs;
    StatedInference[] results;
    bool hasConsensus;
    Consensus consensus;
    StatedCheck[] checks;
}

// `blockchain_rules::availability::BlobContents`. Each stated-records
// entry is listed by its digest; a claim gives the one it relies on in full.
struct BlobContents {
    address submitter;
    // The commitment of each run input in the blob: what a stage's input
    // list names it by.
    bytes32[] runInputs;
    bytes32[] checkpointLists;
    bytes32[] traceBodies;
    bytes32[] records;
}

// A posted blob: where it is on Celestia, the root of its block, what it
// holds, and the signature of the attester over all of it.
struct PostedBlob {
    uint64 height;
    bytes29 namespace;
    bytes32 commitment;
    uint64 length;
    bytes32 dataRoot;
    BlobContents contents;
    bytes signature;
}

struct Claim {
    bytes32 procedure;
    address claimer;
    bytes32 inputTextSha256;
    bytes32 sourceSha256;
    bool hasSource;
    SourceRecord source;
    // One per inference a relay gives its prompt, in the inferences' order.
    Relay[] relays;
    Inference[] inferences;
    bool hasConsensus;
    Consensus consensus;
    uint32 checkpointCount;
    bytes32 checkpointsRoot;
    // What the claim states towards Raster's header.
    RasterHeader raster;
    // What the claim's proof states of its records, which one of the posted
    // blobs must list by digest.
    StatedRecords stated;
    PostedBlob[] availability;
}

// --- a challenge: `blockchain_rules::checks::ChallengeSubmission` ---

// `procedure_definition::checkpoint::Checkpoint`, as Raster's canonical leaf
// commits to one: its program, the hash of its canonical input manifest, and
// its output's two commitments. The stage name is a display label only and is
// not hashed.
struct Checkpoint {
    bytes32 program;
    bytes32 inputCommitment;
    bytes32 outputCommitment;
    bytes32 outputSha256;
}

// The header of a Raster trace commitment:
// `raster_core::transition::TraceCommitmentHeader`. A stage challenge gives it
// whole, so that a contract can hold its shape to the protocol's and make the
// digest the posted trace body is found by.
struct TraceHeader {
    uint64 bitsPerItem;
    uint64 fingerprintLen;
    bytes32 fingerprintRoot;
    bytes32 revealedItems;
    uint64 windowSize;
    bytes32 revealedTailRoots;
}

// What a challenge disputes: one stage of the claim, or the pipeline header
// as a whole (layout, stage count, or result).
enum ChallengeScope {
    Stage,
    Pipeline
}

// A non-interactive challenge of a claim.
//
// For `ChallengeScope.Stage`: `claimed` is the hash the claim has at `stage`,
// opened with `path`; `claimedOutput` is the hash of the challenger's own
// honest run's output (`O'`); `header` is the trace commitment header of that
// run (`H_C`), with its trace body posted in `availability`.
//
// For `ChallengeScope.Pipeline`: disputes the pipeline layout or result as a
// whole; the stage/trace fields are zero and `availability` is empty.
struct Challenge {
    bytes32 claimId;
    address challenger;
    ChallengeScope scope;
    uint32 stage;
    bytes32 claimed;
    bytes32[] path;
    bytes32 claimedOutput;
    TraceHeader header;
    PostedBlob[] availability;
}

// --- what a contract holds ---

// A claim a contract took.
struct Accepted {
    bytes32 procedure;
    address claimer;
    uint32 checkpointCount;
    bytes32 checkpointsRoot;
    uint64 submittedAt;
    // Raster's claim digest: the hash of the header made of the claim,
    // which a wiring proof or defence proof names.
    bytes32 claimDigest;
    // The digest of the records the claim stated.
    bytes32 statedDigest;
}

// A challenge a contract admitted.
struct Admitted {
    bytes32 claimId;
    address challenger;
    ChallengeScope scope;
    uint32 stage;
    bytes32 traceHeaderDigest;
    // The hash of the output the challenger states for a stage challenge.
    bytes32 claimedOutput;
    uint64 challengedAt;
    // When the challenge was refuted by a verified defence, or zero.
    uint64 dismissedAt;
}

// --- a fault a challenger shows, with no replay ---

// Why a claim is void: `blockchain_rules::checks::ClaimFault`. The first
// stands for no fault.
enum ClaimFault {
    None,
    // A proof of Raster's check program states a fault of the claim's
    // wiring: a stage ran another program, its input manifest does not match
    // the canonical manifest of its expected inputs, the stage list is not
    // the pipeline's, or the result is not the result stage's output.
    Wiring,
    // The check the claim's records name for an input of its result stage
    // is not the stage whose output the result stage loaded.
    NotTheReadCheck
}

// A fault of a claim, shown: which one, and what shows it. The fields a
// fault does not use are left empty and are not read.
//
// `Wiring`: `journal` is the journal of Raster's check program as RISC Zero
// wrote it, and `seal` the Groth16 seal over it as RISC Zero's verifier takes
// it.
//
// `NotTheReadCheck`: `stated` is the records the claim stated, `checkpoint`
// the claim's last, opened with `path`, `manifest` its input list, `input`
// the input of it a record is read through, and `producer` the checkpoint the
// records name for that input, opened with `producerPath`.
struct ShownFault {
    bytes32 claimId;
    ClaimFault fault;
    bytes journal;
    bytes seal;
    Checkpoint checkpoint;
    bytes32[] path;
    bytes manifest;
    StatedRecords stated;
    string input;
    Checkpoint producer;
    bytes32[] producerPath;
}

// A defence answering an admitted challenge with Raster's `pipeline_defence`
// guest: `journal` is its `DefenceJournal` as RISC Zero wrote it, and `seal`
// the Groth16 seal over it.
//
// For a `Stage` challenge dismissed with `DefenceReason.Consistent` (when a
// malicious challenger submitted the claim's own output on a consistent
// stage), `checkpoint` and `path` open the claim's checkpoint at `stage` so
// the contract can confirm `checkpoint.outputSha256 == challenge.claimedOutput`.
// Otherwise `checkpoint` and `path` are empty and ignored.
struct Defence {
    bytes32 challengeId;
    bytes journal;
    bytes seal;
    Checkpoint checkpoint;
    bytes32[] path;
}

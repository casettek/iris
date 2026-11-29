// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import "./IwebsTypes.sol";
import "./IwebsEncoding.sol";
import "./IwebsRegistry.sol";
import "./DataRootOracle.sol";
import "./RasterJournal.sol";
import "./RasterClaim.sol";
import "./InputManifest.sol";
import {IRiscZeroVerifier} from "risc0/IRiscZeroVerifier.sol";

/// Where a claim and a challenge arrive, and the checks made of each on
/// arrival: `blockchain_rules::checks` and `::availability`, in the
/// order `iwebs claim check` makes them. Every error is the Rust rejection of
/// the same name.
///
/// Two things stand in for proofs here. A blob's availability proof is the
/// signature of a trusted attester over where the blob is, the root of its
/// block and what it holds. And Celestia's block roots come from a trusted
/// relayer through `DataRootOracle`.
///
/// A challenge is answered with a Raster fault proof of the challenger's
/// trace (`submitFaultProof`), which this contract verifies for real: the
/// Groth16 proof through RISC Zero's verifier, and what its journal says
/// against the challenge it holds.
///
/// How a claim's stages are wired is Raster's to judge. A claim carries
/// Raster's header, and a proof of Raster's check program that states a fault
/// of it voids the claim (`voidClaim`), verified the same way. The header is
/// made here, from the procedure and from what the claim posted. Two things
/// this contract judges itself after a claim arrives, because Raster's proof
/// cannot: that a stage's input list can be read, and that the check a
/// claim's record is read from is the one its result stage read.
///
/// What follows from any of it is not here: the clocks that close a claim or
/// a challenge, bonds, how several challenges of one claim are settled, and
/// what a contract does with a claim nobody successfully challenged.
contract IwebsClaims {
    IwebsRegistry public immutable registry;
    DataRootOracle public immutable oracle;
    /// Whose signature stands for a blob's availability proof.
    address public immutable attester;
    /// How long Celestia keeps a blob retrievable after its block, in seconds.
    uint64 public immutable retention;
    /// How long a claim stays open to challenge.
    uint64 public immutable challengePeriod;
    /// How long a defender has to answer a challenge.
    uint64 public immutable faultProofPeriod;
    /// RISC Zero's verifier of a Groth16 proof.
    IRiscZeroVerifier public immutable verifier;
    /// Raster's transition program: the one a fault proof is a proof of.
    bytes32 public immutable transitionImageId;
    /// Raster's authorization program: the one a fault proof's inputs were
    /// checked by, and a wiring proof's.
    bytes32 public immutable authorizationImageId;
    /// Raster's check program: the one a wiring proof is a proof of.
    bytes32 public immutable pipelineCheckImageId;

    struct Accepted {
        bytes32 procedure;
        address claimer;
        uint32 checkpointCount;
        bytes32 checkpointsRoot;
        uint64 submittedAt;
        /// Raster's claim digest: the hash of the header made of the claim,
        /// which a wiring proof names.
        bytes32 claimDigest;
        /// The digest of the records the claim stated.
        bytes32 statedDigest;
    }

    struct Admitted {
        bytes32 claimId;
        address challenger;
        uint32 stage;
        bytes32 traceHeaderDigest;
        bytes32 claimedOutput;
        uint64 challengedAt;
        /// The disputed checkpoint's program and inputs: what a fault proof
        /// of the challenger's trace has to be about.
        bytes32 program;
        bytes32 inputCommitment;
        /// When a fault proof showed the challenger's trace false, or zero.
        uint64 dismissedAt;
    }

    /// A claim a challenger showed void, the stage it pointed at and when.
    struct Voided {
        ClaimFault fault;
        uint32 stage;
        uint64 voidedAt;
    }

    mapping(bytes32 => Accepted) public claims;
    mapping(bytes32 => Admitted) public challenges;
    mapping(bytes32 => Voided) public voided;

    event ClaimAccepted(
        bytes32 indexed claimId, bytes32 indexed procedure, address indexed claimer, bytes32 checkpointsRoot
    );
    event ChallengeAdmitted(
        bytes32 indexed challengeId, bytes32 indexed claimId, address indexed challenger, uint32 stage
    );
    event ChallengeDismissed(bytes32 indexed challengeId, bytes32 indexed claimId);
    event ClaimVoided(bytes32 indexed claimId, uint32 stage, ClaimFault fault);

    // The claim is of no registered procedure, or does not hold what a
    // claim of its procedure kind does.
    error UnregisteredProcedure(bytes32 id);
    error AnotherShape();
    error AlreadySubmitted(bytes32 id);
    // An inference's statement, output or verdict.
    error StatementMismatch(uint256 inference);
    error OutputMismatch(uint256 inference);
    error NotValid(uint256 inference);
    // The source, the forms, the result and the agreement.
    error AnotherSourceRecord();
    error UnexpectedSource();
    error MissingSource();
    error SourceFault(uint32 fault);
    error AnotherSigner();
    error AnotherRecipe();
    error AnotherRelayed(uint256 inference);
    error AnotherForms(uint256 inference);
    error AnotherResult(uint256 inference);
    error AnotherConsensus();
    // What was posted.
    error NothingPosted();
    error NotIncluded(uint256 blob);
    error ExpiresTooSoon(uint256 blob);
    error NotProven(uint256 blob);
    error AnotherSubmitter(uint256 blob);
    error CheckpointsNotPosted();
    error TraceBodyNotPosted();
    // The records the claim's proof states.
    error RecordsNotStated();
    error NotTheResultStage();
    error AnotherStatedResult();
    error NoCheck(uint256 inference);
    error NotACheck(uint256 inference);
    error AnotherStatedRecord(uint256 inference);
    // A challenge.
    error UnknownClaim(bytes32 id);
    error ChallengePeriodOver();
    error NotTheCheckpoint();
    error UnapprovedProgram(bytes32 program);
    error OutputNotDisputed();
    // The shape of a challenger's trace: `raster_prover::challenge`'s
    // admission of it.
    error TraceTooShort();
    error WindowSizeNotProtocol();
    error NonCanonicalBitsPerItem();
    // A fault pointed at with no replay. The first two say there is none.
    error NoFault();
    error AlreadyVoided(bytes32 id);
    error NotTheInputManifest();
    error NotAnInput();
    error NoStatedCheck();
    error NotTheStatedRecords();
    error AnotherClaim();

    // A fault proof.
    error UnknownChallenge(bytes32 id);
    error AlreadyDismissed(bytes32 id);
    error NotAFaultVerdict();
    error TransitionImageIdMismatch();
    error AuthorizationImageIdMismatch();
    error AnotherTraceCommitment();
    error AnotherProgram();
    error AnotherInputManifest();
    error ProofNotVerified();

    constructor(
        IwebsRegistry registry_,
        DataRootOracle oracle_,
        address attester_,
        uint64 retention_,
        uint64 challengePeriod_,
        uint64 faultProofPeriod_,
        IRiscZeroVerifier verifier_,
        bytes32 transitionImageId_,
        bytes32 authorizationImageId_,
        bytes32 pipelineCheckImageId_
    ) {
        registry = registry_;
        oracle = oracle_;
        require(attester_ != address(0), "no attester");
        attester = attester_;
        retention = retention_;
        challengePeriod = challengePeriod_;
        faultProofPeriod = faultProofPeriod_;
        require(address(verifier_) != address(0), "no verifier");
        verifier = verifier_;
        transitionImageId = transitionImageId_;
        authorizationImageId = authorizationImageId_;
        pipelineCheckImageId = pipelineCheckImageId_;
    }

    // ----------------------------------------------------------------- claim

    /// Take a claim, ABI-encoded, and accept it or revert with why not.
    function submitClaim(bytes calldata encoded) external returns (bytes32 claimId) {
        Claim memory claim = abi.decode(encoded, (Claim));
        // The id is of the claim as decoded, encoded again: the same claim has
        // one id however the bytes it arrived in were laid out.
        claimId = sha256(abi.encode(claim));
        if (claims[claimId].submittedAt != 0) revert AlreadySubmitted(claimId);
        if (!registry.isRegistered(claim.procedure)) revert UnregisteredProcedure(claim.procedure);
        Procedure memory procedure = registry.procedure(claim.procedure);

        // One inference per model the procedure pins, and an agreement
        // exactly when its result states one.
        if (claim.inferences.length != procedure.models.length || claim.hasConsensus != procedure.agreement) {
            revert AnotherShape();
        }

        _checkInferences(procedure, claim);
        _checkOrigin(procedure, claim);
        _checkPosted(claim.availability, claim.claimer, uint64(block.timestamp) + challengePeriod);
        _checkHolds(claim);
        bytes32 statedDigest = _checkStatedRecords(procedure, claim);
        bytes32 claimDigest = _checkHeader(claim);

        claims[claimId] = Accepted({
            procedure: claim.procedure,
            claimer: claim.claimer,
            checkpointCount: claim.checkpointCount,
            checkpointsRoot: claim.checkpointsRoot,
            submittedAt: uint64(block.timestamp),
            claimDigest: claimDigest,
            statedDigest: statedDigest
        });
        emit ClaimAccepted(claimId, claim.procedure, claim.claimer, claim.checkpointsRoot);
    }

    /// `check_submission`: each inference's statement is the procedure's
    /// model and parameters over the claimed input and source, its text is
    /// the one its record commits to, and its record is valid. An inference
    /// a relay gives its prompt is over that relay's text and record, and
    /// the claim holds one such record for each (`check_procedure_kind`).
    function _checkInferences(Procedure memory procedure, Claim memory claim) private pure {
        uint256 relay;
        for (uint256 i = 0; i < claim.inferences.length; i++) {
            Inference memory inference = claim.inferences[i];
            bytes32 input = claim.inputTextSha256;
            bytes32 source = claim.sourceSha256;
            if (procedure.relayedFrom[i] != 0) {
                if (relay == claim.relays.length) revert AnotherShape();
                input = claim.relays[relay].inputTextSha256;
                source = IwebsEncoding.sourceId(claim.relays[relay].record);
                relay++;
            }
            bytes32 statement = IwebsEncoding.statement(
                input,
                source,
                procedure.models[i].modelId,
                procedure.rawPrompt,
                procedure.maxNewTokens,
                procedure.models[i].rangeSize
            );
            if (inference.record.statement != statement) revert StatementMismatch(i);
            if (sha256(bytes(inference.outputText)) != inference.record.outputTextSha256) revert OutputMismatch(i);
            if (!inference.record.valid) revert NotValid(i);
        }
        if (relay != claim.relays.length) revert AnotherShape();
    }

    /// `check_origin`: the source record is the one the statement names and
    /// meets what the procedure requires, each result is what the
    /// procedure's forms give the submitted text, and so is the agreement.
    function _checkOrigin(Procedure memory procedure, Claim memory claim) private pure {
        if (claim.hasSource && IwebsEncoding.sourceId(claim.source) != claim.sourceSha256) {
            revert AnotherSourceRecord();
        }
        if (!procedure.hasSource) {
            if (claim.sourceSha256 != bytes32(0)) revert UnexpectedSource();
        } else {
            if (!claim.hasSource) revert MissingSource();
            if (!claim.source.present || claim.source.fault != 0) revert SourceFault(claim.source.fault);
            if (!IwebsEncoding.sameText(claim.source.signer, procedure.signer)) revert AnotherSigner();
            if (
                procedure.hasRecipe
                    && !IwebsEncoding.sameText(claim.source.recipeSha256, IwebsEncoding.hexText(procedure.recipe))
            ) revert AnotherRecipe();
        }

        // A relay's record has no fault, is of the text its inference's
        // statement is over, names the claim record of the inference it
        // relays, and is built with the recipe the procedure pins.
        uint256 relay;
        for (uint256 i = 0; i < claim.inferences.length; i++) {
            uint32 earlier = procedure.relayedFrom[i];
            if (earlier == 0) continue;
            Relay memory relayed = claim.relays[relay++];
            if (!relayed.record.present || relayed.record.fault != 0) revert SourceFault(relayed.record.fault);
            if (
                relayed.record.documents != 1
                    || !IwebsEncoding.sameText(relayed.record.textSha256, IwebsEncoding.hexText(relayed.inputTextSha256))
                    || !IwebsEncoding.sameText(
                        relayed.record.documentsSha256,
                        IwebsEncoding.hexText(IwebsEncoding.relayed(claim.inferences[earlier - 1].record))
                    )
            ) revert AnotherRelayed(i);
            if (
                procedure.hasRelayRecipe
                    && !IwebsEncoding.sameText(relayed.record.recipeSha256, IwebsEncoding.hexText(procedure.relayRecipe))
            ) revert AnotherRecipe();
        }

        // An inference the result stage does not read has no result.
        uint32[] memory codes = new uint32[](claim.inferences.length);
        for (uint256 i = 0; i < claim.inferences.length; i++) {
            uint32 code;
            bytes32 forms;
            if (bytes(procedure.resultInputs[i]).length != 0) {
                (code, forms) = IwebsEncoding.runForms(procedure.forms, claim.inferences[i].outputText);
            }
            if (claim.inferences[i].result.formsSha256 != forms) revert AnotherForms(i);
            if (claim.inferences[i].result.code != code) revert AnotherResult(i);
            codes[i] = code;
        }
        if (claim.hasConsensus) {
            // `consensus_of`: with no forms, the same text once trimmed; with
            // forms, the same form. Both records are valid and of one input,
            // which the checks above held.
            bool agree = procedure.forms.length == 0
                ? keccak256(IwebsEncoding.trim(bytes(claim.inferences[0].outputText)))
                    == keccak256(IwebsEncoding.trim(bytes(claim.inferences[1].outputText)))
                : codes[0] != 0 && codes[0] == codes[1];
            uint32 code = agree ? codes[0] : 0;
            if (!claim.consensus.sameInput || claim.consensus.agree != agree || claim.consensus.code != code) {
                revert AnotherConsensus();
            }
        }
    }

    // ---------------------------------------------------------------- posted

    /// `check_posted`: every blob is in a block whose root the oracle has, is
    /// retrievable until `neededUntil`, is attested, and was posted for
    /// `submitter`.
    function _checkPosted(PostedBlob[] memory blobs, address submitter, uint64 neededUntil) private view {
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

    function _has(bytes32[] memory values, bytes32 wanted) private pure returns (bool) {
        for (uint256 i = 0; i < values.length; i++) {
            if (values[i] == wanted) return true;
        }
        return false;
    }

    /// Raster's claim digest: the hash of the header `RasterClaim` makes of
    /// the claim, from the procedure and from the run inputs the claim
    /// posted, taken here in the order its blobs state them.
    function _checkHeader(Claim memory claim) private view returns (bytes32) {
        uint256 count;
        for (uint256 i = 0; i < claim.availability.length; i++) {
            count += claim.availability[i].contents.runInputs.length;
        }
        bytes32[] memory posted = new bytes32[](count);
        count = 0;
        for (uint256 i = 0; i < claim.availability.length; i++) {
            bytes32[] memory held = claim.availability[i].contents.runInputs;
            for (uint256 j = 0; j < held.length; j++) {
                posted[count++] = held[j];
            }
        }
        return RasterClaim.claimDigest(
            registry, claim.procedure, claim.raster, posted, claim.checkpointCount, claim.checkpointsRoot
        );
    }

    /// `check_holds`: the blobs hold the claim's checkpoint list.
    function _checkHolds(Claim memory claim) private pure {
        bool checkpoints;
        for (uint256 i = 0; i < claim.availability.length; i++) {
            checkpoints = checkpoints || _has(claim.availability[i].contents.checkpointLists, claim.checkpointsRoot);
        }
        if (!checkpoints) revert CheckpointsNotPosted();
    }

    // --------------------------------------------------------------- records

    function _sameRecord(Record memory a, Record memory b) private pure returns (bool) {
        return a.statement == b.statement && a.outputTextSha256 == b.outputTextSha256 && a.valid == b.valid;
    }

    /// `check_stated_records`: the claim ends in its procedure's result stage,
    /// each record that stage read is the one in the check it read it from,
    /// and the results are what that stage states. The records were read out
    /// of the stages' outputs by the claim's proof; nothing is decoded here.
    /// An inference the result stage does not read is held by the relay that
    /// reads it (`_checkOrigin`).
    function _checkStatedRecords(Procedure memory procedure, Claim memory claim)
        private
        view
        returns (bytes32 digest)
    {
        // The entry the claim gives in full is one a posted blob lists, and
        // is of the claim's own checkpoint list.
        StatedRecords memory stated = claim.stated;
        digest = IwebsEncoding.statedRecordsDigest(stated);
        bool listed;
        for (uint256 i = 0; i < claim.availability.length; i++) {
            listed = listed || _has(claim.availability[i].contents.records, digest);
        }
        if (!listed || stated.checkpointsRoot != claim.checkpointsRoot) revert RecordsNotStated();

        if (registry.stageOf(claim.procedure, stated.resultProgram) != keccak256(bytes(procedure.resultProgram))) {
            revert NotTheResultStage();
        }

        // The stage states the inferences it read, in order.
        if (stated.hasConsensus != claim.hasConsensus) revert AnotherStatedResult();
        uint256 read;
        for (uint256 i = 0; i < claim.inferences.length; i++) {
            if (bytes(procedure.resultInputs[i]).length == 0) continue;
            if (read == stated.results.length) revert AnotherStatedResult();
            StatedInference memory result = stated.results[read++];
            if (
                !_sameRecord(result.record, claim.inferences[i].record)
                    || result.result.code != claim.inferences[i].result.code
                    || result.result.formsSha256 != claim.inferences[i].result.formsSha256
            ) revert AnotherStatedResult();
        }
        if (read != stated.results.length) revert AnotherStatedResult();
        if (
            claim.hasConsensus
                && (
                    stated.consensus.sameInput != claim.consensus.sameInput
                        || stated.consensus.agree != claim.consensus.agree
                        || stated.consensus.code != claim.consensus.code
                )
        ) revert AnotherStatedResult();

        bytes32 checkStage = keccak256("sequence-check");
        for (uint256 i = 0; i < claim.inferences.length; i++) {
            if (bytes(procedure.resultInputs[i]).length == 0) continue;
            (bool named, StatedCheck memory check) = _checkRead(stated, procedure.resultInputs[i]);
            if (!named) revert NoCheck(i);
            if (registry.stageOf(claim.procedure, check.program) != checkStage) revert NotACheck(i);
            if (!_sameRecord(check.record, claim.inferences[i].record)) revert AnotherStatedRecord(i);
        }
    }

    /// The check the last stage names as `input`, when the proof states its
    /// record.
    function _checkRead(StatedRecords memory stated, string memory input)
        private
        pure
        returns (bool named, StatedCheck memory check)
    {
        (bool stated_, uint32 position) = _statedPosition(stated, input);
        for (uint256 j = 0; stated_ && j < stated.checks.length; j++) {
            if (stated.checks[j].checkpoint == position) {
                return (true, stated.checks[j]);
            }
        }
    }

    // ------------------------------------------------------------- challenge

    /// Take a challenge, ABI-encoded, and admit it or revert with why not. It
    /// disputes the output of one stage of an accepted claim: the challenger
    /// opens the claim's checkpoint at that stage, states the output its own
    /// run of the stage ends in, and has posted the body of its trace.
    function submitChallenge(bytes calldata encoded) external returns (bytes32 challengeId) {
        Challenge memory challenge = abi.decode(encoded, (Challenge));
        Accepted memory claim = claims[challenge.claimId];
        if (claim.submittedAt == 0) revert UnknownClaim(challenge.claimId);
        if (block.timestamp > claim.submittedAt + challengePeriod) revert ChallengePeriodOver();

        _open(claim, challenge.stage, challenge.checkpoint, challenge.path);
        // A stage that names a program outside the approved set is not a
        // matter for a replay: Raster's check program proves the claim
        // wired wrongly, and `voidClaim` takes that proof.
        if (registry.stageOf(claim.procedure, challenge.checkpoint.program) == bytes32(0)) {
            revert UnapprovedProgram(challenge.checkpoint.program);
        }
        if (challenge.claimedOutput == challenge.checkpoint.outputSha256) revert OutputNotDisputed();
        // The trace is in the one shape the protocol fixes for its length. A
        // window the challenger chose, or another packing of the fingerprint,
        // is a trace no defender is held to answer.
        uint64 window = IwebsEncoding.protocolWindow(challenge.header.fingerprintLen);
        if (window == 0) revert TraceTooShort();
        if (challenge.header.windowSize != window) revert WindowSizeNotProtocol();
        if (challenge.header.bitsPerItem != IwebsEncoding.protocolBitsPerItem(window)) {
            revert NonCanonicalBitsPerItem();
        }
        bytes32 traceHeaderDigest = IwebsEncoding.traceHeaderDigest(challenge.header);

        _checkPosted(challenge.availability, challenge.challenger, uint64(block.timestamp) + faultProofPeriod);
        bool body;
        for (uint256 i = 0; i < challenge.availability.length; i++) {
            body = body || _has(challenge.availability[i].contents.traceBodies, traceHeaderDigest);
        }
        if (!body) revert TraceBodyNotPosted();

        challengeId = sha256(abi.encode(challenge));
        if (challenges[challengeId].challengedAt != 0) revert AlreadySubmitted(challengeId);
        challenges[challengeId] = Admitted({
            claimId: challenge.claimId,
            challenger: challenge.challenger,
            stage: challenge.stage,
            traceHeaderDigest: traceHeaderDigest,
            claimedOutput: challenge.claimedOutput,
            challengedAt: uint64(block.timestamp),
            program: challenge.checkpoint.program,
            inputCommitment: challenge.checkpoint.inputCommitment,
            dismissedAt: 0
        });
        emit ChallengeAdmitted(challengeId, challenge.claimId, challenge.challenger, challenge.stage);
    }

    /// Hold a presented checkpoint to its place in a claim's list.
    function _open(Accepted memory claim, uint32 stage, Checkpoint memory checkpoint, bytes32[] memory path)
        private
        pure
    {
        if (
            !RasterClaim.opens(
                claim.checkpointsRoot, claim.checkpointCount, RasterClaim.checkpointLeaf(checkpoint), stage, path
            )
        ) revert NotTheCheckpoint();
    }

    // -----------------------------------------------------------------------
    // A fault shown, with no replay
    // -----------------------------------------------------------------------
    //
    // A replay runs the program a checkpoint names on the inputs it names, so
    // it says nothing of whether that is the program that should run or
    // whether those inputs came from where the pipeline takes them. Raster's
    // check program says both, and a proof of it that states a fault voids
    // the claim. Two more things void one, read from the claim's own
    // checkpoints. In each case the claim is void in the same transaction:
    // there is nothing to answer. Anyone may show a fault. What a void claim
    // costs its claimer is not here.

    /// Hold a Groth16 seal to a program and its journal. The verifier
    /// reverts on a proof it does not take, with its own errors or with
    /// none.
    function _verify(bytes memory seal, bytes32 imageId, bytes memory journal) private view {
        try verifier.verify(seal, imageId, sha256(journal)) {}
        catch {
            revert ProofNotVerified();
        }
    }

    function _void(bytes32 claimId, uint32 stage, ClaimFault fault) private {
        voided[claimId] = Voided({fault: fault, stage: stage, voidedAt: uint64(block.timestamp)});
        emit ClaimVoided(claimId, stage, fault);
    }

    function _held(bytes32 claimId) private view returns (Accepted memory claim) {
        claim = claims[claimId];
        if (claim.submittedAt == 0) revert UnknownClaim(claimId);
        if (voided[claimId].voidedAt != 0) revert AlreadyVoided(claimId);
    }

    /// Show a fault of a claim: `encoded` is a `ShownFault`, which says which
    /// fault and gives what shows it. Reverts with `NoFault` when the claim
    /// is as it should be there.
    ///
    /// Nothing here is the challenger's word. A wiring proof is Raster's, of
    /// the header this contract made of the claim. The rest is read from the
    /// claim's own checkpoints and records, each held to what the contract
    /// took when the claim arrived.
    function voidClaim(bytes calldata encoded) external {
        ShownFault memory shown = abi.decode(encoded, (ShownFault));
        Accepted memory claim = _held(shown.claimId);
        ClaimFault found;
        uint32 stage;
        if (shown.fault == ClaimFault.Wiring) {
            found = _wiringFault(claim, shown);
        } else if (shown.fault == ClaimFault.UnreadableInputs) {
            stage = shown.stage;
            found = _unreadableInputs(claim, shown);
        } else if (shown.fault == ClaimFault.NotTheReadCheck) {
            stage = claim.checkpointCount - 1;
            found = _anotherReadCheck(claim, shown);
        }
        if (found == ClaimFault.None) revert NoFault();
        _void(shown.claimId, stage, found);
    }

    /// `wiring_proof_is_of`: a proof of Raster's check program that states a
    /// fault, of this claim's header, under the procedure's structure. Which
    /// fault it states is not read.
    function _wiringFault(Accepted memory claim, ShownFault memory shown) private view returns (ClaimFault) {
        CheckVerdict memory verdict = RasterJournal.readCheck(shown.journal);
        if (!verdict.fault) revert NotAFaultVerdict();
        // The digest is of a header this contract made of the procedure's
        // structure, and the check program holds a claim to the structure its
        // header names, so a proof of this digest is of that structure.
        if (verdict.claimDigest != claim.claimDigest) revert AnotherClaim();
        // The journal names the program a stage's input list was read by. A
        // proof that names another read it by nothing this contract knows.
        if (verdict.authorized && verdict.authorizationImageId != authorizationImageId) {
            revert AuthorizationImageIdMismatch();
        }
        _verify(shown.seal, pipelineCheckImageId, shown.journal);
        return ClaimFault.Wiring;
    }

    /// `check_readable`: a stage's input list is not one every reader takes
    /// the same way and Raster's authorization program reads.
    function _unreadableInputs(Accepted memory claim, ShownFault memory shown) private pure returns (ClaimFault) {
        _open(claim, shown.stage, shown.checkpoint, shown.path);
        if (sha256(shown.manifest) != shown.checkpoint.inputCommitment) revert NotTheInputManifest();
        (bool readable,,) = InputManifest.commitmentOf(shown.manifest, "");
        return readable ? ClaimFault.None : ClaimFault.UnreadableInputs;
    }

    /// `check_read_check`: the checkpoint the claim's records name for an
    /// input of its result stage did not produce what that stage loaded. A
    /// record is taken from the check at that position, and the result stage
    /// is too short to be disputed, so the position is held here. Raster's
    /// proof holds the result stage to the stage the structure gives it.
    function _anotherReadCheck(Accepted memory claim, ShownFault memory shown) private pure returns (ClaimFault) {
        if (IwebsEncoding.statedRecordsDigest(shown.stated) != claim.statedDigest) revert NotTheStatedRecords();
        _open(claim, claim.checkpointCount - 1, shown.checkpoint, shown.path);
        if (sha256(shown.manifest) != shown.checkpoint.inputCommitment) revert NotTheInputManifest();
        (bool named, uint32 position) = _statedPosition(shown.stated, shown.input);
        if (!named) revert NoStatedCheck();
        (bool readable, bool found, bool is32, bytes32 loaded) =
            InputManifest.valueOf(shown.manifest, bytes(shown.input));
        if (!readable) return ClaimFault.UnreadableInputs;
        if (!found) revert NotAnInput();
        _open(claim, position, shown.producer, shown.producerPath);
        return is32 && shown.producer.outputCommitment == loaded ? ClaimFault.None : ClaimFault.NotTheReadCheck;
    }

    /// The position a claim's records name for an input of its result stage.
    function _statedPosition(StatedRecords memory stated, string memory input) private pure returns (bool, uint32) {
        for (uint256 i = 0; i < stated.resultInputs.length; i++) {
            if (IwebsEncoding.sameText(stated.resultInputs[i].name, input)) {
                return (true, stated.resultInputs[i].position);
            }
        }
        return (false, 0);
    }

    // -----------------------------------------------------------------------
    // A fault proof
    // -----------------------------------------------------------------------

    /// Show a challenger's trace false: `encoded` is a `FaultProof`, a Raster
    /// fault proof as `iwebs fault prove` writes it.
    ///
    /// A challenge states that honest execution of the disputed checkpoint's
    /// program on its inputs gives another output, and posts the trace of
    /// that execution. A fault proof is a window of that trace re-executed in
    /// RISC Zero, ending at a step the trace gets wrong. So the challenge is
    /// dismissed when the proof is one of Raster's transition program, has
    /// reached that verdict, and is about this challenge: the trace it posted,
    /// the checkpoint's program and the checkpoint's inputs. These are the
    /// checks of `raster_core::pipeline::defend` for a refutation, made here.
    ///
    /// Anyone may send it: the proof says the same whoever holds it. No clock
    /// is read, and nothing follows from a dismissal yet.
    function submitFaultProof(bytes calldata encoded) external {
        FaultProof memory proof = abi.decode(encoded, (FaultProof));
        Admitted storage challenge = challenges[proof.challengeId];
        if (challenge.challengedAt == 0) revert UnknownChallenge(proof.challengeId);
        if (challenge.dismissedAt != 0) revert AlreadyDismissed(proof.challengeId);

        FaultVerdict memory verdict = RasterJournal.read(proof.journal);
        if (!verdict.finished) revert NotAFaultVerdict();
        // The journal names the programs its own earlier steps and its inputs
        // were checked by. A proof that names others was checked by nothing
        // this contract knows.
        if (verdict.transitionImageId != transitionImageId) revert TransitionImageIdMismatch();
        if (verdict.authorizationImageId != authorizationImageId) revert AuthorizationImageIdMismatch();
        if (verdict.refutedTrace != challenge.traceHeaderDigest) revert AnotherTraceCommitment();
        if (verdict.program != challenge.program) revert AnotherProgram();
        if (verdict.inputManifest != challenge.inputCommitment) revert AnotherInputManifest();

        _verify(proof.seal, transitionImageId, proof.journal);

        challenge.dismissedAt = uint64(block.timestamp);
        emit ChallengeDismissed(proof.challengeId, challenge.claimId);
    }
}

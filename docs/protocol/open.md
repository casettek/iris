# What is open

Every known gap, in one place. Nothing on another page is closed by being
missing here: if a gap is found, it is added to this list.

The first group is left open on purpose. The second and third are not
decided. The last is what Raster would have to change.

## Left open on purpose

- **What follows a claim.** Nothing reads a void claim, an unanswered
  challenge or a dismissal. A claim with an unanswered challenge and a claim
  with none are held the same way. The clocks that close a claim or a
  challenge, bonds, and what an unchallenged claim becomes are not built.
  `submitFaultProof` reads no clock: the fault-proof period is used only for
  how long a challenge's trace must stay retrievable.
- **Several challenges of one claim.** Each is admitted and dismissed alone.
  How they are settled together belongs with the clocks and bonds.
- **The trusted hosts.** The attester signs what each posted blob holds, the
  relayer posts Celestia's block roots, and a source's signer signs that a
  server answered a request with a document
  ([what replaces each](overview.md#what-is-trusted-today)). The signer today
  is the host itself, and which documents to fetch is its choice.
- **The proof that replaces the attester.** The stand-in runs host code: the
  source step, the checkpoint package check, the reading of records, and
  Raster's trace header. A receipt needs that code in a crate a guest can
  build. The source step already is one, in `source-phase`.
- **A wrongly linked stage is not void at once.** A challenger sees a hash
  that is not its own and not what is wrong behind it, so a stage that ran
  another program or loaded a wrong input is challenged like one with a wrong
  output, and the challenge stands. It is void at once only when its defender
  shows the checkpoint. What closes a challenge nothing dismisses is the
  first item above.
- **A record read from another check is void only once the claim's
  checkpoints are shown.** The rule reads the claim's last checkpoint, its
  input list and the checkpoint its records name. A claim posts none of them
  ([the note](../proposals/checkpoint-hashes-only.md)), and in this lie all
  differ from a challenger's own. The forged check stage is challenged where
  it is long enough to replay. Where it is not, as on the small test model,
  nothing catches the lie: the blockchain tier holds the rule on checkpoints
  read from the claimer's directory.
- **Short stages.** A stage whose trace is shorter than a replay window
  cannot be challenged ([the issue](../issues/short-stage-fault-window.md)):
  a contract refuses a trace that short. That now covers a short stage that
  is linked wrongly as well as one executed wrongly.
  The claimer chooses the input, so it can make one occur. Three cases are
  short whatever the claimer does: the result stage, which is three steps and
  one per form; a source of a few hundred bytes; and, on small prompts, the
  bind and check stages. A layer stage of the mistral family that is given
  another layer's weights states the fault and passes no rows on, so what is
  left of it is short too: under the window on the small test model, and long
  enough to replay on Ministral 3B, where the blockchain tier challenges it. The
  contract does not rest on the result stage: it
  takes the result on the submitted text itself, and for a consensus the
  agreement on the two. A result step that grows past what a contract can
  recompute has to be a stage long enough to replay.
- **Two commitments to one output.** A checkpoint holds the hash of a
  stage's output bytes, which a dispute is about, and its structural
  commitment, which the input comparison uses. Raster's proof guest checks
  the output against both at the end of a stage and publishes only the byte
  hash. So a claimer can list a true byte hash beside the structural
  commitment of a made-up value, feed that value to a later stage, and pass
  the comparison. Closing it needs a proof: either Raster publishes the
  structural commitment in the window's journal, or a proof of this
  repository's own ties the two.

## Open in the protocol

- **A stage that cannot run on what it is given.** A replay shows a lie only
  when the stage finishes. A claimer can give a stage a value it is allowed to
  name but cannot run on: a run input of the wrong shape, or a held value
  that stops the program. The stages are written to state a fault and finish,
  and the tests replay each kind of misplaced value (another layer's
  weights, another range's marks, another stage's output) on the small model
  and on gemma E2B. No test gives every stage every value. As Raster's stage
  challenge is designed, a trace that does not reach the program's end is
  refuted as a misstated one, so a challenger of such a stage has nothing to
  win with. Read from the design, not run.
- **A true trace with a false label.** Raster has a second defence: the
  challenger's trace is an honest run, and ends in another output than the
  challenger stated for it (`TerminalMatch`). The contract does not take it,
  so such a challenge cannot be dismissed on chain. It needs the stated
  output compared with the one the window ends in.
- **Raster's defence is not taken.** A claim is Raster's now: a contract makes
  Raster's header of it, and a proof of Raster's check program voids one wired
  wrongly or dismisses a challenge that is
  ([how](../proposals/raster-claim-adapters.md)). Raster's own challenge opens
  the claim's checkpoint, which a challenger here does not see, and its
  defence proves the claim's stage consistent. Here the challenger gives its
  own checkpoint and a defender proves a fault of that. And the stage
  challenge and its defence rule are IWEBS's copy of the ones Raster had
  before (`blockchain/rules/src/checks/stage_dispute.rs`), where Raster now
  wraps the fault proof in a defence proof.
- **More than one right checkpoint.** A checkpoint's hash covers its stage's
  label, which Raster does not judge, and Raster's checks do not refuse an
  input list that holds more than the stage takes. A challenge that gives
  such a checkpoint is dismissed by showing the claim's own. Whether a claim
  that states one should be refused is not looked into.
- **The constants are run inputs.** The empty values a pipeline starts from
  (`no_source`, `empty_prompt`, `empty_sequence`, `no_claim`) are run inputs
  the import gives, and a procedure pins their commitments. Raster's advice is
  that a value a pipeline's meaning rests on is made by a stage that takes
  nothing.
- **The admission of a challenge.** `iwebs challenge check` asks whether the
  challenge is admitted (`verify_challenge`). The contract makes
  the trace-shape checks of that admission and not the rest, and the attester
  signs only that the posted body is a well-formed trace with the header the
  challenge names.
- **Reading an output by its index.** The stand-in reads a record out of an
  output with the output's index, given by the claimer, after checking that
  the index and the payload have the same root. A proof program should not
  rest on an index the prover chose: Raster's selection proofs tie a selected
  value to the payload's own root, and the record can be compared by encoding
  the submitted one, with no decoding at all.
- **The signer's key is a run input.** The `source` stage checks attestations
  against the key the run gives it and states that key in its record. No
  stage input pins the key. The contract compares the key in the submitted
  record with the one it requires, which holds as long as the `source`
  checkpoint is true.
- **Upgrades.** A deployment takes proofs of one build of Raster and one
  release of RISC Zero's circuits.

## Open in the tools

- **A list of stages that is not the pipeline's, in one way only.** The
  blockchain tier leaves a stage out, and Raster's proof of the layout voids
  the claim. No test adds a stage, puts two in another order, or states a
  count a stage decides at run time falsely.
- **A challenger proves a fault of a shown checkpoint only at the first stage
  it differs at.** `challenge build --shown` gives Raster's checks the
  checkpoint shown for that stage, with its own before it. A second lie in a
  later stage needs the same again.
- **The cost of a challenge.** Admitting one used about 770,000 to 870,000 gas
  on the small model's claims, most of it reading the challenger's input list
  on chain.
- **No fault proof of a full-size stage.** The proofs made so far are of a
  small fixture and of the small test case. How long a window of a real stage
  takes to prove is not measured.
- **`iwebs fault prove` and the contract ask slightly different things.**
  `fault prove` holds its proof to the checkpoint of the claim bundle it is
  given, while the challenge on chain is of the challenger's checkpoint. A
  fault proof answers a challenger that ran the claim's program on the
  claim's inputs, so the two have the same program and inputs, which is all a
  fault proof names, and the proof serves both.
  `fault prove` also does not ask which authorization program the journal
  names; `iwebs evm fault-proof` and the contract do.
- **The forged verdict is built for one inference.** `iwebs test
  corrupt-claim --fault verdict` refuses a consensus claim.
- **A consensus claim posts its text once per inference.** Each model cuts
  the text into its own slices, and the slices are what is posted.
- **`claim build` checks its own consensus claim against pins made at that
  moment.** A contract's are the file it was given. The two differ only if a
  stage was re-locked in between.
- **Formatting stops at the stage code.** `just fmt` leaves the stage crates
  and what they are built from, because formatting them changes every program
  id ([testing](../workflows/testing.md#formatting)). They are formatted at
  the next re-lock.
- **Nothing runs automatically.** There is no CI.

## What Raster would have to change

[`docs/issues/`](../issues/README.md) holds the gaps that are Raster's to
close, each with what IWEBS does in the meantime.

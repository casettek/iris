//! The calldata of the contracts' calls: `iwebs evm`.

use crate::blockchain::evm;
use crate::*;

#[derive(Debug, Subcommand)]
pub(crate) enum EvmCommand {
    /// The call that registers a specification's procedure.
    Procedure {
        #[arg(long, default_value = procedure_definition::SPECIFICATION_TOML)]
        specification: PathBuf,
        #[arg(long)]
        pins: Option<PathBuf>,
    },
    /// The call that submits a claim.
    Claim {
        /// The claim's `claim_submission.json`, posted and attested.
        #[arg(long)]
        submission: PathBuf,
    },
    /// The call that submits a challenge.
    Challenge {
        /// The `challenge_submission.json` that `challenge post` wrote,
        /// attested.
        #[arg(long)]
        challenge: PathBuf,
        /// The disputed claim's `claim_submission.json`, in its directory.
        #[arg(long)]
        submission: PathBuf,
    },
    /// The call that dismisses a challenge with a Raster `pipeline_defence`
    /// proof (`defendChallenge`). Without a challenge: the proof's journal and
    /// seal as a contract takes them, and what a contract reads from the
    /// journal.
    Defence {
        /// The `defence_proof.bin` that `challenge answer --prove` wrote.
        #[arg(long)]
        receipt: PathBuf,
        /// The answered challenge's `challenge_submission.json`.
        #[arg(long, requires = "submission", requires = "specification")]
        challenge: Option<PathBuf>,
        /// The disputed claim's `claim_submission.json`, in its directory.
        #[arg(long, requires = "challenge")]
        submission: Option<PathBuf>,
        /// A specification of the claim's procedure.
        #[arg(long, requires = "challenge")]
        specification: Option<PathBuf>,
    },
    /// A wiring proof's journal and seal as a contract takes them, and what
    /// a contract reads from the journal.
    WiringProof {
        /// The `wiring_proof.bin` that `challenge build --prove-wiring`
        /// wrote.
        #[arg(long)]
        receipt: PathBuf,
    },
    /// The ids of Raster's proof programs that a contract pins.
    ProofPrograms,
}

pub(crate) fn run(command: EvmCommand) -> Result<ExitCode> {
    {
        let base_dir = std::env::current_dir().context("failed to resolve current directory")?;
        let call = match command {
            EvmCommand::Procedure {
                specification,
                pins,
            } => evm::procedure_call(&claim_check::spec_procedure(
                &absolute(&base_dir, &specification),
                pins.map(|path| absolute(&base_dir, &path)).as_deref(),
            )?)?,
            EvmCommand::Claim { submission } => evm::claim_call(&absolute(&base_dir, &submission))?,
            EvmCommand::Challenge {
                challenge,
                submission,
            } => evm::challenge_call(
                &absolute(&base_dir, &challenge),
                &absolute(&base_dir, &submission),
            )?,
            EvmCommand::Defence {
                receipt,
                challenge: Some(challenge),
                submission: Some(submission),
                specification: Some(specification),
            } => evm::defence_call(
                &absolute(&base_dir, &challenge),
                &absolute(&base_dir, &submission),
                &claim_check::spec_procedure(&absolute(&base_dir, &specification), None)?,
                &absolute(&base_dir, &receipt),
            )?,
            EvmCommand::Defence { receipt, .. } => {
                evm::defence_proof_parts(&absolute(&base_dir, &receipt))?
            }
            EvmCommand::WiringProof { receipt } => {
                evm::wiring_proof_parts(&absolute(&base_dir, &receipt))?
            }
            EvmCommand::ProofPrograms => evm::proof_programs(),
        };
        println!("{}", serde_json::to_string_pretty(&call)?);
        Ok(ExitCode::SUCCESS)
    }
}

//! Whether a stage challenge is one to post or to take.
//!
//! A challenge is admitted on its own bytes, before anyone answers it: it is
//! about a stage of the commitment it names, it states another output than
//! that stage's checkpoint holds, and its trace commitment has the shape the
//! protocol fixes for a trace of its length. The first two are
//! [`blockchain_rules::checks::stage_dispute::admit`]. The shape is Raster's:
//! the window size and the packing its prover proves a window under.

use blockchain_rules::checks::stage_dispute::{admit, AdmittedChallenge, StageChallenge};
use raster_prover::challenge::protocol_window_size;
use raster_prover::trace::FaultProofConfig;

/// Admit a stage challenge, or say why it is refused.
pub fn verify_challenge(challenge: &StageChallenge) -> Result<AdmittedChallenge, String> {
    let admitted = admit(challenge).map_err(|refusal| refusal.to_string())?;
    let header = &challenge.trace_commitment_header;
    let required = usize::try_from(header.fingerprint_len)
        .ok()
        .and_then(protocol_window_size)
        .ok_or_else(|| {
            format!(
                "a trace of {} step(s) is too short to dispute",
                header.fingerprint_len
            )
        })?;
    if header.window_size != required as u64 {
        return Err(format!(
            "a trace of {} step(s) is proven in windows of {required}, and the challenge's trace \
             commitment has windows of {}",
            header.fingerprint_len, header.window_size
        ));
    }
    let canonical = FaultProofConfig::from_window_size(required)
        .map_err(|error| format!("no proof is made in windows of {required}: {error}"))?;
    if header.bits_packer.0 != canonical.bits_per_item {
        return Err(format!(
            "a window of {required} packs {} bit(s) an item, and the challenge's trace commitment \
             packs {}",
            canonical.bits_per_item, header.bits_packer.0
        ));
    }
    Ok(admitted)
}

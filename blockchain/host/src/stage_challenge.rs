//! Whether a stage challenge's trace header is in the protocol's canonical
//! shape for its length.

use raster_core::transition::TraceCommitmentHeader;
use raster_prover::challenge::protocol_window_size;
use raster_prover::trace::FaultProofConfig;

/// Check that `header` uses the protocol window size and canonical bits per
/// item for its trace length.
pub fn verify_trace_header(header: &TraceCommitmentHeader) -> Result<(), String> {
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
    Ok(())
}

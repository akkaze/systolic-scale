//! Write-request buffer accounting.

/// Counts write traffic that passed through the write buffer.
#[derive(Debug, Default)]
pub(crate) struct WriteBuffer {
    pub(crate) requests: u64,
    pub(crate) bytes: u64,
}

impl WriteBuffer {
    pub(crate) fn record(&mut self, requests: u64, tx_bytes: u64) {
        self.requests += requests;
        self.bytes += requests * tx_bytes;
    }
}

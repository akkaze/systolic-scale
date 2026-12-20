//! Read-request buffer accounting.

/// Counts read traffic that passed through the read buffer.
#[derive(Debug, Default)]
pub(crate) struct ReadBuffer {
    pub(crate) requests: u64,
    pub(crate) bytes: u64,
}

impl ReadBuffer {
    pub(crate) fn record(&mut self, requests: u64, tx_bytes: u64) {
        self.requests += requests;
        self.bytes += requests * tx_bytes;
    }
}

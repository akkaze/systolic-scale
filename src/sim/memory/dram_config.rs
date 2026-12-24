//! The DRAM channel count and interleave granularity are simulator knobs, not
//! properties of a hand-written YAML file: this module rewrites the Ramulator
//! config before instantiation, so one file serves every channel count.
//!
//! A channel *is* a controller in Ramulator — `GenericDRAM` instantiates one
//! `Channel i` per entry of `memory_system.controllers` — so setting the
//! channel count is a matter of replicating that list. The channel of a
//! request is then decided by the address bits, which is why the same mapping
//! is reproduced here for per-channel traffic accounting.

use serde_yaml::{Mapping, Value};

use crate::sim::Error;

/// Address → channel mapping of the instantiated memory system.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChannelMap {
    /// Number of controllers (channels) in the final config.
    pub channels: usize,
    /// `interleave_bits` of the cache-line mapper.
    pub interleave_bits: usize,
    /// Whether the mapper is `CacheLineInterleave`; only then can the channel
    /// of an address be recomputed on the Rust side.
    pub cache_line: bool,
}

impl ChannelMap {
    /// Channel that `addr` is routed to: `(addr >> (log2(tx) + ib)) & (N-1)`.
    /// `None` when the mapper is not cache-line interleaving.
    pub fn channel_of(&self, addr: i64, tx_bytes: u64) -> Option<usize> {
        if !self.cache_line {
            return None;
        }
        let shift = tx_bytes.trailing_zeros() as u64 + self.interleave_bits as u64;
        Some((((addr as u64) >> shift) as usize) & (self.channels.max(1) - 1))
    }
}

fn key(k: &str) -> Value {
    Value::String(k.to_string())
}

/// Rewrite `text`, overriding the channel count and/or the interleave
/// granularity, and report the mapping that results.
pub(crate) fn rewrite(
    text: &str,
    channels: Option<usize>,
    interleave_bits: Option<usize>,
) -> Result<(String, ChannelMap), Error> {
    let mut root: Value = serde_yaml::from_str(text)
        .map_err(|e| Error::Dram(format!("cannot parse DRAM config: {e}")))?;
    let mem = root
        .as_mapping_mut()
        .and_then(|m| m.get_mut(key("memory_system")))
        .and_then(Value::as_mapping_mut)
        .ok_or_else(|| Error::Dram("DRAM config has no `memory_system` mapping".into()))?;

    let controllers = mem
        .get_mut(key("controllers"))
        .and_then(Value::as_sequence_mut)
        .ok_or_else(|| Error::Dram("`memory_system.controllers` must be a list".into()))?;
    if controllers.is_empty() {
        return Err(Error::Dram("`memory_system.controllers` is empty".into()));
    }
    if let Some(n) = channels {
        if n == 0 {
            return Err(Error::Dram("DRAM channel count must be at least 1".into()));
        }
        let template = controllers.clone();
        *controllers = (0..n)
            .map(|i| template[i % template.len()].clone())
            .collect();
    }
    let n = controllers.len();

    let mapper = mem.entry(key("channel_mapper")).or_insert_with(|| {
        let mut m = Mapping::new();
        m.insert(
            key("impl"),
            Value::String("CacheLineInterleave".to_string()),
        );
        Value::Mapping(m)
    });
    let mapper = mapper
        .as_mapping_mut()
        .ok_or_else(|| Error::Dram("`channel_mapper` must be a mapping".into()))?;
    let impl_name = mapper
        .get(key("impl"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let cache_line = impl_name == "CacheLineInterleave";
    if interleave_bits.is_some() && !cache_line {
        return Err(Error::Dram(format!(
            "interleave_bits only applies to CacheLineInterleave, config uses `{impl_name}`"
        )));
    }
    if let Some(bits) = interleave_bits {
        mapper.insert(key("interleave_bits"), Value::Number(bits.into()));
    }
    let bits = mapper
        .get(key("interleave_bits"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    if cache_line && n > 1 && !n.is_power_of_two() {
        return Err(Error::Dram(format!(
            "CacheLineInterleave requires a power-of-two channel count, got {n}"
        )));
    }

    let yaml = serde_yaml::to_string(&root)
        .map_err(|e| Error::Dram(format!("cannot serialise DRAM config: {e}")))?;
    Ok((
        yaml,
        ChannelMap {
            channels: n,
            interleave_bits: bits,
            cache_line,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG: &str = r#"
frontend: { impl: External, clock_ratio: 1 }
memory_system:
  impl: GenericDRAM
  clock_ratio: 1
  channel_mapper:
    impl: CacheLineInterleave
    interleave_bits: 0
  controllers:
    - impl: GenericDDR
      read_buffer_size: 32
"#;

    #[test]
    fn replicates_controllers() {
        let (yaml, map) = rewrite(CFG, Some(8), None).unwrap();
        assert_eq!(map.channels, 8);
        assert!(map.cache_line);
        let root: Value = serde_yaml::from_str(&yaml).unwrap();
        let controllers = root["memory_system"]["controllers"].as_sequence().unwrap();
        assert_eq!(controllers.len(), 8);
        assert_eq!(controllers[0]["read_buffer_size"].as_u64(), Some(32));
        // The rest of the config is untouched.
        assert_eq!(root["frontend"]["clock_ratio"].as_u64(), Some(1));
    }

    #[test]
    fn overrides_interleave_bits() {
        let (_, map) = rewrite(CFG, Some(4), Some(6)).unwrap();
        assert_eq!(map.interleave_bits, 6);
        assert_eq!(map.channels, 4);
    }

    #[test]
    fn rejects_non_power_of_two_channels() {
        assert!(rewrite(CFG, Some(3), None).is_err());
    }

    #[test]
    fn channel_follows_the_address_bits() {
        let (_, map) = rewrite(CFG, Some(8), None).unwrap();
        // tx = 64 B, interleave_bits = 0: one channel per cache line.
        assert_eq!(map.channel_of(0, 64), Some(0));
        assert_eq!(map.channel_of(64, 64), Some(1));
        assert_eq!(map.channel_of(7 * 64, 64), Some(7));
        assert_eq!(map.channel_of(8 * 64, 64), Some(0));
        // interleave_bits = 3: one channel per 8 lines.
        let (_, map) = rewrite(CFG, Some(8), Some(3)).unwrap();
        assert_eq!(map.channel_of(0, 64), Some(0));
        assert_eq!(map.channel_of(7 * 64, 64), Some(0));
        assert_eq!(map.channel_of(8 * 64, 64), Some(1));
    }
}

//! Reader for SCALE-Sim `.cfg` (INI) files, so existing SCALE-Sim
//! configurations can be reused directly.
//!
//! Only the keys that affect this model are consumed; the rest are ignored so
//! that unmodified SCALE-Sim config files keep working.

use std::path::PathBuf;

use crate::config::{ArrayConfig, Dataflow, Datapath, Implementation, MemoryConfig, SimConfig};

/// Subset of a SCALE-Sim configuration.
#[derive(Debug, Clone, Default)]
pub struct ScaleIni {
    pub run_name: String,
    pub array_height: usize,
    pub array_width: usize,
    pub ifmap_sram_kb: usize,
    pub filter_sram_kb: usize,
    pub ofmap_sram_kb: usize,
    pub dataflow: Option<Dataflow>,
    /// `InterfaceBandwidth = USER` bandwidth list, in bytes per cycle.
    pub bandwidth: Option<u32>,
    pub use_ramulator_trace: bool,
}

impl ScaleIni {
    /// Load and parse a SCALE-Sim `.cfg` file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("cannot read `{}`: {e}", path.as_ref().display()))?;
        Self::parse(&text)
    }

    /// Parse the INI text. Unknown keys and sections are ignored.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut ini = ScaleIni::default();
        let mut section = String::new();

        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.split(['#', ';']).next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                section = name.trim().to_ascii_lowercase();
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(format!("line {}: expected `key = value`", lineno + 1));
            };
            let key = key.trim().to_ascii_lowercase();
            let value = value.trim().trim_matches('"');

            let num = |v: &str| -> Result<usize, String> {
                v.parse::<usize>().map_err(|_| {
                    format!("line {}: `{key}` expects an integer, got `{v}`", lineno + 1)
                })
            };

            match (section.as_str(), key.as_str()) {
                ("general", "run_name") => ini.run_name = value.to_string(),
                ("architecture_presets", "arrayheight") => ini.array_height = num(value)?,
                ("architecture_presets", "arraywidth") => ini.array_width = num(value)?,
                ("architecture_presets", "ifmapsramszkb") => ini.ifmap_sram_kb = num(value)?,
                ("architecture_presets", "filtersramszkb") => ini.filter_sram_kb = num(value)?,
                ("architecture_presets", "ofmapsramszkb") => ini.ofmap_sram_kb = num(value)?,
                ("architecture_presets", "dataflow") => {
                    ini.dataflow = Some(value.to_ascii_lowercase().parse()?);
                }
                ("architecture_presets", "bandwidth") => {
                    ini.bandwidth = value
                        .split(',')
                        .filter_map(|x| x.trim().parse::<u32>().ok())
                        .max();
                }
                ("run_presets", "useramulatortrace") => {
                    ini.use_ramulator_trace = value.eq_ignore_ascii_case("true");
                }
                _ => {}
            }
        }

        if ini.array_height == 0 || ini.array_width == 0 {
            return Err("`ArrayHeight` and `ArrayWidth` are required".to_string());
        }
        Ok(ini)
    }

    /// Convert to this simulator's configuration.
    ///
    /// SCALE-Sim splits on-chip storage into ifmap/filter/ofmap buffers; this
    /// model has a single buffer, so the activation and weight buffers are
    /// summed. The interface bandwidth is taken from `[architecture_presets]
    /// Bandwidth` when `InterfaceBandwidth = USER`.
    pub fn to_config(&self, dram_config: impl Into<PathBuf>) -> SimConfig {
        let sram_kb = if self.ifmap_sram_kb + self.filter_sram_kb > 0 {
            self.ifmap_sram_kb + self.filter_sram_kb
        } else {
            MemoryConfig::default().sram_kb
        };
        SimConfig {
            implementation: Implementation::Systolic(ArrayConfig {
                height: self.array_height,
                width: self.array_width,
                dataflow: self.dataflow.unwrap_or(Dataflow::WS),
                ..ArrayConfig::default()
            }),
            memory: MemoryConfig {
                dram_config: dram_config.into(),
                sram_kb,
                datapath: Datapath::Fp32,
                bytes_per_cycle: self.bandwidth.map(f64::from).unwrap_or(64.0),
                mem_clock_ratio: 1,
                ..MemoryConfig::default()
            },
            double_buffer: true,
            stream_writeback: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
[general]
run_name = resnet50

[run_presets]
InterfaceBandwidth = USER
UseRamulatorTrace = True

[architecture_presets]
ArrayHeight = 32
ArrayWidth = 16
ifmapsramszkB = 128
filtersramszkB = 256
ofmapsramszkB = 64
Dataflow = ws
Bandwidth = 64, 128

[layout]
IfmapCustomLayout = False
"#;

    #[test]
    fn parses_scale_cfg() {
        let ini = ScaleIni::parse(SAMPLE).unwrap();
        assert_eq!(ini.run_name, "resnet50");
        assert_eq!(ini.array_height, 32);
        assert_eq!(ini.array_width, 16);
        assert_eq!(ini.ifmap_sram_kb, 128);
        assert_eq!(ini.filter_sram_kb, 256);
        assert_eq!(ini.bandwidth, Some(128));
        assert!(ini.use_ramulator_trace);

        let cfg = ini.to_config("dram.yaml");
        let array = cfg.systolic().expect("a SCALE cfg is a systolic array");
        assert_eq!(array.height, 32);
        assert_eq!(array.width, 16);
        assert_eq!(array.dataflow, Dataflow::WS);
        assert_eq!(cfg.memory.sram_kb, 384);
        assert_eq!(cfg.memory.bytes_per_cycle, 128.0);
    }

    #[test]
    fn rejects_missing_geometry() {
        assert!(ScaleIni::parse("[architecture_presets]\nDataflow = ws\n").is_err());
    }
}

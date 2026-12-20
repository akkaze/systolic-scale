//! Multi-layer workload topology: one GEMM per CSV row.
//!
//! The file format follows the common topology convention: an optional header
//! row, then `name, M, N, K[, sparsity]` per line. Blank lines and `#` comments
//! are ignored.

use std::fs;

use super::Gemm;

/// One layer of a topology file.
#[derive(Debug, Clone)]
pub struct TopologyLayer {
    pub name: String,
    pub gemm: Gemm,
}

/// A parsed topology file.
#[derive(Debug, Clone)]
pub struct Topology {
    pub name: String,
    pub layers: Vec<TopologyLayer>,
}

impl Topology {
    /// Load and parse a topology CSV.
    pub fn from_file(path: &str) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read topology `{path}`: {e}"))?;
        let name = std::path::Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("topology")
            .to_string();
        Self::from_csv(&text, &name)
    }

    /// Parse topology CSV text.
    pub fn from_csv(text: &str, name: &str) -> Result<Self, String> {
        let mut layers = Vec::new();
        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() < 4 {
                return Err(format!(
                    "line {}: expected `name, M, N, K[, sparsity]`, got `{}`",
                    lineno + 1,
                    line
                ));
            }
            // Skip a header row: only when every dimension column is
            // non-numeric on the first line.
            let parsed = (
                fields[1].parse::<usize>(),
                fields[2].parse::<usize>(),
                fields[3].parse::<usize>(),
            );
            let (m, n, k) = match parsed {
                (Ok(m), Ok(n), Ok(k)) => (m, n, k),
                _ if lineno == 0
                    && parsed.0.is_err()
                    && parsed.1.is_err()
                    && parsed.2.is_err() =>
                {
                    continue;
                }
                _ => {
                    return Err(format!(
                        "line {}: M/N/K must be positive integers, got `{}`",
                        lineno + 1,
                        line
                    ))
                }
            };
            if m == 0 || n == 0 || k == 0 {
                return Err(format!("line {}: M, N and K must be non-zero", lineno + 1));
            }
            layers.push(TopologyLayer {
                name: fields[0].trim_matches('"').to_string(),
                gemm: Gemm::new(m, n, k),
            });
        }
        if layers.is_empty() {
            return Err(format!("topology `{name}` contains no layers"));
        }
        Ok(Self {
            name: name.to_string(),
            layers,
        })
    }

    /// Total MAC count over all layers.
    pub fn total_macs(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.gemm.m as u64 * l.gemm.n as u64 * l.gemm.k as u64)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_header_and_comments() {
        let csv = "layer,m,n,k\n# mlp\nfc1, 64, 128, 256\nfc2,64,128,256,4:16\n";
        let t = Topology::from_csv(csv, "mlp").unwrap();
        assert_eq!(t.layers.len(), 2);
        assert_eq!(t.layers[0].name, "fc1");
        assert_eq!(t.layers[0].gemm.m, 64);
        assert_eq!(t.layers[1].gemm.k, 256);
        assert_eq!(t.total_macs(), 2 * 64 * 128 * 256);
    }

    #[test]
    fn rejects_bad_row() {
        let e = Topology::from_csv("fc1,64,128\n", "bad").unwrap_err();
        assert!(e.contains("expected"), "{e}");
        let e = Topology::from_csv("fc1,64,x,128\n", "bad").unwrap_err();
        assert!(e.contains("integers"), "{e}");
        let e = Topology::from_csv("# empty\n", "bad").unwrap_err();
        assert!(e.contains("no layers"), "{e}");
    }
}

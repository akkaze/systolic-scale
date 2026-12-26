//! Batched GEMV: the engine keeps its state between batches, so a weight tile
//! one batch loaded is still on chip for the next one — unless the weights are
//! per batch, in which case every batch starts cold.

use tensorcore_sim::{simulate, simulate_batch, BatchedGemm, Gemm, SimConfig};

/// A small array with enough buffer for a 128 KiB weight tile.
fn config() -> SimConfig {
    let mut cfg = SimConfig::default();
    cfg.memory.dram_config = "configs/ddr4_2400.yaml".into();
    cfg.memory.sram_kb = 256;
    cfg
}

#[test]
fn a_batch_of_one_matches_a_single_run() {
    let cfg = config();
    let gemm = Gemm::new(1, 64, 512);
    let single = simulate(&cfg, gemm).expect("single run");
    let batch = simulate_batch(&cfg, &BatchedGemm::new(1, gemm, true)).expect("batched run");

    assert_eq!(batch.len(), 1);
    assert_eq!(single.total_cycles, batch[0].total_cycles);
    assert_eq!(single.compute_cycles, batch[0].compute_cycles);
    assert_eq!(single.dram_read_bytes, batch[0].dram_read_bytes);
    assert_eq!(single.dram_write_bytes, batch[0].dram_write_bytes);
    assert_eq!(single.sram_hits, batch[0].sram_hits);
    assert_eq!(single.sram_misses, batch[0].sram_misses);
}

#[test]
fn shared_weights_stay_on_chip_but_per_batch_weights_do_not() {
    let cfg = config();
    let gemm = Gemm::new(1, 64, 512);
    let shared = simulate_batch(&cfg, &BatchedGemm::new(3, gemm, true)).expect("shared weights");
    let own = simulate_batch(&cfg, &BatchedGemm::new(3, gemm, false)).expect("per-batch weights");

    // Both runs start cold, so the first batch is the same work.
    assert_eq!(shared[0].dram_read_bytes, own[0].dram_read_bytes);
    assert_eq!(shared[0].total_cycles, own[0].total_cycles);

    // A shared tile is already resident: the later batches read no weights.
    assert!(
        shared[2].dram_read_bytes * 4 < own[2].dram_read_bytes,
        "shared batch 2 read {} B, per-batch read {} B",
        shared[2].dram_read_bytes,
        own[2].dram_read_bytes
    );
    assert!(
        shared[2].total_cycles * 2 < own[2].total_cycles,
        "shared batch 2 took {} cycles, per-batch took {}",
        shared[2].total_cycles,
        own[2].total_cycles
    );

    // A per-batch tile never is: every batch pays the same bill.
    let spread = (own[1].total_cycles as f64 - own[0].total_cycles as f64).abs();
    assert!(
        spread < 0.1 * own[0].total_cycles as f64,
        "per-batch cycles wandered: {} vs {}",
        own[0].total_cycles,
        own[1].total_cycles
    );
}

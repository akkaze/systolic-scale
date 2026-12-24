//! Benchmarks for the tensorcore-sim simulator.
//!
//! Covers the full simulation path (demand scheduling + Ramulator DRAM)
//! across GEMM sizes and dataflows, plus the functional GEMM compute path.

use criterion::{black_box, criterion_group, criterion_main, Criterion};

use tensorcore_sim::{
    sim::{gemm as functional_gemm, Fp32},
    simulate, Dataflow, Datapath, Gemm, Implementation, SimConfig,
};

fn base_cfg(dataflow: Dataflow, datapath: Datapath) -> SimConfig {
    let mut cfg = SimConfig::default();
    if let Implementation::Systolic(array) = &mut cfg.implementation {
        array.height = 16;
        array.width = 16;
        array.dataflow = dataflow;
    }
    cfg.memory.sram_kb = 256;
    cfg.memory.datapath = datapath;
    cfg.memory.bytes_per_cycle = 64.0;
    cfg
}

fn bench_simulate(c: &mut Criterion) {
    let mut g = c.benchmark_group("simulate_gemm");

    // Small, medium and large GEMMs on a 16x16 ws array, fp32.
    let cfg = base_cfg(Dataflow::WS, Datapath::Fp32);
    for (name, m, n, k) in [
        ("128", 128, 128, 128),
        ("256", 256, 256, 256),
        ("384", 384, 384, 384),
    ] {
        g.bench_with_input(name, &(m, n, k), |b, &(m, n, k)| {
            b.iter(|| simulate(black_box(&cfg), Gemm::new(m, n, k)).unwrap())
        });
    }

    // Dataflow comparison at one size.
    let gemm = Gemm::new(256, 256, 256);
    for df in [
        Dataflow::WS,
        Dataflow::OS,
        Dataflow::IS,
        Dataflow::WS_OS,
        Dataflow::AS_OS,
        Dataflow::RS,
        Dataflow::WS_IS,
    ] {
        let cfg = base_cfg(df, Datapath::Fp32);
        g.bench_with_input(format!("df_{df:?}"), &gemm, |b, g| {
            b.iter(|| simulate(black_box(&cfg), *g).unwrap())
        });
    }

    g.finish();
}

fn bench_mixed_precision(c: &mut Criterion) {
    // Same GEMM, same array, only the datapath changes. The DRAM traffic
    // differs so the wall-clock simulation time should differ too.
    let gemm = Gemm::new(256, 256, 256);
    let mut g = c.benchmark_group("datapath");
    for dp in [Datapath::Fp32, Datapath::Fp16, Datapath::Fp16xInt4] {
        let cfg = base_cfg(Dataflow::WS, dp);
        g.bench_with_input(format!("{dp:?}"), &gemm, |b, g| {
            b.iter(|| simulate(black_box(&cfg), *g).unwrap())
        });
    }
    g.finish();
}

fn bench_functional_gemm(c: &mut Criterion) {
    // The pure-compute path (no DRAM): measures the Arithmetic trait / Pe cost.
    let mut g = c.benchmark_group("functional_gemm");
    let (m, n, k) = (256, 256, 256);
    let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32).collect();
    g.bench_function("fp32_256", |bencher| {
        bencher.iter(|| functional_gemm::<Fp32>(black_box(&a), black_box(&b), m, k, n))
    });
    g.finish();
}

criterion_group!(
    benches,
    bench_simulate,
    bench_mixed_precision,
    bench_functional_gemm
);
criterion_main!(benches);

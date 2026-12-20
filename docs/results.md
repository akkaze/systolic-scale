# 结果

以下数据均由本仓库实测（`debug` 构建，单线程），DRAM 配置为
`configs/ddr4_2400.yaml`：DDR4-2400、单通道、`tCK ≈ 0.833 ns`、事务大小 64 B。

## 小 GEMM

16×16 阵列、fp32、256 KiB、64 B/cycle：

| 工作负载        | 总计周期 | 时间    | DRAM 读 | 计算利用率 | 吞吐    |
|-----------------|----------|---------|---------|------------|---------|
| 128×128×128     | 26 561   | 22.1 µs | 131 KB  | 30.8%      | 189.6 GOPS |
| 256×256×256     | 453 755  | 378 µs  | 4.46 MB | 14.4%      | 88.8 GOPS  |

规模翻倍后利用率下降，说明在该配置下已经转为访存受限：stall 周期
（380 539）远高于计算周期（73 216）。

## LLM decode：WS 与 WS-OS 对比

32×16 阵列、fp16、512 KiB、128 B/cycle，`N = K = 2048`，只改变批大小 `M` 与数据流：

| 数据流 | M  | DRAM 读 | stall 周期 | 总周期 | 带宽利用率 |
|--------|----|---------|------------|--------|------------|
| `ws`    | 1  | 8.4 MB  | 675 994    | 940 058  | 7.0% |
| `ws-os` | 1  | 8.4 MB  | 675 994    | 940 058  | 7.0% |
| `ws`    | 64 | 17.0 MB | 1 428 108  | 1 964 172 | 6.9% |
| `ws-os` | 64 | 8.7 MB  | 705 549    | 1 241 613 | 5.6% |

结论：

- **batch = 1 时两种数据流完全等价**：`M` 方向只有一次迭代，权重没有可复用的机会。
- **批量化（M = 64）后 `ws-os` 的权重流量几乎减半**（17.0 → 8.7 MB），
  总周期下降约 37%，这正是连续批处理（continuous batching）decode 的收益来源。

## 复现

```bash
cargo build --release

# 小 GEMM
./target/release/systolic-scale gemm --m 256 --n 256 --k 256

# decode 对比（M = 1 与 M = 64）
for m in 1 64; do
  for df in ws ws-os; do
    ./target/release/systolic-scale gemm \
      --height 32 --width 16 --elem-bytes 2 --sram-kb 512 \
      --bytes-per-cycle 128 --dataflow $df --m $m --n 2048 --k 2048
  done
done
```

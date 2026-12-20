# 命令行

```
systolic-scale <COMMAND>
```

| 命令      | 说明                                  |
|-----------|---------------------------------------|
| `gemm`    | 仿真一个 GEMM `C[M,N] += A[M,K]·B[K,N]` |
| `conv`    | 仿真卷积，经 im2col 转为 GEMM          |
| `presets` | 列出内置架构模板                       |

## 通用参数

| 参数              | 默认值                    | 说明                               |
|-------------------|---------------------------|------------------------------------|
| `--preset`        | 无                        | 架构模板名（见 `presets`）          |
| `--scale-config`  | 无                        | `.cfg`（INI），作为配置基线        |
| `--dram`          | `configs/ddr4_2400.yaml`  | Ramulator YAML 配置                |
| `--height`        | 模板值 / 16               | 阵列行数                           |
| `--width`         | 模板值 / 16               | 阵列列数                           |
| `--dataflow`      | 模板值 / `ws`             | `ws`\|`os`\|`is`\|`ws-os`\|`as-os`\|`rs`\|`ws-is` |
| `--sram-kb`       | 模板值 / 256              | 片上缓冲（KiB）                     |
| `--elem-bytes`    | 模板值 / 4                | 元素字节数（2=fp16，4=fp32）        |
| `--bytes-per-cycle` | 模板值 / 64             | 总线带宽（B/DRAM 周期）             |
| `--no-double-buffer` | 关闭                   | 关闭预取与计算重叠                  |
| `--json`          | 关闭                      | 以 JSON 输出统计                    |

显式参数**覆盖**模板中的对应字段，其余字段沿用模板。

`gemm` 的 `--m` 就是 decode 的 token 数：模板可以带一个默认 token 数
（`llm-mtp-decode` 为 4），此时 `--m` 可省略，显式给出则以 `--m` 为准。

## 示例

```bash
# 基础 GEMM
systolic-scale gemm --m 1024 --n 1024 --k 1024

# LLM decode（ws-os）
systolic-scale gemm --preset llm-decode --m 1 --n 4096 --k 4096

# MTP decode：token 数默认为 4，可用 --m 覆盖
systolic-scale gemm --preset llm-mtp-decode --n 4096 --k 4096
systolic-scale gemm --preset llm-mtp-decode --m 8 --n 4096 --k 4096

# 覆盖模板参数：32x8 阵列、512KiB、混合数据流
systolic-scale gemm --preset scale-ws \
    --height 32 --width 8 --sram-kb 512 --dataflow ws-os \
    --m 512 --n 512 --k 512

# 卷积：56x56x64，3x3 卷积核，64 个输出通道
systolic-scale conv --h 56 --w 56 --c 64 --k 64 --r 3 --s 3

# 使用 .cfg 配置（INI）
systolic-scale gemm --scale-config configs/scale_example.cfg --m 1 --n 1024 --k 1024

# JSON 结果（便于脚本处理）
systolic-scale gemm --preset llm-decode --m 1 --n 1024 --k 1024 --json
```

## topology：多层工作负载

`topology` 子命令读取一份 CSV，每行一层 GEMM，共享同一套架构参数：

```csv
layer,m,n,k
fc1,512,512,512
fc2,512,512,512
projection,1,1024,1024
```

- 表头可省略；空行与 `#` 注释被忽略；
- 维度列必须是正整数，可选第 5 列 `N:M` 稀疏度（当前仅解析，不改变计算量）。

```bash
systolic-scale topology --preset llm-decode --file configs/topology_example.csv
```

输出每层的周期/时间/GOPS，以及总周期、总 MAC、DRAM 流量与整体利用率。

```d2
rows: topology.csv {
  grid-rows: 1
  grid-columns: 3
  grid-gap: 18

  fc1: "fc1\n512×512×512"
  fc2: "fc2\n512×512×512"
  proj: "projection\n1×1024×1024"
}
```

经过 `topology` 子命令后，每层使用同一份架构参数独立仿真，再把计数相加：

```d2
direction: right

topo: 拓扑层 {
  l1: fc1
  l2: fc2
  l3: projection
}

runs: 逐层仿真 {
  r1: 仿真 1
  r2: 仿真 2
  r3: 仿真 3
}

agg: 汇总 {
  style.fill: "#ccfbf1"
  style.stroke: "#0d9488"
  style.font-color: "#134e4a"
  t: 总周期 / 总 MAC / 总流量
}

topo.l1 -> runs.r1
topo.l2 -> runs.r2
topo.l3 -> runs.r3
runs.r1 -> agg
runs.r2 -> agg
runs.r3 -> agg
```

## .cfg 配置兼容

`--scale-config` 直接读取 `.cfg`，识别以下键（其余键忽略）：

| 段 | 键 | 作用 |
|----|----|------|
| `[general]` | `run_name` | 运行名（仅展示） |
| `[architecture_presets]` | `ArrayHeight` / `ArrayWidth` | 阵列尺寸 |
| `[architecture_presets]` | `ifmapsramszkB` / `filtersramszkB` | 求和后作为单一 SRAM 容量 |
| `[architecture_presets]` | `Dataflow` | `ws` / `os` / `is` / `ws-os` |
| `[architecture_presets]` | `Bandwidth` | `InterfaceBandwidth = USER` 时的带宽 |
| `[run_presets]` | `UseRamulatorTrace` | 本工具始终使用 Ramulator，仅记录 |

`--scale-config` 与 `--preset` 互斥；显式参数仍然优先。

## JSON 字段

```
m, n, k                 问题规模
array_height/width      阵列尺寸
dataflow                数据流
folds                   fold 数（阵列尺寸的输出块）
macs, ops               MAC / 运算数
compute_cycles          计算周期（demand 矩阵行数 − 1，SCALE-Sim 口径）
stall_cycles            访存停顿周期
total_cycles            总周期
total_time_ns           总时间（由 tCK 换算）
dram_read_bytes/requests
dram_write_bytes/requests
sram_ifmap_reads        ifmap SRAM 读次数
sram_filter_reads       filter SRAM 读次数
sram_ofmap_writes       ofmap SRAM 写次数
sram_hits, sram_misses  SRAM 行命中 / 缺失
mapping_efficiency      映射效率（逐 fold 平均）
compute_utilization     计算利用率（逐 fold 平均）
overall_utilization     整体利用率 MACs/(总周期·PE 数)
bandwidth_utilization   带宽利用率
achieved_gops           等效吞吐（GOPS）
```

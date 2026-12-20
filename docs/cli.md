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
| `--dram`          | `configs/ddr4_2400.yaml`  | Ramulator YAML 配置                |
| `--height`        | 模板值 / 16               | 阵列行数                           |
| `--width`         | 模板值 / 16               | 阵列列数                           |
| `--dataflow`      | 模板值 / `ws`             | `ws` \| `os` \| `is` \| `ws-os`    |
| `--sram-kb`       | 模板值 / 256              | 片上缓冲（KiB）                     |
| `--elem-bytes`    | 模板值 / 4                | 元素字节数（2=fp16，4=fp32）        |
| `--bytes-per-cycle` | 模板值 / 64             | 总线带宽（B/DRAM 周期）             |
| `--no-double-buffer` | 关闭                   | 关闭预取与计算重叠                  |
| `--json`          | 关闭                      | 以 JSON 输出统计                    |

显式参数**覆盖**模板中的对应字段，其余字段沿用模板。

## 示例

```bash
# 基础 GEMM
systolic-scale gemm --m 1024 --n 1024 --k 1024

# LLM decode（ws-os）
systolic-scale gemm --preset llm-decode --m 1 --n 4096 --k 4096

# 覆盖模板参数：32x8 阵列、512KiB、混合数据流
systolic-scale gemm --preset scale-ws \
    --height 32 --width 8 --sram-kb 512 --dataflow ws-os \
    --m 512 --n 512 --k 512

# 卷积：56x56x64，3x3 卷积核，64 个输出通道
systolic-scale conv --h 56 --w 56 --c 64 --k 64 --r 3 --s 3

# JSON 结果（便于脚本处理）
systolic-scale gemm --preset llm-decode --m 1 --n 1024 --k 1024 --json
```

## JSON 字段

```
m, n, k                 问题规模
array_height/width      阵列尺寸
dataflow                数据流
tiles                   tile 总数
macs, ops               MAC / 运算数
compute_cycles          计算周期
stall_cycles            访存停顿周期
total_cycles            总周期
total_time_ns           总时间（由 tCK 换算）
dram_read_bytes/requests
dram_write_bytes/requests
sram_hits, sram_misses
compute_utilization     计算利用率
bandwidth_utilization   带宽利用率
achieved_gops           等效吞吐（GOPS）
```

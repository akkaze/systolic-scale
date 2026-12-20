# 设计

## 源码结构

模块边界按 `compute/`、`memory/` 划分，每种数据流、每个存储部件
各自独立成文件：

```text
src/
  lib.rs            一次仿真入口 simulate() / 公共类型导出
  main.rs           二进制薄壳 → cli::run()
  cli/
    mod.rs          子命令分发
    args.rs         clap 参数与配置解析（模板 / SCALE cfg / 覆盖）
    report.rs       文本与 JSON 输出
  config/
    mod.rs          ArrayConfig / MemoryConfig / SimConfig
    dataflow.rs     数据流枚举与解析
    presets.rs      参数化架构模板
    scale_ini.rs    .cfg（INI）兼容读取
  sim/
    mod.rs          对外导出 Simulator
    engine.rs       demand 逐行驱动与周期记账
    operands.rs     算子矩阵（ndarray，元素 id 即地址）
    schedule.rs     demand 矩阵骨架（ws / os / is）与 fold 统计
    compute/        每种数据流一个文件
      ws.rs / os.rs / is.rs / ws_os.rs / as_os.rs / rs.rs / ws_is.rs
    memory/         存储部件
      dram.rs           Ramulator 交互式驱动
      scratchpad.rs     片上缓冲（64 B 行粒度的 LRU）
      read_buffer.rs    读请求计数
      write_buffer.rs   写请求计数
  stats/mod.rs      统计与派生指标
  workload/
    gemm.rs / conv.rs 工作负载描述
```

## 周期记账

阵列侧按 SCALE-Sim 的 demand 矩阵记账：算子先折叠成 fold、再做 skew，
`-1` 表示该拍该端口空闲（bubble），**每一行 demand 恰好一拍**。

```d2
direction: down

fold: 单个 fold {
  style.fill: "#eef2f7"
  style.stroke: "#2dd4bf"
  style.font-color: "#1e293b"

  operands: 取 fold 内的算子块
  pipe: 插入流水填充 / 排空 bubble
  skew: 按列错开（skew）
  operands -> pipe -> skew
}

mem: 内存侧 (每个周期) {
  style.fill: "#f1f5f9"
  style.stroke: "#f472b6"
  style.font-color: "#9d174d"

  miss: 行内未命中 → issue
  tick: tick() 推进 1 周期
  done: take_completions()
  miss -> tick -> done
}
```

每个 fold 的三张矩阵行数相同：

```
cycles_this_fold = rows + cols - 1        // 参与 mapping efficiency / compute util
compute_cycles   = demand_rows - 1        // SCALE-Sim 口径（最后一行下标）
```

- 每行只需把未命中的元素行注入 Ramulator；命中不产生 DRAM 流量。
- 请求异步注入，`tick()` 与 demand 行一一对应；队列满导致的拒绝、以及末尾
  排空时间计入 `stall_cycles`。
- `--no-double-buffer` 时每行结束即 `wait` 该行请求，把延迟显式暴露成 stall。

## 片上缓冲

片上缓冲按**字节容量**做 LRU，粒度是 DRAM 事务大小（示例 DDR4 为 64 B）：

- 未被数据流固定的算子行按 LRU 装填、淘汰；命中不产生 DRAM 请求。
- 被固定的算子（见数据流表）只从 DRAM 取一次，且不占缓冲容量。
- 部分和默认经过缓冲（`is`/`os` 等），`as-os` 则留在阵列内，最后统一写回。

## 请求与地址

一次 demand 行里所有未命中的行合并成一次 `issue`，按 Ramulator 的事务大小
（示例 DDR4 为 64 B）拆成若干请求，地址从单调递增的 arena 分配，
保证请求之间不重叠。

```d2
shape: sequence_diagram

engine: 仿真引擎
array: 脉动阵列
dram: 内存系统

engine -> dram: issue(miss_lines × line_bytes, tag)
dram -> dram: send(req) / tick()
engine -> array: 下一行 demand（1 周期）
dram -> engine: take_completions()
engine -> engine: 队列拒绝 → stall_cycles++
engine -> dram: flush() 等待全部完成
```

```d2
direction: right

miss: 行内未命中 {
  shape: oval
  style.fill: "#fef3c7"
  style.stroke: "#f59e0b"
  style.font-color: "#92400e"
}
split: 按 tx_bytes 拆分
queue: send() 入队
full: 队列满?
tick: tick()
wait: 等待完成
stall: stall_cycles++

miss -> split -> queue -> full
full -> tick: 是
tick -> queue: 重试
full -> wait: 否
wait -> stall: 未完成
```

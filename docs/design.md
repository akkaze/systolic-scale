# 设计

## 源码结构

模块边界与 SCALE-Sim 的 `compute/`、`memory/` 布局对应，每种数据流、每个存储部件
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
    scale_ini.rs    SCALE-Sim .cfg 兼容读取
  sim/
    mod.rs          对外导出 Simulator
    engine.rs       tile 调度与周期记账
    tile.rs         tile 几何与标签
    compute/        每种数据流一个文件（同 SCALE-Sim compute/）
      ws.rs / os.rs / is.rs / ws_os.rs / as_os.rs
    memory/         存储部件（同 SCALE-Sim memory/）
      dram.rs           Ramulator 交互式驱动
      scratchpad.rs     片上双缓冲暂存（LRU）
      read_buffer.rs    读请求计数
      write_buffer.rs   写请求计数
  stats/mod.rs      统计与派生指标
  workload/
    gemm.rs / conv.rs 工作负载描述
```

## 周期记账

每个输出 tile 的计算时间是解析的（SCALE-Sim 风格），内存时间由 Ramulator 给出。

```d2
direction: down

tile: 单个输出 tile {
  style.fill: "#0f172a"
  style.stroke: "#2dd4bf"
  style.font-color: "#e2e8f0"

  prologue: 流水填充 {
    style.fill: "#1e293b"
    style.stroke: "#38bdf8"
    style.font-color: "#e2e8f0"
    note: (m_len-1) + (n_len-1)
  }
  steady: K 方向稳态 {
    style.fill: "#134e4a"
    style.stroke: "#2dd4bf"
    style.font-color: "#ccfbf1"
    note: k_len 周期
  }
  prologue -> steady: 进入稳态
}

mem: 内存侧 (每个周期) {
  style.fill: "#111827"
  style.stroke: "#f472b6"
  style.font-color: "#fce7f3"

  send: send(req) → 队列
  tick: tick() 推进 1 周期
  done: take_completions()
  send -> tick -> done
}
```

每个 tile：

```
compute_cycles = k_len + (m_len - 1) + (n_len - 1)
```

- 若开启 `double_buffer`，下一个 tile 的请求在当前 tile 计算期间注入，计算与访存重叠。
- 计算结束后仍有未完成请求时，持续 `tick()` 直到完成，这些周期计入 `stall_cycles`。
- 队列满导致 `send` 被拒绝时，也会 `tick()` 并计入 stall。

## 片上缓冲

片上缓冲按**字节容量**做 LRU，键为算子 tile：

- `ws`：权重（B）tile 在 `m` 内循环中复用。
- `is`：激活（A）tile 在 `n` 内循环中复用。
- `os`：累加器占用容量，A/B 流式读取。
- `ws-os`：权重 tile 固定在 PE 中（不占缓冲字节），A 流式读取。

## 请求与地址

每个未命中 tile 调用一次 `issue`，按 Ramulator 的事务大小（示例 DDR4 为 64 B）
拆成若干请求，地址按 tile 顺序分配，保证不同 tile 不重叠。

```d2
shape: sequence_diagram

engine: 仿真引擎
array: 脉动阵列
dram: Ramulator (InteractiveMemory)

engine -> dram: issue(tile_bytes, tag)
dram -> dram: send(req) / tick()
engine -> array: compute(k_len + fill)
array -> engine: 计算结束
dram -> engine: take_completions()
engine -> engine: 仍有未完成 → stall_cycles++
engine -> dram: wait(tag) 直到全部完成
```

```d2
direction: right

miss: tile 未命中 {
  shape: oval
  style.fill: "#1e293b"
  style.stroke: "#fbbf24"
  style.font-color: "#fbbf24"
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

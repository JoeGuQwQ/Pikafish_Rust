# NNUE 架构说明（K6H4 + FullThreats）

当前引擎对齐官方 Pikafish master 的 NNUE 格式，默认权重 `pikafish.nnue` 为
K6H4 + FullThreats（2026）网络。

## 文件与模块

```text
src/eval/nnue/
  mod.rs       网络前端：定位文件、Zstd 解压、ARCHITECTURE_LOADERS 识别装加载器、
               Network 统一门面与后端测速选择
  zstd.rs      纯 Rust Zstd 解码器
  features.rs  输入特征：PSQ 偏移（689）、王桶/镜像表、K6H4 分块与 mid-mirror 编码、
               FullThreats（2026 哈希 0x2c41eaea）偏移与索引
  k6h4.rs      K6H4 网络：解析、AccState/AccCache、增量推导、Finny 刷新、
               融合特征变换与稀疏 fc0/fc1/fc2 内核（含 skip 输出）
  simd.rs      SIMD 通用内核与运行时后端分发（标量 / SSE4.1 / AVX2 / BMI2 /
               AVX-VNNI / AVX-512 / VNNI512 / AVX-512 ICL / ARM NEON / NEON dot）
```

## 网络格式要点

- 头部：`Version = 0x6A448AFA`、`Network hash = 0xCACA41C8`、描述串、
  `LayerStackTableHash = 0x5A7AB1E5`、`RawLayerStacks = 32`、`storedLayerStacks`、
  `[u16; 32]` 回退表（当前权重为恒等映射）。
- 特征变换（权重未压缩、无 LEB128）：
  - `biases: [i16; 1024]`
  - `FullThreats` 权重：`45547 * 1024` 个 `i8`
  - `K6H4` PSQ 权重：`4 * 6 * 689 * 1024` 个 `i8`
- 每层栈：`ARCH_HASH (0x63337116)`、`fc0`（32 个 `i32` bias + `32*1024` i8 权重）、
  `fc1`（32 个 `i32` bias + `32*64` i8 权重）、`fc2`（1 个 `i32` bias + `128` i8 权重）。
- 前向：`1024 → fc0(32) → [sqr_clipped_relu, clipped_relu] → fc1(64→32)
  → [sqr, clip] → fc2(128→1)`，并加上 `fc0_out[30] - fc0_out[31]` 的 skip，
  输出缩放 `(fwd * 600) / (128 * 64 * 2)`（`OutputScale = 1`）。
- 层栈桶（按行棋方统计）：`us_rook*8 + (us_kc == opp_kc)*4
  + min((us_kc + opp_kc) / 2, 3)` 及双方车数不等时的 24..31 桶；
  `us_kc = 马 + 炮`。
- 输入特征：K6H4 为 `attack_bucket * 6 * 689 + psq_offset + 689 * king_bucket`，
  `attack_bucket = 2 * 有车 + (有马或炮)`；`FullThreats` 按 45547 个合法
  `(attacker, from, to, attacked)` 排列并带半排除规则。mid-mirror 编码与官方
  `K6H4::requires_mid_mirror` 一致。

## 累加器与搜索接口

- 双视角 `AccState { acc: [[i16; 1024]; 2], attack_bucket: [u8; 2], bucket: [usize; 2],
  mirror: [bool; 2] }`，无 PSQT 累加器。
- `Dirties`（`Position::do_move` 产生）：`DirtyPiece`（含 `requires_refresh[2]`）
  与最多 96 条 `DirtyThreat` 记录；`Searcher::ensure_acc` 按官方
  `find_last_usable_accumulator` 语义惰性正向/反向推导，必要时触发 Finny 刷新缓存。
- `Network` 门面提供 `derive_full` / `derive_full_cached` / `derive_incremental` /
  `derive_perspective_into` / `derive_perspective_backward_into` /
  `refresh_perspective_cached` / `evaluate_state`。

## 测试

- `tests/acc_consistency.rs`：随机对局上增量（正向/反向）与全量刷新逐值一致。
- `tests/backend_eval.rs`：所有可用 SIMD 后端与标量后端的评估结果一致。
- `cargo test --release --test micro_bench -- --ignored --nocapture`：
  各后端评估/累加器/TT 延迟微基准。

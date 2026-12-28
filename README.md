# Pikafish-Rust

纯 Rust 实现的中国象棋引擎，兼容 Pikafish 的 UCI 协议与外部 NNUE 权重 `pikafish.nnue`。零第三方运行时依赖（仅 `std`），stable Rust，可在 Windows / Linux / macOS / Android 上运行；x86_64 与 ARM64 均内置多套 SIMD 内核（x86_64：x86-64 基线 / SSE4.1+POPCNT / AVX2 / BMI2 / AVX-VNNI / AVX-512BW / AVX-512 VNNI / AVX-512 ICL；ARM64：NEON / NEON dotprod），启动时自动微基准测速选择最快后端（并输出 `info string SIMD backend: ...`）。

## 特性

- **棋规与走法**：90 格位棋盘（`u128` 位图）、预计算攻击表、增量 Zobrist、合法着法生成与 make/unmake；完整处理九宫、河界、马腿、象眼、炮架、将帅照面、应将、困毙/将死，以及重复局面、长将/长捉、60 回合与子力不足和棋判定。
- **NNUE**：支持现有 `pikafish.nnue`（HalfKAv2_hm + FullThreats，16 层栈，LEB128 权重段，`OutputScale=16`）的严格结构校验、自实现 Zstd 解压、DirtyThreats 增量累加器 + Finny 刷新缓存 + 按视角惰性推导、特征变换与稀疏 fc0/fc1/fc2 融合内核（x86_64 的 SSE4.1/AVX2/AVX-VNNI/AVX-512BW/AVX-512 VNNI/AVX-512 ICL 与 ARM64 的 NEON/NEON dotprod 变体，运行时测速选择最快，全部与标量逐位一致）。
- **搜索**：迭代加深 PVS、渴望窗口、置换表（分片互斥、代际老化、`Hash` 可调、`hashfull`）、静态搜索、将军延伸、空着裁剪、后期着法缩减、置换表/杀手/历史/反击着法排序、MultiPV、单线程或 Lazy SMP 多线程（`Threads`）。规则判定先于置换表截断；固定深度/节点单线程结果确定。
- **UCI 接口**：兼容基线命令与选项默认值，新增 `EvalFile` 以加载同架构的新权重；权重重载是事务性的（搜索中拒绝、失败保留原网络）；无有效权重时仍完成握手并明确拒绝搜索（`bestmove 0000`）；畸形输入只返回 `info string` 错误，不 panic。
- **架构扩展**：`src/eval/nnue/` 下按架构适配层组织，`ARCHITECTURE_LOADERS` 注册入口按文件内容自动识别网络；`docs/NNUE_ARCHITECTURE.md` 给出当前扩展接口与新架构（含官方 K6H4/2026 格式）接入的最小改动清单与测试要求。

## 构建

需要 stable Rust（`cargo`）。仓库根目录已包含默认权重 `pikafish.nnue`。

```sh
cargo build --release
# 产物：target/release/pikafish-rust（Windows 为 pikafish-rust.exe）
```

零第三方 crate：`Cargo.toml` 不含 `[dependencies]`。核心（规则、搜索、NNUE 推理）为安全代码，`unsafe` 仅限 `src/eval/nnue/simd.rs` 与 `src/eval/nnue/legacy.rs` 中的 x86_64/ARM64 SIMD 内核（运行时检测/测速与标量回退）。

运行时 CPU 调度档位与官方 universal 版本的非 Linux 映射保持一致（仅保留以下 8 项，不再保留旧的 `p4p`/`mrm` → `x86-64` 基线验证映射）：

| 代表 CPU | 选中架构 |
| --- | --- |
| snb / ivb | `x86-64-sse41-popcnt` |
| hsw / skl | `x86-64-bmi2` |
| skx | `x86-64-avx512` |
| clx | `x86-64-vnni512` |
| icl | `x86-64-avx512icl` |
| adl | `x86-64-avxvnni` |

（AMD Excavator / Zen / Zen+ / Zen2 因 BMI2 微码较慢，按官方逻辑退回 `x86-64-avx2`；更老的 CPU 仍保留 `x86-64` 标量基线回退。ARM64 支持 `armv8`（NEON）与 `armv8-dotprod`（额外启用 NEON dotprod 指令）。）

## 运行

```sh
./pikafish-rust                     # 交互式 UCI 会话
./pikafish-rust "position startpos" "go depth 10"  # 一次性命令（同基线）
```

常用 UCI 片段：

```text
uci
isready
position startpos moves h2e2 h9g7
go depth 12
```

权重查找顺序：当前工作目录 → 可执行文件目录；默认文件名 `pikafish.nnue`。可用 `setoption name EvalFile value <路径>` 切换到同架构的其它权重文件（绝对路径，或相对调用时工作目录）。

### UCI 选项（与官方 Pikafish 2026-09-25 选项集一致，另保留 UCI_ShowWDL）

| 选项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| Debug Log File | string | 空 | 将收到的 UCI 命令追加写入日志文件 |
| NumaPolicy | string | auto | 兼容选项（本实现不绑定 NUMA 节点） |
| Threads | spin | 1（1..max(1024, 4×CPU)） | 主线程 + Lazy SMP 辅助线程，共享无锁置换表；`info` 的 `nodes`/`nps` 为所有线程之和 |
| Hash | spin | 16（1..33554432） | 置换表大小（MiB） |
| Clear Hash | button | - | 清空置换表 |
| Ponder | check | false | 为 `go ponder` 预留加时 |
| MultiPV | spin | 1（1..128） | 输出前 N 条 PV |
| Move Overhead | spin | 30（0..5000） | 时间管理预留开销（ms） |
| nodestime | spin | 0（0..10000） | 以节点近似时间（每毫秒节点数） |
| Skill Level | spin | 20（0..20） | 降低棋力：限制深度并在接近最优的着法中随机选择 |
| Mate Threat Depth | spin | 10（0..10） | 兼容选项（预留给将杀威胁相关的搜索调节） |
| Repetition Rule | combo | AsianRule | AsianRule/ChineseRule/SkyRule/ComputerRule/YitianRule/AllowChase/NoJudgement；AllowChase 仅判长将、NoJudgement 关闭规则裁决 |
| Draw Rule | combo | None | None/DrawAsBlackWin/DrawAsRedWin/DrawRepAsBlackWin/DrawRepAsRedWin |
| Sixty Move Rule | check | true | 启用 60 回合（Rule60）和棋判定 |
| Rule60MaxPly | spin | 120（1..150） | Rule60 判和阈值 |
| UCI_LimitStrength | check | false | 用 UCI_Elo 映射到 Skill Level |
| UCI_Elo | spin | 1280（1280..3133） | 限制棋力的目标等级分 |
| ScoreType | combo | Elo | `score cp` 的换算方式：Elo（胜率模型）/ PawnValueNormalized / Raw |
| LU_Output | check | true | 兼容选项（搜索更新信息输出控制） |
| UCI_ShowWDL | check | true | 在 `info` 中附加 `wdl`（基线选项，官方默认始终输出 wdl） |
| EvalFile | string | pikafish.nnue | 加载指定权重文件 |

说明：`Repetition Rule` 中 AsianRule（默认）、ChineseRule、SkyRule、ComputerRule、YitianRule 共用当前的长将/长捉检测实现；`Mate Threat Depth` 与 `LU_Output` 接受官方取值但本实现的搜索行为为近似兼容（不改变默认强度）。

### 命令

`uci`、`setoption`、`go`（`searchmoves`、`wtime/btime/winc/binc/movestogo`、`depth`、`nodes`、`movetime`、`mate`、`perft`、`infinite`、`ponder`）、`position`（`startpos`/`fen` + `moves`）、`ucinewgame`、`isready`、`stop`、`ponderhit`、`quit`、`flip`、`bench`（`speedtest` 别名）、`d`、`eval`、`compiler`、`export_net`、`help`/`license`。`bestmove` 在 PV 有后续着法时附带 `ponder` 着法。

## 测试

```sh
cargo test --release
```

- 单元测试：攻击表、走法生成与 perft（起始局面 44 / 1920 / 79666 / 3290240）、FEN 往返、将帅照面、重复/60 回合/子力不足、Zobrist、置换表、NNUE 特征偏移（PSQ 689、威胁 45547）、LEB128、Zstd 自测、SIMD 与标量一致性。
- 集成测试（`tests/uci.rs`）：启动真实二进制验证握手与选项、perft、搜索结果合法性/PV、固定深度确定性、EvalFile 事务性、畸形输入容错、无权重降级、MultiPV/Threads。
- 后端一致性测试（`tests/backend_eval.rs`）：在真实 `pikafish.nnue` 上遍历当前硬件支持的所有 SIMD 后端，验证其 `evaluate_state_parts` 与标量后端逐值一致。
- 可选真实权重测试（需要解压后的权重 `pikafish.raw.nnue`，默认在系统临时目录或 `PIKAFISH_RAW` 指定）：
  ```sh
  cargo test --release -- --ignored
  ```
  覆盖真实网络解析、随机对局中增量累加器与完整刷新逐节点一致、评估对称性等。

## 发布包

GitHub Releases 由 `.github/workflows/release.yml` 在推送 `v*` 标签后自动构建并发布。Windows/Linux/Android 由各自的 runner 原生构建，macOS 通用二进制由 Linux runner 通过 `cargo-zigbuild`（zig + macOS SDK 容器镜像）交叉编译并合并为 x86_64 + arm64 Mach-O universal 二进制（不依赖受容量限制的 GitHub macOS runner）。资产为单个压缩包（`.zip` 与 `.tar.gz`），解压后目录包含：

```text
pikafish-rust-<version>/
  pikafish.nnue            # 默认权重
  LICENSE / Copying.txt    # GPLv3
  README.md
  windows-x86_64/pikafish-rust.exe
  linux-x86_64/pikafish-rust
  linux-aarch64/pikafish-rust
  macos-universal/pikafish-rust     # x86_64 + arm64 通用二进制
  android-aarch64/pikafish-rust     # arm64-v8a
  android-x86_64/pikafish-rust
```

## 文档

- [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md)：相对参考仓库的改进说明、采纳/未采纳项与基准数据。
- [docs/NNUE_ARCHITECTURE.md](docs/NNUE_ARCHITECTURE.md)：NNUE 架构接入指南。

## 许可

GNU General Public License v3.0（见 `LICENSE` / `Copying.txt`）。本项目是对 Gumingjie0312/Pikafish_Rust / Pikafish（基于 Stockfish 的象棋引擎）的纯 Rust 重写。

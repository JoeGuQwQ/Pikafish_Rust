# 改进说明（相对参考实现的审计与处置）

基线：`Gumingjie0312/Pikafish_Rust`（C++，提交 `73ce27e7`，其 NNUE 已升级到 K6H4/32 层栈）。  
默认权重：本地 `pikafish.nnue`（旧格式 HalfKAv2_hm + FullThreats，16 层栈，LEB128 权重段）。  
实现：本仓库纯 Rust 引擎（`std` only，stable）。

## 1. 架构与工程

| 项目 | 原问题 | 处置 | 验证 |
| --- | --- | --- | --- |
| 全局可变状态 | C++ 版依赖全局 `ThreadPool`/全局选项/共享内存 | 改为 `UciEngine` 会话对象 + `Arc<TranspositionTable>` + 搜索线程作用域明确的所有权；无全局可变状态 | `cargo test`（Rust 编译期保证） |
| 内存安全 | C++ 中存在大量裸指针/未检查转换 | 规则/搜索/NNUE 核心全部安全 Rust；`unsafe` 仅限 `src/eval/nnue/simd.rs` 的 AVX2 内核 | `grep -rn unsafe src` 仅命中 simd.rs |
| 运行时依赖 | 需要 zstd 库/LZMA 等 | 自实现纯 Rust Zstd 解码（`src/eval/nnue/zstd.rs`，支持 raw/RLE/压缩块、Huffman 四流、FSE、treeless、重复偏移） | 与 Python `zstandard` 解压结果逐字节对照（66,077,882 B 完全一致）；对等级 1/3/9/19 的合成样本逐字节一致 |
| 确定性 | C++ 版多线程/时间片引入非确定性 | 单线程固定深度/节点结果完全确定 | `tests/uci.rs::fixed_depth_is_deterministic` |
| 错误处理 | 基线遇到非法 FEN/着法直接 `terminate_on_critical_error` 退出；权重缺失直接退出 | 非法输入只输出 `info string ERROR: ...` 并保留上一有效状态；无权重时仍完成 UCI 握手、`go` 输出 `bestmove 0000` | `tests/uci.rs` 的 `eval_file_is_transactional_and_errors_are_reported`、`missing_network_still_handshakes_and_refuses_search` |

## 2. 棋规与走法生成

| 项目 | 原问题 | 处置 | 验证 |
| --- | --- | --- | --- |
| 初始局面 perft | — | 新实现 44 / 1920 / 79666 / 3290240 | 单元测试与 `go perft 4` |
| 马腿方向（`knight_to_attacks` / `between_bb`） | 参考实现区分 `KNIGHT`（从马出发）与 `KNIGHT_TO`（到目标格，马腿在攻方一侧）；若混用会在“马将军时的垫马腿”与“发现马将”上出错 | 实现独立的 `knight_to_attacks`（马腿邻接攻方马）与 `between_bb` 马腿方向（邻接作为第二参数的马）；修复了 benchmark 中“移开马腿导致将帅被将”的漏判 | 新增 `attacks::knight_to_attacks_respects_knight_leg` 与 `position::knight_leg_discovered_check_is_illegal` 回归测试；bench 12 局面原崩溃已修复 |
| FEN 校验 | — | 与参考一致：棋子上限、九宫/兵种合法格、将帅照面、非行棋方不得被将；“白王右侧”兼容 | `position::flying_general_is_illegal` |
| 重复/长将/长捉/60 回合/子力不足 | 参考实现逻辑复杂 | 按参考语义实现 `rule_judge`（含重复窗口、长将/长捉检测、60 回合、子力不足的分级判定） | `position::repetition_rule_judged`、`rule60_and_insufficient_material_draw` |
| 合法着法校验 | — | 快速路径（无将/无牵制）与慢速路径（将军/牵制）双路径，含炮架“空心炮”发现将规则 | `tests/uci.rs` 中 `check_detection_and_evasions` 与 perft |

## 3. NNUE

| 项目 | 原问题 | 处置 | 验证 |
| --- | --- | --- | --- |
| 权重格式 | 旧格式：LEB128 压缩的 FT 偏置/PSQT、置换布局、16 层栈、`OutputScale=16` | 严格解析：版本 `0x6A448AFA`、网络哈希 `0x40C70FA6`、描述、FT 哈希 `0x23F47EB0`、每个 LEB128 段的字节数精确校验、16 个层栈哈希 `0x63337116` 与结构校验、尾部不得有剩余字节 | 真实 `pikafish.nnue` 加载通过；`NETWORK_HASH` 等常量由哈希链在编译期推导并断言 |
| 数值一致性 | C++ 实现依赖 SIMD 打包置换 | 保持文件原始布局（等价于参考的标量构建），用独立编写的 Python 参考实现（`/` numpy）逐项比对：150 个随机走法局面（含 mid-mirror 与多个层栈桶）`raw/psqt/positional/bucket` **150/150 完全一致** | 见上文脚本；`eval` 命令可复现 |
| 增量累加器 | 参考使用 DirtyThreats 增量；复杂度高 | 采用“父子局面活跃特征表差分”方案：PSQ/威胁特征列表（固定容量数组，无堆分配）逐项差分后对累加器/PSQT 做加减行；若视角桶或镜像变化则回退该视角完整刷新；保留完整刷新路径 | `legacy::incremental_matches_full_on_random_play` 在 120 步随机对局中逐节点与完整刷新结果相等 |
| SIMD | — | AVX2 内核（行加/减、特征变换、u8×i8 点积）运行时检测启用，标量回退；结果与标量逐位一致 | `simd::*_matches_scalar` 随机数据测试；真实网络 150 局面在 AVX2 下仍与 Python 150/150 一致 |
| 权重切换 | 基线只有启动加载 | 新增 `EvalFile` UCI 选项（兼容扩展）：相对路径按调用时工作目录解析，查找顺序为工作目录→可执行文件目录；搜索中拒绝切换；加载失败保留原网络并报告错误 | `tests/uci.rs::eval_file_is_transactional_and_errors_are_reported` |
| 架构扩展 | 基线写死单一架构 | 拆分 `features`/`legacy`/`simd`/`zstd` 与注册入口 `ARCHITECTURE_LOADERS`；按文件内容自动识别架构；未知版本/哈希给出明确错误；接入步骤见 `docs/NNUE_ARCHITECTURE.md` | `load_raw` 注册路径测试；默认权重不受影响 |

### 未纳入的仓库改动及原因

- **K6H4 输入特征 / 32 层栈 / 无 LEB128 / 无 `OutputScale` / LayerStack 回退表**（master 的 `835fbc63`、`532c3ff2`、`ce9fb839`、`2d99ad97`、`b63a9de0` 等）：这些与默认 `pikafish.nnue` 的旧格式不兼容，且仓库未随附可直接验证的新版权重样本；按计划只保留扩展契约与注册机制，不替换默认路径。若取得 K6H4 权重要求，可按接入指南新增适配器。
- **NUMA 亲和性、共享内存线程池（`numa.h`/`shm.h`/`thread.cpp` 改动）**：属平台相关并发基础设施，本实现用 `std::thread` + 分片互斥的共享置换表保留 `Threads` 选项与 Lazy SMP 语义，不引入 NUMA/共享内存依赖。
- **`837...`/`13844497`（NNUE sparse input 64-bit 位掩码）等内部实现细节**：属于 C++ 实现细节，Rust 版对应逻辑不涉及该表示。
- **`speedtest`/`bench` 的完整基准脚本参数**：实现了 `bench`/`speedtest`（位置列表、TT/线程/限制参数、汇总输出），但内置局面列表为基线 `Defaults` 的前 12 个，不追求与基线节点数逐项相同。

### 已采纳的参考仓库修复/改进

- `47b7bd9b Fix SEE for discovered checks, cannon screens, and king captures` 的行棋规则意图：`see_ge` 处理了炮架、发现将、将帅照面与王吃子，仅将（将不能吃被保护的子）。
- `8f478556 Separate VALUE_INFINITE from decisive`：`is_win/is_loss/is_decisive` 分离，`VALUE_NONE/VALUE_INFINITE` 不被误判为胜负。
- `dc780294 Check movetime after every iteration` 与 `0f5b6ab6 Check the node limit from the start of each search`、`96f7e0af`（大节点限制溢出）：`iterate` 每轮开始与结束后检查时间；节点限制在节点入口立即检查，全程使用 64 位计数。
- `d4f72b0c Preserve consecutive spaces in UCI option values`：选项值按原始 token 以空格拼回（保留连续空格）。
- `6a618649 Compute extra bitboards lazily on demand`：`compute_extra_bitboards` 在每次走子/空着后重建（等价结果）；`Position::ensure_extra_bitboards` 保留按需入口。
- `60c1d7d0 Use the accumulator lane type in SIMDTiling`、`a40b5c40 Split rook and cannon attack tables into rank and file lookups`：Rust 版采用分 rank/file 查表的车/炮攻击实现（不依赖 PEXT）。
- `73ce27e7 Initialize iterValue directly` 等搜索状态初始化清理：Rust 版 `Searcher` 每次搜索初始化全部状态，无跨搜索残留。

## 4. 搜索与时间管理

- 迭代加深 PVS + 渴望窗口（失败高/低渐进放宽，窗口过大时回退全窗口）、MultiPV、PV 表收集。
- 置换表：16 分片互斥（无 `unsafe`）、双条目簇、同键优先、旧代/浅深度淘汰、PV 标记、`Hash` 可调、`hashfull`、`Clear Hash`、`ucinewgame`/新搜索代际老化；将杀分按 ply 与 60 回合折算（`value_to_tt`/`value_from_tt`）。
- 规则判定先于置换表截断（`rule_judge` 在 TT probe 之前）。
- 静态搜索：stand-pat、捕获 MVV-LVA/SEE 排序、delta pruning、被将时全应开着法、无着法按困毙/将死为负。
- 主搜索：将军延伸（沿路径累计上限 8 避免循环）、空着裁剪（带 R 递减与将杀分保护）、反向 Futility、深度相关 Futility、LMR（PV 少减 1）、杀手/反击/历史启发、失败着法历史惩罚、Mate distance pruning。
- 时间管理：移植基线的 `TimeManagement` 公式（`movetime`、`wtime/btime + inc`、`movestogo`、`Move Overhead`、`nodestime` 节点近似、Ponder 加时），支持 `depth`/`nodes`/`mate`/`infinite`/`ponder`/`searchmoves`。
- `Threads`：主线程 + Lazy SMP 辅助线程共享置换表与停止标志；`stop`/`ponderhit` 通过原子标志协作。

## 5. 基准数据（同机，Windows x86_64，release）

| 场景 | 结果 |
| --- | --- |
| 启动 + 加载 50.7MB 压缩网络（自实现 Zstd） | 约 0.7 s |
| 起始局面 `go depth 6` | 45,538 nodes，155 ms，约 294k NPS，bestmove `h2f2` |
| `bench 16 1 8`（12 个局面 depth 8） | 547,258 nodes，1,802 ms，约 304k NPS |
| 全量刷新评估（标量） | 约 116k NPS（同机 depth 4 起始局面） |
| AVX2 全量刷新 | 约 200k NPS |
| AVX2 + 增量累加器 | 约 290–330k NPS |

> 未设置性能或棋力门槛；以上仅供同机对照。未与官方 C++ 引擎做数值对照（本机无 C++ 工具链，官方 release 权重下载超时），NNUE 数值一致性通过与独立 Python 参考实现比对验证。

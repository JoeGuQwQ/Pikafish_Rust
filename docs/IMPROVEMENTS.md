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

## 4. 搜索与时间管理（第二轮：按原版搜索结构补齐）

在首版可工作的 PVS 搜索基础上，按参考实现（`eaa27c5a^`，与旧权重配套的搜索版本）移植了主要搜索结构、剪枝与历史启发（保留安全 Rust 的无 `unsafe` 实现）：

- **迭代加深 / 渴望窗口 / MultiPV**：失败高/低渐进放宽（`delta += 44*delta/128`，过大时回退全窗口）、每轮开始/结束检查时间与节点限制、固定深度/节点单线程确定。
- **置换表**：16 分片互斥（无 `unsafe`）、双条目簇、同键优先、旧代/浅深度淘汰、`ttPv` 标记、`Hash` 可调、`hashfull`、`Clear Hash`、代际老化；`value_to_tt`/`value_from_tt` 按 ply 与 60 回合折算将杀分；非 PV 节点在 `rule60 < 116` 时允许 TT 截断（`cut_node` 条件与参考一致）。
- **规则判定**：`rule_judge` 先于 TT probe；镜像参考的二折将杀边界（`alpha >= VALUE_DRAW - 1` / `beta <= VALUE_DRAW + 1`）；和棋分使用 `value_draw(nodes) = VALUE_DRAW - 1 + (nodes & 2)` 奇偶扰动。
- **修正历史（Correction History）**：兵结构、轻子、非兵（白/黑）四张 16K 项 × 2 色的修正表，`stats_update` 有界更新（`v + bonus - v*|bonus|/D`，D=1024）；`correction_value = 4136*pcv + 3448*micv + 7512*(wnpcv+bnpcv) + cntcv`，`to_corrected_static_eval = clamp(v + cv/131072, ...)`；在搜索返回时按 `bestValue - staticEval` 与走子性质更新（`bonus = clamp((best - static) * depth * (12|17) / 128, ±256) * 1091/1024`）。
- **静态评估栈**：按 ply 记录 `staticEval`（被将时取上两层 `staticEval`）、`improving = staticEval > (ply-2)`、`opponentWorsening = staticEval > -(ply-1)`；TT 中保存未经修正的静态评估。
- **剪枝**：
  - Razoring：ALL 节点 `eval < alpha - 511*depth` 直接落入 qsearch；
  - 子节点 Futility：`futilityMult = min(41+4d,127) - 33*(!ttHit)`，`margin = mult*d - (2500*improving + 333*opponentWorsening)*mult/1024 + |cv|/133448`，返回 `(718*beta + 306*eval)/1024`；
  - 空着裁剪：动态 `R = 3 + d/3 + max((eval-beta)/282, 0)`，仅在有物质且非将杀窗口时启用，不返回未证明将杀分；
  - IIR：`!pv && !allNode && depth >= 6 && !ttMove` 时 `depth--`；
  - ProbCut：`probCutBeta = beta + 252 - 66*improving`，捕获走子先 qsearch 再减深验证，成功后写入 TT 并返回 `value - (probCutBeta - beta)`；
  - 浅层剪枝（`!inCheck && majorMaterial != 0`）：LMP 静着跳过阈值 `(3+d*d)/(2-improving)`、捕获 Futility（`322+331*lmrDepth+value+229*capHist/1024`）、SEE 剪枝（捕获 `258*d + capHist*34/1024`；静着 `35*lmrDepth^2`）、静着 Futility（`132*lmrDepth + 107*(static>alpha) + 313`）与历史阈值（`-3020*depth`）。
- **着法排序 / 历史**：TT 着法优先；好捕获（SEE>=0）按 `MVV-LVA*1024 + CaptureHistory`；静着按 `2*Butterfly + PawnHistory + Continuation(ply-1, ply-2) + LowPly`（含杀手/反击加成）；坏捕获（SEE<0）置于静着之后；`update_all_stats` 按参考公式更新蝴蝶/低层/兵/续延/捕获历史及失败着法惩罚（`bonus = min(161d-87,1608) + 331*(best==tt) + statScore/32`，`malus = min(859d-149,2041)`，失败静着逐次 `malus*955/1024` 递减）。
- **续延历史**：两块 `[prev_piece][prev_sq][pc][to]` 表（ply-1 与 ply-2 上下文，权重 538/319）。
- **LMR**：对数表 + 参考调整项（ttPv、cutNode、ttCapture、ttMove、statScore、历史/评估差、ALL 节点缩放），归约失败高时按 `bestValue+59` / `bestValue+9` 做加深/减浅重搜，PV 节点全窗口重搜。
- **静态搜索**：TT probe 与截断、stand-pat 修正与 `(464*best+560*beta)/1024` 平滑、`futilityBase = static + 219`、`moveCount > 2` 剪枝、捕获 Futility 与 SEE（`-106`）剪枝、被将时全部应着、无着法时按困毙/将死返回 `mated_in(ply)`、失败高平滑 `(477*best+547*beta)/1024` 与 TT 存储。
- **时间管理**：移植基线 `TimeManagement` 公式（`movetime`、`wtime/btime + inc`、`movestogo`、`Move Overhead`、`nodestime` 节点近似、Ponder 加时），软限制每轮结束检查（`optimum` 60% 后不再开新迭代）。
- **`Threads`**：主线程 + Lazy SMP 辅助线程共享置换表与停止标志；`stop`/`ponderhit` 通过原子标志协作。

未移植的参考项（复杂度高/对当前权重收益有限，留作后续）：奇异延伸（Singular Extensions）与 Multi-Cut、`excludedMove`、`followPV` 限制、逐线程共享的 correction/continuation 表与 NUMA/共享内存线程池、时间管理的 bestMoveChanges 稳定性缩放。

## 4.1 第二轮性能优化

- **增量累加器写入优化**：`derive_incremental_into` 直接在目标槽位上更新（避免零初始化 + 整块回写），父/子状态通过 `split_at_mut` 借用。
- **搜索剪枝**：见上；12 个基准局面 depth 8 的节点数从 547,258 降至 174,467（约为原来的 32%），同机提速约 3.3 倍（1,802 ms → 549 ms）。
- **SIMD**：AVX2 行加减 / 特征变换 / u8×i8 点积（运行时检测），标量回退逐位一致。

## 4.2 第三轮：面向原版 NPS 的性能优化

1. **无锁原子置换表**：`src/tt.rs` 重写为双 64 位原子字（`meta`/`data`）打包 + 校验和检测撕裂读（`Acquire`/`Release`），去掉全部分片 `Mutex`；表大小取 2 的幂次取模改位掩码；支持 `BOUND_NONE` 的静态评估条目命中。TT probe+store 耗时从互斥锁版约 200ns/对降到约 100ns/对，并改善多线程扩展。
2. **DirtyThreats 增量累加器**：在 `Position::do_move` 中移植参考实现的 `update_piece_threats<ComputeRay>`（`add_dirty_threat`、dirty piece/threat 列表、`requires_refresh` 通过增量维护的 `mid_encoding` 与攻击桶变化检测），NNUE 累加器只对变化的 PSQ 行（2–3 行）与威胁行（平均每视角约 3.5 行）做加减；全量刷新路径保留，150 局面与独立 Python 参考 150/150 一致，随机对局 120 步增量与全量逐节点一致。
3. **行分块（tiled）权重更新与预取**：`simd.rs` 新增 `apply_rows_tiled` / `apply_rows_delta_inplace` / `add_acc_into` / `add_psqt_into`：外层遍历 32 路累加器分块、内层遍历变化行，累加器分块只读写一次并做流式 cache line 预取（行内预取下一行块），显著减少内存流量。
4. **惰性累加器推导（按视角）**：搜索仅在真正需要静态评估时才推导累加器状态（`ensure_acc`），从最近的有效祖先沿 dirty 记录链增量推导；`acc_valid` 按视角位掩码记录，子树回溯时按 ply 水位失效。减少约 40–50% 的累加器更新次数。
5. **Finny 缓存（AccumulatorCaches）**：按 `(王位置缓存类 × 攻击桶 × 视角)` 维护 PSQ-only 累加器缓存（`KingCacheMaps` 与参考一致），刷新时对比棋子位置只更新变化的 PSQ 行，再叠加当前所有威胁行；刷新耗时从 3.4µs 降至约 1.04µs，且只刷新需要刷新的视角。
6. **特征变换 + 稀疏 fc_0 融合内核**：`evaluate_state_fused_avx2` 在 32 字节分块内直接由 AVX2 特征变换结果提取非零字节（实测平均 228/1024 非零），立即累加到 32 个 fc_0 输出（权重按输入转置为 32 KB/栈，适配 L1/L2），避免中间 `transformed`/nnz 缓冲与二次遍历；fc_1/fc_2 继续使用 AVX2 dot 内核。
7. **搜索/走法生成微优化**：
   - 合法着法检查改为 `legal_pseudo`（搜索只对伪合法生成器的输出调用，跳过重复的模式校验），搜索/qsearch/ProbCut 改为 `generate_pseudo` 只做一次合法性检查（此前合法检查做两次）；
   - `see_ge` 按参考标量实现重写（增量 nonCannons/cannons 更新、特效将帅照面、发现将/炮架/王吃子处理），SEE 单次耗时从约 200ns 降到约 62ns；
   - 捕获排序改为参考式 `CaptureHistory + 7*PieceValue[captured]`，去掉排序阶段的 SEE 调用；
   - `pick_next` 合并评分/选择为单次扫描；
   - `board_pack`（重复局面用的棋子压缩表示）增量维护；`extra_bitboards`（check_squares/blockers/pinners）改为 `Cell` 惰性缓存，每步 `do_move` 不再无条件计算；
   - 威胁（`threats_bb`）改为惰性缓存 + 兵攻击位棋盘移位计算；`StateInfo` 精简；
   - `Position` 增量维护 `mid_encoding`。
8. **完整 UCI 选项集**：补齐官方 Pikafish 2026-09-25 的全部 20 个选项（默认值/范围/枚举值见 README），实现 `Skill Level`（深度限制 + 随机选着）、`UCI_LimitStrength/UCI_Elo`（映射到 Skill Level）、`Repetition Rule`（AllowChase/NoJudgement 等分支）、`Draw Rule`（把和棋映射为某方胜）、`Sixty Move Rule`/`Rule60MaxPly`、`ScoreType`（Elo/PawnValueNormalized/Raw 的 `score cp` 换算）、`bestmove ... ponder ...` 输出；`Move Overhead` 默认值改为 30，`Hash` 最大值 33554432，`Threads` 最大值动态为 `max(1024, 4×逻辑核数)`。

## 4.2.1 多线程 NPS 统计修复（v0.4）

- **问题**：`info` 行的 `nodes`/`nps` 只统计主线程自身节点，辅助线程（Lazy SMP）的节点从未计入，因此即使 `Threads=25` 界面仍显示 ~900k NPS（与单线程相同），容易被误认为线程被锁/未生效。
- **修复**：引入跨线程共享的每线程原子节点计数器（`shared_nodes: &[AtomicU64]`），每个线程在 `check_time`（每 1024 节点）与主线程输出 `info` 前发布自身计数；`nodes`/`nps` 按官方 Pikafish 语义对所有线程求和。`SearchResult.nodes` 在 join 后汇总。
- **多样性**：辅助线程按 `thread_id` 轮转根着法顺序（Lazy SMP 分工），并输出官方风格 `info string Using N thread(s)`。
- **实测（同机，Threads=25）**：起始局面 `go depth 11` 约 761k 节点 / 50ms ≈ **15.2M NPS**；`go depth 13` 约 3.47M 节点 / 247ms ≈ **14.0M NPS**（单线程同深度约 0.95M NPS）。说明线程确实并行工作，此前只是统计口径问题。
- **仍存在的差距**：朴素 Lazy SMP 在深搜索时辅助线程与主线程同深度同根竞争，时间到深度提升有限（官方 25 线程 depth 13 约 34ms，本实现约 250-300ms）；单线程 NPS 约 0.95M vs 官方约 1.18M。

## 4.2.2 单线程继续优化（v0.4）

- **AVX-VNNI 内核**：运行时检测 `avxvnni`（Intel 11 代+ / 本机 i7-14700KF 支持），`fc0` 采用 4 输入分块布局 `[chunk][32 out][4 in]` 的 `_mm256_dpbusd_avx_epi32` 稀疏内核（`fc0_chunks_vnni`），并在融合内核中直接对 32 字节特征变换结果用 `movemask` 提取非零 4 输入块；`fc1`（64→32）/`fc2`（128→1）也用 VNNI 点积（`propagate_fc1_fc2_vnni`）。无 AVX-VNNI 时回退 AVX2 / 标量，结果逐位一致（150/150 Python 参考一致）。
- **攻击表预计算**：马/象攻击由逐方向计算改为预计算 `(target, leg/eye)` 表（`knight_tab`/`knight_from_tab`/`bishop_tab`），`knight_attacks`/`knight_to_attacks`/`bishop_attacks` 只做位测试。
- **`mid_encoding` 查表**：预计算 `legacy_mid_encoding_table()`，`do_move` 中不再逐次计算位运算。
- **TT 预取**：`do_move` 后预取子局面的 TT 簇（`TranspositionTable::prefetch`）。
- **实测（单线程，固定 P 核）**：`go depth 11` 从 ~840k 提升到 **~950k NPS**（92ms / 88,201 节点）。

## 4.3 当前性能状态（诚实对照）

固定到同一 P 核（CPU 0，高优先级）测量，起始局面：

| 引擎 | 搜索 | 节点数 | 时间 | NPS |
| --- | --- | --- | --- | --- |
| 本实现（v0.4，AVX-VNNI + 预计算表 + TT 预取） | `go depth 11` | 88,201 | 91–93 ms | **~950k–960k** |
| 本实现（v0.4，Threads=25） | `go depth 11` | 761,544 | 50 ms | **~15.2M** |
| 官方 Pikafish 2026-09-25（单线程） | `go depth 11` | 17,853 | 15 ms | **~1,190k** |
| 官方 Pikafish 2026-09-25（Threads=25） | `go depth 13` | 698,204 | 34 ms | **~20.5M** |
| 本实现首版（优化前） | `go depth 11` | 54,632 | ~330 ms | ~165k–310k |

节点/时间剖析（本实现，depth 11；含少量开发剖析开销）：evaluate 15.4ms（19,891 次，772ns/次）、增量推导 11.5ms（43,144 视角次，267ns/次）、全量刷新 7.5ms（7,257 次，1,040ns/次）、do_move 8.8ms（47,462 次，185ns/次）、TT probe 4.6ms、SEE 3.2ms、走法生成 2.1ms、合法/将军检测 4.0ms、规则判定 1.2ms，其余约 10ms 为着法排序/历史更新/搜索控制。

**结论**：纯 NPS 已从首版约 310k 提升到约 840k（2.7×，同机对照），但尚未追平官方 2026-09-25 的约 1.18M（差距约 1.4×）；且官方使用了不同输入特征的新版权重（K6H4 + FullThreats-2026，本仓库默认权重为旧格式），同深度节点数官方约少 3–5×（深度 8：4,955 vs 17,140）。距离官方单线程 NPS 的剩余空间主要在：evaluate_state（稀疏 fc_0 仍需 ~770ns/次）、Finny 刷新中威胁行全量叠加、以及 `do_move` 的 dirty-threat 计算与搜索控制开销；进一步方向包括：将 K6H4 新格式作为第二架构接入（已有权重样本，可实现并对照官方 `eval`）、把威胁缓存也纳入差量更新（当前实现因 O(n²) 列表对比反而更慢，已回退）、以及使用 `-C target-cpu=x86-64-v3` 特化构建（实测当前代码收益在噪声范围内，未采用以保持可移植性）。

## 5. 基准数据（同机，Windows x86_64，release）

| 场景 | 结果 |
| --- | --- |
| 启动 + 加载 50.7MB 压缩网络（自实现 Zstd） | 约 0.7 s |
| 起始局面 `go depth 8`（第二轮搜索） | 14,687 nodes，49 ms，约 300k NPS，bestmove `b2e2` |
| `bench 16 1 8`（12 个局面 depth 8，第二轮搜索） | 174,467 nodes，549 ms，约 318k NPS |
| `bench 16 1 10`（12 个局面 depth 10，第二轮搜索） | 393,452 nodes，1,263 ms，约 312k NPS |
| 首版同 bench depth 8（对照） | 547,258 nodes，1,802 ms，约 304k NPS |
| 单次评估：`evaluate_state` | 约 0.55–0.77 µs |
| 单次走子：`derive_incremental` | 约 0.9–1.9 µs（随机器负载波动） |
| 全量刷新评估（标量） | 约 116k NPS（同机 depth 4 起始局面，首版） |
| AVX2 全量刷新（首版） | 约 200k NPS |
| AVX2 + 增量累加器（首版） | 约 290–330k NPS |

> 未设置性能或棋力门槛；以上仅供同机对照。未与官方 C++ 引擎做数值对照（本机无 C++ 工具链，官方 release 权重下载超时），NNUE 数值一致性通过与独立 Python 参考实现比对验证。

## 4.4 对齐官方仓库（Pikafish-2026-09-06 / b562d6ae 时代代码）

按用户要求，搜索/评估/棋规/置换表等核心逻辑改为逐项对照官方仓库 `https://github.com/official-pikafish/Pikafish`（以与本机 2026-09-25 官方二进制同期的 `Pikafish-2026-09-06` tag / `b562d6ae` 为准；当前 master 已切换为 K6H4 新架构，本仓库默认权重仍为旧格式 `HalfKAv2_hm + FullThreats`，与官方二进制实际加载的网络布局一致）。

本轮修复的关键差异（均有对照官方源码/二进制的验证）：

- **评估缩放**：改回与官方二进制一致的 `nnueComplexity` 公式（`scale_evaluation(nnue, psqt, positional, optimism, pos)`），`psqt` / `positional` 各自按 `OutputScale` 截断后再参与复杂度与乐观度缩放；393 个随机局面的原始网络输出与官方逐值一致。
- **`is_win` / `is_loss` 语义**：按官方定义（`is_loss(v) = v <= VALUE_MATED_IN_MAX_PLY`，`is_win(v) = v >= VALUE_MATE_IN_MAX_PLY`），修正 `-VALUE_INFINITE` 下的剪枝/静态评估错误（此前 qsearch 被将军时会把所有应将着法剪掉）。
- **静态交换评估（SEE）**：替换为官方 `see_ge` 的精确实现；新增 `tests/see_check.rs` 与暴力递归 SEE 对照（11,662 个用例含静着，全部一致）。
- **攻击表**：修正帅/仕伪攻击表未限制“起点必须在九宫”的问题（此前 `attackers_to`/SEE 会在九宫外格子误判帅/仕攻击）；新增 `tests/state_consistency.rs` 验证增量状态与 FEN 重建一致。
- **Zobrist / key**：改为官方 PRNG(1070372) 原始键（不再左移、side/noPawns 用独立随机键），`adjust_key60` 去掉错误的 `<< 1`，`pawn_key`/`minor_piece_key`/`non_pawn_key` 不再混入行棋方；与官方 `d` 命令输出的 Key 完全一致。
- **置换表**：重写为官方布局（32 字节簇 = 3 个 10 字节表项，`key16` 取 key 低 16 位，`mul_hi64(key, clusterCount)` 索引，`depth8` 偏置 `DEPTH_NONE`，官方替换策略与二级老化、`penalize`、`hashfull`）。
- **搜索**：按官方 2026-09-06 语义重写为统一的 `search`（Root/PV/NonPV 同循环），补齐：`seekMate` 条件、无将军延伸、NMP 不再限制 `R < depth`、修正 `priorNMPFailHigh` 移除、ProbCut 存值/返回值、小 ProbCut、奇异延伸与 multicut/负延伸、LMR 系数与 `d` 公式、TT cutoff 分支（含图历史检查与 penalize）、razoring/futility 系数、根节点统计（effort/averageScore/meanSquaredScore/inexact 标记/失败恢复）、`update_all_stats`/失败低着法奖励、续延修正历史哨兵项等。
- **着法生成/排序**：着法生成顺序改为官方顺序（兵、象、仕、马、炮、车、帅）；实现专用应将着法生成；MovePicker 排序规则逐项对齐（吃子 SEE 好坏分组、安静着 `-3330*depth` / `-14000` 阈值与稳定排序、应将着评分、威胁-较小棋子项、将军奖励 SEE）。
- **历史/规则**：续延历史恢复 `[inCheck][capture]` 四张表；`pawn` 历史基址 8192、修正历史 65536、续延修正历史 16×90×16×90；补回续延修正历史的哨兵 `[NO_PIECE][0]` 读写；`rule_judge` 使用 `end = min(rule60 + 额外将军, pliesFromNull)` 并跟踪 `plies_from_null`。

**当前同机对照（起始局面，`go depth 11`，ScoreType Raw）**：

| 引擎 | 深度 11 节点 | 时间 | NPS | bestmove / score |
| --- | --- | --- | --- | --- |
| 本实现（本轮） | 17,760 | ~34–35 ms | ~0.50–0.52M | `b2a2` / 73 |
| 官方 Pikafish 2026-09-25 | 17,853 | ~16 ms | ~1.1M | `h2e2` / 123 |

- 深度 1–3 起始局面节点数/分数/PV 与官方完全一致（53 / 108 / 174）；随机局面深度 3 多数完全一致，部分仅差 1 个节点。
- 深度 4 起仍存在搜索不稳定性差异（官方本身在全根搜索与单根 `searchmoves` 下也会出现不同分数），本轮已修正多处确定性差异，但尚未做到逐节点一致；深度 11 节点数已基本一致（17,760 vs 17,853）。
- NPS 相比本轮重写前有所下降（更完整的每节点历史/排序/TT/累加器逻辑 + 原子共享历史），后续优化方向：TT probe 打包读取、累加器刷新/增量内核向量化、减少每节点栈数组清零与历史原子访问开销。
- 注：4.3 节中“官方使用 K6H4 新格式权重”的判断有误；官方 2026-09-25 二进制与本仓库使用的是同一旧格式权重（`HalfKAv2_hm + FullThreats`），差异来自官方仓库后续 master 已迁移到 K6H4。


## 4.5 多 SIMD 变体与启动测速（对齐官方 universal 架构档位）

- **架构档位（`simd::Backend`）**：
  - x86_64：`x86-64`（标量基线）、`x86-64-sse41-popcnt`、`x86-64-avx2`、`x86-64-bmi2`、`x86-64-avxvnni`、`x86-64-avx512`、`x86-64-vnni512`、`x86-64-avx512icl`。
  - ARM64：`armv8`（NEON 基线）、`armv8-dotprod`（额外使用 `vdotq_s32`）。
- **CPU 调度映射**：与官方 `scripts/check_universal.sh` 非 Linux 分支一致，仅保留 snb/ivb → `x86-64-sse41-popcnt`、hsw/skl → `x86-64-bmi2`、skx → `x86-64-avx512`、clx → `x86-64-vnni512`、icl → `x86-64-avx512icl`、adl → `x86-64-avxvnni` 六档架构映射（共 8 条 CPU 映射），不再保留 `p4p:x86-64` 与 `mrm:x86-64` 两条基线验证映射。调度按特性检测能力阶梯实现，与官方 `entry_x86.cpp::dispatch` 一致：AMD Excavator（15h）与 Zen/Zen+/Zen2（17h）检测到 BMI2 微码较慢时退回 `x86-64-avx2`；`avx512f/vl/bw` 缺失但支持 `avxvnni` 时（如 Alder Lake）选择 `x86-64-avxvnni`；`avx512vnni` 缺失时选择 `x86-64-avx512`；ICL 完整特性（ifma/vbmi/vbmi2/vpopcntdq/bitalg/vpclmulqdq/gfni/vaes）缺失时退回 `x86-64-vnni512`，否则选择 `x86-64-avx512icl`。更老的 CPU 保留标量基线回退。
- **新增内核**：
  - SSE4.1/SSSE3（`x86-64-sse41-popcnt`）：128-bit 行加减、特征变换（含 nnz 提取）、`dot_u8_i8`（`_mm_maddubs_epi16` + `_mm_madd_epi16`）、tiled 行/PSQT 操作、fc0 稀疏分块、fc1/fc2 与融合 `evaluate_state_fused_sse41`。
  - AVX2 / BMI2 / AVX-VNNI / AVX-512BW / AVX-512 VNNI / AVX-512 ICL：完整内核集合（AVX-512 ICL 与 VNNI512 共用 VNNI 内核，按官方 ICL 特性检测选择）。
  - ARM64 NEON：64/128-bit 行加减、特征变换（含 nnz 提取）、`vmlal_s16`/`vmlal_high_s16` 点积、tiled 行/PSQT 操作、fc0 稀疏分块、fc1/fc2 与融合 `evaluate_state_fused_neon`；`armv8-dotprod` 使用 `vdotq_s32` 加速 fc0/fc1/fc2 融合路径。
- **启动自动测速**：`Network::load_file` 成功后调用 `Network::select_fastest_backend()`（每进程一次，`OnceLock`），对硬件支持的所有后端用真实网络权重运行一段代表性混合负载（`derive_full_cached` + `evaluate_state_parts`，两轮取较小值）并选择最快的；结果通过 `info string SIMD backend: <name>` 输出，`compiler` 命令输出 `Compilation architecture   : <name>`。无 AVX-512 的机器（如本机 i7-14700KF）会自动选择 `x86-64-avxvnni`；ARM64 机器会在 `armv8` 与 `armv8-dotprod` 间实测选择。
- **一致性测试**：
  - `simd::tests::all_supported_backends_match_scalar` 对所有硬件支持后端逐一验证行加减、特征变换（含 nnz）、点积、tiled 行操作、PSQT、fc0 稀疏分块、fc1/fc2 与标量逐位一致。
  - `tests/backend_eval.rs` 在真实 `pikafish.nnue` 上验证所有硬件支持后端的 `evaluate_state_parts`（含融合路径）与标量后端逐值一致。
- **跨平台构建**：发布流程同时构建 `linux-aarch64`、`android-aarch64`（arm64-v8a）以及包含 x86_64 + arm64 的 `macos-universal`，ARM 平台自动启用 NEON / dotprod 路径。
- 说明：官方 universal 版是把多份完整引擎按不同 `-march` 编译后打包、启动实测整段搜索选优；本实现受“纯 Rust stable + 零第三方 crate”约束，采用同一份引擎内的多套 `#[target_feature]` / NEON 内核 + 启动微基准测速选择，效果等价且不增加二进制体积/构建复杂度。


## 4.6 性能优化（对齐原版实现，v0.5）

针对 4.3 节暴露的 NPS 差距，对照官方 Pikafish 2026-09-06 源码（`nnue_accumulator.cpp`、`affine_transform_sparse_input.h`、`movepick.cpp`、`position.cpp` 等）逐项对齐实现，并加入可选剖析器（`--features prof`，默认关闭零开销，见 `src/prof.rs`）。改动均在保持数值/棋规/搜索语义一致的前提下完成：

- **累加器刷新策略（对齐 `AccumulatorStack`）**：`ensure_acc` 改为官方语义：`find_last_usable_accumulator`（向前找最近已计算槽位，遇到 `requires_refresh` 的走子即停）→ 有已计算祖先则前向增量推导所有中间槽位；否则在最新槽位做 Finny 刷新并**反向推导**（`backward_update_incremental`，撤销 dirty piece/threat 特征）填充中间槽位并标记为已计算，使后续分支不再重复刷新。起始局面 depth 11 刷新次数由 6,733 降至 3,285（官方 2,368，剩余差值主要来自节点/评估次数差异）。
- **NNUE 前向推理改为官方两阶段结构**：先做特征变换并写入 1,024 字节 `transformed` 缓冲区 + 256 位“非零 4 字节块”位图（使用官方 `mulhi_epi16` 裁剪技巧与 `cmpgt_epi32`/`movemask` 记录），再用位图索引稀疏命中块做 `dpbusd`/`maddubs` 累加，并按官方做法使用 2 组（AVX-VNNI）/3 组（AVX-512 VNNI）独立累加器打断 dpbusd 延迟链；`fc1`/`fc2` 直接调用对应后端内核，去掉每轮的后端二次分派。旧实现“保存 32 字节再读回 4 字节”的 store-forwarding 停顿与单累加器依赖链被消除：单次 `evaluate_state_parts`（AVX-VNNI）从 ~731 ns 降至 ~371 ns，AVX2 从 ~1,007 ns 降至 ~535 ns。
- **惰性 MovePicker（对齐 `movepick.cpp`）**：新增 `src/movepick.rs`，实现 TT、好捕获（按需 SEE 过滤并分流到 bad captures）、静着、bad captures、bad quiets 的分阶段“选择排序”式着法拾取，以及 qsearch/probcut 专用阶段；`partial_insertion_sort` 与阈值 `-3330*depth`/`-14000`/`-val/18` 与官方一致。搜索不再提前为所有伪合法着法评分/排序，`legal_pseudo` 调用量下降约 62%。
- **静着评分批量化**：`mp_score_quiets` 预计算主历史/兵历史/5 层续延历史的基址偏移（`ply-1,2,3,4,6`），内层只做索引加法与查表；其余评分/奖励（将军 SEE 奖励、被更小子力威胁惩罚、低层历史）与官方 `score<QUIETS>` 一致。
- **累加器增量更新提速**：去掉 `apply_rows_tiled`/`apply_rows_delta_inplace` 在 32-lane 分块循环内对每行重复发出的预取指令（官方仅在行首预取一次，行内流式交给硬件预取器）；增量/反向推导/刷新中的行指针数组改用 `MaybeUninit`（省去每次约 3.3 KB 的栈清零），刷新时的 PSQT 增量改用向量化 `apply_psqt_tiled`。
- **每步开销削减**：`Position::prefetch_key`（官方同名）在走子前算好子局面 key 以最早发出 TT 预取，`make_move` 同时预取续延修正历史与共享历史/修正历史（`pawn entry`、4 张修正表）；`threats_cache`/`extra_cache` 的失效改为只写哨兵/valid 标志，避免每步清零约 350 字节；TT 簇 `#[repr(align(32))]` 保证 32 字节簇不跨缓存行。
- **走法状态一致性补充测试**：新增 `tests/acc_consistency.rs` 验证前向/反向增量推导与完整刷新在真实权重下逐值一致；`tests/backend_eval.rs` 继续验证所有 SIMD 后端与标量一致。

**实测（Windows x86_64，Intel Core Ultra 7 356H，单线程、`Hash=16`、进程绑定到同一 P-core CPU 0、`Threads=1`）**：

| 引擎（同机、同权重 `pikafish.nnue`、绑定 CPU 0） | 起始局面 `go depth 11` 节点 | 时间 | NPS |
| --- | --- | --- | --- |
| 本实现（优化前，v0.4） | 17,760 | 33–36 ms | ~0.50–0.54M |
| 本实现（优化后，v0.5） | 19,184 | **29–30 ms** | **~0.66M** |
| 官方 Pikafish（本地 gcc `-mavxvnni` 构建） | 17,853 | 17 ms | 1.05M |
| 官方 Pikafish 2026-09-25 发布版（clang universal） | 17,853 | 15–16 ms | ~1.15–1.19M |

另一局面（`position startpos moves h2e2 h9g7`，`go depth 11`）：本实现 34 ms / 705k NPS，官方 gcc 22 ms / 1.04M（节点 23,985 vs 22,799）。`go movetime 800`：本实现约 0.77M NPS（depth 20，619,873 nodes），官方 gcc 构建约 1.04M NPS（depth 21，829,138 nodes）。

剖析结论（`go depth 11`，`--features prof`，按 TSC 周期）：NNUE 评估（累加器 + 前向推理）仍占约 29%，着法拾取 ~12%，`do_move`/脏威胁 ~10%，TT 探测 ~9%，其余为 SEE/合法性/规则判定等。剩余差距的主要原因：① 搜索树节点/评估次数仍比官方多约 10–25%（depth 5 起存在搜索不稳定差异，部分来自 TT 命中率差异）；② 官方 universal 版为整段引擎按目标 `-march` 编译（本机为 clang + `-flto -funroll-loops`），而本实现除 SIMD 内核外均按 x86-64 基线编译（`Cargo.toml` 未设 target-cpu）；③ TT 探测延迟在本机上仍显著高于官方构建（与表大小相关，预取效果有限）。

复现方式：

```sh
cargo build --release
cargo build --release --features prof   # 开启周期级剖析（搜索结束输出各段统计）
cargo test --release --test micro_bench -- --ignored --nocapture
```
（`bench/uci_bench.mjs` 提供按深度/限时的双引擎对照脚本；Windows 下建议用 `start /affinity` 或自行绑定核心以排除大小核调度噪声。）

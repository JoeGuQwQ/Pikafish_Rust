# NNUE 架构接入指南

本指南说明如何在本引擎中新增一个 NNUE 网络架构（例如参考仓库 master 的 K6H4/32 层栈格式），同时保持现有 `pikafish.nnue`（旧格式）默认可用。接入只需要新增/修改 NNUE 模块与注册项，不需要改动棋盘、走法生成、搜索或 UCI。

## 1. 模块划分

```text
src/eval/nnue/
  mod.rs        网络前端：定位文件、Zstd 解压、按 ARCHITECTURE_LOADERS 识别并装载；
                NetworkKind（已加载网络枚举）与 Network 统一门面
  zstd.rs       纯 Rust Zstd 解码器（所有架构共享；支持 raw/RLE/压缩块、Huffman 四流、
                FSE、treeless、重复偏移）
  features.rs   输入特征：PSQ 偏移表（689）、王桶/镜像表、HalfKAv2_hm、FullThreats 索引表、
                K6H4 分块辅助（block/block_state/make_index 已就绪，可直接复用）
  legacy.rs     旧格式适配器（HalfKAv2_hm + FullThreats，16 层栈，LEB128 权重段，
                OutputScale=16）。含：
                  * LegacyNetwork / LegacyStack 解析与前向
                  * AccState（双视角累加器：acc[2][1024]、psqt[2][16]、bucket/mirror[2]）
                  * AccCache（Finny 缓存，按 (feature bucket, mirror) 缓存 PSQ-only 累加器）
                  * derive_full / derive_full_cached / derive_perspective_into / evaluate_state
  simd.rs       通用内核：i16 行加减（tiled 行更新 + 流式预取）、特征变换+nnz 收集、
                u8×i8 点积、PSQT 行更新（AVX2 + 标量回退，结果逐位一致）
```

网络前端只依赖与架构无关的接口：

```rust
pub type ArchitectureLoader =
    fn(&[u8]) -> Result<Option<(NetworkKind, ArchitectureKind)>, NetError>;

pub const ARCHITECTURE_LOADERS: &[ArchitectureLoader] = &[legacy::try_load];

pub fn load_raw(raw: &[u8]) -> Result<(NetworkKind, ArchitectureKind), NetError>;
```

`load_raw` 依次调用已注册的加载器；加载器检查文件头（版本/哈希/魔数），不匹配返回 `Ok(None)`，匹配则做完整结构校验并返回解析结果；所有加载器都不认领时返回“unsupported network architecture (version …, hash …)”。

当前搜索侧对 `Network` 的依赖集中在（新架构接入时需要实现/分支的位置）：
- `Network::new_acc_cache` / `derive_full_cached` / `refresh_perspective_cached` /
  `derive_perspective_into` / `derive_incremental_into` / `evaluate_state`；
- 搜索中的 `AccState` 是 `legacy::AccState`，字段为 `acc[2][L1]`、`psqt[2][16]`、
  `bucket[2]`、`mirror[2]`；新架构若评估维度/PSQT 结构不同，可把它改为
  `enum AccState { Legacy(legacy::AccState), New(...) }` 或引入 `EvalState` trait 对象；
- 脏信息协议：`Position::do_move` 产出的 `Dirties { dirty_piece: DirtyPiece（含
  requires_refresh[2]）, dirty_threats: DirtyThreats（最多 96 条打包记录） }`，由
  `Searcher` 按 ply 保存在 `dirties_stack`，`ensure_acc` 按视角位掩码惰性推导；
  新架构如果使用相同的 PSQ/威胁增量协议（如 K6H4 + FullThreats-2026），可直接复用，
  只需实现自己的 `threat_make_index`（哈希常量不同）与 PSQ 索引函数。

## 2. 新增架构的步骤

以接入 K6H4（master 格式）为例：

1. **特征与维度**：在 `features.rs` 中按新架构补充特征索引（`features.rs` 已实现 K6H4 的 `k6h4_block`、`k6h4_block_state`、`k6h4_make_index` 及 `K6H4` 的 mid-mirror 编码辅助）。注意 `ValidBB` 与 PSQ 偏移表与旧架构相同（`PS_NB = 689`）；`K6H4_DIMENSIONS = 4 * 6 * 689 = 16536`（与旧 HalfKAv2_hm 相同，但索引布局不同）。威胁特征 `FullThreats` 的枚举与索引表不变，只有哈希常量不同（旧 `0x2e6b9d04`，新 `0x2c41eaea`）。
2. **文件格式解析**：新建 `src/eval/nnue/k6h4.rs`：
   - 常量：`Version = 0x6A448AFA`，`FT_HASH = combine_hash(&[FULL_THREATS_NEW_HASH, K6H4_HASH]) ^ (L1*2)`，`ARCH_HASH` 用相同的 `affine_hash`/`relu_hash` 链（`fc_0(32) → ac_0 → fc_1(32) → ac_1 → fc_2(1)`），`NETWORK_HASH = FT_HASH ^ ARCH_HASH ^ LayerStackTableHash(0x5A7AB1E5)`。
   - 头部：version/hash/descSize/desc；随后 `u32 LayerStackTableHash`、`u32 RawLayerStacks(=32)`、`u32 storedLayerStacks`、`[u16; 32] layerStackFallback`（校验值 < 32 且映射到自身上界一致）；然后 FT 参数（**无 LEB128**）：`[u16;1024]` 偏置、`45547*1024` i8 威胁权重、`16536*1024` i8 PSQ 权重（K6H4 无 psqt 累加器，因此没有 `psqtWeights`/`threatPsqtWeights`）；最后 `storedLayerStacks` 个层栈，每个以 `u32 ARCH_HASH` 开头，再读各层权重（布局与旧格式相同的 `[out][in]` 行主序）。
   - 层栈桶：`us_rook*8 + (us_kc == opp_kc)*4 + min((us_kc + opp_kc)/2, 3)`（其中 `us_kc = knights + cannons`）。
   - 校验：所有长度越界、`storedLayerStacks == 0 || > 32`、回退表不闭合、尾部多余字节均报错返回，不 panic。
   - 评估：输入特征变换与旧格式相同（1024 维 `u8` 激活，`OutputScale` 已移除）；题库/层栈前向为 `fc_0(1024→32) → [sqr_clipped_relu(32), clipped_relu(32)] → fc_1(64→32) → [sqr, clip] → fc_2(128→1)`，再输出 `(fwdOut * 600) / (128 * 64 * 2)`（无 `/OutputScale` 除法）。权重缩放位移与旧格式一致（`ac_sqr_0` 移 21、`ac_0` 移 7、`ac_sqr_1` 移 19、`ac_1` 移 6）。
3. **注册**：把新架构的判别函数写成 `fn try_load(&[u8]) -> Result<Option<(NetworkKind, ArchitectureKind)>, NetError>`，在 `NetworkKind` 增加变体、在 `ArchitectureKind` 增加名称，并加入 `ARCHITECTURE_LOADERS`：
   ```rust
   pub const ARCHITECTURE_LOADERS: &[ArchitectureLoader] =
       &[legacy::try_load, k6h4::try_load];
   ```
   建议把新架构实现放在独立文件（如 `src/eval/nnue/k6h4.rs`）中，仅由 `mod.rs` 的注册项与 `NetworkKind` 分支接入；搜索、棋盘、UCI 均不需要改动。
4. **接入评估路径**：为 `NetworkKind` 新变体在 `Network` 门面方法（`derive_full_cached`、`refresh_perspective_cached`、`derive_perspective_into`、`derive_incremental_into`、`evaluate_state`、`new_acc_cache`）中增加分支/委托。若新架构的累加器形状不同，建议先把 `AccState`/`AccCache` 抽象为 trait（`trait AccumulatorState { fn derive_perspective(...); fn evaluate(...); }`），`Searcher` 只持有 `Box<dyn AccumulatorState>` 与对应的 `EvalCache`。
   - 新架构若**无 PSQT 累加器**（如 K6H4 master 格式）：`evaluate_state` 只返回 `positional`（无 `/OutputScale`），层栈前向输出为 `fwdOut * 600 / (128 * 64 * 2)`；`Position`/脏记录/`Searcher::ensure_acc` 的 `psqt` 字段可置零或通过 trait 省略。
   - 新架构若使用新的互斥/滑动窗口特征：在 `Position::do_move` 旁路增加对应脏记录，或让 `requires_refresh[p]` 恒为 true 走 Finny 刷新路径（正确但更慢，可作为首版实现）。
5. **文件识别**：`Network::load_file` 已统一处理 Zstd 解压与 `load_raw` 自动识别，不需要在 UCI/搜索层做任何分支；`EvalFile` 可直接加载任一已注册架构的受支持权重。默认仍查找 `pikafish.nnue`（旧格式权重保持兼容）。
6. **测试清单**：
   - 哈希常量推导断言（`const _: () = { assert!(...) };`）。
   - 截断/损坏/错误维度/错误哈希/尾部多余字节均被拒绝且不 panic；未知头（版本/哈希）返回明确“unsupported network architecture”。
   - 新增架构的评估结果对照独立参考实现（可用 Python 参考脚本生成带多种局面、mid-mirror、各层栈桶的黄金向量）或官方引擎 `eval` 输出。
   - 增量/惰性累加器与完整刷新在随机对局上逐节点一致（参照 `legacy::incremental_matches_full_on_random_play` 与
     `legacy::cached_refresh_matches_full`）。
   - 归档特征偏移/威胁偏移数量校验（`features::tests`）。
   - 默认 `pikafish.nnue`（旧格式）相关测试全部保持通过。

## 3.1 未来接入 K6H4（官方 2026 权重）的最小改动清单

1. 新建 `src/eval/nnue/k6h4.rs`：
   - 常量：`HASH_K6H4=0xab005cef`、`HASH_THREATS_NEW=0x2c41eaea`、`LAYER_STACKS=32`、
     `LayerStackTableHash=0x5A7AB1E5`；`FT_HASH = combine_hash([THREATS_NEW, K6H4]) ^ (L1*2)`；
     `ARCH_HASH` 用与 legacy 相同的 `affine_hash/relu_hash` 链；网络哈希 `= FT_HASH ^ ARCH_HASH ^ LayerStackTableHash`。
   - 解析：头（version `0x6A448AFA` / hash / descSize / desc）→ `u32 LayerStackTableHash`、`u32 RawLayerStacks(32)`、
     `u32 storedLayerStacks`、`[u16;32] fallback`（校验闭合）→ FT：`[i16;1024]` 偏置、`45547*1024` i8 威胁权重、
     `16536*1024` i8 PSQ 权重（**无 LEB128、无 psqt 权重**）→ `storedLayerStacks` 个层栈（各以 `ARCH_HASH` 开头，
     偏置 i32 + 权重 i8 行主序，形状 1024→32、64→32、128→1）。
   - 特征索引：`K6H4::make_index`（`features.rs` 已有）与 `K6H4` 块（`block = rook_present*2 + (knight||cannon)`），
     层栈桶 `us_rook*8 + (us_kc==opp_kc)*4 + min((us_kc+opp_kc)/2, 3)`；威胁索引复用 `threat_offsets()`。
   - 前向：复用 `LegacyStack` 的 fc1/fc2 内核与 `simd` 行更新；fc0 同样可转为转置 i8 + 稀疏内核；
     输出为 `propagate_from_fc0` 的 `positional`（不再除以 `OutputScale`）。
   - `try_load` 判别：`version==VERSION && hash==NETWORK_HASH_K6H4`；解析失败返回 `NetError`。
2. 在 `nnue/mod.rs`：`NetworkKind::K6h4(k6h4::K6h4Network)`、`ArchitectureKind::K6h4FullThreats`、
   `ARCHITECTURE_LOADERS = &[legacy::try_load, k6h4::try_load]`，并在 `Network` 的
   `new_acc_cache/derive_full_cached/refresh_perspective_cached/derive_perspective_into/derive_incremental_into/evaluate_state`
   添加 `K6h4` 分支（或先按第 4 步抽象 trait 后统一委托）。
3. 增加与 legacy 相同的严格校验测试、哈希断言、随机增量一致性测试（无 PSQT 时只比较 `acc`），
   以及一份由官方 `eval` 命令生成的黄金评估向量；默认 `pikafish.nnue` 旧格式测试保持不变。

## 3. 新增同架构权重（无需改代码）

同一架构的重新训练权重只需保持文件头版本/哈希与结构维度一致，直接通过 UCI 切换即可：

```text
setoption name EvalFile value new-trained-pikafish.nnue
isready
```

失败时输出 `info string ERROR: ... (keeping previous network)` 并保留原网络；搜索进行中拒绝切换。

## 4. 约定

- 结构校验而非文件名/哈希白名单：不把权重绑定到某个固定训练结果。
- 不静默回退评估函数：没有有效网络时拒绝搜索并返回 `bestmove 0000`。
- 未知架构明确拒绝，不做猜测解析。
- 通用内核（`simd.rs`）不得包含架构分支；新形状若没有专门优化内核应自动走标量实现。

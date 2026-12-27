# NNUE 架构接入指南

本指南说明如何在本引擎中新增一个 NNUE 网络架构（例如参考仓库 master 的 K6H4/32 层栈格式），同时保持现有 `pikafish.nnue`（旧格式）默认可用。接入只需要新增/修改 NNUE 模块与注册项，不需要改动棋盘、走法生成、搜索或 UCI。

## 1. 模块划分

```text
src/eval/nnue/
  mod.rs        网络前端：定位文件、Zstd 解压、按 ARCHITECTURE_LOADERS 识别并装载
  zstd.rs       纯 Rust Zstd 解码器（所有架构共享）
  features.rs   输入特征：PSQ 偏移、王桶/镜像、HalfKAv2_hm、FullThreats、K6H4 辅助
  legacy.rs     旧格式适配器（HalfKAv2_hm + FullThreats，16 层栈，LEB128，OutputScale=16）
  simd.rs       通用内核：i16 行加减、特征变换、u8×i8 点积（AVX2 + 标量回退）
```

网络前端只依赖与架构无关的接口：

```rust
pub type ArchitectureLoader =
    fn(&[u8]) -> Result<Option<(NetworkKind, ArchitectureKind)>, NetError>;

pub const ARCHITECTURE_LOADERS: &[ArchitectureLoader] = &[legacy::try_load];

pub fn load_raw(raw: &[u8]) -> Result<(NetworkKind, ArchitectureKind), NetError>;
```

`load_raw` 依次调用已注册的加载器；加载器检查文件头（版本/哈希/魔数），不匹配返回 `Ok(None)`，匹配则做完整结构校验并返回解析结果；所有加载器都不认领时返回“unsupported network architecture (version …, hash …)”。

## 2. 新增架构的步骤

以接入 K6H4（master 格式）为例：

1. **特征与维度**：在 `features.rs` 中按新架构补充特征索引（`features.rs` 已实现 K6H4 的 `k6h4_block`、`k6h4_block_state`、`k6h4_make_index` 及 `K6H4` 的 mid-mirror 编码辅助）。注意 `ValidBB` 与 PSQ 偏移表与旧架构相同（`PS_NB = 689`）；`K6H4_DIMENSIONS = 4 * 6 * 689`。威胁特征 `FullThreats` 的枚举与索引表不变，只有哈希常量不同（旧 `0x2e6b9d04`，新 `0x2c41eaea`）。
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
4. **接入评估路径**：`Network::derive_full/derive_incremental/evaluate_state` 需要为新 `NetworkKind` 变体提供对应实现。建议为每个架构实现统一的内部 trait（例如 `fn derive_acc_full(&self, pos) -> AccState` 等），`AccState` 可按架构定义或统一为枚举。
5. **文件识别**：`Network::load_file` 已统一处理 Zstd 解压与 `load_raw` 自动识别，不需要在 UCI/搜索层做任何分支；`EvalFile` 可直接加载任一已注册架构的受支持权重。
6. **测试清单**：
   - 哈希常量推导断言（`const _: () = { assert!(...) };`）。
   - 截断/损坏/错误维度/错误哈希/尾部多余字节均被拒绝且不 panic。
   - 新增架构的评估结果对照独立参考实现（可用 Python 参考脚本生成带多种局面、mid-mirror、各层栈桶的黄金向量）。
   - 增量累加器与完整刷新在随机对局上逐节点一致（参照 `legacy::incremental_matches_full_on_random_play`）。
   - 归档特征偏移/威胁偏移数量校验（`features::tests`）。
   - 默认 `pikafish.nnue`（旧格式）相关测试全部保持通过。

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

//! K6H4 NNUE architecture (official Pikafish master format).
//!
//! Features: K6H4 PSQ blocks (4 attack blocks x 6 king buckets x 689 piece-square
//! features) + FullThreats (2026 hash), 32 layer stacks with a fallback table,
//! no PSQT accumulator, raw (uncompressed) feature-transformer weights.

use crate::bitboard::pop_lsb;
use crate::eval::nnue::features::*;
use crate::eval::nnue::simd;
use crate::position::Position;
use crate::types::*;

pub const L1: usize = 1024;
pub const L2: usize = 32;
pub const L3: usize = 32;
pub const RAW_LAYER_STACKS: usize = 32;
pub const LAYER_STACKS: usize = RAW_LAYER_STACKS;

pub const VERSION: u32 = 0x6A44_8AFA;
pub const WEIGHT_SCALE_BITS: i32 = 6;
pub const OUTPUT_SCALE: i32 = 1;
pub const FT_MAX_VAL: i32 = 255;
pub const HIDDEN_ONE_VAL: i64 = 128;
pub const LAYER_STACK_TABLE_HASH: u32 = 0x5A7A_B1E5;

pub const THREAT_WEIGHT_SIZE: usize = THREAT_DIMENSIONS * L1;
pub const WEIGHT_ARRAY_SIZE: usize = PSQ_DIMENSIONS * L1;

#[derive(Debug)]
pub struct NetError(pub String);

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for NetError {}

fn net_err<T>(msg: impl Into<String>) -> Result<T, NetError> {
    Err(NetError(msg.into()))
}

pub const fn combine_hash(hashes: &[u32]) -> u32 {
    let mut hash = 0u32;
    let mut i = 0;
    while i < hashes.len() {
        hash = (hash << 1) | (hash >> 31);
        hash ^= hashes[i];
        i += 1;
    }
    hash
}

const fn affine_hash(prev: u32, output_dims: u32) -> u32 {
    let mut h = 0xCC03_DAE4u32;
    h = h.wrapping_add(output_dims);
    h ^= prev >> 1;
    h ^= prev << 31;
    h
}

const fn relu_hash(prev: u32) -> u32 {
    0x538D_24C7u32.wrapping_add(prev)
}

pub const FT_HASH: u32 = combine_hash(&[FULL_THREATS_NEW_HASH, K6H4_HASH]) ^ ((L1 * 2) as u32);

pub const ARCH_HASH: u32 = {
    let mut h = 0xEC42_E90Du32 ^ ((L1 * 2) as u32);
    h = affine_hash(h, L2 as u32);
    // ac_sqr_0 is intentionally not part of the hash (matches the trainer / reference).
    h = relu_hash(h);
    h = affine_hash(h, L3 as u32);
    h = relu_hash(h);
    h = affine_hash(h, 1);
    h
};

pub const NETWORK_HASH: u32 = FT_HASH ^ ARCH_HASH ^ LAYER_STACK_TABLE_HASH;

const _: () = {
    assert!(FT_HASH == 0xf383_813b);
    assert!(ARCH_HASH == 0x6333_7116);
    assert!(NETWORK_HASH == 0xcaca_41c8);
};

// Weight rows are multiples of one cache line. Store whole lines so the
// allocator preserves alignment on every platform and on network clones.
#[derive(Clone)]
#[repr(C, align(64))]
struct WeightLine([i8; 64]);

#[derive(Clone)]
pub struct AlignedWeights(Vec<WeightLine>);

impl AlignedWeights {
    fn from_bytes(data: &[u8]) -> Self {
        assert_eq!(data.len() % 64, 0);
        let lines = data.chunks_exact(64).map(|chunk| {
            let bytes: &[u8; 64] = chunk.try_into().unwrap();
            WeightLine(bytes.map(|v| v as i8))
        });
        Self(lines.collect())
    }
}

impl std::ops::Deref for AlignedWeights {
    type Target = [i8];

    fn deref(&self) -> &[i8] {
        const _: () = assert!(std::mem::size_of::<WeightLine>() == 64);
        // SAFETY: each repr(C) line contains exactly 64 initialized i8s,
        // without padding. The slice borrows the same contiguous allocation.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 64) }
    }
}

#[derive(Clone)]
pub struct Stack {
    /// fc_0 bias (32 outputs).
    pub fc0_bias: [i32; L2],
    /// fc_0 weights in chunk layout `[chunk of 4 inputs][32 outputs][4 inputs]`
    /// (i8), used by the sparse AVX2/VNNI kernel (32 KB per stack).
    pub fc0_c: AlignedWeights, // L1 * L2
    /// fc_1: 64 inputs -> 32 outputs, row-major `[out][in]`, each row 64 bytes.
    pub fc1_bias: [i32; L3],
    pub fc1_weights: Vec<i8>, // L3 * (L2 * 2)
    #[cfg(target_arch = "x86_64")]
    fc1_chunks: AlignedWeights, // [16 input groups][32 outputs][4 bytes]
    /// fc_2: 128 inputs -> 1 output.
    pub fc2_bias: i32,
    pub fc2_weights: Vec<i8>, // L2 * 2 + L3 * 2
}

#[cfg(target_arch = "x86_64")]
fn pack_fc1(weights: &[i8]) -> AlignedWeights {
    let mut bytes = [0u8; L3 * (L2 * 2)];
    for (j, row) in weights.chunks_exact(2 * L2).enumerate() {
        for (i, &w) in row.iter().enumerate() {
            bytes[(i / 4 * L3 + j) * 4 + i % 4] = w as u8;
        }
    }
    AlignedWeights::from_bytes(&bytes)
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn packed_dense_layers_match_scalar() {
    if !simd::avxvnni_available() {
        return;
    }
    let mut seed = 0xA5A5_5A5Au32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32
    };
    let weights: [i8; 2048] = std::array::from_fn(|_| (next() >> 24) as i8);
    let packed = pack_fc1(&weights);
    let last: [i8; 128] = std::array::from_fn(|_| (next() >> 24) as i8);
    for i in 0..512 {
        let mut x = std::array::from_fn(|_| next() >> 15);
        let biases = std::array::from_fn(|_| next() >> 16);
        x[i % 30] = [i32::MIN, i32::MAX, -32769, 32768, 16383, 8192][i % 6];
        let expected = simd::propagate_fc1_fc2_scalar(&x, &weights, &biases, &last, 17);
        // SAFETY: AVX2 and AVX-VNNI were detected above.
        let actual = unsafe { simd::propagate_packed_vnni(&x, &packed, &biases, &last, 17) };
        assert_eq!(actual, expected, "dense input {i}");
    }
}

impl Stack {
    /// First affine layer using only the non-zero input entries.
    fn fc0_sparse(&self, transformed: &[u8; L1], chunks: &[u16]) -> [i32; L2] {
        let mut out = self.fc0_bias;
        for &c in chunks {
            let ci = c as usize;
            let base = ci * 128;
            let t = &transformed[ci * 4..ci * 4 + 4];
            for j in 0..L2 {
                let w = &self.fc0_c[base + j * 4..base + j * 4 + 4];
                out[j] = out[j].wrapping_add(
                    (t[0] as i32) * (w[0] as i32)
                        + (t[1] as i32) * (w[1] as i32)
                        + (t[2] as i32) * (w[2] as i32)
                        + (t[3] as i32) * (w[3] as i32),
                );
            }
        }
        out
    }

    pub fn propagate_sparse(&self, transformed: &[u8; L1], chunks: &[u16]) -> (i32, i32) {
        let fc0_out = self.fc0_sparse(transformed, chunks);
        self.propagate_from_fc0(&fc0_out)
    }

    pub fn propagate(&self, transformed: &[u8; L1]) -> (i32, i32) {
        // Collect non-zero 4-input chunks and use the sparse path.
        let mut chunks = [0u16; L1 / 4];
        let mut n = 0usize;
        for c in 0..L1 / 4 {
            if transformed[c * 4] != 0
                || transformed[c * 4 + 1] != 0
                || transformed[c * 4 + 2] != 0
                || transformed[c * 4 + 3] != 0
            {
                chunks[n] = c as u16;
                n += 1;
            }
        }
        self.propagate_sparse(transformed, &chunks[..n])
    }

    fn propagate_from_fc0(&self, fc0_out: &[i32; L2]) -> (i32, i32) {
        let fwd = simd::propagate_fc1_fc2(
            fc0_out,
            &self.fc1_weights,
            &self.fc1_bias,
            &self.fc2_weights,
            self.fc2_bias,
        );
        (scale_output(fwd), 0)
    }
}

/// Registry entry: claims files whose header carries the K6H4 version and
/// network hash.
pub fn try_load(
    raw: &[u8],
) -> Result<
    Option<(
        crate::eval::nnue::NetworkKind,
        crate::eval::nnue::ArchitectureKind,
    )>,
    crate::eval::nnue::NetError,
> {
    if raw.len() < 8 {
        return Ok(None);
    }
    let version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let hash = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != VERSION || hash != NETWORK_HASH {
        return Ok(None);
    }
    let net = K6h4Network::parse(raw).map_err(|e| crate::eval::nnue::NetError(e.0))?;
    Ok(Some((
        crate::eval::nnue::NetworkKind::K6h4(net),
        crate::eval::nnue::ArchitectureKind::K6h4FullThreats,
    )))
}

#[derive(Clone)]
pub struct K6h4Network {
    pub biases: Vec<i16>,              // L1
    pub weights: AlignedWeights,        // PSQ_DIMENSIONS * L1 (K6H4 blocks)
    pub threat_weights: AlignedWeights, // THREAT_DIMENSIONS * L1
    pub stacks: Vec<Stack>,            // storedLayerStacks (<= 32)
    pub layer_stack_index: [u8; RAW_LAYER_STACKS],
}

impl K6h4Network {
    /// Parses an already-decompressed K6H4 network. All lengths and hashes
    /// are validated; trailing bytes are rejected.
    pub fn parse(raw: &[u8]) -> Result<K6h4Network, NetError> {
        let mut r = Reader::new(raw);
        let version = r.u32()?;
        if version != VERSION {
            return net_err(format!(
                "unsupported network version {:#010x} (expected {:#010x})",
                version, VERSION
            ));
        }
        let hash = r.u32()?;
        if hash != NETWORK_HASH {
            return net_err(format!(
                "network hash {:#010x} does not match the K6H4 architecture ({:#010x})",
                hash, NETWORK_HASH
            ));
        }
        let desc_size = r.u32()? as usize;
        if desc_size > 4096 {
            return net_err("network description too large");
        }
        r.skip(desc_size)?;

        // Layer stack table.
        let lst_hash = r.u32()?;
        if lst_hash != LAYER_STACK_TABLE_HASH {
            return net_err(format!(
                "layer stack table hash {:#010x} mismatch (expected {:#010x})",
                lst_hash, LAYER_STACK_TABLE_HASH
            ));
        }
        let raw_stacks = r.u32()?;
        if raw_stacks != RAW_LAYER_STACKS as u32 {
            return net_err(format!(
                "unexpected raw layer stack count {} (expected {})",
                raw_stacks, RAW_LAYER_STACKS
            ));
        }
        let stored = r.u32()? as usize;
        if stored == 0 || stored > LAYER_STACKS {
            return net_err(format!("invalid stored layer stack count {}", stored));
        }
        let mut fallback = [0u16; RAW_LAYER_STACKS];
        for f in fallback.iter_mut() {
            let v = r.u16()?;
            if v as usize >= RAW_LAYER_STACKS {
                return net_err(format!("invalid layer stack fallback {}", v));
            }
            *f = v;
        }
        let mut self_count = 0usize;
        for s in 0..RAW_LAYER_STACKS {
            if fallback[s] as usize == s {
                self_count += 1;
            }
        }
        if self_count != stored {
            return net_err(format!(
                "layer stack fallback table does not match stored count ({} vs {})",
                self_count, stored
            ));
        }
        for s in 0..RAW_LAYER_STACKS {
            let f = fallback[s] as usize;
            if fallback[f] as usize != f {
                return net_err("layer stack fallback table is not closed");
            }
        }
        let mut layer_stack_index = [0u8; RAW_LAYER_STACKS];
        let mut next = 0u8;
        for s in 0..RAW_LAYER_STACKS {
            if fallback[s] as usize == s {
                layer_stack_index[s] = next;
                next += 1;
            }
        }
        for s in 0..RAW_LAYER_STACKS {
            let f = fallback[s] as usize;
            layer_stack_index[s] = layer_stack_index[f];
        }

        // Feature transformer: hash + raw (uncompressed) tables.
        let ft_hash = r.u32()?;
        if ft_hash != FT_HASH {
            return net_err(format!(
                "feature transformer hash {:#010x} mismatch (expected {:#010x})",
                ft_hash, FT_HASH
            ));
        }
        let mut biases = Vec::with_capacity(L1);
        for _ in 0..L1 {
            biases.push(r.i16()?);
        }
        let threat_weights = r.aligned_weights(THREAT_WEIGHT_SIZE)?;
        let weights = r.aligned_weights(WEIGHT_ARRAY_SIZE)?;

        // Layer stacks.
        let mut stacks = Vec::with_capacity(stored);
        for _ in 0..stored {
            let stack_hash = r.u32()?;
            if stack_hash != ARCH_HASH {
                return net_err(format!(
                    "layer stack has hash {:#010x}, expected {:#010x}",
                    stack_hash, ARCH_HASH
                ));
            }
            let mut fc0_bias = [0i32; L2];
            for b in fc0_bias.iter_mut() {
                *b = r.i32()?;
            }
            let fc0_weights = r.i8_vec(L2 * L1)?;
            let mut fc0_c = vec![0u8; L1 * L2];
            for j in 0..L2 {
                for i in 0..L1 {
                    let c = i / 4;
                    let k = i % 4;
                    fc0_c[c * 128 + j * 4 + k] = fc0_weights[j * L1 + i] as u8;
                }
            }
            let mut fc1_bias = [0i32; L3];
            for b in fc1_bias.iter_mut() {
                *b = r.i32()?;
            }
            let fc1_weights = r.i8_vec(L3 * (L2 * 2))?;
            let fc2_bias = r.i32()?;
            let fc2_weights = r.i8_vec(L2 * 2 + L3 * 2)?;
            stacks.push(Stack {
                fc0_bias,
                fc0_c: AlignedWeights::from_bytes(&fc0_c),
                fc1_bias,
                #[cfg(target_arch = "x86_64")]
                fc1_chunks: pack_fc1(&fc1_weights),
                fc1_weights,
                fc2_bias,
                fc2_weights,
            });
        }
        if r.remaining() != 0 {
            return net_err(format!(
                "unexpected trailing data ({} bytes) after network weights",
                r.remaining()
            ));
        }
        Ok(K6h4Network {
            biases,
            weights,
            threat_weights,
            stacks,
            layer_stack_index,
        })
    }

    #[inline]
    pub fn stack_index(&self, pos: &Position) -> usize {
        self.layer_stack_index[layer_stack_bucket(pos)] as usize
    }
}

/// Raw layer stack bucket (0..31), matching the reference `Network::layer_stack`.
pub fn layer_stack_bucket(pos: &Position) -> usize {
    let us = pos.side_to_move;
    let them = us.flip();
    let us_rook = pos.count_color_type(us, ROOK) as usize;
    let opp_rook = pos.count_color_type(them, ROOK) as usize;
    let us_kc = (pos.count_color_type(us, KNIGHT) + pos.count_color_type(us, CANNON)) as usize;
    let opp_kc =
        (pos.count_color_type(them, KNIGHT) + pos.count_color_type(them, CANNON)) as usize;
    if us_rook == opp_rook {
        us_rook * 8
            + usize::from(us_kc == opp_kc) * 4
            + ((us_kc + opp_kc) / 2).min(3)
    } else if us_rook == 2 && opp_rook == 1 {
        24 + usize::from(us_kc + opp_kc >= 4)
    } else if us_rook == 1 && opp_rook == 2 {
        26 + usize::from(us_kc + opp_kc >= 4)
    } else if us_rook > 0 && opp_rook == 0 {
        28 + usize::from(us_kc + opp_kc >= 4)
    } else {
        30 + usize::from(us_kc + opp_kc >= 4)
    }
}

/// Byte reader with bounds checks.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader { data, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
    fn skip(&mut self, n: usize) -> Result<(), NetError> {
        if self.remaining() < n {
            return net_err("network file truncated");
        }
        self.pos += n;
        Ok(())
    }
    fn u16(&mut self) -> Result<u16, NetError> {
        if self.remaining() < 2 {
            return net_err("network file truncated");
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }
    fn i16(&mut self) -> Result<i16, NetError> {
        Ok(self.u16()? as i16)
    }
    fn u32(&mut self) -> Result<u32, NetError> {
        if self.remaining() < 4 {
            return net_err("network file truncated");
        }
        let v = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }
    fn i32(&mut self) -> Result<i32, NetError> {
        Ok(self.u32()? as i32)
    }
    fn aligned_weights(&mut self, n: usize) -> Result<AlignedWeights, NetError> {
        let start = self.pos;
        self.skip(n)?;
        Ok(AlignedWeights::from_bytes(&self.data[start..self.pos]))
    }
    fn i8_vec(&mut self, n: usize) -> Result<Vec<i8>, NetError> {
        if self.remaining() < n {
            return net_err(format!(
                "network file truncated: need {} weight bytes, have {}",
                n,
                self.remaining()
            ));
        }
        let v = self.data[self.pos..self.pos + n]
            .iter()
            .map(|&b| b as i8)
            .collect();
        self.pos += n;
        Ok(v)
    }
}

// ---------------------------------------------------------------------------
// Accumulator & evaluation
// ---------------------------------------------------------------------------

#[inline]
fn scale_output(fwd_out: i32) -> i32 {
    let multiplier: i64 = 600 * OUTPUT_SCALE as i64;
    let denominator: i64 = HIDDEN_ONE_VAL * (1i64 << WEIGHT_SCALE_BITS) * 2;
    ((fwd_out as i64 * multiplier) / denominator) as i32
}

pub const MAX_ACTIVE_PSQ: usize = 32;
pub const MAX_ACTIVE_THREAT: usize = 96;

/// Per-perspective accumulator state: 1024 int16 lanes plus the PSQ feature
/// bucket parameters used to derive it.
#[derive(Clone)]
#[repr(C, align(64))]
pub struct AccState {
    pub acc: [[i16; L1]; 2],
    /// Attack bucket (0..3), i.e. K6H4 PSQ block.
    pub attack_bucket: [u8; 2],
    /// King bucket (0..5).
    pub bucket: [usize; 2],
    pub mirror: [bool; 2],
}

impl AccState {
    pub fn empty() -> AccState {
        AccState {
            acc: [[0i16; L1]; 2],
            attack_bucket: [0; 2],
            bucket: [0; 2],
            mirror: [false; 2],
        }
    }
}

fn refresh_perspective_full(out: &mut AccState, net: &K6h4Network, pos: &Position, c: usize) {
    let perspective = if c == 0 { Color::White } else { Color::Black };
    let (attack_bucket, king_bucket, mirror) = k6h4_feature_bucket(pos, perspective);
    out.attack_bucket[c] = attack_bucket as u8;
    out.bucket[c] = king_bucket;
    out.mirror[c] = mirror;
    out.acc[c].copy_from_slice(&net.biases);

    const MAX_ROWS: usize = MAX_ACTIVE_PSQ + MAX_ACTIVE_THREAT;
    let mut rows: [std::mem::MaybeUninit<*const i8>; MAX_ROWS] =
        [const { std::mem::MaybeUninit::uninit() }; MAX_ROWS];
    let mut n = 0usize;
    let w_ptr = net.weights.as_ptr();
    let mut b = pos.pieces();
    while b != 0 {
        let s = pop_lsb(&mut b);
        let pc = pos.piece_on(s);
        let idx = k6h4_make_index(perspective, s, pc, attack_bucket, king_bucket, mirror);
        rows[n].write(unsafe { w_ptr.add(idx * L1) });
        n += 1;
    }
    let mut thr = [0u16; MAX_ACTIVE_THREAT];
    let nt = threat_active_indices_into(pos, perspective, mirror, &mut thr);
    let tw_ptr = net.threat_weights.as_ptr();
    for i in 0..nt {
        rows[n].write(unsafe { tw_ptr.add(thr[i] as usize * L1) });
        n += 1;
    }
    let row_slice =
        unsafe { std::slice::from_raw_parts(rows.as_ptr() as *const *const i8, n) };
    for &r in row_slice {
        simd::prefetch_line(r);
    }
    simd::add_rows_inplace(&mut out.acc[c], row_slice);
}

/// One Finny-cache entry: PSQ-only accumulation and the piece placement it was
/// built for.
#[derive(Clone)]
#[repr(C, align(64))]
struct CacheEntry {
    acc: [i16; L1],
    pieces: [u8; SQUARE_NB],
    piece_bb: Bitboard,
}

const KING_CACHE_MAPS: [u8; SQUARE_NB] = [
    0, 0, 0, 6, 0, 3, 0, 0, 0, //
    0, 0, 0, 7, 1, 4, 0, 0, 0, //
    0, 0, 0, 8, 2, 5, 0, 0, 0, //
    0, 0, 0, 0, 0, 0, 0, 0, 0, //
    0, 0, 0, 0, 0, 0, 0, 0, 0, //
    0, 0, 0, 0, 0, 0, 0, 0, 0, //
    0, 0, 0, 0, 0, 0, 0, 0, 0, //
    0, 0, 0, 8, 2, 5, 0, 0, 0, //
    0, 0, 0, 7, 1, 4, 0, 0, 0, //
    0, 0, 0, 6, 0, 3, 0, 0, 0, //
];
const CACHE_KING_CLASSES: usize = 12;
const PSQ_BLOCKS: usize = 4;

/// Per-thread accumulator cache (Finny tables), keyed by
/// `(PSQ block, king cache class, perspective)`.
#[derive(Default)]
pub struct AccCache {
    // Flat heap-backed storage: 4 blocks * 12 king classes * 2 perspectives.
    entries: Vec<CacheEntry>,
}

impl AccCache {
    pub fn new(net: &K6h4Network) -> AccCache {
        let mut entries = Vec::with_capacity(PSQ_BLOCKS * CACHE_KING_CLASSES * 2);
        for _ in 0..(PSQ_BLOCKS * CACHE_KING_CLASSES * 2) {
            let mut acc = [0i16; L1];
            acc.copy_from_slice(&net.biases);
            entries.push(CacheEntry {
                acc,
                pieces: [NO_PIECE; SQUARE_NB],
                piece_bb: 0,
            });
        }
        AccCache { entries }
    }
    #[inline(always)]
    fn index(block: usize, king_class: usize, perspective: usize) -> usize {
        (block * CACHE_KING_CLASSES + king_class) * 2 + perspective
    }
}

const MAX_DELTA_ROWS: usize = MAX_ACTIVE_THREAT + 8;

/// Fixed-capacity list of weight rows to add/subtract. Uses `MaybeUninit`
/// storage to avoid zero-initialising ~1.6 KB on the stack per update.
struct DeltaRows {
    acc_add: [std::mem::MaybeUninit<*const i8>; MAX_DELTA_ROWS],
    acc_sub: [std::mem::MaybeUninit<*const i8>; MAX_DELTA_ROWS],
    n_add: usize,
    n_sub: usize,
}

impl DeltaRows {
    #[inline(always)]
    fn new() -> DeltaRows {
        DeltaRows {
            acc_add: [const { std::mem::MaybeUninit::uninit() }; MAX_DELTA_ROWS],
            acc_sub: [const { std::mem::MaybeUninit::uninit() }; MAX_DELTA_ROWS],
            n_add: 0,
            n_sub: 0,
        }
    }
    #[inline(always)]
    fn push_add(&mut self, w: *const i8) {
        if self.n_add < MAX_DELTA_ROWS {
            self.acc_add[self.n_add].write(w);
            self.n_add += 1;
        }
    }
    #[inline(always)]
    fn push_sub(&mut self, w: *const i8) {
        if self.n_sub < MAX_DELTA_ROWS {
            self.acc_sub[self.n_sub].write(w);
            self.n_sub += 1;
        }
    }
    #[inline(always)]
    fn adds(&self) -> &[*const i8] {
        unsafe {
            std::slice::from_raw_parts(self.acc_add.as_ptr() as *const *const i8, self.n_add)
        }
    }
    #[inline(always)]
    fn subs(&self) -> &[*const i8] {
        unsafe {
            std::slice::from_raw_parts(self.acc_sub.as_ptr() as *const *const i8, self.n_sub)
        }
    }
}

/// Compare all piece codes, not just occupancy: a capture changes the
/// destination's code even though the square stays occupied.
#[inline]
fn changed_squares(old: &[u8; SQUARE_NB], new: &[u8; SQUARE_NB]) -> Bitboard {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let mut bits = 0;
        // SSE2 is baseline on x86-64. The last load overlaps the preceding
        // one; OR combines duplicate bits without reading past the board.
        for i in [0, 16, 32, 48, 64, SQUARE_NB - 16] {
            // SAFETY: both arrays have 90 bytes; each unaligned load is in bounds.
            let equal = unsafe {
                let a = _mm_loadu_si128(old.as_ptr().add(i).cast());
                let b = _mm_loadu_si128(new.as_ptr().add(i).cast());
                _mm_movemask_epi8(_mm_cmpeq_epi8(a, b))
            };
            bits |= (!equal as u16 as Bitboard) << i;
        }
        bits
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        old.iter().zip(new).enumerate().fold(0, |bits, (sq, (a, b))| {
            bits | (Bitboard::from(a != b) << sq)
        })
    }
}

#[test]
fn changed_squares_covers_every_board_byte() {
    let old = [1; SQUARE_NB];
    let mut new = old;
    assert_eq!(changed_squares(&old, &new), 0);
    for sq in 0..SQUARE_NB {
        new[sq] = 2;
        assert_eq!(changed_squares(&old, &new), 1u128 << sq);
        new[sq] = 1;
    }
    assert_eq!(changed_squares(&old, &[0; SQUARE_NB]), (1u128 << SQUARE_NB) - 1);
}

fn refresh_perspective_cached_impl(
    out: &mut AccState,
    net: &K6h4Network,
    pos: &Position,
    c: usize,
    cache: &mut AccCache,
) {
    let perspective = if c == 0 { Color::White } else { Color::Black };
    let (attack_bucket, king_bucket, mirror) = k6h4_feature_bucket(pos, perspective);
    out.attack_bucket[c] = attack_bucket as u8;
    out.bucket[c] = king_bucket;
    out.mirror[c] = mirror;

    let ksq = pos.king_square(perspective);
    let mut cache_index = KING_CACHE_MAPS[ksq] as usize;
    if cache_index < 3 && mirror {
        cache_index += 9;
    }
    let entry = &mut cache.entries[AccCache::index(attack_bucket, cache_index, c)];

    // Diff the cached piece placement against the current board.
    const MAX_PSQ: usize = MAX_ACTIVE_PSQ + 4;
    let mut psq_add: [std::mem::MaybeUninit<*const i8>; MAX_PSQ] =
        [const { std::mem::MaybeUninit::uninit() }; MAX_PSQ];
    let mut psq_sub: [std::mem::MaybeUninit<*const i8>; MAX_PSQ] =
        [const { std::mem::MaybeUninit::uninit() }; MAX_PSQ];
    let mut n_add = 0usize;
    let mut n_sub = 0usize;
    let w_ptr = net.weights.as_ptr();
    let changed = changed_squares(&entry.pieces, &pos.board);
    if changed != 0 {
        let mut removed = changed & entry.piece_bb;
        while removed != 0 {
            let sq = pop_lsb(&mut removed);
            let idx = k6h4_make_index(
                perspective, sq, entry.pieces[sq], attack_bucket, king_bucket, mirror,
            );
            psq_sub[n_sub].write(unsafe { w_ptr.add(idx * L1) });
            n_sub += 1;
        }
        let mut added = changed & pos.pieces();
        while added != 0 {
            let sq = pop_lsb(&mut added);
            let idx = k6h4_make_index(
                perspective, sq, pos.board[sq], attack_bucket, king_bucket, mirror,
            );
            psq_add[n_add].write(unsafe { w_ptr.add(idx * L1) });
            n_add += 1;
        }
        let psq_adds =
            unsafe { std::slice::from_raw_parts(psq_add.as_ptr() as *const *const i8, n_add) };
        let psq_subs =
            unsafe { std::slice::from_raw_parts(psq_sub.as_ptr() as *const *const i8, n_sub) };
        crate::prof::count(crate::prof::REF_ROWS, (n_add + n_sub) as u64);
        simd::apply_rows_delta_inplace(&mut entry.acc, psq_adds, psq_subs);
        entry.pieces = pos.board;
        entry.piece_bb = pos.pieces();
    }

    // Combine the cached PSQ accumulation with all active threat features.
    let mut thr = [0u16; MAX_ACTIVE_THREAT];
    let nt = threat_active_indices_into(pos, perspective, mirror, &mut thr);
    let mut thr_acc: [std::mem::MaybeUninit<*const i8>; MAX_ACTIVE_THREAT] =
        [const { std::mem::MaybeUninit::uninit() }; MAX_ACTIVE_THREAT];
    let tw_ptr = net.threat_weights.as_ptr();
    for i in 0..nt {
        thr_acc[i].write(unsafe { tw_ptr.add(thr[i] as usize * L1) });
    }
    let thr_accs =
        unsafe { std::slice::from_raw_parts(thr_acc.as_ptr() as *const *const i8, nt) };
    for &r in thr_accs {
        simd::prefetch_line(r);
    }
    crate::prof::count(crate::prof::REF_ROWS, nt as u64);
    simd::apply_rows_tiled(&entry.acc, &mut out.acc[c], thr_accs, &[]);
}

/// Cached full refresh of both perspectives.
pub fn derive_full_cached(net: &K6h4Network, pos: &Position, cache: &mut AccCache) -> AccState {
    let mut out = AccState::empty();
    for c in 0..2 {
        refresh_perspective_cached_impl(&mut out, net, pos, c, cache);
    }
    out
}

/// Full refresh of both perspectives from scratch.
pub fn derive_full(net: &K6h4Network, pos: &Position) -> AccState {
    let mut out = AccState::empty();
    for c in 0..2 {
        refresh_perspective_full(&mut out, net, pos, c);
    }
    out
}

#[inline(always)]
fn forward_psq_rows(
    net: &K6h4Network,
    parent: &AccState,
    dirties: &Dirties,
    c: usize,
    out: &mut AccState,
    rows: &mut DeltaRows,
) {
    let perspective = if c == 0 { Color::White } else { Color::Black };
    let attack_bucket = parent.attack_bucket[c] as usize;
    let king_bucket = parent.bucket[c];
    let mirror = parent.mirror[c];
    out.attack_bucket[c] = parent.attack_bucket[c];
    out.bucket[c] = king_bucket;
    out.mirror[c] = mirror;
    let dp = &dirties.dirty_piece;
    let w_ptr = net.weights.as_ptr();
    let sub_from = k6h4_make_index(perspective, dp.from, dp.pc, attack_bucket, king_bucket, mirror);
    rows.push_sub(unsafe { w_ptr.add(sub_from * L1) });
    let add_to = k6h4_make_index(perspective, dp.to, dp.pc, attack_bucket, king_bucket, mirror);
    rows.push_add(unsafe { w_ptr.add(add_to * L1) });
    if dp.remove_sq != SQ_NONE {
        let rem = k6h4_make_index(
            perspective,
            dp.remove_sq,
            dp.remove_pc,
            attack_bucket,
            king_bucket,
            mirror,
        );
        rows.push_sub(unsafe { w_ptr.add(rem * L1) });
    }
}

/// Both parent sides must be computed and neither side may need a refresh.
pub(crate) fn derive_both_into(
    net: &K6h4Network,
    parent: &AccState,
    dirties: &Dirties,
    out: &mut AccState,
) {
    debug_assert_eq!(dirties.dirty_piece.requires_refresh, [false; 2]);
    let mut lists = [DeltaRows::new(), DeltaRows::new()];
    for (c, rows) in lists.iter_mut().enumerate() {
        forward_psq_rows(net, parent, dirties, c, out, rows);
    }
    let weights = net.threat_weights.as_ptr();
    for &d in &dirties.dirty_threats.data[..dirties.dirty_threats.len] {
        let attacker = dirty_pc(d);
        let from = dirty_pc_sq(d);
        let to = dirty_threatened_sq(d);
        let target = dirty_threatened_pc(d);
        for (c, side) in [Color::White, Color::Black].into_iter().enumerate() {
            let idx = threat_make_index(side, attacker, from, to, target, parent.mirror[c]) as usize;
            if idx < THREAT_DIMENSIONS {
                // The loader validates a full L1-byte row for every valid index.
                let row = unsafe { weights.add(idx * L1) };
                simd::prefetch_line(row);
                if dirty_add(d) {
                    lists[c].push_add(row);
                } else {
                    lists[c].push_sub(row);
                }
            }
        }
    }
    for (c, rows) in lists.iter().enumerate() {
        crate::prof::count(crate::prof::INC_ROWS, (rows.n_add + rows.n_sub) as u64);
        simd::apply_rows_tiled(&parent.acc[c], &mut out.acc[c], rows.adds(), rows.subs());
    }
}

/// Derives a single perspective incrementally from the parent state without
/// any refresh (the caller guarantees `requires_refresh[c]` is false).
pub fn derive_perspective_into(
    net: &K6h4Network,
    parent: &AccState,
    dirties: &Dirties,
    _pos: &Position,
    c: usize,
    out: &mut AccState,
) {
    let perspective = if c == 0 { Color::White } else { Color::Black };
    let mirror = parent.mirror[c];
    let mut rows = DeltaRows::new();
    forward_psq_rows(net, parent, dirties, c, out, &mut rows);
    let tw_ptr = net.threat_weights.as_ptr();
    for i in 0..dirties.dirty_threats.len {
        let d = dirties.dirty_threats.data[i];
        let idx = threat_make_index(
            perspective,
            dirty_pc(d),
            dirty_pc_sq(d),
            dirty_threatened_sq(d),
            dirty_threatened_pc(d),
            mirror,
        );
        if (idx as usize) >= THREAT_DIMENSIONS {
            continue;
        }
        let row = unsafe { tw_ptr.add(idx as usize * L1) };
        if dirty_add(d) {
            rows.push_add(row);
        } else {
            rows.push_sub(row);
        }
    }
    let adds = rows.adds();
    let subs = rows.subs();
    for &r in adds {
        simd::prefetch_line(r);
    }
    for &r in subs {
        simd::prefetch_line(r);
    }
    crate::prof::count(crate::prof::INC_ROWS, (rows.n_add + rows.n_sub) as u64);
    simd::apply_rows_tiled(&parent.acc[c], &mut out.acc[c], adds, subs);
}

/// Derives a single perspective incrementally backward (undoing `dirties`):
/// `newer` is the state after the move, `older` the state before it.
#[allow(clippy::too_many_arguments)]
pub fn derive_perspective_backward_into(
    net: &K6h4Network,
    newer: &AccState,
    dirties: &Dirties,
    c: usize,
    attack_bucket: usize,
    king_bucket: usize,
    mirror: bool,
    older: &mut AccState,
) {
    let perspective = if c == 0 { Color::White } else { Color::Black };
    older.attack_bucket[c] = attack_bucket as u8;
    older.bucket[c] = king_bucket;
    older.mirror[c] = mirror;
    let mut rows = DeltaRows::new();
    let dp = &dirties.dirty_piece;
    let w_ptr = net.weights.as_ptr();
    // Forward the piece moved from -> to; backward it moves to -> from and
    // the captured piece (if any) is restored.
    let sub_to = k6h4_make_index(perspective, dp.to, dp.pc, attack_bucket, king_bucket, mirror);
    rows.push_sub(unsafe { w_ptr.add(sub_to * L1) });
    let add_from = k6h4_make_index(perspective, dp.from, dp.pc, attack_bucket, king_bucket, mirror);
    rows.push_add(unsafe { w_ptr.add(add_from * L1) });
    if dp.remove_sq != SQ_NONE {
        let add_rem = k6h4_make_index(
            perspective,
            dp.remove_sq,
            dp.remove_pc,
            attack_bucket,
            king_bucket,
            mirror,
        );
        rows.push_add(unsafe { w_ptr.add(add_rem * L1) });
    }
    let tw_ptr = net.threat_weights.as_ptr();
    for i in 0..dirties.dirty_threats.len {
        let d = dirties.dirty_threats.data[i];
        let idx = threat_make_index(
            perspective,
            dirty_pc(d),
            dirty_pc_sq(d),
            dirty_threatened_sq(d),
            dirty_threatened_pc(d),
            mirror,
        );
        if (idx as usize) >= THREAT_DIMENSIONS {
            continue;
        }
        let row = unsafe { tw_ptr.add(idx as usize * L1) };
        if dirty_add(d) {
            rows.push_sub(row);
        } else {
            rows.push_add(row);
        }
    }
    let adds = rows.adds();
    let subs = rows.subs();
    for &r in adds {
        simd::prefetch_line(r);
    }
    for &r in subs {
        simd::prefetch_line(r);
    }
    crate::prof::count(crate::prof::INC_ROWS, (rows.n_add + rows.n_sub) as u64);
    simd::apply_rows_tiled(&newer.acc[c], &mut older.acc[c], adds, subs);
}

/// Derives both perspectives incrementally (used by tests / simple callers).
pub fn derive_incremental(
    net: &K6h4Network,
    parent: &AccState,
    pos: &Position,
    dirties: &Dirties,
) -> AccState {
    let mut out = AccState::empty();
    if dirties.dirty_piece.requires_refresh == [false; 2] {
        derive_both_into(net, parent, dirties, &mut out);
        return out;
    }
    for c in 0..2 {
        derive_perspective_into(net, parent, dirties, pos, c, &mut out);
    }
    out
}

/// Cached refresh of a single perspective.
pub fn refresh_perspective_cached(
    out: &mut AccState,
    net: &K6h4Network,
    pos: &Position,
    c: usize,
    cache: &mut AccCache,
) {
    refresh_perspective_cached_impl(out, net, pos, c, cache);
}

/// Evaluates a previously computed accumulator state on `pos`.
/// Returns the raw NNUE value (no PSQT, `OutputScale` removed).
pub fn evaluate_state(net: &K6h4Network, state: &AccState, pos: &Position) -> i32 {
    evaluate_with(simd::backend(),net,state,pos)
}

#[inline(always)]
pub(crate) fn evaluate_with(backend:simd::Backend,net: &K6h4Network, state: &AccState, pos: &Position) -> i32 {
    let stm = pos.side_to_move.index();
    let opp = pos.side_to_move.flip().index();
    let bucket = net.stack_index(pos);
    #[cfg(target_arch = "x86_64")]
    {
        match backend {
            simd::Backend::Vnni512 | simd::Backend::Avx512Icl => {
                return unsafe { evaluate_state_fused_avx512_vnni(net, state, bucket, stm, opp) };
            }
            simd::Backend::Avx512 => {
                return unsafe { evaluate_state_fused_avx512(net, state, bucket, stm, opp) };
            }
            simd::Backend::AvxVnni => {
                return unsafe { evaluate_state_fused_vnni(net, state, bucket, stm, opp) };
            }
            simd::Backend::Avx2 | simd::Backend::Bmi2 => {
                return unsafe { evaluate_state_fused_avx2(net, state, bucket, stm, opp) };
            }
            simd::Backend::Sse41Popcnt => {
                return unsafe { evaluate_state_fused_sse41(net, state, bucket, stm, opp) };
            }
            simd::Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend {
            simd::Backend::ArmV8DotProd => {
                return unsafe { evaluate_state_fused_neon_dot(net, state, bucket, stm, opp) };
            }
            simd::Backend::ArmV8 => {
                return unsafe { evaluate_state_fused_neon(net, state, bucket, stm, opp) };
            }
            _ => {}
        }
    }
    let mut transformed = [0u8; L1];
    simd::transform_perspective(&state.acc[stm], &mut transformed, 0);
    simd::transform_perspective(&state.acc[opp], &mut transformed, 1);
    let (positional, _) = net.stacks[bucket].propagate(&transformed);
    positional
}

/// Transforms both perspectives into `transformed` (1024 sequential bytes) and
/// records a bitset of non-zero 4-byte chunks (`bitset`, 256 bits). This mirrors
/// the reference two-phase feature-transform / sparse fc_0 design.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transform_both_avx2(
    state: &AccState,
    stm: usize,
    opp: usize,
    transformed: &mut [u8; 1024],
    bitset: &mut [u8; 32],
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi16(255);
    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let base = persp_idx * 512;
        let mut j = 0usize;
        while j < 512 {
            let x0 = _mm256_loadu_si256(acc_src.as_ptr().add(j) as *const __m256i);
            let y0 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 512) as *const __m256i);
            let x1 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 16) as *const __m256i);
            let y1 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 16 + 512) as *const __m256i);
            let lo0 = _mm256_slli_epi16(_mm256_max_epi16(_mm256_min_epi16(x0, maxv), zero), 7);
            let hi0 = _mm256_min_epi16(y0, maxv);
            let lo1 = _mm256_slli_epi16(_mm256_max_epi16(_mm256_min_epi16(x1, maxv), zero), 7);
            let hi1 = _mm256_min_epi16(y1, maxv);
            let pa = _mm256_mulhi_epi16(lo0, hi0);
            let pb = _mm256_mulhi_epi16(lo1, hi1);
            let packed = _mm256_packus_epi16(pa, pb);
            let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm256_storeu_si256(transformed.as_mut_ptr().add(base + j) as *mut __m256i, ordered);
            bitset[(base + j) / 32] =
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(ordered, zero))) as u8;
            j += 32;
        }
    }
}

/// Sparse fc_0 + feature transform, AVX-VNNI variant (two accumulator banks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn evaluate_state_fused_vnni(
    net: &K6h4Network,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc_ptr = stack.fc0_c.as_ptr();
    let mut transformed = [0u8; 1024];
    let mut bitset = [0u8; 32];
    transform_both_avx2(state, stm, opp, &mut transformed, &mut bitset);

    let tptr = transformed.as_ptr();
    let zero = _mm256_setzero_si256();
    let mut a0 = zero;
    let mut a1 = zero;
    let mut a2 = zero;
    let mut a3 = zero;
    let mut b0 = zero;
    let mut b1 = zero;
    let mut b2 = zero;
    let mut b3 = zero;
    for k in 0..4usize {
        let mut bits = (bitset.as_ptr().add(k * 8) as *const u64).read_unaligned();
        let base_chunk = k * 64;
        while bits != 0 {
            let i0 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in0 = _mm256_set1_epi32(tptr.add((base_chunk + i0) * 4).cast::<i32>().read_unaligned());
            let w0 = fc_ptr.add((base_chunk + i0) * 128);
            if bits == 0 {
                a0 = _mm256_dpbusd_avx_epi32(a0, in0, _mm256_loadu_si256(w0 as *const __m256i));
                a1 =
                    _mm256_dpbusd_avx_epi32(a1, in0, _mm256_loadu_si256(w0.add(32) as *const __m256i));
                a2 =
                    _mm256_dpbusd_avx_epi32(a2, in0, _mm256_loadu_si256(w0.add(64) as *const __m256i));
                a3 =
                    _mm256_dpbusd_avx_epi32(a3, in0, _mm256_loadu_si256(w0.add(96) as *const __m256i));
                break;
            }
            let i1 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in1 = _mm256_set1_epi32(tptr.add((base_chunk + i1) * 4).cast::<i32>().read_unaligned());
            let w1 = fc_ptr.add((base_chunk + i1) * 128);
            a0 = _mm256_dpbusd_avx_epi32(a0, in0, _mm256_loadu_si256(w0 as *const __m256i));
            a1 = _mm256_dpbusd_avx_epi32(a1, in0, _mm256_loadu_si256(w0.add(32) as *const __m256i));
            a2 = _mm256_dpbusd_avx_epi32(a2, in0, _mm256_loadu_si256(w0.add(64) as *const __m256i));
            a3 = _mm256_dpbusd_avx_epi32(a3, in0, _mm256_loadu_si256(w0.add(96) as *const __m256i));
            b0 = _mm256_dpbusd_avx_epi32(b0, in1, _mm256_loadu_si256(w1 as *const __m256i));
            b1 = _mm256_dpbusd_avx_epi32(b1, in1, _mm256_loadu_si256(w1.add(32) as *const __m256i));
            b2 = _mm256_dpbusd_avx_epi32(b2, in1, _mm256_loadu_si256(w1.add(64) as *const __m256i));
            b3 = _mm256_dpbusd_avx_epi32(b3, in1, _mm256_loadu_si256(w1.add(96) as *const __m256i));
        }
    }
    a0 = _mm256_add_epi32(a0, b0);
    a1 = _mm256_add_epi32(a1, b1);
    a2 = _mm256_add_epi32(a2, b2);
    a3 = _mm256_add_epi32(a3, b3);
    finish_fc0_vnni(stack, a0, a1, a2, a3)
}

/// Sparse fc_0 + feature transform, AVX2 (no VNNI) variant.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn evaluate_state_fused_avx2(
    net: &K6h4Network,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc_ptr = stack.fc0_c.as_ptr();
    let mut transformed = [0u8; 1024];
    let mut bitset = [0u8; 32];
    transform_both_avx2(state, stm, opp, &mut transformed, &mut bitset);

    let tptr = transformed.as_ptr();
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut a2 = zero;
    let mut a3 = zero;
    let mut b0 = zero;
    let mut b1 = zero;
    let mut b2 = zero;
    let mut b3 = zero;
    for k in 0..4usize {
        let mut bits = (bitset.as_ptr().add(k * 8) as *const u64).read_unaligned();
        let base_chunk = k * 64;
        while bits != 0 {
            let i0 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in0 = _mm256_set1_epi32(tptr.add((base_chunk + i0) * 4).cast::<i32>().read_unaligned());
            let w0 = fc_ptr.add((base_chunk + i0) * 128);
            if bits == 0 {
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0 as *const __m256i)),
                        ones,
                    ),
                );
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0.add(32) as *const __m256i)),
                        ones,
                    ),
                );
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0.add(64) as *const __m256i)),
                        ones,
                    ),
                );
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0.add(96) as *const __m256i)),
                        ones,
                    ),
                );
                break;
            }
            let i1 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in1 = _mm256_set1_epi32(tptr.add((base_chunk + i1) * 4).cast::<i32>().read_unaligned());
            let w1 = fc_ptr.add((base_chunk + i1) * 128);
            a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0 as *const __m256i)),
                    ones,
                ),
            );
            a1 = _mm256_add_epi32(
                a1,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0.add(32) as *const __m256i)),
                    ones,
                ),
            );
            a2 = _mm256_add_epi32(
                a2,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0.add(64) as *const __m256i)),
                    ones,
                ),
            );
            a3 = _mm256_add_epi32(
                a3,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in0, _mm256_loadu_si256(w0.add(96) as *const __m256i)),
                    ones,
                ),
            );
            b0 = _mm256_add_epi32(
                b0,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in1, _mm256_loadu_si256(w1 as *const __m256i)),
                    ones,
                ),
            );
            b1 = _mm256_add_epi32(
                b1,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in1, _mm256_loadu_si256(w1.add(32) as *const __m256i)),
                    ones,
                ),
            );
            b2 = _mm256_add_epi32(
                b2,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in1, _mm256_loadu_si256(w1.add(64) as *const __m256i)),
                    ones,
                ),
            );
            b3 = _mm256_add_epi32(
                b3,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(in1, _mm256_loadu_si256(w1.add(96) as *const __m256i)),
                    ones,
                ),
            );
        }
    }
    a0 = _mm256_add_epi32(a0, b0);
    a1 = _mm256_add_epi32(a1, b1);
    a2 = _mm256_add_epi32(a2, b2);
    a3 = _mm256_add_epi32(a3, b3);
    finish_fc0(stack, a0, a1, a2, a3)
}

/// Feature transform for AVX-512 (two 512-bit registers at a time -> 64
/// sequential output bytes; 16-bit chunk-nonzero mask per 64 bytes).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn transform_both_avx512(
    state: &AccState,
    stm: usize,
    opp: usize,
    transformed: &mut [u8; 1024],
    bitset: &mut [u8; 32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let maxv = _mm512_set1_epi16(255);
    let idx = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let base = persp_idx * 512;
        let mut j = 0usize;
        while j < 512 {
            let x0 = _mm512_loadu_si512(acc_src.as_ptr().add(j) as *const __m512i);
            let y0 = _mm512_loadu_si512(acc_src.as_ptr().add(j + 512) as *const __m512i);
            let x1 = _mm512_loadu_si512(acc_src.as_ptr().add(j + 32) as *const __m512i);
            let y1 = _mm512_loadu_si512(acc_src.as_ptr().add(j + 32 + 512) as *const __m512i);
            let lo0 = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(x0, maxv), zero), 7);
            let hi0 = _mm512_min_epi16(y0, maxv);
            let lo1 = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(x1, maxv), zero), 7);
            let hi1 = _mm512_min_epi16(y1, maxv);
            let pa = _mm512_mulhi_epi16(lo0, hi0);
            let pb = _mm512_mulhi_epi16(lo1, hi1);
            let packed = _mm512_packus_epi16(pa, pb);
            let ordered = _mm512_permutexvar_epi64(idx, packed);
            _mm512_storeu_si512(transformed.as_mut_ptr().add(base + j) as *mut __m512i, ordered);
            let mask = _mm512_cmpgt_epi32_mask(ordered, zero) as u16;
            let bi = (base + j) / 32;
            bitset[bi] = mask as u8;
            bitset[bi + 1] = (mask >> 8) as u8;
            j += 64;
        }
    }
}

/// Sparse fc_0 + feature transform, AVX-512 VNNI variant (three accumulator banks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn evaluate_state_fused_avx512_vnni(
    net: &K6h4Network,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc_ptr = stack.fc0_c.as_ptr();
    let mut transformed = [0u8; 1024];
    let mut bitset = [0u8; 32];
    transform_both_avx512(state, stm, opp, &mut transformed, &mut bitset);

    let tptr = transformed.as_ptr();
    let zero = _mm512_setzero_si512();
    let mut a0 = zero;
    let mut a1 = zero;
    let mut b0 = zero;
    let mut b1 = zero;
    let mut c0 = zero;
    let mut c1 = zero;
    for k in 0..4usize {
        let mut bits = (bitset.as_ptr().add(k * 8) as *const u64).read_unaligned();
        let base_chunk = k * 64;
        while bits != 0 {
            let i0 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in0 = _mm512_set1_epi32(tptr.add((base_chunk + i0) * 4).cast::<i32>().read_unaligned());
            let w0 = fc_ptr.add((base_chunk + i0) * 128);
            if bits == 0 {
                a0 = _mm512_dpbusd_epi32(a0, in0, _mm512_loadu_si512(w0 as *const __m512i));
                a1 = _mm512_dpbusd_epi32(a1, in0, _mm512_loadu_si512(w0.add(64) as *const __m512i));
                break;
            }
            let i1 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in1 = _mm512_set1_epi32(tptr.add((base_chunk + i1) * 4).cast::<i32>().read_unaligned());
            let w1 = fc_ptr.add((base_chunk + i1) * 128);
            if bits == 0 {
                a0 = _mm512_dpbusd_epi32(a0, in0, _mm512_loadu_si512(w0 as *const __m512i));
                a1 = _mm512_dpbusd_epi32(a1, in0, _mm512_loadu_si512(w0.add(64) as *const __m512i));
                b0 = _mm512_dpbusd_epi32(b0, in1, _mm512_loadu_si512(w1 as *const __m512i));
                b1 = _mm512_dpbusd_epi32(b1, in1, _mm512_loadu_si512(w1.add(64) as *const __m512i));
                break;
            }
            let i2 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in2 = _mm512_set1_epi32(tptr.add((base_chunk + i2) * 4).cast::<i32>().read_unaligned());
            let w2 = fc_ptr.add((base_chunk + i2) * 128);
            a0 = _mm512_dpbusd_epi32(a0, in0, _mm512_loadu_si512(w0 as *const __m512i));
            a1 = _mm512_dpbusd_epi32(a1, in0, _mm512_loadu_si512(w0.add(64) as *const __m512i));
            b0 = _mm512_dpbusd_epi32(b0, in1, _mm512_loadu_si512(w1 as *const __m512i));
            b1 = _mm512_dpbusd_epi32(b1, in1, _mm512_loadu_si512(w1.add(64) as *const __m512i));
            c0 = _mm512_dpbusd_epi32(c0, in2, _mm512_loadu_si512(w2 as *const __m512i));
            c1 = _mm512_dpbusd_epi32(c1, in2, _mm512_loadu_si512(w2.add(64) as *const __m512i));
        }
    }
    a0 = _mm512_add_epi32(_mm512_add_epi32(a0, b0), c0);
    a1 = _mm512_add_epi32(_mm512_add_epi32(a1, b1), c1);
    finish_fc0_avx512_vnni_impl(stack, a0, a1)
}

/// Sparse fc_0 + feature transform, AVX-512BW variant (no VNNI).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn evaluate_state_fused_avx512(
    net: &K6h4Network,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc_ptr = stack.fc0_c.as_ptr();
    let mut transformed = [0u8; 1024];
    let mut bitset = [0u8; 32];
    transform_both_avx512(state, stm, opp, &mut transformed, &mut bitset);

    let tptr = transformed.as_ptr();
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi16(1);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut b0 = zero;
    let mut b1 = zero;
    for k in 0..4usize {
        let mut bits = (bitset.as_ptr().add(k * 8) as *const u64).read_unaligned();
        let base_chunk = k * 64;
        while bits != 0 {
            let i0 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in0 = _mm512_set1_epi32(tptr.add((base_chunk + i0) * 4).cast::<i32>().read_unaligned());
            let w0 = fc_ptr.add((base_chunk + i0) * 128);
            if bits == 0 {
                a0 = _mm512_add_epi32(
                    a0,
                    _mm512_madd_epi16(
                        _mm512_maddubs_epi16(in0, _mm512_loadu_si512(w0 as *const __m512i)),
                        ones,
                    ),
                );
                a1 = _mm512_add_epi32(
                    a1,
                    _mm512_madd_epi16(
                        _mm512_maddubs_epi16(in0, _mm512_loadu_si512(w0.add(64) as *const __m512i)),
                        ones,
                    ),
                );
                break;
            }
            let i1 = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let in1 = _mm512_set1_epi32(tptr.add((base_chunk + i1) * 4).cast::<i32>().read_unaligned());
            let w1 = fc_ptr.add((base_chunk + i1) * 128);
            a0 = _mm512_add_epi32(
                a0,
                _mm512_madd_epi16(
                    _mm512_maddubs_epi16(in0, _mm512_loadu_si512(w0 as *const __m512i)),
                    ones,
                ),
            );
            a1 = _mm512_add_epi32(
                a1,
                _mm512_madd_epi16(
                    _mm512_maddubs_epi16(in0, _mm512_loadu_si512(w0.add(64) as *const __m512i)),
                    ones,
                ),
            );
            b0 = _mm512_add_epi32(
                b0,
                _mm512_madd_epi16(
                    _mm512_maddubs_epi16(in1, _mm512_loadu_si512(w1 as *const __m512i)),
                    ones,
                ),
            );
            b1 = _mm512_add_epi32(
                b1,
                _mm512_madd_epi16(
                    _mm512_maddubs_epi16(in1, _mm512_loadu_si512(w1.add(64) as *const __m512i)),
                    ones,
                ),
            );
        }
    }
    a0 = _mm512_add_epi32(a0, b0);
    a1 = _mm512_add_epi32(a1, b1);
    finish_fc0_avx512(stack, a0, a1)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn finish_fc0_avx512_vnni_impl(
    stack: &Stack,
    a0: std::arch::x86_64::__m512i,
    a1: std::arch::x86_64::__m512i,
) -> i32 {
    use std::arch::x86_64::*;
    let mut fc0_out = [0i32; L2];
    _mm512_storeu_si512(fc0_out.as_mut_ptr() as *mut __m512i, a0);
    _mm512_storeu_si512(fc0_out.as_mut_ptr().add(16) as *mut __m512i, a1);
    for j in 0..L2 {
        fc0_out[j] = fc0_out[j].wrapping_add(stack.fc0_bias[j]);
    }
    let fwd = simd::propagate_fc1_fc2_avx512_vnni(
        &fc0_out,
        &stack.fc1_weights,
        &stack.fc1_bias,
        &stack.fc2_weights,
        stack.fc2_bias,
    );
    scale_output(fwd)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn finish_fc0_avx512(
    stack: &Stack,
    a0: std::arch::x86_64::__m512i,
    a1: std::arch::x86_64::__m512i,
) -> i32 {
    use std::arch::x86_64::*;
    let mut fc0_out = [0i32; L2];
    _mm512_storeu_si512(fc0_out.as_mut_ptr() as *mut __m512i, a0);
    _mm512_storeu_si512(fc0_out.as_mut_ptr().add(16) as *mut __m512i, a1);
    for j in 0..L2 {
        fc0_out[j] = fc0_out[j].wrapping_add(stack.fc0_bias[j]);
    }
    let fwd = simd::propagate_fc1_fc2_avx512(
        &fc0_out,
        &stack.fc1_weights,
        &stack.fc1_bias,
        &stack.fc2_weights,
        stack.fc2_bias,
    );
    scale_output(fwd)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn finish_fc0_vnni(
    stack: &Stack,
    a0: std::arch::x86_64::__m256i,
    a1: std::arch::x86_64::__m256i,
    a2: std::arch::x86_64::__m256i,
    a3: std::arch::x86_64::__m256i,
) -> i32 {
    use std::arch::x86_64::*;
    let mut fc0_out = [0i32; L2];
    _mm256_storeu_si256(fc0_out.as_mut_ptr() as *mut __m256i, a0);
    _mm256_storeu_si256(fc0_out.as_mut_ptr().add(8) as *mut __m256i, a1);
    _mm256_storeu_si256(fc0_out.as_mut_ptr().add(16) as *mut __m256i, a2);
    _mm256_storeu_si256(fc0_out.as_mut_ptr().add(24) as *mut __m256i, a3);
    for j in 0..L2 {
        fc0_out[j] = fc0_out[j].wrapping_add(stack.fc0_bias[j]);
    }
    let fwd = simd::propagate_packed_vnni(
        &fc0_out,
        &stack.fc1_chunks,
        &stack.fc1_bias,
        &stack.fc2_weights,
        stack.fc2_bias,
    );
    scale_output(fwd)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn finish_fc0(
    stack: &Stack,
    a0: std::arch::x86_64::__m256i,
    a1: std::arch::x86_64::__m256i,
    a2: std::arch::x86_64::__m256i,
    a3: std::arch::x86_64::__m256i,
) -> i32 {
    use std::arch::x86_64::*;
    let mut fc0_out = [0i32; L2];
    _mm256_storeu_si256(fc0_out.as_mut_ptr() as *mut __m256i, a0);
    _mm256_storeu_si256(fc0_out.as_mut_ptr().add(8) as *mut __m256i, a1);
    _mm256_storeu_si256(fc0_out.as_mut_ptr().add(16) as *mut __m256i, a2);
    _mm256_storeu_si256(fc0_out.as_mut_ptr().add(24) as *mut __m256i, a3);
    for j in 0..L2 {
        fc0_out[j] = fc0_out[j].wrapping_add(stack.fc0_bias[j]);
    }
    let fwd = simd::propagate_fc1_fc2_avx2(
        &fc0_out,
        &stack.fc1_weights,
        &stack.fc1_bias,
        &stack.fc2_weights,
        stack.fc2_bias,
    );
    scale_output(fwd)
}

/// Fused feature-transform + sparse fc_0 kernel (SSE4.1 / SSSE3).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn evaluate_state_fused_sse41(
    net: &K6h4Network,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc0_c = stack.fc0_c.as_ptr();
    let zero = _mm_setzero_si128();
    let maxv = _mm_set1_epi16(255);
    let ones = _mm_set1_epi16(1);
    let mut a = [_mm_setzero_si128(); 8];
    let mut blk = [0u8; 16];

    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let offset = 512 * persp_idx;
        let mut j = 0usize;
        while j < 512 {
            let x0 = _mm_loadu_si128(acc_src.as_ptr().add(j) as *const __m128i);
            let y0 = _mm_loadu_si128(acc_src.as_ptr().add(j + 512) as *const __m128i);
            let x1 = _mm_loadu_si128(acc_src.as_ptr().add(j + 8) as *const __m128i);
            let y1 = _mm_loadu_si128(acc_src.as_ptr().add(j + 8 + 512) as *const __m128i);
            let x0 = _mm_min_epi16(_mm_max_epi16(x0, zero), maxv);
            let y0 = _mm_min_epi16(_mm_max_epi16(y0, zero), maxv);
            let x1 = _mm_min_epi16(_mm_max_epi16(x1, zero), maxv);
            let y1 = _mm_min_epi16(_mm_max_epi16(y1, zero), maxv);
            let q0 = _mm_srli_epi16::<9>(_mm_mullo_epi16(x0, y0));
            let q1 = _mm_srli_epi16::<9>(_mm_mullo_epi16(x1, y1));
            let packed = _mm_packus_epi16(q0, q1);
            let z = _mm_movemask_epi8(_mm_cmpeq_epi8(packed, zero)) as u32;
            let nz = !z & 0xFFFF;
            let mut cmask = (nz | (nz >> 1) | (nz >> 2) | (nz >> 3)) & 0x1111;
            if cmask != 0 {
                _mm_storeu_si128(blk.as_mut_ptr() as *mut __m128i, packed);
                let base_chunk = (offset + j) / 4;
                while cmask != 0 {
                    let b = cmask.trailing_zeros() as usize;
                    cmask &= cmask - 1;
                    let x = u32::from_le_bytes([blk[b], blk[b + 1], blk[b + 2], blk[b + 3]]) as i32;
                    let xv = _mm_set1_epi32(x);
                    let w = fc0_c.add((base_chunk + (b >> 2)) * 128);
                    for g in 0..8 {
                        let wv = _mm_loadu_si128(w.add(g * 16) as *const __m128i);
                        let p = _mm_maddubs_epi16(xv, wv);
                        a[g] = _mm_add_epi32(a[g], _mm_madd_epi16(p, ones));
                    }
                }
            }
            j += 16;
        }
    }
    finish_fc0_sse(stack, a)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn finish_fc0_sse(stack: &Stack, a: [std::arch::x86_64::__m128i; 8]) -> i32 {
    use std::arch::x86_64::*;
    let mut fc0_out = [0i32; L2];
    for g in 0..8 {
        _mm_storeu_si128(fc0_out.as_mut_ptr().add(g * 4) as *mut __m128i, a[g]);
    }
    for j in 0..L2 {
        fc0_out[j] = fc0_out[j].wrapping_add(stack.fc0_bias[j]);
    }
    let (positional, _) = stack.propagate_from_fc0(&fc0_out);
    positional
}

/// Fused feature-transform + sparse fc_0 kernel (ARMv8 NEON).
#[cfg(target_arch = "aarch64")]
unsafe fn evaluate_state_fused_neon(
    net: &K6h4Network,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::aarch64::*;
    let stack = &net.stacks[bucket];
    let fc0_c = stack.fc0_c.as_ptr();
    let zero = vdupq_n_s16(0);
    let maxv = vdupq_n_s16(255);
    let mut a = [vdupq_n_s32(0); 8];
    let mut blk = [0u8; 16];

    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let offset = 512 * persp_idx;
        let mut j = 0usize;
        while j < 512 {
            let x0 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j)), zero), maxv);
            let x1 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j + 8)), zero), maxv);
            let y0 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j + 512)), zero), maxv);
            let y1 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j + 8 + 512)), zero), maxv);
            let q0 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x0, y0)));
            let q1 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x1, y1)));
            let packed = vcombine_u8(vqmovn_u16(q0), vqmovn_u16(q1));
            vst1q_u8(blk.as_mut_ptr(), packed);
            let base_chunk = (offset + j) / 4;
            for c in 0..4usize {
                if blk[c * 4] | blk[c * 4 + 1] | blk[c * 4 + 2] | blk[c * 4 + 3] == 0 {
                    continue;
                }
                let x = u32::from_le_bytes([
                    blk[c * 4],
                    blk[c * 4 + 1],
                    blk[c * 4 + 2],
                    blk[c * 4 + 3],
                ]);
                let xv = vreinterpretq_s8_u8(vreinterpretq_u8_u32(vdupq_n_u32(x)));
                let xlo = vget_low_s8(xv);
                let xhi = vget_high_s8(xv);
                let w = fc0_c.add((base_chunk + c) * 128);
                for g in 0..8 {
                    let wv = vld1q_s8(w.add(g * 16));
                    let plo = vmull_s8(xlo, vget_low_s8(wv));
                    let phi = vmull_s8(xhi, vget_high_s8(wv));
                    let slo = vpaddlq_s16(plo);
                    let shi = vpaddlq_s16(phi);
                    let o01 = vpadd_s32(vget_low_s32(slo), vget_high_s32(slo));
                    let o23 = vpadd_s32(vget_low_s32(shi), vget_high_s32(shi));
                    a[g] = vaddq_s32(a[g], vcombine_s32(o01, o23));
                }
            }
            j += 16;
        }
    }
    finish_fc0_neon(stack, a)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn finish_fc0_neon(stack: &Stack, a: [std::arch::aarch64::int32x4_t; 8]) -> i32 {
    use std::arch::aarch64::*;
    let mut fc0_out = [0i32; L2];
    for g in 0..8 {
        vst1q_s32(fc0_out.as_mut_ptr().add(g * 4), a[g]);
    }
    for j in 0..L2 {
        fc0_out[j] = fc0_out[j].wrapping_add(stack.fc0_bias[j]);
    }
    let (positional, _) = stack.propagate_from_fc0(&fc0_out);
    positional
}

/// Fused feature-transform + sparse fc_0 kernel (ARMv8.2 NEON dotprod).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn evaluate_state_fused_neon_dot(
    net: &K6h4Network,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::aarch64::*;
    let stack = &net.stacks[bucket];
    let fc0_c = stack.fc0_c.as_ptr();
    let zero = vdupq_n_s16(0);
    let maxv = vdupq_n_s16(255);
    let mut a = [vdupq_n_s32(0); 8];
    let mut blk = [0u8; 16];

    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let offset = 512 * persp_idx;
        let mut j = 0usize;
        while j < 512 {
            let x0 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j)), zero), maxv);
            let x1 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j + 8)), zero), maxv);
            let y0 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j + 512)), zero), maxv);
            let y1 = vminq_s16(vmaxq_s16(vld1q_s16(acc_src.as_ptr().add(j + 8 + 512)), zero), maxv);
            let q0 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x0, y0)));
            let q1 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x1, y1)));
            let packed = vcombine_u8(vqmovn_u16(q0), vqmovn_u16(q1));
            vst1q_u8(blk.as_mut_ptr(), packed);
            let base_chunk = (offset + j) / 4;
            for c in 0..4usize {
                if blk[c * 4] | blk[c * 4 + 1] | blk[c * 4 + 2] | blk[c * 4 + 3] == 0 {
                    continue;
                }
                let x = u32::from_le_bytes([
                    blk[c * 4],
                    blk[c * 4 + 1],
                    blk[c * 4 + 2],
                    blk[c * 4 + 3],
                ]);
                let xv = vreinterpretq_s8_u8(vreinterpretq_u8_u32(vdupq_n_u32(x)));
                let w = fc0_c.add((base_chunk + c) * 128);
                for g in 0..8 {
                    let wv = vld1q_s8(w.add(g * 16));
                    a[g] = simd::dot_i8x16_s32(a[g], xv, wv);
                }
            }
            j += 16;
        }
    }
    finish_fc0_neon(stack, a)
}

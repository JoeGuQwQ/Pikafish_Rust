//! Legacy NNUE architecture: HalfKAv2_hm (24 buckets) + FullThreats, 16 layer stacks,
//! LEB128-compressed feature-transformer tables, `OutputScale = 16`.
//!
//! This is the architecture of the default `pikafish.nnue` shipped with the baseline.

use crate::bitboard::pop_lsb;
use crate::eval::nnue::features::*;
use crate::types::{dirty_add, dirty_pc, dirty_pc_sq, dirty_threatened_pc, dirty_threatened_sq, Dirties};
use crate::eval::nnue::simd;
use crate::position::Position;
use crate::types::*;

pub const L1: usize = 1024;
pub const L2: usize = 32;
pub const L3: usize = 32;
pub const PSQT_BUCKETS: usize = 16;
pub const LAYER_STACKS: usize = 16;

pub const VERSION: u32 = 0x6A44_8AFA;
pub const WEIGHT_SCALE_BITS: i32 = 6;
pub const OUTPUT_SCALE: i32 = 16;
pub const FT_MAX_VAL: i32 = 255;
pub const HIDDEN_ONE_VAL: i64 = 128;

pub const THREAT_WEIGHT_SIZE: usize = THREAT_DIMENSIONS * L1;
pub const THREAT_PSQT_WEIGHT_SIZE: usize = THREAT_DIMENSIONS * PSQT_BUCKETS;
pub const WEIGHT_ARRAY_SIZE: usize = PSQ_DIMENSIONS * L1;
pub const PSQT_WEIGHT_ARRAY_SIZE: usize = PSQ_DIMENSIONS * PSQT_BUCKETS;

const LEB_MAGIC: &[u8; 17] = b"COMPRESSED_LEB128";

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

pub const FT_HASH: u32 = combine_hash(&[FULL_THREATS_HASH, HALFKA_HASH]) ^ ((L1 * 2) as u32);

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

pub const NETWORK_HASH: u32 = FT_HASH ^ ARCH_HASH;

const _: () = {
    // Values computed from the baseline reference; verified against the shipped net.
    assert!(FT_HASH == 0x23f4_7eb0);
    assert!(ARCH_HASH == 0x6333_7116);
    assert!(NETWORK_HASH == 0x40c7_0fa6);
};

#[derive(Clone)]
pub struct LegacyStack {
    /// fc_0 bias (32 outputs).
    pub fc0_bias: [i32; L2],
    /// fc_0 weights in chunk layout `[chunk of 4 inputs][32 outputs][4 inputs]`
    /// (i8), used by the sparse AVX2/VNNI kernel (32 KB per stack).
    pub fc0_c: Vec<i8>, // L1 * L2
    /// fc_1: 64 inputs -> 32 outputs, row-major `[out][in]`, each row 64 bytes.
    pub fc1_bias: [i32; L3],
    pub fc1_weights: Vec<i8>, // L3 * (L2 * 2)
    /// fc_2: 128 inputs -> 1 output.
    pub fc2_bias: i32,
    pub fc2_weights: Vec<i8>, // L2 * 2 + L3 * 2
}

/// Registry entry: claims files whose header carries the legacy version and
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
    let net = LegacyNetwork::parse(raw)
        .map_err(|e| crate::eval::nnue::NetError(e.0))?;
    Ok(Some((
        crate::eval::nnue::NetworkKind::Legacy(net),
        crate::eval::nnue::ArchitectureKind::LegacyHalfKaFullThreats,
    )))
}

#[derive(Clone)]
pub struct LegacyNetwork {
    pub biases: Vec<i16>,                // L1
    pub weights: Vec<i8>,                // PSQ_DIMENSIONS * L1 (psq)
    pub threat_weights: Vec<i8>,         // THREAT_DIMENSIONS * L1
    pub psqt_weights: Vec<i32>,          // PSQ_DIMENSIONS * PSQT_BUCKETS
    pub threat_psqt_weights: Vec<i32>,   // THREAT_DIMENSIONS * PSQT_BUCKETS
    pub stacks: Vec<LegacyStack>,        // LAYER_STACKS
}

impl LegacyNetwork {
    /// Number of bytes for the feature-transformer section.
    pub const FT_BYTES: usize = 0;

    /// Parses an already-decompressed legacy network. All lengths and hashes
    /// are validated; trailing bytes are rejected.
    pub fn parse(raw: &[u8]) -> Result<LegacyNetwork, NetError> {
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
                "network hash {:#010x} does not match the legacy architecture ({:#010x})",
                hash, NETWORK_HASH
            ));
        }
        let desc_size = r.u32()? as usize;
        if desc_size > 4096 {
            return net_err("network description too large");
        }
        r.skip(desc_size)?;

        let ft_hash = r.u32()?;
        if ft_hash != FT_HASH {
            return net_err(format!(
                "feature transformer hash {:#010x} mismatch (expected {:#010x})",
                ft_hash, FT_HASH
            ));
        }

        // 1. FT biases (i16, LEB128)
        let biases_raw = r.leb128_section(L1)?;
        let mut biases = Vec::with_capacity(L1);
        for v in biases_raw {
            biases.push(v as i16);
        }

        // 2. threatWeights (raw i8)
        let threat_weights = r.i8_vec(THREAT_WEIGHT_SIZE)?;

        // 3. threatPsqtWeights (i32, LEB128)
        let threat_psqt_raw = r.leb128_section(THREAT_PSQT_WEIGHT_SIZE)?;
        let threat_psqt_weights: Vec<i32> = threat_psqt_raw;

        // 4. weights (raw i8)
        let weights = r.i8_vec(WEIGHT_ARRAY_SIZE)?;

        // 5. psqtWeights (i32, LEB128)
        let psqt_weights = r.leb128_section(PSQT_WEIGHT_ARRAY_SIZE)?;

        // 6. layer stacks
        let mut stacks = Vec::with_capacity(LAYER_STACKS);
        for i in 0..LAYER_STACKS {
            let stack_hash = r.u32()?;
            if stack_hash != ARCH_HASH {
                return net_err(format!(
                    "layer stack {} has hash {:#010x}, expected {:#010x}",
                    i, stack_hash, ARCH_HASH
                ));
            }
            let mut fc0_bias = [0i32; L2];
            for b in fc0_bias.iter_mut() {
                *b = r.i32()?;
            }
            let fc0_weights = r.i8_vec(L2 * L1)?;
            let mut fc0_c = vec![0i8; L1 * L2];
            for j in 0..L2 {
                for i in 0..L1 {
                    let c = i / 4;
                    let k = i % 4;
                    fc0_c[c * 128 + j * 4 + k] = fc0_weights[j * L1 + i];
                }
            }
            let mut fc1_bias = [0i32; L3];
            for b in fc1_bias.iter_mut() {
                *b = r.i32()?;
            }
            let fc1_weights = r.i8_vec(L3 * (L2 * 2))?;
            let fc2_bias = r.i32()?;
            let fc2_weights = r.i8_vec(L2 * 2 + L3 * 2)?;
            stacks.push(LegacyStack {
                fc0_bias,
                fc0_c,
                fc1_bias,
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
        Ok(LegacyNetwork {
            biases,
            weights,
            threat_weights,
            psqt_weights,
            threat_psqt_weights,
            stacks,
        })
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
    /// Reads a `COMPRESSED_LEB128` section decoding exactly `count` signed values.
    fn leb128_section(&mut self, count: usize) -> Result<Vec<i32>, NetError> {
        if self.remaining() < LEB_MAGIC.len() + 4 {
            return net_err("network file truncated in LEB128 header");
        }
        if &self.data[self.pos..self.pos + LEB_MAGIC.len()] != LEB_MAGIC {
            return net_err("missing COMPRESSED_LEB128 marker");
        }
        self.pos += LEB_MAGIC.len();
        let bytes_left = self.u32()? as usize;
        if self.remaining() < bytes_left {
            return net_err("network file truncated in LEB128 section");
        }
        let section = &self.data[self.pos..self.pos + bytes_left];
        self.pos += bytes_left;
        decode_leb128(section, count)
    }
}

/// Signed LEB128 decoding exactly as performed by the reference reader.
fn decode_leb128(data: &[u8], count: usize) -> Result<Vec<i32>, NetError> {
    let mut out = Vec::with_capacity(count);
    let mut i = 0usize;
    let mut result = 0u32;
    let mut shift: u32 = 0;
    while out.len() < count {
        if i >= data.len() {
            return net_err("truncated LEB128 data");
        }
        let byte = data[i];
        i += 1;
        result |= ((byte & 0x7f) as u32) << (shift % 32);
        shift += 7;
        if byte & 0x80 == 0 {
            let v = if shift >= 32 || (byte & 0x40) == 0 {
                result
            } else {
                result | !((1u32 << shift) - 1)
            };
            out.push(v as i32);
            result = 0;
            shift = 0;
        }
    }
    if i != data.len() {
        return net_err("LEB128 section has leftover bytes");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Accumulator & evaluation
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Accumulator {
    pub acc: [[i16; L1]; 2],
    pub psqt: [[i32; PSQT_BUCKETS]; 2],
}

impl Accumulator {
    pub fn new(net: &LegacyNetwork) -> Accumulator {
        let mut a = Accumulator {
            acc: [[0i16; L1]; 2],
            psqt: [[0i32; PSQT_BUCKETS]; 2],
        };
        for c in 0..2 {
            a.acc[c].copy_from_slice(&net.biases);
        }
        a
    }

    /// Rebuilds the full accumulator from scratch (reference path for validation).
    pub fn refresh(&mut self, net: &LegacyNetwork, pos: &Position) {
        for c in 0..2 {
            self.acc[c].copy_from_slice(&net.biases);
            self.psqt[c] = [0; PSQT_BUCKETS];
            let perspective = if c == 0 { Color::White } else { Color::Black };
            let (bucket, mirror) = halfka_feature_bucket(pos, perspective);

            let mut b = pos.pieces();
            while b != 0 {
                let s = pop_lsb(&mut b);
                let pc = pos.piece_on(s);
                let idx =
                    halfka_make_index(perspective, s, pc, bucket, mirror) as usize;
                add_psq_row(
                    &mut self.acc[c],
                    &mut self.psqt[c],
                    &net.weights,
                    &net.psqt_weights,
                    idx,
                );
            }
            let mut active = Vec::with_capacity(64);
            threat_active_indices(pos, perspective, mirror, &mut active);
            for idx in active {
                add_threat_row(
                    &mut self.acc[c],
                    &mut self.psqt[c],
                    &net.threat_weights,
                    &net.threat_psqt_weights,
                    idx as usize,
                );
            }
        }
    }

}

fn add_psq_row(
    acc: &mut [i16; L1],
    psqt: &mut [i32; PSQT_BUCKETS],
    w: &[i8],
    pw: &[i32],
    idx: usize,
) {
    let row = &w[idx * L1..(idx + 1) * L1];
    simd::add_i8_row(acc, row);
    let prow = &pw[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
    for j in 0..PSQT_BUCKETS {
        psqt[j] = psqt[j].wrapping_add(prow[j]);
    }
}

fn add_threat_row(
    acc: &mut [i16; L1],
    psqt: &mut [i32; PSQT_BUCKETS],
    w: &[i8],
    pw: &[i32],
    idx: usize,
) {
    let row = &w[idx * L1..(idx + 1) * L1];
    simd::add_i8_row(acc, row);
    let prow = &pw[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
    for j in 0..PSQT_BUCKETS {
        psqt[j] = psqt[j].wrapping_add(prow[j]);
    }
}

/// Layer stack bucket for the legacy network (16 buckets).
pub fn layer_stack_bucket(pos: &Position) -> usize {
    let us = pos.side_to_move;
    let them = us.flip();
    let us_rook = pos.count_color_type(us, ROOK) as usize;
    let opp_rook = pos.count_color_type(them, ROOK) as usize;
    let us_kc = (pos.count_color_type(us, KNIGHT) + pos.count_color_type(us, CANNON)) as usize;
    let opp_kc =
        (pos.count_color_type(them, KNIGHT) + pos.count_color_type(them, CANNON)) as usize;
    if us_rook == opp_rook {
        us_rook * 4 + usize::from(us_kc + opp_kc >= 4) * 2 + usize::from(us_kc == opp_kc)
    } else if us_rook == 2 && opp_rook == 1 {
        12
    } else if us_rook == 1 && opp_rook == 2 {
        13
    } else if us_rook > 0 && opp_rook == 0 {
        14
    } else {
        15
    }
}

fn transform_perspective(acc: &[i16; L1], out: &mut [u8; L1], perspective: usize) {
    simd::transform_perspective(acc, out, perspective);
}


impl LegacyStack {
    /// First affine layer using only the non-zero input entries.
    fn fc0_sparse(&self, transformed: &[u8; L1], chunks: &[u16]) -> [i32; L2] {
        let mut out = self.fc0_bias;
        if !chunks.is_empty() {
            simd::fc0_chunks_avx2(&self.fc0_c, transformed, chunks, &mut out);
            return out;
        }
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

pub static DERIVE_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DERIVE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[inline]
fn scale_output(fwd_out: i32) -> i32 {
    let multiplier: i64 = 600 * OUTPUT_SCALE as i64;
    let denominator: i64 = HIDDEN_ONE_VAL * (1i64 << WEIGHT_SCALE_BITS) * 2;
    ((fwd_out as i64 * multiplier) / denominator) as i32
}

pub const MAX_ACTIVE_PSQ: usize = 32;
pub const MAX_ACTIVE_THREAT: usize = 96;

#[derive(Clone)]
pub struct AccState {
    pub acc: [[i16; L1]; 2],
    pub psqt: [[i32; PSQT_BUCKETS]; 2],
    pub bucket: [usize; 2],
    pub mirror: [bool; 2],
}

impl AccState {
    pub fn empty() -> AccState {
        AccState {
            acc: [[0i16; L1]; 2],
            psqt: [[0i32; PSQT_BUCKETS]; 2],
            bucket: [0; 2],
            mirror: [false; 2],
        }
    }
}

fn refresh_perspective_full(out: &mut AccState, net: &LegacyNetwork, pos: &Position, c: usize) {
    let perspective = if c == 0 { Color::White } else { Color::Black };
    let (bucket, mirror) = halfka_feature_bucket(pos, perspective);
    out.bucket[c] = bucket;
    out.mirror[c] = mirror;
    out.acc[c].copy_from_slice(&net.biases);
    out.psqt[c] = [0i32; PSQT_BUCKETS];
    let mut psq = [0u16; MAX_ACTIVE_PSQ];
    let n = halfka_active_psq_into(pos, perspective, bucket, mirror, &mut psq);
    let mut thr = [0u16; MAX_ACTIVE_THREAT];
    let nt = threat_active_indices_into(pos, perspective, mirror, &mut thr);
    for i in 0..n {
        simd::prefetch_row(unsafe { net.weights.as_ptr().add(psq[i] as usize * L1) });
    }
    for i in 0..nt {
        simd::prefetch_row(unsafe { net.threat_weights.as_ptr().add(thr[i] as usize * L1) });
    }
    for i in 0..n {
        add_psq_row(
            &mut out.acc[c],
            &mut out.psqt[c],
            &net.weights,
            &net.psqt_weights,
            psq[i] as usize,
        );
    }
    for i in 0..nt {
        add_threat_row(
            &mut out.acc[c],
            &mut out.psqt[c],
            &net.threat_weights,
            &net.threat_psqt_weights,
            thr[i] as usize,
        );
    }
}



/// One Finny-cache entry: PSQ-only accumulation and the piece placement it was
/// built for.
#[derive(Clone)]
struct CacheEntry {
    acc: [i16; L1],
    psqt: [i32; PSQT_BUCKETS],
    pieces: [u8; SQUARE_NB],
    piece_bb: Bitboard,
}

/// Per-thread accumulator cache (Finny tables) for fast refreshes.
pub struct AccCache {
    entries: Vec<[CacheEntry; 2]>,
}

/// Number of (feature bucket, mirror) combinations: 24 PSQ buckets x 2 mirrors.
const ACC_CACHE_ENTRIES: usize = 24 * 2;

impl AccCache {
    pub fn new(net: &LegacyNetwork) -> AccCache {
        let mut entries = Vec::with_capacity(ACC_CACHE_ENTRIES);
        for _ in 0..ACC_CACHE_ENTRIES {
            let entry = CacheEntry {
                acc: {
                    let mut a = [0i16; L1];
                    a.copy_from_slice(&net.biases);
                    a
                },
                psqt: [0i32; PSQT_BUCKETS],
                pieces: [NO_PIECE; SQUARE_NB],
                piece_bb: 0,
            };
            let entry2 = CacheEntry {
                acc: entry.acc,
                psqt: [0i32; PSQT_BUCKETS],
                pieces: [NO_PIECE; SQUARE_NB],
                piece_bb: 0,
            };
            entries.push([entry, entry2]);
        }
        AccCache { entries }
    }
}

fn refresh_perspective_cached_impl(
    out: &mut AccState,
    net: &LegacyNetwork,
    pos: &Position,
    c: usize,
    cache: &mut AccCache,
) {
    let perspective = if c == 0 { Color::White } else { Color::Black };
    let (bucket, mirror) = halfka_feature_bucket(pos, perspective);
    out.bucket[c] = bucket;
    out.mirror[c] = mirror;
    // Cache keyed directly by (feature bucket, mirror) so that every entry
    // stores features computed with identical indexing parameters.
    let cache_index = bucket * 2 + usize::from(mirror);
    let entry = &mut cache.entries[cache_index][c];

    // Diff the cached piece placement against the current board.
    let mut psq_add = [std::ptr::null(); MAX_ACTIVE_PSQ + 4];
    let mut psq_sub = [std::ptr::null(); MAX_ACTIVE_PSQ + 4];
    let mut psqt_add = [std::ptr::null(); MAX_ACTIVE_PSQ + 4];
    let mut psqt_sub = [std::ptr::null(); MAX_ACTIVE_PSQ + 4];
    let mut n_add = 0usize;
    let mut n_sub = 0usize;
    let w_ptr = net.weights.as_ptr();
    let p_ptr = net.psqt_weights.as_ptr();
    for sq in 0..SQUARE_NB {
        let old_pc = entry.pieces[sq];
        let new_pc = pos.board[sq];
        if old_pc == new_pc {
            continue;
        }
        if old_pc != NO_PIECE {
            let idx = halfka_make_index(perspective, sq, old_pc, bucket, mirror);
            psq_sub[n_sub] = unsafe { w_ptr.add(idx * L1) };
            psqt_sub[n_sub] = unsafe { p_ptr.add(idx * PSQT_BUCKETS) };
            n_sub += 1;
        }
        if new_pc != NO_PIECE {
            let idx = halfka_make_index(perspective, sq, new_pc, bucket, mirror);
            psq_add[n_add] = unsafe { w_ptr.add(idx * L1) };
            psqt_add[n_add] = unsafe { p_ptr.add(idx * PSQT_BUCKETS) };
            n_add += 1;
        }
    }
    // Update the cached PSQ-only accumulation in place.
    simd::apply_rows_delta_inplace(&mut entry.acc, &psq_add[..n_add], &psq_sub[..n_sub]);
    for k in 0..n_add {
        let row = unsafe { &*psqt_add[k] };
        let slice = unsafe { std::slice::from_raw_parts(row as *const i32, PSQT_BUCKETS) };
        for j in 0..PSQT_BUCKETS {
            entry.psqt[j] = entry.psqt[j].wrapping_add(slice[j]);
        }
    }
    for k in 0..n_sub {
        let row = unsafe { &*psqt_sub[k] };
        let slice = unsafe { std::slice::from_raw_parts(row as *const i32, PSQT_BUCKETS) };
        for j in 0..PSQT_BUCKETS {
            entry.psqt[j] = entry.psqt[j].wrapping_sub(slice[j]);
        }
    }
    entry.pieces = pos.board;
    entry.piece_bb = pos.pieces();

    // Combine the cached PSQ accumulation with all active threat features in a
    // single tiled pass writing to `out`.
    let mut thr = [0u16; MAX_ACTIVE_THREAT];
    let nt = threat_active_indices_into(pos, perspective, mirror, &mut thr);
    let mut thr_acc = [std::ptr::null(); MAX_ACTIVE_THREAT];
    let mut thr_psqt = [std::ptr::null(); MAX_ACTIVE_THREAT];
    let tw_ptr = net.threat_weights.as_ptr();
    let tp_ptr = net.threat_psqt_weights.as_ptr();
    for i in 0..nt {
        let idx = thr[i] as usize;
        thr_acc[i] = unsafe { tw_ptr.add(idx * L1) };
        thr_psqt[i] = unsafe { tp_ptr.add(idx * PSQT_BUCKETS) };
    }
    for i in 0..nt {
        simd::prefetch_line(thr_acc[i]);
    }
    simd::apply_rows_tiled(&entry.acc, &mut out.acc[c], &thr_acc[..nt], &[]);
    simd::apply_psqt_tiled(&entry.psqt, &mut out.psqt[c], &thr_psqt[..nt], &[]);
}

/// Cached full refresh of both perspectives.
pub fn derive_full_cached(net: &LegacyNetwork, pos: &Position, cache: &mut AccCache) -> AccState {
    let mut out = AccState::empty();
    for c in 0..2 {
        refresh_perspective_cached_impl(&mut out, net, pos, c, cache);
    }
    out
}

/// Full refresh of both perspectives from scratch.
pub fn derive_full(net: &LegacyNetwork, pos: &Position) -> AccState {
    let mut out = AccState::empty();
    for c in 0..2 {
        refresh_perspective_full(&mut out, net, pos, c);
    }
    out
}

/// Derives the accumulator for a child position from the parent state using the
/// dirty-piece/dirty-threat records produced by `Position::do_move`.
pub fn derive_incremental_into(
    net: &LegacyNetwork,
    parent: &AccState,
    pos: &Position,
    dirties: &Dirties,
    out: &mut AccState,
) {
    let dp = &dirties.dirty_piece;
    const MAX_OPS: usize = MAX_ACTIVE_THREAT + 8;
    let mut acc_add = [std::ptr::null(); MAX_OPS];
    let mut acc_sub = [std::ptr::null(); MAX_OPS];
    let mut psqt_add = [std::ptr::null(); MAX_OPS];
    let mut psqt_sub = [std::ptr::null(); MAX_OPS];

    for c in 0..2 {
        let perspective = if c == 0 { Color::White } else { Color::Black };
        if dp.requires_refresh[c] {
            refresh_perspective_full(out, net, pos, c);
            continue;
        }
        let bucket = parent.bucket[c];
        let mirror = parent.mirror[c];
        out.bucket[c] = bucket;
        out.mirror[c] = mirror;

        let mut n_add = 0usize;
        let mut n_sub = 0usize;

        // PSQ deltas (moved piece from/to, captured piece).
        {
            let w_ptr = net.weights.as_ptr();
            let p_ptr = net.psqt_weights.as_ptr();
            let sub_from = halfka_make_index(perspective, dp.from, dp.pc, bucket, mirror);
            acc_sub[n_sub] = unsafe { w_ptr.add(sub_from * L1) };
            psqt_sub[n_sub] = unsafe { p_ptr.add(sub_from * PSQT_BUCKETS) };
            n_sub += 1;
            let add_to = halfka_make_index(perspective, dp.to, dp.pc, bucket, mirror);
            acc_add[n_add] = unsafe { w_ptr.add(add_to * L1) };
            psqt_add[n_add] = unsafe { p_ptr.add(add_to * PSQT_BUCKETS) };
            n_add += 1;
            if dp.remove_sq != SQ_NONE {
                let rem =
                    halfka_make_index(perspective, dp.remove_sq, dp.remove_pc, bucket, mirror);
                acc_sub[n_sub] = unsafe { w_ptr.add(rem * L1) };
                psqt_sub[n_sub] = unsafe { p_ptr.add(rem * PSQT_BUCKETS) };
                n_sub += 1;
            }
        }
        // Threat deltas.
        {
            let tw_ptr = net.threat_weights.as_ptr();
            let tp_ptr = net.threat_psqt_weights.as_ptr();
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
                let idx = idx as usize;
                if dirty_add(d) {
                    if n_add < MAX_OPS {
                        acc_add[n_add] = unsafe { tw_ptr.add(idx * L1) };
                        psqt_add[n_add] = unsafe { tp_ptr.add(idx * PSQT_BUCKETS) };
                        n_add += 1;
                    }
                } else if n_sub < MAX_OPS {
                    acc_sub[n_sub] = unsafe { tw_ptr.add(idx * L1) };
                    psqt_sub[n_sub] = unsafe { tp_ptr.add(idx * PSQT_BUCKETS) };
                    n_sub += 1;
                }
            }
        }
        DERIVE_ROWS.fetch_add((n_add + n_sub) as u64, std::sync::atomic::Ordering::Relaxed);
        // Prefetch the first lines of all touched weight rows; the tiled
        // kernel streams subsequent lines.
        for k in 0..n_add {
            simd::prefetch_line(acc_add[k]);
        }
        for k in 0..n_sub {
            simd::prefetch_line(acc_sub[k]);
        }

        simd::apply_rows_tiled(
            &parent.acc[c],
            &mut out.acc[c],
            &acc_add[..n_add],
            &acc_sub[..n_sub],
        );
        simd::apply_psqt_tiled(
            &parent.psqt[c],
            &mut out.psqt[c],
            &psqt_add[..n_add],
            &psqt_sub[..n_sub],
        );
    }
    DERIVE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn derive_incremental(
    net: &LegacyNetwork,
    parent: &AccState,
    pos: &Position,
    dirties: &Dirties,
) -> AccState {
    let mut out = AccState::empty();
    derive_incremental_into(net, parent, pos, dirties, &mut out);
    out
}

/// Derives a single perspective incrementally from the parent state without
/// any refresh (the caller guarantees `requires_refresh[c]` is false).
pub fn derive_perspective_into(
    net: &LegacyNetwork,
    parent: &AccState,
    dirties: &Dirties,
    pos: &Position,
    c: usize,
    out: &mut AccState,
) {
    // Without refresh, `pos` is only needed if refresh was requested; this
    // function is only called when refresh is known to be false.
    let _ = pos;
    let dp = &dirties.dirty_piece;
    let perspective = if c == 0 { Color::White } else { Color::Black };
    let bucket = parent.bucket[c];
    let mirror = parent.mirror[c];
    out.bucket[c] = bucket;
    out.mirror[c] = mirror;
    let mut acc_add = [std::ptr::null(); MAX_ACTIVE_THREAT + 8];
    let mut acc_sub = [std::ptr::null(); MAX_ACTIVE_THREAT + 8];
    let mut psqt_add = [std::ptr::null(); MAX_ACTIVE_THREAT + 8];
    let mut psqt_sub = [std::ptr::null(); MAX_ACTIVE_THREAT + 8];
    let mut n_add = 0usize;
    let mut n_sub = 0usize;
    {
        let w_ptr = net.weights.as_ptr();
        let p_ptr = net.psqt_weights.as_ptr();
        let sub_from = halfka_make_index(perspective, dp.from, dp.pc, bucket, mirror);
        acc_sub[n_sub] = unsafe { w_ptr.add(sub_from * L1) };
        psqt_sub[n_sub] = unsafe { p_ptr.add(sub_from * PSQT_BUCKETS) };
        n_sub += 1;
        let add_to = halfka_make_index(perspective, dp.to, dp.pc, bucket, mirror);
        acc_add[n_add] = unsafe { w_ptr.add(add_to * L1) };
        psqt_add[n_add] = unsafe { p_ptr.add(add_to * PSQT_BUCKETS) };
        n_add += 1;
        if dp.remove_sq != SQ_NONE {
            let rem = halfka_make_index(perspective, dp.remove_sq, dp.remove_pc, bucket, mirror);
            acc_sub[n_sub] = unsafe { w_ptr.add(rem * L1) };
            psqt_sub[n_sub] = unsafe { p_ptr.add(rem * PSQT_BUCKETS) };
            n_sub += 1;
        }
    }
    {
        let tw_ptr = net.threat_weights.as_ptr();
        let tp_ptr = net.threat_psqt_weights.as_ptr();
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
            let idx = idx as usize;
            if dirty_add(d) {
                if n_add < MAX_ACTIVE_THREAT + 8 {
                    acc_add[n_add] = unsafe { tw_ptr.add(idx * L1) };
                    psqt_add[n_add] = unsafe { tp_ptr.add(idx * PSQT_BUCKETS) };
                    n_add += 1;
                }
            } else if n_sub < MAX_ACTIVE_THREAT + 8 {
                acc_sub[n_sub] = unsafe { tw_ptr.add(idx * L1) };
                psqt_sub[n_sub] = unsafe { tp_ptr.add(idx * PSQT_BUCKETS) };
                n_sub += 1;
            }
        }
    }
    for k in 0..n_add {
        simd::prefetch_line(acc_add[k]);
    }
    for k in 0..n_sub {
        simd::prefetch_line(acc_sub[k]);
    }
    simd::apply_rows_tiled(
        &parent.acc[c],
        &mut out.acc[c],
        &acc_add[..n_add],
        &acc_sub[..n_sub],
    );
    simd::apply_psqt_tiled(
        &parent.psqt[c],
        &mut out.psqt[c],
        &psqt_add[..n_add],
        &psqt_sub[..n_sub],
    );
}

/// Cached refresh of a single perspective.
pub fn refresh_perspective_cached(
    out: &mut AccState,
    net: &LegacyNetwork,
    pos: &Position,
    c: usize,
    cache: &mut AccCache,
) {
    refresh_perspective_cached_impl(out, net, pos, c, cache);
}

/// Evaluates a previously computed accumulator state on `pos`.
/// Returns the raw NNUE value (psqt + positional, each divided by `OutputScale`).
pub fn evaluate_state(net: &LegacyNetwork, state: &AccState, pos: &Position) -> i32 {
    let (psqt, positional) = evaluate_state_parts(net, state, pos);
    psqt + positional
}

/// Evaluates a previously computed accumulator state on `pos`.
/// Returns the material (psqt) and positional contributions, each already
/// divided by `OutputScale` (truncating), matching the reference
/// `Network::evaluate` output.
pub fn evaluate_state_parts(net: &LegacyNetwork, state: &AccState, pos: &Position) -> (i32, i32) {
    let stm = pos.side_to_move.index();
    let opp = pos.side_to_move.flip().index();
    let bucket = layer_stack_bucket(pos);
    let psqt = (state.psqt[stm][bucket] - state.psqt[opp][bucket]) / 2;
    #[cfg(target_arch = "x86_64")]
    {
        match simd::backend() {
            simd::Backend::Vnni512 | simd::Backend::Avx512Icl => {
                let positional =
                    unsafe { evaluate_state_fused_avx512_vnni(net, state, bucket, stm, opp) };
                return (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE);
            }
            simd::Backend::Avx512 => {
                let positional =
                    unsafe { evaluate_state_fused_avx512(net, state, bucket, stm, opp) };
                return (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE);
            }
            simd::Backend::AvxVnni => {
                let positional =
                    unsafe { evaluate_state_fused_vnni(net, state, bucket, stm, opp) };
                return (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE);
            }
            simd::Backend::Avx2 | simd::Backend::Bmi2 => {
                let positional =
                    unsafe { evaluate_state_fused_avx2(net, state, bucket, stm, opp) };
                return (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE);
            }
            simd::Backend::Sse41Popcnt => {
                let positional =
                    unsafe { evaluate_state_fused_sse41(net, state, bucket, stm, opp) };
                return (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE);
            }
            simd::Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match simd::backend() {
            simd::Backend::ArmV8 => {
                let positional =
                    unsafe { evaluate_state_fused_neon(net, state, bucket, stm, opp) };
                return (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE);
            }
            simd::Backend::ArmV8DotProd => {
                let positional =
                    unsafe { evaluate_state_fused_neon_dot(net, state, bucket, stm, opp) };
                return (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE);
            }
            _ => {}
        }
    }
    let mut transformed = [0u8; L1];
    simd::transform_perspective(&state.acc[stm], &mut transformed, 0);
    simd::transform_perspective(&state.acc[opp], &mut transformed, 1);
    let (positional, _) = net.stacks[bucket].propagate(&transformed);
    (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE)
}

/// Fused feature-transform + sparse fc_0 kernel (AVX-VNNI variant).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn evaluate_state_fused_vnni(
    net: &LegacyNetwork,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc0_c = stack.fc0_c.as_ptr();
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi16(255);
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut blk = [0u8; 32];

    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let offset = 512 * persp_idx;
        let mut j = 0usize;
        while j < 512 {
            let x0 = _mm256_loadu_si256(acc_src.as_ptr().add(j) as *const __m256i);
            let y0 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 512) as *const __m256i);
            let x1 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 16) as *const __m256i);
            let y1 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 16 + 512) as *const __m256i);
            let x0 = _mm256_min_epi16(_mm256_max_epi16(x0, zero), maxv);
            let y0 = _mm256_min_epi16(_mm256_max_epi16(y0, zero), maxv);
            let x1 = _mm256_min_epi16(_mm256_max_epi16(x1, zero), maxv);
            let y1 = _mm256_min_epi16(_mm256_max_epi16(y1, zero), maxv);
            let p0 = _mm256_mullo_epi16(x0, y0);
            let p1 = _mm256_mullo_epi16(x1, y1);
            let q0 = _mm256_srli_epi16(p0, 9);
            let q1 = _mm256_srli_epi16(p1, 9);
            let packed = _mm256_packus_epi16(q0, q1);
            let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
            let z = _mm256_movemask_epi8(_mm256_cmpeq_epi8(ordered, zero)) as u32;
            let nz = !z;
            let mut cmask = (nz | (nz >> 1) | (nz >> 2) | (nz >> 3)) & 0x1111_1111;
            if cmask != 0 {
                _mm256_storeu_si256(blk.as_mut_ptr() as *mut __m256i, ordered);
                let base_chunk = (offset + j) / 4;
                while cmask != 0 {
                    let b = cmask.trailing_zeros() as usize;
                    cmask &= cmask - 1;
                    let x = u32::from_le_bytes([blk[b], blk[b + 1], blk[b + 2], blk[b + 3]]) as i32;
                    let xv = _mm256_set1_epi32(x);
                    let w = fc0_c.add((base_chunk + (b >> 2)) * 128);
                    a0 = _mm256_dpbusd_avx_epi32(a0, xv, _mm256_loadu_si256(w as *const __m256i));
                    a1 = _mm256_dpbusd_avx_epi32(a1, xv, _mm256_loadu_si256(w.add(32) as *const __m256i));
                    a2 = _mm256_dpbusd_avx_epi32(a2, xv, _mm256_loadu_si256(w.add(64) as *const __m256i));
                    a3 = _mm256_dpbusd_avx_epi32(a3, xv, _mm256_loadu_si256(w.add(96) as *const __m256i));
                }
            }
            j += 32;
        }
    }
    finish_fc0(stack, a0, a1, a2, a3)
}

/// Fused feature-transform + sparse fc_0 kernel (AVX2 fallback).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn evaluate_state_fused_avx2(
    net: &LegacyNetwork,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc0_c = stack.fc0_c.as_ptr();
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi16(255);
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut blk = [0u8; 32];

    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let offset = 512 * persp_idx;
        let mut j = 0usize;
        while j < 512 {
            let x0 = _mm256_loadu_si256(acc_src.as_ptr().add(j) as *const __m256i);
            let y0 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 512) as *const __m256i);
            let x1 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 16) as *const __m256i);
            let y1 = _mm256_loadu_si256(acc_src.as_ptr().add(j + 16 + 512) as *const __m256i);
            let x0 = _mm256_min_epi16(_mm256_max_epi16(x0, zero), maxv);
            let y0 = _mm256_min_epi16(_mm256_max_epi16(y0, zero), maxv);
            let x1 = _mm256_min_epi16(_mm256_max_epi16(x1, zero), maxv);
            let y1 = _mm256_min_epi16(_mm256_max_epi16(y1, zero), maxv);
            let p0 = _mm256_mullo_epi16(x0, y0);
            let p1 = _mm256_mullo_epi16(x1, y1);
            let q0 = _mm256_srli_epi16(p0, 9);
            let q1 = _mm256_srli_epi16(p1, 9);
            let packed = _mm256_packus_epi16(q0, q1);
            let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
            let z = _mm256_movemask_epi8(_mm256_cmpeq_epi8(ordered, zero)) as u32;
            let nz = !z;
            let mut cmask = (nz | (nz >> 1) | (nz >> 2) | (nz >> 3)) & 0x1111_1111;
            if cmask != 0 {
                _mm256_storeu_si256(blk.as_mut_ptr() as *mut __m256i, ordered);
                let base_chunk = (offset + j) / 4;
                while cmask != 0 {
                    let b = cmask.trailing_zeros() as usize;
                    cmask &= cmask - 1;
                    let x = u32::from_le_bytes([blk[b], blk[b + 1], blk[b + 2], blk[b + 3]]) as i32;
                    let xv = _mm256_set1_epi32(x);
                    let w = fc0_c.add((base_chunk + (b >> 2)) * 128);
                    let w0 = _mm256_loadu_si256(w as *const __m256i);
                    let w1 = _mm256_loadu_si256(w.add(32) as *const __m256i);
                    let w2 = _mm256_loadu_si256(w.add(64) as *const __m256i);
                    let w3 = _mm256_loadu_si256(w.add(96) as *const __m256i);
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w0), ones));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w1), ones));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w2), ones));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w3), ones));
                }
            }
            j += 32;
        }
    }
    finish_fc0(stack, a0, a1, a2, a3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn evaluate_state_fused_avx512_vnni(
    net: &LegacyNetwork,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc0_c = stack.fc0_c.as_ptr();
    let zero = _mm512_setzero_si512();
    let maxv = _mm512_set1_epi16(255);
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut blk = [0u8; 32];
    let z8 = _mm256_setzero_si256();

    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let offset = 512 * persp_idx;
        let mut j = 0usize;
        while j < 512 {
            let x = _mm512_loadu_si512(acc_src.as_ptr().add(j) as *const __m512i);
            let y = _mm512_loadu_si512(acc_src.as_ptr().add(j + 512) as *const __m512i);
            let x = _mm512_min_epi16(_mm512_max_epi16(x, zero), maxv);
            let y = _mm512_min_epi16(_mm512_max_epi16(y, zero), maxv);
            let q = _mm512_srli_epi16(_mm512_mullo_epi16(x, y), 9);
            let ordered = _mm512_cvtepi16_epi8(q);
            let z = _mm256_movemask_epi8(_mm256_cmpeq_epi8(ordered, z8)) as u32;
            let nz = !z;
            let mut cmask = (nz | (nz >> 1) | (nz >> 2) | (nz >> 3)) & 0x1111_1111;
            if cmask != 0 {
                _mm256_storeu_si256(blk.as_mut_ptr() as *mut __m256i, ordered);
                let base_chunk = (offset + j) / 4;
                while cmask != 0 {
                    let b = cmask.trailing_zeros() as usize;
                    cmask &= cmask - 1;
                    let x = u32::from_le_bytes([blk[b], blk[b + 1], blk[b + 2], blk[b + 3]]) as i32;
                    let xv = _mm512_set1_epi32(x);
                    let w = fc0_c.add((base_chunk + (b >> 2)) * 128);
                    a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_loadu_si512(w as *const __m512i));
                    a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_loadu_si512(w.add(64) as *const __m512i));
                }
            }
            j += 32;
        }
    }
    finish_fc0_avx512(stack, a0, a1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn evaluate_state_fused_avx512(
    net: &LegacyNetwork,
    state: &AccState,
    bucket: usize,
    stm: usize,
    opp: usize,
) -> i32 {
    use std::arch::x86_64::*;
    let stack = &net.stacks[bucket];
    let fc0_c = stack.fc0_c.as_ptr();
    let zero = _mm512_setzero_si512();
    let maxv = _mm512_set1_epi16(255);
    let ones = _mm512_set1_epi16(1);
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut blk = [0u8; 32];
    let z8 = _mm256_setzero_si256();

    for (persp_idx, acc_src) in [(0usize, &state.acc[stm]), (1usize, &state.acc[opp])] {
        let offset = 512 * persp_idx;
        let mut j = 0usize;
        while j < 512 {
            let x = _mm512_loadu_si512(acc_src.as_ptr().add(j) as *const __m512i);
            let y = _mm512_loadu_si512(acc_src.as_ptr().add(j + 512) as *const __m512i);
            let x = _mm512_min_epi16(_mm512_max_epi16(x, zero), maxv);
            let y = _mm512_min_epi16(_mm512_max_epi16(y, zero), maxv);
            let q = _mm512_srli_epi16(_mm512_mullo_epi16(x, y), 9);
            let ordered = _mm512_cvtepi16_epi8(q);
            let z = _mm256_movemask_epi8(_mm256_cmpeq_epi8(ordered, z8)) as u32;
            let nz = !z;
            let mut cmask = (nz | (nz >> 1) | (nz >> 2) | (nz >> 3)) & 0x1111_1111;
            if cmask != 0 {
                _mm256_storeu_si256(blk.as_mut_ptr() as *mut __m256i, ordered);
                let base_chunk = (offset + j) / 4;
                while cmask != 0 {
                    let b = cmask.trailing_zeros() as usize;
                    cmask &= cmask - 1;
                    let x = u32::from_le_bytes([blk[b], blk[b + 1], blk[b + 2], blk[b + 3]]) as i32;
                    let xv = _mm512_set1_epi32(x);
                    let w = fc0_c.add((base_chunk + (b >> 2)) * 128);
                    let w0 = _mm512_loadu_si512(w as *const __m512i);
                    let w1 = _mm512_loadu_si512(w.add(64) as *const __m512i);
                    a0 = _mm512_add_epi32(
                        a0,
                        _mm512_madd_epi16(_mm512_maddubs_epi16(xv, w0), ones),
                    );
                    a1 = _mm512_add_epi32(
                        a1,
                        _mm512_madd_epi16(_mm512_maddubs_epi16(xv, w1), ones),
                    );
                }
            }
            j += 32;
        }
    }
    finish_fc0_avx512(stack, a0, a1)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn finish_fc0_avx512(
    stack: &LegacyStack,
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
    let (positional, _) = stack.propagate_from_fc0(&fc0_out);
    positional
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn finish_fc0(
    stack: &LegacyStack,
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
    let (positional, _) = stack.propagate_from_fc0(&fc0_out);
    positional
}

/// Fused feature-transform + sparse fc_0 kernel (SSE4.1 / SSSE3).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn evaluate_state_fused_sse41(
    net: &LegacyNetwork,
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
unsafe fn finish_fc0_sse(stack: &LegacyStack, a: [std::arch::x86_64::__m128i; 8]) -> i32 {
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
    net: &LegacyNetwork,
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
unsafe fn finish_fc0_neon(stack: &LegacyStack, a: [std::arch::aarch64::int32x4_t; 8]) -> i32 {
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
    net: &LegacyNetwork,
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
                    a[g] = vdotq_s32(a[g], xv, wv);
                }
            }
            j += 16;
        }
    }
    finish_fc0_neon(stack, a)
}

/// Evaluates the network on a position (full accumulator refresh).
/// Returns the raw NNUE value from the side to move's perspective, scaled by `OutputScale`
/// (i.e. `psqt/OutputScale + positional/OutputScale`).
pub fn evaluate(net: &LegacyNetwork, acc: &mut Accumulator, pos: &Position) -> i32 {
    acc.refresh(net, pos);
    evaluate_accumulator(net, acc, pos)
}

pub fn evaluate_debug(
    net: &LegacyNetwork,
    acc: &mut Accumulator,
    pos: &Position,
) -> (i32, i32, i32, usize) {
    acc.refresh(net, pos);
    let stm = pos.side_to_move.index();
    let opp = pos.side_to_move.flip().index();
    let bucket = layer_stack_bucket(pos);
    let psqt = (acc.psqt[stm][bucket] - acc.psqt[opp][bucket]) / 2;
    let mut transformed = [0u8; L1];
    transform_perspective(&acc.acc[stm], &mut transformed, 0);
    transform_perspective(&acc.acc[opp], &mut transformed, 1);
    let (positional, _) = net.stacks[bucket].propagate(&transformed);
    let raw = psqt / OUTPUT_SCALE + positional / OUTPUT_SCALE;
    (raw, psqt, positional, bucket)
}

pub fn evaluate_accumulator(net: &LegacyNetwork, acc: &Accumulator, pos: &Position) -> i32 {
    let stm = pos.side_to_move.index();
    let opp = pos.side_to_move.flip().index();
    let bucket = layer_stack_bucket(pos);
    let psqt = (acc.psqt[stm][bucket] - acc.psqt[opp][bucket]) / 2;

    let mut transformed = [0u8; L1];
    transform_perspective(&acc.acc[stm], &mut transformed, 0);
    transform_perspective(&acc.acc[opp], &mut transformed, 1);

    let (positional, _) = net.stacks[bucket].propagate(&transformed);
    psqt / OUTPUT_SCALE + positional / OUTPUT_SCALE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_constants_match_reference() {
        assert_eq!(FT_HASH, 0x23f4_7eb0);
        assert_eq!(ARCH_HASH, 0x6333_7116);
        assert_eq!(NETWORK_HASH, 0x40c7_0fa6);
    }

    #[test]
    fn leb128_roundtrip_small() {
        // 300 -> 0xAC 0x02, -1 -> 0x7F
        let data = [0xac, 0x02, 0x7f];
        let out = decode_leb128(&data, 2).unwrap();
        assert_eq!(out, vec![300, -1]);
    }

    #[test]
    fn layer_stack_bucket_range() {
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        let b = layer_stack_bucket(&pos);
        assert!(b < LAYER_STACKS);
    }

    #[test]
    #[ignore]
    fn incremental_matches_full_on_random_play() {
        let raw_path = std::env::var("PIKAFISH_RAW").unwrap_or_else(|_| {
            r"C:\Users\30938\AppData\Local\Temp\pikafish.raw.nnue".to_string()
        });
        let raw = std::fs::read(&raw_path).expect("raw net");
        let net = LegacyNetwork::parse(&raw).expect("parse legacy net");
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut state = derive_full(&net, &pos);
        let mut full_acc = Accumulator::new(&net);
        for ply in 0..120 {
            let v_inc = evaluate_state(&net, &state, &pos);
            let v_full = evaluate(&net, &mut full_acc, &pos);
            assert_eq!(v_inc, v_full, "mismatch at ply {} fen {}", ply, pos.fen());
            let moves = crate::movegen::generate_legal(&pos);
            if moves.is_empty() {
                break;
            }
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let k = (rng.wrapping_mul(2685821657736338717) as usize) % moves.len();
            let m = moves[k];
            let mut dirties = Dirties::default();
            let gc = pos.gives_check(m);
            pos.do_move_with_check(m, gc, &mut dirties);
            let next = derive_incremental(&net, &state, &pos, &dirties);
            state = next;
        }
    }

    #[test]
    #[ignore]
    fn dirty_stats() {
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
        let mut rng = 0x12345678u64;
        let mut sum_len = 0usize;
        let mut sum_valid = [0usize; 2];
        let mut n = 0usize;
        let mut captures = 0usize;
        for _ in 0..300 {
            let moves = crate::movegen::generate_legal(&pos);
            if moves.is_empty() { break; }
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            let k = (rng.wrapping_mul(2685821657736338717) as usize) % moves.len();
            let m = moves[k];
            if pos.capture(m) { captures += 1; }
            let mut dirties = Dirties::default();
            let gc = pos.gives_check(m);
            pos.do_move_with_check(m, gc, &mut dirties);
            sum_len += dirties.dirty_threats.len;
            for c in 0..2 {
                let perspective = if c == 0 { Color::White } else { Color::Black };
                let (_b, mirror) = halfka_feature_bucket(&pos, perspective);
                let mut valid = 0;
                for i in 0..dirties.dirty_threats.len {
                    let d = dirties.dirty_threats.data[i];
                    let idx = threat_make_index(perspective, dirty_pc(d), dirty_pc_sq(d), dirty_threatened_sq(d), dirty_threatened_pc(d), mirror);
                    if (idx as usize) < THREAT_DIMENSIONS { valid += 1; }
                }
                sum_valid[c] += valid;
            }
            n += 1;
        }
        println!("moves {} captures {} avg dirty len {:.1} avg valid ops p0 {:.1} p1 {:.1}", n, captures, sum_len as f64 / n as f64, sum_valid[0] as f64 / n as f64, sum_valid[1] as f64 / n as f64);
        // inspect a tactical position: all legal captures
        let mut tp = Position::default();
        tp.set("r1ba1a3/4kn3/2n1b4/pNp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2BAKAB2 w - - 0 1").unwrap();
        let moves = crate::movegen::generate_legal(&tp);
        let (mut qn, mut qsum, mut cn, mut csum, mut cmax) = (0, 0usize, 0, 0usize, 0usize);
        for &m in &moves {
            let mut d = Dirties::default();
            let mut p = tp.clone();
            let gc = p.gives_check(m);
            p.do_move_with_check(m, gc, &mut d);
            if tp.capture(m) { cn += 1; csum += d.dirty_threats.len; if d.dirty_threats.len > cmax { cmax = d.dirty_threats.len; } }
            else { qn += 1; qsum += d.dirty_threats.len; }
        }
        println!("tactical: quiet avg {:.1} (n={}), capture avg {:.1} max {} (n={})", qsum as f64 / qn.max(1) as f64, qn, csum as f64 / cn.max(1) as f64, cmax, cn);
    }

    #[test]
    #[ignore]
    fn cached_refresh_matches_full() {
        let raw_path = std::env::var("PIKAFISH_RAW").unwrap_or_else(|_| {
            r"C:\Users\30938\AppData\Local\Temp\pikafish.raw.nnue".to_string()
        });
        let raw = std::fs::read(&raw_path).expect("raw net");
        let net = LegacyNetwork::parse(&raw).expect("parse legacy net");
        let mut cache = AccCache::new(&net);
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
        let mut rng = 0x2545F4914F6CDD1Du64;
        for ply in 0..300 {
            let full = derive_full(&net, &pos);
            let cached = derive_full_cached(&net, &pos, &mut cache);
            for c in 0..2 {
                assert_eq!(cached.bucket[c], full.bucket[c], "bucket p{} at ply {} {}", c, ply, pos.fen());
                assert_eq!(cached.mirror[c], full.mirror[c], "mirror p{} at ply {}", c, ply);
                assert_eq!(cached.acc[c], full.acc[c], "acc p{} at ply {} fen {}", c, ply, pos.fen());
                assert_eq!(cached.psqt[c], full.psqt[c], "psqt p{} at ply {} fen {}", c, ply, pos.fen());
            }
            let moves = crate::movegen::generate_legal(&pos);
            if moves.is_empty() { break; }
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            let k = (rng.wrapping_mul(2685821657736338717) as usize) % moves.len();
            pos.do_move(moves[k]);
        }
    }

    #[test]
    #[ignore]
    fn debug_dirty_delta() {
        let raw_path = std::env::var("PIKAFISH_RAW").unwrap_or_else(|_| {
            r"C:\Users\30938\AppData\Local\Temp\pikafish.raw.nnue".to_string()
        });
        let raw = std::fs::read(&raw_path).expect("raw net");
        let net = LegacyNetwork::parse(&raw).expect("parse legacy net");
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        let mut rng = 0x9e3779b97f4a7c15u64;

        fn active_threats(pos: &Position, c: Color, mirror: bool) -> Vec<u16> {
            let mut out = [0u16; 96];
            let n = threat_active_indices_into(pos, c, mirror, &mut out);
            out[..n].to_vec()
        }
        fn active_psq(pos: &Position, c: Color, bucket: usize, mirror: bool) -> Vec<u16> {
            let mut out = [0u16; 32];
            let n = halfka_active_psq_into(pos, c, bucket, mirror, &mut out);
            out[..n].to_vec()
        }

        let mut state = derive_full(&net, &pos);
        let mut full_acc = Accumulator::new(&net);
        for ply in 0..120 {
            let v_inc = evaluate_state(&net, &state, &pos);
            let v_full = evaluate(&net, &mut full_acc, &pos);
            if v_inc != v_full {
                println!("mismatch at ply {} fen {}", ply, pos.fen());
            }
            let moves = crate::movegen::generate_legal(&pos);
            if moves.is_empty() { break; }
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            let k = (rng.wrapping_mul(2685821657736338717) as usize) % moves.len();
            let m = moves[k];

            // Track active lists before move.
            let before_lists: Vec<(usize, bool, Vec<u16>, Vec<u16>)> = (0..2).map(|ci| {
                let c = if ci == 0 { Color::White } else { Color::Black };
                let (b, mir) = halfka_feature_bucket(&pos, c);
                (b, mir, active_psq(&pos, c, b, mir), active_threats(&pos, c, mir))
            }).collect();

            let mut dirties = Dirties::default();
            let gc = pos.gives_check(m);
            pos.do_move_with_check(m, gc, &mut dirties);
            let next = derive_incremental(&net, &state, &pos, &dirties);
            let v_inc2 = evaluate_state(&net, &next, &pos);
            let v_full2 = evaluate(&net, &mut full_acc, &pos);
            if v_inc2 != v_full2 {
                println!("after ply {} move {} mismatch: inc {} full {} fen {}", ply, m, v_inc2, v_full2, pos.fen());
                let dp = dirties.dirty_piece;
                for ci in 0..2 {
                    let c = if ci == 0 { Color::White } else { Color::Black };
                    let (bb, mir) = halfka_feature_bucket(&pos, c);
                    let (ob, omir, opsq, othr) = &before_lists[ci];
                    let npsq = active_psq(&pos, c, bb, mir);
                    let nthr = active_threats(&pos, c, mir);
                    let refresh = dp.requires_refresh[ci];
                    println!("persp {}: refresh={} old bucket/mir {}/{} new {}/{}", ci, refresh, ob, omir, bb, mir);
                    if refresh { continue; }
                    // expected psq delta
                    let mut exp_rem: Vec<u16> = opsq.iter().filter(|x| !npsq.contains(x)).cloned().collect();
                    let mut exp_add: Vec<u16> = npsq.iter().filter(|x| !opsq.contains(x)).cloned().collect();
                    // dirty derived psq
                    let _sim = (c == Color::White) as usize;
                    let der_rem = halfka_make_index(c, dp.from, dp.pc, bb, mir);
                    let der_add = halfka_make_index(c, dp.to, dp.pc, bb, mir);
                    let mut got_rem = vec![der_rem as u16];
                    if dp.remove_sq != SQ_NONE {
                        got_rem.push(halfka_make_index(c, dp.remove_sq, dp.remove_pc, bb, mir) as u16);
                    }
                    let mut got_add = vec![der_add as u16];
                    exp_rem.sort(); got_rem.sort(); exp_add.sort(); got_add.sort();
                    if exp_rem != got_rem || exp_add != got_add {
                        println!("  PSQ delta mismatch: exp_rem {:?} got_rem {:?} exp_add {:?} got_add {:?}", exp_rem, got_rem, exp_add, got_add);
                    }
                    // threat delta
                    let mut exp_trem: Vec<u16> = othr.iter().filter(|x| !nthr.contains(x)).cloned().collect();
                    let mut exp_tadd: Vec<u16> = nthr.iter().filter(|x| !othr.contains(x)).cloned().collect();
                    let mut got_trem = Vec::new();
                    let mut got_tadd = Vec::new();
                    for i in 0..dirties.dirty_threats.len {
                        let d = dirties.dirty_threats.data[i];
                        let idx = threat_make_index(c, dirty_pc(d), dirty_pc_sq(d), dirty_threatened_sq(d), dirty_threatened_pc(d), mir);
                        if (idx as usize) < THREAT_DIMENSIONS {
                            if dirty_add(d) { got_tadd.push(idx); } else { got_trem.push(idx); }
                        }
                    }
                    exp_trem.sort(); got_trem.sort(); exp_tadd.sort(); got_tadd.sort();
                    if exp_trem != got_trem || exp_tadd != got_tadd {
                        println!("  THR delta mismatch:");
                        let e1: Vec<u16> = exp_trem.iter().filter(|x| !got_trem.contains(x)).cloned().collect();
                        let g1: Vec<u16> = got_trem.iter().filter(|x| !exp_trem.contains(x)).cloned().collect();
                        let e2: Vec<u16> = exp_tadd.iter().filter(|x| !got_tadd.contains(x)).cloned().collect();
                        let g2: Vec<u16> = got_tadd.iter().filter(|x| !exp_tadd.contains(x)).cloned().collect();
                        println!("    missing removed {:?} extra removed {:?}", e1, g1);
                        println!("    missing added {:?} extra added {:?}", e2, g2);
                        println!("    dirty len {} entries:", dirties.dirty_threats.len);
                        for i in 0..dirties.dirty_threats.len {
                            let d = dirties.dirty_threats.data[i];
                            println!("      pc={} from={} to={} attacked={} add={} idx={}", dirty_pc(d), dirty_pc_sq(d), dirty_threatened_sq(d), dirty_threatened_pc(d), dirty_add(d), threat_make_index(c, dirty_pc(d), dirty_pc_sq(d), dirty_threatened_sq(d), dirty_threatened_pc(d), mir));
                        }
                        break;
                    }
                }
                break;
            }
            state = next;
        }
    }

    #[test]
    #[ignore]
    fn eval_timing_breakdown() {
        let raw_path = std::env::var("PIKAFISH_RAW").unwrap_or_else(|_| {
            r"C:\Users\30938\AppData\Local\Temp\pikafish.raw.nnue".to_string()
        });
        let raw = std::fs::read(&raw_path).expect("raw net");
        let net = LegacyNetwork::parse(&raw).expect("parse legacy net");
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        let urandom = std::time::Instant::now;
        // evaluate_state timing
        let state = derive_full(&net, &pos);
        let n = 20000;
        let t = urandom();
        let mut acc_val = 0i64;
        for _ in 0..n {
            acc_val += evaluate_state(&net, &state, &pos) as i64;
        }
        println!("evaluate_state: {:?} per call (sum {})", t.elapsed() / n, acc_val);
        // derive_incremental timing
        let moves = crate::movegen::generate_legal(&pos);
        let mv = moves[0];
        let mut child = pos.clone();
        let mut dirties = Dirties::default();
        let gc = child.gives_check(mv);
        child.do_move_with_check(mv, gc, &mut dirties);
        let t = urandom();
        let mut out_state = AccState::empty();
        for _ in 0..n {
            derive_incremental_into(&net, &state, &child, &dirties, &mut out_state);
            std::hint::black_box(&out_state);
        }
        println!("derive_incremental: {:?} per call", t.elapsed() / n);
        // derive_full timing
        let t = urandom();
        for _ in 0..2000 {
            let st = derive_full(&net, &pos);
            std::hint::black_box(&st);
        }
        println!("derive_full: {:?} per call", t.elapsed() / 2000);

        // do_move / undo_move timing (quiet + capture)
        let mut p2 = pos.clone();
        let quiet = moves.iter().copied().find(|&m| !p2.capture(m)).unwrap();
        let t = urandom();
        for _ in 0..20000 {
            p2.do_move(quiet);
            p2.undo_move(quiet);
        }
        println!("do_move+undo quiet: {:?}", t.elapsed() / 20000);
        let mut p3 = pos.clone();
        let cap = crate::movegen::generate_legal(&p3)
            .into_iter()
            .find(|&m| p3.capture(m));
        if let Some(cap) = cap {
            let t = urandom();
            for _ in 0..20000 {
                p3.do_move(cap);
                p3.undo_move(cap);
            }
            println!("do_move+undo capture: {:?}", t.elapsed() / 20000);
        }
        // legal + gives_check over all pseudo moves
        let p4 = pos.clone();
        let t = urandom();
        let mut cnt = 0usize;
        for _ in 0..2000 {
            let mut pseudo = crate::movegen::MoveList::new();
            crate::movegen::generate_pseudo(&p4, crate::movegen::GenType::All, &mut pseudo);
            for &m in pseudo.as_slice() {
                if p4.legal(m) { cnt += 1; }
                if p4.gives_check(m) { cnt += 1; }
            }
        }
        println!("legal+gives_check per pseudo move: {:?} (cnt {})", t.elapsed() / 2000 / 44, cnt);
        // TT probe/store
        let tt = crate::tt::TranspositionTable::new(16);
        let key = p4.key();
        let t = urandom();
        for i in 0..20000u64 {
            tt.store(key ^ i, crate::types::Move::make(4, 13), 10, 10, 5, crate::tt::BOUND_LOWER, 0, false);
            std::hint::black_box(tt.probe(key ^ i, 0, 0));
        }
        println!("tt store+probe: {:?}", t.elapsed() / 20000);
    }

    #[test]
    #[ignore]
    fn transformed_nnz_stats() {
        let raw_path = std::env::var("PIKAFISH_RAW").unwrap_or_else(|_| {
            r"C:\Users\30938\AppData\Local\Temp\pikafish.raw.nnue".to_string()
        });
        let raw = std::fs::read(&raw_path).expect("raw net");
        let net = LegacyNetwork::parse(&raw).expect("parse legacy net");
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        let mut rng = 0x12345678u64;
        let mut total_nnz = 0usize;
        let mut positions = 0usize;
        for _ in 0..40 {
            let st = derive_full(&net, &pos);
            let mut transformed = [0u8; L1];
            let stm = pos.side_to_move.index();
            let opp = pos.side_to_move.flip().index();
            transform_perspective(&st.acc[stm], &mut transformed, 0);
            transform_perspective(&st.acc[opp], &mut transformed, 1);
            let nnz = transformed.iter().filter(|&&x| x != 0).count();
            total_nnz += nnz;
            positions += 1;
            let moves = crate::movegen::generate_legal(&pos);
            if moves.is_empty() { break; }
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            let k = (rng.wrapping_mul(2685821657736338717) as usize) % moves.len();
            pos.do_move(moves[k]);
        }
        println!("avg nnz = {}/1024 over {} positions", total_nnz / positions, positions);
    }

    #[test]
    #[ignore]
    fn evaluates_real_network() {
        let raw_path = std::env::var("PIKAFISH_RAW").unwrap_or_else(|_| {
            r"C:\Users\30938\AppData\Local\Temp\pikafish.raw.nnue".to_string()
        });
        let raw = std::fs::read(&raw_path).expect("raw net");
        let net = LegacyNetwork::parse(&raw).expect("parse legacy net");
        assert_eq!(net.stacks.len(), LAYER_STACKS);
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        let mut acc = Accumulator::new(&net);
        let v = evaluate(&net, &mut acc, &pos);
        println!("startpos eval = {}", v);
        // Mirrored position should evaluate the same (within rounding).
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR b - - 0 1")
            .unwrap();
        let v2 = evaluate(&net, &mut acc, &pos);
        println!("startpos (black to move) eval = {}", v2);
    }
}

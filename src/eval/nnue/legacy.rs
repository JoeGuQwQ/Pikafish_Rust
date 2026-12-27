//! Legacy NNUE architecture: HalfKAv2_hm (24 buckets) + FullThreats, 16 layer stacks,
//! LEB128-compressed feature-transformer tables, `OutputScale = 16`.
//!
//! This is the architecture of the default `pikafish.nnue` shipped with the baseline.

use crate::bitboard::pop_lsb;
use crate::eval::nnue::features::*;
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
    /// fc_0: 32 -> weights laid out as `[out][in]`, each row L1 bytes.
    pub fc0_bias: [i32; L2],
    pub fc0_weights: Vec<i8>, // L2 * L1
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
            let mut fc1_bias = [0i32; L3];
            for b in fc1_bias.iter_mut() {
                *b = r.i32()?;
            }
            let fc1_weights = r.i8_vec(L3 * (L2 * 2))?;
            let fc2_bias = r.i32()?;
            let fc2_weights = r.i8_vec(L2 * 2 + L3 * 2)?;
            stacks.push(LegacyStack {
                fc0_bias,
                fc0_weights,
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

fn affine(input: &[u8], weights: &[i8], bias: &[i32], inp_dims: usize, out_dims: usize, out: &mut [i32]) {
    for j in 0..out_dims {
        let row = &weights[j * inp_dims..(j + 1) * inp_dims];
        out[j] = bias[j].wrapping_add(simd::dot_u8_i8(input, row, inp_dims));
    }
}

impl LegacyStack {
    pub fn propagate(&self, transformed: &[u8; L1]) -> (i32, i32) {
        // fc_0: 1024 -> 32
        let mut fc0_out = [0i32; L2];
        affine(transformed, &self.fc0_weights, &self.fc0_bias, L1, L2, &mut fc0_out);

        // pair activations: concat[0..32] = sqr_clipped_relu(fc0), concat[32..64] = clipped_relu(fc0)
        let mut concat = [0u8; L2 * 2 + L3 * 2];
        for i in 0..L2 {
            let sqr = ((fc0_out[i] as i64) * (fc0_out[i] as i64)) >> (2 * (WEIGHT_SCALE_BITS + 1) + 7);
            concat[i] = sqr.min(127) as u8;
            let clip = (fc0_out[i] >> (WEIGHT_SCALE_BITS + 1)).clamp(0, 127);
            concat[L2 + i] = clip as u8;
        }

        // fc_1: 64 -> 32
        let mut fc1_out = [0i32; L3];
        affine(
            &concat[..L2 * 2],
            &self.fc1_weights,
            &self.fc1_bias,
            L2 * 2,
            L3,
            &mut fc1_out,
        );

        for i in 0..L3 {
            let sqr = ((fc1_out[i] as i64) * (fc1_out[i] as i64)) >> (2 * WEIGHT_SCALE_BITS + 7);
            concat[L2 * 2 + i] = sqr.min(127) as u8;
            let clip = (fc1_out[i] >> WEIGHT_SCALE_BITS).clamp(0, 127);
            concat[L2 * 2 + L3 + i] = clip as u8;
        }

        // fc_2: 128 -> 1
        let mut fc2_out = [0i32; 1];
        affine(
            &concat,
            &self.fc2_weights,
            std::slice::from_ref(&self.fc2_bias),
            L2 * 2 + L3 * 2,
            1,
            &mut fc2_out,
        );

        let skip_0 = fc0_out[L2 - 2] - fc0_out[L2 - 1];
        let fwd_out = fc2_out[0] + skip_0;

        let multiplier: i64 = 600 * OUTPUT_SCALE as i64;
        let denominator: i64 = HIDDEN_ONE_VAL * (1i64 << WEIGHT_SCALE_BITS) * 2;
        let positional = ((fwd_out as i64 * multiplier) / denominator) as i32;
        (positional, 0)
    }
}

pub const MAX_ACTIVE_PSQ: usize = 32;
pub const MAX_ACTIVE_THREAT: usize = 96;

/// Self-contained accumulator state for one position (both perspectives) plus
/// the active feature lists needed to derive the next state incrementally.
#[derive(Clone)]
pub struct AccState {
    pub acc: [[i16; L1]; 2],
    pub psqt: [[i32; PSQT_BUCKETS]; 2],
    pub psq_list: [[u16; MAX_ACTIVE_PSQ]; 2],
    pub psq_len: [usize; 2],
    pub thr_list: [[u16; MAX_ACTIVE_THREAT]; 2],
    pub thr_len: [usize; 2],
    pub bucket: [usize; 2],
    pub mirror: [bool; 2],
}

impl AccState {
    pub fn empty() -> AccState {
        AccState {
            acc: [[0i16; L1]; 2],
            psqt: [[0i32; PSQT_BUCKETS]; 2],
            psq_list: [[0u16; MAX_ACTIVE_PSQ]; 2],
            thr_list: [[0u16; MAX_ACTIVE_THREAT]; 2],
            psq_len: [0; 2],
            thr_len: [0; 2],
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
    out.psq_len[c] = halfka_active_psq_into(pos, perspective, bucket, mirror, &mut out.psq_list[c]);
    out.thr_len[c] = threat_active_indices_into(pos, perspective, mirror, &mut out.thr_list[c]);
    out.acc[c].copy_from_slice(&net.biases);
    out.psqt[c] = [0i32; PSQT_BUCKETS];
    for i in 0..out.psq_len[c] {
        let idx = out.psq_list[c][i] as usize;
        add_psq_row(
            &mut out.acc[c],
            &mut out.psqt[c],
            &net.weights,
            &net.psqt_weights,
            idx,
        );
    }
    for i in 0..out.thr_len[c] {
        let idx = out.thr_list[c][i] as usize;
        add_threat_row(
            &mut out.acc[c],
            &mut out.psqt[c],
            &net.threat_weights,
            &net.threat_psqt_weights,
            idx,
        );
    }
}

fn sub_psq_row(
    acc: &mut [i16; L1],
    psqt: &mut [i32; PSQT_BUCKETS],
    w: &[i8],
    pw: &[i32],
    idx: usize,
) {
    let row = &w[idx * L1..(idx + 1) * L1];
    simd::sub_i8_row(acc, row);
    let prow = &pw[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
    for j in 0..PSQT_BUCKETS {
        psqt[j] = psqt[j].wrapping_sub(prow[j]);
    }
}

fn sub_threat_row(
    acc: &mut [i16; L1],
    psqt: &mut [i32; PSQT_BUCKETS],
    w: &[i8],
    pw: &[i32],
    idx: usize,
) {
    let row = &w[idx * L1..(idx + 1) * L1];
    simd::sub_i8_row(acc, row);
    let prow = &pw[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
    for j in 0..PSQT_BUCKETS {
        psqt[j] = psqt[j].wrapping_sub(prow[j]);
    }
}

/// Full refresh of both perspectives from scratch.
pub fn derive_full(net: &LegacyNetwork, pos: &Position) -> AccState {
    let mut out = AccState::empty();
    for c in 0..2 {
        refresh_perspective_full(&mut out, net, pos, c);
    }
    out
}

/// Derives the accumulator for `pos` from the parent state, updating only the
/// changed features; falls back to a full refresh of a perspective when its
/// bucket or mirror flag changed.
pub fn derive_incremental(net: &LegacyNetwork, parent: &AccState, pos: &Position) -> AccState {
    let mut out = AccState::empty();
    derive_incremental_into(net, parent, pos, &mut out);
    out
}

/// In-place variant of `derive_incremental` that avoids zero-initializing and
/// copying the destination buffer.
pub fn derive_incremental_into(
    net: &LegacyNetwork,
    parent: &AccState,
    pos: &Position,
    out: &mut AccState,
) {
    for c in 0..2 {
        let perspective = if c == 0 { Color::White } else { Color::Black };
        let (bucket, mirror) = halfka_feature_bucket(pos, perspective);
        if bucket != parent.bucket[c] || mirror != parent.mirror[c] {
            refresh_perspective_full(out, net, pos, c);
            continue;
        }
        out.bucket[c] = bucket;
        out.mirror[c] = mirror;
        let npsq = halfka_active_psq_into(pos, perspective, bucket, mirror, &mut out.psq_list[c]);
        let nthr = threat_active_indices_into(pos, perspective, mirror, &mut out.thr_list[c]);
        out.psq_len[c] = npsq;
        out.thr_len[c] = nthr;
        out.acc[c] = parent.acc[c];
        out.psqt[c] = parent.psqt[c];

        let old_psq = &parent.psq_list[c][..parent.psq_len[c]];
        let new_psq = &out.psq_list[c][..npsq];
        for &idx in old_psq {
            if !new_psq.contains(&idx) {
                sub_psq_row(
                    &mut out.acc[c],
                    &mut out.psqt[c],
                    &net.weights,
                    &net.psqt_weights,
                    idx as usize,
                );
            }
        }
        for &idx in new_psq {
            if !old_psq.contains(&idx) {
                add_psq_row(
                    &mut out.acc[c],
                    &mut out.psqt[c],
                    &net.weights,
                    &net.psqt_weights,
                    idx as usize,
                );
            }
        }
        let old_thr = &parent.thr_list[c][..parent.thr_len[c]];
        let new_thr = &out.thr_list[c][..nthr];
        for &idx in old_thr {
            if !new_thr.contains(&idx) {
                sub_threat_row(
                    &mut out.acc[c],
                    &mut out.psqt[c],
                    &net.threat_weights,
                    &net.threat_psqt_weights,
                    idx as usize,
                );
            }
        }
        for &idx in new_thr {
            if !old_thr.contains(&idx) {
                add_threat_row(
                    &mut out.acc[c],
                    &mut out.psqt[c],
                    &net.threat_weights,
                    &net.threat_psqt_weights,
                    idx as usize,
                );
            }
        }
    }
}

/// Evaluates a previously computed accumulator state on `pos`.
pub fn evaluate_state(net: &LegacyNetwork, state: &AccState, pos: &Position) -> i32 {
    let stm = pos.side_to_move.index();
    let opp = pos.side_to_move.flip().index();
    let bucket = layer_stack_bucket(pos);
    let psqt = (state.psqt[stm][bucket] - state.psqt[opp][bucket]) / 2;
    let mut transformed = [0u8; L1];
    transform_perspective(&state.acc[stm], &mut transformed, 0);
    transform_perspective(&state.acc[opp], &mut transformed, 1);
    let (positional, _) = net.stacks[bucket].propagate(&transformed);
    psqt / OUTPUT_SCALE + positional / OUTPUT_SCALE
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
            pos.do_move(m);
            state = derive_incremental(&net, &state, &pos);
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
        child.do_move(mv);
        let t = urandom();
        for _ in 0..n {
            let st = derive_incremental(&net, &state, &child);
            std::hint::black_box(&st);
        }
        println!("derive_incremental: {:?} per call", t.elapsed() / n);
        // derive_full timing
        let t = urandom();
        for _ in 0..2000 {
            let st = derive_full(&net, &pos);
            std::hint::black_box(&st);
        }
        println!("derive_full: {:?} per call", t.elapsed() / 2000);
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

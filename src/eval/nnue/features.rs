//! NNUE input features for the supported architectures.
//!
//! Both the legacy `HalfKAv2_hm` (24 PSQ buckets) and the newer `K6H4`
//! (4 blocks) feature sets share the same piece-square offset table and
//! king-bucket / mirror rules. Threats come from `FullThreats` (identical
//! enumeration, different hash value per generation).

use std::sync::OnceLock;

use crate::attacks::*;
use crate::bitboard::*;
use crate::position::{valid_bb, Position};
use crate::types::*;

pub const PS_NB: usize = 689;
pub const PSQ_DIMENSIONS: usize = 6 * 4 * PS_NB; // 16536 (HalfKAv2_hm, 24 buckets)
pub const THREAT_DIMENSIONS: usize = 45547;
pub const ALL_PIECES: [u8; 14] = [
    W_ROOK, W_ADVISOR, W_CANNON, W_PAWN, W_KNIGHT, W_BISHOP, W_KING, B_ROOK, B_ADVISOR,
    B_CANNON, B_PAWN, B_KNIGHT, B_BISHOP, B_KING,
];

pub const HALFKA_HASH: u32 = 0x7f234cb8;
pub const FULL_THREATS_HASH: u32 = 0x2e6b9d04;
pub const K6H4_HASH: u32 = 0xab005cef;
pub const FULL_THREATS_NEW_HASH: u32 = 0x2c41eaea;

pub const LEGACY_MID_BALANCE: u64 = 0xa4a92a74e989d3a7;
pub const K6H4_MID_BALANCE: u64 = 0xa4a9285316e9d3a7;

/// Number of valid squares for each piece, and the cumulative offsets.
/// Identical for HalfKAv2_hm and K6H4.
pub fn psq_offsets() -> &'static [[u16; SQUARE_NB]; PIECE_NB] {
    static OFFSETS: OnceLock<[[u16; SQUARE_NB]; PIECE_NB]> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        let mut offsets = [[0u16; SQUARE_NB]; PIECE_NB];
        let mut cumulative = 0u16;
        for &pc in &ALL_PIECES {
            let bb = valid_bb(pc);
            for sq in 0..SQUARE_NB {
                if bb & square_bb(sq) != 0 {
                    offsets[pc as usize][sq] = cumulative;
                    cumulative += 1;
                }
            }
        }
        debug_assert_eq!(cumulative as usize, PS_NB);
        offsets
    })
}

// ---------------------------------------------------------------------------
// King bucket & mirror tables (shared)
// ---------------------------------------------------------------------------

const KING_BUCKETS_RAW: [u8; SQUARE_NB] = [
    // Stored as (mirror << 3) | bucket. M(x) = (1 << 3) | x.
    0, 0, 0, 0, 1, 8, 0, 0, 0, // rank 0
    0, 0, 0, 2, 3, 10, 0, 0, 0, // rank 1
    0, 0, 0, 4, 5, 12, 0, 0, 0, // rank 2
    0, 0, 0, 0, 0, 0, 0, 0, 0, // rank 3
    0, 0, 0, 0, 0, 0, 0, 0, 0, // rank 4
    0, 0, 0, 0, 0, 0, 0, 0, 0, // rank 5
    0, 0, 0, 0, 0, 0, 0, 0, 0, // rank 6
    0, 0, 0, 4, 5, 12, 0, 0, 0, // rank 7
    0, 0, 0, 2, 3, 10, 0, 0, 0, // rank 8
    0, 0, 0, 0, 1, 8, 0, 0, 0, // rank 9
];

/// Returns `(king_bucket, mirror)` for the given king squares and mid-mirror flag.
#[inline]
pub fn king_bucket(ksq: usize, oksq: usize, mid_mirror: bool) -> (usize, bool) {
    let kb_raw = KING_BUCKETS_RAW[ksq];
    let kb = (kb_raw & 7) as usize;
    let ok = KING_BUCKETS_RAW[oksq];
    let ok_bucket = (ok & 7) as usize;
    let mirror = (kb_raw >> 3) != 0
        || ((kb & 1) != 0
            && ((ok >> 3) != 0 || ((ok_bucket & 1) != 0 && mid_mirror)));
    (kb, mirror)
}

/// Index map: applies file mirror first, then rank flip for black perspective.
#[inline(always)]
pub fn index_map(mirror: bool, rotate: bool, s: usize) -> usize {
    const MAP: [[usize; SQUARE_NB]; 4] = {
        let mut maps = [[0; SQUARE_NB]; 4];
        let mut sq = 0;
        while sq < SQUARE_NB {
            maps[0][sq] = sq;
            maps[1][sq] = flip_file(sq);
            maps[2][sq] = flip_rank(sq);
            maps[3][sq] = flip_rank(flip_file(sq));
            sq += 1;
        }
        maps
    };
    MAP[mirror as usize + 2 * rotate as usize][s]
}

// ---------------------------------------------------------------------------
// Mid-mirror encoding
// ---------------------------------------------------------------------------

/// Precomputed K6H4 mid-mirror encoding for every (piece, square).
pub fn k6h4_mid_encoding_table() -> &'static [[u64; SQUARE_NB]; PIECE_NB] {
    static TABLE: OnceLock<[[u64; SQUARE_NB]; PIECE_NB]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0u64; SQUARE_NB]; PIECE_NB];
        for pc in 0..PIECE_NB as u8 {
            if pc == 0 || pc == 8 {
                continue;
            }
            for sq in 0..SQUARE_NB {
                t[pc as usize][sq] = k6h4_mid_encoding_piece(pc, sq);
            }
        }
        t
    })
}

#[inline]
pub fn legacy_mid_encoding_piece(pc: u8, sq: usize) -> u64 {
    let pt = type_of(pc);
    let c = color_of(pc);
    let f = file_of(sq);
    let r = rank_of(sq);
    if f != FILE_E && pt != KING {
        let r_ = if c == Color::White { r } else { RANK_9 - r };
        let f_ = if f < FILE_E { f } else { FILE_I - f };
        let shifts: [[u8; 2]; 8] = [
            [0, 0],
            [44, 0],
            [60, 36],
            [47, 7],
            [53, 21],
            [50, 14],
            [57, 29],
            [0, 0],
        ];
        let (s1, s2) = (shifts[pt as usize][0], shifts[pt as usize][1]);
        let base = (1u64 << s1) | ((u64::from((FILE_D - f_) as u32 * 10 + r_ as u32)) << s2);
        if f < FILE_E {
            base
        } else {
            (0u64).wrapping_sub(base)
        }
    } else if f != FILE_E && pt == KING {
        1u64 << 63
    } else {
        0
    }
}

#[inline]
fn k6h4_mid_encoding_piece(pc: u8, sq: usize) -> u64 {
    let pt = type_of(pc);
    let c = color_of(pc);
    let f = file_of(sq);
    let r = rank_of(sq);
    if f != FILE_E && pt != KING {
        let r_ = if c == Color::White { r } else { RANK_9 - r };
        let f_ = if f < FILE_E { f } else { FILE_I - f };
        let shifts: [[u8; 2]; 8] = [
            [0, 0],
            [44, 0],
            [60, 38],
            [47, 7],
            [53, 21],
            [50, 14],
            [57, 35],
            [0, 0],
        ];
        let (s1, s2) = (shifts[pt as usize][0], shifts[pt as usize][1]);
        let mut square = ((FILE_D - f_) as u64) * 10 + r_ as u64;
        if pt == ADVISOR {
            square = r_ as u64 / 2;
        } else if pt == BISHOP {
            square = if f_ == FILE_A { 2 } else { r_ as u64 / 4 };
        } else if pt == PAWN {
            square = 82 * square + (square * square) % 41;
        }
        let base = (1u64 << s1) | (square << s2);
        if f < FILE_E {
            base
        } else {
            (0u64).wrapping_sub(base)
        }
    } else if f != FILE_E && pt == KING {
        1u64 << 63
    } else {
        0
    }
}

pub fn mid_encoding(pos: &Position, c: Color, k6h4: bool) -> u64 {
    if !k6h4 {
        return pos.mid_encoding[c.index()];
    }
    let mut enc = K6H4_MID_BALANCE;
    let mut b = pos.pieces_color(c);
    while b != 0 {
        let s = pop_lsb(&mut b);
        let pc = pos.piece_on(s);
        enc = enc.wrapping_add(k6h4_mid_encoding_piece(pc, s));
    }
    enc
}

#[inline]
pub fn requires_mid_mirror_enc(me: u64, mo: u64) -> bool {
    ((1u64 << 63) & me & mo) != 0
        && (me < K6H4_MID_BALANCE || (me == K6H4_MID_BALANCE && mo < K6H4_MID_BALANCE))
}

pub fn requires_mid_mirror(pos: &Position, c: Color, _k6h4: bool) -> bool {
    requires_mid_mirror_enc(
        pos.mid_encoding[c.index()],
        pos.mid_encoding[c.flip().index()],
    )
}

// ---------------------------------------------------------------------------
// HalfKAv2_hm PSQ features (legacy network)
// ---------------------------------------------------------------------------

pub const ATTACK_BUCKET_NB: usize = 4;

#[inline]
pub fn halfka_attack_bucket(pos: &Position, c: Color) -> usize {
    let rook = pos.count_color_type(c, ROOK) != 0;
    let knight = pos.count_color_type(c, KNIGHT) != 0;
    let cannon = pos.count_color_type(c, CANNON) != 0;
    (rook as usize) * 2 + ((knight || cannon) as usize)
}

/// Returns `(attack_bucket, king_bucket, mirror)` for a K6H4 perspective.
pub fn k6h4_feature_bucket(pos: &Position, perspective: Color) -> (usize, usize, bool) {
    let ksq = pos.king_square(perspective);
    let oksq = pos.king_square(perspective.flip());
    let (king_bucket, mirror) = king_bucket(ksq, oksq, requires_mid_mirror(pos, perspective, true));
    let attack_bucket = k6h4_block(pos, perspective);
    (attack_bucket, king_bucket, mirror)
}

/// Returns `(bucket, mirror)` for a perspective.
pub fn halfka_feature_bucket(pos: &Position, perspective: Color) -> (usize, bool) {
    let ksq = pos.king_square(perspective);
    let oksq = pos.king_square(perspective.flip());
    let (king_bucket, mirror) = king_bucket(ksq, oksq, requires_mid_mirror(pos, perspective, false));
    let attack_bucket = halfka_attack_bucket(pos, perspective);
    (king_bucket * ATTACK_BUCKET_NB + attack_bucket, mirror)
}

pub fn halfka_make_index(
    perspective: Color,
    s: usize,
    pc: u8,
    bucket: usize,
    mirror: bool,
) -> usize {
    let s = index_map(mirror, perspective == Color::Black, s);
    let pc = if perspective == Color::Black {
        flip_piece(pc)
    } else {
        pc
    };
    psq_offsets()[pc as usize][s] as usize + PS_NB * bucket
}

/// Fixed-capacity variant of `halfka_active_psq` (no allocation).
pub fn halfka_active_psq_into(
    pos: &Position,
    perspective: Color,
    bucket: usize,
    mirror: bool,
    out: &mut [u16; 32],
) -> usize {
    let offsets = psq_offsets();
    let flip = if perspective == Color::Black { 8 } else { 0 };
    let mut n = 0usize;
    let mut b = pos.pieces();
    while b != 0 {
        let s = pop_lsb(&mut b);
        if n >= 32 {
            break;
        }
        let pc = pos.piece_on(s) as usize ^ flip;
        let s2 = index_map(mirror, perspective == Color::Black, s);
        let idx = offsets[pc][s2] as usize + PS_NB * bucket;
        out[n] = idx as u16;
        n += 1;
    }
    n
}

/// Fixed-capacity threat feature enumeration (no allocation).
pub fn threat_active_indices_into(
    pos: &Position,
    perspective: Color,
    mirror: bool,
    out: &mut [u16; 96],
) -> usize {
    let occupied = pos.pieces();
    let mut n = 0usize;
    // Pawns with no occupied target cannot contribute a threat. Crossed
    // pawns can also attack horizontally, without wrapping around a file.
    let beside = shift(occupied, 1) | shift(occupied, -1);
    let mut bb = occupied ^ pos.pieces_type(PAWN);
    bb |= pos.pieces_color_type(Color::White, PAWN) & (shift(occupied, -9) | (beside & HALF_BB[1]));
    bb |= pos.pieces_color_type(Color::Black, PAWN) & (shift(occupied, 9) | (beside & HALF_BB[0]));
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        let attacker = pos.piece_on(from);
        let pt = type_of(attacker);
        let attacks = if pt == PAWN {
            pawn_attacks(color_of(attacker), from)
        } else {
            attacks_bb(pt, from, occupied)
        } & occupied;
        let mut a = attacks;
        while a != 0 {
            let to = pop_lsb(&mut a);
            let attacked = pos.piece_on(to);
            let idx = threat_make_index(perspective, attacker, from, to, attacked, mirror);
            if (idx as usize) < THREAT_DIMENSIONS && n < 96 {
                out[n] = idx;
                n += 1;
            }
        }
    }
    n
}

/// Active PSQ feature indices for one perspective (up to 32).
pub fn halfka_active_psq(
    pos: &Position,
    perspective: Color,
    bucket: usize,
    mirror: bool,
    out: &mut Vec<u16>,
) {
    out.clear();
    let offsets = psq_offsets();
    let flip = if perspective == Color::Black { 8 } else { 0 };
    let mut b = pos.pieces();
    while b != 0 {
        let s = pop_lsb(&mut b);
        let pc = pos.piece_on(s) as usize ^ flip;
        let s2 = index_map(mirror, perspective == Color::Black, s);
        let idx = offsets[pc][s2] as usize + PS_NB * bucket;
        out.push(idx as u16);
    }
}

// ---------------------------------------------------------------------------
// FullThreats features
// ---------------------------------------------------------------------------

/// Valid (attacker, attacked) piece pairs from the reference implementation.
/// Rows/cols are indexed by piece value 0..15.
const VALID_PAIRS: [[u8; PIECE_NB]; PIECE_NB] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1],
    [0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1],
    [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0],
];

const THREAT_OFFSETS_LEN: usize = PIECE_NB * SQUARE_NB * SQUARE_NB * PIECE_NB;

const fn threat_offset_index(attacker: usize, from: usize, to: usize, attacked: usize) -> usize {
    ((attacker * SQUARE_NB + from) * SQUARE_NB + to) * PIECE_NB + attacked
}

fn threat_offsets() -> &'static Vec<u16> {
    static OFFSETS: OnceLock<Vec<u16>> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        let mut t = vec![THREAT_DIMENSIONS as u16; THREAT_OFFSETS_LEN];
        let mut cumulative = 0u16;
        for &attacker in &ALL_PIECES {
            let pt = type_of(attacker);
            let c = color_of(attacker);
            let valid_from = valid_bb(attacker);
            for from in 0..SQUARE_NB {
                if valid_from & square_bb(from) == 0 {
                    continue;
                }
                let attacks: Bitboard = if pt == PAWN {
                    pawn_attacks(c, from)
                } else if pt == CANNON {
                    // Possible cannon attacks: adjacent square acts as the screen.
                    sliding_attack(CANNON, from, unconstrained_king_attacks(from))
                } else {
                    attacks_bb(pt, from, 0)
                };
                for &attacked in &ALL_PIECES {
                    if VALID_PAIRS[attacker as usize][attacked as usize] == 0 {
                        continue;
                    }
                    let mut targets = attacks & valid_bb(attacked);
                    while targets != 0 {
                        let to = pop_lsb(&mut targets);
                        let enemy = c != color_of(attacked);
                        let same_file = file_of(from) == file_of(to);
                        let same_rank = rank_of(from) == rank_of(to);
                        let semi_excluded = pt == type_of(attacked)
                            && (pt != PAWN
                                || (enemy && same_file)
                                || (!enemy && same_rank))
                            && pt != KNIGHT;
                        if !semi_excluded || from > to {
                            t[threat_offset_index(attacker as usize, from, to, attacked as usize)] =
                                cumulative;
                            cumulative += 1;
                        }
                    }
                }
            }
        }
        debug_assert_eq!(cumulative as usize, THREAT_DIMENSIONS);
        t
    })
}

#[inline]
pub fn threat_make_index(
    perspective: Color,
    attacker: u8,
    from: usize,
    to: usize,
    attacked: u8,
    mirror: bool,
) -> u16 {
    let rotate = perspective == Color::Black;
    let from = index_map(mirror, rotate, from);
    let to = index_map(mirror, rotate, to);
    let (attacker, attacked) = if rotate {
        (flip_piece(attacker), flip_piece(attacked))
    } else {
        (attacker, attacked)
    };
    threat_offsets()[threat_offset_index(attacker as usize, from, to, attacked as usize)]
}

/// Active threat feature indices for one perspective (up to 64).
pub fn threat_active_indices(
    pos: &Position,
    perspective: Color,
    mirror: bool,
    out: &mut Vec<u16>,
) {
    out.clear();
    let occupied = pos.pieces();
    let mut bb = occupied;
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        let attacker = pos.piece_on(from);
        let pt = type_of(attacker);
        let attacks = if pt == PAWN {
            pawn_attacks(color_of(attacker), from)
        } else {
            attacks_bb(pt, from, occupied)
        } & occupied;
        let mut a = attacks;
        while a != 0 {
            let to = pop_lsb(&mut a);
            let attacked = pos.piece_on(to);
            let idx = threat_make_index(perspective, attacker, from, to, attacked, mirror);
            if (idx as usize) < THREAT_DIMENSIONS {
                out.push(idx);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// K6H4 PSQ features (newer network)
// ---------------------------------------------------------------------------

pub const K6H4_BLOCK_DIMENSIONS: usize = 6 * PS_NB;
pub const K6H4_DIMENSIONS: usize = 4 * K6H4_BLOCK_DIMENSIONS;

#[inline]
pub fn k6h4_block(pos: &Position, perspective: Color) -> usize {
    let rook = pos.count_color_type(perspective, ROOK) != 0;
    let knight_or_cannon =
        pos.count_color_type(perspective, KNIGHT) != 0 || pos.count_color_type(perspective, CANNON) != 0;
    (rook as usize) * 2 + (knight_or_cannon as usize)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct K6h4Block {
    pub attack_bucket: u8,
    pub mirror: bool,
}

#[inline]
pub fn k6h4_block_state(pos: &Position) -> [K6h4Block; 2] {
    let mut st = [K6h4Block::default(); 2];
    for c in [Color::White, Color::Black] {
        let (_, mirror) = king_bucket(
            pos.king_square(c),
            pos.king_square(c.flip()),
            requires_mid_mirror(pos, c, true),
        );
        st[c.index()] = K6h4Block {
            attack_bucket: k6h4_block(pos, c) as u8,
            mirror,
        };
    }
    st
}

#[inline]
pub fn k6h4_make_index(
    perspective: Color,
    s: usize,
    pc: u8,
    block: usize,
    king_bucket_idx: usize,
    mirror: bool,
) -> usize {
    let s = index_map(mirror, perspective == Color::Black, s);
    let pc = if perspective == Color::Black {
        flip_piece(pc)
    } else {
        pc
    };
    block * K6H4_BLOCK_DIMENSIONS
        + psq_offsets()[pc as usize][s] as usize
        + PS_NB * king_bucket_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psq_offset_count() {
        let o = psq_offsets();
        let max = ALL_PIECES
            .iter()
            .map(|&pc| {
                let bb = valid_bb(pc);
                let mut m = 0u16;
                for s in 0..SQUARE_NB {
                    if bb & square_bb(s) != 0 {
                        m = o[pc as usize][s];
                    }
                }
                m
            })
            .max()
            .unwrap();
        assert_eq!(max, 688);
    }

    #[test]
    fn threat_offsets_count() {
        let t = threat_offsets();
        let mut count = 0usize;
        for &v in t.iter() {
            if (v as usize) < THREAT_DIMENSIONS {
                count += 1;
            }
        }
        assert_eq!(count, THREAT_DIMENSIONS);
    }

    #[test]
    fn king_bucket_sanity() {
        // e0 king bucket 1, no mirror; d0 king bucket 0 with mirror.
        let (kb, mirror) = king_bucket(make_square(4, 0), make_square(4, 9), false);
        assert_eq!(kb, 1);
        assert!(!mirror);
        let (kb, mirror) = king_bucket(make_square(5, 0), make_square(4, 9), false);
        assert_eq!(kb, 0);
        assert!(mirror);
    }
}

//! 90-square bitboard (u128) constants and helpers.

use crate::types::*;

pub const PALACE: Bitboard = (0x70381Cu128 << 64) | 0xE07038u128;
pub const FILE_A_BB: Bitboard = (0x20100u128 << 64) | 0x8040201008040201u128;
pub const FILE_B_BB: Bitboard = FILE_A_BB << 1;
pub const FILE_C_BB: Bitboard = FILE_A_BB << 2;
pub const FILE_D_BB: Bitboard = FILE_A_BB << 3;
pub const FILE_E_BB: Bitboard = FILE_A_BB << 4;
pub const FILE_F_BB: Bitboard = FILE_A_BB << 5;
pub const FILE_G_BB: Bitboard = FILE_A_BB << 6;
pub const FILE_H_BB: Bitboard = FILE_A_BB << 7;
pub const FILE_I_BB: Bitboard = FILE_A_BB << 8;

pub const RANK0_BB: Bitboard = 0x1FF;
pub const RANK1_BB: Bitboard = RANK0_BB << 9;
pub const RANK2_BB: Bitboard = RANK0_BB << 18;
pub const RANK3_BB: Bitboard = RANK0_BB << 27;
pub const RANK4_BB: Bitboard = RANK0_BB << 36;
pub const RANK5_BB: Bitboard = RANK0_BB << 45;
pub const RANK6_BB: Bitboard = RANK0_BB << 54;
pub const RANK7_BB: Bitboard = RANK0_BB << 63;
pub const RANK8_BB: Bitboard = RANK0_BB << 72;
pub const RANK9_BB: Bitboard = RANK0_BB << 81;

pub const PAWN_FILE_BB: Bitboard = FILE_A_BB | FILE_C_BB | FILE_E_BB | FILE_G_BB | FILE_I_BB;

pub const HALF_BB: [Bitboard; 2] = [
    RANK0_BB | RANK1_BB | RANK2_BB | RANK3_BB | RANK4_BB,
    RANK5_BB | RANK6_BB | RANK7_BB | RANK8_BB | RANK9_BB,
];

pub const PAWN_BB: [Bitboard; 2] = [
    HALF_BB[1] | ((RANK3_BB | RANK4_BB) & PAWN_FILE_BB),
    HALF_BB[0] | ((RANK6_BB | RANK5_BB) & PAWN_FILE_BB),
];

#[inline(always)]
pub const fn square_bb(s: usize) -> Bitboard {
    1u128 << s
}

#[inline(always)]
pub const fn rank_bb(r: usize) -> Bitboard {
    RANK0_BB << (FILE_NB * r)
}

#[inline(always)]
pub const fn rank_bb_sq(s: usize) -> Bitboard {
    rank_bb(rank_of(s))
}

#[inline(always)]
pub const fn file_bb(f: usize) -> Bitboard {
    FILE_A_BB << f
}

#[inline(always)]
pub const fn file_bb_sq(s: usize) -> Bitboard {
    file_bb(file_of(s))
}

#[inline(always)]
pub const fn pop_lsb(b: &mut Bitboard) -> usize {
    let s = b.trailing_zeros() as usize;
    *b &= *b - 1;
    s
}

#[inline(always)]
pub const fn lsb(b: Bitboard) -> usize {
    b.trailing_zeros() as usize
}

#[inline(always)]
pub const fn popcount(b: Bitboard) -> u32 {
    b.count_ones()
}

#[inline(always)]
pub const fn more_than_one(b: Bitboard) -> bool {
    b & (b.wrapping_sub(1)) != 0
}

#[inline(always)]
pub fn shift(b: Bitboard, dir: i32) -> Bitboard {
    match dir {
        9 => (b & !RANK9_BB) << 9,
        -9 => b >> 9,
        18 => (b & !RANK9_BB & !RANK8_BB) << 18,
        -18 => b >> 18,
        1 => (b & !FILE_I_BB) << 1,
        -1 => (b & !FILE_A_BB) >> 1,
        10 => (b & !FILE_I_BB) << 10,
        -10 => (b & !FILE_A_BB) >> 10,
        8 => (b & !FILE_A_BB) << 8,
        -8 => (b & !FILE_I_BB) >> 8,
        _ => 0,
    }
}

#[inline(always)]
pub const fn distance_file(x: usize, y: usize) -> usize {
    let a = file_of(x);
    let b = file_of(y);
    if a > b {
        a - b
    } else {
        b - a
    }
}

#[inline(always)]
pub const fn distance_rank(x: usize, y: usize) -> usize {
    let a = rank_of(x);
    let b = rank_of(y);
    if a > b {
        a - b
    } else {
        b - a
    }
}

#[inline(always)]
pub const fn distance(x: usize, y: usize) -> usize {
    let df = distance_file(x, y);
    let dr = distance_rank(x, y);
    if df > dr {
        df
    } else {
        dr
    }
}

#[inline(always)]
pub const fn safe_destination(s: usize, step: i32) -> Bitboard {
    let to = s as i32 + step;
    if to >= 0 && (to as usize) < SQUARE_NB && distance(s, to as usize) <= 2 {
        1u128 << (to as usize)
    } else {
        0
    }
}

/// Returns a bitboard of squares occupied by pieces (u128).
#[inline(always)]
pub fn pretty_bitboard(b: Bitboard) -> String {
    let mut s = String::new();
    for r in (0..=9).rev() {
        for f in 0..=8 {
            let sq = make_square(f, r);
            s.push_str(if b & square_bb(sq) != 0 { " X " } else { " . " });
        }
        s.push_str(&format!(" {}\n", r));
    }
    s.push_str(" a  b  c  d  e  f  g  h  i\n");
    s
}

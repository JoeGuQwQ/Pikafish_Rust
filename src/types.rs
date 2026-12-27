//! Core chess type definitions shared by the whole engine.

pub type Key = u64;
pub type Bitboard = u128;

pub const WHITE: Color = Color::White;
pub const BLACK: Color = Color::Black;
pub const COLOR_NB: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Default)]
#[repr(u8)]
pub enum Color {
    #[default]
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }
    #[inline(always)]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
    #[inline(always)]
    pub const fn other(self) -> Color {
        self.flip()
    }
}

impl std::ops::Not for Color {
    type Output = Color;
    #[inline(always)]
    fn not(self) -> Color {
        self.flip()
    }
}

pub const NO_PIECE_TYPE: u8 = 0;
pub const ROOK: u8 = 1;
pub const ADVISOR: u8 = 2;
pub const CANNON: u8 = 3;
pub const PAWN: u8 = 4;
pub const KNIGHT: u8 = 5;
pub const BISHOP: u8 = 6;
pub const KING: u8 = 7;
pub const KNIGHT_TO: u8 = 8;
pub const PAWN_TO: u8 = 9;
pub const PIECE_TYPE_NB: usize = 8;

pub const NO_PIECE: u8 = 0;
pub const W_ROOK: u8 = 1;
pub const W_ADVISOR: u8 = 2;
pub const W_CANNON: u8 = 3;
pub const W_PAWN: u8 = 4;
pub const W_KNIGHT: u8 = 5;
pub const W_BISHOP: u8 = 6;
pub const W_KING: u8 = 7;
pub const B_ROOK: u8 = 9;
pub const B_ADVISOR: u8 = 10;
pub const B_CANNON: u8 = 11;
pub const B_PAWN: u8 = 12;
pub const B_KNIGHT: u8 = 13;
pub const B_BISHOP: u8 = 14;
pub const B_KING: u8 = 15;
pub const PIECE_NB: usize = 16;

#[inline(always)]
pub const fn make_piece(c: Color, pt: u8) -> u8 {
    (c as u8) * 8 + pt
}

#[inline(always)]
pub const fn type_of(pc: u8) -> u8 {
    pc & 7
}

#[inline(always)]
pub const fn color_of(pc: u8) -> Color {
    if pc & 8 != 0 {
        Color::Black
    } else {
        Color::White
    }
}

#[inline(always)]
pub const fn flip_piece(pc: u8) -> u8 {
    pc ^ 8
}

pub const PIECE_TO_CHAR: [char; 16] = [
    ' ', 'R', 'A', 'C', 'P', 'N', 'B', 'K', ' ', 'r', 'a', 'c', 'p', 'n', 'b', 'k',
];

pub fn piece_from_char(ch: char) -> Option<u8> {
    match ch {
        'R' => Some(W_ROOK),
        'A' => Some(W_ADVISOR),
        'C' => Some(W_CANNON),
        'P' => Some(W_PAWN),
        'N' => Some(W_KNIGHT),
        'B' => Some(W_BISHOP),
        'K' => Some(W_KING),
        'r' => Some(B_ROOK),
        'a' => Some(B_ADVISOR),
        'c' => Some(B_CANNON),
        'p' => Some(B_PAWN),
        'n' => Some(B_KNIGHT),
        'b' => Some(B_BISHOP),
        'k' => Some(B_KING),
        _ => None,
    }
}

pub const SQUARE_NB: usize = 90;
pub const SQ_NONE: usize = 90;

pub const SQ_A0: usize = 0;
pub const FILE_NB: usize = 9;
pub const RANK_NB: usize = 10;

pub const FILE_A: usize = 0;
pub const FILE_D: usize = 3;
pub const FILE_E: usize = 4;
pub const FILE_F: usize = 5;
pub const FILE_I: usize = 8;
pub const RANK_0: usize = 0;
pub const RANK_4: usize = 4;
pub const RANK_5: usize = 5;
pub const RANK_9: usize = 9;

#[inline(always)]
pub const fn make_square(f: usize, r: usize) -> usize {
    r * FILE_NB + f
}

#[inline(always)]
pub const fn file_of(s: usize) -> usize {
    s % FILE_NB
}

#[inline(always)]
pub const fn rank_of(s: usize) -> usize {
    s / FILE_NB
}

#[inline(always)]
pub const fn flip_rank(s: usize) -> usize {
    make_square(file_of(s), RANK_9 - rank_of(s))
}

#[inline(always)]
pub const fn flip_file(s: usize) -> usize {
    make_square(FILE_I - file_of(s), rank_of(s))
}

#[inline(always)]
pub const fn is_ok(s: usize) -> bool {
    s < SQUARE_NB
}

pub fn square_from_str(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let f = b[0].checked_sub(b'a')? as usize;
    let r = b[1].checked_sub(b'0')? as usize;
    if f < FILE_NB && r < RANK_NB {
        Some(make_square(f, r))
    } else {
        None
    }
}

pub fn square_to_string(s: usize) -> String {
    let mut out = String::with_capacity(2);
    out.push((b'a' + file_of(s) as u8) as char);
    out.push((b'0' + rank_of(s) as u8) as char);
    out
}

/// A move packed into 16 bits: bits 0..7 = destination, bits 7..14 = origin.
/// `0` is no-move, `129` is null move (from == to == 1).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Default)]
pub struct Move(u16);

impl Move {
    pub const NONE: Move = Move(0);
    pub const NULL: Move = Move(129);
    pub const MAX: Move = Move(1 << 14);

    #[inline(always)]
    pub const fn make(from: usize, to: usize) -> Move {
        Move(((from as u16) << 7) + to as u16)
    }
    #[inline(always)]
    pub const fn from_sq(self) -> usize {
        ((self.0 >> 7) & 0x7F) as usize
    }
    #[inline(always)]
    pub const fn to_sq(self) -> usize {
        (self.0 & 0x7F) as usize
    }
    #[inline(always)]
    pub const fn is_ok(self) -> bool {
        self.0 != 0 && self.0 != 129
    }
    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub const fn raw(self) -> u16 {
        self.0
    }
    #[inline(always)]
    pub const fn from_raw(v: u16) -> Move {
        Move(v)
    }
}

impl std::fmt::Display for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_none() {
            write!(f, "(none)")
        } else if *self == Move::NULL {
            write!(f, "0000")
        } else {
            write!(
                f,
                "{}{}",
                square_to_string(self.from_sq()),
                square_to_string(self.to_sq())
            )
        }
    }
}

pub fn move_from_str(s: &str) -> Option<Move> {
    if s.len() != 4 {
        return None;
    }
    let from = square_from_str(&s[0..2])?;
    let to = square_from_str(&s[2..4])?;
    if from == to {
        return None;
    }
    Some(Move::make(from, to))
}

// Search values
pub type Value = i32;
pub const VALUE_ZERO: Value = 0;
pub const VALUE_DRAW: Value = 0;
pub const VALUE_NONE: Value = 32002;
pub const VALUE_INFINITE: Value = 32001;
pub const VALUE_MATE: Value = 32000;
pub const MAX_PLY: i32 = 246;
pub const VALUE_MATE_IN_MAX_PLY: Value = VALUE_MATE - MAX_PLY;
pub const VALUE_MATED_IN_MAX_PLY: Value = -VALUE_MATE_IN_MAX_PLY;

#[inline(always)]
pub const fn is_valid(v: Value) -> bool {
    v != VALUE_NONE
}
#[inline(always)]
pub const fn is_win(v: Value) -> bool {
    v >= VALUE_MATE_IN_MAX_PLY
}
#[inline(always)]
pub const fn is_loss(v: Value) -> bool {
    v != -VALUE_INFINITE && v <= VALUE_MATED_IN_MAX_PLY
}
#[inline(always)]
pub const fn is_decisive(v: Value) -> bool {
    is_win(v) || is_loss(v)
}
#[inline(always)]
pub const fn mate_in(ply: i32) -> Value {
    VALUE_MATE - ply
}
#[inline(always)]
pub const fn mated_in(ply: i32) -> Value {
    -VALUE_MATE + ply
}

pub const ROOK_VALUE: Value = 1305;
pub const ADVISOR_VALUE: Value = 219;
pub const CANNON_VALUE: Value = 773;
pub const PAWN_VALUE: Value = 144;
pub const KNIGHT_VALUE: Value = 720;
pub const BISHOP_VALUE: Value = 187;

pub const PIECE_VALUE: [Value; PIECE_NB] = [
    0, ROOK_VALUE, ADVISOR_VALUE, CANNON_VALUE, PAWN_VALUE, KNIGHT_VALUE, BISHOP_VALUE, 0, 0,
    ROOK_VALUE, ADVISOR_VALUE, CANNON_VALUE, PAWN_VALUE, KNIGHT_VALUE, BISHOP_VALUE, 0,
];

// Search / TT constants
pub const MAX_MOVES: usize = 128;
pub const MAX_HIST: usize = 512;
pub const DEPTH_QS: i32 = 0;
pub const DEPTH_UNSEARCHED: i32 = -2;
pub const DEPTH_NONE: i32 = -3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DirtyPiece {
    pub pc: u8,
    pub from: usize,
    pub to: usize,
    pub remove_sq: usize,
    pub remove_pc: u8,
    pub requires_refresh: [bool; 2],
}

impl Default for DirtyPiece {
    fn default() -> Self {
        DirtyPiece {
            pc: NO_PIECE,
            from: SQ_NONE,
            to: SQ_NONE,
            remove_sq: SQ_NONE,
            remove_pc: NO_PIECE,
            requires_refresh: [false; 2],
        }
    }
}

/// Maximum number of dirty threat entries recorded per move (plus slack).
pub const MAX_DIRTY_THREATS: usize = 96;

#[derive(Clone, Copy)]
pub struct DirtyThreats {
    pub data: [u32; MAX_DIRTY_THREATS],
    pub len: usize,
}

impl Default for DirtyThreats {
    fn default() -> Self {
        DirtyThreats {
            data: [0u32; MAX_DIRTY_THREATS],
            len: 0,
        }
    }
}

impl DirtyThreats {
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    #[inline]
    pub fn push(&mut self, pc: u8, threatened_pc: u8, from: usize, to: usize, add: bool) {
        if self.len < MAX_DIRTY_THREATS {
            self.data[self.len] = ((add as u32) << 31)
                | ((pc as u32) << 20)
                | ((threatened_pc as u32) << 16)
                | ((to as u32) << 8)
                | (from as u32);
            self.len += 1;
        }
    }
}

#[inline]
pub const fn dirty_pc(d: u32) -> u8 {
    ((d >> 20) & 0xf) as u8
}
#[inline]
pub const fn dirty_threatened_pc(d: u32) -> u8 {
    ((d >> 16) & 0xf) as u8
}
#[inline]
pub const fn dirty_threatened_sq(d: u32) -> usize {
    ((d >> 8) & 0xff) as usize
}
#[inline]
pub const fn dirty_pc_sq(d: u32) -> usize {
    (d & 0xff) as usize
}
#[inline]
pub const fn dirty_add(d: u32) -> bool {
    (d >> 31) != 0
}

#[derive(Clone, Copy, Default)]
pub struct Dirties {
    pub dirty_piece: DirtyPiece,
    pub dirty_threats: DirtyThreats,
}

/// A move needs 16 bits, `Move::NONE` is 0.
#[inline(always)]
pub const fn make_key(seed: u64) -> Key {
    seed.wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407)
}

/// Simple deterministic RNG (xorshift64*) used for Zobrist keys / noise.
#[derive(Clone)]
pub struct Rng {
    s: u64,
}
impl Rng {
    pub const fn new(seed: u64) -> Rng {
        Rng { s: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.s = x;
        x.wrapping_mul(2685821657736338717)
    }
}

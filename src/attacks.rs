//! Precomputed attack tables for Xiangqi (90 squares, u128 bitboards).
//!
//! Rook/cannon attacks use split rank/file lookup tables (no PEXT required).
//! Bishop/knight attacks use a four-bit index of blocked eyes or legs.

use std::sync::OnceLock;

use crate::bitboard::*;
use crate::types::*;

/// Indexes into the pseudo attack table, using the piece-type values directly.
pub const PT_PAWN: usize = 1;
pub const PT_ROOK: usize = 2;
pub const PT_ADVISOR: usize = 3;
pub const PT_CANNON: usize = 4;
pub const PT_KNIGHT: usize = 5;
pub const PT_BISHOP: usize = 6;
pub const PT_KING: usize = 7;
/// Extra entries beyond the regular piece type range.
pub const PT_PAWN_BLACK: usize = 8;
pub const PT_PAWN_TO_WHITE: usize = 9;
pub const PT_PAWN_TO_BLACK: usize = 10;
pub const PT_KING_UNCONSTRAINED: usize = 11;
pub const PT_ADVISOR_UNCONSTRAINED: usize = 12;
pub const PSEUDO_NB: usize = 13;

#[derive(Clone)]
pub struct SliderMagic {
    pub rank_attacks: [[Bitboard; 2]; 128],
    pub file_attacks: [[Bitboard; 2]; 256],
    pub rank_occ_shift: u8,
    pub file_magic: u64,
    pub file_mask: Bitboard,
}

pub struct Attacks {
    // All large tables are heap-backed Vec rows: building them must not put
    // hundreds of KiB on the stack (Windows main-thread stacks are only 1 MiB).
    pub pseudo: Vec<[Bitboard; SQUARE_NB]>,
    pub sliders: Vec<SliderMagic>,
    /// Knight attacks: per square, 8 (target_bb, leg_bb) pairs; invalid entries are (0, 0).
    pub knight_tab: Vec<[(Bitboard, Bitboard); 8]>,
    /// Squares from which a knight attacks `sq`: 8 (attacker_bb, leg_bb) pairs.
    pub knight_from_tab: Vec<[(Bitboard, Bitboard); 8]>,
    /// Bishop attacks: per square, 4 (target_bb, eye_bb) pairs; invalid entries are (0, 0).
    pub bishop_tab: Vec<[(Bitboard, Bitboard); 4]>,
    knight_moves: Vec<[Bitboard; 16]>,
    knight_sources: Vec<[Bitboard; 16]>,
    bishop_moves: Vec<[Bitboard; 16]>,
    pub line_bb: Vec<[Bitboard; SQUARE_NB]>,
    pub between_bb: Vec<[Bitboard; SQUARE_NB]>,
    pub ray_pass_bb: Vec<[Bitboard; SQUARE_NB]>,
    pub leaper_pass_bb: Vec<[Bitboard; SQUARE_NB]>,
}

static ATTACKS: OnceLock<Attacks> = OnceLock::new();

#[inline(always)]
pub fn attacks() -> &'static Attacks {
    ATTACKS.get_or_init(build_attacks)
}

// ---------------------------------------------------------------------------
// Attack computation helpers
// ---------------------------------------------------------------------------

/// Sliding attacks for rook (`pt == ROOK`) or cannon (`pt == CANNON`).
pub fn sliding_attack(pt: u8, sq: usize, occupied: Bitboard) -> Bitboard {
    let mut attack = 0u128;
    let dirs: [i32; 4] = [9, -9, 1, -1];
    for d in dirs {
        let mut hurdle = false;
        let mut s = sq as i32 + d;
        let f0 = file_of(sq);
        let r0 = rank_of(sq);
        loop {
            if !(0..SQUARE_NB as i32).contains(&s) {
                break;
            }
            let su = s as usize;
            // Stay on the same line.
            let on_line = if d == 9 || d == -9 {
                file_of(su) == f0
            } else {
                rank_of(su) == r0
            };
            if !on_line {
                break;
            }
            if pt == ROOK || hurdle {
                attack |= square_bb(su);
            }
            if occupied & square_bb(su) != 0 {
                if pt == CANNON && !hurdle {
                    hurdle = true;
                } else {
                    break;
                }
            }
            s += d;
        }
    }
    attack
}

fn lame_leaper_attack_bishop(from: usize, occupied: Bitboard) -> Bitboard {
    let ff = file_of(from) as i32;
    let fr = rank_of(from) as i32;
    let mut b = 0u128;
    for (df, dr) in [(2i32, 2i32), (2, -2), (-2, 2), (-2, -2)] {
        let tf = ff + df;
        let tr = fr + dr;
        if !(0..9).contains(&tf) || !(0..10).contains(&tr) {
            continue;
        }
        // Elephant cannot cross the river.
        if (fr <= 4) != (tr <= 4) {
            continue;
        }
        let eye = make_square((ff + df / 2) as usize, (fr + dr / 2) as usize);
        if occupied & square_bb(eye) == 0 {
            b |= square_bb(make_square(tf as usize, tr as usize));
        }
    }
    b
}

fn lame_leaper_attack_knight(from: usize, occupied: Bitboard) -> Bitboard {
    let ff = file_of(from) as i32;
    let fr = rank_of(from) as i32;
    let mut b = 0u128;
    for (df, dr) in [
        (1i32, 2i32),
        (1, -2),
        (-1, 2),
        (-1, -2),
        (2, 1),
        (2, -1),
        (-2, 1),
        (-2, -1),
    ] {
        let tf = ff + df;
        let tr = fr + dr;
        if !(0..9).contains(&tf) || !(0..10).contains(&tr) {
            continue;
        }
        let leg = if df.abs() == 2 {
            make_square((ff + df / 2) as usize, fr as usize)
        } else {
            make_square(ff as usize, (fr + dr / 2) as usize)
        };
        if occupied & square_bb(leg) == 0 {
            b |= square_bb(make_square(tf as usize, tr as usize));
        }
    }
    b
}

fn build_attacks() -> Attacks {
    let mut pseudo = vec![[0u128; SQUARE_NB]; PSEUDO_NB];

    for s in 0..SQUARE_NB {
        // Pawn attacks: forward always, sideways after crossing the river.
        let mut white = shift(square_bb(s), 9);
        let mut black = shift(square_bb(s), -9);
        if rank_of(s) > RANK_4 {
            white |= shift(square_bb(s), -1) | shift(square_bb(s), 1);
        }
        if rank_of(s) < RANK_5 {
            black |= shift(square_bb(s), -1) | shift(square_bb(s), 1);
        }
        pseudo[PT_PAWN][s] = white;
        pseudo[PT_PAWN_BLACK][s] = black;

        // Squares from which a pawn of the given color attacks `s`.
        let mut to_white = shift(square_bb(s), -9);
        let mut to_black = shift(square_bb(s), 9);
        if rank_of(s) > RANK_4 {
            to_white |= shift(square_bb(s), -1) | shift(square_bb(s), 1);
        }
        if rank_of(s) < RANK_5 {
            to_black |= shift(square_bb(s), -1) | shift(square_bb(s), 1);
        }
        pseudo[PT_PAWN_TO_WHITE][s] = to_white;
        pseudo[PT_PAWN_TO_BLACK][s] = to_black;

        pseudo[PT_ROOK][s] = sliding_attack(ROOK, s, 0);
        pseudo[PT_CANNON][s] = sliding_attack(CANNON, s, 0);
        pseudo[PT_BISHOP][s] = lame_leaper_attack_bishop(s, 0);
        pseudo[PT_KNIGHT][s] = lame_leaper_attack_knight(s, 0);

        let mut king_c = 0u128;
        let mut king_u = 0u128;
        for step in [9i32, -9, -1, 1] {
            let to = s as i32 + step;
            if !(0..SQUARE_NB as i32).contains(&to) {
                continue;
            }
            let tu = to as usize;
            if distance(s, tu) != 1 {
                continue;
            }
            king_u |= square_bb(tu);
            if square_bb(s) & PALACE != 0 && square_bb(tu) & PALACE != 0 {
                king_c |= square_bb(tu);
            }
        }
        pseudo[PT_KING][s] = king_c;
        pseudo[PT_KING_UNCONSTRAINED][s] = king_u;

        let mut adv_c = 0u128;
        let mut adv_u = 0u128;
        for step in [10i32, 8, -8, -10] {
            let to = s as i32 + step;
            if !(0..SQUARE_NB as i32).contains(&to) {
                continue;
            }
            let tu = to as usize;
            if distance(s, tu) != 1 {
                continue;
            }
            adv_u |= square_bb(tu);
            if square_bb(s) & PALACE != 0 && square_bb(tu) & PALACE != 0 {
                adv_c |= square_bb(tu);
            }
        }
        pseudo[PT_ADVISOR][s] = adv_c;
        pseudo[PT_ADVISOR_UNCONSTRAINED][s] = adv_u;
    }

    // Sliders (rank/file lookup tables).
    let mut sliders = Vec::with_capacity(SQUARE_NB);
    for s in 0..SQUARE_NB {
        let f = file_of(s);
        let r = rank_of(s);
        let mut rank_attacks = [[0u128; 2]; 128];
        let mut file_attacks = [[0u128; 2]; 256];
        for occ7 in 0..128u32 {
            let occ = (occ7 as u128) << (r * FILE_NB + 1);
            rank_attacks[occ7 as usize][0] = sliding_attack(ROOK, s, occ) & rank_bb(r);
            rank_attacks[occ7 as usize][1] = sliding_attack(CANNON, s, occ) & rank_bb(r);
        }
        for idx in 0..256u32 {
            let mut occ = 0u128;
            if idx & 1 != 0 {
                occ |= square_bb(make_square(f, 8));
            }
            for rr in 1..=7 {
                if idx & (1 << rr) != 0 {
                    occ |= square_bb(make_square(f, rr));
                }
            }
            file_attacks[idx as usize][0] = sliding_attack(ROOK, s, occ) & file_bb(f);
            file_attacks[idx as usize][1] = sliding_attack(CANNON, s, occ) & file_bb(f);
        }
        let file_mask = (FILE_A_BB << f) & !(RANK0_BB | RANK9_BB);
        let file_magic: u64 = if f == 0 {
            0x0001010101010101
        } else {
            0x8000808080808080u64 >> (f - 1)
        };
        sliders.push(SliderMagic {
            rank_attacks,
            file_attacks,
            rank_occ_shift: ((r * FILE_NB + 1) & 63) as u8,
            file_magic,
            file_mask,
        });
    }

    // Geometry tables.
    let mut line_bb = vec![[0u128; SQUARE_NB]; SQUARE_NB];
    let mut between_bb = vec![[0u128; SQUARE_NB]; SQUARE_NB];
    let mut ray_pass_bb = vec![[0u128; SQUARE_NB]; SQUARE_NB];
    let mut leaper_pass_bb = vec![[0u128; SQUARE_NB]; SQUARE_NB];

    for s1 in 0..SQUARE_NB {
        for s2 in 0..SQUARE_NB {
            if pseudo[PT_ROOK][s1] & square_bb(s2) != 0 {
                line_bb[s1][s2] = (pseudo[PT_ROOK][s1] & pseudo[PT_ROOK][s2])
                    | square_bb(s1)
                    | square_bb(s2);
                between_bb[s1][s2] =
                    sliding_attack(ROOK, s1, square_bb(s2)) & sliding_attack(ROOK, s2, square_bb(s1));
                ray_pass_bb[s2][s1] = sliding_attack(CANNON, s1, square_bb(s2));
            }
            if pseudo[PT_KNIGHT][s1] & square_bb(s2) != 0 {
                // The blocking leg is adjacent to the knight at s2 (toward s1).
                let df = file_of(s1) as i32 - file_of(s2) as i32;
                let dr = rank_of(s1) as i32 - rank_of(s2) as i32;
                let (lf, lr) = if dr.abs() == 2 {
                    (file_of(s2) as i32, rank_of(s2) as i32 + dr / 2)
                } else {
                    (file_of(s2) as i32 + df / 2, rank_of(s2) as i32)
                };
                between_bb[s1][s2] |= square_bb(make_square(lf as usize, lr as usize));
            }
            between_bb[s1][s2] |= square_bb(s2);
        }
    }

    for s1 in 0..SQUARE_NB {
        for s2 in 0..SQUARE_NB {
            if pseudo[PT_KING_UNCONSTRAINED][s1] & square_bb(s2) != 0 {
                leaper_pass_bb[s1][s2] |=
                    pseudo[PT_KNIGHT][s1] & pseudo[PT_ADVISOR_UNCONSTRAINED][s2];
            }
            if pseudo[PT_ADVISOR_UNCONSTRAINED][s1] & square_bb(s2) != 0 {
                leaper_pass_bb[s1][s2] |=
                    pseudo[PT_BISHOP][s1] & pseudo[PT_ADVISOR_UNCONSTRAINED][s2];
            }
        }
    }

    // Precomputed leaper tables (knight/bishop) with blocking squares.
    let mut knight_tab = vec![[(0u128, 0u128); 8]; SQUARE_NB];
    let mut knight_from_tab = vec![[(0u128, 0u128); 8]; SQUARE_NB];
    let mut bishop_tab = vec![[(0u128, 0u128); 4]; SQUARE_NB];
    const KNIGHT_STEPS: [(i32, i32); 8] = [
        (1, 2),
        (1, -2),
        (-1, 2),
        (-1, -2),
        (2, 1),
        (2, -1),
        (-2, 1),
        (-2, -1),
    ];
    for sq in 0..SQUARE_NB {
        let ff = file_of(sq) as i32;
        let fr = rank_of(sq) as i32;
        for (k, &(df, dr)) in KNIGHT_STEPS.iter().enumerate() {
            let tf = ff + df;
            let tr = fr + dr;
            if tf >= 0 && tf < 9 && tr >= 0 && tr < 10 {
                let to = make_square(tf as usize, tr as usize);
                let (lf, lr) = if df.abs() == 2 {
                    (ff + df / 2, fr)
                } else {
                    (ff, fr + dr / 2)
                };
                let leg = make_square(lf as usize, lr as usize);
                knight_tab[sq][k] = (square_bb(to), square_bb(leg));
            }
            // Reverse: attacker at (ff+df, fr+dr) attacks `sq` with leg adjacent to it.
            if tf >= 0 && tf < 9 && tr >= 0 && tr < 10 {
                let from = make_square(tf as usize, tr as usize);
                let (lf, lr) = if df.abs() == 2 {
                    (tf - df / 2, tr)
                } else {
                    (tf, tr - dr / 2)
                };
                let leg = make_square(lf as usize, lr as usize);
                knight_from_tab[sq][k] = (square_bb(from), square_bb(leg));
            }
        }
        for (k, &(df, dr)) in [(2i32, 2i32), (2, -2), (-2, 2), (-2, -2)].iter().enumerate() {
            let tf = ff + df;
            let tr = fr + dr;
            if tf >= 0 && tf < 9 && tr >= 0 && tr < 10 && (fr <= 4) == (tr <= 4) {
                let to = make_square(tf as usize, tr as usize);
                let eye = make_square((ff + df / 2) as usize, (fr + dr / 2) as usize);
                bishop_tab[sq][k] = (square_bb(to), square_bb(eye));
            }
        }
    }

    Attacks {
        pseudo,
        sliders,
        knight_moves: leaper_table(&knight_tab, false),
        knight_sources: leaper_table(&knight_from_tab, true),
        bishop_moves: leaper_table(&bishop_tab, true),
        knight_tab,
        knight_from_tab,
        bishop_tab,
        line_bb,
        between_bb,
        ray_pass_bb,
        leaper_pass_bb,
    }
}

// Relative to the origin, a horse leg is at ±1 or ±9, and an elephant
// eye or reverse horse leg at ±8 or ±10. Move that window down to bit 0;
// the multiply maps its four bits bijectively to the top nibble. Off-board
// neighbors may alias a board square, but their targets are always empty.
#[inline(always)]
fn leaper_index(sq: usize, occupied: Bitboard, diagonal: bool) -> usize {
    let (shift, mask, magic) = if diagonal {
        (10, 0x0014_0005, 0x2000_0400)
    } else {
        (9, 0x0004_0501, 0x8044_0800)
    };
    let window = ((occupied << shift) >> sq) as u32;
    ((window & mask).wrapping_mul(magic) >> 28) as usize
}

fn leaper_table<const N: usize>(
    steps: &[[(Bitboard, Bitboard); N]],
    diagonal: bool,
) -> Vec<[Bitboard; 16]> {
    let mut table = vec![[0; 16]; SQUARE_NB];
    for (sq, row) in steps.iter().enumerate() {
        // Include wrapped neighbors on the edge so every reachable index
        // is populated, even when some of the associated moves are invalid.
        let offsets = if diagonal { [-10, -8, 8, 10] } else { [-9, -1, 1, 9] };
        for bits in 0..16 {
            let mut subset = 0u128;
            for (i, offset) in offsets.iter().enumerate() {
                let blocker = sq as i32 + offset;
                if bits & (1 << i) != 0 && (0..SQUARE_NB as i32).contains(&blocker) {
                    subset |= square_bb(blocker as usize);
                }
            }
            let mut result = 0;
            for &(target, leg) in row {
                if subset & leg == 0 {
                    result |= target;
                }
            }
            table[sq][leaper_index(sq, subset, diagonal)] = result;
        }
    }
    table
}

// ---------------------------------------------------------------------------
// Public lookup API
// ---------------------------------------------------------------------------

#[inline(always)]
fn slider_attack(s: usize, occupied: Bitboard, cannon: bool) -> Bitboard {
    let m = &attacks().sliders[s];
    let idx = cannon as usize;
    let lo = occupied as u64;
    let hi = (occupied >> 64) as u64;
    let ridx = if s >= make_square(0, 7) {
        ((hi >> m.rank_occ_shift) & 0x7F) as usize
    } else {
        ((lo >> m.rank_occ_shift) & 0x7F) as usize
    };
    let fidx = ((((lo & m.file_mask as u64) | (hi & (m.file_mask >> 64) as u64))
        .wrapping_mul(m.file_magic))
        >> 56) as usize;
    m.rank_attacks[ridx][idx] | m.file_attacks[fidx][idx]
}

#[inline(always)]
pub fn rook_attacks(s: usize, occupied: Bitboard) -> Bitboard {
    slider_attack(s, occupied, false)
}

#[inline(always)]
pub fn cannon_attacks(s: usize, occupied: Bitboard) -> Bitboard {
    slider_attack(s, occupied, true)
}

/// General attack dispatch for sliders (rook/cannon) and direct tables otherwise.
/// Note: pawns/kings/advisors are handled through the dedicated helpers because
/// they depend on color / palace constraints.
#[inline(always)]
pub fn attacks_bb(pt: u8, s: usize, occupied: Bitboard) -> Bitboard {
    match pt {
        ROOK => rook_attacks(s, occupied),
        CANNON => cannon_attacks(s, occupied),
        KNIGHT => knight_attacks(s, occupied),
        BISHOP => bishop_attacks(s, occupied),
        _ => {
            let a = attacks();
            match pt {
                KING => a.pseudo[PT_KING][s],
                ADVISOR => a.pseudo[PT_ADVISOR][s],
                _ => 0,
            }
        }
    }
}

#[inline(always)]
pub fn knight_attacks(s: usize, occupied: Bitboard) -> Bitboard {
    attacks().knight_moves[s][leaper_index(s, occupied, false)]
}

/// Squares from which a knight attacks `to` (the horse-leg square is checked
/// adjacent to the attacking knight, not adjacent to `to`).
#[inline(always)]
pub fn knight_to_attacks(to: usize, occupied: Bitboard) -> Bitboard {
    attacks().knight_sources[to][leaper_index(to, occupied, true)]
}

#[inline(always)]
pub fn bishop_attacks(s: usize, occupied: Bitboard) -> Bitboard {
    attacks().bishop_moves[s][leaper_index(s, occupied, true)]
}

#[test]
fn leaper_lookups_match_direct_steps() {
    let tables = attacks();
    for sq in 0..SQUARE_NB {
        for (steps, lookup) in [
            (&tables.knight_tab[sq][..], knight_attacks as fn(usize, Bitboard) -> Bitboard),
            (&tables.knight_from_tab[sq][..], knight_to_attacks),
            (&tables.bishop_tab[sq][..], bishop_attacks),
        ] {
            let mask = steps.iter().fold(0, |m, &(_, leg)| m | leg);
            let mut subset = 0u128;
            loop {
                let expected = steps.iter().fold(0, |a, &(to, leg)| {
                    if subset & leg == 0 { a | to } else { a }
                });
                assert_eq!(lookup(sq, subset), expected, "square {sq}");
                let noise = ((1u128 << SQUARE_NB) - 1) & !mask;
                assert_eq!(lookup(sq, subset | noise), expected, "edge square {sq}");
                subset = subset.wrapping_sub(mask) & mask;
                if subset == 0 {
                    break;
                }
            }
        }
    }
}

#[inline(always)]
pub fn pawn_attacks(c: Color, s: usize) -> Bitboard {
    let a = attacks();
    if c == Color::White {
        a.pseudo[PT_PAWN][s]
    } else {
        a.pseudo[PT_PAWN_BLACK][s]
    }
}

#[inline(always)]
pub fn pawn_attacks_to(c: Color, s: usize) -> Bitboard {
    let a = attacks();
    if c == Color::White {
        a.pseudo[PT_PAWN_TO_WHITE][s]
    } else {
        a.pseudo[PT_PAWN_TO_BLACK][s]
    }
}

#[inline(always)]
pub fn king_attacks(s: usize) -> Bitboard {
    attacks().pseudo[PT_KING][s]
}

#[inline(always)]
pub fn advisor_attacks(s: usize) -> Bitboard {
    attacks().pseudo[PT_ADVISOR][s]
}

#[inline(always)]
pub fn unconstrained_king_attacks(s: usize) -> Bitboard {
    attacks().pseudo[PT_KING_UNCONSTRAINED][s]
}

#[inline(always)]
pub fn unconstrained_advisor_attacks(s: usize) -> Bitboard {
    attacks().pseudo[PT_ADVISOR_UNCONSTRAINED][s]
}

#[inline(always)]
pub fn line_bb(s1: usize, s2: usize) -> Bitboard {
    attacks().line_bb[s1][s2]
}

#[inline(always)]
pub fn between_bb(s1: usize, s2: usize) -> Bitboard {
    attacks().between_bb[s1][s2]
}

#[inline(always)]
pub fn ray_pass_bb(s1: usize, s2: usize) -> Bitboard {
    attacks().ray_pass_bb[s2][s1]
}

#[inline(always)]
pub fn leaper_pass_bb(s1: usize, s2: usize) -> Bitboard {
    attacks().leaper_pass_bb[s1][s2]
}

#[inline(always)]
pub fn aligned(s1: usize, s2: usize, s3: usize) -> bool {
    line_bb(s1, s2) & square_bb(s3) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rook_attacks_basic() {
        let s = make_square(4, 5);
        let a = rook_attacks(s, 0);
        assert!(a & square_bb(make_square(0, 5)) != 0);
        assert!(a & square_bb(make_square(8, 5)) != 0);
        assert!(a & square_bb(make_square(4, 0)) != 0);
        assert!(a & square_bb(make_square(4, 9)) != 0);
        let occ = square_bb(make_square(5, 5));
        let a2 = rook_attacks(s, occ);
        assert!(a2 & square_bb(make_square(5, 5)) != 0);
        assert!(a2 & square_bb(make_square(6, 5)) == 0);
    }

    #[test]
    fn cannon_attacks_basic() {
        let s = make_square(4, 5);
        let enemy = square_bb(make_square(6, 5)) | square_bb(make_square(7, 5));
        // One screen at f5: only the first piece after the screen is capturable.
        let occ = square_bb(make_square(5, 5)) | enemy;
        let a = cannon_attacks(s, occ) & enemy;
        assert!(a & square_bb(make_square(6, 5)) != 0);
        assert!(a & square_bb(make_square(7, 5)) == 0);
        // Without a screen (no piece in between) the cannon cannot capture.
        let target = square_bb(make_square(6, 5));
        let a2 = cannon_attacks(s, target) & target;
        assert_eq!(a2, 0);
    }

    #[test]
    fn knight_leg_blocking() {
        let s = make_square(4, 4);
        let to = make_square(5, 6);
        assert!(knight_attacks(s, 0) & square_bb(to) != 0);
        let occ = square_bb(make_square(4, 5));
        assert!(knight_attacks(s, occ) & square_bb(to) == 0);
        // Horizontal leg for a (2,1) move.
        let to2 = make_square(6, 5);
        assert!(knight_attacks(s, 0) & square_bb(to2) != 0);
        let occ2 = square_bb(make_square(5, 4));
        assert!(knight_attacks(s, occ2) & square_bb(to2) == 0);
    }

    #[test]
    fn knight_to_attacks_respects_knight_leg() {
        // Knight at c8 attacks e7 through d8.
        let to = make_square(4, 7); // e7
        let knight = make_square(2, 8); // c8
        assert!(knight_to_attacks(to, 0) & square_bb(knight) != 0);
        // Blocking d8 must remove c8 from the attackers of e7.
        let occ = square_bb(make_square(3, 8));
        assert!(knight_to_attacks(to, occ) & square_bb(knight) == 0);
        // Knight at e7 attacking c8 uses the leg d7 (adjacent to e7), which is a
        // different square than the leg d8 for c8 attacking e7.
        let to2 = make_square(2, 8); // c8
        let e7 = make_square(4, 7);
        let occ_d7 = square_bb(make_square(3, 7));
        assert!(knight_to_attacks(to2, occ_d7) & square_bb(e7) == 0);
        let occ_d8 = square_bb(make_square(3, 8));
        assert!(knight_to_attacks(to2, occ_d8) & square_bb(e7) != 0);
    }

    #[test]
    fn bishop_eye_blocking() {
        let s = make_square(2, 0);
        let to = make_square(4, 2);
        assert!(bishop_attacks(s, 0) & square_bb(to) != 0);
        let occ = square_bb(make_square(3, 1));
        assert!(bishop_attacks(s, occ) & square_bb(to) == 0);
        // Elephant cannot cross the river.
        let s2 = make_square(2, 4);
        assert!(bishop_attacks(s2, 0) & square_bb(make_square(4, 6)) == 0);
    }

    #[test]
    fn pawn_crossing() {
        let s = make_square(4, 4);
        let a = pawn_attacks(Color::White, s);
        assert!(a & square_bb(make_square(4, 5)) != 0);
        assert!(a & square_bb(make_square(3, 4)) == 0);
        let s = make_square(4, 5);
        let a = pawn_attacks(Color::White, s);
        assert!(a & square_bb(make_square(3, 5)) != 0);
        assert!(a & square_bb(make_square(5, 5)) != 0);
    }
}

//! Legal Xiangqi move generation.
//!
//! Mirrors the reference master generator: attacks are filtered through
//! `safeTarget`/`legal_targets` so the emitted moves are already legal, in the
//! same piece order (PAWN, BISHOP, ADVISOR, KNIGHT, CANNON, ROOK, KING).

use crate::attacks::*;
use crate::bitboard::*;
use crate::position::Position;
use crate::types::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GenType {
    All,
    Captures,
    Quiets,
    Evasions,
}

#[derive(Clone)]
pub struct MoveList {
    pub moves: [Move; MAX_MOVES],
    pub len: usize,
}

impl MoveList {
    pub fn new() -> MoveList {
        MoveList {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        if self.len < MAX_MOVES {
            self.moves[self.len] = m;
            self.len += 1;
        }
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

const ALL_PIECES: u8 = 0;

#[inline]
fn add_targets(list: &mut MoveList, from: usize, mut b: Bitboard, target: Bitboard) {
    b &= target;
    while b != 0 {
        let to = pop_lsb(&mut b);
        list.push(Move::make(from, to));
    }
}

/// Mirrors the reference `legal_targets<Type>`.
#[inline]
fn legal_targets(
    pos: &Position,
    occupied: Bitboard,
    mut checkers: Bitboard,
    mut target: Bitboard,
    ty: GenType,
) -> Bitboard {
    let us = pos.side_to_move;
    let ksq = pos.king_square(us);
    while checkers != 0 {
        let s = pop_lsb(&mut checkers);
        let between = between_bb(ksq, s);
        if type_of(pos.piece_on(s)) == CANNON {
            target &= (between & !occupied) | square_bb(s);
        } else {
            target &= between;
        }
    }
    if ty != GenType::Captures && target != 0 {
        let mut cannons =
            rook_attacks(ksq, 0) & pos.pieces_color_type(us.flip(), CANNON);
        while cannons != 0 {
            let s = pop_lsb(&mut cannons);
            let between = between_bb(ksq, s) ^ square_bb(s);
            if between & occupied == 0 {
                target &= !between;
            }
        }
    }
    target
}

trait MoveSink {
    fn push(&mut self, m: Move);
}

impl MoveSink for MoveList {
    #[inline(always)]
    fn push(&mut self, m: Move) {
        MoveList::push(self, m);
    }
}

impl MoveSink for crate::movepick::ScoredMoves {
    #[inline(always)]
    fn push(&mut self, m: Move) {
        self.push(crate::movepick::ExtMove::new(m, 0));
    }
}

#[inline(always)]
fn generate_for_piece(
    pos: &Position,
    us: Color,
    pt: u8,
    ty: GenType,
    target: Bitboard,
    occ: Bitboard,
    constrained: Bitboard,
    safe_target: Bitboard,
    list: &mut impl MoveSink,
) {
    let them = us.flip();
    let enemy = pos.pieces_color(them);
    let mut bb = pos.pieces_color_type(us, pt);
    let ksq = pos.king_square(us);
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        let move_target = if constrained & square_bb(from) != 0 {
            target
        } else {
            safe_target
        };
        let mut b: Bitboard = match pt {
            PAWN => pawn_attacks(us, from) & move_target,
            CANNON => {
                let mut b = 0u128;
                if ty != GenType::Quiets {
                    b |= cannon_attacks(from, occ) & enemy;
                }
                if ty != GenType::Captures {
                    b |= rook_attacks(from, occ) & !occ;
                }
                b & move_target
            }
            ROOK => rook_attacks(from, occ) & move_target,
            KNIGHT => knight_attacks(from, occ) & move_target,
            BISHOP => bishop_attacks(from, occ) & move_target,
            ADVISOR => advisor_attacks(from) & move_target,
            _ => 0,
        };
        if b != 0 && constrained & square_bb(from) != 0 {
            let occupied = occ ^ square_bb(from);
            b = legal_targets(
                pos,
                occupied,
                pos.checkers_to(them, ksq, occupied),
                b,
                ty,
            );
        }
        while b != 0 {
            let to = pop_lsb(&mut b);
            list.push(Move::make(from, to));
        }
    }
}

#[inline(always)]
fn gen_type(pos: &Position, ty: GenType, list: &mut impl MoveSink) {
    let us = pos.side_to_move;
    let them = us.flip();
    let occ = pos.pieces();
    let ksq = pos.king_square(us);
    let target = match ty {
        GenType::Evasions => !pos.pieces_color(us),
        GenType::Captures => pos.pieces_color(them),
        GenType::Quiets | GenType::All => !occ,
    };
    let mut constrained = pos.blockers_for_king(us);
    if ty == GenType::Evasions {
        let mut checkers = pos.checkers() & pos.pieces_color_type(them, CANNON);
        while checkers != 0 {
            let s = pop_lsb(&mut checkers);
            constrained |= between_bb(ksq, s) & pos.pieces_color(us);
        }
    }
    let safe_target = if ty == GenType::Captures {
        target
    } else {
        legal_targets(
            pos,
            occ,
            if ty == GenType::Evasions {
                pos.checkers()
            } else {
                0
            },
            target,
            ty,
        )
    };
    // Spell out the reference order so each attack type is a constant.
    let mut generate = |pt: u8| {
        generate_for_piece(
            pos,
            us,
            pt,
            ty,
            target,
            occ,
            constrained,
            safe_target,
            list,
        );
    };
    generate(PAWN);
    generate(BISHOP);
    generate(ADVISOR);
    generate(KNIGHT);
    generate(CANNON);
    generate(ROOK);
    let mut b = king_attacks(ksq) & target;
    if b != 0 {
        b &= !pos.threats_by(ALL_PIECES);
    }
    while b != 0 {
        let to = pop_lsb(&mut b);
        list.push(Move::make(ksq, to));
    }
}

/// Generates legal moves of the given type.
pub fn generate_pseudo(pos: &Position, ty: GenType, list: &mut MoveList) {
    generate_into(pos, ty, list);
}

/// Append unscored entries without disturbing the picker's retained captures.
pub(crate) fn generate_scored(pos: &Position, ty: GenType, list: &mut crate::movepick::ScoredMoves) {
    generate_into(pos, ty, list);
}

fn generate_into(pos: &Position, ty: GenType, list: &mut impl MoveSink) {
    match ty {
        GenType::All => {
            if pos.checkers() != 0 {
                gen_type(pos, GenType::Evasions, list);
            } else {
                gen_type(pos, GenType::Captures, list);
                gen_type(pos, GenType::Quiets, list);
            }
        }
        GenType::Captures => gen_type(pos, GenType::Captures, list),
        GenType::Quiets => gen_type(pos, GenType::Quiets, list),
        GenType::Evasions => gen_type(pos, GenType::Evasions, list),
    }
}

/// Generate legal moves of the given type, appending them to `list`.
pub fn generate(pos: &Position, ty: GenType, list: &mut MoveList) {
    let _t = crate::prof::Timer::new(crate::prof::LEGAL_GEN);
    generate_pseudo(pos, ty, list);
}

pub fn generate_legal(pos: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate(pos, GenType::All, &mut list);
    list.as_slice().to_vec()
}

pub fn has_legal_move(pos: &Position) -> bool {
    let mut list = MoveList::new();
    generate(pos, GenType::All, &mut list);
    !list.is_empty()
}

/// Perft (debugging / testing).
pub fn perft(pos: &mut Position, depth: i32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate(pos, GenType::All, &mut list);
    if depth == 1 {
        return list.len() as u64;
    }
    let mut nodes = 0u64;
    for &m in list.as_slice() {
        pos.do_move(m);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn startpos() -> Position {
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        pos
    }

    #[test]
    fn generate_scored_matches_move_list_and_preserves_capture_scores() {
        use crate::movepick::MovePicker;

        let mut pos = startpos();
        let mut seed = 941u64;
        let mut saw_evasion = false;
        let mut saw_prefix = false;
        for ply in 0..150 {
            let mut plain = MoveList::new();
            generate_pseudo(&pos, GenType::All, &mut plain);
            let mut picker = MovePicker::for_search(&pos, Move::NONE, 5, 0);
            let scored = &mut picker.moves;
            let mut prefix = 0;
            if pos.checkers() != 0 {
                generate_scored(&pos, GenType::Evasions, scored);
                saw_evasion |= !scored.is_empty();
            } else {
                generate_scored(&pos, GenType::Captures, scored);
                prefix = scored.len();
                for (i, item) in scored.iter_mut().enumerate() {
                    assert_eq!(item.value, 0);
                    assert!(pos.capture(item.mv));
                    item.value = -73 - i as i32;
                }
                generate_scored(&pos, GenType::Quiets, scored);
                saw_prefix |= prefix > 0 && scored.len() > prefix;
            }
            assert_eq!(plain.len(), scored.len(), "ply {ply}");
            for (i, item) in scored.iter().enumerate() {
                assert_eq!(item.mv, plain.as_slice()[i], "ply {ply}, move {i}");
                let value = if i < prefix { -73 - i as i32 } else { 0 };
                assert_eq!(item.value, value, "ply {ply}, move {i}");
            }
            if plain.is_empty() {
                break;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let m = plain.as_slice()[(seed >> 32) as usize % plain.len()];
            pos.do_move_with_check(m, pos.gives_check(m), &mut Dirties::default());
        }
        assert!(saw_evasion && saw_prefix);
    }

    #[test]
    fn startpos_move_count() {
        let pos = startpos();
        let moves = generate_legal(&pos);
        let mut s: Vec<String> = moves.iter().map(|m| m.to_string()).collect();
        s.sort();
        println!("{:?}", s);
        let pos = startpos();
        let mut list = MoveList::new();
        generate(&pos, GenType::All, &mut list);
        assert_eq!(list.len(), 44);
    }

    #[test]
    fn startpos_move_count_old() {
        let pos = startpos();
        let mut list = MoveList::new();
        generate(&pos, GenType::All, &mut list);
        assert_eq!(list.len(), 44);
    }

    fn legal_slow(pos: &mut Position, m: Move) -> bool {
        let us = pos.side_to_move;
        pos.do_move(m);
        let ksq = pos.king_square(us);
        let ok = pos.checkers_to(us.flip(), ksq, pos.pieces()) == 0;
        pos.undo_move(m);
        ok
    }

    #[test]
    fn find_illegal_moves() {
        let mut pos = startpos();
        let mut roots = MoveList::new();
        generate(&pos, GenType::All, &mut roots);
        for &m in roots.as_slice() {
            pos.do_move(m);
            let mut pseudo = MoveList::new();
            generate_pseudo(&pos, GenType::All, &mut pseudo);
            let mut fast = Vec::new();
            for &c in pseudo.as_slice() {
                if pos.legal(c) {
                    fast.push(c);
                }
            }
            let mut slow = Vec::new();
            for &c in pseudo.as_slice() {
                if legal_slow(&mut pos, c) {
                    slow.push(c);
                }
            }
            if fast.len() != slow.len() {
                println!("after {}: fast {} slow {}", m, fast.len(), slow.len());
                for c in &fast {
                    if !slow.contains(c) {
                        println!("  fast-only {}", c);
                    }
                }
                for c in &slow {
                    if !fast.contains(c) {
                        println!("  slow-only {}", c);
                    }
                }
            }
            pos.undo_move(m);
        }
    }

    #[test]
    fn startpos_perft() {
        let mut pos = startpos();
        assert_eq!(perft(&mut pos, 1), 44);
        assert_eq!(perft(&mut pos, 2), 1920);
        assert_eq!(perft(&mut pos, 3), 79666);
    }
}

//! Legal Xiangqi move generation.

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
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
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
    #[inline(always)]
    pub fn contains(&self, m: Move) -> bool {
        self.as_slice().contains(&m)
    }
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList::new()
    }
}

#[inline(always)]
fn add_moves(list: &mut MoveList, from: usize, mut b: Bitboard, target: Bitboard) {
    b &= target;
    while b != 0 {
        let to = pop_lsb(&mut b);
        list.push(Move::make(from, to));
    }
}

/// Generate pseudo-legal moves of a given type (legality is not checked here).
pub fn generate_pseudo(pos: &Position, ty: GenType, list: &mut MoveList) {
    let us = pos.side_to_move;
    let them = us.flip();
    let occ = pos.pieces();
    let own = pos.pieces_color(us);
    let enemy = pos.pieces_color(them);

    let target = match ty {
        GenType::Captures => enemy,
        GenType::Quiets => !occ,
        GenType::All | GenType::Evasions => !own,
    };

    let mut bb = pos.pieces_color_type(us, PAWN);
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        add_moves(list, from, pawn_attacks(us, from), target);
    }
    let mut bb = pos.pieces_color_type(us, ADVISOR);
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        add_moves(list, from, advisor_attacks(from), target);
    }
    let mut bb = pos.pieces_color_type(us, BISHOP);
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        add_moves(list, from, bishop_attacks(from, occ), target);
    }
    let mut bb = pos.pieces_color_type(us, KNIGHT);
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        add_moves(list, from, knight_attacks(from, occ), target);
    }
    let mut bb = pos.pieces_color_type(us, ROOK);
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        add_moves(list, from, rook_attacks(from, occ), target);
    }
    let mut bb = pos.pieces_color_type(us, CANNON);
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        let b = match ty {
            GenType::Captures => cannon_attacks(from, occ) & enemy,
            GenType::Quiets => rook_attacks(from, occ) & !occ,
            _ => (cannon_attacks(from, occ) & enemy) | (rook_attacks(from, occ) & !occ),
        };
        add_moves(list, from, b, target);
    }
    let ksq = pos.king_square(us);
    add_moves(list, ksq, king_attacks(ksq), target);
}

/// Generate legal moves of the given type, appending them to `list`.
pub fn generate(pos: &Position, ty: GenType, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo(pos, ty, &mut pseudo);
    for &m in pseudo.as_slice() {
        if pos.legal(m) {
            list.push(m);
        }
    }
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

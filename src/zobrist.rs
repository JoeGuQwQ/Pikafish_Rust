//! Zobrist keys generated with the same deterministic scheme as the reference engine.

use crate::types::*;

pub struct ZobristKeys {
    pub psq: [[Key; SQUARE_NB]; PIECE_NB],
    pub side: Key,
    pub no_pawns: Key,
}

const fn generate_keys() -> ZobristKeys {
    let mut k = ZobristKeys {
        psq: [[0; SQUARE_NB]; PIECE_NB],
        side: 0,
        no_pawns: 0,
    };
    let mut s: u64 = 1070372;
    // const fn can't call closures, so inline the xorshift step.
    let pieces = [
        W_ROOK, W_ADVISOR, W_CANNON, W_PAWN, W_KNIGHT, W_BISHOP, W_KING, B_ROOK, B_ADVISOR,
        B_CANNON, B_PAWN, B_KNIGHT, B_BISHOP, B_KING,
    ];
    let mut pi = 0;
    while pi < pieces.len() {
        let pc = pieces[pi] as usize;
        let mut sq = 0;
        while sq < SQUARE_NB {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            k.psq[pc][sq] = s.wrapping_mul(2685821657736338717);
            sq += 1;
        }
        pi += 1;
    }
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    k.side = s.wrapping_mul(2685821657736338717);
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    k.no_pawns = s.wrapping_mul(2685821657736338717);
    k
}

pub const KEYS: ZobristKeys = generate_keys();

#[inline(always)]
pub fn psq(pc: u8, sq: usize) -> Key {
    KEYS.psq[pc as usize][sq]
}

#[inline(always)]
pub fn side() -> Key {
    KEYS.side
}

#[inline(always)]
pub fn no_pawns() -> Key {
    KEYS.no_pawns
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_nonzero_and_distinct() {
        let mut seen = std::collections::HashSet::new();
        for pc in 0..PIECE_NB {
            for sq in 0..SQUARE_NB {
                let k = psq(pc as u8, sq);
                if pc == 0 || pc == 8 {
                    continue;
                }
                assert_ne!(k, 0);
                assert!(seen.insert(k));
            }
        }
    }
}

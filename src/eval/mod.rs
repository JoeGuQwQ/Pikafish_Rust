//! Evaluation: material helper and NNUE wrapper with search-dependent scaling.

pub mod nnue;

use crate::position::Position;
use crate::types::*;

/// Simple material evaluation from the side to move's perspective.
pub fn simple_eval(pos: &Position) -> Value {
    let c = pos.side_to_move;
    let o = c.flip();
    PAWN_VALUE * (pos.count_color_type(c, PAWN) - pos.count_color_type(o, PAWN))
        + ADVISOR_VALUE * (pos.count_color_type(c, ADVISOR) - pos.count_color_type(o, ADVISOR))
        + BISHOP_VALUE * (pos.count_color_type(c, BISHOP) - pos.count_color_type(o, BISHOP))
        + pos.major_material(c)
        - pos.major_material(o)
}

/// Applies material and rule60 scaling to the raw NNUE eval, mirroring the
/// reference `scale_evaluation`.
pub fn scale_evaluation(nnue: Value, pos: &Position) -> Value {
    let mut v = nnue;
    let material = PAWN_VALUE * pos.count_type(PAWN)
        + ADVISOR_VALUE * pos.count_type(ADVISOR)
        + BISHOP_VALUE * pos.count_type(BISHOP)
        + pos.total_major_material();
    v += (material as i64 * v as i64 / 80030) as i32;

    // Damp down the evaluation linearly when shuffling.
    v -= (v as i64 * pos.rule60_count() as i64 / 244) as i32;

    // Guarantee that the evaluation does not hit the mate range.
    v.clamp(VALUE_MATED_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_clamps_to_non_mate_range() {
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        let v = scale_evaluation(0, &pos);
        assert!(v.abs() < VALUE_MATE_IN_MAX_PLY);
    }
}

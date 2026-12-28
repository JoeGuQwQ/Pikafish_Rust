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

/// Applies search-dependent scaling (optimism, complexity and rule60) to the
/// raw NNUE evaluation, mirroring the reference `scale_evaluation`.
///
/// `nnue` is the raw network value; `psqt` and `positional` are the two
/// components (each divided by `OutputScale`) whose absolute difference drives
/// the complexity term.
pub fn scale_evaluation_parts(
    nnue: Value,
    psqt: Value,
    positional: Value,
    optimism: i32,
    pos: &Position,
) -> Value {
    // Blend optimism and eval with NNUE complexity.
    let complexity = (psqt - positional).abs();
    let opt = optimism + (optimism as i64 * complexity as i64 / 467) as i32;
    let n = nnue - (nnue as i64 * complexity as i64 / 11698) as i32;

    let material = pos.total_major_material();
    let mut v = n + ((n as i64 * material as i64 + opt as i64 * 13371) / 36220) as i32;

    // Damp down the evaluation linearly when shuffling.
    v -= (v as i64 * pos.rule60_count() as i64 / 244) as i32;

    // Guarantee evaluation does not hit the mate range.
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
        let v = scale_evaluation_parts(0, 0, 0, 0, &pos);
        assert!(v.abs() < VALUE_MATE_IN_MAX_PLY);
    }
}

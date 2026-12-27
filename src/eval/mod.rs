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

/// Applies search-dependent scaling (optimism and rule60) to the raw NNUE eval.
pub fn scale_evaluation(nnue: Value, optimism: i32, pos: &Position) -> Value {
    let se = simple_eval(pos);

    let se_norm = (se * 1024) / (se.abs() + 1024);
    let nnue_norm = (nnue * 1024) / (nnue.abs() + 1024);
    let alignment = (se_norm * nnue_norm) / 512;

    let base_eval = nnue + (nnue * alignment) / 65536 + (optimism * alignment) / 16384;

    let material = PAWN_VALUE * pos.count_type(PAWN)
        + ADVISOR_VALUE * pos.count_type(ADVISOR)
        + BISHOP_VALUE * pos.count_type(BISHOP)
        + pos.total_major_material();
    let mut v = ((base_eval as i64 * (80030 + material) as i64) / 80030) as Value;

    v -= v * pos.rule60_count() / 244;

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
        let v = scale_evaluation(0, 0, &pos);
        assert!(v.abs() < VALUE_MATE_IN_MAX_PLY);
    }
}

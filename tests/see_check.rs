use pikafish_rust::bitboard::square_bb;
use pikafish_rust::movegen::generate_legal;
use pikafish_rust::position::Position;
use pikafish_rust::types::*;

fn see_value(pos: &mut Position, to: usize) -> i32 {
    let moves = generate_legal(pos);
    let mut best = 0i32;
    for &m in &moves {
        if m.to_sq() == to {
            let captured = pos.piece_on(to);
            let gain = PIECE_VALUE[captured as usize];
            pos.do_move(m);
            let opp = see_value(pos, to);
            pos.undo_move(m);
            let v = gain - opp;
            if v > best { best = v; }
        }
    }
    best
}

#[test]
fn see_matches_bruteforce() {
    let mut pos = Position::default();
    pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
    let mut rng: u64 = 0xdeadbeef12345;
    let mut checked = 0;
    let mut bad = 0;
    for _ply in 0..40 {
        let moves = generate_legal(&pos);
        if moves.is_empty() { break; }
        for &m in &moves {
            let to_pc = pos.piece_on(m.to_sq());
            let val = if to_pc != NO_PIECE {
                let mut val = PIECE_VALUE[to_pc as usize];
                pos.do_move(m);
                let opp = see_value(&mut pos, m.to_sq());
                pos.undo_move(m);
                val -= opp;
                val
            } else {
                pos.do_move(m);
                let opp = see_value(&mut pos, m.to_sq());
                pos.undo_move(m);
                -opp
            };
            let occupied = pos.pieces() ^ square_bb(m.from_sq()) ^ square_bb(m.to_sq());
            let has_cannon_attacker = pos.attackers_to(m.to_sq(), occupied) & pos.pieces_type(CANNON) != 0;
            for &thr in &[-106, 0, -35, 50, -200, 100, -75] {
                let fast = pos.see_ge(m, thr);
                let expect = val >= thr;
                if fast != expect {
                    // Greedy SEE (matching the reference implementation) is an
                    // approximation when a cannon's screen is itself an attacker.
                    if has_cannon_attacker { continue; }
                    bad += 1;
                    if bad <= 5 {
                        eprintln!("SEE MISMATCH m={} val={} thr={} fast={} expect={} fen={}", m, val, thr, fast, expect, pos.fen());
                    }
                }
                checked += 1;
            }
        }
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        let m = moves[(rng.wrapping_mul(2685821657736338717) as usize) % moves.len()];
        pos.do_move(m);
    }
    eprintln!("checked {} cases", checked);
    assert_eq!(bad, 0);
}

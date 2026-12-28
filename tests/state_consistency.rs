use pikafish_rust::movegen::generate_legal;
use pikafish_rust::position::Position;

#[test]
fn incremental_state_matches_fresh_fen() {
    let mut pos = Position::default();
    pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
    let mut rng: u64 = 0x123456789abcdef;
    let mut mismatches = 0;
    for ply in 0..400 {
        let moves = generate_legal(&pos);
        if moves.is_empty() { break; }
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        let m = moves[(rng.wrapping_mul(2685821657736338717) as usize) % moves.len()];
        pos.do_move(m);
        let fen = pos.fen();
        let mut fresh = Position::default();
        fresh.set(&fen).unwrap();
        let ok = pos.checkers() == fresh.checkers()
            && pos.pawn_key() == fresh.pawn_key()
            && pos.minor_piece_key() == fresh.minor_piece_key()
            && pos.non_pawn_key(pikafish_rust::types::Color::White) == fresh.non_pawn_key(pikafish_rust::types::Color::White)
            && pos.non_pawn_key(pikafish_rust::types::Color::Black) == fresh.non_pawn_key(pikafish_rust::types::Color::Black)
            && pos.rule60_count() == fresh.rule60_count()
            && pos.side_to_move() == fresh.side_to_move()
            && pos.major_material(pikafish_rust::types::Color::White) == fresh.major_material(pikafish_rust::types::Color::White)
            && pos.major_material(pikafish_rust::types::Color::Black) == fresh.major_material(pikafish_rust::types::Color::Black);
        if !ok {
            mismatches += 1;
            if mismatches <= 3 {
                eprintln!("MISMATCH ply={} fen={}", ply, fen);
                eprintln!("  checkers {:x} vs {:x} r60 {} vs {} side {:?} vs {:?}", pos.checkers(), fresh.checkers(), pos.rule60_count(), fresh.rule60_count(), pos.side_to_move(), fresh.side_to_move());
            }
        }
    }
    assert_eq!(mismatches, 0);
}

#[test]
fn gives_check_matches_after_move() {
    let mut pos = Position::default();
    pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
    let mut rng: u64 = 0x9e3779b97f4a7c15;
    let mut bad = 0;
    for _ply in 0..200 {
        let moves = generate_legal(&pos);
        if moves.is_empty() { break; }
        for &m in &moves {
            let gc = pos.gives_check(m);
            pos.do_move(m);
            let actual = pos.checkers() != 0;
            pos.undo_move(m);
            if gc != actual {
                bad += 1;
                if bad <= 5 {
                    eprintln!("GIVES_CHECK MISMATCH move={} gc={} actual={} fen={}", m, gc, actual, pos.fen());
                }
            }
        }
        // verify legal_pseudo accepts all legal moves and rejects all illegal pseudo-legal
        let mut pseudo = pikafish_rust::movegen::MoveList::new();
        pikafish_rust::movegen::generate_pseudo(&pos, pikafish_rust::movegen::GenType::All, &mut pseudo);
        for &m in pseudo.as_slice() {
            let lp = pos.legal_pseudo(m);
            let l = pos.legal(m);
            if lp != l {
                bad += 1;
                if bad <= 8 {
                    eprintln!("LEGAL_PSEUDO MISMATCH move={} lp={} l={} fen={}", m, lp, l, pos.fen());
                }
            }
        }
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        let m = moves[(rng.wrapping_mul(2685821657736338717) as usize) % moves.len()];
        pos.do_move(m);
    }
    assert_eq!(bad, 0);
}

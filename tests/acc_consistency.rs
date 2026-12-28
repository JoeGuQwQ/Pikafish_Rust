//! Consistency checks for the incremental NNUE accumulator derivations
//! (forward and backward) against a full refresh on real weights.
use pikafish_rust::eval::nnue::Network;
use pikafish_rust::movegen::generate_legal;
use pikafish_rust::position::Position;
use pikafish_rust::types::Dirties;
use std::path::Path;

#[test]
fn incremental_and_backward_match_full_refresh() {
    let net = Network::load_file(Path::new("pikafish.nnue")).unwrap();
    let mut pos = Position::default();
    pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();

    let mut rng: u64 = 0x9e3779b97f4a7c15;
    let mut cache = net.new_acc_cache();
    let mut states = vec![net.derive_full_cached(&pos, &mut cache)];
    let mut dirties: Vec<Dirties> = Vec::new();
    let mut fens = vec![pos.fen()];
    let mut fwd_checked = 0usize;
    let mut bwd_checked = 0usize;

    for ply in 0..150 {
        let moves = generate_legal(&pos);
        if moves.is_empty() {
            break;
        }
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        let m = moves[(rng.wrapping_mul(2685821657736338717) as usize) % moves.len()];
        let gc = pos.gives_check(m);
        let mut d = Dirties::default();
        pos.do_move_with_check(m, gc, &mut d);
        let full_child = net.derive_full(&pos);
        let full_parent = &states[ply];

        for c in 0..2 {
            if !d.dirty_piece.requires_refresh[c] {
                let mut out = net.new_acc_state();
                net.derive_perspective_into(full_parent, &d, &pos, c, &mut out);
                assert_eq!(
                    out.acc[c], full_child.acc[c],
                    "forward acc mismatch ply {} c {} fen {} move {}",
                    ply, c, fens.last().unwrap(), m
                );
                assert_eq!(
                    out.bucket[c], full_child.bucket[c],
                    "forward bucket mismatch ply {} c {}", ply, c
                );
                fwd_checked += 1;

                let attack_bucket = full_child.attack_bucket[c] as usize;
                let king_bucket = full_child.bucket[c];
                let mirror = full_child.mirror[c];
                let mut parent_out = net.new_acc_state();
                net.derive_perspective_backward_into(
                    &full_child,
                    &d,
                    c,
                    attack_bucket,
                    king_bucket,
                    mirror,
                    &mut parent_out,
                );
                assert_eq!(
                    parent_out.acc[c], full_parent.acc[c],
                    "backward acc mismatch ply {} c {} fen {} move {}",
                    ply, c, fens.last().unwrap(), m
                );
                bwd_checked += 1;
            }
        }

        states.push(full_child);
        dirties.push(d);
        fens.push(pos.fen());
    }

    eprintln!(
        "checked {} forward and {} backward perspective derivations over {} plies",
        fwd_checked,
        bwd_checked,
        dirties.len()
    );
    assert!(fwd_checked > 0);
    assert!(bwd_checked > 0);
}

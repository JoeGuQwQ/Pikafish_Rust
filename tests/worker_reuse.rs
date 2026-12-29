use pikafish_rust::uci::UciEngine;
#[test]
fn reuse_resize_and_clear() {
    let mut e = UciEngine::new();
    assert!(e.network.is_some());
    let mut first = None;
    for n in [1, 2, 4, 8, 1, 1] {
        e.handle_command(&format!("setoption name Threads value {n}"));
        e.handle_command("ucinewgame");
        e.handle_command("position startpos");
        e.handle_command("go depth 6");
        e.wait_for_search();
        let r = e.last_result;
        assert!(r.best_move.is_ok() && r.nodes > 0);
        if n == 1 {
            let v = (r.nodes, r.score, r.best_move);
            assert_eq!(*first.get_or_insert(v), v);
        }
    }
    for n in [2, 4, 8, 1] {
        e.handle_command(&format!("setoption name Threads value {n}"));
        e.handle_command("ucinewgame");
        e.handle_command("position startpos");
        e.handle_command("go nodes 30000");
        e.wait_for_search();
        let result = e.last_result;
        assert!(result.nodes >= 30000, "{n} threads: {} nodes", result.nodes);
        let mut pos = pikafish_rust::position::Position::default();
        pos.set(pikafish_rust::uci::START_FEN).unwrap();
        assert!(pikafish_rust::movegen::generate_legal(&pos).contains(&result.best_move));
        if result.ponder.is_ok() {
            pos.do_move(result.best_move);
            assert!(pikafish_rust::movegen::generate_legal(&pos).contains(&result.ponder));
        }
    }
    e.handle_command("go infinite");
    e.handle_command("stop");
    e.handle_command("setoption name NumaPolicy value none");
    e.handle_command("position startpos moves h2e2 h9g7");
    e.handle_command("go depth 5");
    e.wait_for_search();
    assert!(e.last_result.best_move.is_ok());
}

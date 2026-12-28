//! Regression test: engine startup and evaluation must not place huge tables
//! on the stack (Windows main threads only get a 1 MiB stack).

use pikafish_rust::movegen::generate_legal;
use pikafish_rust::position::Position;

#[test]
fn startup_and_eval_fit_small_stack() {
    let handle = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut pos = Position::default();
            pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
                .unwrap();
            let moves = generate_legal(&pos);
            assert_eq!(moves.len(), 44);
            // Full engine bootstrap: network load, backend selection, UCI eval.
            let mut engine = pikafish_rust::uci::UciEngine::new();
            engine.handle_command("position startpos");
            engine.handle_command("eval");
            engine.handle_command("setoption name Hash value 16");
            engine.handle_command("position startpos moves h2e2 h9g7");
            engine.handle_command("eval");
            // A real search (runs on the engine's search thread).
            engine.handle_command("go depth 5");
            engine.wait_for_search();
        })
        .expect("spawn small-stack thread");
    handle.join().expect("startup overflowed a 256 KiB stack");
}

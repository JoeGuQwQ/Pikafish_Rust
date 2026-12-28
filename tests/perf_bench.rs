use pikafish_rust::eval::nnue::Network;
use pikafish_rust::position::Position;
use std::path::Path;
use std::time::Instant;

#[test]
#[ignore]
fn micro_bench() {
    let net = Network::load_file(Path::new("pikafish.nnue")).unwrap();
    let mut pos = Position::default();
    pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
    let mut cache = net.new_acc_cache();
    let t = Instant::now();
    let mut acc = net.new_acc_state();
    let n = 2000;
    for _ in 0..n {
        acc = net.derive_full_cached(&pos, &mut cache);
    }
    println!("derive_full_cached: {:.0} ns/call", t.elapsed().as_nanos() as f64 / n as f64);
    let t = Instant::now();
    let mut x = 0i64;
    for _ in 0..n {
        let (p, q, r) = net.evaluate_state_parts(&acc, &pos);
        x += p as i64 + q as i64 + r as i64;
    }
    println!("evaluate_state_parts: {:.0} ns/call (x={})", t.elapsed().as_nanos() as f64 / n as f64, x);
    let t = Instant::now();
    let mut full = net.new_acc_state();
    for _ in 0..n {
        full = net.derive_full(&pos);
    }
    println!("derive_full: {:.0} ns/call", t.elapsed().as_nanos() as f64 / n as f64);
    let _ = full;
}

//! Ignored micro-benchmarks for NNUE evaluation / accumulator / TT paths.
//! Run with: cargo test --release --test micro_bench -- --ignored --nocapture
use pikafish_rust::eval::nnue::{simd, Network};
use pikafish_rust::position::Position;
use std::path::Path;
use std::time::Instant;

fn median(mut v: Vec<u128>) -> u128 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn bench<F: FnMut()>(rounds: usize, iters: usize, mut f: F) -> u128 {
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t.elapsed().as_nanos() / iters as u128);
    }
    median(samples)
}

#[test]
#[ignore]
fn micro_bench() {
    let net = Network::load_file(Path::new("pikafish.nnue")).unwrap();
    let mut pos = Position::default();
    pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
        .unwrap();

    let backends = simd::supported_backends();
    println!("supported backends: {:?}", backends);

    for &b in &backends {
        simd::set_backend(b);
        let mut warm_cache = net.new_acc_cache();
        let acc = net.derive_full_cached(&pos, &mut warm_cache);
        let r = net.evaluate_state(&acc, &pos);

        let eval_ns = bench(7, 20000, || {
            let a = net.evaluate_state(&acc, &pos);
            std::hint::black_box(a);
        });
        let refresh_ns = bench(5, 3000, || {
            let mut c = net.new_acc_cache();
            let a = net.derive_full_cached(&pos, &mut c);
            std::hint::black_box(a);
        });
        let warm_ns = bench(7, 20000, || {
            let a = net.derive_full_cached(&pos, &mut warm_cache);
            std::hint::black_box(a);
        });
        let full_ns = bench(5, 2000, || {
            let a = net.derive_full(&pos);
            std::hint::black_box(a);
        });

        println!(
            "{:>20} | eval {:>4} ns | cached-cold {:>5} ns | cached-warm {:>5} ns | full {:>5} ns | val={}",
            b.name(), eval_ns, refresh_ns, warm_ns, full_ns, r
        );
    }

    net.select_fastest_backend();
    println!("selected: {}", simd::selected_backend_name());
}

#[test]
#[ignore]
fn tt_probe_latency() {
    use pikafish_rust::tt::TranspositionTable;
    use pikafish_rust::types::{Move, Value};
    let tt = TranspositionTable::new(16);
    let mut rng: u64 = 0x123456789abcdef;
    let mut next = || -> u64 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545F4914F6CDD1D)
    };
    let n = 20000;
    let keys: Vec<u64> = (0..n).map(|_| next()).collect();

    let t = Instant::now();
    for &k in &keys {
        let r = tt.probe_entry(k, 0, 0);
        std::hint::black_box(r);
    }
    let cold_ns = t.elapsed().as_nanos() as f64 / n as f64;

    let t = Instant::now();
    for i in 0..n {
        if i + 32 < n {
            tt.prefetch(keys[i + 32]);
        }
        let r = tt.probe_entry(keys[i], 0, 0);
        std::hint::black_box(r);
    }
    let pf_ns = t.elapsed().as_nanos() as f64 / n as f64;

    let t = Instant::now();
    let mut sink = 0u64;
    for i in 0..n {
        tt.prefetch(keys[i]);
        let mut x = i as u64;
        for _ in 0..150 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        }
        sink ^= x;
        let r = tt.probe_entry(keys[i], 0, 0);
        std::hint::black_box(r);
    }
    let delayed_ns = t.elapsed().as_nanos() as f64 / n as f64;

    println!(
        "tt probe: cold {:.0} ns, prefetch-32-ahead {:.0} ns, delayed-600cyc {:.0} ns (sink {})",
        cold_ns, pf_ns, delayed_ns, sink
    );
    let _ = tt.store(1, Move::NONE, 0 as Value, 0 as Value, 1, 0, 0, false);
}

use std::path::PathBuf;

use pikafish_rust::eval::nnue::simd;
use pikafish_rust::eval::nnue::Network;
use pikafish_rust::position::Position;

fn network_path() -> Option<PathBuf> {
    let local = PathBuf::from("pikafish.nnue");
    if local.is_file() {
        return Some(local);
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("pikafish.nnue");
    if manifest.is_file() {
        return Some(manifest);
    }
    None
}

#[test]
fn all_backends_evaluate_identically_on_real_network() {
    let Some(path) = network_path() else {
        return;
    };
    let net = Network::load_file(&path).expect("load network");
    let prev = simd::backend();
    let fens = [
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        "r1ba1a3/4kn3/2n1b4/pNp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2BAKAB2 b - - 3 12",
        "3akab2/9/4b4/p1p1p3p/6p2/2P6/P3P1P1P/2N1C4/9/2BAKAB2 w - - 0 1",
    ];
    let mut states = Vec::new();
    let mut positions = Vec::new();
    for fen in fens {
        let mut pos = Position::default();
        pos.set(fen).expect("valid fen");
        let state = net.derive_full(&pos);
        states.push(state);
        positions.push(pos);
    }

    simd::set_backend(simd::Backend::Scalar);
    let scalar: Vec<_> = states
        .iter()
        .zip(positions.iter())
        .map(|(st, pos)| net.evaluate_state(st, pos))
        .collect();

    let mut backends = simd::supported_backends();
    // The startup selector normally lists BMI2 instead of plain AVX2.
    // Exercise the latter explicitly on machines supporting both.
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && !backends.contains(&simd::Backend::Avx2) {
        backends.push(simd::Backend::Avx2);
    }
    for b in backends {
        simd::set_backend(b);
        eprintln!("NNUE regression backend: {}", simd::selected_backend_name());
        let mut cache = net.new_acc_cache();
        for (i, (st, pos)) in states.iter().zip(positions.iter()).enumerate() {
            let cached = net.derive_full_cached(pos, &mut cache);
            assert_eq!(st.acc, cached.acc, "cached {} position {i}", b.name());
            let got = net.evaluate_state(&cached, pos);
            assert_eq!(
                got, scalar[i],
                "backend {} position {} mismatch",
                b.name(),
                i
            );
        }
    }
    simd::set_backend(prev);
}

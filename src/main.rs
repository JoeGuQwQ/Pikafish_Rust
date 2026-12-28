use pikafish_rust::eval::nnue::legacy::{self, Accumulator, LegacyNetwork};
use pikafish_rust::eval::nnue::zstd;
use pikafish_rust::position::Position;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // Development helpers (not part of the UCI contract).
    if !args.is_empty() && args[0] == "zstd" && args.len() > 1 {
        let data = std::fs::read(&args[1]).expect("read input");
        let t = std::time::Instant::now();
        match zstd::decompress(&data) {
            Ok(out) => {
                println!("ok: {} bytes in {:?}", out.len(), t.elapsed());
                if args.len() > 2 {
                    std::fs::write(&args[2], &out).expect("write output");
                }
            }
            Err(e) => {
                println!("error: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }
    if !args.is_empty() && args[0] == "genfens" && args.len() > 1 {
        let raw = zstd::decompress(&std::fs::read("pikafish.nnue").expect("net")).expect("decompress");
        let net = LegacyNetwork::parse(&raw).expect("parse");
        let mut acc = Accumulator::new(&net);
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
        let mut rng: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0x12345678u64);
        let n: usize = args[1].parse().unwrap_or(40);
        for _ply in 0..n {
            let (raw_v, psqt, positional, bucket) = legacy::evaluate_debug(&net, &mut acc, &pos);
            println!("{} {} {} {} {}", raw_v, psqt, positional, bucket, pos.fen());
            let moves = pikafish_rust::movegen::generate_legal(&pos);
            if moves.is_empty() {
                break;
            }
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let k = ((rng.wrapping_mul(2685821657736338717)) as usize) % moves.len();
            pos.do_move(moves[k]);
        }
        return;
    }

    // Command-line arguments are treated as one-shot UCI commands (like the baseline engine).
    if !args.is_empty() {
        let mut engine = pikafish_rust::uci::UciEngine::new();
        let cmd = args.join(" ");
        engine.handle_command(&cmd);
        engine.wait_for_search();
        return;
    }
    pikafish_rust::uci::main_loop();
}

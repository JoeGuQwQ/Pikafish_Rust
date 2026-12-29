// Generate disjoint, reproducible position sets without sampling by engine score.
// cargo run --release --example suites -- target/perf/<id>
use pikafish_rust::{movegen::generate_legal, position::Position, uci::START_FEN};
use std::{collections::HashSet, fs, path::PathBuf};
fn next(x: &mut u64) -> usize {
    *x ^= *x >> 12;
    *x ^= *x << 25;
    *x ^= *x >> 27;
    x.wrapping_mul(2685821657736338717) as usize
}
fn main() {
    let dir = PathBuf::from(std::env::args_os().nth(1).expect("output directory"));
    fs::create_dir_all(&dir).unwrap();
    let mut seen = HashSet::new();
    for (set, n, seed) in [
        ("dev", 6, 8123u64),
        ("holdout", 10, 38777),
        ("validation", 250, 128931),
    ] {
        let mut remaining = [n; 4];
        let mut lines = Vec::new();
        for game in 1..=20000 {
            if remaining == [0; 4] {
                break;
            }
            let mut rng = seed + game;
            let mut p = Position::default();
            p.set(START_FEN).unwrap();
            let category = (game % 4) as usize;
            if remaining[category] == 0 {
                continue;
            }
            let min_ply = [4 + next(&mut rng) % 14, 24, 30, 50][category];
            for ply in 0..190 {
                let moves = generate_legal(&p);
                if moves.is_empty() {
                    break;
                }
                let captures: Vec<_> = moves.iter().copied().filter(|&m| p.capture(m)).collect();
                let count = p.pieces().count_ones();
                let eligible = match category {
                    0 => count >= 26,
                    1 => count > 15 && (p.checkers() != 0 || captures.len() >= 4),
                    2 => count > 15 && p.checkers() == 0 && captures.len() <= 1,
                    _ => count <= 14 && count >= 9,
                };
                if ply >= min_ply
                    && eligible
                    && moves.len() > 1
                    && p.rule60_count() < 80
                    && (set != "validation" || p.checkers() == 0)
                    && seen.insert(p.st().key)
                {
                    lines.push(format!("position fen {}", p.fen()));
                    remaining[category] -= 1;
                    break;
                }
                let choices = if category == 3 && !captures.is_empty() && next(&mut rng) % 3 != 0 {
                    &captures
                } else {
                    &moves
                };
                p.do_move(choices[next(&mut rng) % choices.len()]);
            }
        }
        assert_eq!(remaining, [0; 4]);
        fs::write(dir.join(format!("{set}.json")), format!("{:?}\n", lines)).unwrap();
    }
}

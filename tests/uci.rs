//! End-to-end UCI contract tests (spawn the compiled binary).

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

struct Engine {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
}

impl Engine {
    fn spawn_in(cwd: &std::path::Path) -> Engine {
        let exe = env!("CARGO_BIN_EXE_pikafish-rust");
        let mut child = Command::new(exe)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn engine");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Engine { child, stdin, rx }
    }

    fn spawn() -> Engine {
        Engine::spawn_in(std::path::Path::new(env!("CARGO_MANIFEST_DIR")))
    }

    fn send(&mut self, cmd: &str) {
        writeln!(self.stdin, "{}", cmd).unwrap();
        self.stdin.flush().unwrap();
    }

    fn collect_until(&mut self, pred: impl Fn(&str) -> bool, timeout_ms: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            let now = std::time::Instant::now();
            if now >= deadline {
                panic!("timeout waiting for output; got: {:?}", lines);
            }
            match self.rx.recv_timeout(deadline - now) {
                Ok(l) => {
                    let done = pred(&l);
                    lines.push(l);
                    if done {
                        return lines;
                    }
                }
                Err(_) => panic!("timeout waiting for output; got: {:?}", lines),
            }
        }
    }

    fn quit(mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn handshake_and_options() {
    let mut e = Engine::spawn();
    e.send("uci");
    let lines = e.collect_until(|l| l.trim() == "uciok", 30_000);
    let joined = lines.join("\n");
    assert!(joined.contains("id name Pikafish-Rust"));
    for opt in [
        "option name Debug Log File type string",
        "option name NumaPolicy type string default auto",
        "option name Threads type spin default 1 min 1 max ",
        "option name Hash type spin default 16 min 1 max 33554432",
        "option name Clear Hash type button",
        "option name Ponder type check default false",
        "option name MultiPV type spin default 1 min 1 max 128",
        "option name Move Overhead type spin default 30 min 0 max 5000",
        "option name nodestime type spin default 0 min 0 max 10000",
        "option name Skill Level type spin default 20 min 0 max 20",
        "option name Mate Threat Depth type spin default 10 min 0 max 10",
        "option name Repetition Rule type combo default AsianRule var AsianRule var ChineseRule var SkyRule var ComputerRule var YitianRule var AllowChase var NoJudgement",
        "option name Draw Rule type combo default None var None var DrawAsBlackWin var DrawAsRedWin var DrawRepAsBlackWin var DrawRepAsRedWin",
        "option name Sixty Move Rule type check default true",
        "option name Rule60MaxPly type spin default 120 min 1 max 150",
        "option name UCI_LimitStrength type check default false",
        "option name UCI_Elo type spin default 1280 min 1280 max 3133",
        "option name ScoreType type combo default Elo var Elo var PawnValueNormalized var Raw",
        "option name LU_Output type check default true",
        "option name UCI_ShowWDL type check default true",
        "option name EvalFile type string default pikafish.nnue",
    ] {
        assert!(joined.contains(opt), "missing option line: {} in\n{}", opt, joined);
    }
    e.send("isready");
    let lines = e.collect_until(|l| l.trim() == "readyok", 10_000);
    assert!(lines.iter().any(|l| l.contains("readyok")));
    e.quit();
}

#[test]
fn perft_startpos() {
    let mut e = Engine::spawn();
    e.send("position startpos");
    e.send("go perft 3");
    let lines = e.collect_until(|l| l.contains("Nodes searched: 79666"), 30_000);
    assert!(lines.iter().any(|l| l.starts_with("a3a4:")));
    e.quit();
}

#[test]
fn search_returns_legal_bestmove_and_pv() {
    let mut e = Engine::spawn();
    e.send("position startpos");
    e.send("go depth 5");
    let lines = e.collect_until(|l| l.starts_with("bestmove "), 60_000);
    let best = lines
        .iter()
        .find(|l| l.starts_with("bestmove "))
        .unwrap()
        .clone();
    let bm = best.split_whitespace().nth(1).unwrap().to_string();
    assert_eq!(bm.len(), 4, "unexpected bestmove {}", best);
    assert!(lines.iter().any(|l| l.starts_with("info depth 5 ")));
    let last_info = lines
        .iter()
        .rev()
        .find(|l| l.starts_with("info depth 5 "))
        .unwrap();
    assert!(last_info.contains(" score cp ") || last_info.contains(" score mate "));
    assert!(last_info.contains(" pv "));
    // The PV must start with the best move.
    let pv_part = last_info.split(" pv ").nth(1).unwrap();
    assert_eq!(pv_part.split_whitespace().next().unwrap(), bm);
    e.quit();
}

#[test]
fn fixed_depth_is_deterministic() {
    fn run() -> Vec<String> {
        let mut e = Engine::spawn();
        e.send("position startpos");
        e.send("go depth 4");
        let lines = e.collect_until(|l| l.starts_with("bestmove "), 60_000);
        e.quit();
        lines
            .into_iter()
            .filter(|l| l.starts_with("info depth") || l.starts_with("bestmove"))
            .map(|l| {
                l.split_whitespace()
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .map(|l| {
                // Strip timing-dependent fields.
                let mut out = Vec::new();
                let toks: Vec<&str> = l.split(' ').collect();
                let mut i = 0;
                while i < toks.len() {
                    if toks[i] == "nps" || toks[i] == "time" {
                        i += 2;
                        continue;
                    }
                    out.push(toks[i]);
                    i += 1;
                }
                out.join(" ")
            })
            .collect()
    }
    let a = run();
    let b = run();
    assert_eq!(a, b);
}

#[test]
fn eval_file_is_transactional_and_errors_are_reported() {
    let mut e = Engine::spawn();
    // Invalid network: error reported, previous network kept.
    e.send("setoption name EvalFile value no-such-file.nnue");
    let lines = e.collect_until(|l| l.contains("ERROR"), 10_000);
    assert!(lines.iter().any(|l| l.contains("no-such-file.nnue")));
    e.send("position startpos");
    e.send("go depth 3");
    let lines = e.collect_until(|l| l.starts_with("bestmove "), 60_000);
    let bm = lines.last().unwrap().split_whitespace().nth(1).unwrap();
    assert!(bm.len() == 4 && bm != "0000");

    // Malformed FEN / move / command must not crash or corrupt state.
    e.send("position fen this is not a fen");
    let lines = e.collect_until(|l| l.contains("ERROR"), 10_000);
    assert!(lines.iter().any(|l| l.contains("ERROR")));
    e.send("position startpos moves z9z9");
    let lines = e.collect_until(|l| l.contains("ERROR"), 10_000);
    assert!(lines.iter().any(|l| l.contains("illegal move")));
    e.send("nonexistentcommand");
    let lines = e.collect_until(|l| l.contains("Unknown command"), 10_000);
    assert!(lines.iter().any(|l| l.contains("nonexistentcommand")));
    e.send("isready");
    e.collect_until(|l| l.trim() == "readyok", 10_000);
    e.quit();
}

#[test]
fn commands_d_eval_flip() {
    let mut e = Engine::spawn();
    e.send("position startpos moves h2e2");
    e.send("d");
    let lines = e.collect_until(|l| l.starts_with("Checkers"), 10_000);
    let joined = lines.join("\n");
    assert!(joined.contains("Fen: "));
    assert!(joined.contains("1C2C4"));
    e.send("eval");
    let lines = e.collect_until(|l| l.starts_with("Raw network output"), 10_000);
    let joined = lines.join("\n");
    assert!(joined.contains("NNUE evaluation"));
    assert!(joined.contains("Final evaluation"));
    e.send("flip");
    e.send("d");
    let lines = e.collect_until(|l| l.starts_with("Checkers"), 10_000);
    let joined = lines.join("\n");
    assert!(joined.contains(" b "), "expected black to move after flip: {}", joined);
    e.quit();
}

#[test]
fn missing_network_still_handshakes_and_refuses_search() {
    // Copy the executable into an isolated directory that contains no network file
    // (the executable directory is also searched for pikafish.nnue).
    let temp = std::env::temp_dir().join("pikafish_rust_no_net_test");
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).unwrap();
    let exe_name = if cfg!(windows) { "pikafish-rust.exe" } else { "pikafish-rust" };
    let copied_exe = temp.join(exe_name);
    std::fs::copy(env!("CARGO_BIN_EXE_pikafish-rust"), &copied_exe).unwrap();
    let mut child = Command::new(&copied_exe)
        .current_dir(&temp)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn engine copy");
    let stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            match line {
                Ok(l) => {
                    if tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    let mut e = Engine { child, stdin, rx };
    e.send("uci");
    let lines = e.collect_until(|l| l.trim() == "uciok", 10_000);
    assert!(lines.iter().any(|l| l.trim() == "uciok") || lines.last().unwrap().trim() == "uciok");
    e.send("isready");
    e.collect_until(|l| l.trim() == "readyok", 10_000);
    e.send("position startpos");
    e.send("go depth 2");
    let lines = e.collect_until(|l| l.starts_with("bestmove "), 10_000);
    let joined = lines.join("\n");
    assert!(joined.contains("ERROR"), "expected error info string, got {}", joined);
    assert!(joined.contains("bestmove 0000"), "got {}", joined);
    e.quit();
}

#[test]
fn infinite_search_can_be_stopped() {
    let mut e = Engine::spawn();
    e.send("position startpos");
    e.send("go infinite");
    std::thread::sleep(std::time::Duration::from_millis(200));
    e.send("stop");
    let lines = e.collect_until(|l| l.starts_with("bestmove "), 10_000);
    let best = lines.iter().find(|l| l.starts_with("bestmove ")).unwrap();
    assert_ne!(best.split_whitespace().nth(1).unwrap(), "0000");
    e.quit();
}

#[test]
fn extra_options_are_accepted_and_effective() {
    let mut e = Engine::spawn();
    for cmd in [
        "setoption name Move Overhead value 30",
        "setoption name Skill Level value 0",
        "setoption name Mate Threat Depth value 4",
        "setoption name Repetition Rule value ChineseRule",
        "setoption name Repetition Rule value AllowChase",
        "setoption name Repetition Rule value NoJudgement",
        "setoption name Draw Rule value DrawAsRedWin",
        "setoption name Draw Rule value None",
        "setoption name Sixty Move Rule value true",
        "setoption name Rule60MaxPly value 100",
        "setoption name UCI_LimitStrength value true",
        "setoption name UCI_Elo value 1280",
        "setoption name UCI_LimitStrength value false",
        "setoption name ScoreType value Raw",
        "setoption name ScoreType value PawnValueNormalized",
        "setoption name ScoreType value Elo",
        "setoption name LU_Output value false",
        "setoption name LU_Output value true",
    ] {
        e.send(cmd);
    }
    e.send("position startpos");
    e.send("go depth 3");
    let lines = e.collect_until(|l| l.starts_with("bestmove "), 60_000);
    assert!(!lines.iter().any(|l| l.contains("No such option")));
    let best = lines.iter().find(|l| l.starts_with("bestmove ")).unwrap();
    let bm = best.split_whitespace().nth(1).unwrap();
    assert_eq!(bm.len(), 4);
    // Invalid combo values are ignored silently.
    e.send("setoption name Repetition Rule value NotARule");
    e.send("isready");
    e.collect_until(|l| l.trim() == "readyok", 10_000);
    // Skill level 0 restricts search depth/strength but still returns a legal move.
    e.send("setoption name Skill Level value 0");
    e.send("position startpos");
    e.send("go depth 10");
    let lines = e.collect_until(|l| l.starts_with("bestmove "), 60_000);
    let best = lines.iter().find(|l| l.starts_with("bestmove ")).unwrap();
    assert_eq!(best.split_whitespace().nth(1).unwrap().len(), 4);
    e.quit();
}

#[test]
fn multithread_and_multipv_options_work() {
    let mut e = Engine::spawn();
    e.send("setoption name Threads value 2");
    e.send("setoption name Hash value 32");
    e.send("setoption name MultiPV value 2");
    e.send("position startpos");
    e.send("go depth 3");
    let lines = e.collect_until(|l| l.starts_with("bestmove "), 120_000);
    let joined = lines.join("\n");
    assert!(joined.contains("multipv 2"), "expected two PV lines:\n{}", joined);
    assert!(lines.iter().any(|l| l.starts_with("bestmove ")));
    e.quit();
}

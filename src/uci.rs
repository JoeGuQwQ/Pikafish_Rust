//! UCI protocol front end and engine session state.

use std::io::{BufRead, Write};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use crate::bitboard::*;
use crate::eval::nnue::{Network, DEFAULT_NETWORK_NAME};
use crate::eval::scale_evaluation_parts;
use crate::movegen::{self, perft};
use crate::position::Position;
use crate::search::{
    spawn_search, to_cp, Limits, ScoreType, SearchOptions, SearchResult, SearchState, SearchTask,
};
use crate::position::{DrawRule, RepetitionRule};
use crate::tt::TranspositionTable;
use crate::types::*;

pub const START_FEN: &str = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1";

#[derive(Clone, Debug)]
pub struct UciOptions {
    pub debug_log_file: String,
    pub numa_policy: String,
    pub threads: usize,
    pub hash_mb: usize,
    pub ponder: bool,
    pub multi_pv: usize,
    pub move_overhead: i64,
    pub nodestime: i64,
    pub skill_level: i64,
    pub mate_threat_depth: i64,
    pub repetition_rule: String,
    pub draw_rule: String,
    pub sixty_move_rule: bool,
    pub rule60_max_ply: i64,
    pub uci_limit_strength: bool,
    pub uci_elo: i64,
    pub score_type: String,
    pub lu_output: bool,
    pub uci_show_wdl: bool,
    pub eval_file: String,
}

impl Default for UciOptions {
    fn default() -> Self {
        UciOptions {
            debug_log_file: String::new(),
            numa_policy: "auto".to_string(),
            threads: 1,
            hash_mb: 16,
            ponder: false,
            multi_pv: 1,
            move_overhead: 30,
            nodestime: 0,
            skill_level: 20,
            mate_threat_depth: 10,
            repetition_rule: "AsianRule".to_string(),
            draw_rule: "None".to_string(),
            sixty_move_rule: true,
            rule60_max_ply: 120,
            uci_limit_strength: false,
            uci_elo: 1280,
            score_type: "Elo".to_string(),
            lu_output: true,
            uci_show_wdl: true,
            eval_file: DEFAULT_NETWORK_NAME.to_string(),
        }
    }
}

pub struct UciEngine {
    pub tt: Arc<TranspositionTable>,
    pub network: Option<Arc<Network>>,
    pub net_error: Option<String>,
    pub pos: Position,
    pub opts: UciOptions,
    pub search: Option<SearchTask>,
    pub log: Option<std::fs::File>,
    pub current_cmd: String,
    pub last_search_nodes: Option<u64>,
    pub last_result: SearchResult,
    pub search_state: Option<Box<SearchState>>,
}

impl Default for UciEngine {
    fn default() -> Self {
        UciEngine::new()
    }
}

impl UciEngine {
    pub fn new() -> UciEngine {
        let opts = UciOptions::default();
        let tt = Arc::new(TranspositionTable::new(opts.hash_mb));
        let mut eng = UciEngine {
            tt,
            network: None,
            net_error: None,
            pos: Position::default(),
            opts,
            search: None,
            log: None,
            current_cmd: String::new(),
            last_search_nodes: None,
            last_result: SearchResult::default(),
            search_state: Some(SearchState::new()),
        };
        let _ = eng.pos.set(START_FEN);
        let name = eng.opts.eval_file.clone();
        if !eng.load_network(&name) {
            if let Some(err) = &eng.net_error {
                println!("info string ERROR: {}", err);
            }
        }
        eng
    }

    // ------------------------------------------------------------------
    // Network management
    // ------------------------------------------------------------------

    pub fn load_network(&mut self, name: &str) -> bool {
        let path = match Network::locate(name) {
            Some(p) => p,
            None => {
                self.net_error = Some(format!(
                    "network file '{}' not found (searched current working directory and executable directory)",
                    name
                ));
                return false;
            }
        };
        match Network::load_file(&path) {
            Ok(net) => {
                println!(
                    "info string SIMD backend: {}",
                    crate::eval::nnue::simd::selected_backend_name()
                );
                self.network = Some(Arc::new(net));
                self.net_error = None;
                self.opts.eval_file = name.to_string();
                true
            }
            Err(e) => {
                self.net_error = Some(format!("failed to load network '{}': {}", name, e));
                false
            }
        }
    }

    pub fn has_network(&self) -> bool {
        self.network.is_some()
    }

    // ------------------------------------------------------------------
    // Search control
    // ------------------------------------------------------------------

    fn poll_search(&mut self) {
        let finished = match &self.search {
            Some(task) => task.join.as_ref().map_or(true, |j| j.is_finished()),
            None => false,
        };
        if finished {
            self.wait_for_search();
        }
    }

    fn is_searching(&mut self) -> bool {
        self.poll_search();
        self.search.is_some()
    }

    pub fn wait_for_search(&mut self) {
        if let Some(mut task) = self.search.take() {
            if let Some(join) = task.join.take() {
                let _ = join.join();
            }
            if let Ok(mut g) = task.state_out.lock() {
                if let Some(st) = g.take() {
                    self.search_state = Some(st);
                }
            }
            if let Ok(r) = task.result.lock() {
                self.last_result = *r;
                self.last_search_nodes = Some(r.nodes);
            }
        }
    }

    pub fn stop_search(&mut self) {
        if let Some(task) = &self.search {
            task.stop.store(true, Ordering::Relaxed);
        }
        self.wait_for_search();
    }

    fn print_thread_allocation(&self) {
        println!("info string NumaPolicy: {}", self.opts.numa_policy);
        println!(
            "info string Using {} thread{}",
            self.opts.threads,
            if self.opts.threads == 1 { "" } else { "s" }
        );
        println!(
            "info string Threads: {} (shared lock-free TT, Lazy SMP helpers)",
            self.opts.threads
        );
    }

    fn effective_skill(&self) -> i32 {
        if self.opts.uci_limit_strength {
            let span = 3133 - 1280;
            let s = (self.opts.uci_elo - 1280) * 20 / span;
            s.clamp(0, 20) as i32
        } else {
            self.opts.skill_level.clamp(0, 20) as i32
        }
    }

    fn repetition_rule(&self) -> RepetitionRule {
        match self.opts.repetition_rule.as_str() {
            "ChineseRule" => RepetitionRule::ChineseRule,
            "SkyRule" => RepetitionRule::SkyRule,
            "ComputerRule" => RepetitionRule::ComputerRule,
            "YitianRule" => RepetitionRule::YitianRule,
            "AllowChase" => RepetitionRule::AllowChase,
            "NoJudgement" => RepetitionRule::NoJudgement,
            _ => RepetitionRule::AsianRule,
        }
    }

    fn draw_rule(&self) -> DrawRule {
        match self.opts.draw_rule.as_str() {
            "DrawAsBlackWin" => DrawRule::DrawAsBlackWin,
            "DrawAsRedWin" => DrawRule::DrawAsRedWin,
            "DrawRepAsBlackWin" => DrawRule::DrawRepAsBlackWin,
            "DrawRepAsRedWin" => DrawRule::DrawRepAsRedWin,
            _ => DrawRule::None,
        }
    }

    fn score_type(&self) -> ScoreType {
        ScoreType::from_str(&self.opts.score_type).unwrap_or(ScoreType::Elo)
    }

    fn sync_rule_settings(&mut self) {
        self.pos.rule_settings.repetition = self.repetition_rule();
        self.pos.rule_settings.draw_rule = self.draw_rule();
        self.pos.rule_settings.sixty_move_rule = self.opts.sixty_move_rule;
        self.pos.rule_settings.rule60_max_ply = self.opts.rule60_max_ply as i32;
    }

    fn search_options(&mut self) -> SearchOptions {
        self.sync_rule_settings();
        SearchOptions {
            multi_pv: self.opts.multi_pv,
            move_overhead: self.opts.move_overhead,
            nodestime: self.opts.nodestime,
            ponder: self.opts.ponder,
            show_wdl: self.opts.uci_show_wdl,
            threads: self.opts.threads,
            hash_mb: self.opts.hash_mb,
            skill: self.effective_skill(),
            mate_threat_depth: self.opts.mate_threat_depth as i32,
            score_type: self.score_type(),
        }
    }

    fn cmd_go(&mut self, args: &[&str]) {
        if let Some(st) = &mut self.search_state {
            st.ensure_threads(self.opts.threads);
        }
        let limits = self.parse_limits(args);
        if limits.perft > 0 {
            self.cmd_perft(limits.perft);
            return;
        }
        self.print_thread_allocation();
        if !self.has_network() {
            let msg = self
                .net_error
                .clone()
                .unwrap_or_else(|| "no NNUE network loaded".to_string());
            println!("info string ERROR: {}", msg);
            println!("bestmove 0000");
            return;
        }
        if self.is_searching() {
            println!("info string ERROR: search already running");
            return;
        }
        if let Some(net) = &self.network {
            println!("info string {}", net.description());
        }
        self.wait_for_search();
        self.tt.new_search();
        let opts = self.search_options();
        let state = self
            .search_state
            .take()
            .unwrap_or_else(SearchState::new);
        let task = spawn_search(
            self.tt.clone(),
            self.network.clone().unwrap(),
            self.pos.clone(),
            limits,
            opts,
            state,
        );
        self.search = Some(task);
    }

    fn parse_limits(&self, args: &[&str]) -> Limits {
        let mut limits = Limits::default();
        limits.start = Instant::now();
        let mut i = 0usize;
        while i < args.len() {
            let tok = args[i];
            i += 1;
            let next_i64 = |i: &mut usize| -> i64 {
                if *i < args.len() {
                    let v = args[*i].parse::<i64>().unwrap_or(0);
                    *i += 1;
                    v
                } else {
                    0
                }
            };
            match tok {
                "searchmoves" => {
                    while i < args.len() {
                        if let Some(m) = parse_uci_move(&self.pos, args[i]) {
                            limits.searchmoves.push(m);
                        }
                        i += 1;
                    }
                }
                "wtime" => limits.time[0] = next_i64(&mut i),
                "btime" => limits.time[1] = next_i64(&mut i),
                "winc" => limits.inc[0] = next_i64(&mut i),
                "binc" => limits.inc[1] = next_i64(&mut i),
                "movestogo" => limits.movestogo = next_i64(&mut i),
                "depth" => limits.depth = next_i64(&mut i) as i32,
                "nodes" => limits.nodes = next_i64(&mut i).max(0) as u64,
                "movetime" => limits.movetime = next_i64(&mut i),
                "mate" => limits.mate = next_i64(&mut i) as i32,
                "perft" => limits.perft = next_i64(&mut i) as i32,
                "infinite" => limits.infinite = true,
                "ponder" => limits.ponder = true,
                _ => {}
            }
        }
        if limits.infinite {
            limits.time = [0, 0];
            limits.movetime = 0;
            limits.depth = 0;
            limits.nodes = 0;
        }
        if limits.movetime > 0 {
            limits.time = [0, 0];
        }
        if limits.ponder {
            // While pondering the engine searches until ponderhit/stop.
            limits.ponder = true;
        }
        limits
    }

    fn cmd_perft(&mut self, depth: i32) {
        let depth = depth.max(0);
        let moves = movegen::generate_legal(&self.pos);
        let mut nodes = 0u64;
        for &m in &moves {
            let cnt = if depth <= 1 {
                1
            } else {
                self.pos.do_move(m);
                let c = perft(&mut self.pos, depth - 1);
                self.pos.undo_move(m);
                c
            };
            println!("{}: {}", m, cnt);
            nodes += cnt;
        }
        println!("\nNodes searched: {}\n", nodes);
    }

    // ------------------------------------------------------------------
    // Position / display
    // ------------------------------------------------------------------

    fn cmd_position(&mut self, args: &[&str]) {
        let mut fen = String::new();
        let mut i = 0usize;
        if i >= args.len() {
            return;
        }
        if args[i] == "startpos" {
            fen = START_FEN.to_string();
            i += 1;
        } else if args[i] == "fen" {
            i += 1;
            while i < args.len() && args[i] != "moves" {
                if !fen.is_empty() {
                    fen.push(' ');
                }
                fen.push_str(args[i]);
                i += 1;
            }
        } else {
            println!("info string ERROR: invalid position command");
            return;
        }

        self.sync_rule_settings();
        let mut new_pos = Position::default();
        new_pos.rule_settings = self.pos.rule_settings;
        if let Err(e) = new_pos.set(&fen) {
            println!("info string ERROR: {}", e);
            return;
        }

        let mut moves: Vec<&str> = Vec::new();
        if i < args.len() && args[i] == "moves" {
            moves = args[i + 1..].to_vec();
        } else if i < args.len() {
            moves = args[i..].to_vec();
        }
        for ms in moves {
            match parse_uci_move(&new_pos, ms) {
                Some(m) => new_pos.do_move(m),
                None => {
                    println!("info string ERROR: illegal move '{}'", ms);
                    return;
                }
            }
        }
        self.pos = new_pos;
    }

    fn cmd_d(&self) {
        let mut out = String::new();
        out.push_str("\n +---+---+---+---+---+---+---+---+---+\n");
        for r in (0..=9).rev() {
            for f in 0..=8 {
                out.push_str(" | ");
                out.push(PIECE_TO_CHAR[self.pos.piece_on(make_square(f, r)) as usize]);
            }
            out.push_str(&format!(" | {}\n +---+---+---+---+---+---+---+---+---+\n", r));
        }
        out.push_str("   a   b   c   d   e   f   g   h   i\n");
        out.push_str(&format!("\nFen: {}\n", self.pos.fen()));
        out.push_str(&format!("Key: {:016X}\nCheckers:", self.pos.key()));
        let mut c = self.pos.checkers();
        while c != 0 {
            let s = pop_lsb(&mut c);
            out.push_str(&format!(" {}", square_to_string(s)));
        }
        println!("{}", out);
    }

    fn cmd_eval(&mut self) {
        if !self.has_network() {
            println!(
                "info string ERROR: {}",
                self.net_error
                    .clone()
                    .unwrap_or_else(|| "no network".to_string())
            );
            return;
        }
        println!("{}", self.pos.pretty());
        if self.pos.checkers() != 0 {
            println!("Final evaluation: none (in check)");
            return;
        }
        let net = self.network.clone().unwrap();
        let mut acc = net.new_accumulator();
        let optimism = 0;
        let (raw, psqt, positional, bucket) = net.evaluate_debug(&self.pos, &mut acc);
        let _ = (psqt, positional);
        // Recompute via the accumulator path to obtain the same split the
        // search uses (debug helper returns pre-scaled components).
        let stm = self.pos.side_to_move.index();
        let opp = self.pos.side_to_move.flip().index();
        let _ = (stm, opp);
        let (p_part, q_part, raw2) = {
            let mut state = net.new_acc_state();
            let mut cache = net.new_acc_cache();
            net.refresh_perspective_cached(&mut state, &self.pos, 0, &mut cache);
            net.refresh_perspective_cached(&mut state, &self.pos, 1, &mut cache);
            net.evaluate_state_parts(&state, &self.pos)
        };
        let _ = raw2;
        let scaled = scale_evaluation_parts(raw, p_part, q_part, optimism, &self.pos);
        println!("\nNNUE bucket: {} (psqt {}, positional {})", bucket, psqt, positional);
        println!(
            "NNUE evaluation          {} (side to move, internal units)",
            raw
        );
        let stm = self.pos.side_to_move;
        let raw_white = if stm == Color::White { raw } else { -raw };
        let scaled_white = if stm == Color::White { scaled } else { -scaled };
        println!(
            "NNUE evaluation        {:.2} (white side)",
            0.01 * to_cp(raw_white, &self.pos) as f64
        );
        println!(
            "Final evaluation      {:.2} (white side) [with scaled NNUE, optimism {}]",
            0.01 * to_cp(scaled_white, &self.pos) as f64,
            optimism
        );
        println!("Raw network output: {}", raw);
    }

    fn cmd_compiler(&self) {
        println!(
            "Compilation architecture   : {}",
            crate::eval::nnue::simd::selected_backend_name()
        );
        println!(
            "rustc {} (codegen units: 1, lto: thin, target: {})",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::ARCH
        );
        println!("built with the Rust standard library only (no third-party crates)");
    }

    fn cmd_export_net(&mut self, args: &[&str]) {
        if !self.has_network() {
            println!("info string Failed to export a net. No network file is currently loaded.");
            return;
        }
        let net = self.network.clone().unwrap();
        let target = if !args.is_empty() {
            args[0].to_string()
        } else {
            self.opts.eval_file.clone()
        };
        match std::fs::copy(&net.path, &target) {
            Ok(_) => println!(
                "info string Network saved successfully to {}",
                target
            ),
            Err(e) => println!("info string Failed to export a net: {}", e),
        }
    }

    // ------------------------------------------------------------------
    // Options
    // ------------------------------------------------------------------

    pub fn print_options(&self) {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let max_threads = (4 * cpus).max(1024);
        println!();
        println!("option name Debug Log File type string default <empty>");
        println!("option name NumaPolicy type string default auto");
        println!("option name Threads type spin default 1 min 1 max {}", max_threads);
        println!("option name Hash type spin default 16 min 1 max 33554432");
        println!("option name Clear Hash type button");
        println!("option name Ponder type check default false");
        println!("option name MultiPV type spin default 1 min 1 max 128");
        println!("option name Move Overhead type spin default 30 min 0 max 5000");
        println!("option name nodestime type spin default 0 min 0 max 10000");
        println!("option name Skill Level type spin default 20 min 0 max 20");
        println!("option name Mate Threat Depth type spin default 10 min 0 max 10");
        println!(
            "option name Repetition Rule type combo default AsianRule var AsianRule var ChineseRule var SkyRule var ComputerRule var YitianRule var AllowChase var NoJudgement"
        );
        println!(
            "option name Draw Rule type combo default None var None var DrawAsBlackWin var DrawAsRedWin var DrawRepAsBlackWin var DrawRepAsRedWin"
        );
        println!("option name Sixty Move Rule type check default true");
        println!("option name Rule60MaxPly type spin default 120 min 1 max 150");
        println!("option name UCI_LimitStrength type check default false");
        println!("option name UCI_Elo type spin default 1280 min 1280 max 3133");
        println!(
            "option name ScoreType type combo default Elo var Elo var PawnValueNormalized var Raw"
        );
        println!("option name LU_Output type check default true");
        println!("option name UCI_ShowWDL type check default true");
        println!("option name EvalFile type string default pikafish.nnue");
    }

    fn log_line(&mut self, line: &str) {
        if let Some(f) = &mut self.log {
            let _ = writeln!(f, "{}", line);
            let _ = f.flush();
        }
    }

    fn cmd_setoption(&mut self, args: &[&str]) {
        // Parse: setoption name <name tokens> [value <value tokens>]
        let mut idx = 0usize;
        if idx < args.len() && args[idx].eq_ignore_ascii_case("name") {
            idx += 1;
        }
        let mut name_parts: Vec<&str> = Vec::new();
        while idx < args.len() && !args[idx].eq_ignore_ascii_case("value") {
            name_parts.push(args[idx]);
            idx += 1;
        }
        let name = name_parts.join(" ");
        let mut value_parts: Vec<&str> = Vec::new();
        if idx < args.len() && args[idx].eq_ignore_ascii_case("value") {
            idx += 1;
            while idx < args.len() {
                value_parts.push(args[idx]);
                idx += 1;
            }
        }
        let value = value_parts.join(" ");
        let lname = name.to_ascii_lowercase();

        // Weight switching is transactional: reject while a search is running.
        if lname == "evalfile" && self.is_searching() {
            println!(
                "info string ERROR: cannot change EvalFile while a search is running"
            );
            return;
        }
        if lname == "evalfile" {
            self.wait_for_search();
            if value.is_empty() {
                println!("info string ERROR: empty EvalFile value");
                return;
            }
            if self.load_network(&value) {
                println!("info string {}", self.network.as_ref().unwrap().description());
            } else {
                println!(
                    "info string ERROR: {} (keeping previous network)",
                    self.net_error.clone().unwrap_or_default()
                );
            }
            return;
        }

        self.wait_for_search();

        match lname.as_str() {
            "debug log file" => {
                if value.is_empty() || value == "<empty>" {
                    self.log = None;
                    self.opts.debug_log_file.clear();
                } else {
                    match std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&value)
                    {
                        Ok(f) => {
                            self.log = Some(f);
                            self.opts.debug_log_file = value;
                        }
                        Err(e) => {
                            println!("info string ERROR: cannot open debug log '{}': {}", value, e);
                        }
                    }
                }
            }
            "numapolicy" => {
                let valid = matches!(value.as_str(), "auto" | "system" | "hardware" | "none")
                    || value
                        .chars()
                        .all(|c| c.is_ascii_digit() || c == ',' || c == ' ');
                if valid && !value.is_empty() {
                    self.opts.numa_policy = value;
                } else {
                    println!(
                        "info string NumaPolicy: invalid value '{}', keeping previous config.",
                        value
                    );
                }
            }
            "threads" => {
                let cpus = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1);
                let max_threads = (4 * cpus).max(1024) as i64;
                match parse_spin(&value, 1, max_threads) {
                    Some(v) => self.opts.threads = v as usize,
                    None => return,
                }
            }
            "threads_old" => match parse_spin(&value, 1, 1024) {
                Some(v) => self.opts.threads = v as usize,
                None => return,
            },
            "hash" => match parse_spin(&value, 1, 33_554_432) {
                Some(v) => {
                    self.opts.hash_mb = v as usize;
                    self.tt = Arc::new(TranspositionTable::new(self.opts.hash_mb));
                }
                None => return,
            },
            "clear hash" => {
                self.wait_for_search();
                self.tt.clear();
                if let Some(st) = &mut self.search_state {
                    st.clear();
                }
            }
            "ponder" => match parse_check(&value) {
                Some(v) => self.opts.ponder = v,
                None => return,
            },
            "multipv" => match parse_spin(&value, 1, 128) {
                Some(v) => self.opts.multi_pv = v as usize,
                None => return,
            },
            "move overhead" => match parse_spin(&value, 0, 5000) {
                Some(v) => self.opts.move_overhead = v,
                None => return,
            },
            "nodestime" => match parse_spin(&value, 0, 10000) {
                Some(v) => self.opts.nodestime = v,
                None => return,
            },
            "uci_showwdl" => match parse_check(&value) {
                Some(v) => self.opts.uci_show_wdl = v,
                None => return,
            },
            "skill level" => match parse_spin(&value, 0, 20) {
                Some(v) => self.opts.skill_level = v,
                None => return,
            },
            "mate threat depth" => match parse_spin(&value, 0, 10) {
                Some(v) => self.opts.mate_threat_depth = v,
                None => return,
            },
            "repetition rule" => {
                let valid = [
                    "AsianRule",
                    "ChineseRule",
                    "SkyRule",
                    "ComputerRule",
                    "YitianRule",
                    "AllowChase",
                    "NoJudgement",
                ];
                if valid.contains(&value.as_str()) {
                    self.opts.repetition_rule = value;
                }
            }
            "draw rule" => {
                let valid = [
                    "None",
                    "DrawAsBlackWin",
                    "DrawAsRedWin",
                    "DrawRepAsBlackWin",
                    "DrawRepAsRedWin",
                ];
                if valid.contains(&value.as_str()) {
                    self.opts.draw_rule = value;
                }
            }
            "sixty move rule" => match parse_check(&value) {
                Some(v) => self.opts.sixty_move_rule = v,
                None => return,
            },
            "rule60maxply" => match parse_spin(&value, 1, 150) {
                Some(v) => self.opts.rule60_max_ply = v,
                None => return,
            },
            "uci_limitstrength" => match parse_check(&value) {
                Some(v) => self.opts.uci_limit_strength = v,
                None => return,
            },
            "uci_elo" => match parse_spin(&value, 1280, 3133) {
                Some(v) => self.opts.uci_elo = v,
                None => return,
            },
            "scoretype" => match ScoreType::from_str(&value) {
                Some(_) => self.opts.score_type = value,
                None => return,
            },
            "lu_output" => match parse_check(&value) {
                Some(v) => self.opts.lu_output = v,
                None => return,
            },
            _ => {
                println!("No such option: {}", name);
            }
        }
        self.sync_rule_settings();
    }

    // ------------------------------------------------------------------
    // Bench
    // ------------------------------------------------------------------

    fn cmd_bench(&mut self, args: &[&str]) {
        const BENCH_POSITIONS: [&str; 12] = [
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
            "r1ba1a3/4kn3/2n1b4/pNp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2BAKAB2 w - - 0 1",
            "1cbak4/9/n2a5/2p1p3p/5cp2/2n2N3/6PCP/3AB4/2C6/3A1K1N1 w - - 0 1",
            "5a3/3k5/3aR4/9/5r3/5n3/9/3A1A3/5K3/2BC2B2 w - - 0 1",
            "2bak4/9/3a5/p2Np3p/3n1P3/3pc3P/P4r1c1/B2CC2R1/4A4/3AK1B2 b - - 0 1",
            "1r1akabr1/1c7/2n1b1n2/p1p1p3p/6p2/PN3R3/1cP1P1P1P/2C1C1N2/1R7/2BAKAB2 b - - 0 1",
            "2b1ka2r/3na2c1/4b3n/8R/8C/4C1P2/P1P1P3P/4B1N2/1r2A4/2BAK4 w - - 0 1",
            "2bckab2/4a4/5n3/CR3N2p/5r3/P3P1B2/9/2n1B4/4A4/3AK1C2 w - - 0 1",
            "CRN1k1b2/3ca4/4ba3/9/2nr5/9/9/4B4/4A4/4KA3 w - - 0 1",
            "R1N1k1b2/9/3aba3/9/2nr5/2B6/9/4B4/4A4/4KA3 w - - 0 1",
            "C1nNk4/9/9/9/9/9/n1pp5/B3C4/9/3A1K3 w - - 0 1",
            "4ka3/4a4/9/9/4N4/p8/9/4C3c/7n1/2BK5 w - - 0 1",
        ];

        let mut tt_size: usize = self.opts.hash_mb;
        let mut threads: usize = self.opts.threads;
        let mut limit: i64 = 13;
        let mut fen_file: Option<String> = None;
        let mut limit_type = "depth".to_string();
        let mut pos = 0usize;
        let next_num = |pos: &mut usize| -> Option<i64> {
            if *pos < args.len() {
                if let Ok(v) = args[*pos].parse::<i64>() {
                    *pos += 1;
                    return Some(v);
                }
            }
            None
        };
        if let Some(v) = next_num(&mut pos) {
            tt_size = v.max(1) as usize;
        }
        if let Some(v) = next_num(&mut pos) {
            threads = v.max(1) as usize;
        }
        if let Some(v) = next_num(&mut pos) {
            limit = v;
        }
        if pos < args.len() {
            let a = args[pos];
            if matches!(a, "depth" | "nodes" | "movetime") {
                limit_type = a.to_string();
            } else {
                fen_file = Some(a.to_string());
                if pos + 1 < args.len() && matches!(args[pos + 1], "depth" | "nodes" | "movetime") {
                    limit_type = args[pos + 1].to_string();
                }
            }
        }

        // Apply bench-local options, restoring afterwards.
        let saved_tt = Arc::clone(&self.tt);
        let saved_opts = self.opts.clone();
        self.wait_for_search();
        self.opts.hash_mb = tt_size;
        self.opts.threads = threads;
        self.tt = Arc::new(TranspositionTable::new(tt_size));

        let positions: Vec<String> = if let Some(file) = &fen_file {
            match std::fs::read_to_string(file) {
                Ok(text) => text
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect(),
                Err(e) => {
                    println!("info string ERROR: cannot read benchmark positions: {}", e);
                    Vec::new()
                }
            }
        } else {
            BENCH_POSITIONS.iter().map(|s| s.to_string()).collect()
        };

        let start = Instant::now();
        let mut total_nodes = 0u64;
        let count = positions.len();
        for (idx, fen) in positions.iter().enumerate() {
            eprintln!(
                "\nPosition: {}/{} ({})",
                idx + 1,
                count,
                fen
            );
            let mut new_pos = Position::default();
            if let Err(e) = new_pos.set(fen) {
                eprintln!("info string ERROR: invalid bench position: {}", e);
                continue;
            }
            self.pos = new_pos;
            if !self.has_network() {
                continue;
            }
            let mut limits = Limits::default();
            limits.start = Instant::now();
            match limit_type.as_str() {
                "nodes" => limits.nodes = limit.max(0) as u64,
                "movetime" => limits.movetime = limit,
                _ => limits.depth = limit as i32,
            }
            let opts = self.search_options();
            let state = self
                .search_state
                .take()
                .unwrap_or_else(SearchState::new);
            let task = spawn_search(
                self.tt.clone(),
                self.network.clone().unwrap(),
                self.pos.clone(),
                limits,
                opts,
                state,
            );
            self.search = Some(task);
            self.wait_for_search();
            let nodes = self.last_search_nodes.take().unwrap_or(0);
            total_nodes += nodes;
        }
        let elapsed = start.elapsed().as_millis() as i64 + 1;
        eprintln!(
            "\n===========================\nTotal time (ms) : {}\nNodes searched  : {}\nNodes/second    : {}",
            elapsed,
            total_nodes,
            1000 * total_nodes as i64 / elapsed
        );

        // Restore options and TT.
        self.opts = saved_opts;
        self.tt = saved_tt;
    }
}

fn parse_spin(v: &str, min: i64, max: i64) -> Option<i64> {
    match v.parse::<i64>() {
        Ok(x) if x >= min && x <= max => Some(x),
        _ => None,
    }
}

fn parse_check(v: &str) -> Option<bool> {
    match v {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn parse_uci_move(pos: &Position, s: &str) -> Option<Move> {
    let lower = s.to_ascii_lowercase();
    let m = move_from_str(&lower)?;
    let legal = movegen::generate_legal(pos);
    legal.iter().copied().find(|&lm| lm == m)
}

impl UciEngine {
    pub fn run_uci(&mut self) {
        println!("id name Pikafish-Rust 0.1.0");
        println!("id author Pikafish-Rust contributors");
        self.print_options();
        println!("uciok");
    }

    pub fn handle_command(&mut self, line: &str) -> bool {
        self.current_cmd = line.to_string();
        self.poll_search();
        self.log_line(line);
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            return true;
        }
        let token = tokens[0];
        let args = &tokens[1..];
        match token {
            "quit" => {
                self.stop_search();
                return false;
            }
            "stop" => {
                self.stop_search();
            }
            "ponderhit" => {
                if let Some(task) = &self.search {
                    task.ponderhit.store(true, Ordering::Relaxed);
                }
            }
            "uci" => self.run_uci(),
            "setoption" => self.cmd_setoption(args),
            "go" => self.cmd_go(args),
            "position" => self.cmd_position(args),
            "ucinewgame" => {
                self.wait_for_search();
                self.tt.clear();
                self.tt.new_search();
                if let Some(st) = &mut self.search_state {
                    st.clear();
                }
            }
            "isready" => {
                if !self.has_network() {
                    if let Some(err) = &self.net_error {
                        println!("info string ERROR: {}", err);
                    }
                }
                println!("readyok");
            }
            "flip" => {
                if let Err(e) = self.pos.flip() {
                    println!("info string ERROR: flip failed: {}", e);
                }
            }
            "bench" | "speedtest" => self.cmd_bench(args),
            "d" => self.cmd_d(),
            "eval" => self.cmd_eval(),
            "compiler" => self.cmd_compiler(),
            "export_net" => self.cmd_export_net(args),
            "help" | "--help" | "license" | "--license" => {
                println!(
                    "\nPikafish-Rust is a pure Rust xiangqi engine compatible with Pikafish NNUE networks."
                );
                println!("It is released as free software licensed under the GNU GPLv3 License.");
                println!("It is normally used with a graphical user interface (GUI) and implements");
                println!("the Universal Chess Interface (UCI) protocol to communicate with a GUI.");
                println!("See the README.md for build and usage instructions.\n");
            }
            _ if !token.starts_with('#') => {
                println!(
                    "Unknown command: '{}'. Type help for more information.",
                    line
                );
            }
            _ => {}
        }
        true
    }
}


/// Runs the UCI main loop on standard input/output.
pub fn main_loop() {
    let mut engine = UciEngine::new();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                // EOF: let any ongoing finite search finish, then quit.
                engine.wait_for_search();
                break;
            }
            Ok(_) => {}
            Err(_) => break,
        }
        let cmd = line.trim_end_matches(['\r', '\n']);
        let cont = engine.handle_command(cmd);
        if !cont {
            break;
        }
    }
    engine.wait_for_search();
}

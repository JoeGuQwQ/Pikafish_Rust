//! Alpha-beta search with iterative deepening, aspiration windows, PVS,
//! quiescence, transposition table, correction history and Lazy SMP workers.
//!
//! The structure of the search (pruning, reductions, history heuristics) follows
//! the reference Stockfish/Pikafish search closely, adapted to safe Rust.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::eval::nnue::{legacy::AccState, Network};
use crate::eval::scale_evaluation;
use crate::movegen::{self, GenType, MoveList};
use crate::position::Position;
use crate::tt::{TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_NONE, BOUND_UPPER};
use crate::types::*;

const MAX_PLY_USIZE: usize = MAX_PLY as usize + 2;
/// Development profiling hooks (disabled in release builds).
const PROFILING: bool = false;

const PAWN_HISTORY_BASE: usize = 1024;
const LOW_PLY_HISTORY: usize = 5;
const CORR_SIZE: usize = 16384;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_D: i32 = 1024;

#[derive(Clone, Debug)]
pub struct Limits {
    pub time: [i64; 2],
    pub inc: [i64; 2],
    pub movestogo: i64,
    pub depth: i32,
    pub nodes: u64,
    pub movetime: i64,
    pub mate: i32,
    pub perft: i32,
    pub infinite: bool,
    pub ponder: bool,
    pub searchmoves: Vec<Move>,
    pub start: Instant,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            time: [0, 0],
            inc: [0, 0],
            movestogo: 0,
            depth: 0,
            nodes: 0,
            movetime: 0,
            mate: 0,
            perft: 0,
            infinite: false,
            ponder: false,
            searchmoves: Vec::new(),
            start: Instant::now(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScoreType {
    Elo,
    PawnValueNormalized,
    Raw,
}

impl ScoreType {
    pub fn from_str(s: &str) -> Option<ScoreType> {
        match s {
            "Elo" => Some(ScoreType::Elo),
            "PawnValueNormalized" => Some(ScoreType::PawnValueNormalized),
            "Raw" => Some(ScoreType::Raw),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ScoreType::Elo => "Elo",
            ScoreType::PawnValueNormalized => "PawnValueNormalized",
            ScoreType::Raw => "Raw",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub multi_pv: usize,
    pub move_overhead: i64,
    pub nodestime: i64,
    pub ponder: bool,
    pub show_wdl: bool,
    pub threads: usize,
    pub hash_mb: usize,
    pub skill: i32,
    pub mate_threat_depth: i32,
    pub score_type: ScoreType,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            multi_pv: 1,
            move_overhead: 10,
            nodestime: 0,
            ponder: false,
            show_wdl: true,
            threads: 1,
            hash_mb: 16,
            skill: 20,
            mate_threat_depth: 10,
            score_type: ScoreType::Elo,
        }
    }
}

#[derive(Clone)]
pub struct RootMove {
    pub mv: Move,
    pub score: Value,
    pub prev_score: Value,
    pub avg_score: Value,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: i32,
    pub sel_depth: i32,
    pub multi_pv: usize,
    pub score: Value,
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: usize,
    pub time_ms: u64,
    pub pv: Vec<Move>,
    pub bound: Option<&'static str>,
}

/// Update a bounded statistics entry: `entry += bonus - entry * |bonus| / D`.
#[inline]
fn stats_update(entry: &mut i16, bonus: i32, d: i32) {
    let b = bonus.clamp(-d, d);
    let v = *entry as i32;
    let mut nv = v + b - v * b.abs() / d;
    if nv > d {
        nv = d;
    }
    if nv < -d {
        nv = -d;
    }
    *entry = nv as i16;
}

#[inline]
fn value_draw(nodes: u64) -> Value {
    VALUE_DRAW - 1 + (nodes & 0x2) as Value
}

#[inline]
fn lmr_divisor(depth: i32) -> i32 {
    let d = depth.min(16);
    3000 + 7 * (d - 8) * (d - 8)
}

fn reductions_table() -> &'static [[i32; 64]; 64] {
    static TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let v = 0.77 + 0.30 * (d as f64).ln() * (m as f64).ln();
                t[d][m] = (v * 1000.0) as i32;
            }
        }
        t
    })
}

struct HistoryTables {
    /// Butterfly history [color][from*90+to]
    main: Vec<i16>,
    /// Low ply history [ply<5][from*90+to]
    low_ply: Vec<i16>,
    /// Capture history [piece][to][captured type]
    capture: Vec<i16>,
    /// Pawn history [pawn_key & mask][piece][to]
    pawn: Vec<i16>,
    /// Continuation history: 2 slots x [prev_piece][prev_to][pc][to]
    cont: Vec<i16>,
    /// Correction history tables, each indexed by a position key and side to move.
    pawn_corr: Vec<[i16; 2]>,
    minor_corr: Vec<[i16; 2]>,
    nonpawn_white_corr: Vec<[i16; 2]>,
    nonpawn_black_corr: Vec<[i16; 2]>,
    ttm: i16,
}

impl HistoryTables {
    fn new() -> HistoryTables {
        HistoryTables {
            main: vec![0i16; 2 * SQUARE_NB * SQUARE_NB],
            low_ply: vec![0i16; LOW_PLY_HISTORY * SQUARE_NB * SQUARE_NB],
            capture: vec![0i16; PIECE_NB * SQUARE_NB * 8],
            pawn: vec![0i16; PAWN_HISTORY_BASE * PIECE_NB * SQUARE_NB],
            cont: vec![0i16; 2 * PIECE_NB * SQUARE_NB * PIECE_NB * SQUARE_NB],
            pawn_corr: vec![[0i16; 2]; CORR_SIZE],
            minor_corr: vec![[0i16; 2]; CORR_SIZE],
            nonpawn_white_corr: vec![[0i16; 2]; CORR_SIZE],
            nonpawn_black_corr: vec![[0i16; 2]; CORR_SIZE],
            ttm: 0,
        }
    }
}

/// Per-thread search state.
pub struct Searcher<'a> {
    pub tt: &'a TranspositionTable,
    pub net: &'a Network,
    pub limits: Limits,
    pub opts: SearchOptions,
    pub stop: &'a AtomicBool,
    pub ponderhit: &'a AtomicBool,
    pub is_main: bool,
    pub thread_id: usize,
    pub nodes: u64,
    /// Per-thread published node counters (shared across all search threads).
    pub shared_nodes: &'a [AtomicU64],
    pub sel_depth: i32,
    pub stopped: bool,
    pub optimism: [i32; 2],
    pub killers: Vec<[Move; 2]>,
    pub counter: Vec<Move>,
    pub pv_table: Vec<[Move; MAX_PLY_USIZE]>,
    pub pv_len: Vec<usize>,
    pub root_moves: Vec<RootMove>,
    pub acc_stack: Vec<AccState>,
    pub dirties_stack: Vec<Dirties>,
    pub acc_valid: Vec<u8>,
    pub acc_max_ply: usize,
    pub acc_cache: crate::eval::nnue::legacy::AccCache,
    pub follow_pv: Vec<bool>,
    pub last_pv: Vec<Move>,
    pub prof: bool,
    pub prof_time: [u64; 12],
    pub prof_count: [u64; 12],
    pub optimum: i64,
    pub maximum: i64,
    pub use_nodes_time: bool,
    pub completed_depth: i32,
    pub best_move: Move,
    pub best_ponder: Move,
    pub best_value: Value,
    pub ext_count: Vec<i32>,
    pub root_depth: i32,
    pub node_limit: u64,
    // Search stack data
    pub static_eval: Vec<Value>,
    pub move_stack: Vec<Move>,
    pub piece_stack: Vec<u8>,
    pub stat_score: Vec<i32>,
    hist: HistoryTables,
    pub multi_pv_active: usize,
    pub root_delta: i32,
}

impl<'a> Searcher<'a> {
    pub fn new(
        tt: &'a TranspositionTable,
        net: &'a Network,
        limits: Limits,
        opts: SearchOptions,
        stop: &'a AtomicBool,
        ponderhit: &'a AtomicBool,
        is_main: bool,
        thread_id: usize,
        shared_nodes: &'a [AtomicU64],
    ) -> Searcher<'a> {
        let acc_stack = vec![net.new_acc_state(); MAX_PLY_USIZE];
        Searcher {
            tt,
            net,
            limits,
            opts,
            stop,
            ponderhit,
            is_main,
            thread_id,
            nodes: 0,
            shared_nodes,
            sel_depth: 0,
            stopped: false,
            optimism: [0, 0],
            killers: vec![[Move::NONE; 2]; MAX_PLY_USIZE],
            counter: vec![Move::NONE; SQUARE_NB * SQUARE_NB],
            pv_table: vec![[Move::NONE; MAX_PLY_USIZE]; MAX_PLY_USIZE],
            pv_len: vec![0usize; MAX_PLY_USIZE],
            root_moves: Vec::new(),
            acc_stack,
            dirties_stack: vec![Dirties::default(); MAX_PLY_USIZE],
            acc_valid: vec![0u8; MAX_PLY_USIZE],
            acc_max_ply: 0,
            acc_cache: net.new_acc_cache(),
            follow_pv: vec![false; MAX_PLY_USIZE],
            last_pv: Vec::new(),
            prof: PROFILING,
            prof_time: [0; 12],
            prof_count: [0; 12],
            optimum: 0,
            maximum: 0,
            use_nodes_time: false,
            completed_depth: 0,
            best_move: Move::NONE,
            best_ponder: Move::NONE,
            best_value: -VALUE_INFINITE,
            ext_count: vec![0i32; MAX_PLY_USIZE],
            root_depth: 0,
            node_limit: 0,
            static_eval: vec![VALUE_NONE; MAX_PLY_USIZE],
            move_stack: vec![Move::NONE; MAX_PLY_USIZE],
            piece_stack: vec![NO_PIECE; MAX_PLY_USIZE],
            stat_score: vec![0i32; MAX_PLY_USIZE],
            hist: HistoryTables::new(),
            multi_pv_active: 1,
            root_delta: 1,
        }
    }

    // ---------------------------------------------------------------------
    // Time management (ported from the reference TimeManagement)
    // ---------------------------------------------------------------------

    fn init_time(&mut self, pos: &Position) {
        let limits = &mut self.limits;
        let us = pos.side_to_move.index();
        let npmsec = self.opts.nodestime;
        self.use_nodes_time = npmsec != 0;

        if self.use_nodes_time {
            limits.movetime *= npmsec;
            limits.time[0] *= npmsec;
            limits.time[1] *= npmsec;
            limits.inc[0] *= npmsec;
            limits.inc[1] *= npmsec;
        }

        if limits.movetime > 0 {
            self.optimum = limits.movetime;
            self.maximum = limits.movetime;
            return;
        }
        if limits.time[us] == 0 {
            self.optimum = i64::MAX / 4;
            self.maximum = i64::MAX / 4;
            return;
        }

        let move_overhead = self.opts.move_overhead * if self.use_nodes_time { npmsec } else { 1 };
        let scale_factor = if self.use_nodes_time { npmsec } else { 1 };
        let scaled_time = (limits.time[us] / scale_factor).max(1);
        let ply = pos.game_ply();
        let mut mtg = if limits.movestogo != 0 {
            limits.movestogo.min(50)
        } else {
            50
        };
        if scaled_time < 1000 && limits.movestogo == 0 {
            mtg = ((scaled_time as f64) * 0.05) as i64;
            if mtg < 1 {
                mtg = 1;
            }
        }
        let time_left =
            (limits.time[us] + limits.inc[us] * (mtg - 1) - move_overhead * (2 + mtg)).max(1);
        let (mut opt_scale, max_scale) = if limits.movestogo == 0 {
            let log_t = (scaled_time as f64 / 1000.0).log10();
            let opt_const = (0.0034013 + 0.00020657 * log_t).min(0.004536);
            let max_const = (3.7803 + 2.8003 * log_t).max(2.5470);
            let original_time_adjust = (0.3356 * (time_left as f64).log10() - 0.4903).max(0.0);
            let opt = (0.017244 + (ply as f64 + 2.71111).powf(0.43433) * opt_const)
                .min(0.20577 * limits.time[us] as f64 / time_left as f64)
                * original_time_adjust;
            let max = (max_const + ply as f64 / 13.184).min(7.002);
            (opt, max)
        } else {
            let opt = (0.88 + ply as f64 / 116.4) / mtg as f64;
            let opt = opt.min(0.88 * limits.time[us] as f64 / time_left as f64);
            let max = 1.3 + 0.11 * mtg as f64;
            (opt, max)
        };

        if !self.use_nodes_time && limits.movestogo != 1 {
            let time_advantage = (limits.time[us] - limits.time[1 - us]) as f64
                / (1.0 + (limits.time[us] + limits.time[1 - us]) as f64);
            opt_scale *= 1.0 + 0.9 * time_advantage.min(0.0);
        }

        self.optimum = (opt_scale * time_left as f64).max(1.0) as i64;
        let max_time =
            (0.8237 * limits.time[us] as f64 - move_overhead as f64).min(max_scale * self.optimum as f64);
        self.maximum = (max_time.max(self.optimum as f64)).max(1.0) as i64;

        if self.opts.ponder {
            self.optimum += self.optimum / 4;
        }
    }

    #[inline]
    fn elapsed_raw(&self) -> i64 {
        if self.use_nodes_time {
            self.nodes as i64
        } else {
            self.limits.start.elapsed().as_millis() as i64
        }
    }

    #[inline]
    fn publish_nodes(&self) {
        if self.thread_id < self.shared_nodes.len() {
            self.shared_nodes[self.thread_id].store(self.nodes, Ordering::Relaxed);
        }
    }

    #[inline]
    fn total_nodes(&self) -> u64 {
        let mut total = 0u64;
        for c in self.shared_nodes.iter() {
            total += c.load(Ordering::Relaxed);
        }
        total
    }

    #[inline]
    fn check_time(&mut self) {
        self.publish_nodes();
        if self.stopped {
            return;
        }
        if self.stop.load(Ordering::Relaxed) {
            self.stopped = true;
            return;
        }
        if !self.is_main {
            return;
        }
        if self.node_limit > 0 && self.nodes >= self.node_limit {
            self.stopped = true;
            return;
        }
        if self.limits.ponder && !self.ponderhit.load(Ordering::Relaxed) {
            return;
        }
        if self.maximum > 0 && self.maximum < i64::MAX / 8 && self.elapsed_raw() >= self.maximum {
            self.stopped = true;
        }
    }

    // ---------------------------------------------------------------------
    // Evaluation and correction history
    // ---------------------------------------------------------------------

    #[inline]
    fn evaluate_raw(&self, pos: &Position, ply: usize) -> Value {
        self.net.evaluate_state(&self.acc_stack[ply], pos)
    }

    #[inline]
    fn evaluate(&mut self, pos: &Position, ply: usize) -> Value {
        self.ensure_acc(pos, ply);
        if PROFILING {
            let t = Instant::now();
            let raw = self.evaluate_raw(pos, ply);
            let v = scale_evaluation(raw, self.optimism[pos.side_to_move.index()], pos);
            self.prof_time[0] += t.elapsed().as_nanos() as u64;
            self.prof_count[0] += 1;
            v
        } else {
            let raw = self.evaluate_raw(pos, ply);
            scale_evaluation(raw, self.optimism[pos.side_to_move.index()], pos)
        }
    }

    #[inline]
    fn do_move_record(
        &mut self,
        pos: &mut Position,
        m: Move,
        gives_check: bool,
        ply_usize: usize,
    ) {
        if PROFILING {
            let t = Instant::now();
            {
                let dirties = &mut self.dirties_stack[ply_usize];
                pos.do_move_with_check(m, gives_check, dirties);
            }
            self.prof_time[2] += t.elapsed().as_nanos() as u64;
            self.prof_count[2] += 1;
        } else {
            let dirties = &mut self.dirties_stack[ply_usize];
            pos.do_move_with_check(m, gives_check, dirties);
        }
        self.tt.prefetch(pos.key());
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn tt_store_record(
        &mut self,
        key: Key,
        mv: Move,
        value: Value,
        eval: Value,
        depth: i32,
        bound: u8,
        ply: i32,
        is_pv: bool,
    ) {
        if PROFILING {
            let t = Instant::now();
            self.tt.store(key, mv, value, eval, depth, bound, ply, is_pv);
            self.prof_time[5] += t.elapsed().as_nanos() as u64;
            self.prof_count[5] += 1;
        } else {
            self.tt.store(key, mv, value, eval, depth, bound, ply, is_pv);
        }
    }

    #[inline]
    fn rule_judge_record(&mut self, pos: &mut Position, result: &mut Value, ply: i32) -> bool {
        if PROFILING {
            let t = Instant::now();
            let r = pos.rule_judge(result, ply);
            self.prof_time[3] += t.elapsed().as_nanos() as u64;
            self.prof_count[3] += 1;
            r
        } else {
            pos.rule_judge(result, ply)
        }
    }

    #[inline]
    fn tt_probe_record(&mut self, key: Key, ply: i32, rule60: i32) -> Option<crate::tt::TTProbe> {
        if PROFILING {
            let t = Instant::now();
            let r = self.tt.probe(key, ply, rule60);
            self.prof_time[4] += t.elapsed().as_nanos() as u64;
            self.prof_count[4] += 1;
            r
        } else {
            self.tt.probe(key, ply, rule60)
        }
    }

    #[inline]
    fn see_ge_record(&mut self, pos: &Position, m: Move, threshold: i32) -> bool {
        if PROFILING {
            let t = Instant::now();
            let r = pos.see_ge(m, threshold);
            self.prof_time[6] += t.elapsed().as_nanos() as u64;
            self.prof_count[6] += 1;
            r
        } else {
            pos.see_ge(m, threshold)
        }
    }

    /// Lazily derives the accumulator state for `ply` from the nearest valid
    /// ancestor, per perspective, applying the recorded dirty records along the
    /// path. Perspectives whose feature bucket/mirror changed along the chain are
    /// refreshed using the Finny cache.
    fn ensure_acc(&mut self, pos: &Position, ply: usize) {
        if self.acc_valid[ply] == 3 {
            return;
        }
        for c in 0..2 {
            let bit = 1u8 << c;
            if self.acc_valid[ply] & bit != 0 {
                continue;
            }
            let mut a = ply;
            while a > 0 && (self.acc_valid[a - 1] & bit) == 0 {
                a -= 1;
            }
            let mut need_full = a == 0;
            if !need_full {
                for t in (a - 1)..ply {
                    if self.dirties_stack[t].dirty_piece.requires_refresh[c] {
                        need_full = true;
                        break;
                    }
                }
            }
            if need_full {
                if PROFILING {
                    let t = Instant::now();
                    let net = self.net;
                    net.refresh_perspective_cached(
                        &mut self.acc_stack[ply],
                        pos,
                        c,
                        &mut self.acc_cache,
                    );
                    self.prof_time[10] += t.elapsed().as_nanos() as u64;
                    self.prof_count[10] += 1;
                } else {
                    let net = self.net;
                    net.refresh_perspective_cached(
                        &mut self.acc_stack[ply],
                        pos,
                        c,
                        &mut self.acc_cache,
                    );
                }
                self.acc_valid[ply] |= bit;
            } else {
                let t = if PROFILING { Some(Instant::now()) } else { None };
                for p in a..=ply {
                    let (left, right) = self.acc_stack.split_at_mut(p);
                    let parent = &left[p - 1];
                    let child = &mut right[0];
                    let dirty = &self.dirties_stack[p - 1];
                    self.net
                        .derive_perspective_into(parent, dirty, pos, c, child);
                    self.acc_valid[p] |= bit;
                }
                if let Some(t) = t {
                    self.prof_time[1] += t.elapsed().as_nanos() as u64;
                    self.prof_count[1] += (ply - a + 1) as u64;
                }
            }
        }
        if ply > self.acc_max_ply {
            self.acc_max_ply = ply;
        }
    }

    #[inline]
    fn invalidate_after_move(&mut self, ply_usize: usize) {
        if self.acc_max_ply > ply_usize {
            for k in (ply_usize + 1)..=self.acc_max_ply {
                self.acc_valid[k] = 0;
            }
            self.acc_max_ply = ply_usize;
        }
        self.acc_valid[ply_usize + 1] = 0;
    }

    #[inline]
    fn correction_value(&self, pos: &Position, ply: usize) -> i32 {
        let us = pos.side_to_move.index();
        let pcv = self.hist.pawn_corr[(pos.pawn_key() as usize) & CORR_MASK][us] as i32;
        let micv = self.hist.minor_corr[(pos.minor_piece_key() as usize) & CORR_MASK][us] as i32;
        let wnpcv =
            self.hist.nonpawn_white_corr[(pos.non_pawn_key(Color::White) as usize) & CORR_MASK][us]
                as i32;
        let bnpcv =
            self.hist.nonpawn_black_corr[(pos.non_pawn_key(Color::Black) as usize) & CORR_MASK][us]
                as i32;
        let m = if ply > 0 { self.move_stack[ply - 1] } else { Move::NONE };
        let cntcv = if m.is_ok() { 0 } else { 90287 };
        4136 * pcv + 3448 * micv + 7512 * (wnpcv + bnpcv) + cntcv
    }

    #[inline]
    fn to_corrected_static_eval(v: Value, cv: i32) -> Value {
        (v + cv / 131072).clamp(VALUE_MATED_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1)
    }

    fn update_correction_history(&mut self, pos: &Position, ply: usize, bonus: i32) {
        let _ = ply;
        let us = pos.side_to_move.index();
        let pawn_idx = (pos.pawn_key() as usize) & CORR_MASK;
        let minor_idx = (pos.minor_piece_key() as usize) & CORR_MASK;
        let w_idx = (pos.non_pawn_key(Color::White) as usize) & CORR_MASK;
        let b_idx = (pos.non_pawn_key(Color::Black) as usize) & CORR_MASK;

        let minor_bonus = bonus * 146 / 128;
        let nonpawn_bonus = bonus * 125 / 128;

        stats_update(&mut self.hist.pawn_corr[pawn_idx][us], bonus, CORR_D);
        stats_update(&mut self.hist.minor_corr[minor_idx][us], minor_bonus, CORR_D);
        stats_update(&mut self.hist.nonpawn_white_corr[w_idx][us], nonpawn_bonus, CORR_D);
        stats_update(&mut self.hist.nonpawn_black_corr[b_idx][us], nonpawn_bonus, CORR_D);
    }
}

// -------------------------------------------------------------------------
// History helpers and move ordering
// -------------------------------------------------------------------------

#[inline]
fn mt_index(m: Move) -> usize {
    m.from_sq() * SQUARE_NB + m.to_sq()
}

const HIST_MAIN_D: i32 = 7183;
const HIST_CONT_D: i32 = 30000;
const HIST_CAPTURE_D: i32 = 10692;
const HIST_PAWN_D: i32 = 8192;

impl<'a> Searcher<'a> {
    #[inline]
    fn get_static(&self, ply: i32) -> Value {
        if ply < 0 {
            VALUE_NONE
        } else {
            self.static_eval[ply as usize]
        }
    }

    #[inline]
    fn pawn_hist_idx(&self, pos: &Position, pc: u8, to: usize) -> usize {
        let base = (pos.pawn_key() as usize) & (PAWN_HISTORY_BASE - 1);
        (base * PIECE_NB + pc as usize) * SQUARE_NB + to
    }

    #[inline]
    fn cont_hist_idx(slot: usize, prev_pc: u8, prev_to: usize, pc: u8, to: usize) -> usize {
        let per_slot = PIECE_NB * SQUARE_NB * PIECE_NB * SQUARE_NB;
        slot * per_slot
            + ((prev_pc as usize * SQUARE_NB + prev_to) * PIECE_NB + pc as usize) * SQUARE_NB
            + to
    }

    #[inline]
    fn capture_hist_idx(pc: u8, to: usize, captured_type: u8) -> usize {
        ((pc as usize * SQUARE_NB + to) * 8) + captured_type as usize
    }

    fn quiet_history_score(&self, pos: &Position, m: Move, ply: usize) -> i32 {
        let us = pos.side_to_move.index();
        let pc = pos.piece_on(m.from_sq());
        let to = m.to_sq();
        let mut h = 2 * self.hist.main[us * SQUARE_NB * SQUARE_NB + mt_index(m)] as i32;
        h += self.hist.pawn[self.pawn_hist_idx(pos, pc, to)] as i32;
        if ply >= 1 {
            let pm = self.move_stack[ply - 1];
            if pm.is_ok() {
                let ppc = self.piece_stack[ply - 1];
                h += self.hist.cont[Self::cont_hist_idx(0, ppc, pm.to_sq(), pc, to)] as i32;
            }
        }
        if ply >= 2 {
            let pm = self.move_stack[ply - 2];
            if pm.is_ok() {
                let ppc = self.piece_stack[ply - 2];
                h += self.hist.cont[Self::cont_hist_idx(1, ppc, pm.to_sq(), pc, to)] as i32;
            }
        }
        if ply < LOW_PLY_HISTORY {
            h += self.hist.low_ply[ply * SQUARE_NB * SQUARE_NB + mt_index(m)] as i32;
        }
        h
    }

    fn quiet_history_raw(&self, pos: &Position, m: Move, ply: usize) -> i32 {
        // Used for pruning: main + continuation (ply-1, ply-2) + pawn history.
        let us = pos.side_to_move.index();
        let pc = pos.piece_on(m.from_sq());
        let to = m.to_sq();
        let mut h = self.hist.main[us * SQUARE_NB * SQUARE_NB + mt_index(m)] as i32;
        if ply >= 1 {
            let pm = self.move_stack[ply - 1];
            if pm.is_ok() {
                let ppc = self.piece_stack[ply - 1];
                h += self.hist.cont[Self::cont_hist_idx(0, ppc, pm.to_sq(), pc, to)] as i32;
            }
        }
        if ply >= 2 {
            let pm = self.move_stack[ply - 2];
            if pm.is_ok() {
                let ppc = self.piece_stack[ply - 2];
                h += self.hist.cont[Self::cont_hist_idx(1, ppc, pm.to_sq(), pc, to)] as i32;
            }
        }
        h += self.hist.pawn[self.pawn_hist_idx(pos, pc, to)] as i32 / 2;
        h
    }

    fn update_continuation_histories(
        &mut self,
        pos: &Position,
        ply: usize,
        pc: u8,
        to: usize,
        bonus: i32,
    ) {
        let weights = [538i32, 319];
        for (idx, &weight) in weights.iter().enumerate() {
            let offset = idx + 1;
            if ply < offset {
                continue;
            }
            let pm = self.move_stack[ply - offset];
            if pm.is_ok() {
                let ppc = self.piece_stack[ply - offset];
                let i = Self::cont_hist_idx(idx, ppc, pm.to_sq(), pc, to);
                stats_update(&mut self.hist.cont[i], bonus * weight / 65536 + 0, HIST_CONT_D);
            }
        }
        let _ = pos;
    }

    fn update_quiet_histories(&mut self, pos: &Position, ply: usize, m: Move, bonus: i32) {
        let us = pos.side_to_move.index();
        let idx = us * SQUARE_NB * SQUARE_NB + mt_index(m);
        stats_update(&mut self.hist.main[idx], bonus, HIST_MAIN_D);
        if ply < LOW_PLY_HISTORY {
            let i = ply * SQUARE_NB * SQUARE_NB + mt_index(m);
            stats_update(&mut self.hist.low_ply[i], bonus * 700 / 1024, HIST_MAIN_D);
        }
        let pc = pos.piece_on(m.from_sq());
        let to = m.to_sq();
        let pidx = self.pawn_hist_idx(pos, pc, to);
        let mult = if bonus > -7 { 913 } else { 561 };
        stats_update(&mut self.hist.pawn[pidx], bonus * mult / 1024, HIST_PAWN_D);
        self.update_continuation_histories(pos, ply, pc, to, bonus * 964 / 1024);
    }

    #[allow(clippy::too_many_arguments)]
    fn update_all_stats(
        &mut self,
        pos: &Position,
        ply: usize,
        best_move: Move,
        prev_sq: usize,
        quiets: &[Move],
        captures: &[Move],
        depth: i32,
        tt_move: Move,
        is_pv: bool,
    ) {
        let moved_piece = pos.piece_on(best_move.from_sq());
        let mut bonus = (161 * depth - 87).min(1608)
            + 331 * i32::from(best_move == tt_move)
            + if ply > 0 { self.stat_score[ply - 1] / 32 } else { 0 };
        let malus = (859 * depth - 149).min(2041);
        if !is_pv {
            bonus += bonus * (quiets.len() + captures.len()) as i32 / 256;
        }
        if !pos.capture(best_move) {
            self.update_quiet_histories(pos, ply, best_move, bonus * 893 / 1024);
            let mut actual_malus = malus * 1108 / 1024;
            for &m in quiets {
                actual_malus = actual_malus * 955 / 1024;
                self.update_quiet_histories(pos, ply, m, -actual_malus);
            }
        } else {
            let cap_type = type_of(pos.piece_on(best_move.to_sq()));
            let idx = Self::capture_hist_idx(moved_piece, best_move.to_sq(), cap_type);
            stats_update(&mut self.hist.capture[idx], bonus * 1469 / 1024, HIST_CAPTURE_D);
        }
        let _ = prev_sq;
        for &m in captures {
            let mp = pos.piece_on(m.from_sq());
            let cap_type = type_of(pos.piece_on(m.to_sq()));
            let idx = Self::capture_hist_idx(mp, m.to_sq(), cap_type);
            stats_update(&mut self.hist.capture[idx], -malus * 1467 / 1024, HIST_CAPTURE_D);
        }
    }

    /// Lazily scores moves and returns the next best one. `cat` is filled with
    /// whether the returned move is a capture.
    fn pick_next(
        &self,
        pos: &mut Position,
        moves: &mut MoveList,
        scores: &mut [i32; MAX_MOVES],
        cats: &mut [u8; MAX_MOVES],
        idx: usize,
        tt_move: Move,
        ply: usize,
        prev_move: Move,
        skip_quiets: bool,
    ) -> Move {
        let counter_idx = if prev_move.is_ok() {
            prev_move.from_sq() * SQUARE_NB + prev_move.to_sq()
        } else {
            usize::MAX
        };
        let mut best = usize::MAX;
        let mut best_score = i32::MIN;
        for j in idx..moves.len() {
            if scores[j] == i32::MIN {
                let m = moves.moves[j];
                let (sc, cat) = if m == tt_move {
                    (2_000_000_000, 0u8)
                } else {
                    let from = m.from_sq();
                    let to = m.to_sq();
                    let pc = pos.piece_on(from);
                    let captured = pos.piece_on(to);
                    if captured != NO_PIECE {
                        let cap_type = type_of(captured);
                        let chist = self.hist.capture[Self::capture_hist_idx(pc, to, cap_type)]
                            as i32;
                        let mtvalue = chist + 7 * PIECE_VALUE[captured as usize];
                        (1_000_000_000 + mtvalue * 16, 1u8)
                    } else {
                        let mut h = self.quiet_history_score(pos, m, ply);
                        if m == self.killers[ply][0] {
                            h += 150_000;
                        } else if m == self.killers[ply][1] {
                            h += 100_000;
                        }
                        if counter_idx != usize::MAX && self.counter[counter_idx] == m {
                            h += 120_000;
                        }
                        (h, 3u8)
                    }
                };
                scores[j] = sc;
                cats[j] = cat;
            }
            if skip_quiets && cats[j] == 3 {
                continue;
            }
            if scores[j] > best_score {
                best_score = scores[j];
                best = j;
            }
        }
        if best == usize::MAX {
            return Move::NONE;
        }
        if best != idx {
            moves.moves.swap(idx, best);
            scores.swap(idx, best);
            cats.swap(idx, best);
        }
        moves.moves[idx]
    }

    // ---------------------------------------------------------------------
    // Quiescence search
    // ---------------------------------------------------------------------

    fn qsearch(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        mut beta: Value,
        ply: i32,
        is_pv: bool,
    ) -> Value {
        let ply_usize = ply as usize;
        self.pv_len[ply_usize] = 0;
        self.nodes += 1;
        if (self.nodes & 1023) == 0 {
            self.check_time();
        }
        if self.stopped {
            return 0;
        }
        if self.node_limit > 0 && self.nodes >= self.node_limit {
            self.stopped = true;
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return if pos.checkers() == 0 {
                self.evaluate(pos, ply_usize)
            } else {
                value_draw(self.nodes)
            };
        }
        if is_pv && self.sel_depth < ply {
            self.sel_depth = ply;
        }

        let in_check = pos.checkers() != 0;
        let mut rule_result = VALUE_NONE;
        if self.rule_judge_record(pos, &mut rule_result, ply) {
            return if rule_result == VALUE_DRAW {
                value_draw(self.nodes)
            } else {
                rule_result
            };
        }
        if rule_result != VALUE_NONE {
            if rule_result > VALUE_DRAW {
                alpha = alpha.max(VALUE_DRAW);
            } else {
                beta = beta.min(VALUE_DRAW);
            }
            if alpha >= beta {
                return alpha;
            }
        }

        let key = pos.key();
        let rule60 = pos.rule60_count();
        let tt_probe = self.tt_probe_record(key, ply, rule60);
        let tt_hit = tt_probe.is_some();
        let mut tt_move = tt_probe.map(|p| p.mv).unwrap_or(Move::NONE);
        if !tt_move.is_ok()
            || tt_move.from_sq() >= SQUARE_NB
            || tt_move.to_sq() >= SQUARE_NB
        {
            tt_move = Move::NONE;
        }
        let pv_hit = tt_hit && tt_probe.map_or(false, |p| p.is_pv);
        if !is_pv {
            if let Some(p) = tt_probe {
                if p.depth >= DEPTH_QS
                    && is_valid(p.value)
                    && (p.bound & if p.value >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0
                {
                    return p.value;
                }
            }
        }

        let mut best_value;
        let mut unadjusted = VALUE_NONE;
        let mut futility_base = -VALUE_INFINITE;
        if in_check {
            best_value = -VALUE_INFINITE;
            self.static_eval[ply_usize] = self.get_static(ply - 2);
        } else {
            let cv = self.correction_value(pos, ply_usize);
            if let Some(p) = tt_probe {
                unadjusted = p.eval;
                if !is_valid(unadjusted) {
                    unadjusted = self.evaluate(pos, ply_usize);
                }
                self.static_eval[ply_usize] = Self::to_corrected_static_eval(unadjusted, cv);
                best_value = self.static_eval[ply_usize];
                if is_valid(p.value)
                    && !is_decisive(p.value)
                    && (p.bound & if p.value > best_value { BOUND_LOWER } else { BOUND_UPPER }) != 0
                {
                    best_value = p.value;
                }
            } else {
                unadjusted = self.evaluate(pos, ply_usize);
                self.static_eval[ply_usize] = Self::to_corrected_static_eval(unadjusted, cv);
                best_value = self.static_eval[ply_usize];
            }
            if best_value >= beta {
                if !is_decisive(best_value) {
                    best_value = (464 * best_value + 560 * beta) / 1024;
                }
                if !tt_hit {
                    self.tt_store_record(
                        key,
                        Move::NONE,
                        VALUE_NONE,
                        unadjusted,
                        DEPTH_UNSEARCHED,
                        BOUND_LOWER,
                        ply,
                        false,
                    );
                }
                return best_value;
            }
            if best_value > alpha {
                alpha = best_value;
            }
            futility_base = self.static_eval[ply_usize] + 219;
        }

        let mut moves = MoveList::new();
        if PROFILING {
            let t = Instant::now();
            if in_check {
                movegen::generate_pseudo(pos, GenType::All, &mut moves);
            } else {
                movegen::generate_pseudo(pos, GenType::Captures, &mut moves);
            }
            self.prof_time[7] += t.elapsed().as_nanos() as u64;
            self.prof_count[7] += 1;
        } else if in_check {
            movegen::generate_pseudo(pos, GenType::All, &mut moves);
        } else {
            movegen::generate_pseudo(pos, GenType::Captures, &mut moves);
        }

        let prev_move = if ply > 0 {
            self.move_stack[ply_usize - 1]
        } else {
            Move::NONE
        };
        let prev_sq = if prev_move.is_ok() {
            prev_move.to_sq()
        } else {
            SQ_NONE
        };
        let mut scores = [i32::MIN; MAX_MOVES];
        let mut cats = [0u8; MAX_MOVES];
        let mut best_move = Move::NONE;
        let mut move_count = 0usize;
        let mut quiet_legal_exists = false;

        let mut idx = 0usize;
        loop {
            let m = self.pick_next(
                pos, &mut moves, &mut scores, &mut cats, idx, tt_move, ply_usize, prev_move,
                false,
            );
            if m.is_none() {
                break;
            }
            idx += 1;
            let legal_ok = if PROFILING {
                let t = Instant::now();
                let r = pos.legal_pseudo(m);
                self.prof_time[8] += t.elapsed().as_nanos() as u64;
                self.prof_count[8] += 1;
                r
            } else {
                pos.legal_pseudo(m)
            };
            if !legal_ok {
                continue;
            }
            let capture = pos.capture(m);
            let gives_check = pos.gives_check(m);
            if !capture && !in_check {
                quiet_legal_exists = true;
            }
            move_count += 1;

            if !is_loss(best_value) {
                if !gives_check && m.to_sq() != prev_sq && !is_loss(futility_base) {
                    if move_count > 2 {
                        continue;
                    }
                    let futility_value =
                        futility_base + PIECE_VALUE[pos.piece_on(m.to_sq()) as usize];
                    if futility_value <= alpha {
                        best_value = best_value.max(futility_value);
                        continue;
                    }
                    if !self.see_ge_record(pos, m, alpha - futility_base) {
                        best_value = best_value.max(alpha.min(futility_base));
                        continue;
                    }
                }
                if !capture {
                    continue;
                }
                if !self.see_ge_record(pos, m, -106) {
                    continue;
                }
            }

            self.do_move_record(pos, m, gives_check, ply_usize);
            self.move_stack[ply_usize] = m;
            self.piece_stack[ply_usize] = pos.piece_on(m.to_sq());
            self.invalidate_after_move(ply_usize);
            let score = -self.qsearch(pos, -beta, -alpha, ply + 1, is_pv);
            if PROFILING {
                let t = Instant::now();
                pos.undo_move(m);
                self.prof_time[11] += t.elapsed().as_nanos() as u64;
                self.prof_count[11] += 1;
            } else {
                pos.undo_move(m);
            }
            if self.stopped {
                return 0;
            }
            if score > best_value {
                best_value = score;
                if score > alpha {
                    best_move = m;
                    if is_pv {
                        let mut pv = vec![m];
                        let n = self.pv_len[(ply + 1) as usize];
                        for i in 0..n {
                            pv.push(self.pv_table[(ply + 1) as usize][i]);
                        }
                        let n = pv.len().min(MAX_PLY_USIZE);
                        for i in 0..n {
                            self.pv_table[ply_usize][i] = pv[i];
                        }
                        self.pv_len[ply_usize] = n;
                    }
                    if score < beta {
                        alpha = score;
                    } else {
                        break;
                    }
                }
            }
        }
        let _ = quiet_legal_exists;

        if move_count == 0
            && (in_check || !movegen::has_legal_move(pos))
        {
            return mated_in(ply);
        }

        if !is_decisive(best_value) && best_value > beta {
            best_value = (477 * best_value + 547 * beta) / 1024;
        }

        self.tt_store_record(
            key,
            best_move,
            best_value,
            unadjusted,
            DEPTH_QS,
            if best_value >= beta {
                BOUND_LOWER
            } else {
                BOUND_UPPER
            },
            ply,
            pv_hit,
        );
        self.pv_table[ply_usize][0] = best_move;
        self.pv_len[ply_usize] = if is_pv && best_move.is_ok() {
            let n = self.pv_len[ply_usize].max(1);
            n
        } else {
            0
        };
        best_value
    }

}

// -------------------------------------------------------------------------
// Main alpha-beta search
// -------------------------------------------------------------------------

impl<'a> Searcher<'a> {
    #[allow(clippy::too_many_arguments)]
    fn search(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        mut beta: Value,
        mut depth: i32,
        ply: i32,
        is_pv: bool,
        cut_node: bool,
    ) -> Value {
        let ply_usize = ply as usize;
        self.pv_len[ply_usize] = 0;
        if self.stopped {
            return 0;
        }

        let in_check = pos.checkers() != 0;
        if ply > 0 {
            let prev_ext = self.ext_count[(ply - 1) as usize];
            let ext = if in_check && prev_ext < 8 { 1 } else { 0 };
            depth += ext;
            self.ext_count[ply_usize] = prev_ext + ext;
        }

        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply, is_pv);
        }
        depth = depth.min(MAX_PLY - 1);

        self.nodes += 1;
        if (self.nodes & 1023) == 0 {
            self.check_time();
        }
        if self.stopped {
            return 0;
        }
        if self.node_limit > 0 && self.nodes >= self.node_limit {
            self.stopped = true;
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return if in_check {
                value_draw(self.nodes)
            } else {
                self.evaluate(pos, ply_usize)
            };
        }
        if is_pv && self.sel_depth < ply {
            self.sel_depth = ply;
        }

        // Rule adjudication before any transposition table cutoff.
        let mut rule_result = VALUE_NONE;
        if self.rule_judge_record(pos, &mut rule_result, ply) {
            return if rule_result == VALUE_DRAW {
                value_draw(self.nodes)
            } else {
                rule_result
            };
        }
        if rule_result != VALUE_NONE {
            if rule_result > VALUE_DRAW {
                alpha = alpha.max(VALUE_DRAW - 1);
            } else {
                beta = beta.min(VALUE_DRAW + 1);
            }
            if alpha >= beta {
                return alpha;
            }
        }

        // Mate distance pruning.
        alpha = alpha.max(mated_in(ply));
        beta = beta.min(mate_in(ply + 1));
        if alpha >= beta {
            return alpha;
        }

        let us = pos.side_to_move;
        let prev_move = if ply > 0 {
            self.move_stack[ply_usize - 1]
        } else {
            Move::NONE
        };
        let prev_sq = if prev_move.is_ok() {
            prev_move.to_sq()
        } else {
            SQ_NONE
        };
        self.stat_score[ply_usize] = 0;

        let cv = self.correction_value(pos, ply_usize);

        // Transposition table lookup.
        let key = pos.key();
        let rule60 = pos.rule60_count();
        let tt_probe = self.tt_probe_record(key, ply, rule60);
        let tt_hit = tt_probe.is_some();
        let mut tt_move = tt_probe.map(|p| p.mv).unwrap_or(Move::NONE);
        if !tt_move.is_ok() || tt_move.from_sq() >= SQUARE_NB || tt_move.to_sq() >= SQUARE_NB {
            tt_move = Move::NONE;
        }
        let tt_capture = tt_move.is_ok() && pos.capture(tt_move);
        let tt_pv = is_pv || tt_probe.map_or(false, |p| p.is_pv);
        let tt_value = tt_probe.map_or(VALUE_NONE, |p| p.value);
        let tt_bound = tt_probe.map_or(0u8, |p| p.bound);
        let tt_depth = tt_probe.map_or(DEPTH_NONE, |p| p.depth);
        let tt_eval_stored = tt_probe.map_or(VALUE_NONE, |p| p.eval);

        // Static evaluation.
        let unadjusted;
        let eval;
        if in_check {
            self.static_eval[ply_usize] = self.get_static(ply - 2);
            unadjusted = VALUE_NONE;
            eval = self.static_eval[ply_usize];
        } else if tt_hit {
            let mut u = tt_eval_stored;
            if !is_valid(u) {
                u = self.evaluate(pos, ply_usize);
            }
            unadjusted = u;
            self.static_eval[ply_usize] = Self::to_corrected_static_eval(u, cv);
            eval = if is_valid(tt_value)
                && (tt_bound & if tt_value > self.static_eval[ply_usize] { BOUND_LOWER } else { BOUND_UPPER })
                    != 0
            {
                tt_value
            } else {
                self.static_eval[ply_usize]
            };
        } else {
            let u = self.evaluate(pos, ply_usize);
            unadjusted = u;
            self.static_eval[ply_usize] = Self::to_corrected_static_eval(u, cv);
            eval = self.static_eval[ply_usize];
            self.tt_store_record(
                key,
                Move::NONE,
                VALUE_NONE,
                unadjusted,
                DEPTH_UNSEARCHED,
                BOUND_NONE,
                ply,
                tt_pv,
            );
        }

        let improving = self.static_eval[ply_usize] > self.get_static(ply - 2);
        let opponent_worsening = self.static_eval[ply_usize] > -self.get_static(ply - 1);
        let all_node = !is_pv && !cut_node;

        // Early TT cutoff at non-PV nodes.
        if !is_pv && tt_hit && is_valid(tt_value) && tt_depth > depth - i32::from(tt_value <= beta)
        {
            if (tt_bound & if tt_value >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0
                && (cut_node == (tt_value >= beta) || depth > 5)
            {
                if tt_move.is_ok() && tt_value >= beta && !tt_capture {
                    self.update_quiet_histories(pos, ply_usize, tt_move, 127 * depth);
                }
                if rule60 < 116 {
                    return tt_value;
                }
            }
        }

        if in_check {
            return self.search_moves(
                pos, alpha, beta, depth, ply, is_pv, cut_node, tt_move, tt_capture, tt_pv,
                tt_value, tt_depth, key, unadjusted, eval, improving, cv, prev_sq,
            );
        }

        // Razoring.
        if all_node && eval < alpha - 511 * depth {
            return self.qsearch(pos, alpha, beta, ply, false);
        }

        // Futility pruning: child node.
        if !tt_pv
            && depth < 15
            && eval >= beta
            && (!tt_move.is_ok() || tt_capture)
            && !is_loss(beta)
            && !is_win(eval)
        {
            let mut futility_mult = (41 + depth * 4).min(127);
            futility_mult -= 33 * i32::from(!tt_hit);
            let futility_margin = futility_mult * depth
                - (2500 * i32::from(improving) + 333 * i32::from(opponent_worsening))
                    * futility_mult
                    / 1024
                + cv.abs() / 133448;
            if eval - futility_margin >= beta {
                return (718 * beta + 306 * eval) / 1024;
            }
        }

        // Null move pruning.
        let mut improving = improving;
        if !is_pv
            && depth >= 2
            && eval >= beta
            && pos.major_material(us) != 0
            && beta >= -2000
            && self.nodes > 0
        {
            let r = (3 + depth / 3 + ((eval - beta) / 282).max(0)).min(depth - 1);
            if r >= 1 {
                self.ensure_acc(pos, ply_usize);
                pos.do_null_move();
                self.move_stack[ply_usize] = Move::NULL;
                self.piece_stack[ply_usize] = NO_PIECE;
                self.invalidate_after_move(ply_usize);
                self.acc_stack[ply_usize + 1] = self.acc_stack[ply_usize].clone();
                self.acc_valid[ply_usize + 1] = 3;
                let null_value =
                    -self.search(pos, -beta, -beta + 1, depth - r, ply + 1, false, !cut_node);
                pos.undo_null_move();
                if self.stopped {
                    return 0;
                }
                if null_value >= beta && !is_win(null_value) {
                    return null_value;
                }
            }
        }
        improving |= self.static_eval[ply_usize] >= beta;

        // Internal iterative reductions.
        if !is_pv && !all_node && depth >= 6 && !tt_move.is_ok() {
            depth -= 1;
        }

        // ProbCut.
        let prob_cut_beta = beta + 252 - 66 * i32::from(improving);
        if depth >= 3
            && !is_decisive(beta)
            && !(is_valid(tt_value) && tt_value < prob_cut_beta)
            && pos.major_material(us) != 0
            && !is_loss(beta)
        {
            let prob_cut_depth = depth - if improving { 5 } else { 3 };
            let prob_alpha = prob_cut_beta - self.static_eval[ply_usize];
            let mut moves = MoveList::new();
            movegen::generate_pseudo(pos, GenType::Captures, &mut moves);
            for &m in moves.as_slice() {
                if !pos.legal_pseudo(m) {
                    continue;
                }
                let capture = pos.capture(m);
                let see_ok = capture && self.see_ge_record(pos, m, prob_alpha);
                if !see_ok {
                    continue;
                }
                let gives_check = pos.gives_check(m);
                self.do_move_record(pos, m, gives_check, ply_usize);
                self.move_stack[ply_usize] = m;
                self.piece_stack[ply_usize] = pos.piece_on(m.to_sq());
                self.invalidate_after_move(ply_usize);
                let mut value = -self.qsearch(pos, -prob_cut_beta, -prob_cut_beta + 1, ply + 1, false);
                if value >= prob_cut_beta && prob_cut_depth > 0 {
                    value = -self.search(
                        pos,
                        -prob_cut_beta,
                        -prob_cut_beta + 1,
                        prob_cut_depth,
                        ply + 1,
                        false,
                        !cut_node,
                    );
                }
                pos.undo_move(m);
                if self.stopped {
                    return 0;
                }
                if value >= prob_cut_beta {
                    let store_value = value - (prob_cut_beta - beta);
                    self.tt_store_record(
                        key,
                        m,
                        store_value,
                        unadjusted,
                        prob_cut_depth + 1,
                        BOUND_LOWER,
                        ply,
                        tt_pv,
                    );
                    if !is_decisive(store_value) {
                        return store_value;
                    }
                }
            }
        }

        self.search_moves(
            pos, alpha, beta, depth, ply, is_pv, cut_node, tt_move, tt_capture, tt_pv, tt_value,
            tt_depth, key, unadjusted, eval, improving, cv, prev_sq,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn search_moves(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        beta: Value,
        depth: i32,
        ply: i32,
        is_pv: bool,
        cut_node: bool,
        tt_move: Move,
        tt_capture: bool,
        tt_pv: bool,
        tt_value: Value,
        tt_depth: i32,
        key: Key,
        unadjusted: Value,
        eval: Value,
        improving: bool,
        cv: i32,
        prev_sq: usize,
    ) -> Value {
        let ply_usize = ply as usize;
        let in_check = pos.checkers() != 0;
        let us = pos.side_to_move;
        let all_node = !is_pv && !cut_node;
        let follow_pv = if ply > 0 {
            self.follow_pv[ply_usize - 1]
                && self.last_pv.get(ply_usize - 1) == Some(&self.move_stack[ply_usize - 1])
        } else {
            true
        };
        self.follow_pv[ply_usize] = follow_pv;

        let mut moves = MoveList::new();
        if PROFILING {
            let t = Instant::now();
            movegen::generate_pseudo(pos, GenType::All, &mut moves);
            self.prof_time[7] += t.elapsed().as_nanos() as u64;
            self.prof_count[7] += 1;
        } else {
            movegen::generate_pseudo(pos, GenType::All, &mut moves);
        }

        let mut scores = [i32::MIN; MAX_MOVES];
        let mut cats = [0u8; MAX_MOVES];
        let mut best_value = -VALUE_INFINITE;
        let mut best_move = Move::NONE;
        let mut move_count = 0usize;
        let mut quiets_searched = [Move::NONE; 32];
        let mut quiets_len = 0usize;
        let mut captures_searched = [Move::NONE; 32];
        let mut captures_len = 0usize;
        let mut skip_quiets = false;
        let orig_alpha = alpha;
        let prev_move = if ply > 0 {
            self.move_stack[ply_usize - 1]
        } else {
            Move::NONE
        };

        let mut idx = 0usize;
        loop {
            let m = self.pick_next(
                pos, &mut moves, &mut scores, &mut cats, idx, tt_move, ply_usize, prev_move,
                skip_quiets,
            );
            if m.is_none() {
                break;
            }
            idx += 1;
            let legal_ok = if PROFILING {
                let t = Instant::now();
                let r = pos.legal_pseudo(m);
                self.prof_time[8] += t.elapsed().as_nanos() as u64;
                self.prof_count[8] += 1;
                r
            } else {
                pos.legal_pseudo(m)
            };
            if !legal_ok {
                continue;
            }
            move_count += 1;
            let capture = pos.capture(m);
            let moved_piece = pos.piece_on(m.from_sq());
            let gives_check = if PROFILING {
                let t = Instant::now();
                let r = pos.gives_check(m);
                self.prof_time[9] += t.elapsed().as_nanos() as u64;
                self.prof_count[9] += 1;
                r
            } else {
                pos.gives_check(m)
            };
            let new_depth = depth - 1;

            // LMR reduction (in reduction units ~1/1000 ply).
            let mut r = reductions_table()[depth.min(63) as usize][move_count.min(63) as usize];
            if tt_pv {
                r += 923;
            }

            // Shallow depth pruning.
            if !in_check && pos.major_material(us) != 0 && !is_loss(best_value) {
                if move_count >= ((3 + depth * depth) / (2 - i32::from(improving))).max(0) as usize {
                    skip_quiets = true;
                }
                let mut lmr_depth = new_depth - r / 1005;
                if capture || gives_check {
                    let captured_piece = pos.piece_on(m.to_sq());
                    let chist = self.hist.capture[Self::capture_hist_idx(
                        moved_piece,
                        m.to_sq(),
                        type_of(captured_piece),
                    )] as i32;
                    if !gives_check && lmr_depth < 19 {
                        let futility_value = self.static_eval[ply_usize]
                            + 322
                            + 331 * lmr_depth
                            + PIECE_VALUE[captured_piece as usize]
                            + 229 * chist / 1024;
                        if futility_value <= alpha {
                            continue;
                        }
                    }
                    let margin = 258 * depth + chist * 34 / 1024;
                    if !self.see_ge_record(pos, m, -margin) {
                        continue;
                    }
                } else if !(is_pv && follow_pv) {
                    let history = self.quiet_history_raw(pos, m, ply_usize);
                    if history < -3020 * depth {
                        continue;
                    }
                    lmr_depth += history / lmr_divisor(depth);
                    let futility_value = self.static_eval[ply_usize]
                        + 132 * lmr_depth
                        + 107 * i32::from(self.static_eval[ply_usize] > alpha)
                        + 313;
                    if !in_check && lmr_depth < 10 && futility_value <= alpha {
                        if best_value <= futility_value
                            && !is_decisive(best_value)
                            && !is_win(futility_value)
                        {
                            best_value = futility_value;
                        }
                        continue;
                    }
                    lmr_depth = lmr_depth.max(0);
                    if !self.see_ge_record(pos, m, -35 * lmr_depth * lmr_depth) {
                        continue;
                    }
                }
            }

            // Make the move.
            self.do_move_record(pos, m, gives_check, ply_usize);
            self.move_stack[ply_usize] = m;
            self.piece_stack[ply_usize] = pos.piece_on(m.to_sq());
            self.invalidate_after_move(ply_usize);

            // Adjust reduction for late move reductions.
            if tt_pv {
                r -= 2357
                    + i32::from(is_pv) * 959
                    + i32::from(tt_value > alpha) * 1114
                    + i32::from(tt_depth >= depth) * 1136;
            }
            r += 858;
            r -= move_count as i32 * 64;
            r -= cv.abs() / 30382;
            if cut_node {
                r += 3226 + i32::from(!tt_move.is_ok()) * 1036;
            }
            if tt_capture {
                r += 1553;
            }
            if m == tt_move {
                r -= 2711;
            }
            if capture {
                self.stat_score[ply_usize] = 962
                    * PIECE_VALUE[pos.captured_piece() as usize]
                    / 128
                    + self.hist.capture[Self::capture_hist_idx(
                        moved_piece,
                        m.to_sq(),
                        type_of(pos.captured_piece()),
                    )] as i32;
            } else {
                self.stat_score[ply_usize] = 2044 * self.hist.main
                    [us.index() * SQUARE_NB * SQUARE_NB + mt_index(m)] as i32
                    / 1024;
            }
            r -= self.stat_score[ply_usize] * 956 / 8192;
            if !capture && !is_decisive(alpha) {
                r += 3 * (alpha - eval).clamp(-65, 92);
            }
            if all_node {
                r += r * 254 / (256 * depth + 255);
            }

            let mut score;
            if move_count == 1 {
                score = -self.search(pos, -beta, -alpha, new_depth, ply + 1, is_pv, false);
            } else if depth >= 2 {
                let d_raw = new_depth - r / 1024;
                let d = d_raw.max(1).min(new_depth + 2);
                score = -self.search(pos, -alpha - 1, -alpha, d, ply + 1, false, true);
                if score > alpha && d < new_depth {
                    let deeper = score > best_value + 59;
                    let shallower = score < best_value + 9;
                    let mut nd = new_depth + i32::from(deeper) - i32::from(shallower);
                    if nd < d {
                        nd = d;
                    }
                    score = -self.search(pos, -alpha - 1, -alpha, nd, ply + 1, false, !cut_node);
                    if score > alpha && score < beta && is_pv {
                        score = -self.search(pos, -beta, -alpha, new_depth, ply + 1, true, false);
                    }
                } else if score > alpha && is_pv && score < beta {
                    score = -self.search(pos, -beta, -alpha, new_depth, ply + 1, true, false);
                }
            } else {
                score = -self.search(pos, -alpha - 1, -alpha, new_depth, ply + 1, false, !cut_node);
                if score > alpha && is_pv && score < beta {
                    score = -self.search(pos, -beta, -alpha, new_depth, ply + 1, true, false);
                }
            }
            pos.undo_move(m);
            if self.stopped {
                return 0;
            }

            if score > best_value {
                best_value = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    if is_pv {
                        self.pv_table[ply_usize][0] = m;
                        let n = self.pv_len[(ply + 1) as usize].min(MAX_PLY_USIZE - 2);
                        for i in 0..n {
                            self.pv_table[ply_usize][1 + i] =
                                self.pv_table[(ply + 1) as usize][i];
                        }
                        self.pv_len[ply_usize] = 1 + n;
                    }
                    if score >= beta {
                        if !capture && !gives_check {
                            let k = &mut self.killers[ply_usize];
                            if k[0] != m {
                                k[1] = k[0];
                                k[0] = m;
                            }
                            if prev_move.is_ok() {
                                let ci = prev_move.from_sq() * SQUARE_NB + prev_move.to_sq();
                                self.counter[ci] = m;
                            }
                        }
                        break;
                    }
                }
            }
            if m != best_move && move_count <= 32 {
                if capture {
                    if captures_len < 32 {
                        captures_searched[captures_len] = m;
                        captures_len += 1;
                    }
                } else if quiets_len < 32 {
                    quiets_searched[quiets_len] = m;
                    quiets_len += 1;
                }
            }
        }

        // Mate / stalemate.
        if move_count == 0 {
            best_value = mated_in(ply);
        } else if best_value >= beta && !is_decisive(best_value) && !is_decisive(alpha) {
            best_value = (best_value * depth + beta) / (depth + 1);
        }

        if best_move.is_ok() {
            self.update_all_stats(
                pos,
                ply_usize,
                best_move,
                prev_sq,
                &quiets_searched[..quiets_len],
                &captures_searched[..captures_len],
                depth,
                tt_move,
                is_pv,
            );
            if !is_pv {
                stats_update(
                    &mut self.hist.ttm,
                    if best_move == tt_move { 799 } else { -863 },
                    8192,
                );
            }
        }

        if is_pv && best_move.is_none() {
            self.pv_len[ply_usize] = 0;
        }

        let bound = if best_value >= beta {
            BOUND_LOWER
        } else if is_pv && best_move.is_ok() {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        let store_depth = if move_count != 0 {
            depth
        } else {
            (depth + 6).min(MAX_PLY - 1)
        };
        self.tt_store_record(
            key,
            best_move,
            best_value,
            unadjusted,
            store_depth,
            bound,
            ply,
            tt_pv || (best_value <= orig_alpha && tt_pv),
        );

        // Correction history update.
        if !in_check
            && !(best_move.is_ok() && pos.capture(best_move))
            && ((best_value > self.static_eval[ply_usize]) == best_move.is_ok())
        {
            let bonus = ((best_value - self.static_eval[ply_usize])
                * depth
                * if best_move.is_ok() { 12 } else { 17 }
                / 128)
                .clamp(-CORR_D / 4, CORR_D / 4);
            self.update_correction_history(pos, ply_usize, 1091 * bonus / 1024);
        }

        best_value
    }
}


// -------------------------------------------------------------------------
// Root search and iterative deepening
// -------------------------------------------------------------------------

impl<'a> Searcher<'a> {
    fn root_search(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        beta: Value,
        depth: i32,
        first_idx: usize,
    ) -> Value {
        let n = self.root_moves.len();
        let mut best_value = -VALUE_INFINITE;
        self.ext_count[0] = 0;
        self.static_eval[0] = VALUE_NONE;
        self.move_stack[0] = Move::NONE;
        self.piece_stack[0] = NO_PIECE;

        for i in first_idx..n {
            if self.stopped {
                break;
            }
            let mv = self.root_moves[i].mv;
            let gives_check = pos.gives_check(mv);
            self.do_move_record(pos, mv, gives_check, 0);
            self.move_stack[0] = mv;
            self.piece_stack[0] = pos.piece_on(mv.to_sq());
            self.follow_pv[0] = true;
            self.invalidate_after_move(0);

            let score;
            if i == first_idx {
                score = -self.search(pos, -beta, -alpha, depth - 1, 1, true, false);
            } else {
                let mut r = 0;
                if depth >= 3 && i - first_idx >= 2 && !gives_check {
                    r = reductions_table()[depth.min(63) as usize][(i - first_idx + 1).min(63) as usize]
                        / 1000;
                    r = r.min(depth - 1);
                }
                let mut sc = -self.search(pos, -alpha - 1, -alpha, depth - 1 - r, 1, false, true);
                if sc > alpha && sc < beta {
                    if r > 0 {
                        sc = -self.search(pos, -alpha - 1, -alpha, depth - 1, 1, false, true);
                    }
                    if sc > alpha && sc < beta {
                        sc = -self.search(pos, -beta, -alpha, depth - 1, 1, true, false);
                    }
                }
                score = sc;
            }
            pos.undo_move(mv);
            if self.stopped {
                break;
            }

            if i == first_idx || score > best_value {
                best_value = score;
            }
            if i == first_idx || score > alpha {
                self.root_moves[i].score = score;
                if score > alpha {
                    alpha = score;
                    let mut pv = vec![mv];
                    let child_len = self.pv_len[1];
                    for j in 0..child_len {
                        pv.push(self.pv_table[1][j]);
                    }
                    if i != first_idx {
                        self.root_moves.swap(first_idx, i);
                    }
                    self.root_moves[first_idx].score = score;
                    self.root_moves[first_idx].pv = pv;
                }
                if score >= beta {
                    break;
                }
            } else {
                self.root_moves[i].score = score;
            }
        }
        best_value
    }

    pub fn init_root_moves(&mut self, pos: &Position) {
        let mut list = MoveList::new();
        movegen::generate(pos, GenType::All, &mut list);
        let filter = &self.limits.searchmoves;
        let mut roots = Vec::new();
        for &m in list.as_slice() {
            if filter.is_empty() || filter.contains(&m) {
                roots.push(RootMove {
                    mv: m,
                    score: -VALUE_INFINITE,
                    prev_score: -VALUE_INFINITE,
                    avg_score: 0,
                    pv: Vec::new(),
                });
            }
        }
        if !self.is_main && roots.len() > 1 {
            let rot = self.thread_id % roots.len();
            roots.rotate_left(rot);
        }
        self.root_moves = roots;
    }

    pub fn iterate(&mut self, pos: &mut Position) -> Option<(Move, Value)> {
        self.init_root_moves(pos);
        if self.root_moves.is_empty() {
            return None;
        }
        self.init_time(pos);
        self.node_limit = self.limits.nodes;
        let root_state = self.net.derive_full_cached(pos, &mut self.acc_cache);
        self.acc_stack[0] = root_state;
        for v in self.acc_valid.iter_mut() {
            *v = 0;
        }
        self.acc_valid[0] = 3;
        self.acc_max_ply = 0;
        self.best_move = self.root_moves[0].mv;
        self.best_value = -VALUE_INFINITE;

        let mut max_depth = if self.limits.depth > 0 {
            self.limits.depth.min(MAX_PLY - 2)
        } else {
            MAX_PLY - 2
        };
        if self.opts.skill < 20 {
            let skill_depth = 1 + (self.opts.skill * 3) / 4;
            max_depth = max_depth.min(skill_depth.max(1));
        }
        let multi_pv = self.opts.multi_pv.min(self.root_moves.len()).max(1);
        self.multi_pv_active = multi_pv;
        let mut prev_score = VALUE_ZERO;

        for depth in 1..=max_depth {
            if self.stopped {
                break;
            }
            if self.is_main {
                self.check_time();
                if self.stopped {
                    break;
                }
            }
            self.sel_depth = 0;
            self.root_depth = depth;

            let prev_root = self.root_moves.clone();
            for i in 0..self.root_moves.len() {
                self.root_moves[i].prev_score = self.root_moves[i].score;
                self.root_moves[i].score = -VALUE_INFINITE;
                self.root_moves[i].pv.clear();
            }

            let mut any_done = false;

            for pv_idx in 0..multi_pv {
                if self.stopped {
                    break;
                }
                self.last_pv.clear();
                if let Some(rm) = prev_root.get(pv_idx) {
                    self.last_pv.extend_from_slice(&rm.pv);
                }
                let use_aspiration = multi_pv == 1 && depth >= 4;
                let delta = 10 + (self.thread_id as i32 % 8);
                let mut alpha = if use_aspiration {
                    (prev_score - delta).max(-VALUE_INFINITE)
                } else {
                    -VALUE_INFINITE
                };
                let mut beta = if use_aspiration {
                    (prev_score + delta).min(VALUE_INFINITE)
                } else {
                    VALUE_INFINITE
                };

                if self.is_main && pv_idx == 0 {
                    let avg = prev_score;
                    let idx = pos.side_to_move.index();
                    self.optimism[idx] = 92 * avg / (avg.abs() + 96);
                    self.optimism[1 - idx] = -self.optimism[idx];
                }

                let mut value;
                let mut delta_w = delta;
                loop {
                    self.root_delta = beta - alpha;
                    value = self.root_search(pos, alpha, beta, depth, pv_idx);
                    if self.stopped {
                        break;
                    }
                    if value <= alpha && alpha > -VALUE_INFINITE {
                        beta = alpha;
                        alpha = (value - delta_w).max(-VALUE_INFINITE);
                        delta_w += 44 * delta_w / 128;
                    } else if value >= beta && beta < VALUE_INFINITE {
                        alpha = beta;
                        beta = (value + delta_w).min(VALUE_INFINITE);
                        delta_w += 44 * delta_w / 128;
                    } else {
                        break;
                    }
                    if delta_w > 16000 {
                        alpha = -VALUE_INFINITE;
                        beta = VALUE_INFINITE;
                    }
                }
                if self.stopped {
                    break;
                }
                any_done = true;
                if pv_idx == 0 {
                    prev_score = self.root_moves[0].score;
                }

                if self.is_main {
                    self.publish_nodes();
                    let best = &self.root_moves[pv_idx];
                    let total = self.total_nodes();
                    let ms = self.limits.start.elapsed().as_millis() as u64;
                    let info = SearchInfo {
                        depth,
                        sel_depth: self.sel_depth,
                        multi_pv: pv_idx + 1,
                        score: best.score,
                        nodes: total,
                        nps: if ms == 0 { total } else { total * 1000 / ms },
                        hashfull: self.tt.hashfull(),
                        time_ms: self.limits.start.elapsed().as_millis() as u64,
                        pv: best.pv.clone(),
                        bound: None,
                    };
                    print_info(&info, self.opts.show_wdl, pos, self.opts.score_type);
                }
            }

            if self.stopped && !any_done {
                self.root_moves = prev_root;
                break;
            }
            if any_done {
                self.completed_depth = depth;
                self.best_move = self.root_moves[0].mv;
                self.best_value = self.root_moves[0].score;
            }

            if depth >= max_depth {
                break;
            }
            if self.limits.mate > 0 && is_win(self.root_moves[0].score) {
                let plies = VALUE_MATE - self.root_moves[0].score;
                if plies <= 2 * self.limits.mate {
                    break;
                }
            }
            if self.is_main {
                self.check_time();
                if self.stopped {
                    break;
                }
                let elapsed = self.elapsed_raw();
                if self.optimum > 0
                    && self.optimum < i64::MAX / 8
                    && elapsed > self.optimum * 60 / 100
                    && depth >= 4
                {
                    self.stopped = true;
                    break;
                }
            } else if self.stop.load(Ordering::Relaxed) {
                self.stopped = true;
                break;
            }
        }
        if self.root_moves.is_empty() {
            return None;
        }
        // Skill-level stochastic move selection (after full-strength search).
        if self.is_main && multi_pv == 1 && self.opts.skill < 20 && self.root_moves.len() > 1 {
            let best_score = self.root_moves[0].score;
            if !is_decisive(best_score) {
                let margin = (20 - self.opts.skill) * 12;
                let mut candidates: Vec<usize> = self
                    .root_moves
                    .iter()
                    .enumerate()
                    .filter(|(_, rm)| rm.score > -VALUE_INFINITE / 2 && rm.score >= best_score - margin)
                    .map(|(i, _)| i)
                    .collect();
                if candidates.len() > 1 {
                    let mut rng: u64 = pos.key() ^ self.nodes.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    let pick = candidates
                        [(rng.wrapping_mul(2685821657736338717) as usize) % candidates.len()];
                    candidates.clear();
                    self.best_move = self.root_moves[pick].mv;
                    self.best_value = self.root_moves[pick].score;
                    self.best_ponder = self.root_moves[pick]
                        .pv
                        .get(1)
                        .copied()
                        .unwrap_or(Move::NONE);
                }
            }
        }
        if PROFILING && self.is_main {
            let names = ["evaluate", "derive", "do_move", "rule", "tt_probe", "store", "see", "movegen", "legal", "gives", "full", "undo"];
            for i in 0..12 {
                if self.prof_count[i] > 0 {
                    println!(
                        "info string PROF {}: {:.1} ms, {} calls, {:.0} ns/call",
                        names[i],
                        self.prof_time[i] as f64 / 1e6,
                        self.prof_count[i],
                        self.prof_time[i] as f64 / self.prof_count[i] as f64
                    );
                }
            }
        }
        if !(self.is_main && multi_pv == 1 && self.opts.skill < 20) {
            self.best_move = self.root_moves[0].mv;
            self.best_value = self.root_moves[0].score;
            self.best_ponder = self.root_moves[0]
                .pv
                .get(1)
                .copied()
                .unwrap_or(Move::NONE);
        }
        Some((self.best_move, self.best_value))
    }

}

// -------------------------------------------------------------------------
// UCI info / score formatting
// -------------------------------------------------------------------------

pub fn format_score(v: Value, pos: &Position, score_type: ScoreType) -> String {
    if is_decent_mate(v) {
        let plies = VALUE_MATE - v;
        let m = plies / 2 + plies % 2;
        format!("mate {}", m)
    } else if is_decent_mate(-v) {
        let plies = VALUE_MATE + v;
        let m = plies / 2;
        format!("mate -{}", m)
    } else {
        let cp = match score_type {
            ScoreType::Elo => to_cp(v, pos),
            ScoreType::PawnValueNormalized => (v * 100) / PAWN_VALUE,
            ScoreType::Raw => v,
        };
        format!("cp {}", cp)
    }
}

#[inline]
fn is_decent_mate(v: Value) -> bool {
    v >= VALUE_MATE_IN_MAX_PLY && v <= VALUE_MATE
}

pub fn win_rate_params(pos: &Position) -> (f64, f64) {
    let material = 10 * pos.count_type(ROOK)
        + 5 * pos.count_type(KNIGHT)
        + 5 * pos.count_type(CANNON)
        + 3 * pos.count_type(BISHOP)
        + 2 * pos.count_type(ADVISOR)
        + pos.count_type(PAWN);
    let m = (material.clamp(17, 110) as f64) / 65.0;
    const AS: [f64; 4] = [220.59891365, -810.35730430, 928.68185198, 79.83955423];
    const BS: [f64; 4] = [61.99287416, -233.72674182, 325.85508322, -68.72720854];
    let a = ((AS[0] * m + AS[1]) * m + AS[2]) * m + AS[3];
    let b = ((BS[0] * m + BS[1]) * m + BS[2]) * m + BS[3];
    (a, b)
}

pub fn to_cp(v: Value, pos: &Position) -> i32 {
    let (a, _) = win_rate_params(pos);
    (100.0 * v as f64 / a).round() as i32
}

pub fn wdl(v: Value, pos: &Position) -> (i32, i32, i32) {
    let (a, b) = win_rate_params(pos);
    let wr = |v: f64| -> i32 { (0.5 + 1000.0 / (1.0 + ((a - v) / b).exp())) as i32 };
    let w = wr(v as f64);
    let l = wr(-(v as f64));
    let d = 1000 - w - l;
    (w, d, l)
}

pub fn print_info(info: &SearchInfo, show_wdl: bool, pos: &Position, score_type: ScoreType) {
    let mut s = format!(
        "info depth {} seldepth {} multipv {} score {}",
        info.depth,
        info.sel_depth,
        info.multi_pv,
        format_score(info.score, pos, score_type)
    );
    if let Some(b) = info.bound {
        s.push(' ');
        s.push_str(b);
    }
    if show_wdl {
        let (w, d, l) = wdl(info.score, pos);
        s.push_str(&format!(" wdl {} {} {}", w, d, l));
    }
    s.push_str(&format!(
        " nodes {} nps {} hashfull {} tbhits 0 time {} pv",
        info.nodes, info.nps, info.hashfull, info.time_ms
    ));
    for m in &info.pv {
        s.push(' ');
        s.push_str(&m.to_string());
    }
    println!("{}", s);
}

#[derive(Clone, Copy, Default, Debug)]
pub struct SearchResult {
    pub best_move: Move,
    pub ponder: Move,
    pub depth: i32,
    pub score: Value,
    pub nodes: u64,
}

/// Spawns the search for a `go` command. Returns a join handle and control flags.
pub struct SearchTask {
    pub join: Option<std::thread::JoinHandle<()>>,
    pub stop: Arc<AtomicBool>,
    pub ponderhit: Arc<AtomicBool>,
    pub result: Arc<std::sync::Mutex<SearchResult>>,
}

pub fn spawn_search(
    tt: Arc<TranspositionTable>,
    net: Arc<Network>,
    root_pos: Position,
    limits: Limits,
    opts: SearchOptions,
) -> SearchTask {
    let stop = Arc::new(AtomicBool::new(false));
    let ponderhit = Arc::new(AtomicBool::new(false));
    let stop_in = stop.clone();
    let ponderhit_in = ponderhit.clone();
    let stop_result = stop.clone();
    let result = Arc::new(std::sync::Mutex::new(SearchResult::default()));
    let result_in = result.clone();

    let join = std::thread::spawn(move || {
        let threads = opts.threads.max(1);
        let mut handles = Vec::new();
        let root_for_helpers = root_pos.clone();
        let shared: Arc<Vec<AtomicU64>> =
            Arc::new((0..threads).map(|_| AtomicU64::new(0)).collect());

        for tid in 1..threads {
            let tt = tt.clone();
            let net = net.clone();
            let stop = stop_in.clone();
            let ponderhit = ponderhit_in.clone();
            let mut pos = root_for_helpers.clone();
            let mut limits = limits.clone();
            let mut opts = opts.clone();
            let shared = shared.clone();
            limits.movetime = 0;
            limits.time = [0, 0];
            limits.inc = [0, 0];
            opts.multi_pv = 1;
            handles.push(std::thread::spawn(move || {
                let mut s = Searcher::new(
                    &tt, &net, limits, opts, &stop, &ponderhit, false, tid, &shared,
                );
                let _ = s.iterate(&mut pos);
            }));
        }

        let mut main = Searcher::new(
            &tt,
            &net,
            limits.clone(),
            opts.clone(),
            &stop_in,
            &ponderhit_in,
            true,
            0,
            &shared,
        );
        let mut pos = root_pos;
        let outcome = main.iterate(&mut pos);
        let best = match outcome {
            Some((m, _)) => m,
            None => Move::NONE,
        };

        stop_result.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
        main.publish_nodes();
        let total_nodes: u64 = shared.iter().map(|c| c.load(Ordering::Relaxed)).sum();
        let ponder = main.best_ponder;
        if let Ok(mut r) = result_in.lock() {
            *r = SearchResult {
                best_move: best,
                ponder,
                depth: main.completed_depth,
                score: main.best_value,
                nodes: total_nodes,
            };
        }
        if best.is_none() {
            println!("bestmove 0000");
        } else if ponder.is_ok() {
            println!("bestmove {} ponder {}", best, ponder);
        } else {
            println!("bestmove {}", best);
        }
    });

    SearchTask {
        join: Some(join),
        stop,
        ponderhit,
        result,
    }
}

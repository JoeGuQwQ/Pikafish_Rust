//! Alpha-beta search with iterative deepening, aspiration windows, PVS,
//! quiescence, transposition table, correction history and Lazy SMP workers.
//!
//! The search structure (pruning, reductions, history heuristics, move
//! ordering) follows the reference Pikafish search closely, adapted to safe Rust.

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::bitboard::square_bb;
use crate::eval::nnue::{k6h4::AccState, Network};
use crate::eval::scale_evaluation;
use crate::movegen::{self, GenType, MoveList};
use crate::movepick::*;
use crate::position::Position;
use crate::tt::{TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_NONE, BOUND_UPPER};
use crate::types::*;

const MAX_PLY_USIZE: usize = MAX_PLY as usize + 10;

const PAWN_HISTORY_BASE: usize = 8192;
const PAWN_HISTORY_MASK: usize = PAWN_HISTORY_BASE - 1;
const LOW_PLY_HISTORY: usize = 5;
const CORR_SIZE: usize = 1 << 17;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_D: i32 = 1024;

const HIST_MAIN_D: i32 = 7183;
const HIST_CONT_D: i32 = 30000;
const HIST_CAPTURE_D: i32 = 10692;
const HIST_PAWN_D: i32 = 8192;
const TTM_D: i32 = 8192;

const SEARCHEDLIST_CAPACITY: usize = 32;
const ALL_PIECES: u8 = 0;

/// Times `$e` into the profiler slot `$slot` (no-op without the `prof` feature).
macro_rules! ptime {
    ($slot:expr, $e:expr) => {{
        let __pt0 = crate::prof::now();
        let __pv = $e;
        crate::prof::add($slot, __pt0);
        __pv
    }};
}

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

impl Limits {
    #[inline]
    pub fn use_time_management(&self) -> bool {
        self.time[0] != 0 || self.time[1] != 0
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
    pub previous_score: Value,
    pub average_score: Value,
    pub mean_squared_score: Value,
    pub uci_score: Value,
    pub previous_score_exact: bool,
    pub inexact_lower: bool,
    pub inexact_upper: bool,
    pub sel_depth: i32,
    pub effort: u64,
    pub pv: Vec<Move>,
    pub previous_pv: Vec<Move>,
}

impl RootMove {
    fn new(m: Move) -> RootMove {
        RootMove {
            mv: m,
            score: -VALUE_INFINITE,
            previous_score: -VALUE_INFINITE,
            average_score: -VALUE_INFINITE,
            mean_squared_score: -VALUE_INFINITE * VALUE_INFINITE,
            uci_score: -VALUE_INFINITE,
            previous_score_exact: false,
            inexact_lower: false,
            inexact_upper: false,
            sel_depth: 0,
            effort: 0,
            pv: vec![m],
            previous_pv: vec![m],
        }
    }
    #[inline]
    fn is_inexact(&self) -> bool {
        self.inexact_lower || self.inexact_upper
    }
    #[inline]
    fn is_exact_loss(&self) -> bool {
        self.score != -VALUE_INFINITE && is_loss(self.score) && !self.is_inexact()
    }
    fn update_pv(
        &mut self,
        value: Value,
        alpha: Value,
        beta: Value,
        sel_depth: i32,
        child_pv: &[Move],
    ) {
        self.score = value;
        self.uci_score = value.clamp(alpha, beta);
        self.inexact_lower = value >= beta;
        self.inexact_upper = value <= alpha;
        self.sel_depth = sel_depth;
        self.pv.clear();
        self.pv.push(self.mv);
        self.pv.extend_from_slice(child_pv);
    }
    fn update_statistics(&mut self, value: Value, nodes_searched: u64) {
        const SCALE: u64 = 32;
        let previous_effort = self.effort.max(1);
        self.effort += nodes_searched;
        let w = ((SCALE * nodes_searched * 2) / (nodes_searched * 2 + 3 * previous_effort))
            .clamp(12, 24);
        let w_mss = w.min(16);
        let v = value as i64;
        let v2 = v * v.abs();
        if self.average_score == -VALUE_INFINITE {
            self.average_score = value;
        } else {
            let s = (v as u64)
                .wrapping_mul(w)
                .wrapping_add((self.average_score as i64 as u64).wrapping_mul(SCALE - w));
            self.average_score = (s / SCALE) as u32 as i32;
        }
        if self.mean_squared_score == -VALUE_INFINITE * VALUE_INFINITE {
            self.mean_squared_score = v2 as i32;
        } else {
            let s = (v2 as u64)
                .wrapping_mul(w_mss)
                .wrapping_add((self.mean_squared_score as i64 as u64).wrapping_mul(SCALE - w_mss));
            self.mean_squared_score = (s / SCALE) as u32 as i32;
        }
    }
    #[inline]
    fn unset_inexact(&mut self) {
        self.inexact_lower = false;
        self.inexact_upper = false;
    }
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
#[inline(always)]
fn stats_update<const D: i32>(entry: &mut i16, bonus: i32) {
    let b = bonus.clamp(-D, D);
    let v = *entry as i32;
    let mut nv = v + b - v * b.abs() / D;
    if nv > D {
        nv = D;
    }
    if nv < -D {
        nv = -D;
    }
    *entry = nv as i16;
}

/// Atomic version used for tables shared between search threads.
#[inline(always)]
fn shared_update<const D: i32>(entry: &AtomicU16, bonus: i32) {
    let b = bonus.clamp(-D, D);
    let v = entry.load(Ordering::Relaxed) as i16 as i32;
    let mut nv = v + b - v * b.abs() / D;
    if nv > D {
        nv = D;
    }
    if nv < -D {
        nv = -D;
    }
    entry.store(nv as i16 as u16, Ordering::Relaxed);
}

#[inline(always)]
fn shared_get(entry: &AtomicU16) -> i32 {
    entry.load(Ordering::Relaxed) as i16 as i32
}

#[inline]
fn value_draw(nodes: u64) -> Value {
    VALUE_DRAW - 1 + (nodes & 0x2) as Value
}

/// Continuation-history contribution to LMR reductions (history / divisor(depth))
/// with the reference's fixed-point reciprocal table.
#[inline]
fn lmr_history(history: i32, depth: i32) -> i32 {
    const SCALE: i64 = 1i64 << 32;
    static MULTIPLIERS: OnceLock<[i32; 17]> = OnceLock::new();
    let table = MULTIPLIERS.get_or_init(|| {
        let mut t = [0i32; 17];
        for d in 0..=16i32 {
            let divisor = 3000 + 7 * (d - 9) * (d - 8);
            t[d as usize] = ((SCALE + divisor as i64 - 1) / divisor as i64) as i32;
        }
        t
    });
    let idx = depth.clamp(0, 16) as usize;
    (history as i64 * table[idx] as i64 / SCALE) as i32
}

#[inline]
fn interpolate(x: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

#[inline]
fn cont_idx(slot: usize, prev_pc: u8, prev_to: usize, pc: u8, to: usize) -> usize {
    (((slot * PIECE_NB + prev_pc as usize) * SQUARE_NB + prev_to) * PIECE_NB + pc as usize)
        * SQUARE_NB
        + to
}

#[inline]
fn cont_corr_idx(prev_pc: u8, prev_to: usize, pc: u8, to: usize) -> usize {
    ((prev_pc as usize * SQUARE_NB + prev_to) * PIECE_NB + pc as usize) * SQUARE_NB + to
}

/// Capture history index: [piece][to][threatened square][captured piece type].
#[inline]
fn capture_idx(pc: u8, to: usize, threat: bool, captured_type: u8) -> usize {
    (((pc as usize * SQUARE_NB + to) * 2 + threat as usize) * PIECE_TYPE_NB)
        + captured_type as usize
}

#[inline]
fn mt_index(m: Move) -> usize {
    m.from_sq() * SQUARE_NB + m.to_sq()
}

const CONT_TABLE_SIZE: usize = 2 * 2 * PIECE_NB * SQUARE_NB * PIECE_NB * SQUARE_NB;
const PAWN_TABLE_SIZE: usize = PAWN_HISTORY_BASE * PIECE_NB * SQUARE_NB;
const CONT_CORR_SIZE: usize = PIECE_NB * SQUARE_NB * PIECE_NB * SQUARE_NB;
const CORR_TABLE_SIZE: usize = CORR_SIZE;

/// Tables shared between all search threads (mirrors the reference
/// `SharedHistories`). Accessed with relaxed atomics.
pub struct SearchShared {
    cont: Vec<AtomicU16>,
    pawn: Vec<AtomicU16>,
    /// Pawn correction history indexed by bool(any rook on board).
    pawn_corr: [Vec<AtomicU16>; 2],
    minor_corr: Vec<AtomicU16>,
    nonpawn_white_corr: Vec<AtomicU16>,
    nonpawn_black_corr: Vec<AtomicU16>,
}

impl SearchShared {
    fn new() -> SearchShared {
        let fill = |n: usize, v: i16| -> Vec<AtomicU16> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(AtomicU16::new(v as u16));
            }
            out
        };
        SearchShared {
            cont: fill(CONT_TABLE_SIZE, -440),
            pawn: fill(PAWN_TABLE_SIZE, -1262),
            pawn_corr: [fill(CORR_TABLE_SIZE, -6), fill(CORR_TABLE_SIZE, -6)],
            minor_corr: fill(CORR_TABLE_SIZE, -6),
            nonpawn_white_corr: fill(CORR_TABLE_SIZE, -6),
            nonpawn_black_corr: fill(CORR_TABLE_SIZE, -6),
        }
    }

    fn clear(&mut self) {
        let set = |v: &mut Vec<AtomicU16>, value: i16| {
            for e in v.iter_mut() {
                e.store(value as u16, Ordering::Relaxed);
            }
        };
        set(&mut self.cont, -440);
        set(&mut self.pawn, -1262);
        for t in self.pawn_corr.iter_mut() {
            set(t, -6);
        }
        set(&mut self.minor_corr, -6);
        set(&mut self.nonpawn_white_corr, -6);
        set(&mut self.nonpawn_black_corr, -6);
    }
}

/// Per-thread histories (mirrors the reference per-worker tables).
pub struct ThreadHistories {
    main: Vec<i16>,
    low_ply: Vec<i16>,
    capture: Vec<i16>,
    cont_corr: Vec<i16>,
    ttm: i16,
}

impl ThreadHistories {
    fn new() -> ThreadHistories {
        ThreadHistories {
            main: vec![-5i16; 2 * SQUARE_NB * SQUARE_NB],
            low_ply: vec![99i16; LOW_PLY_HISTORY * SQUARE_NB * SQUARE_NB],
            capture: vec![-604i16; PIECE_NB * SQUARE_NB * 2 * PIECE_TYPE_NB],
            cont_corr: vec![7i16; CONT_CORR_SIZE],
            ttm: 0,
        }
    }

    fn clear(&mut self) {
        self.main.fill(-5);
        self.low_ply.fill(99);
        self.capture.fill(-604);
        self.cont_corr.fill(7);
        self.ttm = 0;
    }
}

/// Persistent search state owned by the UCI engine and lent to each search.
pub struct SearchState {
    shared: SearchShared,
    threads: Vec<ThreadHistories>,
}

impl SearchState {
    pub fn new() -> Box<SearchState> {
        Box::new(SearchState {
            shared: SearchShared::new(),
            threads: vec![ThreadHistories::new()],
        })
    }

    pub fn ensure_threads(&mut self, n: usize) {
        while self.threads.len() < n {
            self.threads.push(ThreadHistories::new());
        }
    }

    pub fn clear(&mut self) {
        self.shared.clear();
        for t in self.threads.iter_mut() {
            t.clear();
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
    pub shared_nodes: &'a [AtomicU64],
    pub sel_depth: i32,
    pub stopped: bool,
    pub root_moves: Vec<RootMove>,
    pub pv_idx: usize,
    pub pv_last: usize,
    pub last_pv: Vec<Move>,
    pub root_depth: i32,
    pub root_delta: i32,
    pub seek_mate: bool,
    pub nmp_min_ply: i32,
    pub best_move_changes: i32,
    pub stop_on_ponderhit: bool,
    pub increase_depth: bool,
    pub node_limit: u64,
    pub completed_depth: i32,
    pub best_move: Move,
    pub best_ponder: Move,
    pub best_value: Value,
    pub calls_cnt: i32,
    pub use_nodes_time: bool,
    pub optimum: i64,
    pub maximum: i64,
    pub previous_time_reduction: f64,
    pub best_previous_average_score: Value,
    pub iter_value: [Value; 4],

    // Accumulator state
    pub acc_stack: Vec<AccState>,
    pub dirties_stack: Vec<Dirties>,
    pub acc_valid: Vec<u8>,
    pub acc_max_ply: usize,
    pub acc_cache: crate::eval::nnue::k6h4::AccCache,

    // Search stack (indexed by ply)
    pub static_eval: Vec<Value>,
    pub move_stack: Vec<Move>,
    pub piece_stack: Vec<u8>,
    pub cont_slot_stack: Vec<u8>,
    pub stat_score: Vec<i32>,
    pub move_count_stack: Vec<i32>,
    pub in_check_stack: Vec<bool>,
    pub tt_pv_stack: Vec<bool>,
    pub tt_hit_stack: Vec<bool>,
    pub follow_pv_stack: Vec<bool>,
    pub cutoff_cnt: Vec<i32>,
    pub reduction_stack: Vec<i32>,
    pub prior_nmp_fail_high: Vec<i32>,
    pub excluded_move: Vec<Move>,
    pub eval_record: Vec<Value>,
    pub capture_idx_stack: Vec<usize>,

    // PV tables
    pub pv_table: Vec<[Move; MAX_PLY_USIZE]>,
    pub pv_len: Vec<usize>,

    shared: &'a SearchShared,
    hist: &'a mut ThreadHistories,
}

impl<'a> Searcher<'a> {
    #[allow(clippy::too_many_arguments)]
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
        shared: &'a SearchShared,
        hist: &'a mut ThreadHistories,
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
            root_moves: Vec::new(),
            pv_idx: 0,
            pv_last: 0,
            last_pv: Vec::new(),
            root_depth: 0,
            root_delta: 1,
            seek_mate: false,
            nmp_min_ply: 0,
            best_move_changes: 0,
            stop_on_ponderhit: false,
            increase_depth: true,
            node_limit: 0,
            completed_depth: 0,
            best_move: Move::NONE,
            best_ponder: Move::NONE,
            best_value: -VALUE_INFINITE,
            calls_cnt: 0,
            use_nodes_time: false,
            optimum: 0,
            maximum: 0,
            previous_time_reduction: 1.0,
            best_previous_average_score: 0,
            iter_value: [0; 4],
            acc_stack,
            dirties_stack: vec![Dirties::default(); MAX_PLY_USIZE],
            acc_valid: vec![0u8; MAX_PLY_USIZE],
            acc_max_ply: 0,
            acc_cache: net.new_acc_cache(),
            static_eval: vec![VALUE_NONE; MAX_PLY_USIZE],
            move_stack: vec![Move::NONE; MAX_PLY_USIZE],
            piece_stack: vec![NO_PIECE; MAX_PLY_USIZE],
            cont_slot_stack: vec![0u8; MAX_PLY_USIZE],
            stat_score: vec![0i32; MAX_PLY_USIZE],
            move_count_stack: vec![0i32; MAX_PLY_USIZE],
            in_check_stack: vec![false; MAX_PLY_USIZE],
            tt_pv_stack: vec![false; MAX_PLY_USIZE],
            tt_hit_stack: vec![false; MAX_PLY_USIZE],
            follow_pv_stack: vec![false; MAX_PLY_USIZE],
            cutoff_cnt: vec![0i32; MAX_PLY_USIZE],
            reduction_stack: vec![0i32; MAX_PLY_USIZE],
            prior_nmp_fail_high: vec![0i32; MAX_PLY_USIZE],
            excluded_move: vec![Move::NONE; MAX_PLY_USIZE],
            eval_record: vec![VALUE_NONE; MAX_PLY_USIZE],
            capture_idx_stack: vec![usize::MAX; MAX_PLY_USIZE],
            pv_table: vec![[Move::NONE; MAX_PLY_USIZE]; MAX_PLY_USIZE],
            pv_len: vec![0usize; MAX_PLY_USIZE],
            shared,
            hist,
        }
    }

    // ---------------------------------------------------------------------
    // Time management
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
        let max_time = (0.8237 * limits.time[us] as f64 - move_overhead as f64)
            .min(max_scale * self.optimum as f64);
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
        if self.calls_cnt > 0 {
            self.calls_cnt -= 1;
            return;
        }
        self.calls_cnt = if self.node_limit > 0 {
            ((self.node_limit / 1024) as i32).min(512).max(1)
        } else {
            512
        };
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
        if self.node_limit > 0 && self.total_nodes() >= self.node_limit {
            self.stopped = true;
            return;
        }
        if self.limits.ponder && !self.ponderhit.load(Ordering::Relaxed) {
            return;
        }
        if self.use_nodes_time {
            if self.maximum > 0 && self.maximum < i64::MAX / 8 && self.nodes as i64 >= self.maximum {
                self.stopped = true;
            }
        } else if self.maximum > 0
            && self.maximum < i64::MAX / 8
            && self.limits.start.elapsed().as_millis() as i64 >= self.maximum
        {
            self.stopped = true;
        }
    }

    // ---------------------------------------------------------------------
    // Evaluation and accumulator management
    // ---------------------------------------------------------------------

    #[inline]
    fn ensure_acc(&mut self, pos: &Position, ply: usize) {
        if self.acc_valid[ply] == 3 {
            return;
        }
        let __pt_acc = crate::prof::now();
        let net = self.net;
        for c in 0..2 {
            let bit = 1u8 << c;
            if self.acc_valid[ply] & bit != 0 {
                continue;
            }
            // Mirrors the reference `find_last_usable_accumulator`: walk back
            // to the nearest computed slot, stopping early at a slot whose
            // move requires a full refresh.
            let mut last = ply;
            let mut have_computed = false;
            loop {
                if self.acc_valid[last] & bit != 0 {
                    have_computed = true;
                    break;
                }
                if last == 0 {
                    break;
                }
                if self.dirties_stack[last - 1].dirty_piece.requires_refresh[c] {
                    break;
                }
                last -= 1;
            }
            if have_computed {
                let __pt_inc = crate::prof::now();
                for p in (last + 1)..=ply {
                    let (left, right) = self.acc_stack.split_at_mut(p);
                    let parent = &left[p - 1];
                    let child = &mut right[0];
                    let dirty = &self.dirties_stack[p - 1];
                    net.derive_perspective_into(parent, dirty, pos, c, child);
                    self.acc_valid[p] |= bit;
                }
                crate::prof::add(crate::prof::ENSURE_INCREMENTAL, __pt_inc);
            } else {
                let __pt_ref = crate::prof::now();
                crate::prof::count(crate::prof::REFRESH_CHAIN, 1);
                if last < ply {
                    crate::prof::count(crate::prof::REFRESH_WIDE, (ply - last) as u64);
                }
                net.refresh_perspective_cached(
                    &mut self.acc_stack[ply],
                    pos,
                    c,
                    &mut self.acc_cache,
                );
                crate::prof::add(crate::prof::ENSURE_REFRESH, __pt_ref);
                self.acc_valid[ply] |= bit;
                // Backward update: fill the intermediate slots from the refreshed
                // latest state so later branches can derive from them again
                // (matches the reference `backward_update_incremental`).
                if last < ply {
                    let __pt_bw = crate::prof::now();
                    let perspective = if c == 0 { Color::White } else { Color::Black };
                    let (attack_bucket, king_bucket, mirror) =
                        crate::eval::nnue::features::k6h4_feature_bucket(pos, perspective);
                    for next in (last..ply).rev() {
                        let (left, right) = self.acc_stack.split_at_mut(next + 1);
                        let older = &mut left[next];
                        let newer = &right[0];
                        let dirty = &self.dirties_stack[next];
                        net.derive_perspective_backward_into(
                            newer, dirty, c, attack_bucket, king_bucket, mirror, older,
                        );
                        self.acc_valid[next] |= bit;
                    }
                    crate::prof::add(crate::prof::ENSURE_INCREMENTAL, __pt_bw);
                }
            }
        }
        crate::prof::add(crate::prof::ENSURE_ACC, __pt_acc);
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
    fn evaluate(&mut self, pos: &Position, ply: usize) -> Value {
        let __pt = crate::prof::now();
        self.ensure_acc(pos, ply);
        let raw = self.net.evaluate_state(&self.acc_stack[ply], pos);
        let v = scale_evaluation(raw, pos);
        crate::prof::add(crate::prof::EVAL, __pt);
        v
    }

    #[inline]
    fn get_static(&self, ply: i32) -> Value {
        if ply < 0 {
            VALUE_NONE
        } else {
            self.static_eval[ply as usize]
        }
    }

    /// Returns the `(prev_pc, prev_to)` base of the continuation correction
    /// history pointer stored in stack entry `ply - k`, falling back to the
    /// sentinel `[NO_PIECE][0]` entry like the reference implementation.
    #[inline]
    fn cont_corr_base(&self, ply: usize, k: usize) -> (u8, usize) {
        if ply >= k {
            let pm = self.move_stack[ply - k];
            if pm.is_ok() {
                return (self.piece_stack[ply - k], pm.to_sq());
            }
        }
        (NO_PIECE, 0)
    }

    #[inline]
    fn correction_value(&self, pos: &Position, ply: usize) -> i32 {
        let _t = crate::prof::Timer::new(crate::prof::UNUSED20);
        let rook = (pos.pieces_type(ROOK) != 0) as usize;
        let pcv = shared_get(&self.shared.pawn_corr[rook][pos.pawn_key() as usize & CORR_MASK]);
        let micv = shared_get(&self.shared.minor_corr[pos.minor_piece_key() as usize & CORR_MASK]);
        let wnpcv = shared_get(
            &self.shared.nonpawn_white_corr
                [pos.non_pawn_key(Color::White) as usize & CORR_MASK],
        );
        let bnpcv = shared_get(
            &self.shared.nonpawn_black_corr
                [pos.non_pawn_key(Color::Black) as usize & CORR_MASK],
        );
        let m = if ply > 0 {
            self.move_stack[ply - 1]
        } else {
            Move::NONE
        };
        let cntcv = if m.is_ok() {
            let to = m.to_sq();
            let pc = pos.piece_on(to);
            let (p2, t2) = self.cont_corr_base(ply, 2);
            let (p4, t4) = self.cont_corr_base(ply, 4);
            let (p6, t6) = self.cont_corr_base(ply, 6);
            8006 * self.hist.cont_corr[cont_corr_idx(p2, t2, pc, to)] as i32
                + 8006 * self.hist.cont_corr[cont_corr_idx(p4, t4, pc, to)] as i32
                + 6403 * self.hist.cont_corr[cont_corr_idx(p6, t6, pc, to)] as i32
        } else {
            90287
        };
        4136 * pcv + 3448 * micv + 7512 * (wnpcv + bnpcv) + cntcv
    }

    #[inline]
    fn to_corrected_static_eval(v: Value, cv: i32) -> Value {
        (v + cv / 131072).clamp(VALUE_MATED_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1)
    }

    fn update_correction_history(&mut self, pos: &Position, ply: usize, bonus: i32) {
        let rook = (pos.pieces_type(ROOK) != 0) as usize;
        let pawn_i = pos.pawn_key() as usize & CORR_MASK;
        let minor_i = pos.minor_piece_key() as usize & CORR_MASK;
        let w_i = pos.non_pawn_key(Color::White) as usize & CORR_MASK;
        let b_i = pos.non_pawn_key(Color::Black) as usize & CORR_MASK;
        shared_update::<CORR_D>(&self.shared.pawn_corr[rook][pawn_i], bonus);
        shared_update::<CORR_D>(&self.shared.minor_corr[minor_i], bonus * 146 / 128);
        shared_update::<CORR_D>(&self.shared.nonpawn_white_corr[w_i], bonus * 125 / 128);
        shared_update::<CORR_D>(&self.shared.nonpawn_black_corr[b_i], bonus * 125 / 128);
        let m = if ply > 0 {
            self.move_stack[ply - 1]
        } else {
            Move::NONE
        };
        if m.is_ok() {
            let to = m.to_sq();
            let pc = pos.piece_on(to);
            for (k, mult) in [(2usize, 131i32), (4, 63), (6, 35)] {
                let (ppc, pto) = self.cont_corr_base(ply, k);
                let idx = cont_corr_idx(ppc, pto, pc, to);
                stats_update::<CORR_D>(&mut self.hist.cont_corr[idx], bonus * mult / 128);
            }
        }
    }

    // ---------------------------------------------------------------------
    // History helpers
    // ---------------------------------------------------------------------

    #[inline]
    fn main_hist(&self, us: Color, m: Move) -> i32 {
        self.hist.main[us.index() * SQUARE_NB * SQUARE_NB + mt_index(m)] as i32
    }

    #[inline]
    fn pawn_hist(&self, pos: &Position, pc: u8, to: usize) -> i32 {
        let base = (pos.pawn_key() as usize >> 1) & PAWN_HISTORY_MASK;
        shared_get(&self.shared.pawn[(base * PIECE_NB + pc as usize) * SQUARE_NB + to])
    }

    #[inline]
    fn pawn_hist_update(&self, pos: &Position, pc: u8, to: usize, bonus: i32) {
        let base = (pos.pawn_key() as usize >> 1) & PAWN_HISTORY_MASK;
        shared_update::<HIST_PAWN_D>(
            &self.shared.pawn[(base * PIECE_NB + pc as usize) * SQUARE_NB + to],
            bonus,
        );
    }

    /// Index into the capture history for m given the opponent's threat map.
    #[inline]
    fn capture_entry_idx(&self, pos: &Position, m: Move, threats: Bitboard) -> usize {
        let to = m.to_sq();
        let pc = pos.piece_on(m.from_sq());
        let cap_type = type_of(pos.piece_on(to));
        capture_idx(pc, to, threats & square_bb(to) != 0, cap_type)
    }

    #[inline]
    fn capture_hist(&self, pos: &Position, m: Move, threats: Bitboard) -> i32 {
        self.hist.capture[self.capture_entry_idx(pos, m, threats)] as i32
    }

    #[inline]
    fn cont_value(&self, ply: usize, k: usize, pc: u8, to: usize) -> i32 {
        if ply < k {
            return -440;
        }
        let pm = self.move_stack[ply - k];
        if !pm.is_ok() {
            return -440;
        }
        let slot = self.cont_slot_stack[ply - k] as usize;
        let ppc = self.piece_stack[ply - k];
        shared_get(&self.shared.cont[cont_idx(slot, ppc, pm.to_sq(), pc, to)])
    }

    #[inline]
    fn reduction_value(i: usize) -> i32 {
        if i == 0 {
            return 0;
        }
        static TABLE: OnceLock<[i32; 256]> = OnceLock::new();
        let table = TABLE.get_or_init(|| {
            let mut t = [0i32; 256];
            for k in 1..256 {
                t[k] = (1713.0 / 128.0 * (k as f64).ln()) as i32;
            }
            t
        });
        if i < 256 {
            table[i]
        } else {
            (1713.0 / 128.0 * (i as f64).ln()) as i32
        }
    }

    #[inline]
    fn reduction(&self, improving: bool, d: i32, mn: usize) -> i32 {
        let rs = Self::reduction_value(d as usize) * Self::reduction_value(mn);
        rs + i32::from(!improving) * rs * 165 / 512 + 1931
    }


    fn update_continuation_histories(
        &mut self,
        ply: usize,
        in_check: bool,
        pc: u8,
        to: usize,
        bonus: i32,
    ) {
        const BONUSES: [(usize, i32); 5] =
            [(1, 538), (2, 319), (3, 146), (4, 260), (6, 221)];
        const CMHC: [i32; 6] = [98, 100, 101, 100, 116, 119];
        let mut positive_count = 0usize;
        for &(i, weight) in BONUSES.iter() {
            if in_check && i > 2 {
                break;
            }
            if ply < i {
                continue;
            }
            let pm = self.move_stack[ply - i];
            if !pm.is_ok() {
                continue;
            }
            let slot = self.cont_slot_stack[ply - i] as usize;
            let ppc = self.piece_stack[ply - i];
            let idx = cont_idx(slot, ppc, pm.to_sq(), pc, to);
            let entry = &self.shared.cont[idx];
            let v = shared_get(entry);
            if v > 0 {
                positive_count += 1;
            }
            let mult = CMHC[positive_count];
            let b = bonus * weight * mult / 65536 + 83 * i32::from(i < 2);
            shared_update::<HIST_CONT_D>(entry, b);
        }
    }

    fn update_quiet_histories(
        &mut self,
        pos: &Position,
        ply: usize,
        in_check: bool,
        m: Move,
        bonus: i32,
    ) {
        let us = pos.side_to_move.index();
        let idx = us * SQUARE_NB * SQUARE_NB + mt_index(m);
        stats_update::<HIST_MAIN_D>(&mut self.hist.main[idx], bonus);
        if ply < LOW_PLY_HISTORY {
            let i = ply * SQUARE_NB * SQUARE_NB + mt_index(m);
            stats_update::<HIST_MAIN_D>(&mut self.hist.low_ply[i], bonus * 700 / 1024);
        }
        let pc = pos.piece_on(m.from_sq());
        let to = m.to_sq();
        self.update_continuation_histories(ply, in_check, pc, to, bonus * 964 / 1024);
        let mult = if bonus > -7 { 913 } else { 561 };
        self.pawn_hist_update(pos, pc, to, bonus * mult / 1024);
    }

    #[allow(clippy::too_many_arguments)]
    fn update_all_stats(
        &mut self,
        pos: &Position,
        ply: usize,
        in_check: bool,
        best_move: Move,
        prev_sq: usize,
        quiets: &[Move],
        captures: &[Move],
        depth: i32,
        tt_move: Move,
    ) {
        let threats = pos.threats_by(ALL_PIECES);
        let mut bonus = (161 * depth - 87).min(1608)
            + 331 * i32::from(best_move == tt_move)
            + if ply > 0 { 32 * self.stat_score[ply - 1] / 1024 } else { 0 };
        let malus = (859 * depth - 149).min(2041);
        bonus += (((bonus as i64 as u64).wrapping_mul((quiets.len() + captures.len()) as u64)) / 256) as u32 as i32;
        if !pos.capture(best_move) {
            self.update_quiet_histories(pos, ply, in_check, best_move, bonus * 893 / 1024);
            let mut actual_malus = malus * 1108 / 1024;
            for &m in quiets {
                actual_malus = actual_malus * 955 / 1024;
                self.update_quiet_histories(pos, ply, in_check, m, -actual_malus);
            }
        } else {
            let idx = self.capture_entry_idx(pos, best_move, threats);
            stats_update::<HIST_CAPTURE_D>(&mut self.hist.capture[idx], bonus * 1469 / 1024);
        }
        if ply > 0
            && prev_sq != SQ_NONE
            && self.move_count_stack[ply - 1] == 1 + i32::from(self.tt_hit_stack[ply - 1])
            && pos.captured_piece() == NO_PIECE
        {
            let pc = pos.piece_on(prev_sq);
            if pc != NO_PIECE {
                self.update_continuation_histories(
                    ply - 1,
                    self.in_check_stack[ply - 1],
                    pc,
                    prev_sq,
                    -malus * 620 / 1024,
                );
            }
        }
        for &m in captures {
            let idx = self.capture_entry_idx(pos, m, threats);
            stats_update::<HIST_CAPTURE_D>(&mut self.hist.capture[idx], -malus * 1467 / 1024);
        }
    }
}

/// Threat squares by lesser pieces for each piece type (for quiet move ordering).
fn threat_by_lesser(pos: &Position, us: Color) -> [Bitboard; 8] {
    let mut t = [0u128; 8];
    t[PAWN as usize] = 0;
    t[ADVISOR as usize] = pos.threats_by(PAWN);
    t[BISHOP as usize] = t[ADVISOR as usize];
    t[KNIGHT as usize] =
        pos.threats_by(ADVISOR) | pos.threats_by(BISHOP) | t[ADVISOR as usize];
    t[CANNON as usize] = t[KNIGHT as usize];
    t[ROOK as usize] = pos.threats_by(KNIGHT)
        | pos.xattacks_by(CANNON, us.flip(), pos.pieces())
        | t[KNIGHT as usize];
    t[KING as usize] = 0;
    t
}

impl<'a> Searcher<'a> {
    #[inline]
    fn mp_score_captures(
        &self,
        pos: &Position,
        moves: &[Move],
        threats: Bitboard,
        out: &mut [ExtMove],
    ) -> usize {
        let mut n = 0usize;
        for &mv in moves {
            let value = self.capture_hist(pos, mv, threats)
                + 7 * PIECE_VALUE[pos.piece_on(mv.to_sq()) as usize];
            out[n] = ExtMove::new(mv, value);
            n += 1;
        }
        n
    }

    #[inline]
    fn mp_score_evasions(
        &self,
        pos: &Position,
        moves: &[Move],
        ply: usize,
        out: &mut [ExtMove],
    ) -> usize {
        let us = pos.side_to_move;
        let mut n = 0usize;
        for &mv in moves {
            let value = if pos.capture(mv) {
                PIECE_VALUE[pos.piece_on(mv.to_sq()) as usize] + (1 << 28)
            } else {
                let pc = pos.piece_on(mv.from_sq());
                self.main_hist(us, mv) + self.cont_value(ply, 1, pc, mv.to_sq())
            };
            out[n] = ExtMove::new(mv, value);
            n += 1;
        }
        n
    }

    #[inline]
    fn mp_score_quiets(
        &self,
        pos: &Position,
        ply: usize,
        tbl: &[Bitboard; 8],
        moves: &[Move],
        out: &mut [ExtMove],
    ) -> usize {
        let us = pos.side_to_move;
        let us_idx = us.index();
        let oksq = pos.king_square(us.flip());
        let main_base = us_idx * SQUARE_NB * SQUARE_NB;
        let pawn_base = ((pos.pawn_key() as usize >> 1) & PAWN_HISTORY_MASK)
            * PIECE_NB
            * SQUARE_NB;
        // Precompute the continuation-history base offsets for the five context
        // plies used by the quiet-move score (ply-1, 2, 3, 4, 6).
        const KS: [usize; 5] = [1, 2, 3, 4, 6];
        let mut cont_base = [usize::MAX; 5];
        for (i, &k) in KS.iter().enumerate() {
            if ply >= k {
                let pm = self.move_stack[ply - k];
                if pm.is_ok() {
                    let slot = self.cont_slot_stack[ply - k] as usize;
                    let ppc = self.piece_stack[ply - k] as usize;
                    cont_base[i] = ((slot * PIECE_NB + ppc) * SQUARE_NB + pm.to_sq())
                        * PIECE_NB
                        * SQUARE_NB;
                }
            }
        }
        let low_ply_ok = ply < LOW_PLY_HISTORY;
        let low_ply_base = ply * SQUARE_NB * SQUARE_NB;
        let ctbl = &self.shared.cont;
        let mut n = 0usize;
        for &mv in moves {
            let from = mv.from_sq();
            let to = mv.to_sq();
            let pc = pos.piece_on(from);
            let pt = type_of(pc);
            let mt = from * SQUARE_NB + to;
            let mut value = 2 * self.hist.main[main_base + mt] as i32;
            value += 2 * shared_get(
                &self.shared.pawn[pawn_base + pc as usize * SQUARE_NB + to],
            );
            let cont_tail = pc as usize * SQUARE_NB + to;
            for &b in cont_base.iter() {
                if b == usize::MAX {
                    value -= 440;
                } else {
                    value += shared_get(&ctbl[b + cont_tail]);
                }
            }
            let t = tbl[pt as usize];
            let delta = i32::from(t & square_bb(from) != 0) - i32::from(t & square_bb(to) != 0);
            value += PIECE_VALUE[pt as usize] * 20 * delta;
            if low_ply_ok {
                value += 8 * self.hist.low_ply[low_ply_base + mt] as i32 / (1 + ply as i32);
            }
            // Bonus for moves giving check (verified by SEE).
            let csq = pos.check_squares(pt);
            let mut checks = csq & square_bb(to) != 0;
            if checks && pt == CANNON {
                checks = csq & !crate::attacks::line_bb(from, oksq) & square_bb(to) != 0;
            }
            if checks && pos.see_ge(mv, -75) {
                value += 16384;
            }
            out[n] = ExtMove::new(mv, value);
            n += 1;
        }
        n
    }

    /// Returns the next pseudo-legal move according to the staged picker.
    fn mp_next(&self, pos: &Position, mp: &mut MovePicker) -> Move {
        let _pt = crate::prof::Timer::new(crate::prof::MOVE_ORDER);
        loop {
            match mp.stage {
                STAGE_TT => {
                    mp.stage = STAGE_INIT_FIRST;
                    return mp.tt_move;
                }
                STAGE_INIT_FIRST => {
                    mp.cur = 0;
                    mp.end_bad_moves = 0;
                    let mut ml = MoveList::new();
                    if mp.first_stage == STAGE_EVASION {
                        ptime!(
                            crate::prof::MOVEGEN_PSEUDO,
                            movegen::generate_pseudo(pos, GenType::Evasions, &mut ml)
                        );
                        let n = self.mp_score_evasions(pos, ml.as_slice(), mp.ply, &mut mp.moves);
                        mp.end_cur = n;
                    } else {
                        ptime!(
                            crate::prof::MOVEGEN_PSEUDO,
                            movegen::generate_pseudo(pos, GenType::Captures, &mut ml)
                        );
                        let threats = if ml.is_empty() {
                            0
                        } else {
                            pos.threats_by(ALL_PIECES)
                        };
                        let n = self.mp_score_captures(pos, ml.as_slice(), threats, &mut mp.moves);
                        mp.end_cur = n;
                    }
                    partial_insertion_sort(&mut mp.moves[..mp.end_cur], i32::MIN);
                    mp.stage = mp.first_stage;
                }
                STAGE_GOOD_CAPTURE => {
                    while mp.cur < mp.end_cur {
                        let em = mp.moves[mp.cur];
                        mp.cur += 1;
                        if em.mv == mp.tt_move {
                            continue;
                        }
                        if pos.see_ge(em.mv, -em.value / 18) {
                            return em.mv;
                        }
                        let i = mp.end_bad_moves;
                        mp.moves[i] = em;
                        mp.end_bad_moves += 1;
                    }
                    mp.end_bad_captures = mp.end_bad_moves;
                    if !mp.skip_quiets {
                        mp.cur = mp.end_bad_moves;
                        let mut ml = MoveList::new();
                        ptime!(
                            crate::prof::MOVEGEN_PSEUDO,
                            movegen::generate_pseudo(pos, GenType::Quiets, &mut ml)
                        );
                        let tbl = ptime!(
                            crate::prof::OTHER,
                            threat_by_lesser(pos, pos.side_to_move())
                        );
                        let n = self.mp_score_quiets(
                            pos,
                            mp.ply,
                            &tbl,
                            ml.as_slice(),
                            &mut mp.moves[mp.cur..],
                        );
                        mp.end_cur = mp.cur + n;
                        partial_insertion_sort(&mut mp.moves[mp.cur..mp.cur + n], -3330 * mp.depth);
                        mp.stage = STAGE_GOOD_QUIET;
                    } else {
                        mp.cur = 0;
                        mp.end_cur = mp.end_bad_moves;
                        mp.stage = STAGE_BAD_MOVES;
                    }
                }
                STAGE_GOOD_QUIET => {
                    while mp.cur < mp.end_cur {
                        let em = mp.moves[mp.cur];
                        mp.cur += 1;
                        if em.mv == mp.tt_move {
                            continue;
                        }
                        if em.value > -14000 {
                            return em.mv;
                        }
                        let i = mp.end_bad_moves;
                        mp.moves[i] = em;
                        mp.end_bad_moves += 1;
                    }
                    mp.cur = 0;
                    mp.end_cur = mp.end_bad_moves;
                    mp.stage = STAGE_BAD_MOVES;
                }
                STAGE_BAD_MOVES | STAGE_QSEARCH | STAGE_EVASION => {
                    while mp.cur < mp.end_cur {
                        let em = mp.moves[mp.cur];
                        mp.cur += 1;
                        if em.mv == mp.tt_move {
                            continue;
                        }
                        return em.mv;
                    }
                    return Move::NONE;
                }
                STAGE_PROBCUT => {
                    while mp.cur < mp.end_cur {
                        let em = mp.moves[mp.cur];
                        mp.cur += 1;
                        if em.mv == mp.tt_move {
                            continue;
                        }
                        if pos.see_ge(em.mv, mp.threshold) {
                            return em.mv;
                        }
                    }
                    return Move::NONE;
                }
                _ => return Move::NONE,
            }
        }
    }

    // ---------------------------------------------------------------------
    // Quiescence search
    // ---------------------------------------------------------------------

    #[inline]
    fn qsearch(
        &mut self,
        pos: &mut Position,
        alpha: Value,
        beta: Value,
        ply: i32,
        is_pv: bool,
    ) -> Value {
        let __pt = crate::prof::now();
        let v = self.qsearch_impl(pos, alpha, beta, ply, is_pv);
        crate::prof::add(crate::prof::QSEARCH, __pt);
        v
    }

    fn qsearch_impl(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        mut beta: Value,
        ply: i32,
        is_pv: bool,
    ) -> Value {
        let ply_usize = ply as usize;
        self.pv_len[ply_usize] = 0;
        if self.stopped {
            return 0;
        }
        if !self.is_main && self.stop.load(Ordering::Relaxed) {
            self.stopped = true;
        }
        let in_check = pos.checkers() != 0;
        self.in_check_stack[ply_usize] = in_check;

        if is_pv && self.sel_depth < ply + 1 {
            self.sel_depth = ply + 1;
        }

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

        if ply >= MAX_PLY {
            return if !in_check {
                crate::prof::count(crate::prof::QSEARCH_EVAL, 1);
                self.evaluate(pos, ply_usize)
            } else {
                VALUE_DRAW
            };
        }

        let key = pos.key();
        let rule60 = pos.rule60_count();
        let (tt_probe, tt_entry) = self.tt_probe_record(key, ply, rule60);
        let tt_hit = tt_probe.is_some();
        let mut tt_move = tt_probe.map(|p| p.mv).unwrap_or(Move::NONE);
        if !tt_move.is_ok() || tt_move.from_sq() >= SQUARE_NB || tt_move.to_sq() >= SQUARE_NB {
            tt_move = Move::NONE;
        }
        let tt_value = tt_probe.map_or(VALUE_NONE, |p| p.value);
        let tt_eval = tt_probe.map_or(VALUE_NONE, |p| p.eval);
        let tt_depth = tt_probe.map_or(DEPTH_NONE, |p| p.depth);
        let tt_bound = tt_probe.map_or(0u8, |p| p.bound);
        let tt_is_pv = tt_probe.map_or(false, |p| p.is_pv);
        self.tt_hit_stack[ply_usize] = tt_hit;
        if !is_pv
            && tt_hit
            && tt_depth >= DEPTH_QS
            && is_valid(tt_value)
            && (tt_bound & if tt_value >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0
        {
            return tt_value;
        }

        let mut best_value;
        let mut unadjusted = VALUE_NONE;
        let mut futility_base = -VALUE_INFINITE;
        if in_check {
            best_value = -VALUE_INFINITE;
        } else {
            let cv = self.correction_value(pos, ply_usize);
            unadjusted = if is_valid(tt_eval) {
                tt_eval
            } else {
                crate::prof::count(crate::prof::QSEARCH_EVAL, 1);
                self.evaluate(pos, ply_usize)
            };
            self.static_eval[ply_usize] = Self::to_corrected_static_eval(unadjusted, cv);
            best_value = if is_valid(tt_value)
                && !is_decisive(tt_value)
                && (tt_bound
                    & if tt_value > self.static_eval[ply_usize] {
                        BOUND_LOWER
                    } else {
                        BOUND_UPPER
                    })
                    != 0
            {
                tt_value
            } else {
                self.static_eval[ply_usize]
            };
            if best_value >= beta {
                best_value = (464 * best_value + 560 * beta) / 1024;
                if !tt_hit {
                    self.tt_store_record(
                        key,
                        tt_entry,
                        Move::NONE,
                        VALUE_NONE,
                        unadjusted,
                        DEPTH_UNSEARCHED,
                        BOUND_NONE,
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

        let mut mp = MovePicker::for_qsearch(pos, tt_move, ply_usize);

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
        let mut best_move = Move::NONE;
        let mut move_count = 0usize;

        loop {
            let m = self.mp_next(pos, &mut mp);
            if !m.is_ok() {
                break;
            }
            if !pos.legal_pseudo(m) {
                continue;
            }
            let gives_check = ptime!(crate::prof::LOOP_GIVES_CHECK, pos.gives_check(m));
            let capture = pos.capture(m);
            move_count += 1;

            if best_value != -VALUE_INFINITE && !is_loss(best_value) {
                if !gives_check
                    && m.to_sq() != prev_sq
                    && futility_base != -VALUE_INFINITE
                    && !is_loss(futility_base)
                {
                    if move_count > 2 {
                        continue;
                    }
                    let futility_value =
                        futility_base + PIECE_VALUE[pos.piece_on(m.to_sq()) as usize];
                    if futility_value <= alpha {
                        best_value = best_value.max(futility_value);
                        continue;
                    }
                    if !pos.see_ge(m, alpha - futility_base) {
                        best_value = best_value.max(alpha.min(futility_base));
                        continue;
                    }
                }
                if !capture {
                    continue;
                }
                if !pos.see_ge(m, -106) {
                    continue;
                }
            }

            self.make_move(pos, m, ply_usize);
            let value = -self.qsearch_impl(pos, -beta, -alpha, ply + 1, is_pv);
            pos.undo_move(m);
            if self.stopped {
                return 0;
            }
            if value > best_value {
                best_value = value;
                if value > alpha {
                    best_move = m;
                    if is_pv {
                        let n = self.pv_len[ply_usize + 1].min(MAX_PLY_USIZE - 1);
                        self.pv_table[ply_usize][0] = m;
                        for k in 0..n {
                            let pm = self.pv_table[ply_usize + 1][k];
                            self.pv_table[ply_usize][1 + k] = pm;
                        }
                        self.pv_len[ply_usize] = 1 + n;
                    }
                    if value < beta {
                        alpha = value;
                    } else {
                        break;
                    }
                }
            }
        }

        if move_count == 0 && (in_check || !movegen::has_legal_move(pos)) {
            return mated_in(ply);
        }

        if !is_decisive(best_value) && best_value > beta {
            best_value = (477 * best_value + 547 * beta) / 1024;
        }

        self.tt_store_record(
            key,
            tt_entry,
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
            tt_is_pv,
        );
        best_value
    }
}

impl<'a> Searcher<'a> {
    #[inline]
    fn tt_probe_record(&self, key: Key, ply: i32, rule60: i32) -> (Option<crate::tt::TTProbe>, usize) {
        self.tt.probe_entry(key, ply, rule60)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn tt_store_record(
        &mut self,
        key: Key,
        entry_idx: usize,
        mv: Move,
        value: Value,
        eval: Value,
        depth: i32,
        bound: u8,
        ply: i32,
        is_pv: bool,
    ) {
        self.tt
            .store_at(key, entry_idx, mv, value, eval, depth, bound, ply, is_pv);
    }

    #[inline]
    fn rule_judge_record(&mut self, pos: &mut Position, result: &mut Value, ply: i32) -> bool {
        pos.rule_judge(result, ply)
    }

    /// Makes `m` at `ply`, recording the search bookkeeping and dirty
    /// accumulator records. Counts one node, like the reference `do_move`.
    #[inline]
    fn make_move(&mut self, pos: &mut Position, m: Move, ply: usize) {
        let __pt = crate::prof::now();
        let in_check = self.in_check_stack[ply];
        let capture = ptime!(crate::prof::CAPTURE, pos.capture(m));
        let moved_pc = pos.piece_on(m.from_sq());
        let to = m.to_sq();
        let gives_check = ptime!(crate::prof::MAKE_GIVES_CHECK, pos.gives_check(m));
        // Prefetch the child's TT entry and continuation-correction entries as
        // early as possible (mirrors the reference `Search::Worker::do_move`).
        let __pfk = pos.prefetch_key(m);
        self.tt.prefetch(__pfk);
        for k in [1usize, 3, 5] {
            if ply >= k {
                let pm = self.move_stack[ply - k];
                if pm.is_ok() {
                    let idx = cont_corr_idx(self.piece_stack[ply - k], pm.to_sq(), moved_pc, to);
                    crate::prefetch::prefetch_ptr(&self.hist.cont_corr[idx]);
                }
            }
        }
        if capture {
            let threats = pos.threats_by(ALL_PIECES);
            self.capture_idx_stack[ply] = self.capture_entry_idx(pos, m, threats);
        }
        self.nodes += 1;
        if self.thread_id < self.shared_nodes.len() {
            self.shared_nodes[self.thread_id].store(self.nodes, Ordering::Relaxed);
        }
        let __pt_dm = crate::prof::now();
        let dirties = &mut self.dirties_stack[ply];
        pos.do_move_with_check(m, gives_check, dirties);
        crate::prof::add(crate::prof::DO_MOVE, __pt_dm);
        // Prefetch the shared history entries the child node will read.
        {
            let pk = pos.pawn_key() as usize;
            crate::prefetch::prefetch_ptr(
                &self.shared.pawn
                    [(((pk >> 1) & PAWN_HISTORY_MASK) * PIECE_NB + moved_pc as usize) * SQUARE_NB + to],
            );
            let rook = (pos.pieces_type(ROOK) != 0) as usize;
            crate::prefetch::prefetch_ptr(&self.shared.pawn_corr[rook][pk & CORR_MASK]);
            crate::prefetch::prefetch_ptr(
                &self.shared.minor_corr[pos.minor_piece_key() as usize & CORR_MASK],
            );
            crate::prefetch::prefetch_ptr(
                &self.shared.nonpawn_white_corr
                    [pos.non_pawn_key(Color::White) as usize & CORR_MASK],
            );
            crate::prefetch::prefetch_ptr(
                &self.shared.nonpawn_black_corr
                    [pos.non_pawn_key(Color::Black) as usize & CORR_MASK],
            );
        }
        self.move_stack[ply] = m;
        self.piece_stack[ply] = moved_pc;
        self.cont_slot_stack[ply] = (in_check as u8) * 2 + capture as u8;
        self.invalidate_after_move(ply);
        crate::prof::add(crate::prof::MAKE_MOVE, __pt);
    }

    #[inline]
    fn is_shuffling(&self, m: Move, ply: usize, pos: &Position) -> bool {
        if pos.capture(m) || pos.rule60_count() < 10 {
            return false;
        }
        if pos.rep_window() < 6 || ply < 20 {
            return false;
        }
        let m2 = self.move_stack[ply - 2];
        let m4 = self.move_stack[ply - 4];
        m.from_sq() == m2.to_sq() && m2.from_sq() == m4.to_sq()
    }

    /// Main alpha-beta search (PV, non-PV and root nodes).
    #[allow(clippy::too_many_arguments)]
    fn search(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        mut beta: Value,
        mut depth: i32,
        ply: i32,
        pv_node: bool,
        cut_node: bool,
        is_root: bool,
    ) -> Value {
        let ply_usize = ply as usize;
        if self.stopped {
            return 0;
        }
        if !self.is_main && self.stop.load(Ordering::Relaxed) {
            self.stopped = true;
        }
        let all_node = !(pv_node || cut_node);

        if depth <= 0 {
            return self.qsearch_impl(pos, alpha, beta, ply, pv_node);
        }

        depth = depth.min(MAX_PLY - 1);

        self.pv_len[ply_usize] = 0;

        let in_check = pos.checkers() != 0;
        self.in_check_stack[ply_usize] = in_check;
        self.move_count_stack[ply_usize] = 0;

        // Follow PV: root, or parent follows PV and our move matched the PV move.
        let follow_pv = if is_root {
            true
        } else if ply == 0 {
            false
        } else {
            let parent_follow = self.follow_pv_stack[ply_usize - 1];
            let parent_move = self.move_stack[ply_usize - 1];
            parent_follow
                && (ply - 1) >= 0
                && ((ply - 1) as usize) < self.last_pv.len()
                && parent_move == self.last_pv[(ply - 1) as usize]
        };
        self.follow_pv_stack[ply_usize] = follow_pv;

        if self.is_main {
            self.check_time();
        }

        if pv_node && self.sel_depth < ply + 1 {
            self.sel_depth = ply + 1;
        }

        if !is_root {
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
            }

            if self.stopped || ply >= MAX_PLY {
                return if ply >= MAX_PLY && !in_check {
                    self.evaluate(pos, ply_usize)
                } else {
                    value_draw(self.nodes)
                };
            }

            // Step 3. Mate distance pruning.
            alpha = alpha.max(mated_in(ply));
            beta = beta.min(mate_in(ply + 1));
            if alpha >= beta {
                return alpha;
            }
        }

        let us = pos.side_to_move();
        let us_i = us as usize;
        let prior_capture = pos.captured_piece() != NO_PIECE;
        let excluded_move = self.excluded_move[ply_usize];
        let prior_reduction = if ply > 0 {
            self.reduction_stack[ply_usize - 1]
        } else {
            0
        };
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
        if ply > 0 {
            self.reduction_stack[ply_usize - 1] = 0;
        }
        self.stat_score[ply_usize] = 0;
        self.cutoff_cnt[ply_usize + 2] = 0;
        self.prior_nmp_fail_high[ply_usize + 1] = 0;
        self.eval_record[ply_usize] = VALUE_NONE;

        let mut best_value = -VALUE_INFINITE;
        let mut best_move = Move::NONE;

        let correction_value = self.correction_value(pos, ply_usize);

        // Step 4. Transposition table lookup
        let pos_key = pos.key();
        let rule60 = pos.rule60_count();
        let (tt_probe, tt_entry) = self.tt_probe_record(pos_key, ply, rule60);
        let tt_hit = tt_probe.is_some();
        let mut tt_move = tt_probe.map(|p| p.mv).unwrap_or(Move::NONE);
        if !tt_move.is_ok() || tt_move.from_sq() >= SQUARE_NB || tt_move.to_sq() >= SQUARE_NB {
            tt_move = Move::NONE;
        }
        if is_root {
            tt_move = self.root_moves[self.pv_idx].pv.first().copied().unwrap_or(Move::NONE);
        }
        let tt_value = tt_probe.map_or(VALUE_NONE, |p| p.value);
        let tt_eval = tt_probe.map_or(VALUE_NONE, |p| p.eval);
        let tt_depth = tt_probe.map_or(DEPTH_NONE, |p| p.depth);
        let tt_bound = tt_probe.map_or(0u8, |p| p.bound);
        let tt_is_pv = tt_probe.map_or(false, |p| p.is_pv);

        self.tt_hit_stack[ply_usize] = tt_hit;
        let mut tt_pv = if excluded_move.is_ok() {
            self.tt_pv_stack[ply_usize]
        } else {
            pv_node || tt_is_pv
        };
        self.tt_pv_stack[ply_usize] = tt_pv;
        let tt_capture = tt_move.is_ok() && pos.capture(tt_move);

        // Step 5. Static evaluation of the position
        let unadjusted: Value;
        let eval: Value;
        if in_check {
            let v = self.get_static(ply - 2);
            self.static_eval[ply_usize] = v;
            unadjusted = VALUE_NONE;
            eval = v;
        } else if excluded_move.is_ok() {
            let v = self.static_eval[ply_usize];
            unadjusted = v;
            eval = v;
        } else {
            unadjusted = if is_valid(tt_eval) {
                tt_eval
            } else {
                self.evaluate(pos, ply_usize)
            };
            self.static_eval[ply_usize] = Self::to_corrected_static_eval(unadjusted, correction_value);
            eval = if is_valid(tt_value)
                && (tt_bound
                    & if tt_value > self.static_eval[ply_usize] {
                        BOUND_LOWER
                    } else {
                        BOUND_UPPER
                    })
                    != 0
            {
                tt_value
            } else {
                self.static_eval[ply_usize]
            };
            if !tt_hit {
                self.tt_store_record(
                    pos_key,
                    tt_entry,
                    Move::NONE,
                    VALUE_NONE,
                    unadjusted,
                    DEPTH_UNSEARCHED,
                    BOUND_NONE,
                    ply,
                    tt_pv,
                );
            }
        }
        let cur_se = self.static_eval[ply_usize];
        let prev_se = self.get_static(ply - 1);
        let static_eval_diff = if is_valid(prev_se) && is_valid(cur_se) {
            prev_se + cur_se
        } else {
            0
        };
        let mut improving = cur_se > self.get_static(ply - 2);
        let opponent_worsening = static_eval_diff > 0;

        // Hindsight adjustment of reductions based on static evaluation difference
        if prior_reduction >= 3 && !opponent_worsening {
            depth += 1;
        }
        if prior_reduction >= 2 && depth >= 2 && static_eval_diff > 194 {
            depth -= 1;
        }

        if prior_reduction >= 1
            && ply > 0
            && !in_check
            && !self.in_check_stack[ply_usize - 1]
            && self.excluded_move[ply_usize - 1].is_none()
        {
            let gain = -static_eval_diff;
            if !is_valid(self.eval_record[ply_usize - 1]) {
                self.eval_record[ply_usize - 1] = gain;
            } else if gain > self.eval_record[ply_usize - 1] {
                self.eval_record[ply_usize - 1] = gain;
                depth += 1;
            }
        }

        // Step 6. At non-PV nodes we check for an early TT cutoff.
        if !pv_node
            && excluded_move.is_none()
            && is_valid(tt_value)
            && tt_depth > depth - i32::from(tt_value <= beta)
        {
            if (tt_bound & if tt_value >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0
                && (cut_node == (tt_value >= beta) || depth > 5)
            {
                if tt_move.is_ok() && tt_value >= beta {
                    if !tt_capture {
                        self.update_quiet_histories(pos, ply_usize, in_check, tt_move, 127 * depth);
                    }
                    if prev_sq != SQ_NONE
                        && self.move_count_stack[ply_usize - 1] < 3
                        && !prior_capture
                    {
                        self.update_continuation_histories(
                            ply_usize - 1,
                            self.in_check_stack[ply_usize - 1],
                            pos.piece_on(prev_sq),
                            prev_sq,
                            -2222,
                        );
                    }
                }
                if rule60 < 116 {
                    if depth >= 7
                        && tt_move.is_ok()
                        && pos.legal_pseudo(tt_move)
                        && !is_decisive(tt_value)
                    {
                        pos.do_move(tt_move);
                        let (next_probe, _next_entry) =
                            self.tt.probe_entry(pos.key(), 0, 0);
                        pos.undo_move(tt_move);
                        let next_value = next_probe.map_or(VALUE_NONE, |p| p.value);
                        if !is_valid(next_value) {
                            return tt_value;
                        }
                        if (tt_value >= beta) == (-next_value >= beta) {
                            return tt_value;
                        }
                    } else {
                        return tt_value;
                    }
                }
            } else if depth > 5 {
                self.tt.penalize_at(pos_key, tt_entry, 1);
            }
        }

        if in_check {
            // Skip all non-check pruning when in check; jump to moves loop.
        } else {
            // Use static evaluation difference to improve quiet move ordering
            if prev_move.is_ok()
                && !self.in_check_stack[ply_usize - 1]
                && !prior_capture
            {
                let eval_diff = (-static_eval_diff).clamp(-109, 185) + 35;
                let prev_pc = pos.piece_on(prev_sq);
                let idx = (us.flip() as usize) * SQUARE_NB * SQUARE_NB
                    + mt_index(prev_move);
                stats_update::<HIST_MAIN_D>(&mut self.hist.main[idx], eval_diff * 13);
                if !tt_hit && prev_pc != NO_PIECE && type_of(prev_pc) != PAWN {
                    self.pawn_hist_update(pos, prev_pc, prev_sq, eval_diff * 12);
                }
            }

            // Step 8. Razoring
            if all_node && eval < alpha - 511 * depth && !self.seek_mate {
                return self.qsearch_impl(pos, alpha, beta, ply, false);
            }

            // Step 9. Futility pruning: child node
            if !tt_pv
                && depth < (if self.seek_mate { 6 } else { 15 })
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
                    + correction_value.abs() / 133448;
                if eval - futility_margin >= beta {
                    return (718 * beta + 306 * eval) / 1024;
                }
            }

            // Step 10. Null move search with verification search
            if cut_node
                && cur_se + 50 * self.prior_nmp_fail_high[ply_usize] >= beta
                    - 8 * depth
                    - 51 * i32::from(improving)
                    + 188
                && excluded_move.is_none()
                && pos.major_material(us) != 0
                && ply >= self.nmp_min_ply
                && beta >= -2000
            {
                let mut r = 8 + depth / 3
                    + ((cur_se - beta) / 256).clamp(0, ply / 2)
                    - (self.thread_id & 1) as i32;
                if self.seek_mate {
                    r -= r / 2;
                }
                self.ensure_acc(pos, ply_usize);
                pos.do_null_move();
                self.move_stack[ply_usize] = Move::NULL;
                self.piece_stack[ply_usize] = NO_PIECE;
                self.cont_slot_stack[ply_usize] = 0;
                self.invalidate_after_move(ply_usize);
                self.acc_stack[ply_usize + 1] = self.acc_stack[ply_usize].clone();
                self.acc_valid[ply_usize + 1] = 3;
                self.acc_max_ply = self.acc_max_ply.max(ply_usize + 1);
                let null_value = -self.search(pos, -beta, -beta + 1, depth - r, ply + 1, false, false, false);
                pos.undo_null_move();
                if self.stopped {
                    return 0;
                }
                if null_value >= beta && !is_win(null_value) {
                    if self.nmp_min_ply != 0 || depth < 15 {
                        self.prior_nmp_fail_high[ply_usize] += 1;
                        return null_value;
                    }
                    self.nmp_min_ply = ply + 3 * (depth - r) / 4;
                    let v = self.search(pos, beta - 1, beta, depth - r, ply, false, false, false);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        self.prior_nmp_fail_high[ply_usize] += 1;
                        return null_value;
                    }
                } else if null_value >= beta - 57 && depth >= 2 {
                    depth -= 1;
                }
            }

            improving = improving || cur_se >= beta;

            // Step 11. Internal iterative reductions
        if !all_node && depth >= 6 && !tt_move.is_ok() {
            depth -= 1;
        }

        // Step 12. ProbCut
        let prob_cut_beta = beta + 252 - 66 * i32::from(improving);
        if depth >= 3
            && beta != VALUE_INFINITE
            && !is_decisive(beta)
            && !(is_valid(tt_value) && tt_value < prob_cut_beta)
        {
            let mut mp = MovePicker::for_probcut(pos, tt_move, prob_cut_beta - self.static_eval[ply_usize]);
            let prob_cut_depth = depth - if improving { 5 } else { 3 };

            loop {
                let m = self.mp_next(pos, &mut mp);
                if !m.is_ok() {
                    break;
                }
                if m == excluded_move {
                    continue;
                }
                if !pos.legal_pseudo(m) {
                    continue;
                }
                self.make_move(pos, m, ply_usize);
                let mut value =
                    -self.qsearch_impl(pos, -prob_cut_beta, -prob_cut_beta + 1, ply + 1, false);
                if value >= prob_cut_beta && prob_cut_depth > 0 {
                    value = -self.search(
                        pos,
                        -prob_cut_beta,
                        -prob_cut_beta + 1,
                        prob_cut_depth,
                        ply + 1,
                        false,
                        !cut_node,
                        false,
                    );
                }
                pos.undo_move(m);
                if self.stopped {
                    return 0;
                }
                if value >= prob_cut_beta {
                    self.tt_store_record(
                        pos_key,
                        tt_entry,
                        m,
                        value,
                        unadjusted,
                        prob_cut_depth + 1,
                        BOUND_LOWER,
                        ply,
                        tt_pv,
                    );
                    if !is_decisive(value) {
                        return value - (prob_cut_beta - beta);
                    }
                }
            }
        }
        }

        // moves_loop:
        // Step 13. A small ProbCut idea
        let small_probcut_beta = beta + 470;
        if (tt_bound & BOUND_LOWER) != 0
            && tt_depth >= depth - 4
            && tt_value >= small_probcut_beta
            && !is_decisive(beta)
            && is_valid(tt_value)
            && !is_decisive(tt_value)
            && !self.seek_mate
        {
            return small_probcut_beta;
        }

        let mut mp = MovePicker::for_search(pos, tt_move, depth, ply_usize);

        let mut value = best_value;
        let mut move_count = 0usize;

        let mut quiets_searched: Vec<Move> = Vec::new();
        let mut captures_searched: Vec<Move> = Vec::new();

        let threats = pos.threats_by(ALL_PIECES);

        loop {
            let m = self.mp_next(pos, &mut mp);
            if !m.is_ok() {
                break;
            }
            if m == excluded_move {
                continue;
            }
            if !pos.legal_pseudo(m) {
                continue;
            }
            if is_root {
                let mut found = false;
                for rm in &self.root_moves[self.pv_idx..self.pv_last] {
                    if rm.mv == m {
                        found = true;
                        break;
                    }
                }
                if !found {
                    continue;
                }
            }
            move_count += 1;
            self.move_count_stack[ply_usize] = move_count as i32;

            if pv_node {
                self.pv_len[ply_usize + 1] = 0;
            }

            let mut extension: i32 = 0;
            let capture = pos.capture(m);
            let gives_check = ptime!(crate::prof::LOOP_GIVES_CHECK, pos.gives_check(m));
            let moved_piece = pos.piece_on(m.from_sq());
            let mut new_depth = depth - 1;

            let mut r = self.reduction(improving, depth, move_count);

            if pv_node {
                r -= 512;
            }
            if tt_pv {
                r += 923;
            }

            // Step 15. Pruning at shallow depths.
            if !is_root
                && pos.major_material(us) != 0
                && best_value != -VALUE_INFINITE
                && !is_loss(best_value)
            {
                if move_count >= ((3 + depth * depth) / (2 - i32::from(improving))).max(1) as usize {
                    mp.skip_quiet_moves();
                }

                let mut lmr_depth = new_depth - r / 1005;

                if capture || gives_check {
                    let captured_piece = pos.piece_on(m.to_sq());
                    let capt_hist = self.capture_hist(pos, m, threats);

                    if !gives_check && lmr_depth < 19 {
                        let futility_value = self.static_eval[ply_usize]
                            + 322
                            + 331 * lmr_depth
                            + PIECE_VALUE[captured_piece as usize]
                            + 229 * capt_hist / 1024;
                        if futility_value <= alpha {
                            continue;
                        }
                    }

                    let margin = 258 * depth + capt_hist * 34 / 1024;
                    if !pos.see_ge(m, -margin) {
                        continue;
                    }
                } else if !self.follow_pv_stack[ply_usize] || !pv_node {
                    let history = (1024
                        * self.cont_value(ply_usize, 1, moved_piece, m.to_sq())
                        + 1024 * self.cont_value(ply_usize, 2, moved_piece, m.to_sq())
                        + 1024 * self.pawn_hist(pos, moved_piece, m.to_sq()))
                        / 1024;

                    if history < -3020 * depth {
                        continue;
                    }

                    let history2 = history
                        + 74 * self.main_hist(us, m) / 32;
                    lmr_depth += lmr_history(history2, depth);

                    let futility_value = self.static_eval[ply_usize]
                        + 132 * lmr_depth
                        + 107 * i32::from(self.static_eval[ply_usize] > alpha)
                        + 313;

                    if !in_check && lmr_depth < 10 && futility_value <= alpha {
                        if best_value <= futility_value && !is_win(futility_value) {
                            best_value = futility_value;
                        }
                        continue;
                    }

                    lmr_depth = lmr_depth.max(0);

                    if !pos.see_ge(m, -35 * lmr_depth * lmr_depth) {
                        continue;
                    }
                }
            }

            // Step 16. Singular Extensions
            if !is_root
                && m == tt_move
                && excluded_move.is_none()
                && depth >= 5 + i32::from(tt_pv)
                && is_valid(tt_value)
                && !is_decisive(tt_value)
                && (tt_bound & BOUND_LOWER) != 0
                && tt_depth >= depth - 3
                && !self.is_shuffling(m, ply_usize, pos)
                && !self.seek_mate
            {
                let singular_beta = tt_value
                    - (668 * depth + 1069 * i32::from(tt_pv && !pv_node) * depth) / 1024;
                let singular_depth = new_depth / 2;

                self.excluded_move[ply_usize] = m;
                let value_sing = self.search(
                    pos,
                    singular_beta - 1,
                    singular_beta,
                    singular_depth,
                    ply,
                    false,
                    cut_node,
                    false,
                );
                self.excluded_move[ply_usize] = Move::NONE;
                if self.stopped {
                    return 0;
                }
                tt_pv = self.tt_pv_stack[ply_usize];

                if value_sing < singular_beta {
                    let corr_val_adj = correction_value.abs() / 265717;
                    let double_margin = -3 + 230 * i32::from(pv_node) - 173 * i32::from(!tt_capture)
                        - corr_val_adj
                        - 1079 * self.hist.ttm as i32 / 134272
                        - i32::from(ply > self.root_depth) * 42;
                    let triple_margin = 106 + 300 * i32::from(pv_node)
                        - 263 * i32::from(!tt_capture)
                        + 94 * i32::from(tt_pv)
                        - corr_val_adj
                        - i32::from(ply > self.root_depth) * 60;
                    extension = 1
                        + i32::from(value_sing < singular_beta - double_margin)
                        + i32::from(value_sing < singular_beta - triple_margin);
                    depth += 1;
                } else if value_sing >= beta && !is_decisive(value_sing) {
                    stats_update::<TTM_D>(&mut self.hist.ttm, -396 - 104 * depth);
                    if !in_check && value_sing > self.static_eval[ply_usize] {
                        let bonus = ((value_sing - self.static_eval[ply_usize]) * 660 / 1024)
                            .clamp(-CORR_D / 4, CORR_D / 4);
                        self.update_correction_history(pos, ply_usize, 1024 * bonus / 1024);
                    }
                    return value_sing;
                } else if tt_value >= beta || cut_node {
                    extension = -3;
                }
            }

            let node_count = if is_root { self.nodes } else { 0 };

            // Step 17. Make the move
            self.make_move(pos, m, ply_usize);
            new_depth += extension;

            // Step 18. Compute and apply late move reductions/extensions (LMR)
            if pv_node || depth > 1 {
                if tt_pv {
                    r -= 2357
                        + i32::from(pv_node) * 959
                        + i32::from(is_valid(tt_value) && tt_value > alpha) * 1114
                        + i32::from(tt_depth >= depth) * (1136 + i32::from(cut_node) * 920);
                }

                r += 858;

                r -= (move_count as i32) * 64;
                r -= correction_value.abs() / 30382;

                if cut_node {
                    r += 3226 + 1036 * i32::from(!tt_move.is_ok());
                }

                if tt_capture {
                    r += 1553;
                }

                if self.cutoff_cnt[ply_usize + 1] > 1 {
                    r += 259
                        + 1019 * i32::from(self.cutoff_cnt[ply_usize + 1] > 2)
                        + 1014 * i32::from(all_node);
                } else if m == tt_move {
                    r -= 2711;
                }

                if capture {
                    let cap_piece = pos.captured_piece();
                    let cap_idx = self.capture_idx_stack[ply_usize];
                    let cap_val = if cap_idx < self.hist.capture.len() {
                        self.hist.capture[cap_idx] as i32
                    } else {
                        0
                    };
                    self.stat_score[ply_usize] = (962 * PIECE_VALUE[cap_piece as usize]
                        + 128 * cap_val)
                        / 128;
                } else {
                    self.stat_score[ply_usize] = (2044
                        * self.main_hist(us, m)
                        + 1142 * self.cont_value(ply_usize, 1, moved_piece, m.to_sq())
                        + 1020 * self.cont_value(ply_usize, 2, moved_piece, m.to_sq()))
                        / 1024;
                }

                r -= self.stat_score[ply_usize] * 956 / 8192;

                if !capture && alpha != -VALUE_INFINITE && !is_decisive(alpha) {
                    r += 3 * (alpha - eval).clamp(-65, 92);
                }

                if all_node {
                    r += r * 254 / (256 * depth + 255);
                }

                if self.seek_mate && r > 0 {
                    r += if gives_check { -r } else { r } / 4;
                }
            }

            if depth >= 2 && move_count > 1 {
                let d = (new_depth
                    + (-r / 1024).min(if ply < 2 * self.root_depth { 2 } else { 0 }))
                    .max(1)
                    + i32::from(pv_node);

                self.reduction_stack[ply_usize] = new_depth - d;
                value = -self.search(pos, -alpha - 1, -alpha, d, ply + 1, false, true, false);
                self.reduction_stack[ply_usize] = 0;

                if value > alpha {
                    let do_deeper_search = d < new_depth && value > best_value + 59;
                    let do_shallower_search = value < best_value + 9;
                    new_depth += i32::from(do_deeper_search) - i32::from(do_shallower_search);

                    if new_depth > d {
                        value = -self.search(
                            pos,
                            -alpha - 1,
                            -alpha,
                            new_depth,
                            ply + 1,
                            false,
                            !cut_node,
                            false,
                        );
                    }

                    self.update_continuation_histories(
                        ply_usize,
                        in_check,
                        moved_piece,
                        m.to_sq(),
                        1525,
                    );
                }
            } else if !pv_node || move_count > 1 {
                if !tt_move.is_ok() {
                    r += 980;
                }
                value = -self.search(
                    pos,
                    -alpha - 1,
                    -alpha,
                    new_depth - i32::from(r > 3141) - i32::from(r > 4874 && new_depth > 2),
                    ply + 1,
                    false,
                    !cut_node,
                    false,
                );
            }

            if pv_node && (move_count == 1 || value > alpha) {
                if is_root
                    || (m == tt_move
                        && ((is_valid(tt_value) && is_decisive(tt_value) && tt_depth > 0)
                            || tt_depth > 1))
                {
                    new_depth = new_depth.max(1);
                }
                value = -self.search(pos, -beta, -alpha, new_depth, ply + 1, true, false, false);
            }

            pos.undo_move(m);

            if self.stopped {
                return 0;
            }

            // Step 22. Check for a new best move
            if is_root {
                let find_idx = self.root_moves.iter().position(|rm| rm.mv == m);
                if let Some(rm_idx) = find_idx {
                    let node_delta = self.nodes.wrapping_sub(node_count);
                    self.root_moves[rm_idx].update_statistics(value, node_delta);
                    if move_count == 1 || value > alpha {
                        let child_len = self.pv_len[ply_usize + 1].min(MAX_PLY_USIZE - 1);
                        let mut pv_new = Vec::with_capacity(child_len);
                        for k in 0..child_len {
                            pv_new.push(self.pv_table[ply_usize + 1][k]);
                        }
                        self.root_moves[rm_idx].update_pv(
                            value,
                            alpha,
                            beta,
                            self.sel_depth,
                            &pv_new,
                        );
                        if move_count > 1 && self.pv_idx == 0 {
                            self.best_move_changes += 1;
                        }
                    } else {
                        self.root_moves[rm_idx].score = -VALUE_INFINITE;
                    }
                }
            }

            let inc = i32::from(
                value == best_value
                    && ply + 2 >= self.root_depth
                    && (self.nodes & 14) == 0
                    && !is_win(value.abs() + 1),
            );

            if value + inc > best_value {
                best_value = value;
                if value + inc > alpha {
                    best_move = m;
                    if pv_node && !is_root {
                        let child_len = self.pv_len[ply_usize + 1].min(MAX_PLY_USIZE - 1);
                        self.pv_table[ply_usize][0] = m;
                        for k in 0..child_len {
                            let pm = self.pv_table[ply_usize + 1][k];
                            self.pv_table[ply_usize][1 + k] = pm;
                        }
                        self.pv_len[ply_usize] = 1 + child_len;
                    }
                    if value < beta {
                        if depth > 3 && depth < 11 && !is_decisive(value) {
                            depth -= 3;
                        }
                        alpha = value;
                    } else {
                        self.cutoff_cnt[ply_usize] += i32::from(extension < 2 || pv_node);
                        break;
                    }
                }
            }

            if m != best_move && move_count <= SEARCHEDLIST_CAPACITY {
                if capture {
                    captures_searched.push(m);
                } else {
                    quiets_searched.push(m);
                }
            }
        }

        self.move_count_stack[ply_usize] = move_count as i32;

        if !is_decisive(best_value)
            && best_value > beta
            && alpha != -VALUE_INFINITE
            && !is_decisive(alpha)
        {
            best_value = (best_value * depth + beta) / (depth + 1);
        }

        if move_count == 0 {
            best_value = if excluded_move.is_ok() {
                alpha
            } else {
                mated_in(ply)
            };
        } else if best_move.is_ok() {
            self.update_all_stats(
                pos,
                ply_usize,
                in_check,
                best_move,
                prev_sq,
                &quiets_searched,
                &captures_searched,
                depth + i32::from(!in_check && self.static_eval[ply_usize] <= best_value),
                tt_move,
            );
            if !pv_node {
                stats_update::<TTM_D>(
                    &mut self.hist.ttm,
                    if best_move == tt_move { 799 } else { -863 },
                );
            }
        } else if !prior_capture && prev_sq != SQ_NONE && ply > 0 {
            let mut bonus_scale = -231i32;
            bonus_scale -= self.stat_score[ply_usize - 1] / 73;
            bonus_scale += (62 * depth).min(512);
            bonus_scale += 152 * i32::from(self.move_count_stack[ply_usize - 1] > 13);
            bonus_scale += 76 * i32::from(!in_check && best_value <= self.static_eval[ply_usize] - 166);
            bonus_scale += 163
                * i32::from(
                    !self.in_check_stack[ply_usize - 1]
                        && best_value <= -self.static_eval[ply_usize - 1] - 109,
                );
            bonus_scale = bonus_scale.max(0);
            let scaled_bonus = (148 * depth - 86).min(2188) * bonus_scale;
            let pc = pos.piece_on(prev_sq);
            if pc != NO_PIECE {
                self.update_continuation_histories(
                    ply_usize - 1,
                    self.in_check_stack[ply_usize - 1],
                    pc,
                    prev_sq,
                    scaled_bonus * 192 / 16384,
                );
                if type_of(pc) != PAWN {
                    self.pawn_hist_update(pos, pc, prev_sq, scaled_bonus * 244 / 8192);
                }
            }
            let opp = us.flip().index();
            let pidx = opp * SQUARE_NB * SQUARE_NB + mt_index(prev_move);
            stats_update::<HIST_MAIN_D>(&mut self.hist.main[pidx], scaled_bonus * 216 / 32768);
        } else if prior_capture && prev_sq != SQ_NONE && ply > 0 {
            let idx = self.capture_idx_stack[ply_usize - 1];
            if idx < self.hist.capture.len() {
                stats_update::<HIST_CAPTURE_D>(&mut self.hist.capture[idx], 990);
            }
        }

        if best_value <= alpha && ply > 0 {
            self.tt_pv_stack[ply_usize] =
                self.tt_pv_stack[ply_usize] || self.tt_pv_stack[ply_usize - 1];
        }

        if excluded_move.is_none() && !(is_root && self.pv_idx > 0) {
            let bound = if best_value >= beta {
                BOUND_LOWER
            } else if pv_node && best_move.is_ok() {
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
                pos_key,
                tt_entry,
                best_move,
                best_value,
                unadjusted,
                store_depth,
                bound,
                ply,
                self.tt_pv_stack[ply_usize],
            );
        }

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

impl<'a> Searcher<'a> {
    pub fn init_root_moves(&mut self, pos: &Position) {
        let mut list = MoveList::new();
        movegen::generate(pos, GenType::All, &mut list);
        let filter = &self.limits.searchmoves;
        let mut roots = Vec::new();
        if !filter.is_empty() {
            for &m in filter {
                roots.push(RootMove::new(m));
            }
        } else {
            for &m in list.as_slice() {
                roots.push(RootMove::new(m));
            }
        }
        if !self.is_main && roots.len() > 1 {
            let rot = self.thread_id % roots.len();
            roots.rotate_left(rot);
        }
        self.root_moves = roots;
    }

    fn output_pv(&mut self, pos: &Position, depth: i32) {
        let nodes = self.total_nodes();
        let multi_pv = self.opts.multi_pv.min(self.root_moves.len()).max(1);
        for i in 0..multi_pv {
            let use_previous = self.root_moves[i].score == -VALUE_INFINITE;
            if depth == 1 && use_previous && i > 0 {
                continue;
            }
            let d = if use_previous {
                (depth - 1).max(1)
            } else {
                depth
            };
            let mut v = if use_previous {
                self.root_moves[i].previous_score
            } else {
                self.root_moves[i].uci_score
            };
            if v == -VALUE_INFINITE {
                v = VALUE_ZERO;
            }
            let pv = if use_previous {
                self.root_moves[i].previous_pv.clone()
            } else {
                self.root_moves[i].pv.clone()
            };
            let bound = if use_previous {
                None
            } else if self.root_moves[i].inexact_lower {
                Some("lowerbound")
            } else if self.root_moves[i].inexact_upper {
                Some("upperbound")
            } else {
                None
            };
            let ms = self.limits.start.elapsed().as_millis() as u64;
            let time_ms = ms.max(1);
            let info = SearchInfo {
                depth: d,
                sel_depth: self.root_moves[i].sel_depth,
                multi_pv: i + 1,
                score: v,
                nodes,
                nps: nodes * 1000 / time_ms,
                hashfull: self.tt.hashfull(),
                time_ms,
                pv,
                bound,
            };
            print_info(&info, self.opts.show_wdl, pos, self.opts.score_type);
        }
    }

    pub fn iterate(&mut self, pos: &mut Position) -> Option<(Move, Value)> {
        self.init_root_moves(pos);
        if self.root_moves.is_empty() {
            return None;
        }
        self.init_time(pos);
        self.node_limit = self.limits.nodes;
        self.calls_cnt = 0;
        let root_state = self.net.derive_full_cached(pos, &mut self.acc_cache);
        self.acc_stack[0] = root_state;
        for v in self.acc_valid.iter_mut() {
            *v = 0;
        }
        self.acc_valid[0] = 3;
        self.acc_max_ply = 0;
        let __pt_all = crate::prof::now();
        // lowPlyHistory is refilled at the start of every search.
        for v in self.hist.low_ply.iter_mut() {
            *v = 99;
        }
        // Age main history.
        for v in self.hist.main.iter_mut() {
            *v = (*v as i32 * 747 / 1024) as i16;
        }
        for i in 0..MAX_PLY_USIZE {
            self.static_eval[i] = VALUE_NONE;
            self.move_stack[i] = Move::NONE;
            self.piece_stack[i] = NO_PIECE;
            self.cont_slot_stack[i] = 0;
            self.stat_score[i] = 0;
            self.move_count_stack[i] = 0;
            self.in_check_stack[i] = false;
            self.tt_pv_stack[i] = false;
            self.tt_hit_stack[i] = false;
            self.follow_pv_stack[i] = false;
            self.cutoff_cnt[i] = 0;
            self.reduction_stack[i] = 0;
            self.prior_nmp_fail_high[i] = 0;
            self.excluded_move[i] = Move::NONE;
            self.pv_len[i] = 0;
        }
        self.best_move = self.root_moves[0].mv;
        self.best_value = -VALUE_INFINITE;
        self.best_ponder = Move::NONE;
        self.completed_depth = 0;

        let mut last_best_move_pv: Vec<Move> = Vec::new();
        let mut last_best_move_depth = 0i32;
        let mut last_best_move_score = -VALUE_INFINITE;
        let mut best_value = -VALUE_INFINITE;
        let us = pos.side_to_move;
        let mut time_reduction = 1.0f64;
        let mut tot_best_move_changes = 0.0f64;
        let mut iter_idx = 0usize;
        let multi_pv = self.opts.multi_pv.min(self.root_moves.len()).max(1);
        let mut search_again_counter = 0i32;
        let mut total_effort = 0u64;
        let mut uci_pv_sent = false;
        self.root_depth = 0;
        let max_depth_limit = if self.opts.skill < 20 {
            (1 + (self.opts.skill * 3) / 4).max(1)
        } else {
            MAX_PLY - 1
        };

        while self.root_depth + 1 < MAX_PLY
            && !self.stopped
            && !(self.limits.depth > 0 && self.is_main && self.root_depth >= self.limits.depth)
            && !(self.is_main && self.root_depth >= max_depth_limit)
        {
            self.root_depth += 1;
            let seek_mate_threshold = 750 + 220000 / (self.root_depth * self.root_depth);
            if self.is_main {
                uci_pv_sent = false;
            }
            for i in 0..self.root_moves.len() {
                self.root_moves[i].previous_score = self.root_moves[i].score;
                self.root_moves[i].previous_pv = self.root_moves[i].pv.clone();
                self.root_moves[i].previous_score_exact = i < multi_pv;
            }
            let pv_first = 0usize;
            self.pv_last = self.root_moves.len();
            if !self.increase_depth {
                search_again_counter += 1;
            }

            for pv_idx in 0..multi_pv {
                self.pv_idx = pv_idx;
                self.last_pv = self.root_moves[pv_idx].previous_pv.clone();
                self.sel_depth = 0;
                self.seek_mate = self.root_moves[pv_idx].previous_score != -VALUE_INFINITE
                    && self.root_moves[pv_idx].previous_score.abs() >= seek_mate_threshold;
                let mut delta = 10
                    + (self.thread_id as i32 % 8)
                    + self.root_moves[pv_idx].mean_squared_score.abs() / 39201;
                let avg = self.root_moves[pv_idx].average_score;
                let mut alpha = (avg - delta).max(-VALUE_INFINITE);
                let mut beta = (avg + delta).min(VALUE_INFINITE);
                let mut failed_high_cnt = 0i32;
                loop {
                    let adjusted_depth = (self.root_depth
                        - failed_high_cnt
                        - 3 * (search_again_counter + 1) / 4)
                        .max(1);
                    self.root_delta = beta - alpha;
                    best_value = self.search(pos, alpha, beta, adjusted_depth, 0, true, false, true);
                    let slice = &mut self.root_moves[pv_idx..self.pv_last];
                    slice.sort_by(|a, b| {
                        if a.score != b.score {
                            b.score.cmp(&a.score)
                        } else {
                            b.previous_score.cmp(&a.previous_score)
                        }
                    });
                    if self.stopped {
                        break;
                    }
                    if self.is_main
                        && multi_pv == 1
                        && (best_value <= alpha || best_value >= beta)
                        && self.total_nodes() > 10_000_000
                    {
                        self.output_pv(pos, self.root_depth);
                    }
                    if best_value <= alpha {
                        beta = alpha;
                        alpha = (best_value - delta).max(-VALUE_INFINITE);
                        failed_high_cnt = 0;
                        self.stop_on_ponderhit = false;
                    } else if best_value >= beta {
                        alpha = (beta - delta).max(alpha);
                        beta = (best_value + delta).min(VALUE_INFINITE);
                        failed_high_cnt += 1;
                    } else {
                        break;
                    }
                    delta += 44 * delta / 128;
                }
                if self.stopped && pv_idx > 0 {
                    let cur = &self.root_moves[pv_idx];
                    let prev = &self.root_moves[pv_idx - 1];
                    let need_fix = (is_loss(prev.score) && cur.score < prev.score)
                        || cur.is_exact_loss();
                    if need_fix {
                        let prev_score = prev.score;
                        if self.root_moves[pv_idx].previous_score != -VALUE_INFINITE
                            && self.root_moves[pv_idx].previous_score_exact
                            && self.root_moves[pv_idx].previous_score <= prev_score
                        {
                            self.root_moves[pv_idx].score =
                                self.root_moves[pv_idx].previous_score;
                            self.root_moves[pv_idx].uci_score =
                                self.root_moves[pv_idx].previous_score;
                            self.root_moves[pv_idx].previous_score = -VALUE_INFINITE;
                            let ppv = self.root_moves[pv_idx].previous_pv.clone();
                            self.root_moves[pv_idx].pv = ppv;
                            self.root_moves[pv_idx].unset_inexact();
                        } else {
                            if is_loss(prev_score) {
                                self.root_moves[pv_idx].score = prev_score;
                                self.root_moves[pv_idx].uci_score = prev_score;
                                self.root_moves[pv_idx].previous_score = -VALUE_INFINITE;
                                let mv0 = self.root_moves[pv_idx].mv;
                                self.root_moves[pv_idx].pv = vec![mv0];
                                self.root_moves[pv_idx].inexact_upper = true;
                            } else {
                                self.root_moves[pv_idx].inexact_upper = false;
                            }
                            self.root_moves[pv_idx].inexact_lower =
                                !self.root_moves[pv_idx].inexact_upper;
                        }
                    }
                    for i in (pv_idx + 1)..multi_pv {
                        if self.root_moves[i].is_exact_loss() {
                            self.root_moves[i].inexact_lower = true;
                        }
                    }
                }
                {
                    let slice = &mut self.root_moves[pv_first..pv_idx + 1];
                    slice.sort_by(|a, b| {
                        if a.score != b.score {
                            b.score.cmp(&a.score)
                        } else {
                            b.previous_score.cmp(&a.previous_score)
                        }
                    });
                }
                if self.is_main
                    && !self.stopped
                    && (pv_idx + 1 == multi_pv || self.total_nodes() > 10_000_000)
                {
                    self.output_pv(pos, self.root_depth);
                    uci_pv_sent = pv_idx + 1 == multi_pv;
                }
                if self.is_main && pv_idx == 0 {
                    total_effort = self.nodes;
                }
                if self.stopped {
                    break;
                }
            }

            let forgotten_mate = last_best_move_score != -VALUE_INFINITE
                && is_decisive(last_best_move_score)
                && (self.root_moves[0].score.abs() < last_best_move_score.abs()
                    || self.root_moves[0].is_inexact());
            if !self.stopped {
                if last_best_move_pv.is_empty()
                    || last_best_move_pv[0] != self.root_moves[0].pv[0]
                {
                    last_best_move_depth = self.root_depth;
                }
                if !forgotten_mate {
                    last_best_move_pv = self.root_moves[0].pv.clone();
                    last_best_move_score = self.root_moves[0].score;
                }
            }
            let aborted_loss_search =
                self.stopped && self.pv_idx == 0 && self.root_moves[0].is_exact_loss();
            if aborted_loss_search
                || (self.root_moves[0].score != -VALUE_INFINITE && forgotten_mate)
            {
                if !last_best_move_pv.is_empty() {
                    if let Some(idx) = self
                        .root_moves
                        .iter()
                        .position(|rm| rm.mv == last_best_move_pv[0])
                    {
                        let rm = self.root_moves.remove(idx);
                        self.root_moves.insert(0, rm);
                    }
                    self.root_moves[0].score = last_best_move_score;
                    self.root_moves[0].uci_score = last_best_move_score;
                    self.root_moves[0].pv = last_best_move_pv.clone();
                    self.root_moves[0].unset_inexact();
                    if self.is_main {
                        uci_pv_sent = false;
                    }
                } else if aborted_loss_search {
                    self.root_moves[0].inexact_lower = true;
                }
            }
            if self.limits.mate > 0
                && !self.stopped
                && is_decisive(self.root_moves[0].score)
                && VALUE_MATE - self.root_moves[0].score.abs() <= 2 * self.limits.mate
            {
                self.stopped = true;
            }
            if !self.is_main {
                continue;
            }
            if !self.stopped {
                self.completed_depth = self.root_depth;
            }
            tot_best_move_changes /= 2.0;
            tot_best_move_changes += self.best_move_changes as f64;
            self.best_move_changes = 0;

            if self.limits.use_time_management() && !self.stopped && !self.stop_on_ponderhit {
                let nodes_effort = self.root_moves[0].effort * 100000 / total_effort.max(1);
                let falling_eval = ((16.93
                    + 2.73 * (self.best_previous_average_score - best_value) as f64
                    + 0.8 * (self.iter_value[iter_idx] - best_value) as f64)
                    / 100.0)
                    .clamp(0.610, 1.860);
                time_reduction = interpolate(
                    (self.root_depth - last_best_move_depth) as f64,
                    8.00,
                    17.00,
                    0.670,
                    1.440,
                )
                .clamp(0.670, 1.440);
                let reduction =
                    (2.100 + self.previous_time_reduction) / (2.480 * time_reduction);
                let best_move_instability =
                    0.960 + 1.630 * tot_best_move_changes / self.opts.threads.max(1) as f64;
                let high_best_move_effort =
                    interpolate(nodes_effort as f64, 78000.0, 94000.0, 0.960, 0.740)
                        .clamp(0.740, 0.960);
                let total_time = self.optimum as f64
                    * falling_eval
                    * reduction
                    * best_move_instability
                    * high_best_move_effort;
                if self.root_moves.len() == 1 {
                    self.stopped = true;
                }
                let elapsed = self.elapsed_raw() as f64;
                if elapsed > total_time.min(self.maximum as f64)
                    || self.root_moves[multi_pv - 1].score >= mate_in(3)
                    || self.root_moves[0].score == mated_in(2)
                {
                    if self.opts.ponder {
                        self.stop_on_ponderhit = true;
                    } else {
                        self.stopped = true;
                    }
                } else {
                    self.increase_depth = self.opts.ponder || elapsed <= total_time * 0.26;
                }
            }
            if self.limits.movetime > 0
                && !self.opts.ponder
                && self.elapsed_raw() >= self.limits.movetime
            {
                self.stopped = true;
            }
            self.iter_value[iter_idx] = best_value;
            iter_idx = (iter_idx + 1) & 3;
        }

        if self.is_main {
            crate::prof::add_total(
                crate::prof::ITERATE,
                crate::prof::now().wrapping_sub(__pt_all),
            );
            crate::prof::dump("iterate");
            crate::prof::reset();
        }
        if !self.is_main {
            return None;
        }
        self.previous_time_reduction = time_reduction;

        // Wait for ponderhit/stop if pondering or infinite search at max depth.
        if !self.stopped && (self.opts.ponder || self.limits.infinite) {
            loop {
                if self.stop.load(Ordering::Relaxed) {
                    break;
                }
                if self.opts.ponder && self.ponderhit.load(Ordering::Relaxed) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        self.stopped = true;

        if !uci_pv_sent {
            self.output_pv(pos, self.root_depth);
        }

        // Extract ponder move from TT when the PV has length 1.
        let mut best_ponder = Move::NONE;
        if self.root_moves[0].pv.len() > 1 {
            best_ponder = self.root_moves[0].pv[1];
        } else if self.root_moves[0].pv.len() == 1 && self.root_moves[0].pv[0].is_ok() {
            let m = self.root_moves[0].pv[0];
            pos.do_move(m);
            let mut dummy = VALUE_NONE;
            if !pos.rule_judge(&mut dummy, 1) {
                let k = pos.key();
                if let Some(p) = self.tt.probe(k, 1, pos.rule60_count()) {
                    if p.mv.is_ok() && pos.legal(p.mv) {
                        best_ponder = p.mv;
                        self.root_moves[0].pv.push(p.mv);
                    }
                }
            }
            pos.undo_move(m);
        }
        self.best_move = self.root_moves[0].pv[0];
        self.best_value = self.root_moves[0].score;
        self.best_ponder = best_ponder;

        // Skill level stochastic move selection (after full-strength search).
        if multi_pv == 1 && self.opts.skill < 20 && self.root_moves.len() > 1 {
            let best_score = self.root_moves[0].score;
            if !is_decisive(best_score) {
                let margin = (20 - self.opts.skill) * 12;
                let candidates: Vec<usize> = self
                    .root_moves
                    .iter()
                    .enumerate()
                    .filter(|(_, rm)| {
                        rm.score > -VALUE_INFINITE / 2 && rm.score >= best_score - margin
                    })
                    .map(|(i, _)| i)
                    .collect();
                if candidates.len() > 1 {
                    let mut rng: u64 = pos.key() ^ self.nodes.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    let pick = candidates
                        [(rng.wrapping_mul(2685821657736338717) as usize) % candidates.len()];
                    self.best_move = self.root_moves[pick].mv;
                    self.best_value = self.root_moves[pick].score;
                    self.best_ponder = self.root_moves[pick].pv.get(1).copied().unwrap_or(Move::NONE);
                }
            }
        }
        Some((self.best_move, self.best_value))
    }
}

// -------------------------------------------------------------------------
// UCI info / score formatting
// -------------------------------------------------------------------------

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
    pub result: Arc<Mutex<SearchResult>>,
    pub state_out: Arc<Mutex<Option<Box<SearchState>>>>,
}

pub fn spawn_search(
    tt: Arc<TranspositionTable>,
    net: Arc<Network>,
    root_pos: Position,
    limits: Limits,
    opts: SearchOptions,
    state: Box<SearchState>,
) -> SearchTask {
    let stop = Arc::new(AtomicBool::new(false));
    let ponderhit = Arc::new(AtomicBool::new(false));
    let stop_in = stop.clone();
    let ponderhit_in = ponderhit.clone();
    let result = Arc::new(Mutex::new(SearchResult::default()));
    let result_in = result.clone();
    let state_out: Arc<Mutex<Option<Box<SearchState>>>> = Arc::new(Mutex::new(None));
    let state_slot = state_out.clone();

    let join = std::thread::spawn(move || {
        let threads = opts.threads.max(1);
        let mut state = state;
        state.ensure_threads(threads);
        let shared_nodes: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
        let root_for_helpers = root_pos.clone();
        let stop_after = stop_in.clone();

        let summary = {
            let SearchState { shared, threads: hists } = &mut *state;
            let shared_ref: &SearchShared = shared;
            let mut hist_iter = hists.iter_mut().take(threads);
            let main_hist = hist_iter.next().expect("main history");
            let helper_hists: Vec<&mut ThreadHistories> = hist_iter.collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (idx, h) in helper_hists.into_iter().enumerate() {
                    let tid = idx + 1;
                    let tt = tt.clone();
                    let net = net.clone();
                    let stop = stop_in.clone();
                    let ponderhit = ponderhit_in.clone();
                    let mut pos = root_for_helpers.clone();
                    let mut limits = limits.clone();
                    let mut opts = opts.clone();
                    let shared_nodes_ref = &shared_nodes;
                    limits.movetime = 0;
                    limits.time = [0, 0];
                    limits.inc = [0, 0];
                    opts.multi_pv = 1;
                    handles.push(scope.spawn(move || {
                        let mut s = Searcher::new(
                            &tt,
                            &net,
                            limits,
                            opts,
                            &stop,
                            &ponderhit,
                            false,
                            tid,
                            shared_nodes_ref,
                            shared_ref,
                            h,
                        );
                        let _ = s.iterate(&mut pos);
                        s.publish_nodes();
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
                    &shared_nodes,
                    shared_ref,
                    main_hist,
                );
                let mut pos = root_pos;
                let _ = main.iterate(&mut pos);
                main.publish_nodes();
                stop_after.store(true, Ordering::Relaxed);
                (
                    main.best_move,
                    main.best_ponder,
                    main.completed_depth,
                    main.best_value,
                )
            })
        };

        if let Ok(mut g) = state_slot.lock() {
            *g = Some(state);
        }
        let total_nodes: u64 = shared_nodes
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .sum();
        let (best, ponder, depth, score) = summary;
        if let Ok(mut r) = result_in.lock() {
            *r = SearchResult {
                best_move: best,
                ponder,
                depth,
                score,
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
        state_out,
    }
}

#[cfg(test)]
mod perf_tests {
    use super::*;
    #[test]
    #[ignore]
    fn threat_by_lesser_cost() {
        let mut pos = Position::default();
        pos.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1").unwrap();
        let us = pos.side_to_move();
        let n = 100000;
        let t = std::time::Instant::now();
        let mut acc = 0u128;
        for _ in 0..n {
            let tbl = threat_by_lesser(&pos, us);
            acc ^= tbl[ROOK as usize];
        }
        println!("threat_by_lesser: {:?} per call (acc {})", t.elapsed() / n, acc);
    }
}

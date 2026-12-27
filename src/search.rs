//! Alpha-beta search with iterative deepening, aspiration windows, PVS,
//! quiescence, transposition table and Lazy SMP worker threads.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::eval::nnue::{legacy::AccState, Network};
use crate::eval::scale_evaluation;
use crate::movegen::{self, GenType, MoveList};
use crate::position::Position;
use crate::tt::{TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER};
use crate::types::*;

const MAX_PLY_USIZE: usize = MAX_PLY as usize + 2;

/// Search limits parsed from a `go` command.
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

/// Global options relevant to search.
#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub multi_pv: usize,
    pub move_overhead: i64,
    pub nodestime: i64,
    pub ponder: bool,
    pub show_wdl: bool,
    pub threads: usize,
    pub hash_mb: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            multi_pv: 1,
            move_overhead: 10,
            nodestime: 0,
            ponder: false,
            show_wdl: false,
            threads: 1,
            hash_mb: 16,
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

/// Precomputed late move reduction table.
fn lmr_table() -> &'static [[i8; 64]; 64] {
    static TABLE: OnceLock<[[i8; 64]; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i8; 64]; 64];
        for d in 1..64 {
            for m in 0..64 {
                let v = 0.77 + 0.30 * (d as f64).ln() * (m.max(1) as f64).ln();
                t[d][m] = v.max(1.0).min(63.0) as i8;
            }
        }
        t
    })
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
    pub sel_depth: i32,
    pub stopped: bool,
    pub optimism: [i32; 2],
    pub killers: Vec<[Move; 2]>,
    pub history: Vec<i32>,
    pub counter: Vec<Move>,
    pub pv_table: Vec<[Move; MAX_PLY_USIZE]>,
    pub pv_len: Vec<usize>,
    pub root_moves: Vec<RootMove>,
    pub acc_stack: Vec<AccState>,
    pub optimum: i64,
    pub maximum: i64,
    pub use_nodes_time: bool,
    pub completed_depth: i32,
    pub best_move: Move,
    pub best_value: Value,
    pub ext_count: Vec<i32>,
    pub root_depth: i32,
    pub node_limit: u64,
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
            sel_depth: 0,
            stopped: false,
            optimism: [0, 0],
            killers: vec![[Move::NONE; 2]; MAX_PLY_USIZE],
            history: vec![0i32; 2 * SQUARE_NB * SQUARE_NB],
            counter: vec![Move::NONE; SQUARE_NB * SQUARE_NB],
            pv_table: vec![[Move::NONE; MAX_PLY_USIZE]; MAX_PLY_USIZE],
            pv_len: vec![0usize; MAX_PLY_USIZE],
            root_moves: Vec::new(),
            acc_stack,
            optimum: 0,
            maximum: 0,
            use_nodes_time: false,
            completed_depth: 0,
            best_move: Move::NONE,
            best_value: -VALUE_INFINITE,
            ext_count: vec![0i32; MAX_PLY_USIZE],
            root_depth: 0,
            node_limit: 0,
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
            mtg = (scaled_time as f64 * 0.05) as i64;
            if mtg < 1 {
                mtg = 1;
            }
        }
        let time_left = (limits.time[us] + limits.inc[us] * (mtg - 1)
            - move_overhead * (2 + mtg))
            .max(1);
        let (mut opt_scale, max_scale) = if limits.movestogo == 0 {
            let log_t = (scaled_time as f64 / 1000.0).log10();
            let opt_const = (0.0034013 + 0.00020657 * log_t).min(0.004536);
            let max_const = (3.7803 + 2.8003 * log_t).max(2.5470);
            let original_time_adjust =
                (0.3356 * (time_left as f64).log10() - 0.4903).max(0.0);
            let opt = (0.017244
                + (ply as f64 + 2.71111).powf(0.43433) * opt_const)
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
    fn check_time(&mut self) {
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
        // While pondering, time does not trigger a stop until `ponderhit`.
        if self.limits.ponder && !self.ponderhit.load(Ordering::Relaxed) {
            return;
        }
        if self.maximum > 0 && self.maximum < i64::MAX / 8 {
            if self.elapsed_raw() >= self.maximum {
                self.stopped = true;
            }
        }
    }

    // ---------------------------------------------------------------------
    // Evaluation helpers
    // ---------------------------------------------------------------------

    #[inline]
    fn evaluate(&self, pos: &Position, ply: usize) -> Value {
        let raw = self.net.evaluate_state(&self.acc_stack[ply], pos);
        scale_evaluation(raw, self.optimism[pos.side_to_move.index()], pos)
    }

    #[inline]
    fn derive_child_acc(&mut self, pos: &Position, parent_ply: usize) {
        let child = self.net.derive_incremental(&self.acc_stack[parent_ply], pos);
        self.acc_stack[parent_ply + 1] = child;
    }

    // ---------------------------------------------------------------------
    // Move ordering
    // ---------------------------------------------------------------------

    #[inline]
    fn history_index(&self, color: Color, m: Move) -> usize {
        ((color as usize) * SQUARE_NB + m.from_sq()) * SQUARE_NB + m.to_sq()
    }

    fn score_move(
        &self,
        pos: &Position,
        m: Move,
        tt_move: Move,
        ply: i32,
        prev_move: Move,
    ) -> i32 {
        if m == tt_move {
            return 2_000_000;
        }
        let captured = pos.piece_on(m.to_sq());
        let moved = pos.piece_on(m.from_sq());
        if captured != NO_PIECE {
            let victim = PIECE_VALUE[captured as usize];
            let attacker = PIECE_VALUE[moved as usize];
            // Prefer captures of valuable pieces by cheap pieces; simple SEE check.
            let gain = if pos.see_ge(m, 0) { 1_000_000 } else { 0 };
            return gain + 100_000 + victim * 16 - attacker;
        }
        let k = &self.killers[ply as usize];
        if m == k[0] {
            return 90_000;
        }
        if m == k[1] {
            return 80_000;
        }
        let counter_idx = prev_move.from_sq() * SQUARE_NB + prev_move.to_sq();
        if prev_move.is_ok() && self.counter[counter_idx] == m {
            return 70_000;
        }
        60_000 + self.history[self.history_index(pos.side_to_move, m)]
    }

    fn pick_next(
        &self,
        pos: &Position,
        moves: &mut MoveList,
        scores: &mut [i32; MAX_MOVES],
        idx: usize,
        tt_move: Move,
        ply: i32,
        prev_move: Move,
    ) -> Move {
        // Lazily score moves on first use (simple selection sort).
        if scores[idx] == i32::MIN {
            let m = moves.moves[idx];
            scores[idx] = self.score_move(pos, m, tt_move, ply, prev_move);
        }
        let mut best = idx;
        for j in (idx + 1)..moves.len() {
            if scores[j] == i32::MIN {
                let m = moves.moves[j];
                scores[j] = self.score_move(pos, m, tt_move, ply, prev_move);
            }
            if scores[j] > scores[best] {
                best = j;
            }
        }
        if best != idx {
            moves.moves.swap(idx, best);
            scores.swap(idx, best);
        }
        moves.moves[idx]
    }

    fn update_quiet_stats(&mut self, pos: &Position, m: Move, ply: i32, prev_move: Move, depth: i32) {
        let k = &mut self.killers[ply as usize];
        if k[0] != m {
            k[1] = k[0];
            k[0] = m;
        }
        if prev_move.is_ok() {
            let counter_idx = prev_move.from_sq() * SQUARE_NB + prev_move.to_sq();
            self.counter[counter_idx] = m;
        }
        let idx = self.history_index(pos.side_to_move, m);
        let bonus = (depth * depth).min(400);
        let h = self.history[idx];
        self.history[idx] = h + bonus - h * bonus / 8192;
    }

    fn update_quiet_stats_bad(&mut self, pos: &Position, m: Move, depth: i32) {
        let idx = self.history_index(pos.side_to_move, m);
        let malus = (depth * depth).min(400);
        let h = self.history[idx];
        self.history[idx] = h - malus - h * malus / 8192;
    }

    // ---------------------------------------------------------------------
    // Quiescence search
    // ---------------------------------------------------------------------

    fn qsearch(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        beta: Value,
        ply: i32,
        is_pv: bool,
    ) -> Value {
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
            return self.evaluate(pos, ply as usize);
        }
        if ply > self.sel_depth {
            self.sel_depth = ply;
        }

        let mut rule_result = VALUE_DRAW;
        if pos.rule_judge(&mut rule_result, ply) {
            return rule_result;
        }

        let in_check = pos.checkers() != 0;

        let static_eval = if !in_check {
            let e = self.evaluate(pos, ply as usize);
            if e >= beta {
                return e;
            }
            if e > alpha {
                alpha = e;
            }
            e
        } else {
            VALUE_NONE
        };

        let mut moves = MoveList::new();
        if in_check {
            movegen::generate(pos, GenType::All, &mut moves);
        } else {
            movegen::generate(pos, GenType::Captures, &mut moves);
        }
        if moves.is_empty() {
            if in_check {
                return mated_in(ply);
            }
            return static_eval;
        }

        let mut scores = [i32::MIN; MAX_MOVES];
        let mut best_value = -VALUE_INFINITE;
        let mut best_move = Move::NONE;
        let tt_move = self
            .tt
            .probe(pos.key(), ply, pos.rule60_count())
            .map(|p| p.mv)
            .unwrap_or(Move::NONE);
        let prev_move = if ply > 0 { self.pv_table[(ply - 1) as usize][0] } else { Move::NONE };
        let _ = prev_move;

        let mut move_count = 0usize;
        for idx in 0..moves.len() {
            let m = self.pick_next(pos, &mut moves, &mut scores, idx, tt_move, ply, Move::NONE);
            move_count += 1;

            if !in_check {
                // Delta pruning.
                let captured = pos.piece_on(m.to_sq());
                let delta = PIECE_VALUE[captured as usize] + 200;
                if static_eval + delta < alpha {
                    continue;
                }
            }

            let gives_check = pos.gives_check(m);
            pos.do_move_with_check(m, gives_check);
            self.derive_child_acc(pos, ply as usize);
            let score = -self.qsearch(pos, -beta, -alpha, ply + 1, is_pv);
            pos.undo_move(m);

            if self.stopped {
                return 0;
            }
            if score > best_value {
                best_value = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
            let _ = move_count;
            let _ = best_move;
        }

        if best_value == -VALUE_INFINITE {
            if in_check {
                return mated_in(ply);
            }
            return static_eval;
        }
        best_value
    }

    // ---------------------------------------------------------------------
    // Main alpha-beta search
    // ---------------------------------------------------------------------

    fn search(
        &mut self,
        pos: &mut Position,
        mut alpha: Value,
        mut beta: Value,
        mut depth: i32,
        ply: i32,
        is_pv: bool,
        prev_move: Move,
    ) -> Value {
        self.pv_len[ply as usize] = 0;
        if self.stopped {
            return 0;
        }

        // Check extension at node entry, bounded along the path to avoid
        // infinite check sequences.
        let in_check = pos.checkers() != 0;
        if ply > 0 {
            let prev_ext = self.ext_count[(ply - 1) as usize];
            let ext = if in_check && prev_ext < 8 { 1 } else { 0 };
            depth += ext;
            self.ext_count[ply as usize] = prev_ext + ext;
        }

        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply, is_pv);
        }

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
            return self.evaluate(pos, ply as usize);
        }
        if ply > self.sel_depth {
            self.sel_depth = ply;
        }

        // Mate distance pruning.
        alpha = alpha.max(mated_in(ply));
        beta = beta.min(mate_in(ply + 1));
        if alpha >= beta {
            return alpha;
        }

        // Rule adjudication (repetition, chases, 60-move, insufficient material)
        // happens before any TT cutoff so that draw results are always authoritative.
        let mut rule_result = VALUE_DRAW;
        if pos.rule_judge(&mut rule_result, ply) {
            return rule_result;
        }

        let key = pos.key();
        let rule60 = pos.rule60_count();
        let tt_probe = self.tt.probe(key, ply, rule60);
        let mut tt_move = Move::NONE;
        let mut tt_value_cut: Option<Value> = None;
        let mut tt_eval = VALUE_NONE;
        if let Some(p) = tt_probe {
            tt_move = p.mv;
            if p.had_entry {
                tt_eval = p.eval;
            }
            if !is_pv && p.depth >= depth {
                match p.bound {
                    BOUND_EXACT => tt_value_cut = Some(p.value),
                    BOUND_LOWER if p.value >= beta => tt_value_cut = Some(p.value),
                    BOUND_UPPER if p.value <= alpha => tt_value_cut = Some(p.value),
                    _ => {}
                }
            }
        }
        if let Some(v) = tt_value_cut {
            return v;
        }

        let static_eval = if in_check {
            VALUE_NONE
        } else if tt_eval != VALUE_NONE {
            tt_eval
        } else {
            self.evaluate(pos, ply as usize)
        };

        let improving = !in_check && ply >= 2 && static_eval > {
            // compare with static eval two plies ago is not tracked; treat as improving
            VALUE_NONE
        };
        let _ = improving;

        // Reverse futility pruning (static null move).
        if !is_pv && !in_check && depth <= 8 && static_eval != VALUE_NONE {
            let margin = 120 * depth;
            if static_eval - margin >= beta && static_eval < VALUE_MATE_IN_MAX_PLY {
                return static_eval;
            }
        }

        // Null move pruning.
        if !is_pv
            && !in_check
            && depth >= 2
            && static_eval >= beta
            && static_eval < VALUE_MATE_IN_MAX_PLY
            && pos.total_major_material() > 0
            && pos.pieces_color(pos.side_to_move) & !pos.pieces_color_type(pos.side_to_move, KING) != 0
        {
            let r = 3 + depth / 6;
            pos.do_null_move();
            self.acc_stack[(ply + 1) as usize] = self.acc_stack[ply as usize].clone();
            let score = -self.search(
                pos,
                -beta,
                -beta + 1,
                depth - r - 1,
                ply + 1,
                false,
                Move::NULL,
            );
            pos.undo_null_move();
            if self.stopped {
                return 0;
            }
            if score >= beta {
                // Do not return mate scores from null move search.
                return if score >= VALUE_MATE_IN_MAX_PLY { beta } else { score };
            }
        }

        // Internal iterative reduction for PV nodes without a TT move.
        let mut moves = MoveList::new();
        movegen::generate(pos, GenType::All, &mut moves);
        if moves.is_empty() {
            // No legal move: loss (mate or stalemate in Xiangqi) regardless of check.
            return mated_in(ply);
        }

        let mut scores = [i32::MIN; MAX_MOVES];
        let mut best_value = -VALUE_INFINITE;
        let mut best_move = Move::NONE;
        let mut best_pv: Vec<Move> = Vec::new();
        let mut move_count = 0usize;
        let mut quiets_tried: Vec<Move> = Vec::new();
        let orig_alpha = alpha;

        for idx in 0..moves.len() {
            let m = self.pick_next(pos, &mut moves, &mut scores, idx, tt_move, ply, prev_move);
            let is_capture = pos.capture(m);
            let gives_check = if is_capture || pos.gives_check(m) { pos.gives_check(m) } else { false };
            move_count += 1;

            // Futility pruning for quiet moves at low depth.
            if !is_pv
                && !in_check
                && depth <= 4
                && !is_capture
                && !gives_check
                && static_eval != VALUE_NONE
                && static_eval <= alpha - 100 * depth
                && move_count > 1
            {
                continue;
            }

            let new_depth = depth - 1;

            pos.do_move_with_check(m, gives_check);
            self.derive_child_acc(pos, ply as usize);
            let mut score;
            if move_count == 1 {
                score = -self.search(
                    pos,
                    -beta,
                    -alpha,
                    new_depth,
                    ply + 1,
                    is_pv,
                    m,
                );
            } else {
                // Late move reduction for quiet moves.
                let mut r = 0;
                if depth >= 3 && move_count >= 3 && !is_capture && !gives_check && !in_check {
                    r = lmr_table()[depth.min(63) as usize][(move_count - 1).min(63) as usize] as i32;
                    // Less reduction for PV nodes.
                    if is_pv && r > 0 {
                        r -= 1;
                    }
                    r = r.clamp(0, new_depth.max(0));
                }
                score = -self.search(
                    pos,
                    -alpha - 1,
                    -alpha,
                    new_depth - r,
                    ply + 1,
                    false,
                    m,
                );
                if score > alpha && (r > 0 || is_pv) && score < beta {
                    score = -self.search(
                        pos,
                        -beta,
                        -alpha,
                        new_depth,
                        ply + 1,
                        is_pv,
                        m,
                    );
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
                        best_pv.clear();
                        best_pv.push(m);
                        let child_len = self.pv_len[(ply + 1) as usize];
                        for i in 0..child_len {
                            best_pv.push(self.pv_table[(ply + 1) as usize][i]);
                        }
                    }
                    if score >= beta {
                        if !is_capture {
                            self.update_quiet_stats(pos, m, ply, prev_move, depth);
                        }
                        break;
                    }
                }
            }
            if !is_capture {
                quiets_tried.push(m);
            }
        }

        // Penalize quiet moves tried that did not cause a cutoff.
        for &q in &quiets_tried {
            if q != best_move {
                self.update_quiet_stats_bad(pos, q, depth);
            }
        }

        let bound = if best_value >= beta {
            BOUND_LOWER
        } else if best_value > orig_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        let store_eval = if in_check { VALUE_NONE } else { static_eval };
        self.tt.store(
            key,
            best_move,
            best_value,
            store_eval,
            depth,
            bound,
            ply,
            is_pv,
        );

        if is_pv {
            self.pv_table[ply as usize][0] = best_move;
            let n = best_pv.len().min(MAX_PLY_USIZE);
            for i in 0..n {
                self.pv_table[ply as usize][i] = best_pv[i];
            }
            self.pv_len[ply as usize] = n;
        }

        best_value
    }

    // ---------------------------------------------------------------------
    // Root search
    // ---------------------------------------------------------------------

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

        for i in first_idx..n {
            if self.stopped {
                break;
            }
            let mv = self.root_moves[i].mv;
            let gives_check = pos.gives_check(mv);
            self.ext_count[0] = 0;
            pos.do_move_with_check(mv, gives_check);
            let child = self.net.derive_incremental(&self.acc_stack[0], pos);
            self.acc_stack[1] = child;

            let score;
            if i == first_idx {
                score = -self.search(pos, -beta, -alpha, depth - 1, 1, true, mv);
            } else {
                let mut r = 0;
                if depth >= 3 && i - first_idx >= 2 && !gives_check {
                    r = lmr_table()[depth.min(63) as usize][(i - first_idx + 1).min(63) as usize]
                        as i32;
                    r = r.min((depth - 1).max(0));
                }
                let mut sc = -self.search(pos, -alpha - 1, -alpha, depth - 1 - r, 1, false, mv);
                if sc > alpha && sc < beta {
                    if r > 0 {
                        sc = -self.search(pos, -alpha - 1, -alpha, depth - 1, 1, false, mv);
                    }
                    if sc > alpha && sc < beta {
                        sc = -self.search(pos, -beta, -alpha, depth - 1, 1, true, mv);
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
        self.root_moves = roots;
    }

    /// Iterative deepening for the main (or helper) thread. Returns `None` if no legal moves.
    pub fn iterate(&mut self, pos: &mut Position) -> Option<(Move, Value)> {
        self.init_root_moves(pos);
        if self.root_moves.is_empty() {
            return None;
        }
        self.init_time(pos);
        self.node_limit = self.limits.nodes;
        self.acc_stack[0] = self.net.derive_full(pos);
        self.best_move = self.root_moves[0].mv;
        self.best_value = -VALUE_INFINITE;

        let max_depth = if self.limits.depth > 0 {
            self.limits.depth.min(MAX_PLY - 2)
        } else {
            MAX_PLY - 2
        };
        let multi_pv = self.opts.multi_pv.min(self.root_moves.len()).max(1);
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
                    value = self.root_search(pos, alpha, beta, depth, pv_idx);
                    if self.stopped {
                        break;
                    }
                    if value <= alpha && alpha > -VALUE_INFINITE {
                        beta = alpha;
                        alpha = (value - delta_w).max(-VALUE_INFINITE);
                        delta_w += 24 * delta_w / 128;
                    } else if value >= beta && beta < VALUE_INFINITE {
                        alpha = beta;
                        beta = (value + delta_w).min(VALUE_INFINITE);
                        delta_w += 24 * delta_w / 128;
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
                    let best = &self.root_moves[pv_idx];
                    let info = SearchInfo {
                        depth,
                        sel_depth: self.sel_depth,
                        multi_pv: pv_idx + 1,
                        score: best.score,
                        nodes: self.nodes,
                        nps: self.nps(),
                        hashfull: self.tt.hashfull(),
                        time_ms: self.limits.start.elapsed().as_millis() as u64,
                        pv: best.pv.clone(),
                        bound: None,
                    };
                    print_info(&info, self.opts.show_wdl, pos);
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
                    && elapsed > self.optimum * 55 / 100
                    && depth >= 3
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
        self.best_move = self.root_moves[0].mv;
        self.best_value = self.root_moves[0].score;
        Some((self.best_move, self.best_value))
    }

    fn nps(&self) -> u64 {
        let ms = self.limits.start.elapsed().as_millis() as u64;
        if ms == 0 {
            self.nodes
        } else {
            self.nodes * 1000 / ms
        }
    }
}

// -------------------------------------------------------------------------
// UCI info / score formatting
// -------------------------------------------------------------------------

pub fn format_score(v: Value, pos: &Position) -> String {
    if is_decent_mate(v) {
        let plies = VALUE_MATE - v;
        let m = plies / 2 + plies % 2;
        format!("mate {}", m)
    } else if is_decent_mate(-v) {
        let plies = VALUE_MATE + v;
        let m = plies / 2;
        format!("mate -{}", m)
    } else {
        format!("cp {}", to_cp(v, pos))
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

pub fn print_info(info: &SearchInfo, show_wdl: bool, pos: &Position) {
    let mut s = format!(
        "info depth {} seldepth {} multipv {} score {}",
        info.depth,
        info.sel_depth,
        info.multi_pv,
        format_score(info.score, pos)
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

        // Helper threads (Lazy SMP): iterative deepening with shared TT, silent.
        for tid in 1..threads {
            let tt = tt.clone();
            let net = net.clone();
            let stop = stop_in.clone();
            let ponderhit = ponderhit_in.clone();
            let mut pos = root_for_helpers.clone();
            let mut limits = limits.clone();
            let mut opts = opts.clone();
            limits.movetime = 0;
            limits.time = [0, 0];
            limits.inc = [0, 0];
            opts.multi_pv = 1;
            handles.push(std::thread::spawn(move || {
                let mut s = Searcher::new(&tt, &net, limits, opts, &stop, &ponderhit, false, tid);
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
        if let Ok(mut r) = result_in.lock() {
            *r = SearchResult {
                best_move: best,
                depth: main.completed_depth,
                score: main.best_value,
                nodes: main.nodes,
            };
        }
        if best.is_none() {
            println!("bestmove 0000");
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

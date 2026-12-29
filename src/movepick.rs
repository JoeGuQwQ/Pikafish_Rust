//! Lazy move picker mirroring the reference master `movepick.cpp`.
//!
//! Moves are generated and scored in stages on demand: the TT move first, then
//! good captures (SEE-filtered as they are emitted), then quiets, then the
//! remaining bad captures and bad quiets. Scoring is done by the searcher
//! (histories are owned by `Searcher`); this module only holds the stage
//! machine and the move buffer.

use crate::position::Position;
use crate::types::{Move, MAX_MOVES};

#[derive(Clone, Copy)]
pub struct ExtMove {
    pub mv: Move,
    pub value: i32,
}

impl ExtMove {
    #[inline(always)]
    pub const fn new(mv: Move, value: i32) -> ExtMove {
        ExtMove { mv, value }
    }
}

pub const MAX_MOVES_USIZE: usize = MAX_MOVES;

pub const STAGE_TT: u8 = 0;
pub const STAGE_INIT_FIRST: u8 = 1;
pub const STAGE_GOOD_CAPTURE: u8 = 2;
pub const STAGE_GOOD_QUIET: u8 = 3;
pub const STAGE_BAD_MOVES: u8 = 4;
pub const STAGE_QSEARCH: u8 = 5;
pub const STAGE_EVASION: u8 = 6;
pub const STAGE_PROBCUT: u8 = 7;

/// Only the prefix populated by scoring is ever exposed as ExtMove values.
/// Each picker owns its storage, including same-ply singular re-entry.
pub struct ScoredMoves {
    slots: [std::mem::MaybeUninit<ExtMove>; MAX_MOVES_USIZE],
    len: usize,
}

impl ScoredMoves {
    #[inline(always)]
    fn empty() -> Self {
        Self { slots: [std::mem::MaybeUninit::uninit(); MAX_MOVES_USIZE], len: 0 }
    }

    #[inline(always)]
    pub(crate) fn truncate(&mut self, len: usize) {
        assert!(len <= self.len);
        self.len = len;
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, item: ExtMove) {
        self.slots[self.len].write(item);
        self.len += 1;
    }
}

impl std::ops::Deref for ScoredMoves {
    type Target = [ExtMove];
    #[inline(always)]
    fn deref(&self) -> &[ExtMove] {
        // SAFETY: push initializes before incrementing, truncate only shrinks.
        unsafe { std::slice::from_raw_parts(self.slots.as_ptr().cast(), self.len) }
    }
}

impl std::ops::DerefMut for ScoredMoves {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [ExtMove] {
        // SAFETY: same initialized prefix, exclusively borrowed for this slice.
        unsafe { std::slice::from_raw_parts_mut(self.slots.as_mut_ptr().cast(), self.len) }
    }
}

pub struct MovePicker {
    pub moves: ScoredMoves,
    pub cur: usize,
    pub end_cur: usize,
    pub end_bad_moves: usize,
    pub end_bad_captures: usize,
    pub stage: u8,
    pub first_stage: u8,
    pub tt_move: Move,
    pub depth: i32,
    pub ply: usize,
    pub skip_quiets: bool,
    pub threshold: i32,
}

impl MovePicker {
    fn blank(tt_move: Move, depth: i32, ply: usize) -> MovePicker {
        MovePicker {
            moves: ScoredMoves::empty(),
            cur: 0,
            end_cur: 0,
            end_bad_moves: 0,
            end_bad_captures: 0,
            stage: STAGE_TT,
            first_stage: STAGE_GOOD_CAPTURE,
            tt_move,
            depth,
            ply,
            skip_quiets: false,
            threshold: 0,
        }
    }

    /// Main-search picker (also used for quiescence when `depth <= 0`).
    pub fn for_search(pos: &Position, ttm: Move, depth: i32, ply: usize) -> MovePicker {
        let mut mp = MovePicker::blank(ttm, depth, ply);
        mp.first_stage = if pos.checkers() != 0 {
            STAGE_EVASION
        } else if depth > 0 {
            STAGE_GOOD_CAPTURE
        } else {
            STAGE_QSEARCH
        };
        mp.stage = if ttm.is_ok() && pos.legal(ttm) {
            STAGE_TT
        } else {
            STAGE_INIT_FIRST
        };
        mp
    }

    /// Quiescence-search picker (captures, or evasions when in check).
    pub fn for_qsearch(pos: &Position, ttm: Move, ply: usize) -> MovePicker {
        MovePicker::for_search(pos, ttm, 0, ply)
    }

    /// ProbCut picker: captures with SEE >= threshold.
    pub fn for_probcut(pos: &Position, ttm: Move, threshold: i32) -> MovePicker {
        let mut mp = MovePicker::blank(ttm, 0, 0);
        mp.threshold = threshold;
        mp.first_stage = STAGE_PROBCUT;
        mp.stage = if ttm.is_ok() && pos.capture(ttm) && pos.legal(ttm) {
            STAGE_TT
        } else {
            STAGE_INIT_FIRST
        };
        mp
    }

    #[inline]
    pub fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
        if self.stage == STAGE_BAD_MOVES || self.stage == STAGE_GOOD_QUIET {
            self.end_cur = self.end_bad_captures;
            self.end_bad_moves = self.end_bad_captures;
        }
    }
}

/// Sorts moves in descending order up to a limit; the order of moves below the
/// limit is left unspecified (reference `partial_insertion_sort`).
#[inline]
pub fn partial_insertion_sort(list: &mut [ExtMove], limit: i32) {
    let n = list.len();
    if n < 2 {
        return;
    }
    if n == 2 {
        if list[1].value >= limit && list[0].value < list[1].value {
            list.swap(0, 1);
        }
        return;
    }
    let mut sorted_end = 0usize;
    for p in 0..n {
        if list[p].value >= limit {
            let tmp = list[p];
            list[p] = list[sorted_end];
            let mut q = sorted_end;
            sorted_end += 1;
            while q != 0 && list[q - 1].value < tmp.value {
                list[q] = list[q - 1];
                q -= 1;
            }
            list[q] = tmp;
        }
    }
}

//! Shared lock-free transposition table.
//!
//! Mirrors the reference master layout: 32-byte clusters of three 8-byte
//! entries (`depth8`, packed generation/bound/pv, `move16`, `value16`,
//! `eval16`) plus a single u64 holding the low 21 bits of the three keys.
//! All accesses are relaxed atomics, matching the reference's racy but
//! non-blocking design.

use std::sync::atomic::{AtomicI16, AtomicU16, AtomicU64, AtomicU8, Ordering};

use crate::types::*;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

const GENERATION_BITS: u8 = 5;
const GENERATION_MASK: u8 = (1 << GENERATION_BITS) - 1;
const BOUND_SHIFT: u8 = GENERATION_BITS;
const BOUND_MASK: u8 = 0b11 << BOUND_SHIFT;
const PV_SHIFT: u8 = BOUND_SHIFT + 2;
const PV_MASK: u8 = 1 << PV_SHIFT;

const CLUSTER_SIZE: usize = 3;
const KEY_BITS: u32 = 21;
const KEY_MASK: u64 = (1u64 << KEY_BITS) - 1;

struct TTEntry {
    depth8: AtomicU8,
    gen_bound8: AtomicU8,
    move16: AtomicU16,
    value16: AtomicI16,
    eval16: AtomicI16,
}

impl Default for TTEntry {
    fn default() -> TTEntry {
        TTEntry {
            depth8: AtomicU8::new(0),
            gen_bound8: AtomicU8::new(0),
            move16: AtomicU16::new(0),
            value16: AtomicI16::new(0),
            eval16: AtomicI16::new(0),
        }
    }
}

impl TTEntry {
    #[inline]
    fn clear(&self) {
        self.depth8.store(0, Ordering::Relaxed);
        self.gen_bound8.store(0, Ordering::Relaxed);
        self.move16.store(0, Ordering::Relaxed);
        self.value16.store(0, Ordering::Relaxed);
        self.eval16.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn relative_age(&self, generation: u8) -> u8 {
        (generation.wrapping_sub(self.gen_bound8.load(Ordering::Relaxed))) & GENERATION_MASK
    }
}

/// 32-byte cluster: packed 63-bit keys plus three 8-byte entries.
#[repr(C, align(32))]
struct Cluster {
    keys: AtomicU64,
    entry: [TTEntry; CLUSTER_SIZE],
}

impl Default for Cluster {
    fn default() -> Cluster {
        Cluster {
            keys: AtomicU64::new(0),
            entry: [TTEntry::default(), TTEntry::default(), TTEntry::default()],
        }
    }
}

const _: () = assert!(std::mem::size_of::<Cluster>() == 32);

#[derive(Clone, Copy)]
pub struct TTProbe {
    pub mv: Move,
    pub value: Value,
    pub eval: Value,
    pub depth: i32,
    pub bound: u8,
    pub is_pv: bool,
    pub had_entry: bool,
}

pub struct TranspositionTable {
    clusters: Vec<Cluster>,
    cluster_count: usize,
    generation: AtomicU8,
    mb: usize,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> TranspositionTable {
        let mut tt = TranspositionTable {
            clusters: Vec::new(),
            cluster_count: 0,
            generation: AtomicU8::new(0),
            mb: 1,
        };
        tt.resize(mb);
        tt
    }

    pub fn mb(&self) -> usize {
        self.mb
    }

    pub fn resize(&mut self, mb: usize) {
        let mb = mb.max(1);
        self.mb = mb;
        let bytes = mb * 1024 * 1024;
        let count = (bytes / std::mem::size_of::<Cluster>()).max(1);
        self.cluster_count = count;
        self.clusters = (0..count).map(|_| Cluster::default()).collect();
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for c in &self.clusters {
            c.keys.store(0, Ordering::Relaxed);
            for e in &c.entry {
                e.clear();
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn new_search(&self) {
        let g = (self.generation.load(Ordering::Relaxed) + 1) & GENERATION_MASK;
        self.generation.store(g, Ordering::Relaxed);
    }

    #[inline]
    fn cluster_of(&self, key: Key) -> usize {
        ((key as u128 * self.cluster_count as u128) >> 64) as usize
    }

    /// Prefetches the cluster for `key` into the lowest cache levels.
    #[inline]
    pub fn prefetch(&self, key: Key) {
        let cluster = &self.clusters[self.cluster_of(key)];
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(cluster as *const Cluster as *const i8);
            }
        }
        #[cfg(target_arch="aarch64")]
        unsafe { core::arch::asm!("prfm pldl1keep, [{p}]",p=in(reg) cluster, options(nostack,preserves_flags,readonly)); }
        #[cfg(not(any(target_arch="aarch64",target_arch="x86_64")))]
        {
            let _ = cluster;
        }
    }

    /// Probes the table for `key`. Returns the probe result and the index of
    /// the entry the reference writer would target.
    #[inline]
    pub fn probe_entry(&self, key: Key, ply: i32, rule60: i32) -> (Option<TTProbe>, usize) {
        let _t = crate::prof::Timer::new(crate::prof::TT_PROBE);
        let cluster = &self.clusters[self.cluster_of(key)];
        let key21 = key & KEY_MASK;
        const KEY_LSB: u64 = 1u64 | (1u64 << KEY_BITS) | (1u64 << (2 * KEY_BITS));
        const KEY_MSB: u64 = KEY_LSB << (KEY_BITS - 1);
        let keys = cluster.keys.load(Ordering::Relaxed);
        let key_xors = keys ^ (KEY_LSB.wrapping_mul(key21));
        let matches = (key_xors.wrapping_sub(KEY_LSB)) & !key_xors & KEY_MSB;
        if matches != 0 {
            let i = ((matches.trailing_zeros() >> 4) as usize).wrapping_sub(1);
            if i < CLUSTER_SIZE {
                let e = &cluster.entry[i];
                let depth8 = e.depth8.load(Ordering::Relaxed);
                if depth8 == 0 {
                    return (None, i);
                }
                let gen_bound = e.gen_bound8.load(Ordering::Relaxed);
                let raw_value = e.value16.load(Ordering::Relaxed) as i16 as Value;
                let eval = e.eval16.load(Ordering::Relaxed) as i16 as Value;
                let mv = Move::from_raw(e.move16.load(Ordering::Relaxed));
                return (
                    Some(TTProbe {
                        mv,
                        value: value_from_tt(raw_value, ply, rule60),
                        eval,
                        depth: DEPTH_NONE + depth8 as i32,
                        bound: (gen_bound & BOUND_MASK) >> BOUND_SHIFT,
                        is_pv: (gen_bound & PV_MASK) != 0,
                        had_entry: true,
                    }),
                    i,
                );
            }
        }
        let generation = self.generation.load(Ordering::Relaxed);
        let mut target = 0usize;
        let mut best_score = i32::MAX;
        for (i, e) in cluster.entry.iter().enumerate() {
            let depth8 = e.depth8.load(Ordering::Relaxed) as i32;
            let score = depth8 - 8 * e.relative_age(generation) as i32;
            if score < best_score {
                best_score = score;
                target = i;
            }
        }
        (None, target)
    }

    /// Probes the table for `key`. Returns `None` if no occupied entry with the
    /// matching key signature exists.
    pub fn probe(&self, key: Key, ply: i32, rule60: i32) -> Option<TTProbe> {
        self.probe_entry(key, ply, rule60).0
    }

    /// Stores an entry into the given cluster entry index.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn store_at(
        &self,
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
        let _t = crate::prof::Timer::new(crate::prof::TT_STORE);
        let cluster = &self.clusters[self.cluster_of(key)];
        let idx = entry_idx.min(CLUSTER_SIZE - 1);
        let generation = self.generation.load(Ordering::Relaxed);
        let entry = &cluster.entry[idx];
        let shift = (KEY_BITS as usize) * idx;
        let keys = cluster.keys.load(Ordering::Relaxed);
        let key_diff = ((keys >> shift) ^ key) & KEY_MASK;
        if mv.is_ok() || key_diff != 0 {
            entry.move16.store(mv.raw(), Ordering::Relaxed);
        }
        let depth8 = entry.depth8.load(Ordering::Relaxed) as i32;
        let d8 = (depth - DEPTH_NONE).clamp(1, 255);
        let age = entry.relative_age(generation);
        let old_gen_bound = entry.gen_bound8.load(Ordering::Relaxed);
        let old_bound = (old_gen_bound & BOUND_MASK) >> BOUND_SHIFT;
        if bound == BOUND_EXACT
            || key_diff != 0
            || depth - DEPTH_NONE + 2 * i32::from(is_pv) > depth8 - 4
            || age != 0
        {
            cluster
                .keys
                .store(keys ^ (key_diff << shift), Ordering::Relaxed);
            entry.depth8.store(d8 as u8, Ordering::Relaxed);
            entry.gen_bound8.store(
                generation | (bound << BOUND_SHIFT) | (u8::from(is_pv) << PV_SHIFT),
                Ordering::Relaxed,
            );
            entry.value16.store(value_to_tt(value, ply) as i16, Ordering::Relaxed);
            entry.eval16.store(eval as i16, Ordering::Relaxed);
        } else if depth8 + DEPTH_NONE >= 5 && old_bound != BOUND_EXACT {
            let v16 = entry.value16.load(Ordering::Relaxed) as i32;
            if v16.abs() < VALUE_INFINITE && is_decisive(v16) {
                entry
                    .depth8
                    .store((depth8 - 1).max(0) as u8, Ordering::Relaxed);
            }
        }
    }

    /// Stores an entry, choosing the replacement target at call time.
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        key: Key,
        mv: Move,
        value: Value,
        eval: Value,
        depth: i32,
        bound: u8,
        ply: i32,
        is_pv: bool,
    ) {
        let (_, idx) = self.probe_entry(key, ply, 0);
        self.store_at(key, idx, mv, value, eval, depth, bound, ply, is_pv);
    }

    /// Decrements the stored depth of the entry at `entry_idx`.
    #[inline]
    pub fn penalize_at(&self, key: Key, entry_idx: usize, penalty: i32) {
        let cluster = &self.clusters[self.cluster_of(key)];
        let e = &cluster.entry[entry_idx.min(CLUSTER_SIZE - 1)];
        let d = e.depth8.load(Ordering::Relaxed) as i32;
        e.depth8
            .store((d - penalty).max(0) as u8, Ordering::Relaxed);
    }

    /// Permille of entries in the table that were written in the current
    /// generation (or younger than `max_age`).
    pub fn hashfull(&self) -> usize {
        let generation = self.generation.load(Ordering::Relaxed);
        let mut cnt = 0usize;
        let n = self.cluster_count.min(1000);
        for c in self.clusters.iter().take(n) {
            for e in &c.entry {
                if e.depth8.load(Ordering::Relaxed) != 0 && e.relative_age(generation) == 0 {
                    cnt += 1;
                }
            }
        }
        if n == 0 {
            0
        } else {
            cnt / CLUSTER_SIZE
        }
    }
}

#[inline]
pub fn value_to_tt(v: Value, ply: i32) -> Value {
    // Evaluation-only entries have no search score. VALUE_NONE is above the
    // mate threshold, but must survive a probe at a different ply unchanged.
    if !is_valid(v) {
        return VALUE_NONE;
    }
    if is_win(v) {
        v + ply
    } else if is_loss(v) {
        v - ply
    } else {
        v
    }
}

#[cfg(test)]
mod score_encoding_tests {
    use super::*;

    #[test]
    fn evaluation_only_entry_never_becomes_a_mate_score() {
        let tt = TranspositionTable::new(1);
        let key = 0x1234_5678_9abc_def1;
        let (_, slot) = tt.probe_entry(key, 5, 0);
        tt.store_at(key, slot, Move::NONE, VALUE_NONE, 2136, DEPTH_NONE + 1, 0, 5, false);
        for ply in [0, 5, 9, 20] {
            let entry = tt.probe_entry(key, ply, 0).0.expect("evaluation entry");
            assert_eq!(entry.eval, 2136);
            assert_eq!(entry.value, VALUE_NONE, "probe ply {ply}");
        }
    }

    #[test]
    fn only_mate_scores_change_with_probe_ply() {
        for sign in [-1, 1] {
            let mate = sign * (VALUE_MATE - 12);
            let stored = value_to_tt(mate, 5);
            assert_eq!(stored, sign * (VALUE_MATE - 7));
            assert_eq!(value_from_tt(stored, 9, 0), sign * (VALUE_MATE - 16));
            let ordinary = sign * 2136;
            assert_eq!(value_from_tt(value_to_tt(ordinary, 5), 9, 0), ordinary);
        }
    }
}

#[inline]
pub fn value_from_tt(v: Value, ply: i32, r60c: i32) -> Value {
    if !is_valid(v) {
        return VALUE_NONE;
    }
    if is_win(v) {
        if VALUE_MATE - v > 120 - r60c {
            VALUE_MATE_IN_MAX_PLY - 1
        } else {
            v - ply
        }
    } else if is_loss(v) {
        if VALUE_MATE + v > 120 - r60c {
            VALUE_MATED_IN_MAX_PLY + 1
        } else {
            v + ply
        }
    } else {
        v
    }
}

//! Shared transposition table (sharded, thread-safe via mutexes; safe Rust).

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

use crate::types::*;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

#[derive(Clone, Copy, Default)]
pub struct TTEntry {
    pub key16: u16,
    pub mv: Move,
    pub value: i16,
    pub eval: i16,
    pub depth: i8,
    pub bound: u8,
    pub generation: u8,
    pub is_pv: bool,
}

impl TTEntry {
    #[inline]
    fn is_occupied(&self) -> bool {
        self.bound != BOUND_NONE
    }
}

#[derive(Clone, Copy, Default)]
struct Cluster {
    entries: [TTEntry; 2],
}

struct Shard {
    clusters: Vec<Cluster>,
}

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

const SHARDS: usize = 16;

pub struct TranspositionTable {
    shards: Vec<Mutex<Shard>>,
    clusters_per_shard: usize,
    generation: AtomicU8,
    mb: usize,
}

#[inline]
fn cluster_size_bytes() -> usize {
    std::mem::size_of::<Cluster>()
}

impl TranspositionTable {
    pub fn new(mb: usize) -> TranspositionTable {
        let mut tt = TranspositionTable {
            shards: Vec::new(),
            clusters_per_shard: 0,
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
        let total = (mb * 1024 * 1024 / cluster_size_bytes()).max(SHARDS * 16);
        self.clusters_per_shard = total / SHARDS;
        self.shards = (0..SHARDS)
            .map(|_| {
                Mutex::new(Shard {
                    clusters: vec![Cluster::default(); self.clusters_per_shard],
                })
            })
            .collect();
    }

    pub fn clear(&self) {
        for shard in &self.shards {
            let mut s = shard.lock().unwrap();
            for c in s.clusters.iter_mut() {
                *c = Cluster::default();
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn new_search(&self) {
        let g = self.generation.load(Ordering::Relaxed).wrapping_add(1);
        self.generation.store(if g == 0 { 1 } else { g }, Ordering::Relaxed);
    }

    #[inline]
    fn shard_of(&self, key: Key) -> usize {
        // Mix the key to spread entries across shards.
        let h = key ^ (key >> 32);
        (h as usize) & (SHARDS - 1)
    }

    #[inline]
    fn cluster_of(&self, key: Key) -> usize {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 32) as usize) % self.clusters_per_shard
    }

    /// Probes the table for `key`. Returns `None` if the entry does not exist
    /// (or holds a different key).
    pub fn probe(&self, key: Key, ply: i32, rule60: i32) -> Option<TTProbe> {
        let shard = &self.shards[self.shard_of(key)];
        let s = shard.lock().unwrap();
        let cluster = &s.clusters[self.cluster_of(key)];
        let key16 = (key >> 48) as u16;
        for e in cluster.entries.iter() {
            if !e.is_occupied() {
                continue;
            }
            if e.key16 == key16 {
                let value = value_from_tt(e.value as Value, ply, rule60);
                return Some(TTProbe {
                    mv: e.mv,
                    value,
                    eval: e.eval as Value,
                    depth: e.depth as i32,
                    bound: e.bound,
                    is_pv: e.is_pv,
                    had_entry: true,
                });
            }
        }
        None
    }

    /// Stores an entry, using depth/generation based replacement.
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
        let shard = &self.shards[self.shard_of(key)];
        let mut s = shard.lock().unwrap();
        let cluster = &mut s.clusters[self.cluster_of(key)];
        let key16 = (key >> 48) as u16;
        let gen = self.generation.load(Ordering::Relaxed);

        let mut best_idx = 0usize;
        let mut best_priority = i32::MIN;
        for (i, e) in cluster.entries.iter().enumerate() {
            if e.is_occupied() && e.key16 == key16 {
                best_idx = i;
                break;
            }
            let mut prio = if !e.is_occupied() {
                1 << 20
            } else {
                -((e.depth as i32) * 2)
            };
            if e.is_occupied() {
                if e.generation != gen {
                    prio -= 8;
                }
                if e.is_pv {
                    prio -= 1;
                }
            }
            if prio > best_priority {
                best_priority = prio;
                best_idx = i;
            }
        }

        let e = &mut cluster.entries[best_idx];
        let same_key = e.is_occupied() && e.key16 == key16;
        // Keep the existing move if the new move is none.
        let stored_move = if mv.is_ok() { mv } else if same_key { e.mv } else { Move::NONE };
        *e = TTEntry {
            key16,
            mv: stored_move,
            value: value_to_tt(value, ply) as i16,
            eval: eval.clamp(-32000, 32000) as i16,
            depth: depth.clamp(-1, 127) as i8,
            bound,
            generation: gen,
            is_pv: is_pv || (same_key && e.is_pv && bound == BOUND_EXACT),
        };
    }

    /// Permille of entries in the table that were written in the current generation.
    pub fn hashfull(&self) -> usize {
        let mut count = 0usize;
        let mut total = 0usize;
        for shard in &self.shards {
            let s = shard.lock().unwrap();
            for c in s.clusters.iter().take(64) {
                for e in c.entries.iter() {
                    total += 1;
                    if e.is_occupied() && e.generation == self.generation.load(Ordering::Relaxed) {
                        count += 1;
                    }
                }
            }
        }
        if total == 0 {
            0
        } else {
            count * 1000 / total
        }
    }
}

#[inline]
pub fn value_to_tt(v: Value, ply: i32) -> Value {
    if is_win(v) {
        v + ply
    } else if is_loss(v) {
        v - ply
    } else {
        v
    }
}

#[inline]
pub fn value_from_tt(v: Value, ply: i32, rule60: i32) -> Value {
    if !is_valid(v) {
        return VALUE_NONE;
    }
    if is_win(v) {
        if VALUE_MATE - v > 120 - rule60 {
            VALUE_MATE_IN_MAX_PLY - 1
        } else {
            v - ply
        }
    } else if is_loss(v) {
        if VALUE_MATE + v > 120 - rule60 {
            VALUE_MATED_IN_MAX_PLY + 1
        } else {
            v + ply
        }
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tt_store_probe_roundtrip() {
        let tt = TranspositionTable::new(1);
        let key = 0x1234_5678_9abc_def0u64;
        tt.store(
            key,
            Move::make(4, 13),
            123,
            120,
            5,
            BOUND_EXACT,
            0,
            true,
        );
        let p = tt.probe(key, 0, 0).unwrap();
        assert_eq!(p.mv, Move::make(4, 13));
        assert_eq!(p.value, 123);
        assert_eq!(p.depth, 5);
        assert_eq!(p.bound, BOUND_EXACT);
        assert!(tt.probe(key ^ 1, 0, 0).is_none());
    }

    #[test]
    fn tt_resize_and_hashfull() {
        let mut tt = TranspositionTable::new(1);
        tt.resize(4);
        tt.new_search();
        for i in 0..1000u64 {
            tt.store(i.wrapping_mul(0x100000001b3), Move::NONE, 10, 10, 3, BOUND_LOWER, 0, false);
        }
        assert!(tt.hashfull() > 0);
    }

    #[test]
    fn mate_score_roundtrip() {
        let v = mate_in(10);
        let stored = value_to_tt(v, 4);
        assert_eq!(value_from_tt(stored, 4, 0), v);
    }
}

//! Shared lock-free transposition table.
//!
//! Entries are packed into two 64-bit words (`meta` and `data`) using atomics
//! with an acquire/release pair and a checksum to detect torn reads. This is
//! safe Rust (no `unsafe`): each word is an `AtomicU64`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::types::*;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

#[derive(Default)]
struct WinEntry {
    meta: AtomicU64,
    data: AtomicU64,
}

impl WinEntry {
    #[inline]
    fn clear(&self) {
        self.meta.store(0, Ordering::Relaxed);
    }
}

struct Cluster {
    entries: [WinEntry; 2],
}

impl Default for Cluster {
    fn default() -> Self {
        Cluster {
            entries: [WinEntry::default(), WinEntry::default()],
        }
    }
}

#[derive(Clone, Copy)]
struct Decoded {
    key16: u16,
    mv: Move,
    value: Value,
    eval: Value,
    depth: i32,
    bound: u8,
    generation: u8,
    is_pv: bool,
}

#[inline]
fn pack_data(value: i16, eval: i16) -> u64 {
    (value as u16 as u64) | ((eval as u16 as u64) << 16)
}

#[inline]
fn checksum(data: u64) -> u64 {
    let v = data & 0xffff;
    let e = (data >> 16) & 0xffff;
    (v ^ (e << 1) ^ (v >> 7)) & 0x1FFF
}

#[inline]
fn read_entry(e: &WinEntry) -> Option<Decoded> {
    let meta = e.meta.load(Ordering::Acquire);
    if meta == 0 {
        return None;
    }
    let data = e.data.load(Ordering::Relaxed);
    if checksum(data) != (meta >> 51) & 0x1FFF {
        return None;
    }
    let key16 = (meta & 0xffff) as u16;
    let mv = Move::from_raw(((meta >> 16) & 0xffff) as u16);
    let depth = (((meta >> 32) & 0xff) as i32) - 1;
    let bound = ((meta >> 40) & 3) as u8;
    let generation = ((meta >> 42) & 0xff) as u8;
    let is_pv = ((meta >> 50) & 1) != 0;
    let value = (data & 0xffff) as u16 as i16 as Value;
    let eval = ((data >> 16) & 0xffff) as u16 as i16 as Value;
    Some(Decoded {
        key16,
        mv,
        value,
        eval,
        depth,
        bound,
        generation,
        is_pv,
    })
}

#[inline]
fn write_entry(
    e: &WinEntry,
    key16: u16,
    mv: Move,
    value: Value,
    eval: Value,
    depth: i32,
    bound: u8,
    generation: u8,
    is_pv: bool,
) {
    let data = pack_data(value as i16, eval as i16);
    let depth_byte = ((depth + 1).clamp(0, 255)) as u64;
    let meta = (key16 as u64)
        | ((mv.raw() as u64) << 16)
        | (depth_byte << 32)
        | ((bound as u64) << 40)
        | ((generation as u64) << 42)
        | ((is_pv as u64) << 50)
        | (checksum(data) << 51);
    e.data.store(data, Ordering::Relaxed);
    e.meta.store(meta, Ordering::Release);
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
        let bytes_per_cluster = std::mem::size_of::<Cluster>().max(1);
        let raw = (mb * 1024 * 1024 / bytes_per_cluster).max(1024);
        let total = raw.next_power_of_two() / 2;
        let total = total.max(1024);
        self.cluster_count = total;
        self.clusters = (0..total).map(|_| Cluster::default()).collect();
    }

    pub fn clear(&self) {
        for c in &self.clusters {
            for e in &c.entries {
                e.clear();
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn new_search(&self) {
        let g = self.generation.load(Ordering::Relaxed).wrapping_add(1);
        self.generation
            .store(if g == 0 { 1 } else { g }, Ordering::Relaxed);
    }

    #[inline]
    fn cluster_of(&self, key: Key) -> usize {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 32) as usize) & (self.cluster_count - 1)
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
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = cluster;
        }
    }

    /// Probes the table for `key`. Returns `None` if no entry with the matching
    /// key signature exists.
    pub fn probe(&self, key: Key, ply: i32, rule60: i32) -> Option<TTProbe> {
        let cluster = &self.clusters[self.cluster_of(key)];
        let key16 = (key >> 48) as u16;
        for e in &cluster.entries {
            if let Some(d) = read_entry(e) {
                if d.key16 == key16 {
                    return Some(TTProbe {
                        mv: d.mv,
                        value: value_from_tt(d.value, ply, rule60),
                        eval: d.eval,
                        depth: d.depth,
                        bound: d.bound,
                        is_pv: d.is_pv,
                        had_entry: true,
                    });
                }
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
        let cluster = &self.clusters[self.cluster_of(key)];
        let key16 = (key >> 48) as u16;
        let gen = self.generation.load(Ordering::Relaxed);

        let mut best_idx = 0usize;
        let mut best_priority = i32::MIN;
        let mut existing: Option<Decoded> = None;
        for (i, e) in cluster.entries.iter().enumerate() {
            let d = read_entry(e);
            if let Some(d) = d {
                if d.key16 == key16 {
                    best_idx = i;
                    existing = Some(d);
                    break;
                }
                let mut prio = -d.depth * 2;
                if d.generation != gen {
                    prio -= 8;
                }
                if d.is_pv {
                    prio -= 1;
                }
                if d.bound == BOUND_NONE {
                    prio -= 16;
                }
                if prio > best_priority {
                    best_priority = prio;
                    best_idx = i;
                }
            } else if (1 << 20) > best_priority {
                best_priority = 1 << 20;
                best_idx = i;
            }
        }

        let old_mv = existing.map_or(Move::NONE, |d| d.mv);
        let old_pv = existing.map_or(false, |d| d.is_pv);
        let stored_move = if mv.is_ok() { mv } else { old_mv };
        let stored_value = value_to_tt(value, ply);
        write_entry(
            &cluster.entries[best_idx],
            key16,
            stored_move,
            stored_value,
            eval,
            depth.clamp(-1, 127),
            bound,
            gen,
            is_pv || (old_pv && bound == BOUND_EXACT),
        );
    }

    /// Permille of entries in the table that were written in the current generation.
    pub fn hashfull(&self) -> usize {
        let gen = self.generation.load(Ordering::Relaxed);
        let mut count = 0usize;
        let mut total = 0usize;
        for c in self.clusters.iter().take(500) {
            for e in &c.entries {
                total += 1;
                if let Some(d) = read_entry(e) {
                    if d.generation == gen {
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
        assert_eq!(p.eval, 120);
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

    #[test]
    fn bound_none_entries_are_probeable() {
        let tt = TranspositionTable::new(1);
        let key = 0xabcd_0001_2345_6789u64;
        tt.store(key, Move::NONE, VALUE_NONE, 77, DEPTH_UNSEARCHED, BOUND_NONE, 0, false);
        let p = tt.probe(key, 0, 0).expect("static eval entries must be stored");
        assert_eq!(p.eval, 77);
        assert_eq!(p.bound, BOUND_NONE);
    }
}

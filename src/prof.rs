//! Lightweight cycle-level profiler, enabled with `--features prof`.
//!
//! Every instrumented section accumulates TSC cycles and call counts in
//! thread-local counters; a summary is printed by `dump()` (called at the end
//! of the main search iteration). With the feature disabled all functions are
//! empty inline stubs.

#[allow(dead_code)]
pub const NAMES: [&str; 43] = [
    "search.evaluate (total NNUE eval)",
    "  ensure_acc (total)",
    "    ensure_acc refresh",
    "    ensure_acc incremental",
    "search.make_move (total)",
    "  gives_check (in make_move)",
    "  do_move_with_check",
    "    do_move threat dirty",
    "tt.probe_entry",
    "tt.store/store_at",
    "movegen.generate_pseudo",
    "move order (main)",
    "pos.legal_pseudo",
    "pos.gives_check (in loop)",
    "pos.see_ge",
    "pos.rule_judge",
    "pos.key (adjust_key60)",
    "search.qsearch",
    "search.iterate (main loop)",
    "update_all_stats",
    "correction_value",
    "movegen.generate (legal, perft/root)",
    "pos.capture",
    "pos.attacks/other",
    "    REFRESH trigger: king move",
    "    REFRESH trigger: capture bucket",
    "    REFRESH trigger: mirror",
    "    REFRESH with window > 1 ply",
    "    REFRESH chain length",
    "  eval calls from qsearch",
    "  incremental rows applied",
    "  refresh rows applied",
    "  probe key == last prefetch key",
    "  probe key != last prefetch key",
    "  make_move pre-do_move part",
    "  make_move post-do_move part",
    "  search eval from tt_hit w/ invalid eval",
    "  search eval from tt_miss",
    "  tt hit (search)",
    "  tt miss (search)",
    "  tt hit (qsearch)",
    "  tt miss (qsearch)",
    "  prefetch->probe lead (cycles)",
];

pub const EVAL: usize = 0;
pub const ENSURE_ACC: usize = 1;
pub const ENSURE_REFRESH: usize = 2;
pub const ENSURE_INCREMENTAL: usize = 3;
pub const MAKE_MOVE: usize = 4;
pub const MAKE_GIVES_CHECK: usize = 5;
pub const DO_MOVE: usize = 6;
pub const DO_MOVE_THREATS: usize = 7;
pub const TT_PROBE: usize = 8;
pub const TT_STORE: usize = 9;
pub const MOVEGEN_PSEUDO: usize = 10;
pub const MOVE_ORDER: usize = 11;
pub const LEGAL_PSEUDO: usize = 12;
pub const LOOP_GIVES_CHECK: usize = 13;
pub const SEE_GE: usize = 14;
pub const RULE_JUDGE: usize = 15;
pub const KEY: usize = 16;
pub const QSEARCH: usize = 17;
pub const ITERATE: usize = 18;
pub const UPDATE_STATS: usize = 19;
pub const UNUSED20: usize = 20;
pub const LEGAL_GEN: usize = 21;
pub const CAPTURE: usize = 22;
pub const OTHER: usize = 23;
pub const REFRESH_KING: usize = 24;
pub const REFRESH_BUCKET: usize = 25;
pub const REFRESH_MIRROR: usize = 26;
pub const REFRESH_WIDE: usize = 27;
pub const REFRESH_CHAIN: usize = 28;
pub const QSEARCH_EVAL: usize = 29;
pub const INC_ROWS: usize = 30;
pub const REF_ROWS: usize = 31;
pub const PF_MATCH: usize = 32;
pub const PF_MISMATCH: usize = 33;
pub const PF2_USED: usize = 34;
pub const MM_PRE: usize = 34;
pub const MM_POST: usize = 35;
pub const S_EVAL_TT: usize = 36;
pub const S_EVAL_MISS: usize = 37;
pub const TT_HIT_S: usize = 38;
pub const TT_MISS_S: usize = 39;
pub const TT_HIT_Q: usize = 40;
pub const TT_MISS_Q: usize = 41;
pub const PF_LEAD: usize = 42;
pub const SLOTS: usize = 43;

#[cfg(feature = "prof")]
mod imp {
    use std::cell::UnsafeCell;

    use super::SLOTS;

    struct GlobalProf(UnsafeCell<([u64; SLOTS], [u64; SLOTS])>);
    unsafe impl Sync for GlobalProf {}
    static PROF: GlobalProf = GlobalProf(UnsafeCell::new(([0; SLOTS], [0; SLOTS])));

    #[inline(always)]
    fn arrays() -> *mut ([u64; SLOTS], [u64; SLOTS]) {
        PROF.0.get()
    }

    #[inline(always)]
    pub fn now() -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe {
                core::arch::x86_64::_mm_lfence();
                core::arch::x86_64::_rdtsc()
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }

    #[inline(always)]
    pub fn add(slot: usize, t0: u64) {
        if t0 == 0 {
            return;
        }
        let d = now().wrapping_sub(t0);
        unsafe {
            let p = arrays();
            (*p).0[slot] = (*p).0[slot].wrapping_add(d);
            (*p).1[slot] += 1;
        }
    }

    #[inline(always)]
    pub fn count(slot: usize, n: u64) {
        unsafe {
            let p = arrays();
            (*p).1[slot] += n;
        }
    }

    pub fn add_total(slot: usize, cycles: u64) {
        unsafe {
            let p = arrays();
            (*p).0[slot] = cycles;
        }
    }

    pub fn reset() {
        unsafe {
            let p = arrays();
            (*p).0 = [0; SLOTS];
            (*p).1 = [0; SLOTS];
        }
    }

    pub fn dump(tag: &str) {
        let (cyc, cnt) = unsafe { *arrays() };
        let total = cyc[super::ITERATE].max(1) as f64;
        eprintln!("==== prof ({tag}) ====");
        for i in 0..SLOTS {
            if cnt[i] == 0 && cyc[i] == 0 {
                continue;
            }
            let per = if cnt[i] > 0 {
                cyc[i] as f64 / cnt[i] as f64
            } else {
                0.0
            };
            eprintln!(
                "{:>32} | {:>12} cyc | {:>10} calls | {:>8} cyc/call | {:>5.1}%",
                super::NAMES[i],
                cyc[i],
                cnt[i],
                per,
                100.0 * cyc[i] as f64 / total
            );
        }
    }
}

#[cfg(not(feature = "prof"))]
mod imp {
    #[inline(always)]
    pub fn now() -> u64 {
        0
    }
    #[inline(always)]
    pub fn add(_slot: usize, _t0: u64) {}
    #[inline(always)]
    pub fn count(_slot: usize, _n: u64) {}
    #[inline(always)]
    pub fn add_total(_slot: usize, _cycles: u64) {}
    pub fn reset() {}
    pub fn dump(_tag: &str) {}
}

pub use imp::{add, add_total, count, dump, now, reset};

/// RAII timer: accumulates the slot duration when dropped. Compiles to nothing
/// when the `prof` feature is disabled.
#[allow(dead_code)]
pub struct Timer(usize, u64);

impl Timer {
    #[inline(always)]
    pub fn new(slot: usize) -> Timer {
        Timer(slot, now())
    }
}

#[cfg(feature = "prof")]
impl Drop for Timer {
    #[inline(always)]
    fn drop(&mut self) {
        add(self.0, self.1);
    }
}

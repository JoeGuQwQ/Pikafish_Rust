# Pikafish master comparison

Use a release build without `prof` for timings. Run from the repository root with the same `pikafish.nnue` for both engines. Set `REF` to a separately built official executable, `RUST` to the portable Rust executable and `OUT` to a new benchmark directory. Node 20+ runs the harness; there are no npm dependencies.

```sh
cargo build --release --locked --features simd-see,simd-threats
cargo run --release --locked --example suites -- "$OUT"
node bench/paired.mjs --rust "$RUST" --ref "$REF" --net pikafish.nnue --suite "$OUT/dev.json" --threads 1 --hash 16 --mode depth --budget 16 --warmup 2 --rounds 5 --out "$OUT/depth.json"
node bench/paired.mjs --rust "$RUST" --ref "$REF" --net pikafish.nnue --suite "$OUT/dev.json" --threads 1,2,4,8 --hash 16 --mode nodes --budget 1000000 --warmup 2 --rounds 7 --out "$OUT/nodes.json"
node bench/paired.mjs --rust "$RUST" --ref "$REF" --net pikafish.nnue --suite "$OUT/dev.json" --threads 1,2,4,8 --hash 16 --mode movetime --budget 1000,5000 --warmup 2 --rounds 7 --out "$OUT/time.json"
```

The optional `--pin FILE` launcher accepts a decimal affinity mask and an executable path, forwarding the UCI streams. The harness selects the lowest N logical processors for both engines. Verify topology and effective affinity on the test host. Search timing starts at `go` and ends at `bestmove`, after option setup, `ucinewgame`, position setup and `isready`. Budgets in nodes are per thread. The `.json.jsonl` sidecar for a `.json` output contains hashes, pair traces and warmups (negative rounds). A failed request aborts the run with diagnostics. A trace match requires equality of depth, nodes, score with bound, PV and the entire bestmove line. Trace equality is meaningful for deterministic single-thread fixed-work comparisons; parallel and timed runs are not expected to produce identical traces. For cold process comparisons, pass a suite containing a single position and set `--warmup 0 --rounds 1` for each invocation.

For each thread count and budget, take the per-position median of measured paired wall-clock NPS ratios and the geometric mean across positions. Bootstrap 10,000 resamples of positions. A development measurement is not acceptance. Reserve the 40-position holdout for a frozen candidate; do not train or select optimizations on it. Do not use the last reported `info depth` alone to establish completed depth when a search was interrupted.

## Development checkpoint: Windows x86-64

- CPU: Intel Core Ultra 7 356H, 16 logical processors. Serial affinity mask 1. Rust 1.100.1 stable (LLVM 23.1.5), `x86_64-pc-windows-gnu`, release ThinLTO, one codegen unit, no native CPU flag. The two optional ray-space features dispatch at runtime. Disabling both does **not** disable NNUE SIMD.
- Reference: frozen official master source snapshot, GCC 16.2.0, `-O3 -funroll-loops -flto=auto -std=c++17 -DIS_64BIT -DNDEBUG -DZSTD_DISABLE_ASM -DUSE_AVX2 -DUSE_VNNI -DUSE_AVXVNNI -DUSE_SSE41 -DUSE_SSSE3 -DUSE_SSE2 -DUSE_POPCNT -DUSE_PEXT -mavxvnni -mbmi -mlzcnt -mbmi2 -mpopcnt -msse4.1 -mavx2 -pthread -DARCH=x86-64-avxvnni`.
- SHA-256 of sorted reference source hash manifest: `a760110d55d7a59ceee5e038284e6b7251b9889ef63230f05b755c1739222f92`; reference binary `7645132a8fbdcdad1acef9d9eadabd217db97ff52cabf287fd80c84b758d6281`; network `071aefc0730e124876a97609a4a75624d62fa5d3155858c9646a1a8272e9e458`.
- Local artifacts below `target/perf/goal-my7evja1.GVOD8t/` are not part of the release. `manifest.sha256` locks the baseline; `locked/dev.json`, `locked/holdout.json`, `locked/validation.json` are reproducible from `examples/suites.rs` and disjoint by board and side to move.

### Search parity fixes

1. Do not adjust the `VALUE_NONE` sentinel by ply on TT writes of evaluation-only entries. A write at ply 5 and a probe at ply 9 used to turn 32002 into a false 31998 mate score.
2. In qsearch return the rule verdict verbatim. Only the main search perturbs draw scores by node count. In development position 22 at depth 12 the first differing return was a qsearch draw at ply 7 (0 vs 1); later corrections and move order diverged.
3. Use the defending side for legal recaptures after the light capture in chase adjudication. The four-ply cycles with a one-move lead-in are in `src/position.rs` tests. Original instrumented traces: `rules.FHqHI1/verdicts.json`.
4. Complete TT ponder extraction before final PV output. Check for interrupted search after undoing the main move, without extra early returns after null, verification, ProbCut and singular probes. Separating these changes removed four truncated PVs and four one-node discrepancies (one position had both) in the 24-position million-node set. See `stopping.0zw4wf/report.json`.

### Search architecture checkpoint

`contbase-integrated.s0ZF4r/official.json`: portable `simd-see,simd-threats`, 24 development positions, Hash 16 MiB, one warmup and one measured round, 1,000,000 requested nodes per thread. These are paired throughput ratios, **not holdout acceptance**. All 24 single-thread traces matched master. All 24 parallel traces differed at each worker count; parallel timings are not same-tree comparisons.

| Threads | Rust NPS | Master NPS | Ratio (95% CI) |
| ---: | ---: | ---: | ---: |
| 1 | 1,413,204 | 1,780,932 | 79.35% (77.73–80.68%) |
| 2 | 2,879,714 | 3,669,326 | 78.48% (77.12–79.75%) |
| 4 | 5,567,221 | 7,057,244 | 78.89% (77.52–80.11%) |
| 8 | 8,917,939 | 11,395,281 | 78.26% (77.18–79.27%) |

Serial changes relative to the preceding binary (`depth.json` / `million.json`, three rounds each, 72 matching traces per workload):

| Integrated build | Depth 16 | 1M nodes (95% CI) |
| --- | ---: | ---: |
| `picker-integrated.wCMR4F` — generate into scored storage and hoist history slices | +0.589% | +0.571% (+0.452–0.696%) |
| `zobrist-integrated.s6oLCN` — reuse local piece-square XORs | +0.307% | +0.290% (+0.202–0.386%) |
| `contbase-integrated.s0ZF4r` — cache continuation rows on move push | +0.574% | +0.644% (+0.460–0.869%) |

The Zobrist depth interval crossed zero (−0.064% to +0.819%). Typed cross-function deltas did not beat local reuse in `zobrist.Gx4KYp`; changing capture updates alone lost 0.338% in `arch-check.gqeL9S`. In `contbase.CZ2q2U`, replacing the slot with a `u32` or `usize` offset gave +0.380% or +0.676% at 1M nodes. Keeping the public slot and caching a separate `usize` offset gave +0.880% in isolation. The integrated retest above justified keeping it. Initialization and null moves select row zero; missing scalar history still returns −440 and skips updates. All four feature combinations passed release tests and validation, with 12 cross-target checks.

Diagnostic only: `replay-verified.8pMa0m` replayed 735,342 identical key/value pairs across six fixed-depth cases. The start-position gap fell from 199.0 to 149.7 ns/node. Replay adds lookup and verification work and leaves move-time threat maintenance intact; the difference is not a precise NNUE cost. Failed replay timings in `arch-replay.6yCQiV` and `arch-depth.UOZ0CO` were excluded; only the latter's verified recordings were reused.

### Dense-layer and ray reuse checkpoint

Single-thread comparative sampling (`sample.CPqDL1/report2.json`, startpos, 1,500,113 actual nodes, 4 runs, every 64th call) found identical evaluation and picker call counts. Median sampled inclusive cycles per node were 1758 vs 1374 for evaluation, 591 vs 379 for making moves and 901 vs 702 for picking moves. These are diagnostic timings, not additive speedup estimates. In `ceiling.2KrUfN` a native-only Rust diagnostic did not outperform the portable build (depth 16 ratio 0.9991); never use it for acceptance.

The AVX-VNNI path now broadcasts groups of four bytes into 32 independent dense outputs. `fc1.Ma6aAR` recorded +1.12% for 72 matching single-thread depth-16 traces; the packed activation and dense output test compares 512 inputs including large signed extremes. Capture replacement now reuses one ray gather, and horse-leg/elephant-eye discovery uses prefiltered piece masks. `ray-integrated.CtegAu` recorded an additional +1.09% [0.83%, 1.33%] on 72 matching depth-16 runs. All four builds passed `cargo test --release --locked` with their respective features, including 794 capture-perspective checks, the 1,000-position regression and all three cross-target checks. The uninstrumented dual-feature candidate's single development round at one million nodes per thread yielded 75.12% / 73.61% / 74.07% / 72.91% of master. The 24 serial traces matched. No holdout results are included.

### Regression and aligned-weight checkpoint

```sh
node bench/regression.mjs --rust "$RUST" --ref "$REF" --net pikafish.nnue --suite "$OUT/validation.json" --out "$OUT/regression.json"
```

Run the script after building each feature combination. It compares all three numeric `eval` lines, the perft-2 total and each per-move divide, checks startpos perft 4, and reuses one UCI process for 100 legal-bestmove checks at 1→2→4→8→1 threads, network reload/failure recovery, stop, ponderhit and quit. `matrix.WrqCKt` records the pre-alignment four-build matrix (54 passed, 0 failed and 5 ignored per build), backend tests and cross-target checks. Those checks exercise the scalar fallback on the test CPU, not a physical legacy CPU.

`pairs.Kp0qTT` records the subsequent aligned-weight and paired AVX2 integration. In contrast to rebiasing the entire network, using unsigned ones and signed row pairs with the same sign preserves the original bytes for every backend. Pair sums fit signed 16-bit lanes. The unit test checks all 81 combinations of 0–8 add and remove rows with wrapping input extremes. Both default and dual-feature tests passed, including the 1,000-position validation set and all 34,073 perft branches. The paired depth-16 speedup over the prior dual-feature build was 3.03% [2.40%, 3.61%] with 72/72 matching traces. One development round against master at one million requested nodes per thread yielded 73.55%, 72.69%, 72.23%, 71.73% for 1/2/4/8 threads. All 24 single-thread traces matched. The holdout remains reserved; this build is not ready for acceptance.

### Scaling checkpoint

`depth.kcW6nj` contains one development round with the shared-history layout, thread voting, leaper tables and specialized root/PV/non-PV search. Hash 16 MiB; no native CPU option. The serial million-node traces matched master in 24/24 positions. One development mate can hit depth 245 before the budget on either engine; the measurements retain these cases and use actual reported nodes.

| Threads | Nodes requested per position | Rust MN/s | Master MN/s | Paired proportion [95% CI] | Completed depth difference, 1 s / 5 s |
| ---: | ---: | ---: | ---: | --- | --- |
| 1 | 1000000 | 1.271 | 1.787 | 71.11% [69.65, 72.34] | −1 / −1 |
| 2 | 2000000 | 2.577 | 3.668 | 70.24% [69.16, 71.11] | −0.5 / −1.5 |
| 4 | 4000000 | 4.962 | 7.113 | 69.75% [69.09, 70.41] | −1 / −1 |
| 8 | 8000000 | 7.957 | 11.456 | 69.46% [68.67, 70.18] | −2 / −1 |

The timed trials use separate diagnostic builds, with `--completed required` to reject missing `info string completed_depth N` markers. At exit from iterative deepening each main worker prints its last fully completed iteration, before selecting a thread's PV. The C++ diagnostic records `rootDepth` inside the `if (!threads.stop)` block after the MultiPV loop; Rust reports `self.completed_depth`. Their fixed-depth control matched on all 24 positions. These builds are not the binaries used to measure fixed-node throughput. Depth differences are medians of paired differences, not differences of medians.

Relative to one thread, throughput factors are 1 / 2.03 / 3.90 / 6.26 vs 1 / 2.05 / 3.98 / 6.41 for master. The serial cost per node still dominates the deficit. Main and helper workers now use identical root ordering and MultiPV limits; selection uses per-move vote totals except at fixed depth. Per-node pawn and correction table sizing uses the next power of two of the node-local thread count. First touch is on a group worker; resets partition arrays across the pool. This was a parity correction, not a speedup: short-search 2/4/8-thread ratios vs the previous smaller tables were 98.5/98.7/98.9% (`groups.yzKHIf`). Private memory at idle after `ucinewgame` was about 128/156/212/324 MiB for 1/2/4/8 threads and fell back to 129 MiB after returning to one. This single-node test does not validate physical placement across multiple NUMA nodes.

`leap.WVBRJa` shows four-bit horse/elephant blocker lookup improved short node-budget throughput by 3.90/3.72/2.84/2.41%. `spec.coePah` shows the subsequent node-type and move-generator specializations plus sentinel lookups and king-square reuse improved single-thread depth-16 throughput by 1.73%, with 72/72 traces unchanged. Neither experiment justifies blind acceptance at the current speed.

### Profiling and ablations

`profile.2W6itJ/prof-go.log` (`--features prof,simd-see,simd-threats`, startpos, one million requested nodes) attributed 33.7% of instrumented cycles to evaluation including 24.2% to accumulator preparation, 16.7% to move ordering, 14.9% to making moves and 1.7% to TT probes. Timers are nested and include instrumentation overhead; percentages must not be added together. All throughput trials below were uninstrumented.

| Candidate vs local control | Paired throughput change | Decision |
| --- | ---: | --- |
| SEE only / threats only / both, depth 14 | +1.06% / +2.13% / +4.38% | Keep both runtime paths for candidate builds |
| Save only mutable chase board data instead of allocating full history and caches, depth 14 | +1.15% | Keep; 120/120 traces matched |
| Forced move-picker inlining, depth 14 | +0.39% | Not adopted: small screening effect, larger binary |
| Forced NNUE inlining, same-directory repeat, one million nodes | +0.13% | Not adopted: interval includes zero |
| Extra AVX2 row specializations / in-place tile / removing prefetch, depth 14 | −0.31% / −0.02% / +0.24% | Not adopted |
| Fat LTO without forced NNUE inlining, one million nodes | +0.04% | Retain ThinLTO |
| Lookup map only / joint perspective update only / alignment only, depth 14 | +2.43% / +0.80% / −3.42% | Test together, not additive |
| Integrated joint update + map + alignment, depth 16 | +5.59% [4.78%, 6.35%] | Keep; 120/120 matched |
| Same combination, one million nodes | +3.46% [2.82%, 3.99%] | Keep; 48/48 matched |

Local raw ablations: `profile.2W6itJ`, `hot.kWiTQ3`, `nnue.oQvt4C`, `dual.EApSfC`, `dual-integration.alHfhg`. PGO was not used: the installed MinGW Rust target lacks `profiler_builtins`. The integrated candidate matched the reference on all 24 development positions at depth 16 (two rounds) and one million nodes (one round), and on startpos at depth 17 and node budgets 1, 1023, 1024, 2048, 30000, 1000000. Paired throughput was 68.69% of reference at depth 16 and 67.93% at one million nodes. These are development results, below the 95% goal, not holdout acceptance.

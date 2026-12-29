// Long-lived UCI workers. Jobs own their inputs; no borrowed data outlives a go.
use std::sync::mpsc;
type Job = Box<dyn FnOnce() + Send>;
struct Worker {
    tx: Option<mpsc::Sender<Job>>,
    handle: Option<std::thread::JoinHandle<()>>,
}
impl Worker {
    fn new(id: usize, node: Option<usize>) -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let handle = std::thread::Builder::new()
            .name(format!("search-{id}"))
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                if let Some(n) = node {
                    if !bind_node(n) {
                        eprintln!("NUMA binding unavailable for node {n}; using OS scheduling");
                    }
                }
                while let Ok(job) = rx.recv() {
                    job()
                }
            })
            .expect("spawn search worker");
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }
    fn sender(&self) -> mpsc::Sender<Job> {
        self.tx.as_ref().unwrap().clone()
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
    }
}
#[cfg(windows)]
#[repr(C)]
struct Group {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetNumaHighestNodeNumber(n: *mut u32) -> i32;
    fn GetNumaNodeProcessorMaskEx(n: u16, g: *mut Group) -> i32;
    fn SetThreadGroupAffinity(h: *mut core::ffi::c_void, g: *const Group, old: *mut Group) -> i32;
    fn GetCurrentThread() -> *mut core::ffi::c_void;
}
#[cfg(windows)]
fn nodes() -> Vec<usize> {
    let mut n = 0;
    if unsafe { GetNumaHighestNodeNumber(&mut n) } == 0 {
        return vec![];
    }
    (0..=n as usize).collect()
}
#[cfg(windows)]
fn bind_node(n: usize) -> bool {
    let mut group = Group {
        mask: 0,
        group: 0,
        reserved: [0; 3],
    };
    unsafe {
        GetNumaNodeProcessorMaskEx(n as u16, &mut group) != 0
            && group.mask != 0
            && SetThreadGroupAffinity(GetCurrentThread(), &group, std::ptr::null_mut()) != 0
    }
}
#[cfg(target_os = "linux")]
fn nodes() -> Vec<usize> {
    let mut v: Vec<_> = std::fs::read_dir("/sys/devices/system/node")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|d| {
            d.file_name()
                .to_str()?
                .strip_prefix("node")?
                .parse::<usize>()
                .ok()
        })
        .collect();
    v.sort_unstable();
    v
}
#[cfg(target_os = "linux")]
fn bind_node(n: usize) -> bool {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, set: *const u8) -> i32;
        fn sched_getaffinity(pid: i32, size: usize, set: *mut u8) -> i32;
    }
    let Ok(s) = std::fs::read_to_string(format!("/sys/devices/system/node/node{n}/cpulist")) else {
        return false;
    };
    let mut mask = [0u8; 1024];
    let mut allowed = [0u8; 1024];
    if unsafe { sched_getaffinity(0, allowed.len(), allowed.as_mut_ptr()) } != 0 {
        return false;
    }
    for part in s.trim().split(',') {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
            for cpu in a..=b.min(mask.len() * 8 - 1) {
                mask[cpu / 8] |= allowed[cpu / 8] & (1 << (cpu % 8));
            }
        }
    }
    mask.iter().any(|&b| b != 0) && unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) == 0 }
}
#[cfg(not(any(windows, target_os = "linux")))]
fn nodes() -> Vec<usize> {
    Vec::new()
}
#[cfg(not(any(windows, target_os = "linux")))]
fn bind_node(_: usize) -> bool {
    false
}
impl SearchState {
    pub fn set_policy(&mut self, s: &str) {
        if self.policy != s {
            self.pool.clear();
            self.shared.clear();
            self.policy = s.into();
        }
    }
    pub(crate) fn prepare(&mut self, n: usize) {
        if self.pool.len() == n {
            return;
        }
        self.shared.clear();
        self.pool.truncate(n);
        self.threads.truncate(n);
        self.grow_histories(n);
        let topo = if self.policy == "none" {
            vec![]
        } else {
            nodes()
        };
        let bind = topo.len() > 1 && matches!(self.policy.as_str(), "auto" | "system" | "hardware");
        for id in self.pool.len()..n {
            let node = bind.then(|| topo[id % topo.len()]);
            self.pool.push(Worker::new(id, node));
        }
        // Workers are assigned round-robin, so the first worker of each
        // group can first-touch its own NUMA-local history allocation.
        let groups = if bind { topo.len().min(n) } else { 1 };
        let (tx, rx) = mpsc::channel();
        for group in 0..groups {
            let count = group_size(n, groups, group);
            let tx = tx.clone();
            self.pool[group].sender().send(Box::new(move || {
                let _ = tx.send((group, Arc::new(SearchShared::new(count))));
            })).expect("history allocation worker");
        }
        drop(tx);
        let mut tables: Vec<_> = rx.into_iter().collect();
        assert_eq!(tables.len(), groups);
        tables.sort_unstable_by_key(|t| t.0);
        self.shared.extend(tables.into_iter().map(|t| t.1));
    }

    fn clear_histories(&mut self) {
        if self.pool.is_empty() {
            for hist in &mut self.threads {
                hist.clear();
            }
            return;
        }
        let n = self.pool.len();
        let groups = self.shared.len();
        let (tx, rx) = mpsc::channel();
        for (id, mut hist) in self.threads.drain(..).enumerate() {
            let group = id % groups;
            let tables = Arc::clone(&self.shared[group]);
            let tx = tx.clone();
            self.pool[id].sender().send(Box::new(move || {
                tables.clear_range(id / groups, group_size(n, groups, group));
                hist.clear();
                let _ = tx.send((id, hist));
            })).expect("history clear worker");
        }
        drop(tx);
        let mut cleared: Vec<_> = rx.into_iter().collect();
        assert_eq!(cleared.len(), n);
        cleared.sort_unstable_by_key(|r| r.0);
        self.threads.extend(cleared.into_iter().map(|r| r.1));
    }
}

fn group_size(workers: usize, groups: usize, group: usize) -> usize {
    workers / groups + usize::from(group < workers % groups)
}

// Hot counters have a single writer per line. The coordinator samples them
// only at iteration boundaries in clock-managed searches.
#[repr(align(64))]
struct ChangeCounter(AtomicU64);

struct SearchCoordination {
    increase_depth: AtomicBool,
    changes: Vec<ChangeCounter>,
}

// Worker ordering must be deterministic even when helpers finish out of order.
// Root moves are transferred, not cloned, once a worker is idle.
struct WorkerResult {
    id: usize,
    roots: Vec<RootMove>,
    depth: i32,
    completed: i32,
    hist: ThreadHistories,
}

// Reference ThreadPool::get_best_thread. Votes for a move are pooled across
// threads. An exact mate takes precedence; otherwise break ties by PV length.
fn best_worker(roots: &[&RootMove]) -> usize {
    let minimum = roots.iter().map(|r| r.score).min().unwrap();
    let mut votes = std::collections::HashMap::<Move, i64>::with_capacity(roots.len());
    for root in roots {
        *votes.entry(root.mv).or_default() += i64::from(root.score - minimum + 14);
    }
    let decisive = |r: &RootMove| {
        r.score != -VALUE_INFINITE && is_decisive(r.score) && !r.is_inexact()
    };
    let mut best = 0;
    for (i, &candidate) in roots.iter().enumerate().skip(1) {
        let current = roots[best];
        let prefer = if decisive(current) {
            decisive(candidate) && candidate.score.abs() > current.score.abs()
        } else {
            decisive(candidate)
                || (candidate.score != -VALUE_INFINITE
                    && !is_loss(candidate.score)
                    && (votes[&candidate.mv], candidate.pv.len())
                        > (votes[&current.mv], current.pv.len()))
        };
        if prefer {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod worker_votes {
    use super::*;

    fn root(to: usize, score: Value) -> RootMove {
        let mut r = RootMove::new(Move::make(0, to));
        r.score = score;
        r
    }

    #[test]
    fn history_partitions_cover_uneven_worker_groups() {
        for n in 1..=17 {
            for groups in 1..=n {
                for g in 0..groups {
                    let count = group_size(n, groups, g);
                    assert_eq!((g..n).step_by(groups).count(), count);
                    assert_eq!((g + (count - 1) * groups) / groups, count - 1);
                }
            }
        }
    }

    #[test]
    fn pooled_votes_then_longer_pv() {
        let a = root(1, 12);
        let b = root(2, 0);
        let mut c = root(2, 0);
        assert_eq!(best_worker(&[&a, &b, &c]), 1);
        c.pv.push(Move::make(3, 4));
        assert_eq!(best_worker(&[&a, &b, &c]), 2);
    }

    #[test]
    fn exact_mates_take_priority_over_votes_and_unsearched_moves() {
        let a = root(1, 500);
        let b = root(2, mate_in(6));
        let c = root(3, mate_in(4));
        let d = root(4, -VALUE_INFINITE);
        assert_eq!(best_worker(&[&a, &a, &a, &b, &c, &d]), 4);
        assert_eq!(best_worker(&[&d, &a]), 1);
        assert_eq!(best_worker(&[&a, &d]), 0);
    }
}

pub struct Completion {
    done: Arc<AtomicBool>,
    wait: mpsc::Receiver<()>,
}
impl Completion {
    pub fn is_finished(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
    pub fn join(self) -> Result<(), mpsc::RecvError> {
        self.wait.recv()
    }
}
pub struct SearchTask {
    pub join: Option<Completion>,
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
    mut state: Box<SearchState>,
) -> SearchTask {
    let n = opts.threads.max(1);
    state.prepare(n);
    // Weak identity cannot be recycled while cached, even if EvalFile is
    // replaced in place. A failed reload keeps the old Arc and its cache.
    let network = Arc::downgrade(&net);
    if !state.network.ptr_eq(&network) {
        for hist in &mut state.threads {
            hist.finny = None;
        }
        state.network = network;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let ponderhit = Arc::new(AtomicBool::new(false));
    let result = Arc::new(Mutex::new(SearchResult::default()));
    let state_out = Arc::new(Mutex::new(None));
    let done = Arc::new(AtomicBool::new(false));
    let (signal, wait) = mpsc::channel();
    let task = SearchTask {
        join: Some(Completion {
            done: done.clone(),
            wait,
        }),
        stop: stop.clone(),
        ponderhit: ponderhit.clone(),
        result: result.clone(),
        state_out: state_out.clone(),
    };
    let coordinator = state.pool[0].sender();
    coordinator
        .send(Box::new(move || {
            let counters = Arc::new(
                (0..1 + (n - 1) * NODE_STRIDE)
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>(),
            );
            let group = (n > 1 && limits.use_time_management()).then(|| {
                Arc::new(SearchCoordination {
                    increase_depth: AtomicBool::new(true),
                    changes: (0..n).map(|_| ChangeCounter(AtomicU64::new(0))).collect(),
                })
            });
            let (tx, rx) = mpsc::channel();
            state.threads.truncate(n);
            for (idx, mut hist) in state.threads.drain(1..).enumerate() {
                let id = idx + 1;
                let (tt, net, stop, ph, shared, counts, tx) = (
                    tt.clone(),
                    net.clone(),
                    stop.clone(),
                    ponderhit.clone(),
                    Arc::clone(&state.shared[id % state.shared.len()]),
                    counters.clone(),
                    tx.clone(),
                );
                let group = group.clone();
                let mut pos = root_pos.clone();
                let mut l = limits.clone();
                l.movetime = 0;
                l.time = [0, 0];
                l.inc = [0, 0];
                let o = opts.clone();
                state.pool[id]
                    .sender()
                    .send(Box::new(move || {
                        let (roots, depth, completed) = {
                            let mut worker = Searcher::new(
                                &tt, &net, l, o, &stop, &ph, false, id, &counts, &shared, &mut hist,
                            );
                            worker.node_stride = NODE_STRIDE;
                            worker.coordination = group.as_deref();
                            worker.iterative_deepening(&mut pos);
                            worker.publish_nodes();
                            (std::mem::take(&mut worker.root_moves), worker.root_depth, worker.completed_depth)
                        };
                        drop(shared);
                        let _ = tx.send(WorkerResult { id, roots, depth, completed, hist });
                    }))
                    .expect("helper stopped");
            }
            drop(tx);
            let mut pos = root_pos;
            let (best, ponder, depth, score, returned) = {
                let mut main = Searcher::new(
                    &tt,
                    &net,
                    limits,
                    opts,
                    &stop,
                    &ponderhit,
                    true,
                    0,
                    &counters,
                    &state.shared[0],
                    &mut state.threads[0],
                );
                main.node_stride = NODE_STRIDE;
                main.coordination = group.as_deref();
                let mut sent = main.iterative_deepening(&mut pos);
                main.publish_nodes();
                stop.store(true, Ordering::Relaxed);
                let mut returned: Vec<WorkerResult> = rx.into_iter().collect();
                assert_eq!(returned.len(), n - 1);
                returned.sort_unstable_by_key(|r| r.id);
                if !main.root_moves.is_empty() {
                    if main.limits.depth == 0 && !returned.is_empty() {
                        let candidates: Vec<_> = std::iter::once(&main.root_moves[0])
                            .chain(returned.iter().map(|r| &r.roots[0]))
                            .collect();
                        let winner = best_worker(&candidates);
                        if winner != 0 {
                            let helper = &mut returned[winner - 1];
                            main.root_moves = std::mem::take(&mut helper.roots);
                            main.root_depth = helper.depth;
                            main.completed_depth = helper.completed;
                            sent = false;
                        }
                    }
                    main.finish_search(&mut pos, sent);
                }
                (
                    main.best_move,
                    main.best_ponder,
                    main.completed_depth,
                    main.best_value,
                    returned,
                )
            };
            state.threads.extend(returned.into_iter().map(|r| r.hist));

            let nodes = counters
                .iter()
                .step_by(NODE_STRIDE)
                .map(|c| c.load(Ordering::Relaxed))
                .sum();
            *result.lock().unwrap() = SearchResult {
                best_move: best,
                ponder,
                depth,
                score,
                nodes,
            };
            *state_out.lock().unwrap() = Some(state);
            // Publish completion before bestmove so a GUI can immediately issue the next go.
            done.store(true, Ordering::Release);
            if best.is_none() {
                println!("bestmove 0000");
            } else if ponder.is_ok() {
                println!("bestmove {} ponder {}", best, ponder);
            } else {
                println!("bestmove {}", best);
            }
            let _ = signal.send(());
        }))
        .expect("coordinator stopped");
    task
}

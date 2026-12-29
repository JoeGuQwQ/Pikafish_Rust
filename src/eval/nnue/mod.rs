//! NNUE networks: zstd decompression, architecture detection and evaluation.

pub mod features;
pub mod k6h4;
pub mod simd;
pub mod zstd;

use std::path::{Path, PathBuf};

use crate::position::Position;
use crate::types::Value;

pub const DEFAULT_NETWORK_NAME: &str = "pikafish.nnue";

#[derive(Debug)]
pub struct NetError(pub String);

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for NetError {}

impl From<zstd::ZstdError> for NetError {
    fn from(e: zstd::ZstdError) -> Self {
        NetError(e.to_string())
    }
}
impl From<k6h4::NetError> for NetError {
    fn from(e: k6h4::NetError) -> Self {
        NetError(e.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArchitectureKind {
    K6h4FullThreats,
}

impl ArchitectureKind {
    pub fn name(self) -> &'static str {
        match self {
            ArchitectureKind::K6h4FullThreats => {
                "K6H4 + FullThreats (32 layer stacks)"
            }
        }
    }
}

pub enum NetworkKind {
    K6h4(k6h4::K6h4Network),
}

/// Architecture adapter entry point: inspects the decompressed network header
/// and either claims the file (returning the parsed network) or returns `None`
/// to let other registered architectures try.
pub type ArchitectureLoader =
    fn(&[u8]) -> Result<Option<(NetworkKind, ArchitectureKind)>, NetError>;

/// Registered architecture adapters. New architectures are added here after
/// implementing their module (see docs/NNUE_ARCHITECTURE.md).
pub const ARCHITECTURE_LOADERS: &[ArchitectureLoader] = &[k6h4::try_load as ArchitectureLoader];

pub fn load_raw(raw: &[u8]) -> Result<(NetworkKind, ArchitectureKind), NetError> {
    for loader in ARCHITECTURE_LOADERS {
        if let Some(found) = loader(raw)? {
            return Ok(found);
        }
    }
    if raw.len() < 8 {
        return Err(NetError("network file too short to contain a header".into()));
    }
    let version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let hash = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    Err(NetError(format!(
        "unsupported network architecture (version {:#010x}, hash {:#010x}); supported: K6H4 + FullThreats",
        version, hash
    )))
}

/// A loaded NNUE network (architecture-independent front end).
pub struct Network {
    pub kind: NetworkKind,
    pub path: PathBuf,
    pub architecture: ArchitectureKind,
}

impl Network {
    /// Loads and validates a network file. `path` may be relative to the current
    /// working directory.
    pub fn load_file(path: &Path) -> Result<Network, NetError> {
        let compressed = std::fs::read(path).map_err(|e| {
            NetError(format!(
                "cannot read network file '{}': {}",
                path.display(),
                e
            ))
        })?;
        let raw = zstd::decompress(&compressed)
            .map_err(|e| NetError(format!("cannot decompress '{}': {}", path.display(), e)))?;
        let (kind, architecture) = load_raw(&raw)?;
        let net = Network {
            kind,
            path: path.to_path_buf(),
            architecture,
        };
        net.select_fastest_backend();
        Ok(net)
    }

    /// Benchmarks the supported SIMD backends once per process on the loaded
    /// network and selects the fastest one (mirroring the reference universal
    /// binary's startup speed test).
    pub fn select_fastest_backend(&self) {
        static SELECTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        SELECTED.get_or_init(|| {
            let cands = simd::supported_backends();
            if cands.len() <= 1 {
                simd::set_backend(cands[0]);
                return;
            }
            let mut pos = Position::default();
            if pos
                .set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
                .is_err()
            {
                simd::set_backend(cands[cands.len() - 1]);
                return;
            }
            let mut best = cands[0];
            let mut best_time = u128::MAX;
            for &b in &cands {
                simd::set_backend(b);
                let mut cache = self.new_acc_cache();
                let mut acc = self.derive_full_cached(&pos, &mut cache);
                let _ = self.evaluate_state(&acc, &pos);
                let mut best_round = u128::MAX;
                for _ in 0..2 {
                    let t = std::time::Instant::now();
                    for _ in 0..150 {
                        acc = self.derive_full_cached(&pos, &mut cache);
                    }
                    for _ in 0..300 {
                        let _ = self.evaluate_state(&acc, &pos);
                    }
                    let el = t.elapsed().as_nanos();
                    if el < best_round {
                        best_round = el;
                    }
                }
                if best_round < best_time {
                    best_time = best_round;
                    best = b;
                }
            }
            simd::set_backend(best);
        });
    }

    /// Searches for the network file: current working directory first, then the
    /// executable directory. Relative paths are also resolved in that order.
    pub fn locate(name: &str) -> Option<PathBuf> {
        let p = Path::new(name);
        if p.is_absolute() {
            return if p.is_file() { Some(p.to_path_buf()) } else { None };
        }
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    }

    pub fn new_acc_state(&self) -> k6h4::AccState {
        k6h4::AccState::empty()
    }

    pub fn derive_full(&self, pos: &Position) -> k6h4::AccState {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::derive_full(net, pos),
        }
    }

    pub fn new_acc_cache(&self) -> k6h4::AccCache {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::AccCache::new(net),
        }
    }

    pub fn derive_full_cached(
        &self,
        pos: &Position,
        cache: &mut k6h4::AccCache,
    ) -> k6h4::AccState {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::derive_full_cached(net, pos, cache),
        }
    }

    pub fn derive_incremental(
        &self,
        parent: &k6h4::AccState,
        pos: &Position,
        dirties: &crate::types::Dirties,
    ) -> k6h4::AccState {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::derive_incremental(net, parent, pos, dirties),
        }
    }

    #[inline]
    pub(crate) fn derive_both_into(
        &self,
        parent: &k6h4::AccState,
        dirties: &crate::types::Dirties,
        out: &mut k6h4::AccState,
    ) {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::derive_both_into(net, parent, dirties, out),
        }
    }

    pub fn derive_perspective_into(
        &self,
        parent: &k6h4::AccState,
        dirties: &crate::types::Dirties,
        pos: &Position,
        c: usize,
        out: &mut k6h4::AccState,
    ) {
        match &self.kind {
            NetworkKind::K6h4(net) => {
                k6h4::derive_perspective_into(net, parent, dirties, pos, c, out)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn derive_perspective_backward_into(
        &self,
        newer: &k6h4::AccState,
        dirties: &crate::types::Dirties,
        c: usize,
        attack_bucket: usize,
        king_bucket: usize,
        mirror: bool,
        older: &mut k6h4::AccState,
    ) {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::derive_perspective_backward_into(
                net,
                newer,
                dirties,
                c,
                attack_bucket,
                king_bucket,
                mirror,
                older,
            ),
        }
    }

    pub fn refresh_perspective_cached(
        &self,
        out: &mut k6h4::AccState,
        pos: &Position,
        c: usize,
        cache: &mut k6h4::AccCache,
    ) {
        match &self.kind {
            NetworkKind::K6h4(net) => {
                k6h4::refresh_perspective_cached(out, net, pos, c, cache)
            }
        }
    }

    /// Raw NNUE evaluation (internal units, side to move perspective).
    #[inline(always)]
    pub(crate) fn evaluate_with(&self, backend: simd::Backend, state: &k6h4::AccState, pos: &Position) -> Value {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::evaluate_with(backend, net, state, pos),
        }
    }

    pub fn evaluate_state(&self, state: &k6h4::AccState, pos: &Position) -> Value {
        match &self.kind {
            NetworkKind::K6h4(net) => k6h4::evaluate_state(net, state, pos),
        }
    }

    /// Description string for `uci`/logs.
    pub fn description(&self) -> String {
        format!(
            "NNUE evaluation using {} ({})",
            self.path.display(),
            self.architecture.name()
        )
    }
}

//! Optional ray-space backends. The bitboard backend remains the default on
//! machines where gathering board bytes costs more than the scalar lookups.
#[cfg(all(
    target_arch = "x86_64",
    any(test, feature = "simd-threats", feature = "simd-see")
))]
mod imp {
    //! Four 16-byte lanes per focus: nine orthogonal, two diagonal and two horse slots.
    //! Unused bytes are always zero. Neither SIMD path reads beyond the 90-square board.
    use crate::{attacks::*, bitboard::*, types::*};
    use std::sync::OnceLock;
    const ORTH: u64 = 0x01ff_01ff_01ff_01ff;
    const ONE: u64 = 0x0001_0001_0001_0001;
    const DIAG: u64 = ONE << 9;

    #[repr(align(64))]
    struct Map {
        sq: [u8; 64],
        slot: [u64; 90],
        incoming: [u8; 64],
        shuffle: [[u8; 64]; 6],
        out: [[u64; 8]; 2],
    }
    const KIND: [u8; 16] = [0, 1, 2, 4, 8, 32, 64, 128, 0, 1, 2, 4, 16, 32, 64, 128];
    fn build(s: usize) -> Map {
        let mut m = Map {
            sq: [127; 64],
            slot: [0; 90],
            incoming: [0; 64],
            shuffle: [[128; 64]; 6],
            out: [[0; 8]; 2],
        };
        for (lane, (dx, dy)) in [(1i32, 0i32), (0, 1), (-1, 0), (0, -1)]
            .into_iter()
            .enumerate()
        {
            for i in 0..13 {
                let (a, b) = match i {
                    0..=8 => (i + 1, 0),
                    9 => (1, 1),
                    10 => (2, 2),
                    11 => (2, 1),
                    _ => (1, 2),
                };
                let x = (s % 9) as i32 + a * dx - b * dy;
                let y = (s / 9) as i32 + a * dy + b * dx;
                if !(0..9).contains(&x) || !(0..10).contains(&y) {
                    continue;
                }
                let j = lane * 16 + i as usize;
                let q = (9 * y + x) as usize;
                m.sq[j] = q as u8;
                m.slot[q] = 1u64 << j;
                let block = q / 16;
                m.shuffle[block][j] = (q - (16 * block).min(74)) as u8;
                let bit = square_bb(q);
                for (k, bb) in [
                    (8, pawn_attacks_to(Color::White, s)),
                    (16, pawn_attacks_to(Color::Black, s)),
                    (32, knight_to_attacks(s, 0)),
                    (64, bishop_attacks(s, 0)),
                    (2, advisor_attacks(s)),
                    (128, king_attacks(s)),
                ] {
                    if bb & bit != 0 {
                        m.incoming[j] |= k;
                    }
                }
                for c in [Color::White, Color::Black] {
                    for (pt, bb) in [
                        (PAWN, pawn_attacks(c, s)),
                        (KNIGHT, knight_attacks(s, 0)),
                        (BISHOP, bishop_attacks(s, 0)),
                        (ADVISOR, advisor_attacks(s)),
                        (KING, king_attacks(s)),
                    ] {
                        if bb & bit != 0 {
                            m.out[c.index()][pt as usize] |= 1 << j;
                        }
                    }
                }
            }
        }
        m
    }
    static MAPS: OnceLock<Vec<Map>> = OnceLock::new();
    #[derive(Clone, Copy)]
    struct Masks {
        occ: u64,
        rooks: u64,
        cannons: u64,
        incoming: u64,
        black: u64,
        kings: u64,
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(board: &[u8; 90], m: &Map) -> Masks {
        use std::arch::x86_64::*;
        let row = |k: usize| {
            _mm256_broadcastsi128_si256(_mm_loadu_si128(
                board.as_ptr().add((16 * k).min(74)).cast(),
            ))
        };
        let v: [__m256i; 2] = std::array::from_fn(|h| {
            let at = |k: usize| {
                let perm = _mm256_loadu_si256(m.shuffle[k].as_ptr().add(h * 32).cast());
                _mm256_shuffle_epi8(row(k), perm)
            };
            let a = _mm256_or_si256(at(0), at(1));
            let b = _mm256_or_si256(at(2), at(3));
            let c = _mm256_or_si256(at(4), at(5));
            _mm256_or_si256(_mm256_or_si256(a, b), c)
        });
        let mut r = Masks {
            occ: 0,
            rooks: 0,
            cannons: 0,
            incoming: 0,
            black: 0,
            kings: 0,
        };
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KIND.as_ptr().cast()));
        for h in 0..2 {
            let p = _mm256_shuffle_epi8(lut, v[h]);
            let inc = _mm256_loadu_si256(m.incoming.as_ptr().add(32 * h).cast());
            let nonzero = |x| {
                ((!_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_setzero_si256()))) as u32
                    as u64)
                    << (h * 32)
            };
            r.occ |= nonzero(v[h]);
            r.black |= nonzero(_mm256_and_si256(v[h], _mm256_set1_epi8(8)));
            r.kings |= (_mm256_movemask_epi8(p) as u32 as u64) << (32*h);
            r.rooks |= nonzero(_mm256_and_si256(p, _mm256_set1_epi8(1)));
            r.cannons |= nonzero(_mm256_and_si256(p, _mm256_set1_epi8(4)));
            r.incoming |= nonzero(_mm256_and_si256(p, inc));
        }
        r
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn vbmi(board: &[u8; 90], m: &Map) -> Masks {
        use std::arch::x86_64::*;
        let index = _mm512_loadu_si512(m.sq.as_ptr().cast());
        let a = _mm512_loadu_si512(board.as_ptr().cast());
        let b = _mm512_maskz_loadu_epi8((1u64 << 26) - 1, board.as_ptr().add(64).cast());
        let v = _mm512_permutex2var_epi8(a, index, b);
        let p = _mm512_shuffle_epi8(
            _mm512_broadcast_i32x4(_mm_loadu_si128(KIND.as_ptr().cast())),
            v,
        );
        Masks {
            occ: _mm512_test_epi8_mask(v, v),
            black: _mm512_test_epi8_mask(v, _mm512_set1_epi8(8)),
            kings: _mm512_movepi8_mask(p),
            rooks: _mm512_test_epi8_mask(p, _mm512_set1_epi8(1)),
            cannons: _mm512_test_epi8_mask(p, _mm512_set1_epi8(4)),
            incoming: _mm512_test_epi8_mask(p, _mm512_loadu_si512(m.incoming.as_ptr().cast())),
        }
    }

    #[inline]
    fn pop(x: &mut u64) -> usize {
        let i = x.trailing_zeros() as usize;
        *x &= *x - 1;
        i
    }
    #[inline]
    fn squares(m: &Map, mut x: u64) -> u128 {
        let mut b = 0;
        while x != 0 {
            b |= square_bb(m.sq[pop(&mut x)] as usize);
        }
        b
    }
    pub(crate) struct Rays {
        pub out: u128,
        pub incoming: u128,
        pub first: u128,
        pub second: u128,
    }
    #[inline]
    pub(crate) fn rays(board: &[u8; 90], s: usize, pc: u8, removed: Option<usize>) -> Option<Rays> {
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (board, s, pc, removed);
            None
        }
        #[cfg(target_arch = "x86_64")]
        {
            type Kernel = unsafe fn(&[u8; 90], &Map) -> Masks;
            static K: OnceLock<Option<Kernel>> = OnceLock::new();
            let f = (*K.get_or_init(|| {
                if is_x86_feature_detected!("avx512vbmi")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512f")
                {
                    Some(vbmi)
                } else if is_x86_feature_detected!("avx2") {
                    Some(avx2)
                } else {
                    None
                }
            }))?;
            let m = &MAPS.get_or_init(|| (0..90).map(build).collect())[s];
            // SAFETY: the cached kernel is selected only after OS-aware feature detection.
            let mut v = unsafe { f(board, m) };
            if let Some(from) = removed {
                v.occ &= !m.slot[from];
            }
            // Sentinel bits prevent borrow from an empty lane changing its neighbour.
            let pick = |bits: u64| {
                let x = (bits & ORTH) | (ONE << 9);
                first_with_sentinel(x)
            };
            let a = pick(v.occ);
            let b = pick(v.occ ^ a);
            let diag = v.occ & DIAG;
            let incoming = v.incoming & v.occ & !((diag << 1) | (diag << 2) | (diag << 3));
            let legs = v.occ & ONE;
            let out = match type_of(pc) {
                ROOK => a,
                CANNON => b,
                pt => {
                    m.out[color_of(pc).index()][pt as usize]
                        & v.occ
                        & !((diag << 1) | (legs << 11) | (legs.rotate_right(16) << 12))
                }
            };
            let (out, incoming) = if removed.is_some() {
                (0, incoming | (a & v.rooks) | (b & v.cannons))
            } else {
                (out, incoming)
            };
            Some(Rays {
                out: squares(m, out),
                incoming: squares(m, incoming),
                first: squares(m, a),
                second: squares(m, b),
            })
        }
    }
    include!("ray_exchange.rs");

    #[inline]
    fn first_with_sentinel(x: u64) -> u64 {
        x & !x.wrapping_sub(ONE) & ORTH
    }
}
#[cfg(all(target_arch = "x86_64", test))]
pub(crate) use imp::rays;
#[cfg(all(
    target_arch = "x86_64",
    any(test, feature = "simd-threats", feature = "simd-see")
))]
pub(crate) use imp::Rays;
#[cfg(not(all(
    target_arch = "x86_64",
    any(test, feature = "simd-threats", feature = "simd-see")
)))]
pub(crate) struct Rays {
    pub out: u128,
    pub incoming: u128,
    pub first: u128,
    pub second: u128,
}
#[inline(always)]
pub(crate) fn dirty_rays(board: &[u8; 90], s: usize, pc: u8) -> Option<Rays> {
    #[cfg(all(target_arch = "x86_64", feature = "simd-threats"))]
    {
        imp::rays(board, s, pc, None)
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "simd-threats")))]
    {
        let _ = (board, s, pc);
        None
    }
}
#[cfg(all(target_arch = "x86_64", feature = "simd-see"))]
pub(crate) use imp::exchange;
#[cfg(all(target_arch = "x86_64", feature = "simd-threats"))]
pub(crate) use imp::{record_changes, record_swap};

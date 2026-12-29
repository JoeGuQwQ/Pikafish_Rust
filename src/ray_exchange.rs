// The same slot numbering is used for SIMD gathering and all exchange plies.
#[cfg(any(feature = "simd-see", feature = "simd-threats"))]
#[inline]
fn gather(board: &[u8; 90], focus: usize) -> Option<(&'static Map, Masks)> {
    type Kernel = unsafe fn(&[u8; 90], &Map) -> Masks;
    static KERNEL: OnceLock<Option<Kernel>> = OnceLock::new();
    let kernel = (*KERNEL.get_or_init(|| {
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
    let map = &MAPS.get_or_init(|| (0..90).map(build).collect())[focus];
    // SAFETY: the cached pointer has passed the OS-aware ISA checks above.
    Some((map, unsafe { kernel(board, map) }))
}

#[inline]
fn nearest(bits: u64) -> u64 {
    first_with_sentinel((bits & ORTH) | DIAG)
}

#[inline]
fn nonsliders(v: Masks, occ: u64) -> u64 {
    let blocked = occ & DIAG;
    v.incoming & occ & !((blocked << 1) | (blocked << 2) | (blocked << 3))
}

#[cfg(feature = "simd-see")]
fn project(map: &Map, mut b: u128) -> u64 {
    let mut slots = 0;
    while b != 0 {
        slots |= map.slot[pop_lsb(&mut b)];
    }
    slots
}

// Match the reference tie-break: first by SEE rank, then by board index,
// not ray index. An off-ray pinner cannot disappear during this exchange.
#[cfg(feature = "simd-see")]
pub(crate) fn exchange(
    pos: &crate::position::Position,
    from: usize,
    to: usize,
    mut swap: i32,
) -> Option<bool> {
    let (map, v) = gather(&pos.board, to)?;
    let mut occ = v.occ & !map.slot[from];
    let initial = occ;
    let mut stm = pos.side_to_move.flip();
    let mut result = 1;
    let flying = nonsliders(v, occ) & v.kings != 0;
    let sliders = v.rooks | if flying { v.kings } else { 0 };
    let mut pins = [None; 2];
    let mut first_turn = true;
    let mut king_taken = false;
    loop {
        let first = nearest(occ);
        let second = nearest(occ ^ first);
        let attacks = nonsliders(v, occ) | (first & sliders) | (second & v.cannons);
        let mut candidates = attacks
            & if stm == Color::Black {
                v.black
            } else {
                !v.black
            };
        if king_taken {
            return Some((result != 0) ^ (candidates != 0));
        }
        if candidates == 0 {
            break;
        }
        if first_turn {
            first_turn = false;
            if (pos.blockers_for_king(stm) & square_bb(from) != 0
                || pos.check_squares(BISHOP) & square_bb(to) != 0)
                && (!pos.empty(to) || !aligned(from, to, pos.king_square(stm)))
            {
                candidates &= v.kings;
            }
        }
        let raw = pos.pinners(stm.flip());
        if raw != 0 {
            let &(pinners, blocked) = &*pins[stm.index()].get_or_insert_with(|| {
                let live = raw & (pos.pieces() ^ square_bb(from) ^ square_bb(to));
                let mapped = project(map, live) & initial;
                let mask = if mapped.count_ones() == live.count_ones() {
                    mapped
                } else {
                    u64::MAX
                };
                (mask, project(map, pos.blockers_for_king(stm)))
            });
            if pinners & occ != 0 {
                candidates &= !blocked;
            }
        }
        if candidates == 0 {
            break;
        }
        result ^= 1;
        let categories = [
            (ONE & !sliders, PAWN_VALUE),
            (DIAG << 1, BISHOP_VALUE),
            (DIAG, ADVISOR_VALUE),
            (v.cannons, CANNON_VALUE),
            (ONE * 0x1800, KNIGHT_VALUE),
            (v.rooks, ROOK_VALUE),
            (v.kings, 0),
        ];
        let (mask, value) = categories.into_iter().find(|(m, _)| m & candidates != 0)?;
        king_taken = value == 0;
        if !king_taken {
            swap = value - swap;
            if swap < result {
                break;
            }
        }
        let mut choices = mask & candidates;
        let mut sq = map.sq[pop(&mut choices)];
        while choices != 0 {
            sq = sq.min(map.sq[pop(&mut choices)]);
        }
        occ ^= map.slot[sq as usize];
        stm = stm.flip();
    }
    Some(result != 0)
}

#[cfg(feature = "simd-threats")]
#[inline(always)]
fn record_direct(
    board: &[u8; 90], m: &Map, v: Masks, s: usize, pc: u8, add: bool, d: &mut DirtyThreats,
) -> (u64, u64, u64) {
    let first = nearest(v.occ);
    let second = nearest(v.occ ^ first);
    let legs = v.occ & ONE;
    let mut out = match type_of(pc) {
        ROOK => first,
        CANNON => second,
        pt => {
            m.out[color_of(pc).index()][pt as usize]
                & v.occ
                & !(((v.occ & DIAG) << 1) | (legs << 11) | (legs.rotate_right(16) << 12))
        }
    };
    while out != 0 {
        let q = m.sq[pop(&mut out)] as usize;
        d.push(pc, board[q], s, q, add);
    }
    let sliders = (first & v.rooks) | (second & v.cannons);
    let mut incoming = sliders | nonsliders(v, v.occ);
    while incoming != 0 {
        let q = m.sq[pop(&mut incoming)] as usize;
        d.push(board[q], pc, q, s, add);
    }
    (first, second, sliders)
}

// Replacing a captured piece does not change any ray's occupancy: the focus
// itself has no slot. Reuse one gather for both sets of direct threats.
#[cfg(feature = "simd-threats")]
pub(crate) fn record_swap(
    board: &[u8; 90], s: usize, old: u8, new: u8, d: &mut DirtyThreats,
) -> bool {
    let Some((m, v)) = gather(board, s) else {
        return false;
    };
    record_direct(board, m, v, s, old, false, d);
    record_direct(board, m, v, s, new, true, d);
    true
}

#[cfg(feature = "simd-threats")]
pub(crate) fn record_changes<const DISCOVER: bool>(
    pos: &crate::position::Position,
    s: usize,
    pc: u8,
    add: bool,
    d: &mut DirtyThreats,
) -> bool {
    let board = &pos.board;
    let Some((m, v)) = gather(board, s) else {
        return false;
    };
    let (first, second, sliders) = record_direct(board, m, v, s, pc, add, d);
    if !DISCOVER {
        return true;
    }
    // A rook or a cannon behind one screen sees the opposite first blocker
    // when the focus disappears. A closer cannon instead loses its screen.
    let mut sources = sliders | (first & v.cannons);
    while sources != 0 {
        let i = pop(&mut sources);
        let q = m.sq[i] as usize;
        let other = 0x1ffu64 << ((i & 48) ^ 32);
        let screen = first & v.cannons & (1 << i) != 0;
        for (targets, sign) in [
            (first & other, add == screen),
            (if screen { second & other } else { 0 }, !add),
        ] {
            if targets != 0 {
                let t = m.sq[targets.trailing_zeros() as usize] as usize;
                d.push(board[q], board[t], q, t, sign);
            }
        }
    }
    // A horse leg or elephant eye at the focus uncovers a leaper attack.
    let mut near = (unconstrained_king_attacks(s) & pos.pieces_type(KNIGHT))
        | (unconstrained_advisor_attacks(s) & pos.pieces_type(BISHOP));
    while near != 0 {
        let q = pop_lsb(&mut near);
        let mut targets = leaper_pass_bb(q, s) & pos.pieces();
        while targets != 0 {
            let t = pop_lsb(&mut targets);
            d.push(board[q], board[t], q, t, !add);
        }
    }
    true
}

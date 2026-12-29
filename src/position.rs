//! Xiangqi position representation with make/unmake and rule adjudication.

use std::cell::Cell;

use crate::attacks::*;
use crate::bitboard::*;
use crate::eval::nnue::features::{
    k6h4_mid_encoding_table, requires_mid_mirror_enc, K6H4_MID_BALANCE,
};
use crate::types::*;
use crate::zobrist;

pub const MAX_HIST: usize = 512;
pub const FILTER_SIZE: usize = 1 << 14;

/// Only the child history keys are exposed while the board is being updated.
pub(crate) struct ChildKeys {
    pub pawn: Key,
    pub minor: Key,
    pub non_pawn: [Key; 2],
    pub has_rook: bool,
}

#[cfg(test)]
#[test]
fn prefetch_key_and_child_keys_match_full_rebuild() {
    const BOARD: &str = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR";
    let mut pos = Position::default();
    let mut rebuilt = Position::default();
    let mut dirty = Dirties::default();
    for side in ["w", "b"] {
        for clock in [12, 13, 20, 21] {
            pos.set(&format!("{BOARD} {side} - - {clock} 1")).unwrap();
            let parent = *pos.st();
            let fen = pos.fen();
            let mut saw_capture = false;
            let mut saw_quiet = false;
            for m in crate::movegen::generate_legal(&pos) {
                let capture = pos.capture(m);
                saw_capture |= capture;
                saw_quiet |= !capture;
                let check = pos.gives_check(m);
                let hint = pos.prefetch_key(m);
                pos.do_move_with_check(m, check, &mut dirty);
                rebuilt.set(&pos.fen()).unwrap();
                let raw = rebuilt.st().key;
                let mut expected = raw;
                if !capture && clock >= 13 {
                    expected ^= make_key(((clock - 13) / 8) as u64) << 1;
                }
                assert_eq!(hint, expected);
                assert_eq!(pos.st().key, raw);
                assert_eq!(pos.st().pawn_key, rebuilt.st().pawn_key);
                assert_eq!(pos.st().minor_piece_key, rebuilt.st().minor_piece_key);
                assert_eq!(pos.st().non_pawn_key, rebuilt.st().non_pawn_key);
                assert_eq!(pos.st().rule60, if capture { 0 } else { clock + 1 });
                pos.undo_move(m);
                assert_eq!(pos.fen(), fen);
                assert_eq!(pos.st().key, parent.key);

                // A filter hit changes quiet prefetches, never the stored raw key.
                let slot = raw as usize & (FILTER_SIZE - 1);
                assert_eq!(pos.filter[slot], 0);
                pos.filter[slot] = 1;
                if !capture {
                    expected ^= make_key(14) << 1;
                }
                assert_eq!(pos.prefetch_key(m), expected);
                pos.do_move_with_check(m, check, &mut dirty);
                assert_eq!(pos.st().key, raw);
                pos.undo_move(m);
                assert_eq!(pos.filter[slot], 1);
                pos.filter[slot] = 0;
                assert_eq!(pos.st().key, parent.key);
            }
            assert!(saw_capture && saw_quiet);
            pos.do_null_move();
            assert_eq!(pos.st().key, parent.key ^ zobrist::side());
            pos.undo_null_move();
            assert_eq!(pos.fen(), fen);
            assert_eq!(pos.st().key, parent.key);
        }
    }
}

#[test]
fn history_hint_matches_child_after_last_rook_capture() {
    let mut pos = Position::default();
    pos.set("4k4/9/9/9/9/4P4/9/9/r8/2N1K4 w - - 0 1").unwrap();
    let mut dirty = Dirties::default();
    let mut moves_seen = 0;
    let mut last_rook_captures = 0;
    for m in crate::movegen::generate_legal(&pos) {
        let capture = pos.capture(m);
        let mut hint = None;
        pos.do_move_with_hint(m, pos.gives_check(m), &mut dirty, |k| hint = Some(k));
        let keys = hint.unwrap();
        assert_eq!(keys.pawn, pos.pawn_key());
        assert_eq!(keys.minor, pos.minor_piece_key());
        assert_eq!(keys.non_pawn, [pos.non_pawn_key(Color::White), pos.non_pawn_key(Color::Black)]);
        assert_eq!(keys.has_rook, pos.pieces_type(ROOK) != 0);
        if capture && !keys.has_rook {
            last_rook_captures += 1;
        }
        moves_seen += 1;
        pos.undo_move(m);
    }
    assert!(last_rook_captures > 0 && moves_seen > last_rook_captures);
}

#[derive(Clone, Copy)]
pub struct StateInfo {
    // Copied on move
    pub pawn_key: Key,
    pub minor_piece_key: Key,
    pub non_pawn_key: [Key; 2],
    pub major_material: [Value; 2],
    pub check10: [i32; 2],
    pub rule60: i32,
    pub plies_from_null: i32,
    pub rep_window: i32,

    // Recalculated on move
    pub key: Key,
    pub checkers_bb: Bitboard,
    pub captured_piece: u8,
    pub mv: Move,
    pub piece_placement: [u8; 45],
}

impl Default for StateInfo {
    fn default() -> Self {
        StateInfo {
            pawn_key: 0,
            minor_piece_key: 0,
            non_pawn_key: [0; 2],
            major_material: [0; 2],
            check10: [0; 2],
            rule60: 0,
            plies_from_null: 0,
            rep_window: 0,
            key: 0,
            checkers_bb: 0,
            captured_piece: NO_PIECE,
            mv: Move::NONE,
            piece_placement: [0; 45],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RepetitionRule {
    AsianRule,
    ChineseRule,
    SkyRule,
    ComputerRule,
    YitianRule,
    AllowChase,
    NoJudgement,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DrawRule {
    None,
    DrawAsBlackWin,
    DrawAsRedWin,
    DrawRepAsBlackWin,
    DrawRepAsRedWin,
}

#[derive(Clone, Copy, Debug)]
pub struct RuleSettings {
    pub repetition: RepetitionRule,
    pub draw_rule: DrawRule,
    pub sixty_move_rule: bool,
    pub rule60_max_ply: i32,
}

impl Default for RuleSettings {
    fn default() -> Self {
        RuleSettings {
            repetition: RepetitionRule::AsianRule,
            draw_rule: DrawRule::None,
            sixty_move_rule: true,
            rule60_max_ply: 120,
        }
    }
}

const DRAW_REMAP_VALUE: Value = VALUE_MATE_IN_MAX_PLY - 1;

#[derive(Clone, Copy, Default)]
pub struct ExtraBitboards {
    pub blockers_for_king: [Bitboard; 2],
    pub pinners: [Bitboard; 2],
    pub check_squares: [Bitboard; 8],
    pub valid: bool,
}

#[derive(Clone)]
pub struct Position {
    pub board: [u8; 90],
    pub by_type_bb: [Bitboard; 8],
    pub by_color_bb: [Bitboard; 2],
    pub piece_count: [i32; 16],
    /// Incrementally maintained packed nibble board (used for repetition checks).
    pub board_pack: [u8; 45],
    /// Incrementally maintained mid-mirror encoding per color.
    pub mid_encoding: [u64; 2],
    pub game_ply: i32,
    pub side_to_move: Color,
    pub filter: Vec<u8>,
    pub id_board: [i32; 90],
    pub state_idx: usize,
    pub state_infos: Box<[StateInfo]>,
    /// Lazily computed opponent threats cache, indexed by state_idx.
    pub threats_cache: Box<[Cell<[Bitboard; 8]>]>,
    /// Lazily computed check squares / blockers / pinners, indexed by state_idx.
    pub extra_cache: Box<[Cell<ExtraBitboards>]>,
    pub rule_settings: RuleSettings,
}

impl Default for Position {
    fn default() -> Self {
        Position {
            board: [NO_PIECE; 90],
            by_type_bb: [0; 8],
            by_color_bb: [0; 2],
            piece_count: [0; 16],
            board_pack: [0u8; 45],
            mid_encoding: [K6H4_MID_BALANCE; 2],
            game_ply: 0,
            side_to_move: Color::White,
            filter: vec![0u8; FILTER_SIZE],
            id_board: [0; 90],
            state_idx: 0,
            state_infos: vec![StateInfo::default(); MAX_HIST].into_boxed_slice(),
            threats_cache: vec![Cell::new([0u128; 8]); MAX_HIST].into_boxed_slice(),
            extra_cache: vec![Cell::new(ExtraBitboards {
                blockers_for_king: [0; 2],
                pinners: [0; 2],
                check_squares: [0; 8],
                valid: false,
            }); MAX_HIST]
            .into_boxed_slice(),
            rule_settings: RuleSettings::default(),
        }
    }
}


/// Valid squares for each piece (identical table in both HalfKAv2_hm and K6H4).
pub fn valid_bb(pc: u8) -> Bitboard {
    match pc {
        W_ROOK | B_ROOK | W_CANNON | B_CANNON | W_KNIGHT | B_KNIGHT => HALF_BB[0] | HALF_BB[1],
        W_ADVISOR => ((RANK0_BB | RANK2_BB) & (FILE_D_BB | FILE_F_BB)) | (RANK1_BB & FILE_E_BB),
        B_ADVISOR => ((RANK7_BB | RANK9_BB) & (FILE_D_BB | FILE_F_BB)) | (RANK8_BB & FILE_E_BB),
        W_PAWN => PAWN_BB[0],
        B_PAWN => PAWN_BB[1],
        W_BISHOP => ((RANK0_BB | RANK4_BB) & (FILE_C_BB | FILE_G_BB))
            | (RANK2_BB & (FILE_A_BB | FILE_E_BB | FILE_I_BB)),
        B_BISHOP => ((RANK5_BB | RANK9_BB) & (FILE_C_BB | FILE_G_BB))
            | (RANK7_BB & (FILE_A_BB | FILE_E_BB | FILE_I_BB)),
        W_KING => HALF_BB[0] & PALACE & !FILE_F_BB,
        B_KING => HALF_BB[1] & PALACE,
        _ => 0,
    }
}

impl Position {
    // ---------- accessors ----------

    #[inline(always)]
    pub fn st(&self) -> &StateInfo {
        &self.state_infos[self.state_idx]
    }

    #[inline(always)]
    pub fn piece_on(&self, s: usize) -> u8 {
        self.board[s]
    }

    #[inline(always)]
    pub fn pieces(&self) -> Bitboard {
        self.by_type_bb[0]
    }
    #[inline(always)]
    pub fn pieces_type(&self, pt: u8) -> Bitboard {
        self.by_type_bb[pt as usize]
    }
    #[inline(always)]
    pub fn pieces_color(&self, c: Color) -> Bitboard {
        self.by_color_bb[c.index()]
    }
    #[inline(always)]
    pub fn pieces_color_type(&self, c: Color, pt: u8) -> Bitboard {
        self.by_color_bb[c.index()] & self.by_type_bb[pt as usize]
    }
    #[inline(always)]
    pub fn count_color_type(&self, c: Color, pt: u8) -> i32 {
        self.piece_count[make_piece(c, pt) as usize]
    }
    #[inline(always)]
    pub fn count_type(&self, pt: u8) -> i32 {
        self.piece_count[make_piece(Color::White, pt) as usize]
            + self.piece_count[make_piece(Color::Black, pt) as usize]
    }
    #[inline(always)]
    pub fn king_square(&self, c: Color) -> usize {
        let b = self.pieces_color_type(c, KING);
        lsb(b)
    }

    #[inline(always)]
    pub fn checkers(&self) -> Bitboard {
        self.st().checkers_bb
    }
    #[inline(always)]
    pub fn major_material(&self, c: Color) -> Value {
        self.st().major_material[c.index()]
    }
    #[inline(always)]
    pub fn total_major_material(&self) -> Value {
        self.st().major_material[0] + self.st().major_material[1]
    }
    #[inline(always)]
    pub fn rule60_count(&self) -> i32 {
        self.st().rule60
    }
    #[inline(always)]
    pub fn game_ply(&self) -> i32 {
        self.game_ply
    }
    #[inline(always)]
    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }
    #[inline(always)]
    pub fn key(&self) -> Key {
        let _t = crate::prof::Timer::new(crate::prof::KEY);
        let k = self.st().key;
        self.adjust_key60::<false>(k)
    }
    #[inline]
    pub fn adjust_key60<const AFTER_MOVE: bool>(&self, k: Key) -> Key {
        let st = self.st();
        let limit = 14 - (AFTER_MOVE as i32);
        let mut key = k;
        if st.rule60 >= limit {
            key ^= make_key(((st.rule60 - limit) / 8) as u64) << 1;
        }
        if self.filter[(k & (FILTER_SIZE as u64 - 1)) as usize] != 0 {
            key ^= make_key(14) << 1;
        }
        key
    }
    /// Computes the key of the position after `m` without making the move
    /// (used to prefetch the transposition table entry as early as possible,
    /// mirroring the reference `Position::prefetch_key`).
    #[inline]
    pub fn prefetch_key(&self, m: Move) -> Key {
        let from = m.from_sq();
        let to = m.to_sq();
        let pc = self.board[from];
        let captured = self.board[to];
        let psq = &zobrist::KEYS.psq[pc as usize];
        let mut k = self.st().key ^ zobrist::side() ^ psq[from] ^ psq[to];
        if captured != NO_PIECE {
            k ^= zobrist::psq(captured, to);
            return k;
        }
        let st = self.st();
        let limit = 13i32; // 14 - AfterMove(true)
        let filtered = self.filter[(k & (FILTER_SIZE as u64 - 1)) as usize] != 0;
        if st.rule60 >= limit {
            k ^= make_key(((st.rule60 - limit) / 8) as u64) << 1;
        }
        if filtered {
            k ^= make_key(14) << 1;
        }
        k
    }
    #[inline(always)]
    pub fn pawn_key(&self) -> Key {
        self.st().pawn_key ^ (self.side_to_move as u64)
    }
    #[inline(always)]
    pub fn minor_piece_key(&self) -> Key {
        self.st().minor_piece_key ^ (self.side_to_move as u64)
    }
    #[inline(always)]
    pub fn non_pawn_key(&self, c: Color) -> Key {
        self.st().non_pawn_key[c.index()] ^ (self.side_to_move as u64)
    }
    #[inline(always)]
    pub fn rep_window(&self) -> i32 {
        self.st().rep_window
    }
    #[inline(always)]
    pub fn empty(&self, s: usize) -> bool {
        self.board[s] == NO_PIECE
    }
    #[inline(always)]
    pub fn capture(&self, m: Move) -> bool {
        !self.empty(m.to_sq())
    }
    #[inline(always)]
    pub fn moved_piece(&self, m: Move) -> u8 {
        self.board[m.from_sq()]
    }
    #[inline(always)]
    pub fn captured_piece(&self) -> u8 {
        self.st().captured_piece
    }
    #[inline]
    pub fn ensure_extra(&self) {
        if self.extra_cache[self.state_idx].get().valid {
            return;
        }
        let mut e = ExtraBitboards::default();
        self.compute_extra_into(&mut e);
        e.valid = true;
        self.extra_cache[self.state_idx].set(e);
    }
    #[inline(always)]
    pub fn blockers_for_king(&self, c: Color) -> Bitboard {
        self.ensure_extra();
        self.extra_cache[self.state_idx].get().blockers_for_king[c.index()]
    }
    #[inline(always)]
    pub fn pinners(&self, c: Color) -> Bitboard {
        self.ensure_extra();
        self.extra_cache[self.state_idx].get().pinners[c.index()]
    }
    #[inline(always)]
    pub fn check_squares(&self, pt: u8) -> Bitboard {
        self.ensure_extra();
        self.extra_cache[self.state_idx].get().check_squares[pt as usize]
    }

    // ---------- piece placement ----------

    #[inline]
    fn set_pack_nibble(&mut self, s: usize, pc: u8) {
        if s < 45 {
            self.board_pack[s] = (self.board_pack[s] & 0xF0) | (pc & 0x0F);
        } else {
            self.board_pack[s - 45] = (self.board_pack[s - 45] & 0x0F) | ((pc & 0x0F) << 4);
        }
    }

    pub fn put_piece(&mut self, pc: u8, s: usize) {
        self.board[s] = pc;
        self.set_pack_nibble(s, pc);
        self.by_type_bb[0] |= square_bb(s);
        self.by_type_bb[type_of(pc) as usize] |= square_bb(s);
        self.by_color_bb[color_of(pc).index()] |= square_bb(s);
        self.piece_count[pc as usize] += 1;
        self.piece_count[make_piece(color_of(pc), 0) as usize] += 1;
        let c = color_of(pc).index();
        self.mid_encoding[c] =
            self.mid_encoding[c].wrapping_add(k6h4_mid_encoding_table()[pc as usize][s]);
    }

    pub fn remove_piece(&mut self, s: usize) {
        let pc = self.board[s];
        self.set_pack_nibble(s, 0);
        self.by_type_bb[0] ^= square_bb(s);
        self.by_type_bb[type_of(pc) as usize] ^= square_bb(s);
        self.by_color_bb[color_of(pc).index()] ^= square_bb(s);
        self.board[s] = NO_PIECE;
        self.piece_count[pc as usize] -= 1;
        self.piece_count[make_piece(color_of(pc), 0) as usize] -= 1;
        let c = color_of(pc).index();
        self.mid_encoding[c] =
            self.mid_encoding[c].wrapping_sub(k6h4_mid_encoding_table()[pc as usize][s]);
    }

    #[inline]
    pub fn move_piece(&mut self, from: usize, to: usize) {
        let pc = self.board[from];
        let from_to = square_bb(from) | square_bb(to);
        self.by_type_bb[0] ^= from_to;
        self.by_type_bb[type_of(pc) as usize] ^= from_to;
        self.by_color_bb[color_of(pc).index()] ^= from_to;
        self.board[from] = NO_PIECE;
        self.board[to] = pc;
        self.set_pack_nibble(from, 0);
        self.set_pack_nibble(to, pc);
        let c = color_of(pc).index();
        let tbl = &k6h4_mid_encoding_table()[pc as usize];
        self.mid_encoding[c] = self.mid_encoding[c]
            .wrapping_sub(tbl[from])
            .wrapping_add(tbl[to]);
    }

    // ---------- FEN ----------

    pub fn set(&mut self, fen_str: &str) -> Result<(), String> {
        let saved_rules = self.rule_settings;
        *self = Position::default();
        self.rule_settings = saved_rules;

        let mut it = fen_str.chars().peekable();
        let mut file = 0usize;
        let mut rank = 9i32;
        let mut num_pieces = 0;

        // 1. Piece placement
        loop {
            let ch = match it.next() {
                Some(c) => c,
                None => return Err("Invalid FEN. Unexpected end of stream.".into()),
            };
            if ch.is_whitespace() {
                break;
            }
            if ch.is_ascii_digit() {
                let d = ch as i32 - '0' as i32;
                if !(1..=9).contains(&d) {
                    return Err("Invalid FEN. Invalid number of squares to skip.".into());
                }
                file += d as usize;
                if file > FILE_NB {
                    return Err("Invalid FEN. Invalid file reached.".into());
                }
            } else if ch == '/' {
                if file != FILE_NB {
                    return Err(
                        "Invalid FEN. Trying to end rank when not at the end of it.".into()
                    );
                }
                rank -= 1;
                file = 0;
                if rank < 0 {
                    return Err("Invalid FEN. Invalid rank reached.".into());
                }
            } else {
                if file >= FILE_NB {
                    return Err("Invalid FEN. Invalid file reached.".into());
                }
                let pc = match piece_from_char(ch) {
                    Some(p) => p,
                    None => return Err(format!("Invalid FEN. Invalid piece: {}", ch)),
                };
                num_pieces += 1;
                if num_pieces > 32 {
                    return Err("Invalid FEN. More than 32 pieces on the board.".into());
                }
                self.put_piece(pc, make_square(file, rank as usize));
                file += 1;
            }
        }
        if rank != 0 || file != FILE_NB {
            return Err("Invalid FEN. Board state encoding ended but cursor not at end.".into());
        }
        if self.count_color_type(Color::White, KING) != 1 || self.count_color_type(Color::Black, KING) != 1
        {
            return Err("Unsupported position. Incorrect number of kings.".into());
        }

        let max_pieces = [0i32, 2, 2, 2, 5, 2, 2, 1];
        let names = ["", "rook", "advisor", "cannon", "pawn", "knight", "bishop", "king"];
        for c in [Color::White, Color::Black] {
            let who = if c == Color::White { "WHITE" } else { "BLACK" };
            for pt in [ROOK, ADVISOR, CANNON, PAWN, KNIGHT, BISHOP] {
                if self.count_color_type(c, pt) > max_pieces[pt as usize] {
                    return Err(format!(
                        "Unsupported position. {} has more than {} {}s.",
                        who, max_pieces[pt as usize], names[pt as usize]
                    ));
                }
            }
            for pt in [ADVISOR, PAWN, BISHOP, KING] {
                let mut allowed = valid_bb(make_piece(c, pt));
                // The NNUE mirroring feature does not allow white king on the right flank.
                if c == Color::White && pt == KING {
                    allowed = HALF_BB[0] & PALACE;
                }
                if self.pieces_color_type(c, pt) & !allowed != 0 {
                    return Err(format!(
                        "Unsupported position. {} {}(s) on invalid positions.",
                        who, names[pt as usize]
                    ));
                }
            }
        }

        // 2. Active colour
        let side = match it.next() {
            Some(c) => c,
            None => return Err("Invalid FEN. Unexpected end of stream.".into()),
        };
        if side != 'w' && side != 'b' {
            return Err(format!("Invalid FEN. Invalid side to move: {}", side));
        }
        self.side_to_move = if side == 'w' { Color::White } else { Color::Black };
        match it.next() {
            None => {
                // FEN ends right after the side to move; use defaults for the rest.
                self.apply_fen_tail("")?;
                return self.finish_fen_setup();
            }
            Some(c) if c.is_whitespace() => {}
            Some(_) => {
                return Err("Invalid FEN. Expected whitespace after side to move.".into());
            }
        }

        // Remaining fields: castling (ignored), rule60, fullmove.
        let tail: String = it.collect();
        self.apply_fen_tail(&tail)?;
        self.finish_fen_setup()
    }

    fn apply_fen_tail(&mut self, tail: &str) -> Result<(), String> {
        let mut fields = tail.split_whitespace();
        // Two ignored fields (castling placeholders), same as the reference format "- -".
        let _castling = fields.next();
        let _castling2 = fields.next();
        let rule60: i32 = match fields.next() {
            Some(v) => v
                .parse::<i32>()
                .map_err(|_| "Invalid FEN. Invalid halfmove clock.".to_string())?,
            None => 0,
        };
        let fullmove: i32 = match fields.next() {
            Some(v) => v
                .parse::<i32>()
                .map_err(|_| "Invalid FEN. Invalid fullmove number.".to_string())?,
            None => 1,
        };
        if !(0..=119).contains(&rule60) {
            return Err("Unsupported position. Rule60 counter out of range.".into());
        }
        if !(0..=100000).contains(&fullmove) {
            return Err("Unsupported position. Game ply out of range.".into());
        }
        self.game_ply = (2 * (fullmove - 1)).max(0) + (self.side_to_move == Color::Black) as i32;
        self.state_infos[0].rule60 = rule60;
        self.state_infos[0].check10 = [0, 0];
        self.state_infos[0].rep_window = 0;
        Ok(())
    }

    fn finish_fen_setup(&mut self) -> Result<(), String> {
        self.set_state();
        // Same rule as the reference: the side NOT to move must not be in check
        // (i.e. the side to move must not be able to capture the opponent king).
        let opp_king = self.king_square(self.side_to_move.flip());
        if self.checkers_to(self.side_to_move, opp_king, self.pieces()) != 0 {
            return Err("Unsupported position. King can be captured.".into());
        }
        Ok(())
    }

    pub fn fen(&self) -> String {
        let mut out = String::new();
        for r in (0..=9).rev() {
            let mut empty = 0;
            for f in 0..9 {
                let sq = make_square(f, r);
                if self.empty(sq) {
                    empty += 1;
                } else {
                    if empty > 0 {
                        out.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    out.push(PIECE_TO_CHAR[self.board[sq] as usize]);
                }
            }
            if empty > 0 {
                out.push((b'0' + empty) as char);
            }
            if r != 0 {
                out.push('/');
            }
        }
        out.push_str(if self.side_to_move == Color::White { " w " } else { " b " });
        out.push_str("- - ");
        let st = self.st();
        out.push_str(&format!(
            "{} {}",
            st.rule60,
            1 + (self.game_ply - (self.side_to_move == Color::Black) as i32) / 2
        ));
        out
    }

    // ---------- state setup ----------

    fn set_state(&mut self) {
        let mut key = 0u64;
        if self.side_to_move == Color::Black {
            key ^= zobrist::side();
        }
        let mut pawn_key = 0u64;
        let mut minor_piece_key = 0u64;
        let mut non_pawn_key = [0u64; 2];
        let mut major_material = [0i32; 2];

        let mut b = self.pieces();
        while b != 0 {
            let s = pop_lsb(&mut b);
            let pc = self.board[s];
            let pt = type_of(pc);
            let c = color_of(pc);
            let k = zobrist::psq(pc, s);
            key ^= k;
            if pt == PAWN {
                pawn_key ^= k;
            } else {
                non_pawn_key[c.index()] ^= k;
                if pt != KING && (pt & 1) != 0 {
                    major_material[c.index()] += PIECE_VALUE[pc as usize];
                    if pt != ROOK {
                        minor_piece_key ^= k;
                    }
                }
            }
        }

        let stm = self.side_to_move;
        let checkers = self.checkers_to(stm.flip(), self.king_square(stm), self.pieces());
        let placement = self.board_pack;

        let st = &mut self.state_infos[self.state_idx];
        st.plies_from_null = 0;
        st.key = key;
        st.pawn_key = pawn_key;
        st.minor_piece_key = minor_piece_key;
        st.non_pawn_key = non_pawn_key;
        st.major_material = major_material;
        st.checkers_bb = checkers;
        st.captured_piece = NO_PIECE;
        st.mv = Move::NONE;
        st.piece_placement = placement;
        st.key = key;
        self.extra_cache[self.state_idx].set(ExtraBitboards::default());
    }

    /// Computes check_squares, blockers_for_king and pinners for the current
    /// side to move into `out` (without caching).
    fn compute_extra_into(&self, out: &mut ExtraBitboards) {
        let stm = self.side_to_move;
        let opp_king = self.king_square(stm.flip());
        let occupied = self.pieces();

        let mut check_squares = [0u128; 8];
        check_squares[PAWN as usize] = pawn_attacks_to(stm, opp_king);
        check_squares[KNIGHT as usize] = knight_to_attacks(opp_king, occupied);
        check_squares[CANNON as usize] = cannon_attacks(opp_king, occupied);
        check_squares[ROOK as usize] = rook_attacks(opp_king, occupied);

        let hollow_cannons = check_squares[ROOK as usize] & self.pieces_color_type(stm, CANNON);
        if hollow_cannons != 0 {
            let mut hc = hollow_cannons;
            let mut discover = 0u128;
            while hc != 0 {
                let s = pop_lsb(&mut hc);
                discover |= between_bb(s, opp_king);
            }
            for pt in [ROOK, ADVISOR, CANNON, PAWN, KNIGHT, BISHOP] {
                check_squares[pt as usize] |= discover;
            }
        }

        let mut blockers = [0u128; 2];
        let mut pinners = [0u128; 2];
        let rooks = self.pieces_type(ROOK);
        let cannons = self.pieces_type(CANNON);
        let kings = self.pieces_type(KING);
        let knights = self.pieces_type(KNIGHT);
        for c in [Color::White, Color::Black] {
            let ksq = self.king_square(c);
            let snipers = ((rook_attacks(ksq, 0) & (rooks | cannons | kings))
                | (knight_attacks(ksq, 0) & knights))
                & self.pieces_color(c.flip());
            let occupancy = occupied ^ (snipers & !cannons);
            let mut sn = snipers;
            while sn != 0 {
                let sniper_sq = pop_lsb(&mut sn);
                let sniper = self.board[sniper_sq];
                let is_cannon = type_of(sniper) == CANNON;
                let b = between_bb(ksq, sniper_sq)
                    & if is_cannon {
                        occupied ^ square_bb(sniper_sq)
                    } else {
                        occupancy
                    };
                if b != 0
                    && ((!is_cannon && !more_than_one(b))
                        || (is_cannon && popcount(b) == 2))
                {
                    blockers[c.index()] |= b;
                    if b & self.pieces_color(c) != 0 {
                        pinners[c.flip().index()] |= square_bb(sniper_sq);
                    }
                }
            }
        }
        out.check_squares = check_squares;
        out.blockers_for_king = blockers;
        out.pinners = pinners;
        out.valid = true;
    }

    /// Recomputes the extra bitboards for the current state immediately.
    pub fn compute_extra_bitboards(&self) {
        let mut e = ExtraBitboards::default();
        self.compute_extra_into(&mut e);
        self.extra_cache[self.state_idx].set(e);
    }

    fn compute_threats_all(&self) -> [Bitboard; 8] {
        let stm = self.side_to_move;
        let occ = self.pieces() ^ self.pieces_color_type(stm, KING);
        let them = stm.flip();
        let mut threats = [0u128; 8];
        let mut all = 0u128;
        for pt in [ROOK, ADVISOR, CANNON, PAWN, KNIGHT, BISHOP, KING] {
            let t = self.xattacks_by(pt, them, occ);
            threats[pt as usize] = t;
            all |= t;
        }
        threats[0] = all;
        self.threats_cache[self.state_idx].set(threats);
        threats
    }

    /// All squares attacked by the opponent (used for king move legality).
    #[inline]
    pub fn threats_bb(&self) -> Bitboard {
        let cached = self.threats_cache[self.state_idx].get();
        if cached[0] == 0 {
            return self.compute_threats_all()[0];
        }
        cached[0]
    }

    #[inline]
    pub fn threats_by(&self, pt: u8) -> Bitboard {
        let cached = self.threats_cache[self.state_idx].get();
        if cached[0] == 0 {
            return self.compute_threats_all()[pt as usize];
        }
        cached[pt as usize]
    }

    pub fn xattacks_by(&self, pt: u8, c: Color, occupied: Bitboard) -> Bitboard {
        let attackers = self.pieces_color_type(c, pt);
        if pt == PAWN {
            let crossed = attackers & HALF_BB[c.flip().index()];
            return if c == Color::White {
                shift(attackers, 9) | shift(crossed, -1) | shift(crossed, 1)
            } else {
                shift(attackers, -9) | shift(crossed, -1) | shift(crossed, 1)
            };
        }
        let mut threats = 0u128;
        let mut b = attackers;
        while b != 0 {
            let s = pop_lsb(&mut b);
            threats |= match pt {
                ROOK => rook_attacks(s, occupied),
                CANNON => cannon_attacks(s, occupied),
                KNIGHT => knight_attacks(s, occupied),
                BISHOP => bishop_attacks(s, occupied),
                ADVISOR => advisor_attacks(s),
                KING => king_attacks(s) | (rook_attacks(s, occupied) & file_bb_sq(s)),
                _ => 0,
            };
        }
        threats
    }

    // ---------- attack queries ----------

    #[inline]
    pub fn attackers_to(&self, s: usize, occupied: Bitboard) -> Bitboard {
        (pawn_attacks_to(Color::White, s) & self.pieces_color_type(Color::White, PAWN))
            | (pawn_attacks_to(Color::Black, s) & self.pieces_color_type(Color::Black, PAWN))
            | (knight_to_attacks(s, occupied) & self.pieces_type(KNIGHT))
            | (rook_attacks(s, occupied) & self.pieces_type(ROOK))
            | (cannon_attacks(s, occupied) & self.pieces_type(CANNON))
            | (bishop_attacks(s, occupied) & self.pieces_type(BISHOP))
            | (advisor_attacks(s) & self.pieces_type(ADVISOR))
            | (king_attacks(s) & self.pieces_type(KING))
    }

    #[inline]
    pub fn checkers_to(&self, c: Color, s: usize, occupied: Bitboard) -> Bitboard {
        ((pawn_attacks_to(c, s) & self.pieces_type(PAWN))
            | (knight_to_attacks(s, occupied) & self.pieces_type(KNIGHT))
            | (rook_attacks(s, occupied) & (self.pieces_type(KING) | self.pieces_type(ROOK)))
            | (cannon_attacks(s, occupied) & self.pieces_type(CANNON)))
            & self.pieces_color(c)
    }
}

impl Position {
    // ---------- dirty threat tracking (NNUE incremental updates) ----------

    #[inline]
    fn add_dirty_threat(
        dts: &mut DirtyThreats,
        put_piece: bool,
        pc: u8,
        threatened_pc: u8,
        s: usize,
        threatened_sq: usize,
    ) {
        dts.push(pc, threatened_pc, s, threatened_sq, put_piece);
    }

    /// Records threat feature changes caused by adding/removing `pc` at `s`.
    /// Mirrors the reference `Position::update_piece_threats<ComputeRay>`.
    fn update_piece_threats<const COMPUTE_RAY: bool>(
        &self,
        pc: u8,
        put_piece: bool,
        s: usize,
        dts: &mut DirtyThreats,
    ) {
        #[cfg(all(target_arch = "x86_64", feature = "simd-threats"))]
        if crate::geometry::record_changes::<COMPUTE_RAY>(self, s, pc, put_piece, dts) {
            return;
        }
        let occupied = self.pieces();
        let (r_attacks, c_attacks, mut threatened, mut incoming) = {
                let r_attacks = rook_attacks(s, occupied);
                let c_attacks = cannon_attacks(s, occupied);
                let pt = type_of(pc);

                // Outgoing threats.
                let threatened: Bitboard = match pt {
                    PAWN => pawn_attacks(color_of(pc), s),
                    ROOK => r_attacks,
                    CANNON => c_attacks,
                    KNIGHT => knight_attacks(s, occupied),
                    BISHOP => bishop_attacks(s, occupied),
                    ADVISOR => advisor_attacks(s),
                    KING => king_attacks(s),
                    _ => 0,
                } & occupied;

                // Incoming threats.
                let incoming = (pawn_attacks_to(Color::White, s)
                    & self.pieces_color_type(Color::White, PAWN))
                    | (pawn_attacks_to(Color::Black, s) & self.pieces_color_type(Color::Black, PAWN))
                    | (knight_to_attacks(s, occupied) & self.pieces_type(KNIGHT))
                    | (bishop_attacks(s, occupied) & self.pieces_type(BISHOP))
                    | (advisor_attacks(s) & self.pieces_type(ADVISOR))
                    | (king_attacks(s) & self.pieces_type(KING));

                (r_attacks, c_attacks, threatened, incoming)
            };
        while threatened != 0 {
            let threatened_sq = pop_lsb(&mut threatened);
            if threatened_sq == s {
                continue;
            }
            let threatened_pc = self.board[threatened_sq];
            if threatened_pc != NO_PIECE {
                Self::add_dirty_threat(dts, put_piece, pc, threatened_pc, s, threatened_sq);
            }
        }
        if COMPUTE_RAY {
            // Rooks threatening pieces on the other side of `s`.
            let mut sliders = r_attacks & self.pieces_type(ROOK);
            while sliders != 0 {
                let slider_sq = pop_lsb(&mut sliders);
                let slider = self.board[slider_sq];
                let discovered = ray_pass_bb(slider_sq, s) & r_attacks & occupied;
                if discovered != 0 {
                    let threatened_sq = lsb(discovered);
                    let threatened_pc = self.board[threatened_sq];
                    Self::add_dirty_threat(
                        dts,
                        !put_piece,
                        slider,
                        threatened_pc,
                        slider_sq,
                        threatened_sq,
                    );
                }
                Self::add_dirty_threat(dts, put_piece, slider, pc, slider_sq, s);
            }
            // Cannons threatening pieces on the other side of `s`.
            sliders = c_attacks & self.pieces_type(CANNON);
            while sliders != 0 {
                let slider_sq = pop_lsb(&mut sliders);
                let slider = self.board[slider_sq];
                let discovered = ray_pass_bb(slider_sq, s) & r_attacks & occupied;
                if discovered != 0 {
                    let threatened_sq = lsb(discovered);
                    let threatened_pc = self.board[threatened_sq];
                    Self::add_dirty_threat(
                        dts,
                        !put_piece,
                        slider,
                        threatened_pc,
                        slider_sq,
                        threatened_sq,
                    );
                }
                Self::add_dirty_threat(dts, put_piece, slider, pc, slider_sq, s);
            }
            // Rooks as cannon screens around `s`.
            sliders = r_attacks & self.pieces_type(CANNON);
            while sliders != 0 {
                let slider_sq = pop_lsb(&mut sliders);
                let slider = self.board[slider_sq];
                let discovered = ray_pass_bb(slider_sq, s) & r_attacks & occupied;
                if discovered != 0 {
                    let threatened_sq = lsb(discovered);
                    let threatened_pc = self.board[threatened_sq];
                    Self::add_dirty_threat(
                        dts,
                        put_piece,
                        slider,
                        threatened_pc,
                        slider_sq,
                        threatened_sq,
                    );
                }
                let discovered = ray_pass_bb(slider_sq, s) & c_attacks & occupied;
                if discovered != 0 {
                    let threatened_sq = lsb(discovered);
                    let threatened_pc = self.board[threatened_sq];
                    Self::add_dirty_threat(
                        dts,
                        !put_piece,
                        slider,
                        threatened_pc,
                        slider_sq,
                        threatened_sq,
                    );
                }
            }
            // Knights / bishops with `s` as blocking square.
            let mut leapers = (unconstrained_king_attacks(s) & self.pieces_type(KNIGHT))
                | (unconstrained_advisor_attacks(s) & self.pieces_type(BISHOP));
            while leapers != 0 {
                let leaper_sq = pop_lsb(&mut leapers);
                let leaper = self.board[leaper_sq];
                let mut discovered = leaper_pass_bb(leaper_sq, s) & occupied;
                while discovered != 0 {
                    let threatened_sq = pop_lsb(&mut discovered);
                    let threatened_pc = self.board[threatened_sq];
                    Self::add_dirty_threat(
                        dts,
                        !put_piece,
                        leaper,
                        threatened_pc,
                        leaper_sq,
                        threatened_sq,
                    );
                }
            }
        } else {
            incoming |= (r_attacks & self.pieces_type(ROOK)) | (c_attacks & self.pieces_type(CANNON));
        }

        while incoming != 0 {
            let src_sq = pop_lsb(&mut incoming);
            if src_sq == s {
                continue;
            }
            let src_pc = self.board[src_sq];
            if src_pc != NO_PIECE {
                Self::add_dirty_threat(dts, put_piece, src_pc, pc, src_sq, s);
            }
        }
    }

    fn remove_piece_dirty(&mut self, s: usize, dts: &mut DirtyThreats) {
        let pc = self.board[s];
        self.update_piece_threats::<true>(pc, false, s, dts);
        self.remove_piece(s);
    }

    fn move_piece_dirty(&mut self, from: usize, to: usize, dts: &mut DirtyThreats) {
        let pc = self.board[from];
        self.update_piece_threats::<true>(pc, false, from, dts);
        self.move_piece(from, to);
        self.update_piece_threats::<true>(pc, true, to, dts);
    }

    fn swap_piece_dirty(&mut self, s: usize, pc: u8, dts: &mut DirtyThreats) {
        let old = self.board[s];
        #[cfg(all(target_arch = "x86_64", feature = "simd-threats"))]
        if crate::geometry::record_swap(&self.board, s, old, pc, dts) {
            self.remove_piece(s);
            self.put_piece(pc, s);
            return;
        }
        self.remove_piece(s);
        self.update_piece_threats::<false>(old, false, s, dts);
        self.put_piece(pc, s);
        self.update_piece_threats::<false>(pc, true, s, dts);
    }

    /// Computes the PSQ attack bucket for a color (used for refresh detection).
    #[inline]
    fn attack_bucket_raw(&self, c: Color) -> usize {
        let rook = self.count_color_type(c, ROOK) != 0;
        let knight_or_cannon = self.count_color_type(c, KNIGHT) != 0
            || self.count_color_type(c, CANNON) != 0;
        (rook as usize) * 2 + knight_or_cannon as usize
    }

    // ---------- move properties ----------

    pub fn attacks_from_pattern(&self, pt: u8, from: usize, occupied: Bitboard) -> Bitboard {
        match pt {
            ROOK => rook_attacks(from, occupied),
            CANNON => cannon_attacks(from, occupied),
            KNIGHT => knight_attacks(from, occupied),
            BISHOP => bishop_attacks(from, occupied),
            ADVISOR => advisor_attacks(from),
            KING => king_attacks(from),
            PAWN => pawn_attacks(self.side_to_move, from),
            _ => 0,
        }
    }

    /// Pseudo-legal validation (piece pattern / friendly capture only; no
    /// king-safety check), mirroring the reference `Position::pseudo_legal`.
    #[inline]
    pub fn pseudo_legal(&self, m: Move) -> bool {
        if !m.is_ok() {
            return false;
        }
        let from = m.from_sq();
        let to = m.to_sq();
        if from >= SQUARE_NB || to >= SQUARE_NB || from == to {
            return false;
        }
        let us = self.side_to_move;
        let pc = self.board[from];
        if pc == NO_PIECE || color_of(pc) != us {
            return false;
        }
        if self.pieces_color(us) & square_bb(to) != 0 {
            return false;
        }
        let pt = type_of(pc);
        let occupied_now = self.pieces();
        match pt {
            PAWN => pawn_attacks(us, from) & square_bb(to) != 0,
            CANNON => {
                let captures = self.board[to] != NO_PIECE;
                let attacks = if captures {
                    cannon_attacks(from, occupied_now)
                } else {
                    rook_attacks(from, occupied_now)
                };
                attacks & square_bb(to) != 0
            }
            _ => self.attacks_from_pattern(pt, from, occupied_now) & square_bb(to) != 0,
        }
    }

    pub fn legal(&self, m: Move) -> bool {
        if !m.is_ok() {
            return false;
        }
        let from = m.from_sq();
        let to = m.to_sq();
        if from >= SQUARE_NB || to >= SQUARE_NB || from == to {
            return false;
        }
        let us = self.side_to_move;
        let them = us.flip();
        let pc = self.board[from];
        if pc == NO_PIECE || color_of(pc) != us {
            return false;
        }
        if self.pieces_color(us) & square_bb(to) != 0 {
            return false;
        }
        let pt = type_of(pc);
        let occupied_now = self.pieces();
        match pt {
            PAWN => {
                if pawn_attacks(us, from) & square_bb(to) == 0 {
                    return false;
                }
            }
            CANNON => {
                let captures = self.board[to] != NO_PIECE;
                let attacks = if captures {
                    cannon_attacks(from, occupied_now)
                } else {
                    rook_attacks(from, occupied_now)
                };
                if attacks & square_bb(to) == 0 {
                    return false;
                }
            }
            _ => {
                if self.attacks_from_pattern(pt, from, occupied_now) & square_bb(to) == 0 {
                    return false;
                }
            }
        }

        let occupied = (occupied_now ^ square_bb(from)) | square_bb(to);

        if pt == KING {
            return self.threats_bb() & square_bb(to) == 0;
        }

        let ksq = self.king_square(us);
        if self.checkers() == 0 && (self.blockers_for_king(us) & square_bb(from)) == 0 {
            if self.capture(m) || (rook_attacks(ksq, occupied_now) & square_bb(to)) == 0 {
                return true;
            }
            return (cannon_attacks(ksq, occupied) & self.pieces_color_type(them, CANNON)) == 0;
        }
        (self.checkers_to(them, ksq, occupied) & !square_bb(to)) == 0
    }

    /// Legality check for moves produced by the engine's pseudo-legal move
    /// generator (skips pattern validation and friendly-capture checks that the
    /// generator already guarantees).
    #[inline]
    pub fn legal_pseudo(&self, m: Move) -> bool {
        let _t = crate::prof::Timer::new(crate::prof::LEGAL_PSEUDO);
        let us = self.side_to_move;
        let them = us.flip();
        let from = m.from_sq();
        let to = m.to_sq();
        let pc = self.board[from];
        if pc == NO_PIECE || color_of(pc) != us {
            return false;
        }
        if type_of(pc) == KING {
            return (self.threats_bb() & square_bb(to)) == 0;
        }
        let ksq = self.king_square(us);
        if self.checkers() == 0 && (self.blockers_for_king(us) & square_bb(from)) == 0 {
            if self.board[to] != NO_PIECE
                || (rook_attacks(ksq, self.pieces()) & square_bb(to)) == 0
            {
                return true;
            }
            let occupied = (self.pieces() ^ square_bb(from)) | square_bb(to);
            return (cannon_attacks(ksq, occupied) & self.pieces_color_type(them, CANNON)) == 0;
        }
        let occupied = (self.pieces() ^ square_bb(from)) | square_bb(to);
        (self.checkers_to(them, ksq, occupied) & !square_bb(to)) == 0
    }

    pub fn gives_check(&self, m: Move) -> bool {
        let from = m.from_sq();
        let to = m.to_sq();
        let stm = self.side_to_move;
        let them = stm.flip();
        let pt = type_of(self.board[from]);
        let ksq = self.king_square(them);
        let test = |b: Bitboard, s: usize| ((b >> s) & 1) != 0;

        let is_blocker = test(self.blockers_for_king(them), from);
        let faces_king = test(self.check_squares(ROOK), from);

        if !(is_blocker || (faces_king && pt == CANNON)) {
            return test(self.check_squares(pt), to);
        }

        if pt == CANNON && faces_king && aligned(from, to, ksq) {
            if self.capture(m) && (ray_pass_bb(ksq, from) & square_bb(to)) != 0 {
                return true;
            }
        } else if test(self.check_squares(pt), to) {
            return true;
        }

        is_blocker && (!aligned(from, to, ksq) || self.capture(m))
    }

    // ---------- make / unmake ----------

    pub fn do_move(&mut self, m: Move) {
        let gives_check = self.gives_check(m);
        let mut dirties = Dirties::default();
        self.do_move_with_check(m, gives_check, &mut dirties);
    }

    pub fn do_move_with_check(&mut self, m: Move, gives_check: bool, dirties: &mut Dirties) {
        self.do_move_with_hint(m, gives_check, dirties, |_| {});
    }

    pub(crate) fn do_move_with_hint(
        &mut self,
        m: Move,
        gives_check: bool,
        dirties: &mut Dirties,
        hint: impl FnOnce(ChildKeys),
    ) {
        debug_assert!(m.is_ok());
        let us = self.side_to_move;
        let them = us.flip();
        let from = m.from_sq();
        let to = m.to_sq();
        let pc = self.board[from];
        let captured = self.board[to];

        let prev_key = self.st().key;
        self.filter[(prev_key & (FILTER_SIZE as u64 - 1)) as usize] += 1;

        let prev_idx = self.state_idx;
        let prev = self.state_infos[prev_idx];
        let next_idx = (prev_idx + 1) & (MAX_HIST - 1);
        self.state_idx = next_idx;

        let ns = &mut self.state_infos[next_idx];
        *ns = StateInfo {
            pawn_key: prev.pawn_key,
            minor_piece_key: prev.minor_piece_key,
            non_pawn_key: prev.non_pawn_key,
            major_material: prev.major_material,
            check10: prev.check10,
            rule60: prev.rule60,
            plies_from_null: prev.plies_from_null + 1,
            rep_window: prev.rep_window,
            ..StateInfo::default()
        };
        ns.mv = m;

        self.game_ply += 1;
        if !gives_check || {
            ns.check10[us.index()] += 1;
            ns.check10[us.index()] <= 10
        } {
            if ns.check10[them.index()] > 10 && prev.checkers_bb != 0 {
                ns.check10[them.index()] += 1;
            } else {
                ns.rule60 += 1;
            }
        }
        ns.rep_window = (ns.rep_window + 1).min(MAX_HIST as i32 - MAX_PLY - 10 - 1);

        let psq = &zobrist::KEYS.psq[pc as usize];
        let moved = psq[from] ^ psq[to];
        let mut k = prev.key ^ zobrist::side() ^ moved;

        if captured != NO_PIECE {
            let victim = zobrist::psq(captured, to);
            let cpt = type_of(captured);
            if cpt == PAWN {
                ns.pawn_key ^= victim;
            } else {
                ns.non_pawn_key[them.index()] ^= victim;
                if (cpt & 1) != 0 {
                    ns.major_material[them.index()] -= PIECE_VALUE[captured as usize];
                    if cpt != ROOK {
                        ns.minor_piece_key ^= victim;
                    }
                }
            }
            k ^= victim;
            ns.check10 = [0, 0];
            ns.rule60 = 0;
            ns.rep_window = 0;
        }
        ns.key = k;

        let pt = type_of(pc);
        if pt == PAWN {
            ns.pawn_key ^= moved;
        } else {
            ns.non_pawn_key[us.index()] ^= moved;
            if pt == KNIGHT || pt == CANNON {
                ns.minor_piece_key ^= moved;
            }
        }

        // Start fetching history before threat updates. The board still includes
        // the victim; only a rook at the destination can disappear.
        let side = them as Key;
        hint(ChildKeys {
            pawn: ns.pawn_key ^ side,
            minor: ns.minor_piece_key ^ side,
            non_pawn: [ns.non_pawn_key[0] ^ side, ns.non_pawn_key[1] ^ side],
            has_rook: self.pieces_type(ROOK) & !square_bb(to) != 0,
        });

        // Record dirty piece / threat information for NNUE incremental updates.
        let _t_thr = crate::prof::Timer::new(crate::prof::DO_MOVE_THREATS);
        dirties.dirty_threats.clear();
        let dp = &mut dirties.dirty_piece;
        dp.pc = pc;
        dp.from = from;
        dp.to = to;
        dp.remove_pc = captured;
        dp.remove_sq = if captured != NO_PIECE { to } else { SQ_NONE };

        let ksq_us = self.king_square(us);
        let ksq_them = self.king_square(them);
        let mid_us_before = self.mid_encoding[us.index()];
        let mid_them_before = self.mid_encoding[them.index()];
        let mirror_before_us = crate::eval::nnue::features::king_bucket(
            ksq_us,
            ksq_them,
            requires_mid_mirror_enc(mid_us_before, mid_them_before),
        )
        .1;
        let mirror_before_them = crate::eval::nnue::features::king_bucket(
            ksq_them,
            ksq_us,
            requires_mid_mirror_enc(mid_them_before, mid_us_before),
        )
        .1;
        dp.requires_refresh[them.index()] = false;
        dp.requires_refresh[us.index()] = pc == make_piece(us, KING);
        if pc == make_piece(us, KING) {
            crate::prof::count(crate::prof::REFRESH_KING, 1);
        }

        if captured != NO_PIECE {
            let bucket_before = self.attack_bucket_raw(them);
            self.remove_piece_dirty(from, &mut dirties.dirty_threats);
            self.swap_piece_dirty(to, pc, &mut dirties.dirty_threats);
            let bucket_after = self.attack_bucket_raw(them);
            dp.requires_refresh[them.index()] |= bucket_before != bucket_after;
            if bucket_before != bucket_after {
                crate::prof::count(crate::prof::REFRESH_BUCKET, 1);
            }
        } else {
            self.move_piece_dirty(from, to, &mut dirties.dirty_threats);
        }

        let new_ksq = if pt == KING { to } else { ksq_us };
        let mid_us_after = self.mid_encoding[us.index()];
        let mid_them_after = self.mid_encoding[them.index()];
        let mirror_after_us = crate::eval::nnue::features::king_bucket(
            new_ksq,
            ksq_them,
            requires_mid_mirror_enc(mid_us_after, mid_them_after),
        )
        .1;
        let mirror_after_them = crate::eval::nnue::features::king_bucket(
            ksq_them,
            new_ksq,
            requires_mid_mirror_enc(mid_them_after, mid_us_after),
        )
        .1;
        dp.requires_refresh[us.index()] |= mirror_before_us != mirror_after_us;
        dp.requires_refresh[them.index()] |= mirror_before_them != mirror_after_them;
        if mirror_before_us != mirror_after_us {
            crate::prof::count(crate::prof::REFRESH_MIRROR, 1);
        }
        if mirror_before_them != mirror_after_them {
            crate::prof::count(crate::prof::REFRESH_MIRROR, 1);
        }

        drop(_t_thr);
        self.side_to_move = them;

        let checkers = if gives_check {
            self.checkers_to(us, ksq_them, self.pieces())
        } else {
            0
        };
        let ns = &mut self.state_infos[next_idx];
        ns.checkers_bb = checkers;
        ns.captured_piece = captured;
        ns.piece_placement = self.board_pack;
        // Only the sentinel entry / valid flag must be invalidated; avoid
        // clearing the whole cached bitboards (~350 bytes) on every move.
        unsafe {
            (*self.threats_cache[next_idx].as_ptr())[0] = 0;
            (*self.extra_cache[next_idx].as_ptr()).valid = false;
        }
    }

    pub fn undo_move(&mut self, m: Move) {
        self.side_to_move = self.side_to_move.flip();
        let from = m.from_sq();
        let to = m.to_sq();
        let captured = self.st().captured_piece;

        self.move_piece(to, from);
        if captured != NO_PIECE {
            self.put_piece(captured, to);
        }
        self.state_idx = (self.state_idx + MAX_HIST - 1) & (MAX_HIST - 1);
        self.game_ply -= 1;
        let key = self.st().key;
        let idx = (key & (FILTER_SIZE as u64 - 1)) as usize;
        if self.filter[idx] > 0 {
            self.filter[idx] -= 1;
        }
    }

    pub fn do_null_move(&mut self) {
        let prev_idx = self.state_idx;
        let prev = self.state_infos[prev_idx];
        let prev_key = prev.key;
        self.filter[(prev_key & (FILTER_SIZE as u64 - 1)) as usize] += 1;

        let next_idx = (prev_idx + 1) & (MAX_HIST - 1);
        self.state_idx = next_idx;
        let mut ns = StateInfo {
            pawn_key: prev.pawn_key,
            minor_piece_key: prev.minor_piece_key,
            non_pawn_key: prev.non_pawn_key,
            major_material: prev.major_material,
            check10: prev.check10,
            rule60: prev.rule60,
            plies_from_null: 0,
            rep_window: 0,
            key: prev.key ^ zobrist::side(),
            checkers_bb: prev.checkers_bb,
            captured_piece: NO_PIECE,
            mv: prev.mv,
            piece_placement: prev.piece_placement,
        };
        ns.rep_window = 0;
        self.state_infos[next_idx] = ns;
        // Only the sentinel entry / valid flag must be invalidated; avoid
        // clearing the whole cached bitboards (~350 bytes) on every move.
        unsafe {
            (*self.threats_cache[next_idx].as_ptr())[0] = 0;
            (*self.extra_cache[next_idx].as_ptr()).valid = false;
        }
        self.side_to_move = self.side_to_move.flip();
    }

    pub fn undo_null_move(&mut self) {
        self.state_idx = (self.state_idx + MAX_HIST - 1) & (MAX_HIST - 1);
        self.side_to_move = self.side_to_move.flip();
        let key = self.st().key;
        let idx = (key & (FILTER_SIZE as u64 - 1)) as usize;
        if self.filter[idx] > 0 {
            self.filter[idx] -= 1;
        }
    }

    // ---------- static exchange evaluation ----------

    /// Static exchange evaluation: returns true if the SEE value of `m` is at
    /// least `threshold`. Port of the reference scalar implementation.
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        let _t = crate::prof::Timer::new(crate::prof::SEE_GE);
        let from = m.from_sq();
        let to = m.to_sq();
        if from >= SQUARE_NB || to >= SQUARE_NB || from == to {
            return false;
        }
        let from_pc = self.board[from];
        if from_pc == NO_PIECE {
            return false;
        }
        let to_pc = self.board[to];
        let mut swap = PIECE_VALUE[to_pc as usize] - threshold;
        if swap < 0 {
            return false;
        }
        swap = PIECE_VALUE[from_pc as usize] - swap;
        if swap <= 0 {
            return true;
        }

        let mut occupied = self.pieces() ^ square_bb(from) ^ square_bb(to);
        let mut stm = self.side_to_move;
        #[cfg(all(target_arch = "x86_64", feature = "simd-see"))]
        if let Some(value) = crate::geometry::exchange(self, from, to, swap) {
            return value;
        }
        let mut attackers = self.attackers_to(to, occupied);
        let king_attacks = attackers & self.pieces_type(KING) != 0;
        if king_attacks {
            attackers |= rook_attacks(to, occupied) & self.pieces_type(KING);
        }
        let mut non_cannons = attackers & !self.pieces_type(CANNON);
        let mut cannons = attackers & self.pieces_type(CANNON);
        let mut res = 1i32;

        // If the moved piece uncovers a check or is the screen of a checking
        // cannon, the checker isn't on `to`, hence capturing the moved piece
        // is only possible with the king.
        if ((self.blockers_for_king(stm.flip()) & square_bb(from) != 0
            || self.check_squares(BISHOP) & square_bb(to) != 0)
            && (to_pc != NO_PIECE || !aligned(from, to, self.king_square(stm.flip()))))
        {
            attackers &= self.pieces_color(stm) | self.pieces_type(KING);
        }

        loop {
            stm = stm.flip();
            attackers &= occupied;
            let mut stm_attackers = attackers & self.pieces_color(stm);
            if stm_attackers == 0 {
                break;
            }
            if (self.pinners(stm.flip()) & occupied) != 0 {
                stm_attackers &= !self.blockers_for_king(stm);
                if stm_attackers == 0 {
                    break;
                }
            }
            res ^= 1;

            let pawns = stm_attackers & self.pieces_type(PAWN);
            if pawns != 0 {
                let next = PAWN_VALUE - swap;
                if next < res {
                    break;
                }
                swap = next;
                occupied ^= square_bb(lsb(pawns));
                non_cannons |= rook_attacks(to, occupied)
                    & if king_attacks {
                        self.pieces_type(KING) | self.pieces_type(ROOK)
                    } else {
                        self.pieces_type(ROOK)
                    };
                cannons = cannon_attacks(to, occupied) & self.pieces_type(CANNON);
                attackers = non_cannons | cannons;
                continue;
            }
            let bishops = stm_attackers & self.pieces_type(BISHOP);
            if bishops != 0 {
                let next = BISHOP_VALUE - swap;
                if next < res {
                    break;
                }
                swap = next;
                occupied ^= square_bb(lsb(bishops));
                continue;
            }
            let advisors = stm_attackers & self.pieces_type(ADVISOR);
            if advisors != 0 {
                let next = ADVISOR_VALUE - swap;
                if next < res {
                    break;
                }
                swap = next;
                occupied ^= square_bb(lsb(advisors));
                non_cannons |= knight_to_attacks(to, occupied) & self.pieces_type(KNIGHT);
                attackers = non_cannons | cannons;
                continue;
            }
            let cannon_bb = stm_attackers & self.pieces_type(CANNON);
            if cannon_bb != 0 {
                let next = CANNON_VALUE - swap;
                if next < res {
                    break;
                }
                swap = next;
                occupied ^= square_bb(lsb(cannon_bb));
                cannons = cannon_attacks(to, occupied) & self.pieces_type(CANNON);
                attackers = non_cannons | cannons;
                continue;
            }
            let knights = stm_attackers & self.pieces_type(KNIGHT);
            if knights != 0 {
                let next = KNIGHT_VALUE - swap;
                if next < res {
                    break;
                }
                swap = next;
                occupied ^= square_bb(lsb(knights));
                continue;
            }
            let rooks = stm_attackers & self.pieces_type(ROOK);
            if rooks != 0 {
                swap = ROOK_VALUE - swap;
                occupied ^= square_bb(lsb(rooks));
                non_cannons |= rook_attacks(to, occupied)
                    & if king_attacks {
                        self.pieces_type(KING) | self.pieces_type(ROOK)
                    } else {
                        self.pieces_type(ROOK)
                    };
                cannons = cannon_attacks(to, occupied) & self.pieces_type(CANNON);
                attackers = non_cannons | cannons;
                continue;
            }
            // King capture.
            occupied ^= stm_attackers;
            non_cannons |=
                rook_attacks(to, occupied) & (self.pieces_type(KING) | self.pieces_type(ROOK));
            cannons = cannon_attacks(to, occupied) & self.pieces_type(CANNON);
            attackers = (non_cannons | cannons) & occupied;
            return if (attackers & !self.pieces_color(stm)) != 0 {
                (res ^ 1) != 0
            } else {
                res != 0
            };
        }

        res != 0
    }

    // ---------- light moves for chase detection ----------

    fn light_do_move(&mut self, m: Move) -> (u8, i32) {
        let from = m.from_sq();
        let to = m.to_sq();
        let captured = self.board[to];
        let id = self.id_board[to];
        self.id_board[to] = self.id_board[from];
        self.id_board[from] = 0;
        self.remove_piece(to);
        self.move_piece(from, to);
        self.side_to_move = self.side_to_move.flip();
        (captured, id)
    }

    fn light_undo_move(&mut self, m: Move, captured: u8, id: i32) {
        self.side_to_move = self.side_to_move.flip();
        let from = m.from_sq();
        let to = m.to_sq();
        self.id_board[from] = self.id_board[to];
        self.id_board[to] = id;
        self.move_piece(to, from);
        if captured != NO_PIECE {
            self.put_piece(captured, to);
        }
    }

    fn chase_legal(&self, m: Move) -> bool {
        let us = self.side_to_move;
        let from = m.from_sq();
        let to = m.to_sq();
        let occupied = (self.pieces() ^ square_bb(from)) | square_bb(to);
        if type_of(self.board[from]) == KING {
            return self.checkers_to(us.flip(), to, occupied) == 0;
        }
        (self.checkers_to(us.flip(), self.king_square(us), occupied) & !square_bb(to)) == 0
    }

    /// Calculates chase information for color `c` (bit mask over piece ids).
    pub fn chased(&mut self, c: Color) -> u16 {
        let mut chase = 0u16;
        let saved = self.side_to_move;
        self.side_to_move = c;
        let stm = c;
        let them = stm.flip();
        let opp_pieces = self.pieces_color(them);
        let opp_pieces_no_king_pawn =
            opp_pieces ^ self.pieces_color_type(them, KING) ^ self.pieces_color_type(them, PAWN);
        let opp_pawns = self.pieces_color_type(them, PAWN);
        let blockers = self.blockers_for_king(stm);
        let pinners_opp = self.pinners(them);

        let mut attackers = self.pieces_color(stm)
            ^ self.pieces_color_type(stm, KING)
            ^ self.pieces_color_type(stm, PAWN);
        while attackers != 0 {
            let from = pop_lsb(&mut attackers);
            let attacker_type = type_of(self.board[from]);
            let occupied = self.pieces();
            let mut attacks = match attacker_type {
                ROOK => rook_attacks(from, occupied),
                CANNON => cannon_attacks(from, occupied),
                KNIGHT => knight_attacks(from, occupied),
                BISHOP => bishop_attacks(from, occupied),
                ADVISOR => advisor_attacks(from),
                _ => 0,
            };
            if blockers & square_bb(from) != 0 {
                attacks &= pinners_opp & !self.pieces_type(KING);
            } else {
                attacks &= opp_pieces_no_king_pawn | (opp_pawns & HALF_BB[stm.index()]);
            }

            while attacks != 0 {
                let to = pop_lsb(&mut attacks);
                let mv = Move::make(from, to);
                if self.chase_legal(mv) {
                    let attacked_pt = type_of(self.board[to]);
                    if (attacker_type == KNIGHT || attacker_type == CANNON) && attacked_pt == ROOK
                    {
                        chase |= 1 << self.id_board[to];
                    } else if (attacker_type == ADVISOR || attacker_type == BISHOP)
                        && (attacked_pt & 1) != 0
                    {
                        chase |= 1 << self.id_board[to];
                    } else {
                        let (captured, id) = self.light_do_move(mv);
                        // The light capture has passed the turn to the defender.
                        // Only a legal reply by that side protects the target.
                        let mut recaptures =
                            self.attackers_to(to, self.pieces()) & self.pieces_color(them);
                        let mut true_chase = true;
                        while recaptures != 0 {
                            let s = pop_lsb(&mut recaptures);
                            if self.chase_legal(Move::make(s, to)) {
                                true_chase = false;
                                break;
                            }
                        }
                        self.light_undo_move(mv, captured, id);

                        if true_chase {
                            if attacker_type == type_of(self.board[to]) {
                                self.side_to_move = self.side_to_move.flip();
                                let blocked = attacker_type == KNIGHT
                                    && ((between_bb(from, to) ^ square_bb(to)) & self.pieces()) != 0;
                                if blocked || !self.chase_legal(Move::make(to, from)) {
                                    chase |= 1 << self.id_board[to];
                                }
                                self.side_to_move = self.side_to_move.flip();
                            } else {
                                chase |= 1 << self.id_board[to];
                            }
                        }
                    }
                }
            }
        }
        self.side_to_move = saved;
        chase
    }

    fn detect_chases(&mut self, d: i32, ply: i32) -> Value {
        let mut white_id = 0i32;
        let mut black_id = 0i32;
        for s in 0..SQUARE_NB {
            if self.board[s] != NO_PIECE {
                if color_of(self.board[s]) == Color::White {
                    self.id_board[s] = white_id;
                    white_id += 1;
                } else {
                    self.id_board[s] = black_id;
                    black_id += 1;
                }
            }
        }

        let us = self.side_to_move;
        let them = us.flip();
        let base_idx = self.state_idx;
        let mut chase = [0xFFFFu16; 2];

        for i in 0..d {
            let ci = self.side_to_move.index();
            if self.state_infos[self.state_idx].checkers_bb != 0 {
                return VALUE_DRAW;
            } else if chase[self.side_to_move.flip().index()] == 0 {
                if chase[ci] == 0 {
                    break;
                }
                let m = self.state_infos[self.state_idx].mv;
                let cap = self.state_infos[self.state_idx].captured_piece;
                self.light_undo_move(m, cap, 0);
                self.state_idx =
                    ((base_idx as i32 - i - 1).rem_euclid(MAX_HIST as i32)) as usize;
            } else {
                let after = self.chased(self.side_to_move.flip());
                let m = self.state_infos[self.state_idx].mv;
                let cap = self.state_infos[self.state_idx].captured_piece;
                self.light_undo_move(m, cap, 0);
                self.state_idx =
                    ((base_idx as i32 - i - 1).rem_euclid(MAX_HIST as i32)) as usize;
                let cur = self.side_to_move.index();
                chase[cur] &= after & !self.chased(self.side_to_move);
            }
        }

        let cu = chase[us.index()];
        let ct = chase[them.index()];
        if (cu != 0) ^ (ct != 0) {
            if cu != 0 {
                mated_in(ply)
            } else {
                mate_in(ply)
            }
        } else {
            VALUE_DRAW
        }
    }
}

#[cfg(test)]
mod chase_regression {
    use super::*;

    // One lead-in move puts the four-ply cycle strictly below the root.
    // These positions came from the first differing rule verdicts in the
    // single-thread master traces, not just the final root scores.
    #[test]
    fn defender_recaptures_determine_perpetual_chase() {
        let cases = [
            (
                "2bakc3/4an2r/2n1b4/p1R1p1p1p/1r7/4P2R1/P1P3P1P/B3C3N/4A4/3AK1B2 b - - 0 11",
                "c7a8 c6c8 a8b6 c8c6 b6a8",
                (true, VALUE_DRAW),
            ),
            (
                "9/4k4/P8/9/9/8p/9/2r1B4/4A4/2B1KA3 b - - 0 11",
                "c2b2 e2c4 b2b4 c4e2 b4b2",
                (true, VALUE_DRAW),
            ),
            (
                "r1bakabn1/4n4/3r5/4p1p2/8p/1p7/P1P1P1P1P/N3B3C/1R2AN2R/c3KA3 b - - 0 11",
                "a9a3 b1a1 a0b0 a1b1 b0a0",
                (false, mated_in(5)),
            ),
            (
                "3k5/4a4/b3b4/2p6/3r4p/6p2/9/3NB4/4A4/2B1K4 b - - 0 11",
                "d5d4 d2b3 d4b4 b3d2 b4d4",
                (true, VALUE_DRAW),
            ),
        ];
        for (fen, line, expected) in cases {
            let mut pos = Position::default();
            pos.set(fen).unwrap();
            let mut played = Vec::new();
            for token in line.split_whitespace() {
                let sq = |file: u8, rank: u8| (file - b'a') as usize + 9 * (rank - b'0') as usize;
                let b = token.as_bytes();
                let mv = Move::make(sq(b[0], b[1]), sq(b[2], b[3]));
                assert!(crate::movegen::generate_legal(&pos).contains(&mv), "{fen} {token}");
                pos.do_move(mv);
                played.push(mv);
            }
            let before = (pos.fen(), pos.key(), pos.rep_window());
            for _ in 0..2 {
                let mut result = VALUE_NONE;
                let decided = pos.rule_judge(&mut result, 5);
                assert_eq!((decided, result), expected, "{line}");
                assert_eq!((pos.fen(), pos.key(), pos.rep_window()), before, "{line}");
            }
            for mv in played.into_iter().rev() {
                pos.undo_move(mv);
            }
            assert_eq!(pos.fen(), fen);
        }
    }
}

fn state_prev(infos: &[StateInfo], base: usize, d: i32) -> StateInfo {
    infos[((base as i32 - d).rem_euclid(MAX_HIST as i32)) as usize]
}

impl Position {
    #[inline]
    fn draw_value(&self, is_repetition: bool) -> Value {
        let stm = self.side_to_move;
        match self.rule_settings.draw_rule {
            DrawRule::None => VALUE_DRAW,
            DrawRule::DrawAsBlackWin => {
                if stm == Color::Black { DRAW_REMAP_VALUE } else { -DRAW_REMAP_VALUE }
            }
            DrawRule::DrawAsRedWin => {
                if stm == Color::White { DRAW_REMAP_VALUE } else { -DRAW_REMAP_VALUE }
            }
            DrawRule::DrawRepAsBlackWin if is_repetition => {
                if stm == Color::Black { DRAW_REMAP_VALUE } else { -DRAW_REMAP_VALUE }
            }
            DrawRule::DrawRepAsRedWin if is_repetition => {
                if stm == Color::White { DRAW_REMAP_VALUE } else { -DRAW_REMAP_VALUE }
            }
            _ => VALUE_DRAW,
        }
    }

    /// Rule adjudication: repetition, perpetual check/chase, 60-move rule and
    /// insufficient material. Returns true if the game result is decided.
    pub fn rule_judge(&mut self, result: &mut Value, ply: i32) -> bool {
        let _t = crate::prof::Timer::new(crate::prof::RULE_JUDGE);
        if self.rule_settings.repetition == RepetitionRule::NoJudgement {
            return false;
        }
        let base = self.state_idx;
        let cur = self.state_infos[base];
        let cur_key = cur.key;
        let cur_rep = cur.rep_window;
        let cur_rule60 = cur.rule60;
        let cur_checkers = cur.checkers_bb;
        let cur_place = cur.piece_placement;
        let key_idx = (cur_key & (FILTER_SIZE as u64 - 1)) as usize;
        let _ = cur_rule60;
        if cur_rep >= 4 && self.filter[key_idx] >= 1 {
            if self.check_repetition(base, ply, cur_rep, result) {
                return true;
            }
        }
        let _ = (cur_checkers, cur_place, cur_rule60);
        let _ = (cur_key, cur_rep);

        // 60-move rule
        if self.rule_settings.sixty_move_rule
            && self.state_infos[base].rule60 >= self.rule_settings.rule60_max_ply
        {
            *result = if crate::movegen::has_legal_move(self) {
                self.draw_value(false)
            } else {
                mated_in(ply)
            };
            return true;
        }

        // Draw by insufficient material
        if self.count_type(PAWN) == 0 {
            let major = self.total_major_material();
            const NO_DRAW: i32 = 1;
            const DIRECT_DRAW: i32 = 0;
            const MATE_DRAW: i32 = 2;
            let mut level = NO_DRAW;
            if major == 0 {
                level = DIRECT_DRAW;
            } else {
                if major == CANNON_VALUE {
                    let cannon_side = if self.major_material(Color::White) == CANNON_VALUE {
                        Color::White
                    } else {
                        Color::Black
                    };
                    if self.count_color_type(cannon_side, ADVISOR) == 0 {
                        if self.count_color_type(cannon_side.flip(), ADVISOR) == 0 {
                            level = DIRECT_DRAW;
                        } else if self.count_color_type(cannon_side.flip(), ADVISOR) == 1 {
                            level = if self.count_color_type(cannon_side, BISHOP) == 0 {
                                DIRECT_DRAW
                            } else {
                                MATE_DRAW
                            };
                        } else if self.count_color_type(cannon_side, BISHOP) == 0 {
                            level = MATE_DRAW;
                        }
                    }
                }
                if self.major_material(Color::White) == CANNON_VALUE
                    && self.major_material(Color::Black) == CANNON_VALUE
                    && self.count_type(ADVISOR) == 0
                {
                    level = if self.count_type(BISHOP) == 0 {
                        DIRECT_DRAW
                    } else {
                        MATE_DRAW
                    };
                }
            }

            if level != NO_DRAW {
                if level == MATE_DRAW {
                    let moves = crate::movegen::generate_legal(self);
                    if moves.is_empty() {
                        *result = mated_in(ply);
                        return true;
                    }
                    for mv in moves {
                        self.do_move(mv);
                        let mate = !crate::movegen::has_legal_move(self);
                        self.undo_move(mv);
                        if mate {
                            return false;
                        }
                    }
                }
                *result = self.draw_value(false);
                return true;
            }
        }

        false
    }

    fn check_repetition(&mut self, base: usize, ply: i32, end: i32, result: &mut Value) -> bool {
        let cur = self.state_infos[base];
        let cur_key = cur.key;
        let cur_place = cur.piece_placement;
        let cur_rule60 = cur.rule60;
        let key_idx = (cur_key & (FILTER_SIZE as u64 - 1)) as usize;

        let mut cnt = 0;
        let p1 = state_prev(&self.state_infos, base, 1);
        let p2 = state_prev(&self.state_infos, base, 2);
        let p3 = state_prev(&self.state_infos, base, 3);
        let mut check_them = cur.checkers_bb != 0 && p2.checkers_bb != 0;
        let mut check_us = p1.checkers_bb != 0 && p3.checkers_bb != 0;

        let mut i = 4;
        while i <= end && i <= MAX_HIST as i32 {
            let stp = state_prev(&self.state_infos, base, i);
            check_them = check_them && stp.checkers_bb != 0;

            if stp.key == cur_key && stp.piece_placement == cur_place {
                cnt += 1;
                if cnt == 2 || ply > i {
                    if !check_them && !check_us {
                        if self.rule_settings.repetition == RepetitionRule::AllowChase {
                            *result = self.draw_value(true);
                        } else {
                            let v = self.chase_verdict(i, ply);
                            *result = if v == VALUE_DRAW { self.draw_value(true) } else { v };
                        }
                    } else if !check_us {
                        *result = mate_in(ply);
                    } else if !check_them {
                        *result = mated_in(ply);
                    } else {
                        *result = self.draw_value(true);
                    }

                    if *result == VALUE_DRAW || cnt == 2 {
                        return true;
                    }

                    if self.filter[key_idx] <= 1 {
                        let p1b = state_prev(&self.state_infos, base, 1);
                        let pi1 = state_prev(&self.state_infos, base, i + 1);
                        if cur_rule60 < 120
                            && p1b.key == pi1.key
                            && p1b.piece_placement == pi1.piece_placement
                        {
                            let mut j = 2;
                            while j < i {
                                let pj = state_prev(&self.state_infos, base, j);
                                let jidx = (pj.key & (FILTER_SIZE as u64 - 1)) as usize;
                                if self.filter[jidx] > 1 {
                                    break;
                                }
                                j += 1;
                            }
                            if j == i {
                                return true;
                            }
                        }
                        break;
                    }
                }
            }

            if i + 1 <= end {
                let pnext = state_prev(&self.state_infos, base, i + 1);
                check_us = check_us && pnext.checkers_bb != 0;
            }
            i += 2;
        }
        false
    }

    // A chase rollback visits existing history entries, but never writes them.
    // Keep the board snapshot out of the normal rule_judge stack frame.
    #[inline(never)]
    fn chase_verdict(&mut self, distance: i32, ply: i32) -> Value {
        let saved = (self.board, self.by_type_bb, self.by_color_bb, self.piece_count, self.board_pack, self.mid_encoding, self.side_to_move, self.id_board, self.state_idx);
        let value = self.detect_chases(distance, ply);
        (self.board, self.by_type_bb, self.by_color_bb, self.piece_count, self.board_pack, self.mid_encoding, self.side_to_move, self.id_board, self.state_idx) = saved;
        self.threats_cache[self.state_idx].set([0u128; 8]);
        self.extra_cache[self.state_idx].set(ExtraBitboards::default());
        value
    }

    /// Flips the position with colors and ranks reversed (debugging helper).
    pub fn flip(&mut self) -> Result<(), String> {
        let mut new = [NO_PIECE; SQUARE_NB];
        for r in 0..RANK_NB {
            for f in 0..FILE_NB {
                let sq = make_square(f, r);
                let pc = self.board[sq];
                if pc != NO_PIECE {
                    new[make_square(f, RANK_9 - r)] = flip_piece(pc);
                }
            }
        }
        let mut fen = String::new();
        for r in (0..=9).rev() {
            let mut empty = 0;
            for f in 0..9 {
                let pc = new[make_square(f, r)];
                if pc == NO_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        fen.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    fen.push(PIECE_TO_CHAR[pc as usize]);
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
            if r != 0 {
                fen.push('/');
            }
        }
        let stm = if self.side_to_move == Color::White { " w " } else { " b " };
        fen.push_str(stm);
        fen.push_str("- - ");
        fen.push_str(&format!(
            "{} {}",
            self.st().rule60,
            1 + (self.game_ply - (self.side_to_move == Color::Black) as i32) / 2
        ));
        self.set(&fen)
    }

    pub fn pos_is_ok(&self) -> bool {
        if self.piece_on(self.king_square(Color::White)) != W_KING
            || self.piece_on(self.king_square(Color::Black)) != B_KING
        {
            return false;
        }
        if self.count_color_type(Color::White, KING) != 1
            || self.count_color_type(Color::Black, KING) != 1
        {
            return false;
        }
        if self.pieces_color(Color::White) & self.pieces_color(Color::Black) != 0 {
            return false;
        }
        if self.pieces_color(Color::White) | self.pieces_color(Color::Black) != self.pieces() {
            return false;
        }
        for pt in PAWN..=KING {
            if self.pieces_type(pt) & !(self.pieces_color_type(Color::White, pt) | self.pieces_color_type(Color::Black, pt)) != 0
            {
                return false;
            }
        }
        true
    }

    /// A simple string representation for debugging.
    pub fn pretty(&self) -> String {
        let mut s = String::new();
        for r in (0..=9).rev() {
            s.push_str(&format!("{} ", r));
            for f in 0..9 {
                s.push(PIECE_TO_CHAR[self.board[make_square(f, r)] as usize]);
                s.push(' ');
            }
            s.push('\n');
        }
        s.push_str("  a b c d e f g h i\n");
        s.push_str(&format!("Fen: {}\n", self.fen()));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen;

    fn startpos() -> Position {
        let mut p = Position::default();
        p.set("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .unwrap();
        p
    }

    #[test]
    fn fen_roundtrip_and_move_keys() {
        let mut pos = startpos();
        let fen0 = pos.fen();
        assert_eq!(
            fen0,
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
        );
        let mut pos2 = Position::default();
        pos2.set(&fen0).unwrap();
        assert_eq!(pos2.fen(), fen0);
        assert_eq!(pos2.key(), pos.key());
        let key0 = pos.key();
        let moves = movegen::generate_legal(&pos);
        for &m in &moves {
            pos.do_move(m);
            let after = pos.fen();
            pos.undo_move(m);
            assert_eq!(pos.fen(), fen0);
            assert_eq!(pos.key(), key0);
            let _ = after;
        }
    }

    #[test]
    fn flying_general_is_illegal() {
        // A cannon on e5 is the only piece between the kings on e0 and e9.
        let mut pos = Position::default();
        pos.set("4k4/9/9/9/4C4/9/9/9/9/4K4 w - - 0 1").unwrap();
        let e5 = make_square(4, 5);
        let d5 = make_square(3, 5);
        let e6 = make_square(4, 6);
        // Moving the cannon off the e-file exposes the kings: illegal.
        assert!(!pos.legal(Move::make(e5, d5)));
        // Moving along the e-file is legal.
        assert!(pos.legal(Move::make(e5, e6)));
        // A position where the kings already face each other is rejected.
        let mut bad = Position::default();
        assert!(bad.set("4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1").is_err());
    }

    #[test]
    fn repetition_rule_judged() {
        let mut pos = startpos();
        let seq = ["h0g2", "h9g7", "g2h0", "g7h9", "h0g2", "h9g7", "g2h0", "g7h9"];
        for ms in seq {
            let m = move_from_str(ms).unwrap();
            assert!(pos.legal(m), "illegal test move {}", ms);
            pos.do_move(m);
        }
        let mut result = VALUE_NONE;
        let judged = pos.rule_judge(&mut result, 0);
        assert!(judged, "expected repetition to be adjudicated");
        assert_eq!(result, VALUE_DRAW);
    }

    #[test]
    fn rule60_and_insufficient_material_draw() {
        // Pawn present: no insufficient-material draw; rule60 119 is not yet a draw.
        let mut pos = Position::default();
        pos.set("4k4/9/9/9/9/P8/9/9/9/3K5 w - - 119 61").unwrap();
        let mut result = VALUE_NONE;
        assert!(!pos.rule_judge(&mut result, 0));
        // A quiet king move increments rule60 to 120 -> draw adjudicated.
        let d0 = make_square(3, 0);
        let d1 = make_square(3, 1);
        pos.do_move(Move::make(d0, d1));
        assert_eq!(pos.rule60_count(), 120);
        let mut result = VALUE_NONE;
        assert!(pos.rule_judge(&mut result, 0));
        assert_eq!(result, VALUE_DRAW);
        // Insufficient material (bare kings) is an immediate draw.
        let mut pos = Position::default();
        pos.set("4k4/9/9/9/9/9/9/9/9/3K5 w - - 0 1").unwrap();
        let mut result = VALUE_NONE;
        assert!(pos.rule_judge(&mut result, 0));
        assert_eq!(result, VALUE_DRAW);
    }

    #[test]
    fn knight_leg_discovered_check_is_illegal() {
        // Black king e9; white knight d7 has its leg on d8, currently occupied by
        // the black cannon. Moving the cannon away uncovers a knight check.
        let pos = {
            let mut p = Position::default();
            p.set("4k1b2/3ca4/3N1a3/9/3R5/9/9/4B4/4A4/4KA3 b - - 0 4").unwrap();
            p
        };
        assert_eq!(pos.checkers(), 0, "not in check while the leg is blocked");
        let d8 = make_square(3, 8);
        let d5 = make_square(3, 5);
        assert!(!pos.legal(Move::make(d8, d5)));
        let moves = movegen::generate_legal(&pos);
        assert!(!moves.contains(&Move::make(d8, d5)));
    }

    #[test]
    fn check_detection_and_evasions() {
        // Black king d9 in check from white rook d0; white king e0 is safe.
        let pos = {
            let mut p = Position::default();
            p.set("3k5/4a4/9/9/9/9/9/9/9/3RK4 b - - 0 1").unwrap();
            p
        };
        assert_ne!(pos.checkers(), 0);
        let moves = movegen::generate_legal(&pos);
        assert!(!moves.is_empty());
        // Every evasion must resolve the check.
        for &m in &moves {
            let mut p = pos.clone();
            p.do_move(m);
            let ksq = p.king_square(Color::Black);
            assert_eq!(p.checkers_to(Color::White, ksq, p.pieces()), 0);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod ray_checks {
    use super::*;
    #[test]
    fn rays_match_scalar_attacks() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut x = 123456789u64;
        for _ in 0..10 {
            let mut p = Position::default();
            p.set(crate::uci::START_FEN).unwrap();
            for _ in 0..80 {
                let moves = crate::movegen::generate_legal(&p);
                if moves.is_empty() {
                    break;
                }
                for s in 0..90 {
                    let occ = p.pieces();
                    let pc = p.piece_on(s);
                    let r = crate::geometry::rays(&p.board, s, pc, None).unwrap();
                    assert_eq!(r.first, rook_attacks(s, occ) & occ);
                    assert_eq!(r.second, cannon_attacks(s, occ) & occ);
                    let expected = (pawn_attacks_to(Color::White, s)
                        & p.pieces_color_type(Color::White, PAWN))
                        | (pawn_attacks_to(Color::Black, s)
                            & p.pieces_color_type(Color::Black, PAWN))
                        | (knight_to_attacks(s, occ) & p.pieces_type(KNIGHT))
                        | (bishop_attacks(s, occ) & p.pieces_type(BISHOP))
                        | (advisor_attacks(s) & p.pieces_type(ADVISOR))
                        | (king_attacks(s) & p.pieces_type(KING));
                    assert_eq!(r.incoming, expected, "incoming {s}");
                    if pc != NO_PIECE {
                        let out = match type_of(pc) {
                            PAWN => pawn_attacks(color_of(pc), s),
                            CANNON => cannon_attacks(s, occ),
                            ROOK => rook_attacks(s, occ),
                            KNIGHT => knight_attacks(s, occ),
                            BISHOP => bishop_attacks(s, occ),
                            ADVISOR => advisor_attacks(s),
                            _ => king_attacks(s),
                        };
                        assert_eq!(r.out, out & occ, "out {s}");
                    }
                }
                for m in &moves {
                    let f = m.from_sq();
                    let t = m.to_sq();
                    let occ = p.pieces() ^ square_bb(f) ^ square_bb(t);
                    let r = crate::geometry::rays(&p.board, t, p.piece_on(f), Some(f)).unwrap();
                    assert_eq!(r.incoming, p.attackers_to(t, occ) & occ, "see {m}");
                }
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                p.do_move(moves[x as usize % moves.len()]);
            }
        }
    }
}

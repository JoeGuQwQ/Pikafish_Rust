//! Minimal pure-Rust Zstandard decompressor (decode only).
//!
//! Implements the subset of RFC 8878 needed for zstd-compressed NNUE files:
//! raw/RLE/compressed blocks, raw/RLE/Huffman/Treeless literals, and FSE/RLE/
//! predefined sequence decoding. Dictionaries and checksums are not supported
//! (frames using them are rejected or checksum bytes are skipped).

const MAGIC: u32 = 0xFD2FB528;
const MAX_BLOCK_SIZE: usize = 131072;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZstdError(pub String);

impl std::fmt::Display for ZstdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "zstd: {}", self.0)
    }
}
impl std::error::Error for ZstdError {}

fn err<T>(msg: &str) -> Result<T, ZstdError> {
    Err(ZstdError(msg.to_string()))
}

type R<T> = Result<T, ZstdError>;

#[inline(always)]
fn high_bit32(v: u32) -> u32 {
    31 - v.leading_zeros()
}

#[inline(always)]
fn read_le16(d: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([d[p], d[p + 1]])
}
#[inline(always)]
fn read_le24(d: &[u8], p: usize) -> u32 {
    d[p] as u32 | ((d[p + 1] as u32) << 8) | ((d[p + 2] as u32) << 16)
}
#[inline(always)]
fn read_le32(d: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]])
}

// ---------------------------------------------------------------------------
// Forward bit reader (FSE table descriptions)
// ---------------------------------------------------------------------------

struct FwdBits<'a> {
    data: &'a [u8],
    pos: usize, // absolute bit position (LSB-first)
}

impl<'a> FwdBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        FwdBits { data, pos: 0 }
    }
    fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte = self.pos >> 3;
        let off = (self.pos & 7) as u32;
        let mut v = 0u64;
        for i in 0..5 {
            if byte + i < self.data.len() {
                v |= (self.data[byte + i] as u64) << (8 * i);
            }
        }
        let mask = if n >= 32 { u32::MAX as u64 } else { (1u64 << n) - 1 };
        ((v >> off) & mask) as u32
    }
    fn skip(&mut self, n: u32) {
        self.pos += n as usize;
    }
    fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.skip(n);
        v
    }
    fn consumed_bytes(&self) -> usize {
        (self.pos + 7) >> 3
    }
}

// ---------------------------------------------------------------------------
// Reverse bit reader (sequences, FSE streams, Huffman streams)
// ---------------------------------------------------------------------------

struct RevBits<'a> {
    data: &'a [u8],
    /// Absolute bit index of the next bit to be read (sentinel excluded).
    pos: i64,
    overflow: bool,
}

impl<'a> RevBits<'a> {
    fn new(data: &'a [u8]) -> R<Self> {
        if data.is_empty() {
            return err("empty reverse bitstream");
        }
        let last = *data.last().unwrap();
        if last == 0 {
            return err("missing end mark in bitstream");
        }
        let sentinel = (data.len() - 1) * 8 + (7 - last.leading_zeros() as usize);
        Ok(RevBits {
            data,
            pos: sentinel as i64 - 1,
            overflow: false,
        })
    }

    /// Peeks `n` bits without consuming; missing low bits are zero.
    fn peek(&self, n: u32) -> u32 {
        if n == 0 || self.pos < 0 {
            return 0;
        }
        let end = self.pos as usize;
        let avail = end + 1;
        let take = (n as usize).min(avail);
        let start = end + 1 - take;
        let bs = start >> 3;
        let bit_off = start & 7;
        let mask = if take >= 32 {
            u32::MAX as u64
        } else {
            (1u64 << take) - 1
        };
        if take <= 56 && bit_off + take <= 64 && bs + 8 <= self.data.len() {
            let word = u64::from_le_bytes(self.data[bs..bs + 8].try_into().unwrap());
            let v = ((word >> bit_off) & mask) as u32;
            return v << (n as usize - take);
        }
        let be = end >> 3;
        let mut word = 0u64;
        for i in 0..=(be - bs) {
            word |= (self.data[bs + i] as u64) << (8 * i);
        }
        let v = ((word >> bit_off) & mask) as u32;
        v << (n as usize - take)
    }

    fn skip(&mut self, n: u32) {
        if self.pos - (n as i64) < -1 {
            self.overflow = true;
        }
        self.pos -= n as i64;
    }

    fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.skip(n);
        v
    }

    fn over_read(&self) -> bool {
        self.overflow || self.pos < -1
    }
}

// ---------------------------------------------------------------------------
// FSE tables
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FseEntry {
    base_value: u32,
    nb_add_bits: u8,
    nb_bits: u8,
    next_state: u16,
}

#[derive(Clone)]
struct FseSeqTable {
    table_log: u8,
    entries: Vec<FseEntry>,
}

fn build_fse_seq_table(
    norm: &[i16],
    table_log: u8,
    base_value: &[u32],
    add_bits: &[u8],
) -> R<FseSeqTable> {
    let max_symbol = norm.len() - 1;
    if table_log > 9 {
        return err("fse table log too large");
    }
    let table_size = 1usize << table_log;
    let mut sym_of = vec![0usize; table_size];
    let mut symbol_next = vec![0u16; max_symbol + 1];
    let mut high = table_size as i64 - 1;
    for s in 0..=max_symbol {
        let n = norm[s];
        if n == -1 {
            if high < 0 {
                return err("invalid FSE distribution");
            }
            sym_of[high as usize] = s;
            high -= 1;
            symbol_next[s] = 1;
        } else {
            symbol_next[s] = n.max(0) as u16;
        }
    }
    let lowprob_end = (high + 1).max(0) as usize;
    let table_mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mut position = 0usize;
    for s in 0..=max_symbol {
        let n = norm[s];
        if n > 0 {
            for _ in 0..n {
                sym_of[position] = s;
                position = (position + step) & table_mask;
                while position >= lowprob_end {
                    position = (position + step) & table_mask;
                }
            }
        }
    }
    let mut entries = Vec::with_capacity(table_size);
    for u in 0..table_size {
        let s = sym_of[u];
        let next_state = symbol_next[s];
        symbol_next[s] += 1;
        let nb_bits = table_log - high_bit32(next_state as u32) as u8;
        let new_state = ((next_state as usize) << nb_bits) - table_size;
        if s >= base_value.len() || s >= add_bits.len() {
            return err("invalid FSE symbol");
        }
        entries.push(FseEntry {
            base_value: base_value[s],
            nb_add_bits: add_bits[s],
            nb_bits,
            next_state: new_state as u16,
        });
    }
    Ok(FseSeqTable { table_log, entries })
}

#[derive(Clone, Copy)]
struct FseDEntry {
    symbol: u8,
    nb_bits: u8,
    new_state: u16,
}

fn build_fse_dtable(norm: &[i16], table_log: u8) -> R<Vec<FseDEntry>> {
    let max_symbol = norm.len() - 1;
    if table_log > 15 {
        return err("fse table log too large");
    }
    let table_size = 1usize << table_log;
    let mut sym_of = vec![0usize; table_size];
    let mut symbol_next = vec![0u16; max_symbol + 1];
    let mut high = table_size as i64 - 1;
    for s in 0..=max_symbol {
        let n = norm[s];
        if n == -1 {
            if high < 0 {
                return err("invalid FSE distribution");
            }
            sym_of[high as usize] = s;
            high -= 1;
            symbol_next[s] = 1;
        } else {
            symbol_next[s] = n.max(0) as u16;
        }
    }
    let lowprob_end = (high + 1).max(0) as usize;
    let table_mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mut position = 0usize;
    for s in 0..=max_symbol {
        let n = norm[s];
        if n > 0 {
            for _ in 0..n {
                sym_of[position] = s;
                position = (position + step) & table_mask;
                while position >= lowprob_end {
                    position = (position + step) & table_mask;
                }
            }
        }
    }
    let mut entries = Vec::with_capacity(table_size);
    for u in 0..table_size {
        let s = sym_of[u];
        let next_state = symbol_next[s];
        symbol_next[s] += 1;
        let nb_bits = table_log - high_bit32(next_state as u32) as u8;
        let new_state = ((next_state as usize) << nb_bits) - table_size;
        entries.push(FseDEntry {
            symbol: s as u8,
            nb_bits,
            new_state: new_state as u16,
        });
    }
    Ok(entries)
}

/// Reads a normalized FSE distribution header (port of FSE_readNCount).
fn fse_read_ncount(src: &[u8], max_symbol: usize) -> R<(Vec<i16>, u8, usize)> {
    let max_sv1 = max_symbol + 1;
    let mut norm = vec![0i16; max_sv1];
    let mut bits = FwdBits::new(src);

    let table_log = (bits.read(4) + 5) as u8;
    if table_log > 15 {
        return err("FSE table log too large");
    }
    let nb_bits0 = table_log;
    let mut remaining = (1i32 << nb_bits0) + 1;
    let mut threshold = 1i32 << nb_bits0;
    let mut nb_bits: i32 = nb_bits0 as i32 + 1;
    let mut charnum = 0usize;
    let mut previous0 = false;

    loop {
        if previous0 {
            loop {
                let v = bits.read(2);
                if v == 3 {
                    charnum += 3;
                    if charnum >= max_sv1 {
                        break;
                    }
                } else {
                    charnum += v as usize;
                    break;
                }
            }
            if charnum >= max_sv1 {
                break;
            }
        }
        let max = (2 * threshold - 1) - remaining;
        let peek = bits.peek(nb_bits as u32) as i32;
        let mut count;
        if (peek & (threshold - 1)) < max {
            count = peek & (threshold - 1);
            bits.skip(nb_bits as u32 - 1);
        } else {
            count = peek & (2 * threshold - 1);
            if count >= threshold {
                count -= max;
            }
            bits.skip(nb_bits as u32);
        }
        count -= 1;
        if count >= 0 {
            remaining -= count;
        } else {
            remaining += count;
        }
        norm[charnum] = count as i16;
        charnum += 1;
        previous0 = count == 0;
        if remaining < threshold {
            if remaining <= 1 {
                break;
            }
            nb_bits = high_bit32(remaining as u32) as i32 + 1;
            threshold = 1 << (nb_bits - 1);
        }
        if charnum >= max_sv1 {
            break;
        }
    }
    if remaining != 1 {
        return err("corrupted FSE distribution");
    }
    if charnum > max_sv1 {
        return err("FSE symbol value too small");
    }
    let consumed = bits.consumed_bytes();
    if consumed > src.len() {
        return err("FSE header overrun");
    }
    norm.truncate(charnum);
    Ok((norm, table_log, consumed))
}

/// FSE decompression of byte symbols (used for Huffman weight tables).
fn fse_decompress_symbols(src: &[u8], max_out: usize, max_log: u8) -> R<Vec<u8>> {
    let (norm, table_log, header_len) = fse_read_ncount(src, 255)?;
    if table_log > max_log {
        return err("FSE table log exceeds limit");
    }
    let dt = build_fse_dtable(&norm, table_log)?;
    let payload = &src[header_len..];
    let mut bits = RevBits::new(payload)?;
    let mut s1 = bits.read(table_log as u32) as usize;
    let mut s2 = bits.read(table_log as u32) as usize;
    let mut out = Vec::with_capacity(max_out.min(256));
    loop {
        if out.len() + 2 > max_out + 8 {
            return err("FSE output too large");
        }
        let e1 = dt[s1];
        out.push(e1.symbol);
        s1 = e1.new_state as usize + bits.read(e1.nb_bits as u32) as usize;
        if bits.over_read() {
            let e2 = dt[s2];
            out.push(e2.symbol);
            break;
        }
        let e2 = dt[s2];
        out.push(e2.symbol);
        s2 = e2.new_state as usize + bits.read(e2.nb_bits as u32) as usize;
        if bits.over_read() {
            let e1 = dt[s1];
            out.push(e1.symbol);
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Huffman tables
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct HufEntry {
    symbol: u8,
    nb_bits: u8,
}

#[derive(Clone)]
struct HufTable {
    table_log: u8,
    entries: Vec<HufEntry>,
}

fn huf_read_stats(src: &[u8]) -> R<(Vec<u8>, u8, usize)> {
    if src.is_empty() {
        return err("empty Huffman tree description");
    }
    let i_size = src[0] as usize;
    let mut weights: Vec<u8>;
    let consumed: usize;
    if i_size >= 128 {
        let o_size = i_size - 127;
        let nbytes = (o_size + 1) / 2;
        if 1 + nbytes > src.len() {
            return err("Huffman tree description truncated");
        }
        weights = vec![0u8; o_size];
        for n in 0..o_size {
            let b = src[1 + n / 2];
            weights[n] = if n % 2 == 0 { b >> 4 } else { b & 15 };
        }
        consumed = 1 + nbytes;
    } else {
        if 1 + i_size > src.len() {
            return err("Huffman tree description truncated");
        }
        weights = fse_decompress_symbols(&src[1..1 + i_size], 255, 6)?;
        consumed = 1 + i_size;
    }
    let mut weight_total = 0u32;
    for &w in &weights {
        if w > 12 {
            return err("Huffman weight too large");
        }
        weight_total += (1u32 << w) >> 1;
    }
    if weight_total == 0 {
        return err("empty Huffman tree");
    }
    let table_log = (high_bit32(weight_total) + 1) as u8;
    if table_log > 12 {
        return err("Huffman table log too large");
    }
    let total = 1u32 << table_log;
    let rest = total - weight_total;
    if rest == 0 || (rest & (rest - 1)) != 0 {
        return err("invalid Huffman last weight");
    }
    let last_weight = high_bit32(rest) + 1;
    weights.push(last_weight as u8);
    let rank1 = weights.iter().filter(|&&w| w == 1).count();
    if rank1 < 2 || rank1 % 2 != 0 {
        return err("invalid Huffman tree");
    }
    Ok((weights, table_log, consumed))
}

impl HufTable {
    fn from_description(src: &[u8]) -> R<(HufTable, usize)> {
        let (weights, table_log, consumed) = huf_read_stats(src)?;
        let nb_symbols = weights.len();
        let mut rank_val = [0u32; 16];
        for &w in &weights {
            rank_val[w as usize] += 1;
        }
        // Symbols ordered by weight, then by symbol value.
        let mut symbols = vec![0u8; nb_symbols];
        let mut rank_start = [0u32; 16];
        let mut next = 0u32;
        for w in 0..=table_log as usize {
            rank_start[w] = next;
            next += rank_val[w];
        }
        for n in 0..nb_symbols {
            let w = weights[n] as usize;
            symbols[rank_start[w] as usize] = n as u8;
            rank_start[w] += 1;
        }
        let mut entries = vec![HufEntry::default(); 1usize << table_log];
        let mut symbol = rank_val[0] as usize;
        let mut pos = 0usize;
        for w in 1..=table_log as usize {
            let count = rank_val[w] as usize;
            let length = 1usize << (w - 1);
            let nb_bits = (table_log as usize + 1 - w) as u8;
            for s in 0..count {
                let sym = symbols[symbol + s];
                for u in 0..length {
                    entries[pos + s * length + u] = HufEntry { symbol: sym, nb_bits };
                }
            }
            symbol += count;
            pos += count * length;
        }
        if pos != entries.len() {
            return err("Huffman table not filled");
        }
        Ok((
            HufTable {
                table_log,
                entries,
            },
            consumed,
        ))
    }

    fn decode_stream(&self, src: &[u8], out: &mut Vec<u8>, out_len: usize) -> R<()> {
        let mut bits = RevBits::new(src)?;
        let dt_log = self.table_log as u32;
        let start = out.len();
        for _ in 0..out_len {
            let val = bits.peek(dt_log) as usize;
            let e = self.entries[val];
            if e.nb_bits == 0 {
                return err("invalid Huffman code");
            }
            bits.skip(e.nb_bits as u32);
            out.push(e.symbol);
        }
        if bits.overflow || bits.pos != -1 {
            // All bits must be consumed exactly.
            return err("Huffman stream not fully consumed");
        }
        let _ = start;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Sequence code tables (RFC 8878 / zstd internal tables)
// ---------------------------------------------------------------------------

const MAX_LL: usize = 35;
const MAX_ML: usize = 52;
const MAX_OFF: usize = 31;

const LL_BASE: [u32; MAX_LL + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48,
    64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
const LL_BITS: [u8; MAX_LL + 1] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16,
];
const LL_DEFAULT_NORM: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1,
    1, -1, -1, -1, -1,
];

const ML_BASE: [u32; MAX_ML + 1] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];
const ML_BITS: [u8; MAX_ML + 1] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
const ML_DEFAULT_NORM: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

const OF_BASE: [u32; MAX_OFF + 1] = [
    0, 1, 1, 5, 13, 29, 61, 125, 253, 509, 1021, 2045, 4093, 8189, 16381, 32765, 65533, 131069,
    262141, 524285, 1048573, 2097149, 4194301, 8388605, 16777213, 33554429, 67108861, 134217725,
    268435453, 536870909, 1073741821, 2147483645,
];
const OF_BITS: [u8; MAX_OFF + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];
const OF_DEFAULT_NORM: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

struct DefaultTables {
    ll: FseSeqTable,
    of: FseSeqTable,
    ml: FseSeqTable,
}

fn default_tables() -> &'static DefaultTables {
    use std::sync::OnceLock;
    static TABLES: OnceLock<DefaultTables> = OnceLock::new();
    TABLES.get_or_init(|| DefaultTables {
        ll: build_fse_seq_table(&LL_DEFAULT_NORM, 6, &LL_BASE, &LL_BITS).unwrap(),
        of: build_fse_seq_table(&OF_DEFAULT_NORM, 5, &OF_BASE, &OF_BITS).unwrap(),
        ml: build_fse_seq_table(&ML_DEFAULT_NORM, 6, &ML_BASE, &ML_BITS).unwrap(),
    })
}

// ---------------------------------------------------------------------------
// Block decoding
// ---------------------------------------------------------------------------

struct BlockState {
    literals: Vec<u8>,
    huf: Option<HufTable>,
    huf_valid: bool,
    ll_table: Option<std::rc::Rc<FseSeqTable>>,
    of_table: Option<std::rc::Rc<FseSeqTable>>,
    ml_table: Option<std::rc::Rc<FseSeqTable>>,
    fse_entropy: bool,
    rep: [usize; 3],
}

impl Default for BlockState {
    fn default() -> Self {
        BlockState {
            literals: Vec::new(),
            huf: None,
            huf_valid: false,
            ll_table: None,
            of_table: None,
            ml_table: None,
            fse_entropy: false,
            rep: [1, 4, 8],
        }
    }
}

fn decode_literals(block: &[u8], st: &mut BlockState) -> R<(usize, Vec<u8>)> {
    if block.len() < 2 {
        return err("truncated block");
    }
    let bh = block[0];
    let lit_type = bh & 3;
    let size_format = (bh >> 2) & 3;
    match lit_type {
        0 | 1 => {
            // Raw or RLE literals
            let (header_len, lit_size) = match size_format {
                0 | 2 => (1usize, (bh >> 3) as usize),
                1 => {
                    if block.len() < 2 {
                        return err("truncated literals header");
                    }
                    (2usize, read_le16(block, 0) as usize >> 4)
                }
                _ => {
                    if block.len() < 3 {
                        return err("truncated literals header");
                    }
                    (3usize, (read_le24(block, 0) as usize) >> 4)
                }
            };
            if lit_size > MAX_BLOCK_SIZE {
                return err("literals size too large");
            }
            if lit_type == 0 {
                if header_len + lit_size > block.len() {
                    return err("raw literals truncated");
                }
                let lits = block[header_len..header_len + lit_size].to_vec();
                return Ok((header_len + lit_size, lits));
            } else {
                if header_len + 1 > block.len() {
                    return err("RLE literals truncated");
                }
                let byte = block[header_len];
                return Ok((header_len + 1, vec![byte; lit_size]));
            }
        }
        _ => {
            // Compressed or Treeless literals
            let (header_len, lit_size, lit_csize, single_stream) = match size_format {
                0 | 1 => {
                    if block.len() < 3 {
                        return err("truncated compressed literals header");
                    }
                    let lhc = read_le24(block, 0);
                    let lit_size = ((lhc >> 4) & 0x3FF) as usize;
                    let lit_csize = ((lhc >> 14) & 0x3FF) as usize;
                    (3usize, lit_size, lit_csize, size_format == 0)
                }
                2 => {
                    if block.len() < 4 {
                        return err("truncated compressed literals header");
                    }
                    let lhc = read_le32(block, 0);
                    let lit_size = ((lhc >> 4) & 0x3FFF) as usize;
                    let lit_csize = (lhc >> 18) as usize;
                    (4usize, lit_size, lit_csize, false)
                }
                _ => {
                    if block.len() < 5 {
                        return err("truncated compressed literals header");
                    }
                    let lhc = read_le32(block, 0);
                    let lit_size = ((lhc >> 4) & 0x3FFFF) as usize;
                    let lit_csize = ((lhc >> 22) as usize) + ((block[4] as usize) << 10);
                    (5usize, lit_size, lit_csize, false)
                }
            };
            if lit_size > MAX_BLOCK_SIZE {
                return err("literals size too large");
            }
            if !single_stream && lit_size < 6 {
                return err("literals too small for 4 streams");
            }
            if header_len + lit_csize > block.len() {
                return err("compressed literals truncated");
            }
            let payload = &block[header_len..header_len + lit_csize];
            let mut out = Vec::with_capacity(lit_size);
            if lit_type == 2 {
                let (table, consumed) = HufTable::from_description(payload)?;
                if consumed > payload.len() {
                    return err("Huffman description truncated");
                }
                let data = &payload[consumed..];
                decode_huf_literals(&table, data, lit_size, single_stream, &mut out)?;
                st.huf = Some(table);
                st.huf_valid = true;
            } else {
                // Treeless: reuse previous Huffman table
                if !st.huf_valid {
                    return err("treeless literals without Huffman table");
                }
                let table = st.huf.clone().unwrap();
                decode_huf_literals(&table, payload, lit_size, single_stream, &mut out)?;
            }
            if out.len() != lit_size {
                return err("literals size mismatch");
            }
            Ok((header_len + lit_csize, out))
        }
    }
}

fn decode_huf_literals(
    table: &HufTable,
    data: &[u8],
    lit_size: usize,
    single_stream: bool,
    out: &mut Vec<u8>,
) -> R<()> {
    if single_stream {
        table.decode_stream(data, out, lit_size)?;
        return Ok(());
    }
    if data.len() < 10 {
        return err("4-stream literals too short");
    }
    if lit_size < 6 {
        return err("4-stream literals too small");
    }
    let len1 = read_le16(data, 0) as usize;
    let len2 = read_le16(data, 2) as usize;
    let len3 = read_le16(data, 4) as usize;
    let total = data.len();
    if 6 + len1 + len2 + len3 > total {
        return err("invalid 4-stream jump table");
    }
    let len4 = total - 6 - len1 - len2 - len3;
    let segment = (lit_size + 3) / 4;
    let starts = [
        6,
        6 + len1,
        6 + len1 + len2,
        6 + len1 + len2 + len3,
    ];
    let lens = [len1, len2, len3, len4];
    for i in 0..4 {
        let this_len = if i == 3 { lit_size - 3 * segment } else { segment };
        if i < 3 && segment == 0 {
            return err("invalid 4-stream split");
        }
        table.decode_stream(&data[starts[i]..starts[i] + lens[i]], out, this_len)?;
    }
    Ok(())
}

fn parse_seq_table(
    mode: u8,
    src: &[u8],
    pos: &mut usize,
    default: &FseSeqTable,
    current: &mut Option<std::rc::Rc<FseSeqTable>>,
    fse_entropy: bool,
    max_symbol: usize,
    base: &[u32],
    add_bits: &[u8],
    max_log: u8,
) -> R<()> {
    match mode {
        0 => {
            *current = Some(std::rc::Rc::new(default.clone()));
            Ok(())
        }
        1 => {
            // RLE: one symbol
            if *pos >= src.len() {
                return err("truncated RLE sequence table");
            }
            let sym = src[*pos] as usize;
            *pos += 1;
            if sym > max_symbol {
                return err("RLE symbol out of range");
            }
            *current = Some(std::rc::Rc::new(FseSeqTable {
                table_log: 0,
                entries: vec![FseEntry {
                    base_value: base[sym],
                    nb_add_bits: add_bits[sym],
                    nb_bits: 0,
                    next_state: 0,
                }],
            }));
            Ok(())
        }
        2 => {
            let (norm, table_log, consumed) = fse_read_ncount(&src[*pos..], max_symbol)?;
            if table_log > max_log {
                return err("sequence FSE table log too large");
            }
            *pos += consumed;
            *current = Some(std::rc::Rc::new(build_fse_seq_table(
                &norm, table_log, base, add_bits,
            )?));
            Ok(())
        }
        _ => {
            if !fse_entropy || current.is_none() {
                return err("repeat sequence table without previous table");
            }
            Ok(())
        }
    }
}

fn decode_compressed_block(block: &[u8], st: &mut BlockState, out: &mut Vec<u8>) -> R<()> {
    let (lit_consumed, literals) = decode_literals(block, st)?;
    st.literals = literals;
    if lit_consumed > block.len() {
        return err("literals overrun");
    }
    let seq_section = &block[lit_consumed..];
    if seq_section.is_empty() {
        return err("missing sequences section");
    }
    let mut pos = 0usize;
    let mut nb_seq = seq_section[pos] as usize;
    pos += 1;
    if nb_seq > 0x7F {
        if nb_seq == 0xFF {
            if pos + 2 > seq_section.len() {
                return err("truncated sequence count");
            }
            nb_seq = read_le16(seq_section, pos) as usize + 0x7F00;
            pos += 2;
        } else {
            if pos >= seq_section.len() {
                return err("truncated sequence count");
            }
            nb_seq = ((nb_seq - 0x80) << 8) + seq_section[pos] as usize;
            pos += 1;
        }
    }

    if nb_seq == 0 {
        if pos != seq_section.len() {
            return err("extraneous data after zero sequences");
        }
        out.extend_from_slice(&st.literals);
        return Ok(());
    }

    if pos >= seq_section.len() {
        return err("missing sequence modes");
    }
    let modes = seq_section[pos];
    if modes & 3 != 0 {
        return err("reserved sequence mode bits set");
    }
    pos += 1;
    let ll_mode = modes >> 6;
    let of_mode = (modes >> 4) & 3;
    let ml_mode = (modes >> 2) & 3;
    let dbg = std::env::var("ZSTD_DEBUG").is_ok();
    if dbg {
        eprintln!("block: nb_seq={} lit_len={} modes ll={} of={} ml={}", nb_seq, st.literals.len(), ll_mode, of_mode, ml_mode);
    }

    let defaults = default_tables();
    parse_seq_table(
        ll_mode,
        seq_section,
        &mut pos,
        &defaults.ll,
        &mut st.ll_table,
        st.fse_entropy,
        MAX_LL,
        &LL_BASE,
        &LL_BITS,
        9,
    )?;
    parse_seq_table(
        of_mode,
        seq_section,
        &mut pos,
        &defaults.of,
        &mut st.of_table,
        st.fse_entropy,
        MAX_OFF,
        &OF_BASE,
        &OF_BITS,
        8,
    )?;
    parse_seq_table(
        ml_mode,
        seq_section,
        &mut pos,
        &defaults.ml,
        &mut st.ml_table,
        st.fse_entropy,
        MAX_ML,
        &ML_BASE,
        &ML_BITS,
        9,
    )?;

    st.fse_entropy = true;
    let ll_table = st.ll_table.as_ref().unwrap().clone();
    let of_table = st.of_table.as_ref().unwrap().clone();
    let ml_table = st.ml_table.as_ref().unwrap().clone();

    let payload = &seq_section[pos..];
    let mut bits = RevBits::new(payload)?;
    let mut ll_state = bits.read(ll_table.table_log as u32) as usize;
    let mut of_state = bits.read(of_table.table_log as u32) as usize;
    let mut ml_state = bits.read(ml_table.table_log as u32) as usize;

    let mut prev_offset = st.rep;
    let mut lit_pos = 0usize;

    for seq_idx in 0..nb_seq {
        let ll_e = ll_table.entries[ll_state];
        let of_e = of_table.entries[of_state];
        let ml_e = ml_table.entries[ml_state];

        // Offset extra bits
        let offset: usize;
        if of_e.nb_add_bits > 1 {
            offset = of_e.base_value as usize + bits.read(of_e.nb_add_bits as u32) as usize;
            prev_offset[2] = prev_offset[1];
            prev_offset[1] = prev_offset[0];
            prev_offset[0] = offset;
        } else {
            let ll0 = (ll_e.base_value == 0) as usize;
            if of_e.nb_add_bits == 0 {
                let o = prev_offset[ll0];
                prev_offset[1] = prev_offset[1 - ll0];
                prev_offset[0] = o;
                offset = o;
            } else {
                let raw = of_e.base_value as usize + ll0 + bits.read(1) as usize;
                let mut temp = if raw == 3 {
                    prev_offset[0].wrapping_sub(1)
                } else {
                    prev_offset[raw.min(2)]
                };
                if temp == 0 {
                    temp = usize::MAX;
                }
                if raw != 1 {
                    prev_offset[2] = prev_offset[1];
                }
                prev_offset[1] = prev_offset[0];
                prev_offset[0] = temp;
                offset = temp;
            }
        }
        let mut match_len = ml_e.base_value as usize;
        if ml_e.nb_add_bits > 0 {
            match_len += bits.read(ml_e.nb_add_bits as u32) as usize;
        }
        let mut lit_len = ll_e.base_value as usize;
        if ll_e.nb_add_bits > 0 {
            lit_len += bits.read(ll_e.nb_add_bits as u32) as usize;
        }

        if seq_idx + 1 < nb_seq {
            ll_state = ll_e.next_state as usize + bits.read(ll_e.nb_bits as u32) as usize;
            ml_state = ml_e.next_state as usize + bits.read(ml_e.nb_bits as u32) as usize;
            of_state = of_e.next_state as usize + bits.read(of_e.nb_bits as u32) as usize;
        }

        if bits.over_read() {
            return err("sequence bitstream overrun");
        }

        if let Ok(t) = std::env::var("ZSTD_TRACE_POS") {
            let t: usize = t.parse().unwrap_or(0);
            if out.len() > t.saturating_sub(200) && out.len() < t + 200 {
                eprintln!("    [near {}] seq {}/{}: lit={} match={} offset={} of=({},{}) ll=({},{}) ml=({},{})", t, seq_idx, nb_seq, lit_len, match_len, offset, of_e.nb_add_bits, of_e.base_value, ll_e.nb_add_bits, ll_e.base_value, ml_e.nb_add_bits, ml_e.base_value);
            }
        }
        if std::env::var("ZSTD_DEBUG").is_ok() {
            eprintln!("    seq {}/{}: lit={} match={} offset={} of_code=({},{}) ll_code=({},{}) ml_code=({},{})", seq_idx, nb_seq, lit_len, match_len, offset, of_e.nb_add_bits, of_e.base_value, ll_e.nb_add_bits, ll_e.base_value, ml_e.nb_add_bits, ml_e.base_value);
        }
        // Execute sequence: literals first, then match.
        if lit_pos + lit_len > st.literals.len() {
            return err("literal length exceeds literals buffer");
        }
        out.extend_from_slice(&st.literals[lit_pos..lit_pos + lit_len]);
        lit_pos += lit_len;

        if offset == usize::MAX || offset == 0 || offset > out.len() {
            if let Ok(t) = std::env::var("ZSTD_TRACE_POS") {
            let t: usize = t.parse().unwrap_or(0);
            if out.len() > t.saturating_sub(200) && out.len() < t + 200 {
                eprintln!("    [near {}] seq {}/{}: lit={} match={} offset={} of=({},{}) ll=({},{}) ml=({},{})", t, seq_idx, nb_seq, lit_len, match_len, offset, of_e.nb_add_bits, of_e.base_value, ll_e.nb_add_bits, ll_e.base_value, ml_e.nb_add_bits, ml_e.base_value);
            }
        }
        if std::env::var("ZSTD_DEBUG").is_ok() {
                eprintln!("seq {}/{}: lit_len={} match_len={} offset={} prev_off={:?} out_len={} ll_base={} of_base={} of_add={} self.bits_pos={}", seq_idx, nb_seq, lit_len, match_len, offset, prev_offset, out.len(), ll_e.base_value, of_e.base_value, of_e.nb_add_bits, bits.pos);
            }
            return err("invalid match offset");
        }
        let match_start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(match_start..match_start + match_len);
        } else {
            // Overlapping copy (repeat pattern).
            for i in 0..match_len {
                let b = out[match_start + i];
                out.push(b);
            }
        }
    }

    if bits.overflow || bits.pos != -1 {
        return err("sequence bitstream not fully consumed");
    }

    st.rep = prev_offset;
    // Copy remaining literals.
    if lit_pos < st.literals.len() {
        out.extend_from_slice(&st.literals[lit_pos..]);
    }
    Ok(())
}

/// Decompress a zstd frame (or concatenated frames) into a byte vector.
pub fn decompress(src: &[u8]) -> R<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    let mut frame_start = 0usize;
    if src.len() < 4 {
        return err("input too short");
    }
    while frame_start < src.len() {
        let p = frame_start;
        if p + 4 > src.len() {
            return err("truncated frame");
        }
        let magic = read_le32(src, p);
        if magic != MAGIC {
            return err("invalid zstd magic");
        }
        let mut pos = p + 4;
        if pos >= src.len() {
            return err("truncated frame header");
        }
        let fhd = src[pos];
        pos += 1;
        let fcs_flag = fhd >> 6;
        let single_segment = (fhd >> 5) & 1 != 0;
        let checksum = (fhd >> 2) & 1 != 0;
        let dict_flag = fhd & 3;
        let mut window_size: u64 = 0;
        if !single_segment {
            if pos >= src.len() {
                return err("truncated window descriptor");
            }
            let wd = src[pos];
            pos += 1;
            let exponent = (wd >> 3) as u32;
            let mantissa = (wd & 7) as u64;
            let base = 1u64 << (10 + exponent);
            window_size = base + (base / 8) * mantissa;
        }
        let dict_size = match dict_flag {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        if pos + dict_size > src.len() {
            return err("truncated dictionary id");
        }
        if dict_size > 0 {
            // No dictionary support: reject frames that reference one.
            let mut id = 0u64;
            for i in 0..dict_size {
                id |= (src[pos + i] as u64) << (8 * i);
            }
            if id != 0 {
                return err("zstd dictionaries are not supported");
            }
            pos += dict_size;
        }
        let fcs_size = match fcs_flag {
            0 => {
                if single_segment {
                    1
                } else {
                    0
                }
            }
            1 => 2,
            2 => 4,
            _ => 8,
        };
        if pos + fcs_size > src.len() {
            return err("truncated frame content size");
        }
        let mut content_size: u64 = 0;
        if fcs_size > 0 {
            content_size = match fcs_size {
                1 => src[pos] as u64,
                2 => read_le16(src, pos) as u64 + 256,
                4 => read_le32(src, pos) as u64,
                _ => {
                    let mut v = 0u64;
                    for i in 0..8 {
                        v |= (src[pos + i] as u64) << (8 * i);
                    }
                    v
                }
            };
            pos += fcs_size;
        }
        let _ = window_size;
        let frame_output_start = out.len();

        let mut state = BlockState::default();
        loop {
            if pos + 3 > src.len() {
                return err("truncated block header");
            }
            let bh = read_le24(src, pos);
            pos += 3;
            let last = bh & 1 != 0;
            let btype = (bh >> 1) & 3;
            let bsize = (bh >> 3) as usize;
            match btype {
                0 => {
                    if pos + bsize > src.len() {
                        return err("truncated raw block");
                    }
                    out.extend_from_slice(&src[pos..pos + bsize]);
                    pos += bsize;
                }
                1 => {
                    if pos + 1 > src.len() {
                        return err("truncated RLE block");
                    }
                    let byte = src[pos];
                    pos += 1;
                    out.extend(std::iter::repeat(byte).take(bsize));
                }
                2 => {
                    if bsize > MAX_BLOCK_SIZE || pos + bsize > src.len() {
                        return err("truncated compressed block");
                    }
                    let before = out.len();
                    decode_compressed_block(&src[pos..pos + bsize], &mut state, &mut out)?;
                    let produced = out.len() - before;
                    if produced > MAX_BLOCK_SIZE {
                        return err("compressed block output too large");
                    }
                    pos += bsize;
                }
                _ => return err("reserved block type"),
            }
            if last {
                break;
            }
        }
        if checksum {
            if pos + 4 > src.len() {
                return err("truncated content checksum");
            }
            pos += 4;
        }
        if content_size != 0 && (out.len() - frame_output_start) as u64 != content_size {
            return err("frame content size mismatch");
        }
        frame_start = pos;
        if frame_start == src.len() {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decompress_rle_block() {
        // Hand-built frame: magic, descriptor (single segment, fcs 1 byte), fcs=5,
        // last RLE block of size 5 with byte 'a', checksum off.
        let mut frame = [
            0x28, 0xB5, 0x2F, 0xFD, // magic
            0x20, // FHD: single segment, fcs flag 0
            0x05, // fcs = 5
            0x00, 0x00, 0x00, // block header
            b'a',
        ];
        frame[6] = 0b011 | (5 << 3);
        let out = decompress(&frame).unwrap();
        assert_eq!(out, b"aaaaa");
        let _ = frame;
        // Fix block header 3 bytes: last=1, type=1 -> bits 0..2 = 0b011 = 3; size=5 << 3 = 40
        let mut frame = frame;
        frame[6] = 0b011 | (5 << 3);
        let out = decompress(&frame).unwrap();
        assert_eq!(out, b"aaaaa");
    }

    #[test]
    #[ignore]
    fn debug_nnue_blocks() {
        let raw_path = std::env::var("PIKAFISH_RAW").unwrap_or_else(|_| {
            r"C:\Users\30938\AppData\Local\Temp\pikafish.raw.nnue".to_string()
        });
        let raw = std::fs::read(&raw_path).expect("raw net");
        let src = std::fs::read("pikafish.nnue").expect("compressed net");
        // parse header
        let mut pos = 4usize;
        let fhd = src[pos];
        pos += 1;
        let fcs_flag = fhd >> 6;
        let single = (fhd >> 5) & 1 != 0;
        let mut window_size = 0u64;
        if !single {
            let wd = src[pos];
            pos += 1;
            let exponent = (wd >> 3) as u32;
            let mantissa = (wd & 7) as u64;
            let base = 1u64 << (10 + exponent);
            window_size = base + (base / 8) * mantissa;
        }
        let dict_flag = fhd & 3;
        let dict_size = match dict_flag { 0 => 0, 1 => 1, 2 => 2, _ => 4 };
        pos += dict_size;
        let fcs_size = match fcs_flag { 0 => if single {1} else {0}, 1 => 2, 2 => 4, _ => 8 };
        println!("fhd={:02x} single={} window={} fcs_size={}", fhd, single, window_size, fcs_size);
        pos += fcs_size;
        let mut out = Vec::new();
        let mut state = BlockState::default();
        let mut block_idx = 0;
        loop {
            let bh = read_le24(&src, pos);
            pos += 3;
            let last = bh & 1 != 0;
            let btype = (bh >> 1) & 3;
            let bsize = (bh >> 3) as usize;
            if btype != 2 {
                println!("block {} type {}", block_idx, btype);
                if btype == 0 { out.extend_from_slice(&src[pos..pos + bsize]); }
                else { out.extend(std::iter::repeat(src[pos]).take(bsize)); }
                pos += if btype == 0 { bsize } else { 1 };
            } else {
                let before = out.len();
                match decode_compressed_block(&src[pos..pos + bsize], &mut state, &mut out) {
                    Ok(()) => {}
                    Err(e) => {
                        println!("block {} (offset {}) failed: {} (before out len {}, bsize {})", block_idx, pos, e, before, bsize);
                        let cmp_ok = raw[..before] == out[..before];
                        println!("prefix matches raw: {}", cmp_ok);
                        panic!("failed");
                    }
                }
                pos += bsize;
                let produced = out.len() - before;
                if raw[..out.len()] != out[..] {
                    println!("block {} mismatch at out len {} (block start {} produced {})", block_idx, out.len(), before, produced);
                    // find first mismatch
                    let m = raw.iter().zip(out.iter()).position(|(a, b)| a != b).unwrap();
                    println!("first mismatch at {}", m);
                    panic!("mismatch");
                }
            }
            block_idx += 1;
            if last { break; }
        }
        println!("all {} blocks ok, out len {}", block_idx, out.len());
    }
}

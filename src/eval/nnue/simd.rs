//! SIMD kernels for NNUE inference with a portable scalar fallback.
//!
//! All `unsafe` code in the NNUE core is confined to this module. The AVX2
//! kernels are selected at runtime when the CPU supports them and must produce
//! bitwise-identical results to the scalar implementations.

use std::sync::OnceLock;

use crate::eval::nnue::legacy::L1;

#[inline]
pub fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Prefetches a single cache line at `ptr`.
#[inline]
pub fn prefetch_line(ptr: *const i8) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(ptr);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// Prefetches all 16 cache lines of a 1 KB weight row.
#[inline]
pub fn prefetch_row(ptr: *const i8) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        unsafe {
            let mut p = ptr;
            for _ in 0..16 {
                _mm_prefetch::<_MM_HINT_T0>(p);
                p = p.add(64);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// `acc[i] += row[i]` for `i in 0..L1`, with `row` interpreted as signed i8 and
/// accumulation wrapping in i16.
#[inline]
pub fn add_i8_row(acc: &mut [i16; L1], row: &[i8]) {
    debug_assert!(row.len() >= L1);
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                add_i8_row_avx2(acc, row);
            }
            return;
        }
    }
    add_i8_row_scalar(acc, row);
}

#[inline]
pub fn add_i8_row_scalar(acc: &mut [i16; L1], row: &[i8]) {
    for i in 0..L1 {
        acc[i] = acc[i].wrapping_add(row[i] as i16);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_i8_row_avx2(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 32 <= L1 {
        let bytes = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        let lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(bytes));
        let hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bytes, 1));
        let acc0 = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
        let acc1 = _mm256_loadu_si256(acc.as_ptr().add(i + 16) as *const __m256i);
        let sum0 = _mm256_add_epi16(acc0, lo16);
        let sum1 = _mm256_add_epi16(acc1, hi16);
        _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, sum0);
        _mm256_storeu_si256(acc.as_mut_ptr().add(i + 16) as *mut __m256i, sum1);
        i += 32;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_add(row[i] as i16);
        i += 1;
    }
}

/// `acc[i] -= row[i]`.
#[inline]
pub fn sub_i8_row(acc: &mut [i16; L1], row: &[i8]) {
    debug_assert!(row.len() >= L1);
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                sub_i8_row_avx2(acc, row);
            }
            return;
        }
    }
    sub_i8_row_scalar(acc, row);
}

#[inline]
pub fn sub_i8_row_scalar(acc: &mut [i16; L1], row: &[i8]) {
    for i in 0..L1 {
        acc[i] = acc[i].wrapping_sub(row[i] as i16);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_i8_row_avx2(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 32 <= L1 {
        let bytes = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        let lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(bytes));
        let hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bytes, 1));
        let acc0 = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
        let acc1 = _mm256_loadu_si256(acc.as_ptr().add(i + 16) as *const __m256i);
        let sum0 = _mm256_sub_epi16(acc0, lo16);
        let sum1 = _mm256_sub_epi16(acc1, hi16);
        _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, sum0);
        _mm256_storeu_si256(acc.as_mut_ptr().add(i + 16) as *mut __m256i, sum1);
        i += 32;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_sub(row[i] as i16);
        i += 1;
    }
}

/// Applies the feature transformer activation for one perspective:
/// `out[offset + j] = clamp(acc[j], 0, 255) * clamp(acc[j + 512], 0, 255) / 512`.
pub fn transform_perspective(acc: &[i16; L1], out: &mut [u8; L1], perspective: usize) {
    let offset = (L1 / 2) * perspective;
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                transform_perspective_avx2(acc, out, offset);
            }
            return;
        }
    }
    transform_perspective_scalar(acc, out, offset);
}

pub fn transform_perspective_scalar(acc: &[i16; L1], out: &mut [u8; L1], offset: usize) {
    for j in 0..L1 / 2 {
        let sum0 = (acc[j] as i32).clamp(0, 255);
        let sum1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        out[offset + j] = ((sum0 * sum1) / 512) as u8;
    }
}

/// Variant of `transform_perspective` that also collects the indices of
/// non-zero outputs into `nnz` (for the sparse first affine layer).
pub fn transform_perspective_nnz(
    acc: &[i16; L1],
    out: &mut [u8; L1],
    perspective: usize,
    nnz: &mut [u16; L1],
    nnz_len: &mut usize,
) {
    let offset = (L1 / 2) * perspective;
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                transform_perspective_nnz_avx2(acc, out, offset, nnz, nnz_len);
            }
            return;
        }
    }
    for j in 0..L1 / 2 {
        let sum0 = (acc[j] as i32).clamp(0, 255);
        let sum1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        let v = ((sum0 * sum1) / 512) as u8;
        out[offset + j] = v;
        if v != 0 && *nnz_len < L1 {
            nnz[*nnz_len] = (offset + j) as u16;
            *nnz_len += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transform_perspective_nnz_avx2(
    acc: &[i16; L1],
    out: &mut [u8; L1],
    offset: usize,
    nnz: &mut [u16; L1],
    nnz_len: &mut usize,
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi16(255);
    let mut j = 0usize;
    let mut n = *nnz_len;
    while j + 32 <= L1 / 2 {
        let a0 = _mm256_loadu_si256(acc.as_ptr().add(j) as *const __m256i);
        let b0 = _mm256_loadu_si256(acc.as_ptr().add(j + L1 / 2) as *const __m256i);
        let a1 = _mm256_loadu_si256(acc.as_ptr().add(j + 16) as *const __m256i);
        let b1 = _mm256_loadu_si256(acc.as_ptr().add(j + 16 + L1 / 2) as *const __m256i);
        let a0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), maxv);
        let b0 = _mm256_min_epi16(_mm256_max_epi16(b0, zero), maxv);
        let a1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), maxv);
        let b1 = _mm256_min_epi16(_mm256_max_epi16(b1, zero), maxv);
        let p0 = _mm256_mullo_epi16(a0, b0);
        let p1 = _mm256_mullo_epi16(a1, b1);
        let q0 = _mm256_srli_epi16(p0, 9);
        let q1 = _mm256_srli_epi16(p1, 9);
        let packed = _mm256_packus_epi16(q0, q1);
        let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256(out.as_mut_ptr().add(offset + j) as *mut __m256i, ordered);
        let eq = _mm256_cmpeq_epi8(ordered, zero);
        let mut nz = !(_mm256_movemask_epi8(eq) as u32);
        while nz != 0 {
            let b = nz.trailing_zeros() as usize;
            if n < L1 {
                nnz[n] = (offset + j + b) as u16;
                n += 1;
            }
            nz &= nz - 1;
        }
        j += 32;
    }
    *nnz_len = n;
    while j < L1 / 2 {
        let sum0 = (acc[j] as i32).clamp(0, 255);
        let sum1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        let v = ((sum0 * sum1) / 512) as u8;
        out[offset + j] = v;
        if v != 0 && *nnz_len < L1 {
            nnz[*nnz_len] = (offset + j) as u16;
            *nnz_len += 1;
        }
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transform_perspective_avx2(acc: &[i16; L1], out: &mut [u8; L1], offset: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi16(255);
    let mut j = 0usize;
    while j + 32 <= L1 / 2 {
        let a0 = _mm256_loadu_si256(acc.as_ptr().add(j) as *const __m256i);
        let b0 = _mm256_loadu_si256(acc.as_ptr().add(j + L1 / 2) as *const __m256i);
        let a1 = _mm256_loadu_si256(acc.as_ptr().add(j + 16) as *const __m256i);
        let b1 = _mm256_loadu_si256(acc.as_ptr().add(j + 16 + L1 / 2) as *const __m256i);
        let a0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), maxv);
        let b0 = _mm256_min_epi16(_mm256_max_epi16(b0, zero), maxv);
        let a1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), maxv);
        let b1 = _mm256_min_epi16(_mm256_max_epi16(b1, zero), maxv);
        // Products fit in u16 (max 255*255 = 65025); use the low 16 bits and shift.
        let p0 = _mm256_mullo_epi16(a0, b0);
        let p1 = _mm256_mullo_epi16(a1, b1);
        let q0 = _mm256_srli_epi16(p0, 9);
        let q1 = _mm256_srli_epi16(p1, 9);
        let packed = _mm256_packus_epi16(q0, q1);
        let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256(out.as_mut_ptr().add(offset + j) as *mut __m256i, ordered);
        j += 32;
    }
    while j < L1 / 2 {
        let sum0 = (acc[j] as i32).clamp(0, 255);
        let sum1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        out[offset + j] = ((sum0 * sum1) / 512) as u8;
        j += 1;
    }
}

/// Returns `sum_i (input[i] as i32) * (row[i] as i32)`.
#[inline]
pub fn dot_u8_i8(input: &[u8], row: &[i8], len: usize) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            return unsafe { dot_u8_i8_avx2(input, row, len) };
        }
    }
    dot_u8_i8_scalar(input, row, len)
}

pub fn dot_u8_i8_scalar(input: &[u8], row: &[i8], len: usize) -> i32 {
    let mut sum = 0i32;
    for i in 0..len {
        sum = sum.wrapping_add((input[i] as i32) * (row[i] as i32));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_avx2(input: &[u8], row: &[i8], len: usize) -> i32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 64 <= len {
        let in0 = _mm256_loadu_si256(input.as_ptr().add(i) as *const __m256i);
        let w0 = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        let m0 = _mm256_madd_epi16(_mm256_maddubs_epi16(in0, w0), ones);
        acc0 = _mm256_add_epi32(acc0, m0);
        let in1 = _mm256_loadu_si256(input.as_ptr().add(i + 32) as *const __m256i);
        let w1 = _mm256_loadu_si256(row.as_ptr().add(i + 32) as *const __m256i);
        let m1 = _mm256_madd_epi16(_mm256_maddubs_epi16(in1, w1), ones);
        acc1 = _mm256_add_epi32(acc1, m1);
        i += 64;
    }
    while i + 32 <= len {
        let in0 = _mm256_loadu_si256(input.as_ptr().add(i) as *const __m256i);
        let w0 = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        let m0 = _mm256_madd_epi16(_mm256_maddubs_epi16(in0, w0), ones);
        acc0 = _mm256_add_epi32(acc0, m0);
        i += 32;
    }
    let total = _mm256_add_epi32(acc0, acc1);
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, total);
    let mut sum: i32 = lanes.iter().sum();
    while i < len {
        sum = sum.wrapping_add((input[i] as i32) * (row[i] as i32));
        i += 1;
    }
    sum
}


/// Accumulates weight rows (1 KB each, i8) from `add_rows` and subtracts
/// `sub_rows` from `input` into `output`, tiled over 32-lane chunks so that
/// each accumulator chunk is loaded/stored once per feature update.
pub fn apply_rows_tiled(
    input: &[i16; L1],
    output: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                apply_rows_tiled_avx2(input, output, add_rows, sub_rows);
            }
            return;
        }
    }
    output.copy_from_slice(input);
    for &row in add_rows {
        for i in 0..L1 {
            let v = unsafe { *row.add(i) } as i16;
            output[i] = output[i].wrapping_add(v);
        }
    }
    for &row in sub_rows {
        for i in 0..L1 {
            let v = unsafe { *row.add(i) } as i16;
            output[i] = output[i].wrapping_sub(v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_rows_tiled_avx2(
    input: &[i16; L1],
    output: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 32 <= L1 {
        // Prefetch the next cache line (2 chunks ahead) of every active row.
        if chunk + 128 < L1 {
            for &row in add_rows {
                prefetch_line(row.add(chunk + 128));
            }
            for &row in sub_rows {
                prefetch_line(row.add(chunk + 128));
            }
        }
        let mut acc0 = _mm256_loadu_si256(input.as_ptr().add(chunk) as *const __m256i);
        let mut acc1 = _mm256_loadu_si256(input.as_ptr().add(chunk + 16) as *const __m256i);
        for &row in add_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));
            acc0 = _mm256_add_epi16(acc0, lo);
            acc1 = _mm256_add_epi16(acc1, hi);
        }
        for &row in sub_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));
            acc0 = _mm256_sub_epi16(acc0, lo);
            acc1 = _mm256_sub_epi16(acc1, hi);
        }
        _mm256_storeu_si256(output.as_mut_ptr().add(chunk) as *mut __m256i, acc0);
        _mm256_storeu_si256(output.as_mut_ptr().add(chunk + 16) as *mut __m256i, acc1);
        chunk += 32;
    }
    while chunk < L1 {
        let mut v = input[chunk];
        for &row in add_rows {
            v = v.wrapping_add(*row.add(chunk) as i16);
        }
        for &row in sub_rows {
            v = v.wrapping_sub(*row.add(chunk) as i16);
        }
        output[chunk] = v;
        chunk += 1;
    }
}

/// Same tiled accumulation for the 16-bucket PSQT rows (i32).
pub fn apply_psqt_tiled(
    input: &[i32; 16],
    output: &mut [i32; 16],
    add_rows: &[*const i32],
    sub_rows: &[*const i32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() && !add_rows.is_empty() || !sub_rows.is_empty() {
            unsafe {
                apply_psqt_tiled_avx2(input, output, add_rows, sub_rows);
            }
            return;
        }
    }
    output.copy_from_slice(input);
    for &row in add_rows {
        for i in 0..16 {
            output[i] = output[i].wrapping_add(unsafe { *row.add(i) });
        }
    }
    for &row in sub_rows {
        for i in 0..16 {
            output[i] = output[i].wrapping_sub(unsafe { *row.add(i) });
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_psqt_tiled_avx2(
    input: &[i32; 16],
    output: &mut [i32; 16],
    add_rows: &[*const i32],
    sub_rows: &[*const i32],
) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_loadu_si256(input.as_ptr() as *const __m256i);
    let mut acc1 = _mm256_loadu_si256(input.as_ptr().add(8) as *const __m256i);
    for &row in add_rows {
        acc0 = _mm256_add_epi32(acc0, _mm256_loadu_si256(row as *const __m256i));
        acc1 = _mm256_add_epi32(acc1, _mm256_loadu_si256(row.add(8) as *const __m256i));
    }
    for &row in sub_rows {
        acc0 = _mm256_sub_epi32(acc0, _mm256_loadu_si256(row as *const __m256i));
        acc1 = _mm256_sub_epi32(acc1, _mm256_loadu_si256(row.add(8) as *const __m256i));
    }
    _mm256_storeu_si256(output.as_mut_ptr() as *mut __m256i, acc0);
    _mm256_storeu_si256(output.as_mut_ptr().add(8) as *mut __m256i, acc1);
}


/// Adds weight rows (1 KB each) into `acc` in place, tiled over 32-lane chunks.
pub fn add_rows_inplace(acc: &mut [i16; L1], rows: &[*const i8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                add_rows_inplace_avx2(acc, rows);
            }
            return;
        }
    }
    for &row in rows {
        for i in 0..L1 {
            let v = unsafe { *row.add(i) } as i16;
            acc[i] = acc[i].wrapping_add(v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_rows_inplace_avx2(acc: &mut [i16; L1], rows: &[*const i8]) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 32 <= L1 {
        if chunk + 128 < L1 {
            for &row in rows {
                prefetch_line(row.add(chunk + 128));
            }
        }
        let mut acc0 = _mm256_loadu_si256(acc.as_ptr().add(chunk) as *const __m256i);
        let mut acc1 = _mm256_loadu_si256(acc.as_ptr().add(chunk + 16) as *const __m256i);
        for &row in rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));
            acc0 = _mm256_add_epi16(acc0, lo);
            acc1 = _mm256_add_epi16(acc1, hi);
        }
        _mm256_storeu_si256(acc.as_mut_ptr().add(chunk) as *mut __m256i, acc0);
        _mm256_storeu_si256(acc.as_mut_ptr().add(chunk + 16) as *mut __m256i, acc1);
        chunk += 32;
    }
    while chunk < L1 {
        let mut v = acc[chunk];
        for &row in rows {
            v = v.wrapping_add(*row.add(chunk) as i16);
        }
        acc[chunk] = v;
        chunk += 1;
    }
}

/// Adds PSQT rows (16 x i32 each) into `psqt` in place.
pub fn add_psqt_inplace(psqt: &mut [i32; 16], rows: &[*const i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                add_psqt_inplace_avx2(psqt, rows);
            }
            return;
        }
    }
    for &row in rows {
        for i in 0..16 {
            psqt[i] = psqt[i].wrapping_add(unsafe { *row.add(i) });
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_psqt_inplace_avx2(psqt: &mut [i32; 16], rows: &[*const i32]) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_loadu_si256(psqt.as_ptr() as *const __m256i);
    let mut acc1 = _mm256_loadu_si256(psqt.as_ptr().add(8) as *const __m256i);
    for &row in rows {
        acc0 = _mm256_add_epi32(acc0, _mm256_loadu_si256(row as *const __m256i));
        acc1 = _mm256_add_epi32(acc1, _mm256_loadu_si256(row.add(8) as *const __m256i));
    }
    _mm256_storeu_si256(psqt.as_mut_ptr() as *mut __m256i, acc0);
    _mm256_storeu_si256(psqt.as_mut_ptr().add(8) as *mut __m256i, acc1);
}


/// Applies add/sub rows in place to `acc` (tiled over 32-lane chunks).
pub fn apply_rows_delta_inplace(
    acc: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                apply_rows_delta_inplace_avx2(acc, add_rows, sub_rows);
            }
            return;
        }
    }
    for &row in add_rows {
        for i in 0..L1 {
            acc[i] = acc[i].wrapping_add(unsafe { *row.add(i) } as i16);
        }
    }
    for &row in sub_rows {
        for i in 0..L1 {
            acc[i] = acc[i].wrapping_sub(unsafe { *row.add(i) } as i16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_rows_delta_inplace_avx2(
    acc: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 32 <= L1 {
        if chunk + 128 < L1 {
            for &row in add_rows {
                prefetch_line(row.add(chunk + 128));
            }
            for &row in sub_rows {
                prefetch_line(row.add(chunk + 128));
            }
        }
        let mut acc0 = _mm256_loadu_si256(acc.as_ptr().add(chunk) as *const __m256i);
        let mut acc1 = _mm256_loadu_si256(acc.as_ptr().add(chunk + 16) as *const __m256i);
        for &row in add_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));
            acc0 = _mm256_add_epi16(acc0, lo);
            acc1 = _mm256_add_epi16(acc1, hi);
        }
        for &row in sub_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));
            acc0 = _mm256_sub_epi16(acc0, lo);
            acc1 = _mm256_sub_epi16(acc1, hi);
        }
        _mm256_storeu_si256(acc.as_mut_ptr().add(chunk) as *mut __m256i, acc0);
        _mm256_storeu_si256(acc.as_mut_ptr().add(chunk + 16) as *mut __m256i, acc1);
        chunk += 32;
    }
    while chunk < L1 {
        let mut v = acc[chunk];
        for &row in add_rows {
            v = v.wrapping_add(*row.add(chunk) as i16);
        }
        for &row in sub_rows {
            v = v.wrapping_sub(*row.add(chunk) as i16);
        }
        acc[chunk] = v;
        chunk += 1;
    }
}

/// `dst += src` for accumulator and PSQT arrays.
pub fn add_acc_into(dst: &mut [i16; L1], src: &[i16; L1]) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                use std::arch::x86_64::*;
                let mut i = 0usize;
                while i + 16 <= L1 {
                    let a = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
                    let b = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
                    _mm256_storeu_si256(
                        dst.as_mut_ptr().add(i) as *mut __m256i,
                        _mm256_add_epi16(a, b),
                    );
                    i += 16;
                }
                while i < L1 {
                    dst[i] = dst[i].wrapping_add(src[i]);
                    i += 1;
                }
            }
            return;
        }
    }
    for i in 0..L1 {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

pub fn add_psqt_into(dst: &mut [i32; 16], src: &[i32; 16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            unsafe {
                use std::arch::x86_64::*;
                let a0 = _mm256_loadu_si256(dst.as_ptr() as *const __m256i);
                let a1 = _mm256_loadu_si256(dst.as_ptr().add(8) as *const __m256i);
                let b0 = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
                let b1 = _mm256_loadu_si256(src.as_ptr().add(8) as *const __m256i);
                _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(a0, b0));
                _mm256_storeu_si256(
                    dst.as_mut_ptr().add(8) as *mut __m256i,
                    _mm256_add_epi32(a1, b1),
                );
            }
            return;
        }
    }
    for i in 0..16 {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    #[test]
    fn add_row_matches_scalar() {
        let mut seed = 12345u64;
        let row: Vec<i8> = (0..L1).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let base: Vec<i16> = (0..L1).map(|_| (lcg(&mut seed) % 2000) as i16 - 1000).collect();
        let mut a = [0i16; L1];
        let mut b = [0i16; L1];
        a.copy_from_slice(&base);
        b.copy_from_slice(&base);
        add_i8_row(&mut a, &row);
        add_i8_row_scalar(&mut b, &row);
        assert_eq!(a, b);
    }

    #[test]
    fn sub_row_matches_scalar() {
        let mut seed = 777u64;
        let row: Vec<i8> = (0..L1).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let base: Vec<i16> = (0..L1).map(|_| (lcg(&mut seed) % 2000) as i16 - 1000).collect();
        let mut a = [0i16; L1];
        let mut b = [0i16; L1];
        a.copy_from_slice(&base);
        b.copy_from_slice(&base);
        sub_i8_row(&mut a, &row);
        sub_i8_row_scalar(&mut b, &row);
        assert_eq!(a, b);
    }

    #[test]
    fn transform_matches_scalar() {
        let mut seed = 999u64;
        let acc: [i16; L1] = std::array::from_fn(|_| ((lcg(&mut seed) % 700) as i16) - 200);
        for perspective in 0..2 {
            let mut a = [0u8; L1];
            let mut b = [0u8; L1];
            transform_perspective(&acc, &mut a, perspective);
            transform_perspective_scalar(&acc, &mut b, perspective * (L1 / 2));
            assert_eq!(a, b);
        }
    }

    #[test]
    fn dot_matches_scalar() {
        let mut seed = 4242u64;
        let input: Vec<u8> = (0..L1).map(|_| (lcg(&mut seed) % 128) as u8).collect();
        let row: Vec<i8> = (0..L1).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        for len in [64usize, 128, 1024] {
            assert_eq!(
                dot_u8_i8(&input, &row, len),
                dot_u8_i8_scalar(&input, &row, len)
            );
        }
    }
}

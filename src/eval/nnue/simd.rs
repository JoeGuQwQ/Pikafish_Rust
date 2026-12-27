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

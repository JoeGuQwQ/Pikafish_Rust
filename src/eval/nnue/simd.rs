//! SIMD kernels for NNUE inference with a portable scalar fallback.
//!
//! All `unsafe` code in the NNUE core is confined to this module. The AVX2
//! kernels are selected at runtime when the CPU supports them and must produce
//! bitwise-identical results to the scalar implementations.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::eval::nnue::k6h4::L1;

/// Selected SIMD backend. Tiers mirror the official universal build targets.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Scalar = 0,
    Sse41Popcnt = 1,
    Avx2 = 2,
    Bmi2 = 3,
    AvxVnni = 4,
    Avx512 = 5,
    Vnni512 = 6,
    Avx512Icl = 7,
    ArmV8 = 8,
    ArmV8DotProd = 9,
}

const BACKEND_AUTO: u8 = 255;
static BACKEND: AtomicU8 = AtomicU8::new(BACKEND_AUTO);
static AUTO_BACKEND: OnceLock<Backend> = OnceLock::new();

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Scalar => {
                if cfg!(target_arch = "x86_64") {
                    "x86-64"
                } else {
                    "generic-64"
                }
            }
            Backend::Sse41Popcnt => "x86-64-sse41-popcnt",
            Backend::Avx2 => "x86-64-avx2",
            Backend::Bmi2 => "x86-64-bmi2",
            Backend::AvxVnni => "x86-64-avxvnni",
            Backend::Avx512 => "x86-64-avx512",
            Backend::Vnni512 => "x86-64-vnni512",
            Backend::Avx512Icl => "x86-64-avx512icl",
            Backend::ArmV8 => "armv8",
            Backend::ArmV8DotProd => "armv8-dotprod",
        }
    }
}

#[inline]
fn decode_backend(v: u8) -> Backend {
    match v {
        1 => Backend::Sse41Popcnt,
        2 => Backend::Avx2,
        3 => Backend::Bmi2,
        4 => Backend::AvxVnni,
        5 => Backend::Avx512,
        6 => Backend::Vnni512,
        7 => Backend::Avx512Icl,
        8 => Backend::ArmV8,
        9 => Backend::ArmV8DotProd,
        _ => Backend::Scalar,
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn dot_i8x16_s32(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let alo = vmovl_s8(vget_low_s8(a));
    let blo = vmovl_s8(vget_low_s8(b));
    let ahi = vmovl_s8(vget_high_s8(a));
    let bhi = vmovl_s8(vget_high_s8(b));
    let plo = vmulq_s16(alo, blo);
    let phi = vmulq_s16(ahi, bhi);
    let sums = vpaddq_s32(vpaddlq_s16(plo), vpaddlq_s16(phi));
    vaddq_s32(acc, sums)
}

/// AMD Excavator (family 15h) and Zen/Zen+/Zen2 (family 17h) implement
/// pdep/pext via microcode; the reference universal build avoids BMI2 there.
#[cfg(target_arch = "x86_64")]
fn has_slow_bmi2() -> bool {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    let (leaf0, leaf1) = unsafe {
        let _ = __cpuid_count(0, 0);
        (__cpuid(0), __cpuid(1))
    };
    let amd = leaf0.ebx == 0x6874_7541
        && leaf0.edx == 0x6974_6E65
        && leaf0.ecx == 0x444D_4163;
    if !amd {
        return false;
    }
    let base = (leaf1.eax >> 8) & 0xf;
    let ext = (leaf1.eax >> 20) & 0xff;
    let family = if base == 0xf { base + ext } else { base };
    family == 0x15 || family == 0x17
}

/// Returns the hardware-supported backends in ascending capability order,
/// following the official universal dispatch tiers:
/// sse41-popcnt -> bmi2 (or avx2) -> avxvnni / avx512 -> vnni512 -> avx512icl.
pub fn supported_backends() -> Vec<Backend> {
    let mut out = vec![Backend::Scalar];
    #[cfg(target_arch = "x86_64")]
    {
        let sse41 = std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("popcnt");
        if sse41 {
            out.push(Backend::Sse41Popcnt);
            if std::is_x86_feature_detected!("avx2") {
                let bmi2 = std::is_x86_feature_detected!("bmi2") && !has_slow_bmi2();
                if bmi2 {
                    out.push(Backend::Bmi2);
                } else {
                    out.push(Backend::Avx2);
                }
                let avx512 = std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512vl")
                    && std::is_x86_feature_detected!("avx512bw");
                if avx512 {
                    if std::is_x86_feature_detected!("avx512vnni") {
                        let icl = std::is_x86_feature_detected!("avx512ifma")
                            && std::is_x86_feature_detected!("avx512vbmi")
                            && std::is_x86_feature_detected!("avx512vbmi2")
                            && std::is_x86_feature_detected!("avx512vpopcntdq")
                            && std::is_x86_feature_detected!("avx512bitalg")
                            && std::is_x86_feature_detected!("vpclmulqdq")
                            && std::is_x86_feature_detected!("gfni")
                            && std::is_x86_feature_detected!("vaes");
                        if icl {
                            out.push(Backend::Avx512Icl);
                        } else {
                            out.push(Backend::Vnni512);
                        }
                    } else {
                        out.push(Backend::Avx512);
                    }
                } else if std::is_x86_feature_detected!("avxvnni") {
                    out.push(Backend::AvxVnni);
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        out.push(Backend::ArmV8);
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            out.push(Backend::ArmV8DotProd);
        }
    }
    out
}

/// Forces the active backend (used during startup benchmarking and tests).
pub fn set_backend(b: Backend) {
    BACKEND.store(b as u8, Ordering::Relaxed);
}

/// The currently active backend. Resolves to the fastest supported backend
/// when no benchmark has run yet.
#[inline]
pub fn backend() -> Backend {
    let v = BACKEND.load(Ordering::Relaxed);
    if v != BACKEND_AUTO {
        return decode_backend(v);
    }
    *AUTO_BACKEND.get_or_init(|| {
        let b = supported_backends().into_iter().last().unwrap_or(Backend::Scalar);
        BACKEND.store(b as u8, Ordering::Relaxed);
        b
    })
}

#[inline]
pub fn selected_backend_name() -> &'static str {
    backend().name()
}

#[inline]
pub fn avxvnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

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

#[inline]
pub fn avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn avx512vnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx512_available() && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn sse41_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("popcnt")
        })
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { add_i8_row_avx512(acc, row) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { add_i8_row_avx2(acc, row) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { add_i8_row_sse(acc, row) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { add_i8_row_neon(acc, row) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { sub_i8_row_avx512(acc, row) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { sub_i8_row_avx2(acc, row) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { sub_i8_row_sse(acc, row) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { sub_i8_row_neon(acc, row) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { transform_perspective_avx512(acc, out, offset) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { transform_perspective_avx2(acc, out, offset) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { transform_perspective_sse(acc, out, offset) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { transform_perspective_neon(acc, out, offset) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { transform_perspective_nnz_avx512(acc, out, offset, nnz, nnz_len) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { transform_perspective_nnz_avx2(acc, out, offset, nnz, nnz_len) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { transform_perspective_nnz_sse(acc, out, offset, nnz, nnz_len) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { transform_perspective_nnz_neon(acc, out, offset, nnz, nnz_len) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Vnni512 | Backend::Avx512Icl => return unsafe { dot_u8_i8_avx512_vnni(input, row, len) },
            Backend::Avx512 => return unsafe { dot_u8_i8_avx512(input, row, len) },
            Backend::AvxVnni => return unsafe { dot_u8_i8_vnni(input, row, len) },
            Backend::Avx2 | Backend::Bmi2 => return unsafe { dot_u8_i8_avx2(input, row, len) },
            Backend::Sse41Popcnt => return unsafe { dot_u8_i8_sse(input, row, len) },
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => return unsafe { dot_u8_i8_neon(input, row, len) },
            _ => {}
        }
    }
    dot_u8_i8_scalar(input, row, len)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dot_u8_i8_vnni(input: &[u8], row: &[i8], len: usize) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= len {
        let x = _mm256_loadu_si256(input.as_ptr().add(i) as *const __m256i);
        let w = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        acc = _mm256_dpbusd_avx_epi32(acc, x, w);
        i += 32;
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum: i32 = lanes.iter().sum();
    while i < len {
        sum = sum.wrapping_add((input[i] as i32) * (row[i] as i32));
        i += 1;
    }
    sum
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { apply_rows_tiled_avx512(input, output, add_rows, sub_rows) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { apply_rows_tiled_avx2(input, output, add_rows, sub_rows) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { apply_rows_tiled_sse(input, output, add_rows, sub_rows) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { apply_rows_tiled_neon(input, output, add_rows, sub_rows) };
                return;
            }
            _ => {}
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
    match (add_rows.len(), sub_rows.len()) {
        (1, 1) => return delta_fixed::<1, 1>(input, output, add_rows, sub_rows),
        (1, 2) => return delta_fixed::<1, 2>(input, output, add_rows, sub_rows),
        (2, 1) => return delta_fixed::<2, 1>(input, output, add_rows, sub_rows),
        (2, 2) => return delta_fixed::<2, 2>(input, output, add_rows, sub_rows),
        (2, 3) => return delta_fixed::<2, 3>(input, output, add_rows, sub_rows),
        (3, 2) => return delta_fixed::<3, 2>(input, output, add_rows, sub_rows),
        (3, 3) => return delta_fixed::<3, 3>(input, output, add_rows, sub_rows),
        (4, 4) => return delta_fixed::<4, 4>(input, output, add_rows, sub_rows),
        _ => {}
    }
    use std::arch::x86_64::*;
    // Pair rows of the same sign, so all backends can use the network's
    // original signed bytes. maddubs(1, weights) sums two i8s in [-256,254],
    // never saturating. Keep the unpack order until the end of the tile.
    const TILE: usize = 128;
    const _: () = assert!(L1 % TILE == 0);
    let ones = _mm256_set1_epi8(1);
    for chunk in (0..L1).step_by(TILE) {
        let mut acc = [_mm256_setzero_si256(); TILE / 16];
        macro_rules! apply {
            ($rows:ident, $op:ident) => {{
                let mut pairs = $rows.chunks_exact(2);
                for pair in &mut pairs {
                    if chunk + TILE < L1 {
                        for &row in pair {
                            _mm_prefetch::<_MM_HINT_T0>(row.add(chunk + TILE).cast());
                            _mm_prefetch::<_MM_HINT_T0>(row.add(chunk + TILE + 64).cast());
                        }
                    }
                    for i in 0..TILE / 32 {
                        let x = _mm256_loadu_si256(pair[0].add(chunk + 32 * i).cast());
                        let y = _mm256_loadu_si256(pair[1].add(chunk + 32 * i).cast());
                        let lo = _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(x, y));
                        let hi = _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(x, y));
                        acc[2 * i] = $op(acc[2 * i], lo);
                        acc[2 * i + 1] = $op(acc[2 * i + 1], hi);
                    }
                }
                if let Some(&row) = pairs.remainder().first() {
                    for i in 0..TILE / 32 {
                        let w = _mm256_loadu_si256(row.add(chunk + 32 * i).cast());
                        let sign = _mm256_cmpgt_epi8(_mm256_setzero_si256(), w);
                        acc[2 * i] = $op(acc[2 * i], _mm256_unpacklo_epi8(w, sign));
                        acc[2 * i + 1] = $op(acc[2 * i + 1], _mm256_unpackhi_epi8(w, sign));
                    }
                }
            }};
        }
        apply!(add_rows, _mm256_add_epi16);
        apply!(sub_rows, _mm256_sub_epi16);
        for i in 0..TILE / 32 {
            let lo = _mm256_permute2x128_si256(acc[2 * i], acc[2 * i + 1], 0x20);
            let hi = _mm256_permute2x128_si256(acc[2 * i], acc[2 * i + 1], 0x31);
            let j = chunk + 32 * i;
            let a = _mm256_loadu_si256(input.as_ptr().add(j).cast());
            let b = _mm256_loadu_si256(input.as_ptr().add(j + 16).cast());
            _mm256_storeu_si256(output.as_mut_ptr().add(j).cast(), _mm256_add_epi16(a, lo));
            _mm256_storeu_si256(output.as_mut_ptr().add(j + 16).cast(), _mm256_add_epi16(b, hi));
        }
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { apply_psqt_tiled_avx512(input, output, add_rows, sub_rows) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { apply_psqt_tiled_avx2(input, output, add_rows, sub_rows) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { apply_psqt_tiled_sse(input, output, add_rows, sub_rows) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { apply_psqt_tiled_neon(input, output, add_rows, sub_rows) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { add_rows_inplace_avx512(acc, rows) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { add_rows_inplace_avx2(acc, rows) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { add_rows_inplace_sse(acc, rows) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { add_rows_inplace_neon(acc, rows) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { add_psqt_inplace_avx512(psqt, rows) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { add_psqt_inplace_avx2(psqt, rows) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { add_psqt_inplace_sse(psqt, rows) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { add_psqt_inplace_neon(psqt, rows) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { apply_rows_delta_inplace_avx512(acc, add_rows, sub_rows) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { apply_rows_delta_inplace_avx2(acc, add_rows, sub_rows) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { apply_rows_delta_inplace_sse(acc, add_rows, sub_rows) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { apply_rows_delta_inplace_neon(acc, add_rows, sub_rows) };
                return;
            }
            _ => {}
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
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { add_acc_into_avx512(dst, src) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { add_acc_into_avx2(dst, src) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { add_acc_into_sse(dst, src) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { add_acc_into_neon(dst, src) };
                return;
            }
            _ => {}
        }
    }
    for i in 0..L1 {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

pub fn add_psqt_into(dst: &mut [i32; 16], src: &[i32; 16]) {
    #[cfg(target_arch = "x86_64")]
    {
        match backend() {
            Backend::Avx512 | Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { add_psqt_into_avx512(dst, src) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 | Backend::AvxVnni => {
                unsafe { add_psqt_into_avx2(dst, src) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { add_psqt_into_sse(dst, src) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 | Backend::ArmV8DotProd => {
                unsafe { add_psqt_into_neon(dst, src) };
                return;
            }
            _ => {}
        }
    }
    for i in 0..16 {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}


/// Sparse fc0 accumulation using Stockfish-style 4-input chunks and weights laid
/// out as `[chunk][output][4 inputs]`. `chunks` are chunk indices (input/4).
pub fn fc0_chunks_avx2(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match backend() {
            Backend::Vnni512 | Backend::Avx512Icl => {
                unsafe { fc0_chunks_avx512_vnni(fc0_c, transformed, chunks, out) };
                return;
            }
            Backend::Avx512 => {
                unsafe { fc0_chunks_avx512_impl(fc0_c, transformed, chunks, out) };
                return;
            }
            Backend::AvxVnni => {
                unsafe { fc0_chunks_vnni(fc0_c, transformed, chunks, out) };
                return;
            }
            Backend::Avx2 | Backend::Bmi2 => {
                unsafe { fc0_chunks_avx2_impl(fc0_c, transformed, chunks, out) };
                return;
            }
            Backend::Sse41Popcnt => {
                unsafe { fc0_chunks_sse(fc0_c, transformed, chunks, out) };
                return;
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 => {
                unsafe { fc0_chunks_neon(fc0_c, transformed, chunks, out) };
                return;
            }
            Backend::ArmV8DotProd => {
                unsafe { fc0_chunks_neon_dot(fc0_c, transformed, chunks, out) };
                return;
            }
            _ => {}
        }
    }
    for &c in chunks {
        let c = c as usize;
        let base = c * 128;
        let t = &transformed[c * 4..c * 4 + 4];
        for j in 0..32 {
            let w = &fc0_c[base + j * 4..base + j * 4 + 4];
            out[j] = out[j].wrapping_add(
                (t[0] as i32) * (w[0] as i32)
                    + (t[1] as i32) * (w[1] as i32)
                    + (t[2] as i32) * (w[2] as i32)
                    + (t[3] as i32) * (w[3] as i32),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn fc0_chunks_vnni(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let wp = fc0_c.as_ptr();
    for &c in chunks {
        let ci = c as usize;
        let x = u32::from_le_bytes([
            transformed[ci * 4],
            transformed[ci * 4 + 1],
            transformed[ci * 4 + 2],
            transformed[ci * 4 + 3],
        ]) as i32;
        let xv = _mm256_set1_epi32(x);
        let w = wp.add(ci * 128);
        a0 = _mm256_dpbusd_avx_epi32(a0, xv, _mm256_loadu_si256(w as *const __m256i));
        a1 = _mm256_dpbusd_avx_epi32(a1, xv, _mm256_loadu_si256(w.add(32) as *const __m256i));
        a2 = _mm256_dpbusd_avx_epi32(a2, xv, _mm256_loadu_si256(w.add(64) as *const __m256i));
        a3 = _mm256_dpbusd_avx_epi32(a3, xv, _mm256_loadu_si256(w.add(96) as *const __m256i));
    }
    let mut buf = [0i32; 32];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, a0);
    _mm256_storeu_si256(buf.as_mut_ptr().add(8) as *mut __m256i, a1);
    _mm256_storeu_si256(buf.as_mut_ptr().add(16) as *mut __m256i, a2);
    _mm256_storeu_si256(buf.as_mut_ptr().add(24) as *mut __m256i, a3);
    for j in 0..32 {
        out[j] = out[j].wrapping_add(buf[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fc0_chunks_avx2_impl(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let wp = fc0_c.as_ptr();
    for &c in chunks {
        let ci = c as usize;
        let x = u32::from_le_bytes([
            transformed[ci * 4],
            transformed[ci * 4 + 1],
            transformed[ci * 4 + 2],
            transformed[ci * 4 + 3],
        ]) as i32;
        let xv = _mm256_set1_epi32(x);
        let w = wp.add(ci * 128);
        let w0 = _mm256_loadu_si256(w as *const __m256i);
        let w1 = _mm256_loadu_si256(w.add(32) as *const __m256i);
        let w2 = _mm256_loadu_si256(w.add(64) as *const __m256i);
        let w3 = _mm256_loadu_si256(w.add(96) as *const __m256i);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w0), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w1), ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w2), ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w3), ones));
    }
    let mut buf = [0i32; 32];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, a0);
    _mm256_storeu_si256(buf.as_mut_ptr().add(8) as *mut __m256i, a1);
    _mm256_storeu_si256(buf.as_mut_ptr().add(16) as *mut __m256i, a2);
    _mm256_storeu_si256(buf.as_mut_ptr().add(24) as *mut __m256i, a3);
    for j in 0..32 {
        out[j] = out[j].wrapping_add(buf[j]);
    }
}


/// Safe dispatcher for the post-fc0 propagation.
#[inline]
pub fn propagate_fc1_fc2(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        match backend() {
            Backend::Vnni512 | Backend::Avx512Icl => {
                return unsafe {
                    propagate_fc1_fc2_avx512_vnni(
                        fc0_out,
                        fc1_weights,
                        fc1_bias,
                        fc2_weights,
                        fc2_bias,
                    )
                }
            }
            Backend::Avx512 => {
                return unsafe {
                    propagate_fc1_fc2_avx512(
                        fc0_out,
                        fc1_weights,
                        fc1_bias,
                        fc2_weights,
                        fc2_bias,
                    )
                }
            }
            Backend::AvxVnni => {
                return unsafe {
                    propagate_fc1_fc2_vnni(
                        fc0_out,
                        fc1_weights,
                        fc1_bias,
                        fc2_weights,
                        fc2_bias,
                    )
                }
            }
            Backend::Avx2 | Backend::Bmi2 => {
                return unsafe {
                    propagate_fc1_fc2_avx2(
                        fc0_out,
                        fc1_weights,
                        fc1_bias,
                        fc2_weights,
                        fc2_bias,
                    )
                }
            }
            Backend::Sse41Popcnt => {
                return unsafe {
                    propagate_fc1_fc2_sse(
                        fc0_out,
                        fc1_weights,
                        fc1_bias,
                        fc2_weights,
                        fc2_bias,
                    )
                }
            }
            Backend::Scalar => {}
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match backend() {
            Backend::ArmV8 => {
                return unsafe {
                    propagate_fc1_fc2_neon(
                        fc0_out,
                        fc1_weights,
                        fc1_bias,
                        fc2_weights,
                        fc2_bias,
                    )
                }
            }
            Backend::ArmV8DotProd => {
                return unsafe {
                    propagate_fc1_fc2_neon_dot(
                        fc0_out,
                        fc1_weights,
                        fc1_bias,
                        fc2_weights,
                        fc2_bias,
                    )
                }
            }
            _ => {}
        }
    }
    propagate_fc1_fc2_scalar(fc0_out, fc1_weights, fc1_bias, fc2_weights, fc2_bias)
}

/// Runs the post-fc0 part of the legacy architecture: pair activations for
/// fc0 -> fc1 (64->32) -> pair activations -> fc2 (128->1), returning the raw
/// `fwd_out` (before the 600*OutputScale scaling). Weights are output-major.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn propagate_fc1_fc2_vnni(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    // Pair activations of fc0: concat[0..32] = sqr, concat[32..64] = clip.
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    // fc1: 32 rows x 64 inputs (2 VNNI vectors per row).
    let mut fc1_out = [0i32; 32];
    let inp0 = _mm256_loadu_si256(concat.as_ptr() as *const __m256i);
    let inp1 = _mm256_loadu_si256(concat.as_ptr().add(32) as *const __m256i);
    for j in 0..32 {
        let w = fc1_weights.as_ptr().add(j * 64);
        let w0 = _mm256_loadu_si256(w as *const __m256i);
        let w1 = _mm256_loadu_si256(w.add(32) as *const __m256i);
        let mut acc = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), inp0, w0);
        acc = _mm256_dpbusd_avx_epi32(acc, inp1, w1);
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        fc1_out[j] = fc1_bias[j].wrapping_add(lanes.iter().sum::<i32>());
    }
    // Pair activations of fc1 into concat[64..128].
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    // fc2: 1 row x 128 inputs (4 VNNI vectors).
    let mut acc = _mm256_setzero_si256();
    for k in 0..4 {
        let x = _mm256_loadu_si256(concat.as_ptr().add(k * 32) as *const __m256i);
        let w = _mm256_loadu_si256(fc2_weights.as_ptr().add(k * 32) as *const __m256i);
        acc = _mm256_dpbusd_avx_epi32(acc, x, w);
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let fc2_out = fc2_bias.wrapping_add(lanes.iter().sum::<i32>());
    let skip_0 = fc0_out[30] - fc0_out[31];
    fc2_out + skip_0
}

// Convert 32 preactivations into squared and clipped bytes. Saturating to
// i16 first is exact: beyond that range the squared output is already 127.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn activation_pair<const SHIFT: i32, const SQUARE: i32>(
    x: [std::arch::x86_64::__m256i; 4],
) -> [std::arch::x86_64::__m256i; 2] {
    use std::arch::x86_64::*;
    let a = _mm256_packs_epi32(x[0], x[1]);
    let b = _mm256_packs_epi32(x[2], x[3]);
    let squared = _mm256_packs_epi16(
        _mm256_srli_epi16::<SQUARE>(_mm256_mulhi_epi16(a, a)),
        _mm256_srli_epi16::<SQUARE>(_mm256_mulhi_epi16(b, b)),
    );
    let clipped = _mm256_max_epi8(
        _mm256_setzero_si256(),
        _mm256_packs_epi16(_mm256_srai_epi16::<SHIFT>(a), _mm256_srai_epi16::<SHIFT>(b)),
    );
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    [
        _mm256_permutevar8x32_epi32(squared, order),
        _mm256_permutevar8x32_epi32(clipped, order),
    ]
}

/// AVX-VNNI dense layers, with four input bytes broadcast across 32 outputs.
/// Each lane is an independent output, so only the final layer needs a sum.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn propagate_packed_vnni(
    fc0: &[i32; 32],
    weights: &[i8],
    biases: &[i32; 32],
    final_weights: &[i8],
    final_bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    assert_eq!(weights.len(), 16 * 128);
    assert_eq!(final_weights.len(), 128);
    let load = |p: &[i32; 32]| -> [__m256i; 4] {
        std::array::from_fn(|i| _mm256_loadu_si256(p.as_ptr().add(8 * i).cast()))
    };
    let first = activation_pair::<7, 5>(load(fc0));
    let mut sums = load(biases);
    let input = first.as_ptr().cast::<i32>();
    for group in 0..16 {
        let x = _mm256_set1_epi32(input.add(group).read_unaligned());
        let row = weights.as_ptr().add(group * 128);
        for (j, v) in sums.iter_mut().enumerate() {
            let w = _mm256_loadu_si256(row.add(j * 32).cast());
            *v = _mm256_dpbusd_avx_epi32(*v, x, w);
        }
    }
    let second = activation_pair::<6, 3>(sums);
    let mut total = _mm256_setzero_si256();
    for (i, x) in first.into_iter().chain(second).enumerate() {
        let w = _mm256_loadu_si256(final_weights.as_ptr().add(i * 32).cast());
        total = _mm256_dpbusd_avx_epi32(total, x, w);
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), total);
    final_bias.wrapping_add(lanes.iter().sum::<i32>()) + (fc0[30] - fc0[31])
}

/// Scalar fallback for `propagate_fc1_fc2_vnni`.
pub fn propagate_fc1_fc2_scalar(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    let mut fc1_out = [0i32; 32];
    for j in 0..32 {
        let row = &fc1_weights[j * 64..(j + 1) * 64];
        let mut sum = fc1_bias[j];
        for i in 0..64 {
            sum = sum.wrapping_add((concat[i] as i32) * (row[i] as i32));
        }
        fc1_out[j] = sum;
    }
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    let mut sum = fc2_bias;
    for i in 0..128 {
        sum = sum.wrapping_add((concat[i] as i32) * (fc2_weights[i] as i32));
    }
    sum + (fc0_out[30] - fc0_out[31])
}


// =========================================================================
// AVX-512 kernels (AVX-512BW and AVX-512 VNNI variants)
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn add_i8_row_avx512(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 32 <= L1 {
        let bytes = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        let w = _mm512_cvtepi8_epi16(bytes);
        let a = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
        _mm512_storeu_si512(acc.as_mut_ptr().add(i) as *mut __m512i, _mm512_add_epi16(a, w));
        i += 32;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_add(row[i] as i16);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn sub_i8_row_avx512(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 32 <= L1 {
        let bytes = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        let w = _mm512_cvtepi8_epi16(bytes);
        let a = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
        _mm512_storeu_si512(acc.as_mut_ptr().add(i) as *mut __m512i, _mm512_sub_epi16(a, w));
        i += 32;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_sub(row[i] as i16);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn transform_perspective_avx512(acc: &[i16; L1], out: &mut [u8; L1], offset: usize) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let maxv = _mm512_set1_epi16(255);
    let mut j = 0usize;
    while j + 32 <= L1 / 2 {
        let a = _mm512_loadu_si512(acc.as_ptr().add(j) as *const __m512i);
        let b = _mm512_loadu_si512(acc.as_ptr().add(j + L1 / 2) as *const __m512i);
        let a = _mm512_min_epi16(_mm512_max_epi16(a, zero), maxv);
        let b = _mm512_min_epi16(_mm512_max_epi16(b, zero), maxv);
        let q = _mm512_srli_epi16(_mm512_mullo_epi16(a, b), 9);
        let packed = _mm512_cvtepi16_epi8(q);
        _mm256_storeu_si256(out.as_mut_ptr().add(offset + j) as *mut __m256i, packed);
        j += 32;
    }
    while j < L1 / 2 {
        let sum0 = (acc[j] as i32).clamp(0, 255);
        let sum1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        out[offset + j] = ((sum0 * sum1) / 512) as u8;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn transform_perspective_nnz_avx512(
    acc: &[i16; L1],
    out: &mut [u8; L1],
    offset: usize,
    nnz: &mut [u16; L1],
    nnz_len: &mut usize,
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let maxv = _mm512_set1_epi16(255);
    let z8 = _mm256_setzero_si256();
    let mut j = 0usize;
    let mut n = *nnz_len;
    while j + 32 <= L1 / 2 {
        let a = _mm512_loadu_si512(acc.as_ptr().add(j) as *const __m512i);
        let b = _mm512_loadu_si512(acc.as_ptr().add(j + L1 / 2) as *const __m512i);
        let a = _mm512_min_epi16(_mm512_max_epi16(a, zero), maxv);
        let b = _mm512_min_epi16(_mm512_max_epi16(b, zero), maxv);
        let q = _mm512_srli_epi16(_mm512_mullo_epi16(a, b), 9);
        let packed = _mm512_cvtepi16_epi8(q);
        _mm256_storeu_si256(out.as_mut_ptr().add(offset + j) as *mut __m256i, packed);
        let mut nz = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(packed, z8)) as u32);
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
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_u8_i8_avx512_vnni(input: &[u8], row: &[i8], len: usize) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= len {
        let x = _mm512_loadu_si512(input.as_ptr().add(i) as *const __m512i);
        let w = _mm512_loadu_si512(row.as_ptr().add(i) as *const __m512i);
        acc = _mm512_dpbusd_epi32(acc, x, w);
        i += 64;
    }
    let mut lanes = [0i32; 16];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
    let mut sum: i32 = lanes.iter().sum();
    while i < len {
        sum = sum.wrapping_add((input[i] as i32) * (row[i] as i32));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn dot_u8_i8_avx512(input: &[u8], row: &[i8], len: usize) -> i32 {
    use std::arch::x86_64::*;
    let ones = _mm512_set1_epi16(1);
    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= len {
        let x = _mm512_loadu_si512(input.as_ptr().add(i) as *const __m512i);
        let w = _mm512_loadu_si512(row.as_ptr().add(i) as *const __m512i);
        let p = _mm512_maddubs_epi16(x, w);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p, ones));
        i += 64;
    }
    let mut lanes = [0i32; 16];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
    let mut sum: i32 = lanes.iter().sum();
    while i < len {
        sum = sum.wrapping_add((input[i] as i32) * (row[i] as i32));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn apply_rows_tiled_avx512(
    input: &[i16; L1],
    output: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 32 <= L1 {
        let mut acc = _mm512_loadu_si512(input.as_ptr().add(chunk) as *const __m512i);
        for &row in add_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            acc = _mm512_add_epi16(acc, _mm512_cvtepi8_epi16(b));
        }
        for &row in sub_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            acc = _mm512_sub_epi16(acc, _mm512_cvtepi8_epi16(b));
        }
        _mm512_storeu_si512(output.as_mut_ptr().add(chunk) as *mut __m512i, acc);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn apply_psqt_tiled_avx512(
    input: &[i32; 16],
    output: &mut [i32; 16],
    add_rows: &[*const i32],
    sub_rows: &[*const i32],
) {
    use std::arch::x86_64::*;
    let mut acc = _mm512_loadu_si512(input.as_ptr() as *const __m512i);
    for &row in add_rows {
        acc = _mm512_add_epi32(acc, _mm512_loadu_si512(row as *const __m512i));
    }
    for &row in sub_rows {
        acc = _mm512_sub_epi32(acc, _mm512_loadu_si512(row as *const __m512i));
    }
    _mm512_storeu_si512(output.as_mut_ptr() as *mut __m512i, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn add_rows_inplace_avx512(acc: &mut [i16; L1], rows: &[*const i8]) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 32 <= L1 {
        if chunk + 128 < L1 {
            for &row in rows {
                prefetch_line(row.add(chunk + 128));
            }
        }
        let mut v = _mm512_loadu_si512(acc.as_ptr().add(chunk) as *const __m512i);
        for &row in rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            v = _mm512_add_epi16(v, _mm512_cvtepi8_epi16(b));
        }
        _mm512_storeu_si512(acc.as_mut_ptr().add(chunk) as *mut __m512i, v);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn add_psqt_inplace_avx512(psqt: &mut [i32; 16], rows: &[*const i32]) {
    use std::arch::x86_64::*;
    let mut acc = _mm512_loadu_si512(psqt.as_ptr() as *const __m512i);
    for &row in rows {
        acc = _mm512_add_epi32(acc, _mm512_loadu_si512(row as *const __m512i));
    }
    _mm512_storeu_si512(psqt.as_mut_ptr() as *mut __m512i, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn apply_rows_delta_inplace_avx512(
    acc: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 32 <= L1 {
        let mut v = _mm512_loadu_si512(acc.as_ptr().add(chunk) as *const __m512i);
        for &row in add_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            v = _mm512_add_epi16(v, _mm512_cvtepi8_epi16(b));
        }
        for &row in sub_rows {
            let b = _mm256_loadu_si256(row.add(chunk) as *const __m256i);
            v = _mm512_sub_epi16(v, _mm512_cvtepi8_epi16(b));
        }
        _mm512_storeu_si512(acc.as_mut_ptr().add(chunk) as *mut __m512i, v);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn add_acc_into_avx512(dst: &mut [i16; L1], src: &[i16; L1]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 32 <= L1 {
        let a = _mm512_loadu_si512(dst.as_ptr().add(i) as *const __m512i);
        let b = _mm512_loadu_si512(src.as_ptr().add(i) as *const __m512i);
        _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut __m512i, _mm512_add_epi16(a, b));
        i += 32;
    }
    while i < L1 {
        dst[i] = dst[i].wrapping_add(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn add_psqt_into_avx512(dst: &mut [i32; 16], src: &[i32; 16]) {
    use std::arch::x86_64::*;
    let a = _mm512_loadu_si512(dst.as_ptr() as *const __m512i);
    let b = _mm512_loadu_si512(src.as_ptr() as *const __m512i);
    _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, _mm512_add_epi32(a, b));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn fc0_chunks_avx512_vnni(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    use std::arch::x86_64::*;
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let wp = fc0_c.as_ptr();
    for &c in chunks {
        let ci = c as usize;
        let x = u32::from_le_bytes([
            transformed[ci * 4],
            transformed[ci * 4 + 1],
            transformed[ci * 4 + 2],
            transformed[ci * 4 + 3],
        ]) as i32;
        let xv = _mm512_set1_epi32(x);
        let w = wp.add(ci * 128);
        a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_loadu_si512(w as *const __m512i));
        a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_loadu_si512(w.add(64) as *const __m512i));
    }
    let mut buf = [0i32; 32];
    _mm512_storeu_si512(buf.as_mut_ptr() as *mut __m512i, a0);
    _mm512_storeu_si512(buf.as_mut_ptr().add(16) as *mut __m512i, a1);
    for j in 0..32 {
        out[j] = out[j].wrapping_add(buf[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
unsafe fn fc0_chunks_avx512_impl(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    use std::arch::x86_64::*;
    let ones = _mm512_set1_epi16(1);
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let wp = fc0_c.as_ptr();
    for &c in chunks {
        let ci = c as usize;
        let x = u32::from_le_bytes([
            transformed[ci * 4],
            transformed[ci * 4 + 1],
            transformed[ci * 4 + 2],
            transformed[ci * 4 + 3],
        ]) as i32;
        let xv = _mm512_set1_epi32(x);
        let w = wp.add(ci * 128);
        let w0 = _mm512_loadu_si512(w as *const __m512i);
        let w1 = _mm512_loadu_si512(w.add(64) as *const __m512i);
        a0 = _mm512_add_epi32(
            a0,
            _mm512_madd_epi16(_mm512_maddubs_epi16(xv, w0), ones),
        );
        a1 = _mm512_add_epi32(
            a1,
            _mm512_madd_epi16(_mm512_maddubs_epi16(xv, w1), ones),
        );
    }
    let mut buf = [0i32; 32];
    _mm512_storeu_si512(buf.as_mut_ptr() as *mut __m512i, a0);
    _mm512_storeu_si512(buf.as_mut_ptr().add(16) as *mut __m512i, a1);
    for j in 0..32 {
        out[j] = out[j].wrapping_add(buf[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn propagate_fc1_fc2_avx2(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    let ones = _mm256_set1_epi16(1);
    let mut fc1_out = [0i32; 32];
    let inp0 = _mm256_loadu_si256(concat.as_ptr() as *const __m256i);
    let inp1 = _mm256_loadu_si256(concat.as_ptr().add(32) as *const __m256i);
    for j in 0..32 {
        let w = fc1_weights.as_ptr().add(j * 64);
        let w0 = _mm256_loadu_si256(w as *const __m256i);
        let w1 = _mm256_loadu_si256(w.add(32) as *const __m256i);
        let mut acc = _mm256_madd_epi16(_mm256_maddubs_epi16(inp0, w0), ones);
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(inp1, w1), ones),
        );
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        fc1_out[j] = fc1_bias[j].wrapping_add(lanes.iter().sum::<i32>());
    }
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    let mut acc = _mm256_setzero_si256();
    for k in 0..4 {
        let x = _mm256_loadu_si256(concat.as_ptr().add(k * 32) as *const __m256i);
        let w = _mm256_loadu_si256(fc2_weights.as_ptr().add(k * 32) as *const __m256i);
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones),
        );
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let fc2_out = fc2_bias.wrapping_add(lanes.iter().sum::<i32>());
    fc2_out + (fc0_out[30] - fc0_out[31])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn propagate_fc1_fc2_avx512_vnni(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    let zero = _mm512_setzero_si512();
    let inp = _mm512_loadu_si512(concat.as_ptr() as *const __m512i);
    let mut fc1_out = [0i32; 32];
    for j in 0..32 {
        let w = _mm512_loadu_si512(fc1_weights.as_ptr().add(j * 64) as *const __m512i);
        let acc = _mm512_dpbusd_epi32(zero, inp, w);
        let mut lanes = [0i32; 16];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
        fc1_out[j] = fc1_bias[j].wrapping_add(lanes.iter().sum::<i32>());
    }
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    let x0 = _mm512_loadu_si512(concat.as_ptr() as *const __m512i);
    let w0 = _mm512_loadu_si512(fc2_weights.as_ptr() as *const __m512i);
    let mut acc = _mm512_dpbusd_epi32(zero, x0, w0);
    let x1 = _mm512_loadu_si512(concat.as_ptr().add(64) as *const __m512i);
    let w1 = _mm512_loadu_si512(fc2_weights.as_ptr().add(64) as *const __m512i);
    acc = _mm512_dpbusd_epi32(acc, x1, w1);
    let mut lanes = [0i32; 16];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
    let fc2_out = fc2_bias.wrapping_add(lanes.iter().sum::<i32>());
    fc2_out + (fc0_out[30] - fc0_out[31])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
pub unsafe fn propagate_fc1_fc2_avx512(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    let ones = _mm512_set1_epi16(1);
    let inp = _mm512_loadu_si512(concat.as_ptr() as *const __m512i);
    let mut fc1_out = [0i32; 32];
    for j in 0..32 {
        let w = _mm512_loadu_si512(fc1_weights.as_ptr().add(j * 64) as *const __m512i);
        let p = _mm512_maddubs_epi16(inp, w);
        let acc = _mm512_madd_epi16(p, ones);
        let mut lanes = [0i32; 16];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
        fc1_out[j] = fc1_bias[j].wrapping_add(lanes.iter().sum::<i32>());
    }
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    let x0 = _mm512_loadu_si512(concat.as_ptr() as *const __m512i);
    let w0 = _mm512_loadu_si512(fc2_weights.as_ptr() as *const __m512i);
    let p0 = _mm512_maddubs_epi16(x0, w0);
    let mut acc = _mm512_madd_epi16(p0, ones);
    let x1 = _mm512_loadu_si512(concat.as_ptr().add(64) as *const __m512i);
    let w1 = _mm512_loadu_si512(fc2_weights.as_ptr().add(64) as *const __m512i);
    let p1 = _mm512_maddubs_epi16(x1, w1);
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p1, ones));
    let mut lanes = [0i32; 16];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
    let fc2_out = fc2_bias.wrapping_add(lanes.iter().sum::<i32>());
    fc2_out + (fc0_out[30] - fc0_out[31])
}


// =========================================================================
// SSE4.1 / SSSE3 kernels (x86-64-sse41-popcnt tier: snb/ivb)
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn add_i8_row_sse(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= L1 {
        let b = _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i);
        let lo = _mm_cvtepi8_epi16(b);
        let hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(b));
        let a0 = _mm_loadu_si128(acc.as_ptr().add(i) as *const __m128i);
        let a1 = _mm_loadu_si128(acc.as_ptr().add(i + 8) as *const __m128i);
        _mm_storeu_si128(acc.as_mut_ptr().add(i) as *mut __m128i, _mm_add_epi16(a0, lo));
        _mm_storeu_si128(acc.as_mut_ptr().add(i + 8) as *mut __m128i, _mm_add_epi16(a1, hi));
        i += 16;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_add(row[i] as i16);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn sub_i8_row_sse(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= L1 {
        let b = _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i);
        let lo = _mm_cvtepi8_epi16(b);
        let hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(b));
        let a0 = _mm_loadu_si128(acc.as_ptr().add(i) as *const __m128i);
        let a1 = _mm_loadu_si128(acc.as_ptr().add(i + 8) as *const __m128i);
        _mm_storeu_si128(acc.as_mut_ptr().add(i) as *mut __m128i, _mm_sub_epi16(a0, lo));
        _mm_storeu_si128(acc.as_mut_ptr().add(i + 8) as *mut __m128i, _mm_sub_epi16(a1, hi));
        i += 16;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_sub(row[i] as i16);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn transform_perspective_sse(acc: &[i16; L1], out: &mut [u8; L1], offset: usize) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let maxv = _mm_set1_epi16(255);
    let mut j = 0usize;
    while j + 16 <= L1 / 2 {
        let x0 = _mm_loadu_si128(acc.as_ptr().add(j) as *const __m128i);
        let x1 = _mm_loadu_si128(acc.as_ptr().add(j + 8) as *const __m128i);
        let y0 = _mm_loadu_si128(acc.as_ptr().add(j + L1 / 2) as *const __m128i);
        let y1 = _mm_loadu_si128(acc.as_ptr().add(j + 8 + L1 / 2) as *const __m128i);
        let x0 = _mm_min_epi16(_mm_max_epi16(x0, zero), maxv);
        let x1 = _mm_min_epi16(_mm_max_epi16(x1, zero), maxv);
        let y0 = _mm_min_epi16(_mm_max_epi16(y0, zero), maxv);
        let y1 = _mm_min_epi16(_mm_max_epi16(y1, zero), maxv);
        let q0 = _mm_srli_epi16::<9>(_mm_mullo_epi16(x0, y0));
        let q1 = _mm_srli_epi16::<9>(_mm_mullo_epi16(x1, y1));
        let packed = _mm_packus_epi16(q0, q1);
        _mm_storeu_si128(out.as_mut_ptr().add(offset + j) as *mut __m128i, packed);
        j += 16;
    }
    while j < L1 / 2 {
        let s0 = (acc[j] as i32).clamp(0, 255);
        let s1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        out[offset + j] = ((s0 * s1) / 512) as u8;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn transform_perspective_nnz_sse(
    acc: &[i16; L1],
    out: &mut [u8; L1],
    offset: usize,
    nnz: &mut [u16; L1],
    nnz_len: &mut usize,
) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let maxv = _mm_set1_epi16(255);
    let mut j = 0usize;
    let mut n = *nnz_len;
    while j + 16 <= L1 / 2 {
        let x0 = _mm_loadu_si128(acc.as_ptr().add(j) as *const __m128i);
        let x1 = _mm_loadu_si128(acc.as_ptr().add(j + 8) as *const __m128i);
        let y0 = _mm_loadu_si128(acc.as_ptr().add(j + L1 / 2) as *const __m128i);
        let y1 = _mm_loadu_si128(acc.as_ptr().add(j + 8 + L1 / 2) as *const __m128i);
        let x0 = _mm_min_epi16(_mm_max_epi16(x0, zero), maxv);
        let x1 = _mm_min_epi16(_mm_max_epi16(x1, zero), maxv);
        let y0 = _mm_min_epi16(_mm_max_epi16(y0, zero), maxv);
        let y1 = _mm_min_epi16(_mm_max_epi16(y1, zero), maxv);
        let q0 = _mm_srli_epi16::<9>(_mm_mullo_epi16(x0, y0));
        let q1 = _mm_srli_epi16::<9>(_mm_mullo_epi16(x1, y1));
        let packed = _mm_packus_epi16(q0, q1);
        _mm_storeu_si128(out.as_mut_ptr().add(offset + j) as *mut __m128i, packed);
        let mut nz = !(_mm_movemask_epi8(_mm_cmpeq_epi8(packed, zero)) as u32) & 0xFFFF;
        while nz != 0 {
            let b = nz.trailing_zeros() as usize;
            if n < L1 {
                nnz[n] = (offset + j + b) as u16;
                n += 1;
            }
            nz &= nz - 1;
        }
        j += 16;
    }
    *nnz_len = n;
    while j < L1 / 2 {
        let s0 = (acc[j] as i32).clamp(0, 255);
        let s1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        let v = ((s0 * s1) / 512) as u8;
        out[offset + j] = v;
        if v != 0 && *nnz_len < L1 {
            nnz[*nnz_len] = (offset + j) as u16;
            *nnz_len += 1;
        }
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn dot_u8_i8_sse(input: &[u8], row: &[i8], len: usize) -> i32 {
    use std::arch::x86_64::*;
    let ones = _mm_set1_epi16(1);
    let mut acc = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 16 <= len {
        let x = _mm_loadu_si128(input.as_ptr().add(i) as *const __m128i);
        let w = _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i);
        let p = _mm_maddubs_epi16(x, w);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(p, ones));
        i += 16;
    }
    let mut lanes = [0i32; 4];
    _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, acc);
    let mut sum: i32 = lanes.iter().sum();
    while i < len {
        sum = sum.wrapping_add((input[i] as i32) * (row[i] as i32));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn apply_rows_tiled_sse(
    input: &[i16; L1],
    output: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 16 <= L1 {
        let mut a0 = _mm_loadu_si128(input.as_ptr().add(chunk) as *const __m128i);
        let mut a1 = _mm_loadu_si128(input.as_ptr().add(chunk + 8) as *const __m128i);
        for &row in add_rows {
            let b = _mm_loadu_si128(row.add(chunk) as *const __m128i);
            a0 = _mm_add_epi16(a0, _mm_cvtepi8_epi16(b));
            a1 = _mm_add_epi16(a1, _mm_cvtepi8_epi16(_mm_srli_si128::<8>(b)));
        }
        for &row in sub_rows {
            let b = _mm_loadu_si128(row.add(chunk) as *const __m128i);
            a0 = _mm_sub_epi16(a0, _mm_cvtepi8_epi16(b));
            a1 = _mm_sub_epi16(a1, _mm_cvtepi8_epi16(_mm_srli_si128::<8>(b)));
        }
        _mm_storeu_si128(output.as_mut_ptr().add(chunk) as *mut __m128i, a0);
        _mm_storeu_si128(output.as_mut_ptr().add(chunk + 8) as *mut __m128i, a1);
        chunk += 16;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn apply_psqt_tiled_sse(
    input: &[i32; 16],
    output: &mut [i32; 16],
    add_rows: &[*const i32],
    sub_rows: &[*const i32],
) {
    use std::arch::x86_64::*;
    let mut a0 = _mm_loadu_si128(input.as_ptr() as *const __m128i);
    let mut a1 = _mm_loadu_si128(input.as_ptr().add(4) as *const __m128i);
    let mut a2 = _mm_loadu_si128(input.as_ptr().add(8) as *const __m128i);
    let mut a3 = _mm_loadu_si128(input.as_ptr().add(12) as *const __m128i);
    for &row in add_rows {
        a0 = _mm_add_epi32(a0, _mm_loadu_si128(row as *const __m128i));
        a1 = _mm_add_epi32(a1, _mm_loadu_si128(row.add(4) as *const __m128i));
        a2 = _mm_add_epi32(a2, _mm_loadu_si128(row.add(8) as *const __m128i));
        a3 = _mm_add_epi32(a3, _mm_loadu_si128(row.add(12) as *const __m128i));
    }
    for &row in sub_rows {
        a0 = _mm_sub_epi32(a0, _mm_loadu_si128(row as *const __m128i));
        a1 = _mm_sub_epi32(a1, _mm_loadu_si128(row.add(4) as *const __m128i));
        a2 = _mm_sub_epi32(a2, _mm_loadu_si128(row.add(8) as *const __m128i));
        a3 = _mm_sub_epi32(a3, _mm_loadu_si128(row.add(12) as *const __m128i));
    }
    _mm_storeu_si128(output.as_mut_ptr() as *mut __m128i, a0);
    _mm_storeu_si128(output.as_mut_ptr().add(4) as *mut __m128i, a1);
    _mm_storeu_si128(output.as_mut_ptr().add(8) as *mut __m128i, a2);
    _mm_storeu_si128(output.as_mut_ptr().add(12) as *mut __m128i, a3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn add_rows_inplace_sse(acc: &mut [i16; L1], rows: &[*const i8]) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 16 <= L1 {
        if chunk + 128 < L1 {
            for &row in rows {
                prefetch_line(row.add(chunk + 128));
            }
        }
        let mut a0 = _mm_loadu_si128(acc.as_ptr().add(chunk) as *const __m128i);
        let mut a1 = _mm_loadu_si128(acc.as_ptr().add(chunk + 8) as *const __m128i);
        for &row in rows {
            let b = _mm_loadu_si128(row.add(chunk) as *const __m128i);
            a0 = _mm_add_epi16(a0, _mm_cvtepi8_epi16(b));
            a1 = _mm_add_epi16(a1, _mm_cvtepi8_epi16(_mm_srli_si128::<8>(b)));
        }
        _mm_storeu_si128(acc.as_mut_ptr().add(chunk) as *mut __m128i, a0);
        _mm_storeu_si128(acc.as_mut_ptr().add(chunk + 8) as *mut __m128i, a1);
        chunk += 16;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn add_psqt_inplace_sse(psqt: &mut [i32; 16], rows: &[*const i32]) {
    use std::arch::x86_64::*;
    let mut a0 = _mm_loadu_si128(psqt.as_ptr() as *const __m128i);
    let mut a1 = _mm_loadu_si128(psqt.as_ptr().add(4) as *const __m128i);
    let mut a2 = _mm_loadu_si128(psqt.as_ptr().add(8) as *const __m128i);
    let mut a3 = _mm_loadu_si128(psqt.as_ptr().add(12) as *const __m128i);
    for &row in rows {
        a0 = _mm_add_epi32(a0, _mm_loadu_si128(row as *const __m128i));
        a1 = _mm_add_epi32(a1, _mm_loadu_si128(row.add(4) as *const __m128i));
        a2 = _mm_add_epi32(a2, _mm_loadu_si128(row.add(8) as *const __m128i));
        a3 = _mm_add_epi32(a3, _mm_loadu_si128(row.add(12) as *const __m128i));
    }
    _mm_storeu_si128(psqt.as_mut_ptr() as *mut __m128i, a0);
    _mm_storeu_si128(psqt.as_mut_ptr().add(4) as *mut __m128i, a1);
    _mm_storeu_si128(psqt.as_mut_ptr().add(8) as *mut __m128i, a2);
    _mm_storeu_si128(psqt.as_mut_ptr().add(12) as *mut __m128i, a3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn apply_rows_delta_inplace_sse(
    acc: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::x86_64::*;
    let mut chunk = 0usize;
    while chunk + 16 <= L1 {
        let mut a0 = _mm_loadu_si128(acc.as_ptr().add(chunk) as *const __m128i);
        let mut a1 = _mm_loadu_si128(acc.as_ptr().add(chunk + 8) as *const __m128i);
        for &row in add_rows {
            let b = _mm_loadu_si128(row.add(chunk) as *const __m128i);
            a0 = _mm_add_epi16(a0, _mm_cvtepi8_epi16(b));
            a1 = _mm_add_epi16(a1, _mm_cvtepi8_epi16(_mm_srli_si128::<8>(b)));
        }
        for &row in sub_rows {
            let b = _mm_loadu_si128(row.add(chunk) as *const __m128i);
            a0 = _mm_sub_epi16(a0, _mm_cvtepi8_epi16(b));
            a1 = _mm_sub_epi16(a1, _mm_cvtepi8_epi16(_mm_srli_si128::<8>(b)));
        }
        _mm_storeu_si128(acc.as_mut_ptr().add(chunk) as *mut __m128i, a0);
        _mm_storeu_si128(acc.as_mut_ptr().add(chunk + 8) as *mut __m128i, a1);
        chunk += 16;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn add_acc_into_sse(dst: &mut [i16; L1], src: &[i16; L1]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= L1 {
        let a = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, _mm_add_epi16(a, b));
        i += 8;
    }
    while i < L1 {
        dst[i] = dst[i].wrapping_add(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn add_psqt_into_sse(dst: &mut [i32; 16], src: &[i32; 16]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < 16 {
        let a = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
        let b = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, _mm_add_epi32(a, b));
        i += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_acc_into_avx2(dst: &mut [i16; L1], src: &[i16; L1]) {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_psqt_into_avx2(dst: &mut [i32; 16], src: &[i32; 16]) {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn fc0_chunks_sse(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    use std::arch::x86_64::*;
    let ones = _mm_set1_epi16(1);
    let mut acc = [_mm_setzero_si128(); 8];
    let wp = fc0_c.as_ptr();
    for &c in chunks {
        let ci = c as usize;
        let x = u32::from_le_bytes([
            transformed[ci * 4],
            transformed[ci * 4 + 1],
            transformed[ci * 4 + 2],
            transformed[ci * 4 + 3],
        ]) as i32;
        let xv = _mm_set1_epi32(x);
        let w = wp.add(ci * 128);
        for g in 0..8 {
            let wv = _mm_loadu_si128(w.add(g * 16) as *const __m128i);
            let p = _mm_maddubs_epi16(xv, wv);
            acc[g] = _mm_add_epi32(acc[g], _mm_madd_epi16(p, ones));
        }
    }
    let mut buf = [0i32; 32];
    for g in 0..8 {
        _mm_storeu_si128(buf.as_mut_ptr().add(g * 4) as *mut __m128i, acc[g]);
    }
    for j in 0..32 {
        out[j] = out[j].wrapping_add(buf[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,ssse3,sse4.1,popcnt")]
unsafe fn propagate_fc1_fc2_sse(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    let ones = _mm_set1_epi16(1);
    let mut fc1_out = [0i32; 32];
    let inp = [
        _mm_loadu_si128(concat.as_ptr() as *const __m128i),
        _mm_loadu_si128(concat.as_ptr().add(16) as *const __m128i),
        _mm_loadu_si128(concat.as_ptr().add(32) as *const __m128i),
        _mm_loadu_si128(concat.as_ptr().add(48) as *const __m128i),
    ];
    for j in 0..32 {
        let w = fc1_weights.as_ptr().add(j * 64);
        let mut acc = _mm_setzero_si128();
        for k in 0..4 {
            let wv = _mm_loadu_si128(w.add(k * 16) as *const __m128i);
            let p = _mm_maddubs_epi16(inp[k], wv);
            acc = _mm_add_epi32(acc, _mm_madd_epi16(p, ones));
        }
        let mut lanes = [0i32; 4];
        _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, acc);
        fc1_out[j] = fc1_bias[j].wrapping_add(lanes.iter().sum::<i32>());
    }
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    let mut acc = _mm_setzero_si128();
    for k in 0..8 {
        let x = _mm_loadu_si128(concat.as_ptr().add(k * 16) as *const __m128i);
        let w = _mm_loadu_si128(fc2_weights.as_ptr().add(k * 16) as *const __m128i);
        let p = _mm_maddubs_epi16(x, w);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(p, ones));
    }
    let mut lanes = [0i32; 4];
    _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, acc);
    let fc2_out = fc2_bias.wrapping_add(lanes.iter().sum::<i32>());
    fc2_out + (fc0_out[30] - fc0_out[31])
}


// =========================================================================
// ARM64 NEON kernels (armv8 / armv8-dotprod)
// =========================================================================

#[cfg(target_arch = "aarch64")]
unsafe fn add_i8_row_neon(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::aarch64::*;
    let mut i = 0usize;
    while i + 16 <= L1 {
        let b = vld1q_s8(row.as_ptr().add(i));
        let lo = vmovl_s8(vget_low_s8(b));
        let hi = vmovl_s8(vget_high_s8(b));
        let a0 = vld1q_s16(acc.as_ptr().add(i));
        let a1 = vld1q_s16(acc.as_ptr().add(i + 8));
        vst1q_s16(acc.as_mut_ptr().add(i), vaddq_s16(a0, lo));
        vst1q_s16(acc.as_mut_ptr().add(i + 8), vaddq_s16(a1, hi));
        i += 16;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_add(row[i] as i16);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn sub_i8_row_neon(acc: &mut [i16; L1], row: &[i8]) {
    use std::arch::aarch64::*;
    let mut i = 0usize;
    while i + 16 <= L1 {
        let b = vld1q_s8(row.as_ptr().add(i));
        let lo = vmovl_s8(vget_low_s8(b));
        let hi = vmovl_s8(vget_high_s8(b));
        let a0 = vld1q_s16(acc.as_ptr().add(i));
        let a1 = vld1q_s16(acc.as_ptr().add(i + 8));
        vst1q_s16(acc.as_mut_ptr().add(i), vsubq_s16(a0, lo));
        vst1q_s16(acc.as_mut_ptr().add(i + 8), vsubq_s16(a1, hi));
        i += 16;
    }
    while i < L1 {
        acc[i] = acc[i].wrapping_sub(row[i] as i16);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn transform_perspective_neon(acc: &[i16; L1], out: &mut [u8; L1], offset: usize) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s16(0);
    let maxv = vdupq_n_s16(255);
    let mut j = 0usize;
    while j + 16 <= L1 / 2 {
        let x0 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j)), zero), maxv);
        let x1 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j + 8)), zero), maxv);
        let y0 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j + L1 / 2)), zero), maxv);
        let y1 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j + 8 + L1 / 2)), zero), maxv);
        let q0 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x0, y0)));
        let q1 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x1, y1)));
        let n0 = vqmovn_u16(q0);
        let n1 = vqmovn_u16(q1);
        vst1q_u8(out.as_mut_ptr().add(offset + j), vcombine_u8(n0, n1));
        j += 16;
    }
    while j < L1 / 2 {
        let s0 = (acc[j] as i32).clamp(0, 255);
        let s1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        out[offset + j] = ((s0 * s1) / 512) as u8;
        j += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn transform_perspective_nnz_neon(
    acc: &[i16; L1],
    out: &mut [u8; L1],
    offset: usize,
    nnz: &mut [u16; L1],
    nnz_len: &mut usize,
) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s16(0);
    let maxv = vdupq_n_s16(255);
    let mut j = 0usize;
    let mut n = *nnz_len;
    while j + 16 <= L1 / 2 {
        let x0 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j)), zero), maxv);
        let x1 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j + 8)), zero), maxv);
        let y0 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j + L1 / 2)), zero), maxv);
        let y1 = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(j + 8 + L1 / 2)), zero), maxv);
        let q0 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x0, y0)));
        let q1 = vshrq_n_u16::<9>(vreinterpretq_u16_s16(vmulq_s16(x1, y1)));
        let n0 = vqmovn_u16(q0);
        let n1 = vqmovn_u16(q1);
        vst1q_u8(out.as_mut_ptr().add(offset + j), vcombine_u8(n0, n1));
        for b in 0..16usize {
            if out[offset + j + b] != 0 && n < L1 {
                nnz[n] = (offset + j + b) as u16;
                n += 1;
            }
        }
        j += 16;
    }
    *nnz_len = n;
    while j < L1 / 2 {
        let s0 = (acc[j] as i32).clamp(0, 255);
        let s1 = (acc[j + L1 / 2] as i32).clamp(0, 255);
        let v = ((s0 * s1) / 512) as u8;
        out[offset + j] = v;
        if v != 0 && *nnz_len < L1 {
            nnz[*nnz_len] = (offset + j) as u16;
            *nnz_len += 1;
        }
        j += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_u8_i8_neon(input: &[u8], row: &[i8], len: usize) -> i32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= len {
        let x = vld1q_u8(input.as_ptr().add(i));
        let w = vld1q_s8(row.as_ptr().add(i));
        let xl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(x)));
        let xh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(x)));
        let wl = vmovl_s8(vget_low_s8(w));
        let wh = vmovl_s8(vget_high_s8(w));
        acc = vmlal_s16(acc, vget_low_s16(xl), vget_low_s16(wl));
        acc = vmlal_high_s16(acc, xl, wl);
        acc = vmlal_s16(acc, vget_low_s16(xh), vget_low_s16(wh));
        acc = vmlal_high_s16(acc, xh, wh);
        i += 16;
    }
    let mut sum = vaddvq_s32(acc);
    while i < len {
        sum = sum.wrapping_add((input[i] as i32) * (row[i] as i32));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_rows_tiled_neon(
    input: &[i16; L1],
    output: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::aarch64::*;
    let mut chunk = 0usize;
    while chunk + 16 <= L1 {
        let mut a0 = vld1q_s16(input.as_ptr().add(chunk));
        let mut a1 = vld1q_s16(input.as_ptr().add(chunk + 8));
        for &row in add_rows {
            let b = vld1q_s8(row.add(chunk));
            a0 = vaddq_s16(a0, vmovl_s8(vget_low_s8(b)));
            a1 = vaddq_s16(a1, vmovl_s8(vget_high_s8(b)));
        }
        for &row in sub_rows {
            let b = vld1q_s8(row.add(chunk));
            a0 = vsubq_s16(a0, vmovl_s8(vget_low_s8(b)));
            a1 = vsubq_s16(a1, vmovl_s8(vget_high_s8(b)));
        }
        vst1q_s16(output.as_mut_ptr().add(chunk), a0);
        vst1q_s16(output.as_mut_ptr().add(chunk + 8), a1);
        chunk += 16;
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

#[cfg(target_arch = "aarch64")]
unsafe fn apply_psqt_tiled_neon(
    input: &[i32; 16],
    output: &mut [i32; 16],
    add_rows: &[*const i32],
    sub_rows: &[*const i32],
) {
    use std::arch::aarch64::*;
    let mut a = [
        vld1q_s32(input.as_ptr()),
        vld1q_s32(input.as_ptr().add(4)),
        vld1q_s32(input.as_ptr().add(8)),
        vld1q_s32(input.as_ptr().add(12)),
    ];
    for &row in add_rows {
        for k in 0..4 {
            a[k] = vaddq_s32(a[k], vld1q_s32(row.add(k * 4)));
        }
    }
    for &row in sub_rows {
        for k in 0..4 {
            a[k] = vsubq_s32(a[k], vld1q_s32(row.add(k * 4)));
        }
    }
    for k in 0..4 {
        vst1q_s32(output.as_mut_ptr().add(k * 4), a[k]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn add_rows_inplace_neon(acc: &mut [i16; L1], rows: &[*const i8]) {
    use std::arch::aarch64::*;
    let mut chunk = 0usize;
    while chunk + 16 <= L1 {
        let mut a0 = vld1q_s16(acc.as_ptr().add(chunk));
        let mut a1 = vld1q_s16(acc.as_ptr().add(chunk + 8));
        for &row in rows {
            let b = vld1q_s8(row.add(chunk));
            a0 = vaddq_s16(a0, vmovl_s8(vget_low_s8(b)));
            a1 = vaddq_s16(a1, vmovl_s8(vget_high_s8(b)));
        }
        vst1q_s16(acc.as_mut_ptr().add(chunk), a0);
        vst1q_s16(acc.as_mut_ptr().add(chunk + 8), a1);
        chunk += 16;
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

#[cfg(target_arch = "aarch64")]
unsafe fn add_psqt_inplace_neon(psqt: &mut [i32; 16], rows: &[*const i32]) {
    use std::arch::aarch64::*;
    let mut a = [
        vld1q_s32(psqt.as_ptr()),
        vld1q_s32(psqt.as_ptr().add(4)),
        vld1q_s32(psqt.as_ptr().add(8)),
        vld1q_s32(psqt.as_ptr().add(12)),
    ];
    for &row in rows {
        for k in 0..4 {
            a[k] = vaddq_s32(a[k], vld1q_s32(row.add(k * 4)));
        }
    }
    for k in 0..4 {
        vst1q_s32(psqt.as_mut_ptr().add(k * 4), a[k]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_rows_delta_inplace_neon(
    acc: &mut [i16; L1],
    add_rows: &[*const i8],
    sub_rows: &[*const i8],
) {
    use std::arch::aarch64::*;
    let mut chunk = 0usize;
    while chunk + 16 <= L1 {
        let mut a0 = vld1q_s16(acc.as_ptr().add(chunk));
        let mut a1 = vld1q_s16(acc.as_ptr().add(chunk + 8));
        for &row in add_rows {
            let b = vld1q_s8(row.add(chunk));
            a0 = vaddq_s16(a0, vmovl_s8(vget_low_s8(b)));
            a1 = vaddq_s16(a1, vmovl_s8(vget_high_s8(b)));
        }
        for &row in sub_rows {
            let b = vld1q_s8(row.add(chunk));
            a0 = vsubq_s16(a0, vmovl_s8(vget_low_s8(b)));
            a1 = vsubq_s16(a1, vmovl_s8(vget_high_s8(b)));
        }
        vst1q_s16(acc.as_mut_ptr().add(chunk), a0);
        vst1q_s16(acc.as_mut_ptr().add(chunk + 8), a1);
        chunk += 16;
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

#[cfg(target_arch = "aarch64")]
unsafe fn add_acc_into_neon(dst: &mut [i16; L1], src: &[i16; L1]) {
    use std::arch::aarch64::*;
    let mut i = 0usize;
    while i + 8 <= L1 {
        let a = vld1q_s16(dst.as_ptr().add(i));
        let b = vld1q_s16(src.as_ptr().add(i));
        vst1q_s16(dst.as_mut_ptr().add(i), vaddq_s16(a, b));
        i += 8;
    }
    while i < L1 {
        dst[i] = dst[i].wrapping_add(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn add_psqt_into_neon(dst: &mut [i32; 16], src: &[i32; 16]) {
    use std::arch::aarch64::*;
    for k in 0..4 {
        let a = vld1q_s32(dst.as_ptr().add(k * 4));
        let b = vld1q_s32(src.as_ptr().add(k * 4));
        vst1q_s32(dst.as_mut_ptr().add(k * 4), vaddq_s32(a, b));
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn fc0_chunks_neon(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    use std::arch::aarch64::*;
    let mut acc = [vdupq_n_s32(0); 8];
    let wp = fc0_c.as_ptr();
    for &c in chunks {
        let ci = c as usize;
        let x = u32::from_le_bytes([
            transformed[ci * 4],
            transformed[ci * 4 + 1],
            transformed[ci * 4 + 2],
            transformed[ci * 4 + 3],
        ]);
        let xv = vreinterpretq_s8_u8(vreinterpretq_u8_u32(vdupq_n_u32(x)));
        let xlo = vget_low_s8(xv);
        let xhi = vget_high_s8(xv);
        let w = wp.add(ci * 128);
        for g in 0..8 {
            let wv = vld1q_s8(w.add(g * 16));
            let plo = vmull_s8(xlo, vget_low_s8(wv));
            let phi = vmull_s8(xhi, vget_high_s8(wv));
            let slo = vpaddlq_s16(plo);
            let shi = vpaddlq_s16(phi);
            let o01 = vpadd_s32(vget_low_s32(slo), vget_high_s32(slo));
            let o23 = vpadd_s32(vget_low_s32(shi), vget_high_s32(shi));
            acc[g] = vaddq_s32(acc[g], vcombine_s32(o01, o23));
        }
    }
    let mut buf = [0i32; 32];
    for g in 0..8 {
        vst1q_s32(buf.as_mut_ptr().add(g * 4), acc[g]);
    }
    for j in 0..32 {
        out[j] = out[j].wrapping_add(buf[j]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn fc0_chunks_neon_dot(
    fc0_c: &[i8],
    transformed: &[u8; L1],
    chunks: &[u16],
    out: &mut [i32; 32],
) {
    use std::arch::aarch64::*;
    let mut acc = [vdupq_n_s32(0); 8];
    let wp = fc0_c.as_ptr();
    for &c in chunks {
        let ci = c as usize;
        let x = u32::from_le_bytes([
            transformed[ci * 4],
            transformed[ci * 4 + 1],
            transformed[ci * 4 + 2],
            transformed[ci * 4 + 3],
        ]);
        let xv = vreinterpretq_s8_u8(vreinterpretq_u8_u32(vdupq_n_u32(x)));
        let w = wp.add(ci * 128);
        for g in 0..8 {
            let wv = vld1q_s8(w.add(g * 16));
            acc[g] = dot_i8x16_s32(acc[g], xv, wv);
        }
    }
    let mut buf = [0i32; 32];
    for g in 0..8 {
        vst1q_s32(buf.as_mut_ptr().add(g * 4), acc[g]);
    }
    for j in 0..32 {
        out[j] = out[j].wrapping_add(buf[j]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn propagate_fc1_fc2_neon(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    use std::arch::aarch64::*;
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    let mut fc1_out = [0i32; 32];
    for j in 0..32 {
        let w = fc1_weights.as_ptr().add(j * 64);
        let mut acc = vdupq_n_s32(0);
        for k in 0..4 {
            let x = vld1q_s8(concat.as_ptr().add(k * 16) as *const i8);
            let wv = vld1q_s8(w.add(k * 16));
            let plo = vmull_s8(vget_low_s8(x), vget_low_s8(wv));
            let phi = vmull_s8(vget_high_s8(x), vget_high_s8(wv));
            acc = vaddq_s32(acc, vpaddlq_s16(plo));
            acc = vaddq_s32(acc, vpaddlq_s16(phi));
        }
        fc1_out[j] = fc1_bias[j].wrapping_add(vaddvq_s32(acc));
    }
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    let mut acc = vdupq_n_s32(0);
    for k in 0..8 {
        let x = vld1q_s8(concat.as_ptr().add(k * 16) as *const i8);
        let w = vld1q_s8(fc2_weights.as_ptr().add(k * 16));
        let plo = vmull_s8(vget_low_s8(x), vget_low_s8(w));
        let phi = vmull_s8(vget_high_s8(x), vget_high_s8(w));
        acc = vaddq_s32(acc, vpaddlq_s16(plo));
        acc = vaddq_s32(acc, vpaddlq_s16(phi));
    }
    let fc2_out = fc2_bias.wrapping_add(vaddvq_s32(acc));
    fc2_out + (fc0_out[30] - fc0_out[31])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn propagate_fc1_fc2_neon_dot(
    fc0_out: &[i32; 32],
    fc1_weights: &[i8],
    fc1_bias: &[i32; 32],
    fc2_weights: &[i8],
    fc2_bias: i32,
) -> i32 {
    use std::arch::aarch64::*;
    let mut concat = [0u8; 128];
    for i in 0..32 {
        let x = fc0_out[i] as i64;
        concat[i] = (((x * x) >> 21).min(127)) as u8;
        concat[32 + i] = ((fc0_out[i] >> 7).clamp(0, 127)) as u8;
    }
    let inp = [
        vld1q_s8(concat.as_ptr() as *const i8),
        vld1q_s8(concat.as_ptr().add(16) as *const i8),
        vld1q_s8(concat.as_ptr().add(32) as *const i8),
        vld1q_s8(concat.as_ptr().add(48) as *const i8),
    ];
    let mut fc1_out = [0i32; 32];
    for j in 0..32 {
        let w = fc1_weights.as_ptr().add(j * 64);
        let mut acc = vdupq_n_s32(0);
        for k in 0..4 {
            let wv = vld1q_s8(w.add(k * 16));
            acc = dot_i8x16_s32(acc, inp[k], wv);
        }
        fc1_out[j] = fc1_bias[j].wrapping_add(vaddvq_s32(acc));
    }
    for i in 0..32 {
        let x = fc1_out[i] as i64;
        concat[64 + i] = (((x * x) >> 19).min(127)) as u8;
        concat[96 + i] = ((fc1_out[i] >> 6).clamp(0, 127)) as u8;
    }
    let mut acc = vdupq_n_s32(0);
    for k in 0..8 {
        let x = vld1q_s8(concat.as_ptr().add(k * 16) as *const i8);
        let w = vld1q_s8(fc2_weights.as_ptr().add(k * 16));
        acc = dot_i8x16_s32(acc, x, w);
    }
    let fc2_out = fc2_bias.wrapping_add(vaddvq_s32(acc));
    fc2_out + (fc0_out[30] - fc0_out[31])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn paired_avx2_rows_match_wrapping_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let input: [i16; L1] = std::array::from_fn(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN });
        let rows: Vec<[i8; L1]> = (0..16).map(|r| std::array::from_fn(|j| {
            match r {
                0 | 1 => i8::MIN,
                2 | 3 => i8::MAX,
                _ => (j * 31 + r * 17) as i8,
            }
        })).collect();
        let ptrs: Vec<_> = rows.iter().map(|r| r.as_ptr()).collect();
        for adds in 0..=8 {
            for subs in 0..=8 {
                let mut output = [0i16; L1];
                // SAFETY: feature checked above; all pointers remain live for L1 bytes.
                unsafe {
                    apply_rows_tiled_avx2(&input, &mut output, &ptrs[..adds], &ptrs[8..8 + subs]);
                }
                for j in 0..L1 {
                    let mut expected = input[j];
                    for row in &rows[..adds] {
                        expected = expected.wrapping_add(row[j] as i16);
                    }
                    for row in &rows[8..8 + subs] {
                        expected = expected.wrapping_sub(row[j] as i16);
                    }
                    assert_eq!(output[j], expected, "adds={adds} subs={subs} lane={j}");
                }
            }
        }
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
    fn propagate_fc1_fc2_matches_scalar() {
        let mut seed = 2024u64;
        let fc0_out: [i32; 32] = std::array::from_fn(|_| ((lcg(&mut seed) % 40000) as i32) - 20000);
        let fc1_w: Vec<i8> = (0..32 * 64).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let fc1_b: [i32; 32] = std::array::from_fn(|_| ((lcg(&mut seed) % 2000) as i32) - 1000);
        let fc2_w: Vec<i8> = (0..128).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let fc2_b = 123i32;
        let scalar = propagate_fc1_fc2_scalar(&fc0_out, &fc1_w, &fc1_b, &fc2_w, fc2_b);
        assert_eq!(
            propagate_fc1_fc2(&fc0_out, &fc1_w, &fc1_b, &fc2_w, fc2_b),
            scalar
        );
        #[cfg(target_arch = "x86_64")]
        if avxvnni_available() {
            let vnni = unsafe {
                propagate_fc1_fc2_vnni(&fc0_out, &fc1_w, &fc1_b, &fc2_w, fc2_b)
            };
            assert_eq!(vnni, scalar);
        }
    }

    #[test]
    fn all_supported_backends_match_scalar() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let lcg = |seed: &mut u64| -> u64 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *seed
        };
        let row1: Vec<i8> = (0..L1).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let row2: Vec<i8> = (0..L1).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let base: Vec<i16> = (0..L1)
            .map(|_| ((lcg(&mut seed) % 3000) as i16) - 1500)
            .collect();
        let mut psqt_base = [0i32; 16];
        for v in psqt_base.iter_mut() {
            *v = ((lcg(&mut seed) % 10000) as i32) - 5000;
        }
        let prow1: Vec<i32> = (0..16).map(|_| ((lcg(&mut seed) % 10000) as i32) - 5000).collect();
        let prow2: Vec<i32> = (0..16).map(|_| ((lcg(&mut seed) % 10000) as i32) - 5000).collect();
        let transformed: Vec<u8> = (0..L1).map(|_| (lcg(&mut seed) % 128) as u8).collect();
        let mut transformed_arr = [0u8; L1];
        transformed_arr.copy_from_slice(&transformed);
        let chunks: Vec<u16> = (0..40u16).map(|i| i * 5 % 256).collect();
        let fc0_c: Vec<i8> = (0..(L1 / 4) * 128).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let fc0_out: [i32; 32] =
            std::array::from_fn(|_| ((lcg(&mut seed) % 40000) as i32) - 20000);
        let fc1_w: Vec<i8> = (0..32 * 64).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let fc1_b: [i32; 32] =
            std::array::from_fn(|_| ((lcg(&mut seed) % 2000) as i32) - 1000);
        let fc2_w: Vec<i8> = (0..128).map(|_| (lcg(&mut seed) % 256) as i8).collect();
        let fc2_b = 321i32;
        let dot_in: Vec<u8> = (0..L1).map(|_| (lcg(&mut seed) % 128) as u8).collect();
        let dot_row: Vec<i8> = (0..L1).map(|_| (lcg(&mut seed) % 256) as i8).collect();

        let prev = backend();
        let backends = supported_backends();
        for b in backends {
            set_backend(b);
            // row add/sub
            let mut a = [0i16; L1];
            let mut c = [0i16; L1];
            a.copy_from_slice(&base);
            c.copy_from_slice(&base);
            add_i8_row(&mut a, &row1);
            add_i8_row_scalar(&mut c, &row1);
            assert_eq!(a, c, "add_i8_row backend {:?}", b);
            sub_i8_row(&mut a, &row2);
            sub_i8_row_scalar(&mut c, &row2);
            assert_eq!(a, c, "sub_i8_row backend {:?}", b);
            // transform
            for perspective in 0..2 {
                let mut o1 = [0u8; L1];
                let mut o2 = [0u8; L1];
                transform_perspective(&a, &mut o1, perspective);
                transform_perspective_scalar(&a, &mut o2, perspective * (L1 / 2));
                assert_eq!(o1, o2, "transform backend {:?}", b);
                let mut n1 = [0u16; L1];
                let mut n1l = 0usize;
                let mut n2 = [0u16; L1];
                let mut n2l = 0usize;
                transform_perspective_nnz(&a, &mut o1, perspective, &mut n1, &mut n1l);
                // scalar nnz
                let off = perspective * (L1 / 2);
                for j in 0..L1 / 2 {
                    let s0 = (a[j] as i32).clamp(0, 255);
                    let s1 = (a[j + L1 / 2] as i32).clamp(0, 255);
                    let v = ((s0 * s1) / 512) as u8;
                    o2[off + j] = v;
                    if v != 0 && n2l < L1 {
                        n2[n2l] = (off + j) as u16;
                        n2l += 1;
                    }
                }
                assert_eq!(o1, o2, "nnz out backend {:?}", b);
                assert_eq!(&n1[..n1l], &n2[..n2l], "nnz indices backend {:?}", b);
            }
            // dot
            for len in [64usize, 128, 1024] {
                assert_eq!(
                    dot_u8_i8(&dot_in[..len], &dot_row[..len], len),
                    dot_u8_i8_scalar(&dot_in[..len], &dot_row[..len], len),
                    "dot backend {:?} len {}", b, len
                );
            }
            // tiled rows
            let adds = [row1.as_ptr(), row2.as_ptr()];
            let subs = [row1.as_ptr()];
            let mut out1 = [0i16; L1];
            let mut out2 = [0i16; L1];
            apply_rows_tiled(&base.clone().try_into().unwrap(), &mut out1, &adds, &subs);
            out2.copy_from_slice(&base);
            for &r in &adds {
                for i in 0..L1 {
                    out2[i] = out2[i].wrapping_add(unsafe { *r.add(i) } as i16);
                }
            }
            for &r in &subs {
                for i in 0..L1 {
                    out2[i] = out2[i].wrapping_sub(unsafe { *r.add(i) } as i16);
                }
            }
            assert_eq!(out1, out2, "apply_rows_tiled backend {:?}", b);
            let mut p1 = psqt_base;
            let mut p2 = psqt_base;
            let padds = [prow1.as_ptr()];
            let psubs = [prow2.as_ptr()];
            apply_psqt_tiled(&psqt_base, &mut p1, &padds, &psubs);
            for &r in &padds {
                for i in 0..16 {
                    p2[i] = p2[i].wrapping_add(unsafe { *r.add(i) });
                }
            }
            for &r in &psubs {
                for i in 0..16 {
                    p2[i] = p2[i].wrapping_sub(unsafe { *r.add(i) });
                }
            }
            assert_eq!(p1, p2, "apply_psqt_tiled backend {:?}", b);
            let mut r1 = base.clone().try_into().unwrap();
            add_rows_inplace(&mut r1, &adds);
            let mut r2: [i16; L1] = base.clone().try_into().unwrap();
            for &r in &adds {
                for i in 0..L1 {
                    r2[i] = r2[i].wrapping_add(unsafe { *r.add(i) } as i16);
                }
            }
            assert_eq!(r1, r2, "add_rows_inplace backend {:?}", b);
            let mut q1 = psqt_base;
            add_psqt_inplace(&mut q1, &padds);
            let mut q2 = psqt_base;
            for &r in &padds {
                for i in 0..16 {
                    q2[i] = q2[i].wrapping_add(unsafe { *r.add(i) });
                }
            }
            assert_eq!(q1, q2, "add_psqt_inplace backend {:?}", b);
            let mut d1: [i16; L1] = base.clone().try_into().unwrap();
            apply_rows_delta_inplace(&mut d1, &adds, &subs);
            assert_eq!(d1, out2, "apply_rows_delta_inplace backend {:?}", b);
            let mut acc1 = base.clone().try_into().unwrap();
            let acc2: [i16; L1] = base.clone().try_into().unwrap();
            add_acc_into(&mut acc1, &acc2);
            for i in 0..L1 {
                assert_eq!(acc1[i], base[i].wrapping_add(base[i]), "add_acc backend {:?}", b);
            }
            let mut pp1 = psqt_base;
            let pp2 = psqt_base;
            add_psqt_into(&mut pp1, &pp2);
            for i in 0..16 {
                assert_eq!(pp1[i], psqt_base[i].wrapping_add(psqt_base[i]));
            }
            // fc0 sparse
            let mut f1 = [0i32; 32];
            let mut f2 = [0i32; 32];
            fc0_chunks_avx2(&fc0_c, &transformed_arr, &chunks, &mut f1);
            for &c in &chunks {
                let ci = c as usize;
                let base_off = ci * 128;
                let t = &transformed_arr[ci * 4..ci * 4 + 4];
                for j in 0..32 {
                    let w = &fc0_c[base_off + j * 4..base_off + j * 4 + 4];
                    f2[j] = f2[j].wrapping_add(
                        (t[0] as i32) * (w[0] as i32)
                            + (t[1] as i32) * (w[1] as i32)
                            + (t[2] as i32) * (w[2] as i32)
                            + (t[3] as i32) * (w[3] as i32),
                    );
                }
            }
            assert_eq!(f1, f2, "fc0 chunks backend {:?}", b);
            // fc1/fc2
            assert_eq!(
                propagate_fc1_fc2(&fc0_out, &fc1_w, &fc1_b, &fc2_w, fc2_b),
                propagate_fc1_fc2_scalar(&fc0_out, &fc1_w, &fc1_b, &fc2_w, fc2_b),
                "fc1/fc2 backend {:?}",
                b
            );
        }
        set_backend(prev);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn delta_fixed<const A: usize, const S: usize>(
    input: &[i16; L1],
    output: &mut [i16; L1],
    add: &[*const i8],
    sub: &[*const i8],
) {
    use std::arch::x86_64::*;
    for j in (0..L1).step_by(16) {
        let mut v = _mm256_loadu_si256(input.as_ptr().add(j).cast());
        for i in 0..A {
            v = _mm256_add_epi16(
                v,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(add[i].add(j).cast())),
            );
        }
        for i in 0..S {
            v = _mm256_sub_epi16(
                v,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(sub[i].add(j).cast())),
            );
        }
        _mm256_storeu_si256(output.as_mut_ptr().add(j).cast(), v);
    }
}

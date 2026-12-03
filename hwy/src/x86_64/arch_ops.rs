// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Safe wrappers around `unsafe` x86_64 SIMD pointer load/store intrinsics.

#![allow(unsafe_code)]
#![allow(dead_code)]
// Clippy treats safe `#[target_feature]` functions as requiring `# Safety` docs.
#![allow(clippy::missing_safety_doc)]

use std::arch::x86_64::{
    self as arch, __m128, __m128d, __m128i, __m256, __m256d, __m256i, __m512, __m512d, __m512i,
};

#[inline]
#[target_feature(enable = "sse")]
pub fn _mm_loadu_ps(mem_addr: &[f32; 4]) -> __m128 {
    // SAFETY: `mem_addr` is valid for 4 `f32`s and `_mm_loadu_ps` supports unaligned loads.
    unsafe { arch::_mm_loadu_ps(mem_addr.as_ptr()) }
}

#[inline]
#[target_feature(enable = "sse")]
pub fn _mm_storeu_ps(mem_addr: &mut [f32; 4], a: __m128) {
    // SAFETY: `mem_addr` is valid for 4 `f32`s and `_mm_storeu_ps` supports unaligned stores.
    unsafe { arch::_mm_storeu_ps(mem_addr.as_mut_ptr(), a) }
}

#[inline]
#[target_feature(enable = "sse2")]
pub fn _mm_loadu_pd(mem_addr: &[f64; 2]) -> __m128d {
    // SAFETY: `mem_addr` is valid for 2 `f64`s and `_mm_loadu_pd` supports unaligned loads.
    unsafe { arch::_mm_loadu_pd(mem_addr.as_ptr()) }
}

#[inline]
#[target_feature(enable = "sse2")]
pub fn _mm_storeu_pd(mem_addr: &mut [f64; 2], a: __m128d) {
    // SAFETY: `mem_addr` is valid for 2 `f64`s and `_mm_storeu_pd` supports unaligned stores.
    unsafe { arch::_mm_storeu_pd(mem_addr.as_mut_ptr(), a) }
}

#[inline]
#[target_feature(enable = "avx")]
pub fn _mm256_loadu_ps(mem_addr: &[f32; 8]) -> __m256 {
    // SAFETY: `mem_addr` is valid for 8 `f32`s and `_mm256_loadu_ps` supports unaligned loads.
    unsafe { arch::_mm256_loadu_ps(mem_addr.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx")]
pub fn _mm256_storeu_ps(mem_addr: &mut [f32; 8], a: __m256) {
    // SAFETY: `mem_addr` is valid for 8 `f32`s and `_mm256_storeu_ps` supports unaligned stores.
    unsafe { arch::_mm256_storeu_ps(mem_addr.as_mut_ptr(), a) }
}

#[inline]
#[target_feature(enable = "avx")]
pub fn _mm256_loadu_pd(mem_addr: &[f64; 4]) -> __m256d {
    // SAFETY: `mem_addr` is valid for 4 `f64`s and `_mm256_loadu_pd` supports unaligned loads.
    unsafe { arch::_mm256_loadu_pd(mem_addr.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx")]
pub fn _mm256_storeu_pd(mem_addr: &mut [f64; 4], a: __m256d) {
    // SAFETY: `mem_addr` is valid for 4 `f64`s and `_mm256_storeu_pd` supports unaligned stores.
    unsafe { arch::_mm256_storeu_pd(mem_addr.as_mut_ptr(), a) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub fn _mm512_loadu_ps(mem_addr: &[f32; 16]) -> __m512 {
    // SAFETY: `mem_addr` is valid for 16 `f32`s and `_mm512_loadu_ps` supports unaligned loads.
    unsafe { arch::_mm512_loadu_ps(mem_addr.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub fn _mm512_storeu_ps(mem_addr: &mut [f32; 16], a: __m512) {
    // SAFETY: `mem_addr` is valid for 16 `f32`s and `_mm512_storeu_ps` supports unaligned stores.
    unsafe { arch::_mm512_storeu_ps(mem_addr.as_mut_ptr(), a) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub fn _mm512_loadu_pd(mem_addr: &[f64; 8]) -> __m512d {
    // SAFETY: `mem_addr` is valid for 8 `f64`s and `_mm512_loadu_pd` supports unaligned loads.
    unsafe { arch::_mm512_loadu_pd(mem_addr.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub fn _mm512_storeu_pd(mem_addr: &mut [f64; 8], a: __m512d) {
    // SAFETY: `mem_addr` is valid for 8 `f64`s and `_mm512_storeu_pd` supports unaligned stores.
    unsafe { arch::_mm512_storeu_pd(mem_addr.as_mut_ptr(), a) }
}

macro_rules! x86_si_load_store {
    (
        feature = $feat:literal,
        vec = $vec:ty,
        bytes = $bytes:expr,
        load_intrinsic = $load_intrinsic:ident,
        store_intrinsic = $store_intrinsic:ident,
        $(($load_fn:ident, $store_fn:ident, [$elem:ty; $len:expr])),* $(,)?
    ) => {
        $(
            #[inline]
            #[target_feature(enable = $feat)]
            pub fn $load_fn(mem_addr: &[$elem; $len]) -> $vec {
                const { assert!(std::mem::size_of::<[$elem; $len]>() == $bytes); }
                // SAFETY: `mem_addr` is a fixed-size primitive array of `$bytes` bytes and
                // the target intrinsic supports unaligned loads.
                unsafe { arch::$load_intrinsic(mem_addr.as_ptr().cast()) }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub fn $store_fn(mem_addr: &mut [$elem; $len], a: $vec) {
                const { assert!(std::mem::size_of::<[$elem; $len]>() == $bytes); }
                // SAFETY: `mem_addr` is a fixed-size primitive array of `$bytes` bytes and
                // the target intrinsic supports unaligned stores.
                unsafe { arch::$store_intrinsic(mem_addr.as_mut_ptr().cast(), a) }
            }
        )*
    };
}

x86_si_load_store!(
    feature = "sse2",
    vec = __m128i,
    bytes = 16,
    load_intrinsic = _mm_loadu_si128,
    store_intrinsic = _mm_storeu_si128,
    (_mm_loadu_si128_u8, _mm_storeu_si128_u8, [u8; 16]),
    (_mm_loadu_si128_i8, _mm_storeu_si128_i8, [i8; 16]),
    (_mm_loadu_si128_u16, _mm_storeu_si128_u16, [u16; 8]),
    (_mm_loadu_si128_i16, _mm_storeu_si128_i16, [i16; 8]),
    (_mm_loadu_si128_u32, _mm_storeu_si128_u32, [u32; 4]),
    (_mm_loadu_si128_i32, _mm_storeu_si128_i32, [i32; 4]),
    (_mm_loadu_si128_u64, _mm_storeu_si128_u64, [u64; 2]),
    (_mm_loadu_si128_i64, _mm_storeu_si128_i64, [i64; 2]),
);

x86_si_load_store!(
    feature = "sse2",
    vec = __m128i,
    bytes = 8,
    load_intrinsic = _mm_loadu_si64,
    store_intrinsic = _mm_storeu_si64,
    (_mm_loadu_si64_u8, _mm_storeu_si64_u8, [u8; 8]),
    (_mm_loadu_si64_i8, _mm_storeu_si64_i8, [i8; 8]),
    (_mm_loadu_si64_u16, _mm_storeu_si64_u16, [u16; 4]),
    (_mm_loadu_si64_i16, _mm_storeu_si64_i16, [i16; 4]),
    (_mm_loadu_si64_u32, _mm_storeu_si64_u32, [u32; 2]),
    (_mm_loadu_si64_i32, _mm_storeu_si64_i32, [i32; 2]),
    (_mm_loadu_si64_u64, _mm_storeu_si64_u64, [u64; 1]),
    (_mm_loadu_si64_i64, _mm_storeu_si64_i64, [i64; 1]),
);

x86_si_load_store!(
    feature = "sse2",
    vec = __m128i,
    bytes = 4,
    load_intrinsic = _mm_loadu_si32,
    store_intrinsic = _mm_storeu_si32,
    (_mm_loadu_si32_u8, _mm_storeu_si32_u8, [u8; 4]),
    (_mm_loadu_si32_i8, _mm_storeu_si32_i8, [i8; 4]),
    (_mm_loadu_si32_u16, _mm_storeu_si32_u16, [u16; 2]),
    (_mm_loadu_si32_i16, _mm_storeu_si32_i16, [i16; 2]),
    (_mm_loadu_si32_u32, _mm_storeu_si32_u32, [u32; 1]),
    (_mm_loadu_si32_i32, _mm_storeu_si32_i32, [i32; 1]),
);

x86_si_load_store!(
    feature = "sse2",
    vec = __m128i,
    bytes = 2,
    load_intrinsic = _mm_loadu_si16,
    store_intrinsic = _mm_storeu_si16,
    (_mm_loadu_si16_u8, _mm_storeu_si16_u8, [u8; 2]),
    (_mm_loadu_si16_i8, _mm_storeu_si16_i8, [i8; 2]),
    (_mm_loadu_si16_u16, _mm_storeu_si16_u16, [u16; 1]),
    (_mm_loadu_si16_i16, _mm_storeu_si16_i16, [i16; 1]),
);

x86_si_load_store!(
    feature = "avx",
    vec = __m256i,
    bytes = 32,
    load_intrinsic = _mm256_loadu_si256,
    store_intrinsic = _mm256_storeu_si256,
    (_mm256_loadu_si256_u8, _mm256_storeu_si256_u8, [u8; 32]),
    (_mm256_loadu_si256_i8, _mm256_storeu_si256_i8, [i8; 32]),
    (_mm256_loadu_si256_u16, _mm256_storeu_si256_u16, [u16; 16]),
    (_mm256_loadu_si256_i16, _mm256_storeu_si256_i16, [i16; 16]),
    (_mm256_loadu_si256_u32, _mm256_storeu_si256_u32, [u32; 8]),
    (_mm256_loadu_si256_i32, _mm256_storeu_si256_i32, [i32; 8]),
    (_mm256_loadu_si256_u64, _mm256_storeu_si256_u64, [u64; 4]),
    (_mm256_loadu_si256_i64, _mm256_storeu_si256_i64, [i64; 4]),
);

x86_si_load_store!(
    feature = "avx512f",
    vec = __m512i,
    bytes = 64,
    load_intrinsic = _mm512_loadu_si512,
    store_intrinsic = _mm512_storeu_si512,
    (_mm512_loadu_si512_u8, _mm512_storeu_si512_u8, [u8; 64]),
    (_mm512_loadu_si512_i8, _mm512_storeu_si512_i8, [i8; 64]),
    (_mm512_loadu_si512_u16, _mm512_storeu_si512_u16, [u16; 32]),
    (_mm512_loadu_si512_i16, _mm512_storeu_si512_i16, [i16; 32]),
    (_mm512_loadu_si512_u32, _mm512_storeu_si512_u32, [u32; 16]),
    (_mm512_loadu_si512_i32, _mm512_storeu_si512_i32, [i32; 16]),
    (_mm512_loadu_si512_u64, _mm512_storeu_si512_u64, [u64; 8]),
    (_mm512_loadu_si512_i64, _mm512_storeu_si512_i64, [i64; 8]),
);

#[inline]
#[target_feature(enable = "avx")]
pub fn _mm256_loadu2_m128i_u8(lo: &[u8; 16], hi: &[u8; 16]) -> __m256i {
    arch::_mm256_set_m128i(_mm_loadu_si128_u8(hi), _mm_loadu_si128_u8(lo))
}

#[inline]
#[target_feature(enable = "avx512vbmi2")]
pub fn _mm512_mask_expandloadu_epi8_u8(base: __m512i, k: u64, mem: &[u8; 64]) -> __m512i {
    // SAFETY: `mem` is a 64-byte array, so every possible byte lane read by
    // `_mm512_mask_expandloadu_epi8` falls within `mem`'s readable bounds, and `avx512vbmi2` is
    // enabled.
    unsafe { arch::_mm512_mask_expandloadu_epi8(base, k, mem.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512vbmi2")]
pub fn _mm512_maskz_expandloadu_epi8_u8(k: u64, mem: &[u8; 64]) -> __m512i {
    // SAFETY: `mem` is a 64-byte array, so every possible byte lane read by
    // `_mm512_maskz_expandloadu_epi8` falls within `mem`'s readable bounds, and `avx512vbmi2` is
    // enabled.
    unsafe { arch::_mm512_maskz_expandloadu_epi8(k, mem.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "sse")]
pub fn prefetch_t0<T: ?Sized>(r: &T) {
    #[cfg(miri)]
    let _ = r;
    #[cfg(not(miri))]
    {
        let base = (r as *const T).cast::<i8>();
        for i in (0..core::mem::size_of_val(r)).step_by(64) {
            arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(base.wrapping_add(i));
        }
    }
}

#[inline]
#[target_feature(enable = "sse")]
pub fn prefetch_et0<T: ?Sized>(r: &T) {
    #[cfg(miri)]
    let _ = r;
    #[cfg(not(miri))]
    {
        let base = (r as *const T).cast::<i8>();
        for i in (0..core::mem::size_of_val(r)).step_by(64) {
            arch::_mm_prefetch::<{ arch::_MM_HINT_ET0 }>(base.wrapping_add(i));
        }
    }
}

#[inline]
#[target_feature(enable = "sse4.2,popcnt")]
fn u8_compress_bits_128_sse42(v: __m128i, bits: u32, dest: &mut [u8; 16]) -> usize {
    let lut_lo = &crate::generic_ops::COMPRESS_LUT8;
    let lut_hi = &crate::generic_ops::COMPRESS_LUT8_HI;
    let b0 = (bits & 0xFF) as usize;
    let b1 = ((bits >> 8) & 0xFF) as usize;
    let c0 = arch::_mm_shuffle_epi8(v, _mm_loadu_si64_u8(&lut_lo[b0]));
    _mm_storeu_si64_u8((&mut dest[..8]).try_into().unwrap(), c0);
    let out0 = (b0.count_ones() as usize).min(8);
    let c1 = arch::_mm_shuffle_epi8(v, _mm_loadu_si64_u8(&lut_hi[b1]));
    _mm_storeu_si64_u8((&mut dest[out0..out0 + 8]).try_into().unwrap(), c1);
    out0 + b1.count_ones() as usize
}

#[inline]
#[target_feature(enable = "sse4.2,popcnt")]
pub fn u8_compress_store_sse42(v: __m128i, mask: __m128i, dest: &mut [u8; 16]) -> usize {
    let bits = arch::_mm_movemask_epi8(mask) as u32;
    u8_compress_bits_128_sse42(v, bits, dest)
}

#[inline]
#[target_feature(enable = "sse4.2,popcnt")]
pub fn u8_partition_store_sse42(
    v: __m128i,
    mask: __m128i,
    left: &mut [u8; 16],
    right: &mut [u8; 16],
) -> (usize, usize) {
    let bits = arch::_mm_movemask_epi8(mask) as u32;
    let nl = u8_compress_bits_128_sse42(v, bits, left);
    let _ = u8_compress_bits_128_sse42(v, !bits, right);
    (nl, 16 - nl)
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
fn u8_compress_halves_256_avx2(lo: __m128i, hi: __m128i, bits: u32, dest: &mut [u8; 32]) -> usize {
    let lut_lo = &crate::generic_ops::COMPRESS_LUT8;
    let lut_hi = &crate::generic_ops::COMPRESS_LUT8_HI;
    let b0 = (bits & 0xFF) as usize;
    let b1 = ((bits >> 8) & 0xFF) as usize;
    let b2 = ((bits >> 16) & 0xFF) as usize;
    let b3 = ((bits >> 24) & 0xFF) as usize;
    let c0 = arch::_mm_shuffle_epi8(lo, _mm_loadu_si64_u8(&lut_lo[b0]));
    _mm_storeu_si64_u8((&mut dest[..8]).try_into().unwrap(), c0);
    let p1 = (b0.count_ones() as usize).min(8);
    let c1 = arch::_mm_shuffle_epi8(lo, _mm_loadu_si64_u8(&lut_hi[b1]));
    _mm_storeu_si64_u8((&mut dest[p1..p1 + 8]).try_into().unwrap(), c1);
    let p2 = (p1 + b1.count_ones() as usize).min(16);
    let c2 = arch::_mm_shuffle_epi8(hi, _mm_loadu_si64_u8(&lut_lo[b2]));
    _mm_storeu_si64_u8((&mut dest[p2..p2 + 8]).try_into().unwrap(), c2);
    let p3 = (p2 + b2.count_ones() as usize).min(24);
    let c3 = arch::_mm_shuffle_epi8(hi, _mm_loadu_si64_u8(&lut_hi[b3]));
    _mm_storeu_si64_u8((&mut dest[p3..p3 + 8]).try_into().unwrap(), c3);
    p3 + b3.count_ones() as usize
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
pub fn u8_compress_store_avx2(v: __m256i, mask: __m256i, dest: &mut [u8; 32]) -> usize {
    let bits = arch::_mm256_movemask_epi8(mask) as u32;
    let lo = arch::_mm256_castsi256_si128(v);
    let hi = arch::_mm256_extracti128_si256::<1>(v);
    u8_compress_halves_256_avx2(lo, hi, bits, dest)
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
pub fn u8_partition_store_avx2(
    v: __m256i,
    mask: __m256i,
    left: &mut [u8; 32],
    right: &mut [u8; 32],
) -> (usize, usize) {
    let bits = arch::_mm256_movemask_epi8(mask) as u32;
    let lo = arch::_mm256_castsi256_si128(v);
    let hi = arch::_mm256_extracti128_si256::<1>(v);
    let nl = u8_compress_halves_256_avx2(lo, hi, bits, left);
    let _ = u8_compress_halves_256_avx2(lo, hi, !bits, right);
    (nl, 32 - nl)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt")]
pub fn u8_partition_store_avx512(
    v: __m512i,
    mask: u64,
    left: &mut [u8; 64],
    right: &mut [u8; 64],
) -> (usize, usize) {
    let comp_l = arch::_mm512_maskz_compress_epi8(mask, v);
    let comp_r = arch::_mm512_maskz_compress_epi8(!mask, v);
    _mm512_storeu_si512_u8(left, comp_l);
    _mm512_storeu_si512_u8(right, comp_r);
    let nl = mask.count_ones() as usize;
    (nl, 64 - nl)
}

/// Outlined scalar `popcnt` byte-slice popcount isolated from SIMD target features to prevent
/// LLVM auto-vectorization (`vpgatherdq` / AVX2 `vpshufb+vpsadbw`).
#[inline(never)]
#[target_feature(enable = "popcnt")]
pub fn popcount_bytes_popcnt(slice: &[u8]) -> usize {
    crate::generic_ops::popcount_bytes_generic(slice)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vpopcntdq,bmi2")]
fn maskz_loadu_epi8_lt64(slice: &[u8]) -> __m512i {
    debug_assert!(!slice.is_empty() && slice.len() < 64);
    #[cfg(miri)]
    {
        let mut buf = [0u8; 64];
        buf[..slice.len()].copy_from_slice(slice);
        _mm512_loadu_si512_u8(&buf)
    }
    #[cfg(not(miri))]
    {
        let mask = (1u64 << slice.len()) - 1;
        // SAFETY: `1 <= slice.len() < 64`, so `mask` sets bits exclusively for `0..slice.len()`,
        // and `_mm512_maskz_loadu_epi8` only reads from addresses whose mask bit is `1`, all
        // within `slice`. Target features including `avx512bw` are active on this function.
        unsafe { arch::_mm512_maskz_loadu_epi8(mask, slice.as_ptr().cast()) }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vpopcntdq,bmi2")]
pub fn bytes_popcount_avx512(slice: &[u8]) -> usize {
    if slice.is_empty() {
        return 0;
    }
    if slice.len() < 64 {
        let v = maskz_loadu_epi8_lt64(slice);
        return arch::_mm512_reduce_add_epi64(arch::_mm512_popcnt_epi64(v)) as usize;
    }
    let (quads, after256) = slice.as_chunks::<256>();
    let mut a0 = arch::_mm512_setzero_si512();
    if !quads.is_empty() {
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        for q in quads {
            let (lanes, _) = q.as_chunks::<64>();
            a0 = arch::_mm512_add_epi64(
                a0,
                arch::_mm512_popcnt_epi64(_mm512_loadu_si512_u8(&lanes[0])),
            );
            a1 = arch::_mm512_add_epi64(
                a1,
                arch::_mm512_popcnt_epi64(_mm512_loadu_si512_u8(&lanes[1])),
            );
            a2 = arch::_mm512_add_epi64(
                a2,
                arch::_mm512_popcnt_epi64(_mm512_loadu_si512_u8(&lanes[2])),
            );
            a3 = arch::_mm512_add_epi64(
                a3,
                arch::_mm512_popcnt_epi64(_mm512_loadu_si512_u8(&lanes[3])),
            );
        }
        a0 = arch::_mm512_add_epi64(
            arch::_mm512_add_epi64(a0, a1),
            arch::_mm512_add_epi64(a2, a3),
        );
    }
    let (chunks64, rem) = after256.as_chunks::<64>();
    for ch in chunks64 {
        a0 = arch::_mm512_add_epi64(a0, arch::_mm512_popcnt_epi64(_mm512_loadu_si512_u8(ch)));
    }
    if !rem.is_empty() {
        let v = maskz_loadu_epi8_lt64(rem);
        a0 = arch::_mm512_add_epi64(a0, arch::_mm512_popcnt_epi64(v));
    }
    arch::_mm512_reduce_add_epi64(a0) as usize
}

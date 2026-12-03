// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Safe wrappers around `unsafe` AArch64 NEON pointer load/store intrinsics and inline assembly.

#![allow(unsafe_code)]
#![allow(dead_code)]
// Clippy treats safe `#[target_feature]` functions as requiring `# Safety` docs.
#![allow(clippy::missing_safety_doc)]

use std::arch::aarch64::{self as arch, *};

macro_rules! neon_load {
    ($($fn_name:ident(&[$elem:ty; $len:literal]) -> $ret:ty),* $(,)?) => {
        $(
            #[inline]
            #[target_feature(enable = "neon")]
            pub fn $fn_name(from: &[$elem; $len]) -> $ret {
                // SAFETY: `from` is valid for reads of `$len` elements (`vld*` allows unaligned addresses), and `neon` is enabled.
                unsafe { arch::$fn_name(from.as_ptr()) }
            }
        )*
    };
}

macro_rules! neon_store {
    ($($fn_name:ident(&mut [$elem:ty; $len:literal], $val_ty:ty)),* $(,)?) => {
        $(
            #[inline]
            #[target_feature(enable = "neon")]
            pub fn $fn_name(into: &mut [$elem; $len], val: $val_ty) {
                // SAFETY: `into` is valid for writes of `$len` elements (`vst*` allows unaligned addresses), and `neon` is enabled.
                unsafe { arch::$fn_name(into.as_mut_ptr(), val) }
            }
        )*
    };
}

neon_load!(
    vld1_u8(&[u8; 8]) -> uint8x8_t,
    vld1_s8(&[i8; 8]) -> int8x8_t,
    vld1_u16(&[u16; 4]) -> uint16x4_t,
    vld1_s16(&[i16; 4]) -> int16x4_t,
    vld1_u32(&[u32; 2]) -> uint32x2_t,
    vld1_s32(&[i32; 2]) -> int32x2_t,
    vld1_f32(&[f32; 2]) -> float32x2_t,
    vld1q_f32(&[f32; 4]) -> float32x4_t,
    vld1q_f64(&[f64; 2]) -> float64x2_t,
    vld1q_s8(&[i8; 16]) -> int8x16_t,
    vld1q_u8(&[u8; 16]) -> uint8x16_t,
    vld1q_s16(&[i16; 8]) -> int16x8_t,
    vld1q_u16(&[u16; 8]) -> uint16x8_t,
    vld1q_s32(&[i32; 4]) -> int32x4_t,
    vld1q_u32(&[u32; 4]) -> uint32x4_t,
    vld1q_s64(&[i64; 2]) -> int64x2_t,
    vld1q_u64(&[u64; 2]) -> uint64x2_t,
    vld2q_f32(&[f32; 8]) -> float32x4x2_t,
    vld3q_f32(&[f32; 12]) -> float32x4x3_t,
    vld4q_f32(&[f32; 16]) -> float32x4x4_t,
    vld2q_f64(&[f64; 4]) -> float64x2x2_t,
    vld3q_f64(&[f64; 6]) -> float64x2x3_t,
    vld4q_f64(&[f64; 8]) -> float64x2x4_t,
    vld2q_s8(&[i8; 32]) -> int8x16x2_t,
    vld3q_s8(&[i8; 48]) -> int8x16x3_t,
    vld4q_s8(&[i8; 64]) -> int8x16x4_t,
    vld2q_u8(&[u8; 32]) -> uint8x16x2_t,
    vld3q_u8(&[u8; 48]) -> uint8x16x3_t,
    vld4q_u8(&[u8; 64]) -> uint8x16x4_t,
    vld2q_s16(&[i16; 16]) -> int16x8x2_t,
    vld3q_s16(&[i16; 24]) -> int16x8x3_t,
    vld4q_s16(&[i16; 32]) -> int16x8x4_t,
    vld2q_u16(&[u16; 16]) -> uint16x8x2_t,
    vld3q_u16(&[u16; 24]) -> uint16x8x3_t,
    vld4q_u16(&[u16; 32]) -> uint16x8x4_t,
    vld2q_s32(&[i32; 8]) -> int32x4x2_t,
    vld3q_s32(&[i32; 12]) -> int32x4x3_t,
    vld4q_s32(&[i32; 16]) -> int32x4x4_t,
    vld2q_u32(&[u32; 8]) -> uint32x4x2_t,
    vld3q_u32(&[u32; 12]) -> uint32x4x3_t,
    vld4q_u32(&[u32; 16]) -> uint32x4x4_t,
    vld2q_s64(&[i64; 4]) -> int64x2x2_t,
    vld3q_s64(&[i64; 6]) -> int64x2x3_t,
    vld4q_s64(&[i64; 8]) -> int64x2x4_t,
    vld2q_u64(&[u64; 4]) -> uint64x2x2_t,
    vld3q_u64(&[u64; 6]) -> uint64x2x3_t,
    vld4q_u64(&[u64; 8]) -> uint64x2x4_t,
);

neon_store!(
    vst1_u8(&mut [u8; 8], uint8x8_t),
    vst1_s8(&mut [i8; 8], int8x8_t),
    vst1_u16(&mut [u16; 4], uint16x4_t),
    vst1_s16(&mut [i16; 4], int16x4_t),
    vst1_u32(&mut [u32; 2], uint32x2_t),
    vst1_s32(&mut [i32; 2], int32x2_t),
    vst1_f32(&mut [f32; 2], float32x2_t),
    vst1q_f32(&mut [f32; 4], float32x4_t),
    vst1q_f64(&mut [f64; 2], float64x2_t),
    vst1q_s8(&mut [i8; 16], int8x16_t),
    vst1q_u8(&mut [u8; 16], uint8x16_t),
    vst1q_s16(&mut [i16; 8], int16x8_t),
    vst1q_u16(&mut [u16; 8], uint16x8_t),
    vst1q_s32(&mut [i32; 4], int32x4_t),
    vst1q_u32(&mut [u32; 4], uint32x4_t),
    vst1q_s64(&mut [i64; 2], int64x2_t),
    vst1q_u64(&mut [u64; 2], uint64x2_t),
    vst2q_f32(&mut [f32; 8], float32x4x2_t),
    vst3q_f32(&mut [f32; 12], float32x4x3_t),
    vst4q_f32(&mut [f32; 16], float32x4x4_t),
    vst2q_f64(&mut [f64; 4], float64x2x2_t),
    vst3q_f64(&mut [f64; 6], float64x2x3_t),
    vst4q_f64(&mut [f64; 8], float64x2x4_t),
    vst2q_s8(&mut [i8; 32], int8x16x2_t),
    vst3q_s8(&mut [i8; 48], int8x16x3_t),
    vst4q_s8(&mut [i8; 64], int8x16x4_t),
    vst2q_u8(&mut [u8; 32], uint8x16x2_t),
    vst3q_u8(&mut [u8; 48], uint8x16x3_t),
    vst4q_u8(&mut [u8; 64], uint8x16x4_t),
    vst2q_s16(&mut [i16; 16], int16x8x2_t),
    vst3q_s16(&mut [i16; 24], int16x8x3_t),
    vst4q_s16(&mut [i16; 32], int16x8x4_t),
    vst2q_u16(&mut [u16; 16], uint16x8x2_t),
    vst3q_u16(&mut [u16; 24], uint16x8x3_t),
    vst4q_u16(&mut [u16; 32], uint16x8x4_t),
    vst2q_s32(&mut [i32; 8], int32x4x2_t),
    vst3q_s32(&mut [i32; 12], int32x4x3_t),
    vst4q_s32(&mut [i32; 16], int32x4x4_t),
    vst2q_u32(&mut [u32; 8], uint32x4x2_t),
    vst3q_u32(&mut [u32; 12], uint32x4x3_t),
    vst4q_u32(&mut [u32; 16], uint32x4x4_t),
    vst2q_s64(&mut [i64; 4], int64x2x2_t),
    vst3q_s64(&mut [i64; 6], int64x2x3_t),
    vst4q_s64(&mut [i64; 8], int64x2x4_t),
    vst2q_u64(&mut [u64; 4], uint64x2x2_t),
    vst3q_u64(&mut [u64; 6], uint64x2x3_t),
    vst4q_u64(&mut [u64; 8], uint64x2x4_t),
);

/// Converts 4 IEEE 754 `f16` bit patterns into `f32` lanes using baseline AArch64 `fcvtl`.
#[inline]
#[target_feature(enable = "neon")]
pub fn fcvtl_f32_f16(f16_bits: uint16x4_t) -> float32x4_t {
    let mut result: float32x4_t;
    // SAFETY: `fcvtl` is part of baseline AArch64 NEON (ARMv8.0-A).
    unsafe {
        std::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) f16_bits,
            out = lateout(vreg) result,
            options(pure, nomem, nostack),
        );
    }
    result
}

/// Converts 4 `f32` lanes into IEEE 754 `f16` bit patterns using baseline AArch64 `fcvtn`.
#[inline]
#[target_feature(enable = "neon")]
pub fn fcvtn_f16_f32(f32_vals: float32x4_t) -> uint16x4_t {
    let mut f16_bits: uint16x4_t;
    // SAFETY: `fcvtn` is part of baseline AArch64 NEON (ARMv8.0-A).
    unsafe {
        std::arch::asm!(
            "fcvtn {out:v}.4h, {inp:v}.4s",
            inp = in(vreg) f32_vals,
            out = lateout(vreg) f16_bits,
            options(pure, nomem, nostack),
        );
    }
    f16_bits
}

#[inline]
#[target_feature(enable = "neon")]
pub fn prefetch_t0<T: ?Sized>(r: &T) {
    #[cfg(miri)]
    let _ = r;
    #[cfg(not(miri))]
    {
        let base = (r as *const T).cast::<u8>();
        for i in (0..core::mem::size_of_val(r)).step_by(64) {
            let p = base.wrapping_add(i);
            // SAFETY: `prfm` is a non-faulting cache hint that preserves architectural state.
            unsafe {
                core::arch::asm!(
                    "prfm pldl1keep, [{p}]",
                    p = in(reg) p,
                    options(nostack, preserves_flags, readonly),
                );
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn prefetch_et0<T: ?Sized>(r: &T) {
    #[cfg(miri)]
    let _ = r;
    #[cfg(not(miri))]
    {
        let base = (r as *const T).cast::<u8>();
        for i in (0..core::mem::size_of_val(r)).step_by(64) {
            let p = base.wrapping_add(i);
            // SAFETY: `prfm` is a non-faulting cache hint that preserves architectural state.
            unsafe {
                core::arch::asm!(
                    "prfm pstl1keep, [{p}]",
                    p = in(reg) p,
                    options(nostack, preserves_flags, readonly),
                );
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn u8_compress_parts_neon(v: uint8x16_t, b0: usize, b1: usize, dest: &mut [u8; 16]) -> usize {
    let lut_lo = &crate::generic_ops::COMPRESS_LUT8;
    let lut_hi = &crate::generic_ops::COMPRESS_LUT8_HI;
    let c0 = arch::vqtbl1_u8(v, vld1_u8(&lut_lo[b0]));
    vst1_u8((&mut dest[..8]).try_into().unwrap(), c0);
    let out0 = (b0.count_ones() as usize).min(8);
    let c1 = arch::vqtbl1_u8(v, vld1_u8(&lut_hi[b1]));
    vst1_u8((&mut dest[out0..out0 + 8]).try_into().unwrap(), c1);
    out0 + b1.count_ones() as usize
}

#[inline]
#[target_feature(enable = "neon")]
pub fn u8_compress_store_neon(v: uint8x16_t, mask: uint8x16_t, dest: &mut [u8; 16]) -> usize {
    let bits = arch::vandq_u8(
        mask,
        vld1q_u8(&[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]),
    );
    let b0 = arch::vaddv_u8(arch::vget_low_u8(bits)) as usize;
    let b1 = arch::vaddv_u8(arch::vget_high_u8(bits)) as usize;
    u8_compress_parts_neon(v, b0, b1, dest)
}

#[inline]
#[target_feature(enable = "neon")]
pub fn u8_partition_store_neon(
    v: uint8x16_t,
    mask: uint8x16_t,
    left: &mut [u8; 16],
    right: &mut [u8; 16],
) -> (usize, usize) {
    let bits = arch::vandq_u8(
        mask,
        vld1q_u8(&[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]),
    );
    let b0 = arch::vaddv_u8(arch::vget_low_u8(bits)) as usize;
    let b1 = arch::vaddv_u8(arch::vget_high_u8(bits)) as usize;
    let nl = u8_compress_parts_neon(v, b0, b1, left);
    let _ = u8_compress_parts_neon(v, b0 ^ 0xFF, b1 ^ 0xFF, right);
    (nl, 16 - nl)
}

#[inline]
#[target_feature(enable = "neon")]
pub fn neon_mask8_to_bitmask_x4(
    m0: uint8x16_t,
    m1: uint8x16_t,
    m2: uint8x16_t,
    m3: uint8x16_t,
) -> u64 {
    let w = vld1q_u8(&[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]);
    let a0 = arch::vandq_u8(m0, w);
    let a1 = arch::vandq_u8(m1, w);
    let a2 = arch::vandq_u8(m2, w);
    let a3 = arch::vandq_u8(m3, w);
    let p0 = arch::vpaddq_u8(a0, a1);
    let p1 = arch::vpaddq_u8(a2, a3);
    let q = arch::vpaddq_u8(p0, p1);
    let r = arch::vpaddq_u8(q, q);
    arch::vgetq_lane_u64::<0>(arch::vreinterpretq_u64_u8(r))
}

// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Safe wrappers around hardware AES-NI / VAES / ARMv8-AES instructions and portable AES-128
//! helpers.

use std::ops::{BitXor, BitXorAssign};

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

#[inline(always)]
const fn xtime(x: u8) -> u8 {
    (x << 1) ^ (0x1B & (0u8.wrapping_sub(x >> 7)))
}

#[inline(always)]
fn aes_round_sw(s: &[u8; 16], key: &[u8; 16], mix_columns: bool) -> [u8; 16] {
    let sb = [
        AES_SBOX[s[0] as usize],
        AES_SBOX[s[5] as usize],
        AES_SBOX[s[10] as usize],
        AES_SBOX[s[15] as usize],
        AES_SBOX[s[4] as usize],
        AES_SBOX[s[9] as usize],
        AES_SBOX[s[14] as usize],
        AES_SBOX[s[3] as usize],
        AES_SBOX[s[8] as usize],
        AES_SBOX[s[13] as usize],
        AES_SBOX[s[2] as usize],
        AES_SBOX[s[7] as usize],
        AES_SBOX[s[12] as usize],
        AES_SBOX[s[1] as usize],
        AES_SBOX[s[6] as usize],
        AES_SBOX[s[11] as usize],
    ];
    let mut out = [0u8; 16];
    if mix_columns {
        for c in 0..4 {
            let b = c * 4;
            let (a0, a1, a2, a3) = (sb[b], sb[b + 1], sb[b + 2], sb[b + 3]);
            let t = a0 ^ a1 ^ a2 ^ a3;
            out[b] = a0 ^ t ^ xtime(a0 ^ a1) ^ key[b];
            out[b + 1] = a1 ^ t ^ xtime(a1 ^ a2) ^ key[b + 1];
            out[b + 2] = a2 ^ t ^ xtime(a2 ^ a3) ^ key[b + 2];
            out[b + 3] = a3 ^ t ^ xtime(a3 ^ a0) ^ key[b + 3];
        }
    } else {
        for i in 0..16 {
            out[i] = sb[i] ^ key[i];
        }
    }
    out
}

/// Portable software equivalent of one `AESENC` round (`MixColumns(ShiftRows(SubBytes(state))) ^
/// key`).
#[inline(always)]
pub fn aesenc_sw(state: &[u8; 16], round_key: &[u8; 16]) -> [u8; 16] {
    aes_round_sw(state, round_key, true)
}

/// Portable software equivalent of `AESENCLAST` (`ShiftRows(SubBytes(state)) ^ key`).
#[inline(always)]
pub fn aesenclast_sw(state: &[u8; 16], round_key: &[u8; 16]) -> [u8; 16] {
    aes_round_sw(state, round_key, false)
}

/// Portable AES-128 key schedule expansion for `1..=11` round keys.
pub fn expand_aes128_keys_sw(raw_key: &[u8; 16], round_keys: &mut [[u8; 16]]) {
    const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36];
    assert!(
        (1..=11).contains(&round_keys.len()),
        "AES-128 round_keys length must be in 1..=11, got {}",
        round_keys.len()
    );
    round_keys[0] = *raw_key;
    for r in 1..round_keys.len() {
        let prev = round_keys[r - 1];
        let mut next = [0u8; 16];
        next[0] = prev[0] ^ AES_SBOX[prev[13] as usize] ^ RCON[r - 1];
        next[1] = prev[1] ^ AES_SBOX[prev[14] as usize];
        next[2] = prev[2] ^ AES_SBOX[prev[15] as usize];
        next[3] = prev[3] ^ AES_SBOX[prev[12] as usize];
        for i in 4..16 {
            next[i] = prev[i] ^ next[i - 4];
        }
        round_keys[r] = next;
    }
}

/// Portable AES encryption over an arbitrary schedule slice (`round_keys.len() >= 2`).
pub fn encrypt_rounds_sw(round_keys: &[[u8; 16]], block: &[u8; 16]) -> [u8; 16] {
    assert!(
        round_keys.len() >= 2,
        "round_keys must contain at least 2 keys"
    );
    let mut s = *block;
    for (slot, &k) in s.iter_mut().zip(&round_keys[0]) {
        *slot ^= k;
    }
    for rk in &round_keys[1..round_keys.len() - 1] {
        s = aesenc_sw(&s, rk);
    }
    aesenclast_sw(&s, &round_keys[round_keys.len() - 1])
}

/// Hardware capability token guaranteeing 128-bit AES (`AESENC` / `AESENCLAST` / `AESE`+`AESMC`).
#[derive(Clone, Copy, Debug)]
pub struct Aes128Descriptor(
    // Safety invariant: an instance of `Aes128Descriptor` may only exist when hardware 128-bit AES
    // (`x86_64` `aes,sse2,sse` or `aarch64` `neon,aes`) is supported on the current CPU for the
    // process lifetime.
    (),
);

/// Hardware capability token guaranteeing 256-bit VAES (`_mm256_aesenc_epi128`) + AES-NI.
#[derive(Clone, Copy, Debug)]
pub struct Vaes256Descriptor(
    // Safety invariant: an instance of `Vaes256Descriptor` may only exist when hardware 256-bit
    // VAES (`x86_64` `avx2,avx,vaes,aes,sse4.2,sse4.1,ssse3,sse3,sse2,sse` + OS AVX XCR0 state)
    // or paired NEON AES (`aarch64` `neon,aes`) is supported for the process lifetime.
    (),
);

/// Hardware capability token guaranteeing AVX-512VL + VAES + AES-NI (`32` XMM EVEX registers,
/// EVEX `vaesenc`/`vaesenclast` without VEX/EVEX register-bank spills, and `_mm_ternarylogic_epi32`
/// 3-input XOR).
#[derive(Clone, Copy, Debug)]
pub struct Aes128Avx512VlDescriptor(
    // Safety invariant: an instance of `Aes128Avx512VlDescriptor` may only exist when hardware
    // `avx512vl,avx512f,avx2,fma,f16c,avx,vaes,aes,sse4.2,sse4.1,ssse3,sse3,sse2,sse` + OS
    // AVX/AVX-512 XCR0 state are supported on `x86_64` for the process lifetime.
    (),
);

/// Hardware capability token guaranteeing AVX-512VL + 256-bit VAES (`32` YMM EVEX registers and
/// `_mm256_ternarylogic_epi32` 3-input XOR).
#[derive(Clone, Copy, Debug)]
pub struct VaesAvx512VlDescriptor(
    // Safety invariant: an instance of `VaesAvx512VlDescriptor` may only exist when hardware
    // `avx512vl,avx512f,avx2,fma,f16c,avx,vaes,aes,sse4.2,sse4.1,ssse3,sse3,sse2,sse` + OS
    // AVX/AVX-512 XCR0 state are supported on `x86_64` for the process lifetime.
    (),
);

#[allow(unused_macros)]
macro_rules! impl_aes_call_methods {
    ($descr:ident, $feat:literal) => {
        impl $descr {
            /// Executes `f` inside an outlined (`#[inline(never)]`) target-feature frame.
            #[inline]
            pub fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
                #[target_feature(enable = $feat)]
                #[inline(never)]
                fn inner<R>(d: $descr, f: impl FnOnce($descr) -> R) -> R {
                    f(d)
                }
                // SAFETY: Operation is `inner(self, f)` with `#[target_feature(enable = $feat)]`.
                // `self` is a `$descr` whose safety invariant guarantees `$feat` (and implied
                // prerequisites/OS XCR0 state) are supported for the process lifetime, discharging
                // the `#[target_feature]` calling contract.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                    inner(self, f)
                }
            }

            /// Executes `f` inside an inlined target-feature frame.
            #[inline(always)]
            pub fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
                #[target_feature(enable = $feat)]
                #[inline]
                fn inner<R>(d: $descr, f: impl FnOnce($descr) -> R) -> R {
                    f(d)
                }
                // SAFETY: Operation is `inner(self, f)` with `#[target_feature(enable = $feat)]`.
                // `self` is a `$descr` whose safety invariant guarantees `$feat` (and implied
                // prerequisites/OS XCR0 state) are supported for the process lifetime, discharging
                // the `#[target_feature]` calling contract.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe {
                    inner(self, f)
                }
            }
        }
    };
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(unused_macros)]
macro_rules! define_aes_call_macro {
    ($dollar:tt, $mac:ident, $descr:ty, $feat:literal) => {
        macro_rules! $mac {
            ($dollar d:expr, ($dollar($dollar val:expr),+ $dollar(,)?) |$dollar($dollar arg:ident : $dollar aty:ty),+ $dollar(,)?| $dollar(-> $dollar ret:ty)? $dollar body:block) => {{
                #[target_feature(enable = $feat)]
                #[inline]
                fn inner($dollar($dollar arg: $dollar aty),+) $dollar(-> $dollar ret)? $dollar body
                let _d: $descr = $dollar d;
                // SAFETY: Operation is `inner(...)` with `#[target_feature(enable = $feat)]`.
                // `_d` is a sealed `$descr` token whose safety invariant guarantees `$feat`,
                // its Rust-implied features, and OS AVX/AVX-512 XCR0 state (where applicable) are
                // supported on the current CPU for the process lifetime.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe { inner($dollar($dollar val),+) }
            }};
            ($dollar d:expr, || $dollar(-> $dollar ret:ty)? $dollar body:block) => {{
                #[target_feature(enable = $feat)]
                #[inline]
                fn inner() $dollar(-> $dollar ret)? $dollar body
                let _d: $descr = $dollar d;
                // SAFETY: Operation is `inner()` with `#[target_feature(enable = $feat)]`. `_d`
                // is a sealed `$descr` token whose safety invariant guarantees `$feat`, its
                // Rust-implied features, and OS AVX/AVX-512 XCR0 state (where applicable) are
                // supported on the current CPU for the process lifetime.
                #[allow(unsafe_code, unused_unsafe)]
                unsafe { inner() }
            }};
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod x86_impl {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_aesenc_si128, _mm_aesenclast_si128, _mm_aeskeygenassist_si128,
        _mm_setzero_si128, _mm_shuffle_epi32, _mm_slli_si128, _mm_ternarylogic_epi32,
        _mm_xor_si128, _mm256_aesenc_epi128, _mm256_aesenclast_epi128, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_setzero_si256, _mm256_ternarylogic_epi32,
        _mm256_xor_si256,
    };
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::*;
    use crate::x86_64::arch_ops;

    const AES_INIT: u8 = 1 << 0;
    const AES_128: u8 = 1 << 1;
    const AES_VAES256: u8 = 1 << 2;
    const AES_AVX512VL: u8 = 1 << 3;

    static CACHED_AES_FLAGS: AtomicU8 = AtomicU8::new(0);

    #[cold]
    #[inline(never)]
    fn init_aes_flags() -> u8 {
        let has_aes128 = std::arch::is_x86_feature_detected!("aes")
            && std::arch::is_x86_feature_detected!("sse2")
            && std::arch::is_x86_feature_detected!("sse");
        let has_vaes256 = has_aes128
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avx")
            && std::arch::is_x86_feature_detected!("vaes")
            && std::arch::is_x86_feature_detected!("sse4.2")
            && std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse3");
        let has_avx512vl = has_vaes256
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c");
        let mut flags = AES_INIT;
        if has_aes128 {
            flags |= AES_128;
        }
        if has_vaes256 {
            flags |= AES_VAES256;
        }
        if has_avx512vl {
            flags |= AES_AVX512VL;
        }
        CACHED_AES_FLAGS.store(flags, Ordering::Relaxed);
        flags
    }

    #[inline(always)]
    fn cached_aes_flags() -> u8 {
        let flags = CACHED_AES_FLAGS.load(Ordering::Relaxed);
        if flags != 0 { flags } else { init_aes_flags() }
    }

    define_aes_call_macro!($, aes128_call, Aes128Descriptor, "aes,sse2");
    define_aes_call_macro!($, vaes256_call, Vaes256Descriptor, "avx2,vaes,aes,sse2");
    define_aes_call_macro!(
        $,
        aes128_vl_call,
        Aes128Avx512VlDescriptor,
        "avx512vl,avx512f,avx2,vaes,aes,sse2"
    );
    define_aes_call_macro!(
        $,
        vaes_vl_call,
        VaesAvx512VlDescriptor,
        "avx512vl,avx512f,avx2,vaes,aes,sse2"
    );

    /// 128-bit AES state/round-key register value bound to an [`Aes128Descriptor`].
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock128(__m128i, Aes128Descriptor);

    /// 256-bit dual-lane VAES state/round-key register value bound to a [`Vaes256Descriptor`].
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock256(__m256i, Vaes256Descriptor);

    /// # Safety
    /// The caller must ensure the CPU supports `aes,sse2` and Rust-implied `sse` (guaranteed
    /// automatically when invoked from a matching `#[target_feature]` function).
    #[inline]
    #[target_feature(enable = "aes,sse2")]
    fn next_rk<const RCON: i32>(prev: __m128i) -> __m128i {
        let assist = _mm_aeskeygenassist_si128::<RCON>(prev);
        let assist = _mm_shuffle_epi32::<0xFF>(assist);
        let mut w = _mm_xor_si128(prev, _mm_slli_si128::<4>(prev));
        w = _mm_xor_si128(w, _mm_slli_si128::<8>(w));
        _mm_xor_si128(w, assist)
    }

    impl_aes_call_methods!(Aes128Descriptor, "aes,sse2");

    impl Aes128Descriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            if cfg!(all(
                target_feature = "aes",
                target_feature = "sse2",
                target_feature = "sse"
            )) || (cached_aes_flags() & AES_128) != 0
            {
                // Establishes `Aes128Descriptor` safety invariant via compile-time `cfg!` or
                // cached runtime `is_x86_feature_detected!`.
                Some(Self(()))
            } else {
                None
            }
        }

        pub fn expand_aes128_keys(self, raw_key: &[u8; 16], round_keys: &mut [[u8; 16]]) {
            assert!(
                (1..=11).contains(&round_keys.len()),
                "AES-128 round_keys length must be in 1..=11, got {}",
                round_keys.len()
            );
            aes128_call!(
                self,
                (raw_key, round_keys) |raw_key: &[u8; 16], round_keys: &mut [[u8; 16]]| {
                    let mut k = arch_ops::_mm_loadu_si128_u8(raw_key);
                    arch_ops::_mm_storeu_si128_u8(&mut round_keys[0], k);
                    if round_keys.len() == 1 {
                        return;
                    }
                    macro_rules! rk_step {
                        ($idx:expr, $rcon:expr) => {
                            if round_keys.len() > $idx {
                                k = next_rk::<$rcon>(k);
                                arch_ops::_mm_storeu_si128_u8(&mut round_keys[$idx], k);
                            }
                        };
                    }
                    rk_step!(1, 0x01);
                    rk_step!(2, 0x02);
                    rk_step!(3, 0x04);
                    rk_step!(4, 0x08);
                    rk_step!(5, 0x10);
                    rk_step!(6, 0x20);
                    rk_step!(7, 0x40);
                    rk_step!(8, 0x80);
                    rk_step!(9, 0x1B);
                    rk_step!(10, 0x36);
                }
            );
        }

        #[inline(always)]
        pub fn encrypt_rounds(self, round_keys: &[[u8; 16]], block: AesBlock128) -> AesBlock128 {
            assert!(
                round_keys.len() >= 2,
                "round_keys must contain at least 2 keys"
            );
            let out = aes128_call!(
                self,
                (round_keys, block.0) |round_keys: &[[u8; 16]], block: __m128i| -> __m128i {
                    let mut x = _mm_xor_si128(block, arch_ops::_mm_loadu_si128_u8(&round_keys[0]));
                    for rk in &round_keys[1..round_keys.len() - 1] {
                        x = _mm_aesenc_si128(x, arch_ops::_mm_loadu_si128_u8(rk));
                    }
                    _mm_aesenclast_si128(
                        x,
                        arch_ops::_mm_loadu_si128_u8(&round_keys[round_keys.len() - 1]),
                    )
                }
            );
            AesBlock128(out, self)
        }
    }

    impl AesBlock128 {
        #[inline(always)]
        pub fn zero(d: Aes128Descriptor) -> Self {
            Self(aes128_call!(d, || -> __m128i { _mm_setzero_si128() }), d)
        }

        #[inline(always)]
        pub fn load(d: Aes128Descriptor, mem: &[u8; 16]) -> Self {
            Self(
                aes128_call!(d, (mem) |mem: &[u8; 16]| -> __m128i {
                    arch_ops::_mm_loadu_si128_u8(mem)
                }),
                d,
            )
        }

        #[inline(always)]
        pub fn store(self, dest: &mut [u8; 16]) {
            aes128_call!(self.1, (dest, self.0) |dest: &mut [u8; 16], v: __m128i| {
                arch_ops::_mm_storeu_si128_u8(dest, v);
            });
        }

        #[inline(always)]
        pub fn to_bytes(self) -> [u8; 16] {
            let mut out = [0u8; 16];
            self.store(&mut out);
            out
        }

        #[inline(always)]
        pub fn aesenc(self, round_key: Self) -> Self {
            Self(
                aes128_call!(
                    self.1,
                    (self.0, round_key.0) |a: __m128i, rk: __m128i| -> __m128i {
                        _mm_aesenc_si128(a, rk)
                    }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn aesenclast(self, round_key: Self) -> Self {
            Self(
                aes128_call!(
                    self.1,
                    (self.0, round_key.0) |a: __m128i, rk: __m128i| -> __m128i {
                        _mm_aesenclast_si128(a, rk)
                    }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn xor(self, rhs: Self) -> Self {
            Self(
                aes128_call!(
                    self.1,
                    (self.0, rhs.0) |a: __m128i, b: __m128i| -> __m128i { _mm_xor_si128(a, b) }
                ),
                self.1,
            )
        }
    }

    impl BitXor for AesBlock128 {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock128 {
        #[inline(always)]
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }

    impl_aes_call_methods!(Vaes256Descriptor, "avx2,vaes,aes,sse2");

    impl Vaes256Descriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            if cfg!(all(
                target_feature = "avx2",
                target_feature = "avx",
                target_feature = "vaes",
                target_feature = "aes",
                target_feature = "sse4.2",
                target_feature = "sse4.1",
                target_feature = "ssse3",
                target_feature = "sse3",
                target_feature = "sse2",
                target_feature = "sse",
            )) || (cached_aes_flags() & AES_VAES256) != 0
            {
                // Establishes `Vaes256Descriptor` safety invariant via `cfg!` or cached runtime
                // detection (including OS AVX XCR0 state verified by `avx`/`avx2` detection).
                Some(Self(()))
            } else {
                None
            }
        }

        #[inline(always)]
        pub fn as_aes128(self) -> Aes128Descriptor {
            // Preserves `Aes128Descriptor`'s invariant from `Vaes256Descriptor`'s stronger set.
            Aes128Descriptor(())
        }
    }

    impl AesBlock256 {
        #[inline(always)]
        pub fn zero(d: Vaes256Descriptor) -> Self {
            Self(
                vaes256_call!(d, || -> __m256i { _mm256_setzero_si256() }),
                d,
            )
        }

        #[inline(always)]
        pub fn load(d: Vaes256Descriptor, mem: &[u8; 32]) -> Self {
            Self(
                vaes256_call!(d, (mem) |mem: &[u8; 32]| -> __m256i {
                    arch_ops::_mm256_loadu_si256_u8(mem)
                }),
                d,
            )
        }

        #[inline(always)]
        pub fn store(self, dest: &mut [u8; 32]) {
            vaes256_call!(self.1, (dest, self.0) |dest: &mut [u8; 32], v: __m256i| {
                arch_ops::_mm256_storeu_si256_u8(dest, v);
            });
        }

        #[inline(always)]
        pub fn aesenc(self, round_key: Self) -> Self {
            Self(
                vaes256_call!(
                    self.1,
                    (self.0, round_key.0) |a: __m256i, rk: __m256i| -> __m256i {
                        _mm256_aesenc_epi128(a, rk)
                    }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn aesenclast(self, round_key: Self) -> Self {
            Self(
                vaes256_call!(
                    self.1,
                    (self.0, round_key.0) |a: __m256i, rk: __m256i| -> __m256i {
                        _mm256_aesenclast_epi128(a, rk)
                    }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn xor(self, rhs: Self) -> Self {
            Self(
                vaes256_call!(
                    self.1,
                    (self.0, rhs.0) |a: __m256i, b: __m256i| -> __m256i { _mm256_xor_si256(a, b) }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn xor_halves(self) -> AesBlock128 {
            AesBlock128(
                vaes256_call!(self.1, (self.0) |v: __m256i| -> __m128i {
                    _mm_xor_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
                }),
                self.1.as_aes128(),
            )
        }
    }

    impl BitXor for AesBlock256 {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock256 {
        #[inline(always)]
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }

    /// 128-bit AES state/round-key register value bound to an [`Aes128Avx512VlDescriptor`].
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock128Vl(__m128i, Aes128Avx512VlDescriptor);

    /// 256-bit dual-lane VAES state/round-key register value bound to a [`VaesAvx512VlDescriptor`].
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock256Vl(__m256i, VaesAvx512VlDescriptor);

    impl_aes_call_methods!(
        Aes128Avx512VlDescriptor,
        "avx512vl,avx512f,avx2,vaes,aes,sse2"
    );

    impl Aes128Avx512VlDescriptor {
        /// Detects AVX-512VL + AVX2 + VAES + AES-NI support on `x86_64`.
        #[inline]
        pub fn new() -> Option<Self> {
            if cfg!(all(
                target_feature = "avx512vl",
                target_feature = "avx512f",
                target_feature = "avx2",
                target_feature = "fma",
                target_feature = "f16c",
                target_feature = "avx",
                target_feature = "vaes",
                target_feature = "aes",
                target_feature = "sse4.2",
                target_feature = "sse4.1",
                target_feature = "ssse3",
                target_feature = "sse3",
                target_feature = "sse2",
                target_feature = "sse",
            )) || (cached_aes_flags() & AES_AVX512VL) != 0
            {
                // Establishes `Aes128Avx512VlDescriptor` safety invariant via `cfg!` or cached
                // runtime detection (including OS AVX/AVX-512 XCR0 state checks).
                Some(Self(()))
            } else {
                None
            }
        }

        /// Downgrades to an [`Aes128Descriptor`] (`aes,sse2` are strictly weaker).
        #[inline(always)]
        pub fn as_aes128(self) -> Aes128Descriptor {
            // Preserves `Aes128Descriptor`'s invariant from `Aes128Avx512VlDescriptor`.
            Aes128Descriptor(())
        }

        /// Expands a 16-byte AES-128 key into `round_keys` (`[rk0 ..= rk10]`).
        #[inline(always)]
        pub fn expand_aes128_keys(self, raw_key: &[u8; 16], round_keys: &mut [[u8; 16]]) {
            self.as_aes128().expand_aes128_keys(raw_key, round_keys);
        }

        /// Encrypts `block` across `round_keys` (`[rk0 ..= rkN]`) with EVEX AES-NI instructions.
        #[inline(always)]
        pub fn encrypt_rounds(
            self,
            round_keys: &[[u8; 16]],
            block: AesBlock128Vl,
        ) -> AesBlock128Vl {
            let out = aes128_vl_call!(
                self,
                (round_keys, block.0) |round_keys: &[[u8; 16]], block: __m128i| -> __m128i {
                    if round_keys.is_empty() {
                        return block;
                    }
                    let rk0 = arch_ops::_mm_loadu_si128_u8(&round_keys[0]);
                    let mut state = _mm_xor_si128(block, rk0);
                    if round_keys.len() > 2 {
                        for rk in &round_keys[1..round_keys.len() - 1] {
                            let k = arch_ops::_mm_loadu_si128_u8(rk);
                            state = _mm_aesenc_si128(state, k);
                        }
                    }
                    if round_keys.len() > 1 {
                        let k = arch_ops::_mm_loadu_si128_u8(&round_keys[round_keys.len() - 1]);
                        state = _mm_aesenclast_si128(state, k);
                    }
                    state
                }
            );
            AesBlock128Vl(out, self)
        }
    }

    impl AesBlock128Vl {
        /// Returns an all-zero 128-bit EVEX state bound to `d`.
        #[inline(always)]
        pub fn zero(d: Aes128Avx512VlDescriptor) -> Self {
            Self(aes128_vl_call!(d, || -> __m128i { _mm_setzero_si128() }), d)
        }

        /// Loads 16 unaligned bytes into a 128-bit EVEX state bound to `d`.
        #[inline(always)]
        pub fn load(d: Aes128Avx512VlDescriptor, mem: &[u8; 16]) -> Self {
            Self(
                aes128_vl_call!(d, (mem) |mem: &[u8; 16]| -> __m128i {
                    arch_ops::_mm_loadu_si128_u8(mem)
                }),
                d,
            )
        }

        /// Stores this 128-bit state to unaligned `dest`.
        #[inline(always)]
        pub fn store(self, dest: &mut [u8; 16]) {
            aes128_vl_call!(self.1, (dest, self.0) |dest: &mut [u8; 16], v: __m128i| {
                arch_ops::_mm_storeu_si128_u8(dest, v);
            });
        }

        /// Returns the 16 state bytes.
        #[inline(always)]
        pub fn to_bytes(self) -> [u8; 16] {
            let mut out = [0u8; 16];
            self.store(&mut out);
            out
        }

        /// Performs one AES encryption round (`AESENC(self, rk)`).
        #[inline(always)]
        pub fn aesenc(self, rk: Self) -> Self {
            Self(
                aes128_vl_call!(
                    self.1,
                    (self.0, rk.0) |a: __m128i, k: __m128i| -> __m128i { _mm_aesenc_si128(a, k) }
                ),
                self.1,
            )
        }

        /// Performs the final AES encryption round (`AESENCLAST(self, rk)`).
        #[inline(always)]
        pub fn aesenclast(self, rk: Self) -> Self {
            Self(
                aes128_vl_call!(
                    self.1,
                    (self.0, rk.0) |a: __m128i, k: __m128i| -> __m128i {
                        _mm_aesenclast_si128(a, k)
                    }
                ),
                self.1,
            )
        }

        /// Bitwise XOR of two 128-bit states.
        #[inline(always)]
        pub fn xor(self, rhs: Self) -> Self {
            Self(
                aes128_vl_call!(
                    self.1,
                    (self.0, rhs.0) |a: __m128i, b: __m128i| -> __m128i { _mm_xor_si128(a, b) }
                ),
                self.1,
            )
        }

        /// Single-instruction 3-input bitwise XOR (`self ^ b ^ c`) via `VPTERNLOGD` (`0x96`).
        #[inline(always)]
        pub fn xor3(self, b: Self, c: Self) -> Self {
            Self(
                aes128_vl_call!(
                    self.1,
                    (self.0, b.0, c.0) |a: __m128i, b: __m128i, c: __m128i| -> __m128i {
                        _mm_ternarylogic_epi32::<0x96>(a, b, c)
                    }
                ),
                self.1,
            )
        }
    }

    impl BitXor for AesBlock128Vl {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock128Vl {
        #[inline(always)]
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }

    impl_aes_call_methods!(
        VaesAvx512VlDescriptor,
        "avx512vl,avx512f,avx2,vaes,aes,sse2"
    );

    impl VaesAvx512VlDescriptor {
        /// Detects AVX-512VL + AVX2 + VAES support on `x86_64`.
        #[inline]
        pub fn new() -> Option<Self> {
            if cfg!(all(
                target_feature = "avx512vl",
                target_feature = "avx512f",
                target_feature = "avx2",
                target_feature = "fma",
                target_feature = "f16c",
                target_feature = "avx",
                target_feature = "vaes",
                target_feature = "aes",
                target_feature = "sse4.2",
                target_feature = "sse4.1",
                target_feature = "ssse3",
                target_feature = "sse3",
                target_feature = "sse2",
                target_feature = "sse",
            )) || (cached_aes_flags() & AES_AVX512VL) != 0
            {
                // Establishes `VaesAvx512VlDescriptor` safety invariant via `cfg!` or cached
                // runtime detection (including OS AVX/AVX-512 XCR0 state checks).
                Some(Self(()))
            } else {
                None
            }
        }

        /// Converts to an [`Aes128Avx512VlDescriptor`] (identical hardware feature invariant).
        #[inline(always)]
        pub fn as_aes128_vl(self) -> Aes128Avx512VlDescriptor {
            // Preserves `Aes128Avx512VlDescriptor`'s identical feature invariant from `self`.
            Aes128Avx512VlDescriptor(())
        }

        /// Downgrades to a [`Vaes256Descriptor`].
        #[inline(always)]
        pub fn as_vaes256(self) -> Vaes256Descriptor {
            // Preserves `Vaes256Descriptor`'s subset invariant from `self`.
            Vaes256Descriptor(())
        }
    }

    impl AesBlock256Vl {
        /// Returns an all-zero 256-bit EVEX state bound to `d`.
        #[inline(always)]
        pub fn zero(d: VaesAvx512VlDescriptor) -> Self {
            Self(
                vaes_vl_call!(d, || -> __m256i { _mm256_setzero_si256() }),
                d,
            )
        }

        /// Loads 32 unaligned bytes into a 256-bit EVEX state bound to `d`.
        #[inline(always)]
        pub fn load(d: VaesAvx512VlDescriptor, mem: &[u8; 32]) -> Self {
            Self(
                vaes_vl_call!(d, (mem) |mem: &[u8; 32]| -> __m256i {
                    arch_ops::_mm256_loadu_si256_u8(mem)
                }),
                d,
            )
        }

        /// Stores this 256-bit state to unaligned `dest`.
        #[inline(always)]
        pub fn store(self, dest: &mut [u8; 32]) {
            vaes_vl_call!(self.1, (dest, self.0) |dest: &mut [u8; 32], v: __m256i| {
                arch_ops::_mm256_storeu_si256_u8(dest, v);
            });
        }

        /// Performs one 256-bit VAES encryption round (`VAESENC(self, rk)`).
        #[inline(always)]
        pub fn aesenc(self, rk: Self) -> Self {
            Self(
                vaes_vl_call!(
                    self.1,
                    (self.0, rk.0) |a: __m256i, k: __m256i| -> __m256i {
                        _mm256_aesenc_epi128(a, k)
                    }
                ),
                self.1,
            )
        }

        /// Performs the final 256-bit VAES encryption round (`VAESENCLAST(self, rk)`).
        #[inline(always)]
        pub fn aesenclast(self, rk: Self) -> Self {
            Self(
                vaes_vl_call!(
                    self.1,
                    (self.0, rk.0) |a: __m256i, k: __m256i| -> __m256i {
                        _mm256_aesenclast_epi128(a, k)
                    }
                ),
                self.1,
            )
        }

        /// Bitwise XOR of two 256-bit states.
        #[inline(always)]
        pub fn xor(self, rhs: Self) -> Self {
            Self(
                vaes_vl_call!(
                    self.1,
                    (self.0, rhs.0) |a: __m256i, b: __m256i| -> __m256i { _mm256_xor_si256(a, b) }
                ),
                self.1,
            )
        }

        /// Single-instruction 3-input bitwise XOR (`self ^ b ^ c`) via `VPTERNLOGD` (`0x96`).
        #[inline(always)]
        pub fn xor3(self, b: Self, c: Self) -> Self {
            Self(
                vaes_vl_call!(
                    self.1,
                    (self.0, b.0, c.0) |a: __m256i, b: __m256i, c: __m256i| -> __m256i {
                        _mm256_ternarylogic_epi32::<0x96>(a, b, c)
                    }
                ),
                self.1,
            )
        }

        /// XORs the low and high 128-bit lanes into an [`AesBlock128Vl`].
        #[inline(always)]
        pub fn xor_halves(self) -> AesBlock128Vl {
            AesBlock128Vl(
                vaes_vl_call!(self.1, (self.0) |v: __m256i| -> __m128i {
                    _mm_xor_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
                }),
                self.1.as_aes128_vl(),
            )
        }
    }

    impl BitXor for AesBlock256Vl {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock256Vl {
        #[inline(always)]
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64_impl {
    use std::arch::aarch64::{uint8x16_t, vaeseq_u8, vaesmcq_u8, vdupq_n_u8, veorq_u8};
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::*;
    use crate::aarch64::arch_ops;

    static CACHED_NEON_AES: AtomicU8 = AtomicU8::new(0);

    #[cold]
    #[inline(never)]
    fn init_neon_aes() -> u8 {
        let val = if std::arch::is_aarch64_feature_detected!("neon")
            && std::arch::is_aarch64_feature_detected!("aes")
        {
            2
        } else {
            1
        };
        CACHED_NEON_AES.store(val, Ordering::Relaxed);
        val
    }

    #[inline(always)]
    fn cached_neon_aes() -> u8 {
        let v = CACHED_NEON_AES.load(Ordering::Relaxed);
        if v != 0 { v } else { init_neon_aes() }
    }

    define_aes_call_macro!($, neon_aes128_call, Aes128Descriptor, "neon,aes");
    define_aes_call_macro!($, neon_vaes256_call, Vaes256Descriptor, "neon,aes");

    /// 128-bit AES state/round-key register value bound to an [`Aes128Descriptor`].
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock128(uint8x16_t, Aes128Descriptor);

    /// 256-bit dual-lane AES state/round-key pair held in two 128-bit NEON registers.
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock256((uint8x16_t, uint8x16_t), Vaes256Descriptor);

    /// # Safety
    /// The caller must ensure the CPU supports `neon,aes` (guaranteed automatically when invoked
    /// from a matching `#[target_feature]` function).
    #[target_feature(enable = "neon,aes")]
    #[inline]
    fn aesenc_neon(data: uint8x16_t, rk: uint8x16_t) -> uint8x16_t {
        veorq_u8(vaesmcq_u8(vaeseq_u8(data, vdupq_n_u8(0))), rk)
    }

    /// # Safety
    /// The caller must ensure the CPU supports `neon,aes` (guaranteed automatically when invoked
    /// from a matching `#[target_feature]` function).
    #[target_feature(enable = "neon,aes")]
    #[inline]
    fn aesenclast_neon(data: uint8x16_t, rk: uint8x16_t) -> uint8x16_t {
        veorq_u8(vaeseq_u8(data, vdupq_n_u8(0)), rk)
    }

    impl_aes_call_methods!(Aes128Descriptor, "neon,aes");

    impl Aes128Descriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            if (cfg!(target_feature = "neon") && cfg!(target_feature = "aes"))
                || cached_neon_aes() == 2
            {
                // Establishes `Aes128Descriptor` safety invariant via `cfg!` or cached runtime
                // detection.
                Some(Self(()))
            } else {
                None
            }
        }

        pub fn expand_aes128_keys(self, raw_key: &[u8; 16], round_keys: &mut [[u8; 16]]) {
            expand_aes128_keys_sw(raw_key, round_keys);
        }

        #[inline(always)]
        pub fn encrypt_rounds(self, round_keys: &[[u8; 16]], block: AesBlock128) -> AesBlock128 {
            assert!(
                round_keys.len() >= 2,
                "round_keys must contain at least 2 keys"
            );
            let out = neon_aes128_call!(
                self,
                (round_keys, block.0) |round_keys: &[[u8; 16]], block: uint8x16_t| -> uint8x16_t {
                    let mut x = veorq_u8(block, arch_ops::vld1q_u8(&round_keys[0]));
                    for rk in &round_keys[1..round_keys.len() - 1] {
                        x = aesenc_neon(x, arch_ops::vld1q_u8(rk));
                    }
                    aesenclast_neon(x, arch_ops::vld1q_u8(&round_keys[round_keys.len() - 1]))
                }
            );
            AesBlock128(out, self)
        }
    }

    impl AesBlock128 {
        #[inline(always)]
        pub fn zero(d: Aes128Descriptor) -> Self {
            Self(neon_aes128_call!(d, || -> uint8x16_t { vdupq_n_u8(0) }), d)
        }

        #[inline(always)]
        pub fn load(d: Aes128Descriptor, mem: &[u8; 16]) -> Self {
            Self(
                neon_aes128_call!(d, (mem) |mem: &[u8; 16]| -> uint8x16_t {
                    arch_ops::vld1q_u8(mem)
                }),
                d,
            )
        }

        #[inline(always)]
        pub fn store(self, dest: &mut [u8; 16]) {
            neon_aes128_call!(self.1, (dest, self.0) |dest: &mut [u8; 16], v: uint8x16_t| {
                arch_ops::vst1q_u8(dest, v);
            });
        }

        #[inline(always)]
        pub fn to_bytes(self) -> [u8; 16] {
            let mut out = [0u8; 16];
            self.store(&mut out);
            out
        }

        #[inline(always)]
        pub fn aesenc(self, round_key: Self) -> Self {
            Self(
                neon_aes128_call!(
                    self.1,
                    (self.0, round_key.0) |a: uint8x16_t, rk: uint8x16_t| -> uint8x16_t {
                        aesenc_neon(a, rk)
                    }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn aesenclast(self, round_key: Self) -> Self {
            Self(
                neon_aes128_call!(
                    self.1,
                    (self.0, round_key.0) |a: uint8x16_t, rk: uint8x16_t| -> uint8x16_t {
                        aesenclast_neon(a, rk)
                    }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn xor(self, rhs: Self) -> Self {
            Self(
                neon_aes128_call!(
                    self.1,
                    (self.0, rhs.0) |a: uint8x16_t, b: uint8x16_t| -> uint8x16_t { veorq_u8(a, b) }
                ),
                self.1,
            )
        }
    }

    impl BitXor for AesBlock128 {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock128 {
        #[inline(always)]
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }

    impl_aes_call_methods!(Vaes256Descriptor, "neon,aes");

    impl Vaes256Descriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            if (cfg!(target_feature = "neon") && cfg!(target_feature = "aes"))
                || cached_neon_aes() == 2
            {
                // Establishes `Vaes256Descriptor` safety invariant via `cfg!` or cached runtime
                // detection.
                Some(Self(()))
            } else {
                None
            }
        }

        #[inline(always)]
        pub fn as_aes128(self) -> Aes128Descriptor {
            // Preserves `Aes128Descriptor`'s invariant from `Vaes256Descriptor`.
            Aes128Descriptor(())
        }
    }

    impl AesBlock256 {
        #[inline(always)]
        pub fn zero(d: Vaes256Descriptor) -> Self {
            let z = neon_vaes256_call!(d, || -> uint8x16_t { vdupq_n_u8(0) });
            Self((z, z), d)
        }

        #[inline(always)]
        pub fn load(d: Vaes256Descriptor, mem: &[u8; 32]) -> Self {
            let (halves, _) = mem.as_chunks::<16>();
            let [lo, hi] = halves else {
                unreachable!();
            };
            Self(
                neon_vaes256_call!(
                    d,
                    (lo, hi) |lo: &[u8; 16], hi: &[u8; 16]| -> (uint8x16_t, uint8x16_t) {
                        (arch_ops::vld1q_u8(lo), arch_ops::vld1q_u8(hi))
                    }
                ),
                d,
            )
        }

        #[inline(always)]
        pub fn store(self, dest: &mut [u8; 32]) {
            let (halves, _) = dest.as_chunks_mut::<16>();
            let [lo, hi] = halves else {
                unreachable!();
            };
            neon_vaes256_call!(
                self.1,
                (lo, hi, self.0)
                    |lo: &mut [u8; 16], hi: &mut [u8; 16], v: (uint8x16_t, uint8x16_t)| {
                        arch_ops::vst1q_u8(lo, v.0);
                        arch_ops::vst1q_u8(hi, v.1);
                    }
            );
        }

        #[inline(always)]
        pub fn aesenc(self, round_key: Self) -> Self {
            Self(
                neon_vaes256_call!(
                    self.1,
                    (self.0, round_key.0)
                        |a: (uint8x16_t, uint8x16_t), rk: (uint8x16_t, uint8x16_t)|
                        -> (uint8x16_t, uint8x16_t) {
                            (aesenc_neon(a.0, rk.0), aesenc_neon(a.1, rk.1))
                        }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn aesenclast(self, round_key: Self) -> Self {
            Self(
                neon_vaes256_call!(
                    self.1,
                    (self.0, round_key.0)
                        |a: (uint8x16_t, uint8x16_t), rk: (uint8x16_t, uint8x16_t)|
                        -> (uint8x16_t, uint8x16_t) {
                            (aesenclast_neon(a.0, rk.0), aesenclast_neon(a.1, rk.1))
                        }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn xor(self, rhs: Self) -> Self {
            Self(
                neon_vaes256_call!(
                    self.1,
                    (self.0, rhs.0)
                        |a: (uint8x16_t, uint8x16_t), b: (uint8x16_t, uint8x16_t)|
                        -> (uint8x16_t, uint8x16_t) {
                            (veorq_u8(a.0, b.0), veorq_u8(a.1, b.1))
                        }
                ),
                self.1,
            )
        }

        #[inline(always)]
        pub fn xor_halves(self) -> AesBlock128 {
            AesBlock128(
                neon_vaes256_call!(
                    self.1,
                    (self.0 .0, self.0 .1) |a: uint8x16_t, b: uint8x16_t| -> uint8x16_t {
                        veorq_u8(a, b)
                    }
                ),
                self.1.as_aes128(),
            )
        }
    }

    impl BitXor for AesBlock256 {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock256 {
        #[inline(always)]
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod fallback_impl {
    use super::*;

    /// 128-bit AES state/round-key value.
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock128([u8; 16], Aes128Descriptor);

    /// 256-bit dual-lane AES state/round-key value.
    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock256([u8; 32], Vaes256Descriptor);

    impl Aes128Descriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            None
        }
        pub fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
        pub fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
        pub fn expand_aes128_keys(self, raw_key: &[u8; 16], round_keys: &mut [[u8; 16]]) {
            expand_aes128_keys_sw(raw_key, round_keys);
        }
        pub fn encrypt_rounds(self, round_keys: &[[u8; 16]], block: AesBlock128) -> AesBlock128 {
            AesBlock128(encrypt_rounds_sw(round_keys, &block.0), self)
        }
    }

    impl AesBlock128 {
        pub fn zero(d: Aes128Descriptor) -> Self {
            Self([0u8; 16], d)
        }
        pub fn load(d: Aes128Descriptor, mem: &[u8; 16]) -> Self {
            Self(*mem, d)
        }
        pub fn store(self, dest: &mut [u8; 16]) {
            *dest = self.0;
        }
        pub fn to_bytes(self) -> [u8; 16] {
            self.0
        }
        pub fn aesenc(self, rk: Self) -> Self {
            Self(aesenc_sw(&self.0, &rk.0), self.1)
        }
        pub fn aesenclast(self, rk: Self) -> Self {
            Self(aesenclast_sw(&self.0, &rk.0), self.1)
        }
        pub fn xor(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] ^ rhs.0[i]), self.1)
        }
    }

    impl BitXor for AesBlock128 {
        type Output = Self;
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock128 {
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }

    impl Vaes256Descriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            None
        }
        pub fn as_aes128(self) -> Aes128Descriptor {
            // `Vaes256Descriptor::new()` always returns `None` and there is no `new_unchecked()`.
            unreachable!("Vaes256Descriptor is uninhabited on this target")
        }
        pub fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
        pub fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
    }

    impl AesBlock256 {
        pub fn zero(d: Vaes256Descriptor) -> Self {
            Self([0u8; 32], d)
        }
        pub fn load(d: Vaes256Descriptor, mem: &[u8; 32]) -> Self {
            Self(*mem, d)
        }
        pub fn store(self, dest: &mut [u8; 32]) {
            *dest = self.0;
        }
        pub fn aesenc(self, rk: Self) -> Self {
            let mut out = [0u8; 32];
            let lo = aesenc_sw(
                self.0[..16].try_into().unwrap(),
                rk.0[..16].try_into().unwrap(),
            );
            let hi = aesenc_sw(
                self.0[16..].try_into().unwrap(),
                rk.0[16..].try_into().unwrap(),
            );
            out[..16].copy_from_slice(&lo);
            out[16..].copy_from_slice(&hi);
            Self(out, self.1)
        }
        pub fn aesenclast(self, rk: Self) -> Self {
            let mut out = [0u8; 32];
            let lo = aesenclast_sw(
                self.0[..16].try_into().unwrap(),
                rk.0[..16].try_into().unwrap(),
            );
            let hi = aesenclast_sw(
                self.0[16..].try_into().unwrap(),
                rk.0[16..].try_into().unwrap(),
            );
            out[..16].copy_from_slice(&lo);
            out[16..].copy_from_slice(&hi);
            Self(out, self.1)
        }
        pub fn xor(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] ^ rhs.0[i]), self.1)
        }
        pub fn xor_halves(self) -> AesBlock128 {
            AesBlock128(
                std::array::from_fn(|i| self.0[i] ^ self.0[16 + i]),
                self.1.as_aes128(),
            )
        }
    }

    impl BitXor for AesBlock256 {
        type Output = Self;
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock256 {
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(dead_code)]
mod vl_stub_impl {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock128Vl([u8; 16], Aes128Avx512VlDescriptor);

    #[derive(Clone, Copy, Debug)]
    pub struct AesBlock256Vl([u8; 32], VaesAvx512VlDescriptor);

    impl Aes128Avx512VlDescriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            None
        }
        pub fn as_aes128(self) -> Aes128Descriptor {
            // `Aes128Avx512VlDescriptor::new()` always returns `None` and there is no
            // `new_unchecked()`.
            unreachable!("Aes128Avx512VlDescriptor is uninhabited on this target")
        }
        pub fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
        pub fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
        pub fn expand_aes128_keys(self, raw_key: &[u8; 16], round_keys: &mut [[u8; 16]]) {
            expand_aes128_keys_sw(raw_key, round_keys);
        }
        pub fn encrypt_rounds(
            self,
            round_keys: &[[u8; 16]],
            block: AesBlock128Vl,
        ) -> AesBlock128Vl {
            AesBlock128Vl(encrypt_rounds_sw(round_keys, &block.0), self)
        }
    }

    impl AesBlock128Vl {
        pub fn zero(d: Aes128Avx512VlDescriptor) -> Self {
            Self([0u8; 16], d)
        }
        pub fn load(d: Aes128Avx512VlDescriptor, mem: &[u8; 16]) -> Self {
            Self(*mem, d)
        }
        pub fn store(self, dest: &mut [u8; 16]) {
            *dest = self.0;
        }
        pub fn to_bytes(self) -> [u8; 16] {
            self.0
        }
        pub fn aesenc(self, rk: Self) -> Self {
            Self(aesenc_sw(&self.0, &rk.0), self.1)
        }
        pub fn aesenclast(self, rk: Self) -> Self {
            Self(aesenclast_sw(&self.0, &rk.0), self.1)
        }
        pub fn xor(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] ^ rhs.0[i]), self.1)
        }
        pub fn xor3(self, b: Self, c: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] ^ b.0[i] ^ c.0[i]), self.1)
        }
    }

    impl BitXor for AesBlock128Vl {
        type Output = Self;
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock128Vl {
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }

    impl VaesAvx512VlDescriptor {
        #[inline]
        pub fn new() -> Option<Self> {
            None
        }
        pub fn as_aes128_vl(self) -> Aes128Avx512VlDescriptor {
            // `VaesAvx512VlDescriptor::new()` always returns `None` and there is no
            // `new_unchecked()`.
            unreachable!("VaesAvx512VlDescriptor is uninhabited on this target")
        }
        pub fn as_vaes256(self) -> Vaes256Descriptor {
            // `VaesAvx512VlDescriptor::new()` always returns `None` and there is no
            // `new_unchecked()`.
            unreachable!("VaesAvx512VlDescriptor is uninhabited on this target")
        }
        pub fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
        pub fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
            f(self)
        }
    }

    impl AesBlock256Vl {
        pub fn zero(d: VaesAvx512VlDescriptor) -> Self {
            Self([0u8; 32], d)
        }
        pub fn load(d: VaesAvx512VlDescriptor, mem: &[u8; 32]) -> Self {
            Self(*mem, d)
        }
        pub fn store(self, dest: &mut [u8; 32]) {
            *dest = self.0;
        }
        pub fn aesenc(self, rk: Self) -> Self {
            let mut out = [0u8; 32];
            out[..16].copy_from_slice(&aesenc_sw(
                self.0[..16].try_into().unwrap(),
                rk.0[..16].try_into().unwrap(),
            ));
            out[16..].copy_from_slice(&aesenc_sw(
                self.0[16..].try_into().unwrap(),
                rk.0[16..].try_into().unwrap(),
            ));
            Self(out, self.1)
        }
        pub fn aesenclast(self, rk: Self) -> Self {
            let mut out = [0u8; 32];
            out[..16].copy_from_slice(&aesenclast_sw(
                self.0[..16].try_into().unwrap(),
                rk.0[..16].try_into().unwrap(),
            ));
            out[16..].copy_from_slice(&aesenclast_sw(
                self.0[16..].try_into().unwrap(),
                rk.0[16..].try_into().unwrap(),
            ));
            Self(out, self.1)
        }
        pub fn xor(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] ^ rhs.0[i]), self.1)
        }
        pub fn xor3(self, b: Self, c: Self) -> Self {
            Self(std::array::from_fn(|i| self.0[i] ^ b.0[i] ^ c.0[i]), self.1)
        }
        pub fn xor_halves(self) -> AesBlock128Vl {
            AesBlock128Vl(
                std::array::from_fn(|i| self.0[i] ^ self.0[16 + i]),
                self.1.as_aes128_vl(),
            )
        }
    }

    impl BitXor for AesBlock256Vl {
        type Output = Self;
        fn bitxor(self, rhs: Self) -> Self {
            self.xor(rhs)
        }
    }

    impl BitXorAssign for AesBlock256Vl {
        fn bitxor_assign(&mut self, rhs: Self) {
            *self = self.xor(rhs);
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub use aarch64_impl::{AesBlock128, AesBlock256};
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use fallback_impl::{AesBlock128, AesBlock256};
#[cfg(not(target_arch = "x86_64"))]
pub use vl_stub_impl::{AesBlock128Vl, AesBlock256Vl};
#[cfg(target_arch = "x86_64")]
pub use x86_impl::{AesBlock128, AesBlock128Vl, AesBlock256, AesBlock256Vl};

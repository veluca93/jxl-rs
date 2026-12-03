// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(unsafe_code, unused_unsafe)]
#![allow(clippy::identity_op)]

pub(super) mod arch_ops;
pub(super) mod avx;
pub(super) mod avx512;
pub(super) mod sse42;

use std::sync::atomic::{AtomicU8, Ordering};

use crate::{SimdDescriptor, SimdDescriptor128, TypeFamily};

const TIER_UNINIT: u8 = 0;
const TIER_NONE: u8 = 1;
const TIER_SSE42: u8 = 2;
const TIER_AVX: u8 = 3;
const TIER_AVX512: u8 = 4;
const TIER_AVX512_ICL: u8 = 5;

static CACHED_TIER: AtomicU8 = AtomicU8::new(TIER_UNINIT);

#[cold]
#[inline(never)]
fn init_tier() -> u8 {
    let has_sse42 = std::arch::is_x86_feature_detected!("sse4.2")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse3")
        && std::arch::is_x86_feature_detected!("sse2")
        && std::arch::is_x86_feature_detected!("sse")
        && std::arch::is_x86_feature_detected!("popcnt");
    let has_avx = has_sse42
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt");
    let has_avx512 = has_avx
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512dq");
    let has_avx512_icl = has_avx512
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("avx512bitalg")
        && std::arch::is_x86_feature_detected!("avx512vpopcntdq");
    let tier = if has_avx512_icl {
        TIER_AVX512_ICL
    } else if has_avx512 {
        TIER_AVX512
    } else if has_avx {
        TIER_AVX
    } else if has_sse42 {
        TIER_SSE42
    } else {
        TIER_NONE
    };
    CACHED_TIER.store(tier, Ordering::Relaxed);
    tier
}

#[inline(always)]
fn cached_tier() -> u8 {
    let t = CACHED_TIER.load(Ordering::Relaxed);
    if t != TIER_UNINIT { t } else { init_tier() }
}

#[derive(Clone, Copy, Debug)]
pub struct Sse42Descriptor(());

impl Sse42Descriptor {
    /// # Safety
    /// Caller must guarantee `sse4.2,sse4.1,ssse3,sse3,sse2,sse,popcnt` features are available.
    pub unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

impl SimdDescriptor128 for Sse42Descriptor {}

impl SimdDescriptor for Sse42Descriptor {
    const BYTES: usize = 16;
    const IS_EMULATED: bool = false;
    const HAS_FAST_BYTE_EXPAND_COMPRESS: bool = false;
    type Descriptor256 = Self;
    type Descriptor128 = Self;

    #[inline(always)]
    fn new() -> Option<Self> {
        if cfg!(all(target_feature = "sse4.2", target_feature = "popcnt"))
            || cached_tier() >= TIER_SSE42
        {
            // SAFETY: target features were verified via `cfg!` or cached runtime detection.
            Some(unsafe { Self::new_unchecked() })
        } else {
            None
        }
    }

    #[inline(always)]
    fn maybe_downgrade_256bit(self) -> Self::Descriptor256 {
        self
    }

    #[inline(always)]
    fn maybe_downgrade_128bit(self) -> Self::Descriptor128 {
        self
    }

    fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[target_feature(enable = "sse4.2,popcnt")]
        #[inline(never)]
        fn inner<R>(d: Sse42Descriptor, f: impl FnOnce(Sse42Descriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `sse4.2,popcnt`.
        unsafe { inner(self, f) }
    }

    #[cold]
    #[inline(never)]
    fn call_cold<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[cold]
        #[target_feature(enable = "sse4.2,popcnt")]
        #[inline(never)]
        fn inner<R>(d: Sse42Descriptor, f: impl FnOnce(Sse42Descriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `sse4.2,popcnt`.
        unsafe { inner(self, f) }
    }

    #[inline(always)]
    fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[target_feature(enable = "sse4.2,popcnt")]
        #[inline]
        fn inner<R>(d: Sse42Descriptor, f: impl FnOnce(Sse42Descriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `sse4.2,popcnt`.
        unsafe { inner(self, f) }
    }

    #[inline(always)]
    fn prefetch_t0<T: ?Sized>(self, r: &T) {
        // SAFETY: descriptor invariant guarantees `sse4.2` (which implies `sse`).
        unsafe { arch_ops::prefetch_t0(r) };
    }

    #[inline(always)]
    fn prefetch_et0<T: ?Sized>(self, r: &T) {
        // SAFETY: descriptor invariant guarantees `sse4.2` (which implies `sse`).
        unsafe { arch_ops::prefetch_et0(r) };
    }

    #[inline(always)]
    fn try_sse42<F: TypeFamily<Self> + TypeFamily<Sse42Descriptor>, P, IndRet>(
        self,
        p: P,
        d_args: <F as TypeFamily<Self>>::Args,
        f: impl FnOnce(
            Sse42Descriptor,
            P,
            <F as TypeFamily<Sse42Descriptor>>::Args,
        ) -> <F as TypeFamily<Sse42Descriptor>>::Ret<IndRet>,
    ) -> Result<<F as TypeFamily<Self>>::Ret<IndRet>, (P, <F as TypeFamily<Self>>::Args)> {
        self.call_inlined(
            #[inline(always)]
            |d| Ok(f(d, p, d_args)),
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AvxDescriptor(());

impl AvxDescriptor {
    /// # Safety
    /// Caller must guarantee `avx2,avx,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,sse4.1,ssse3,sse3,sse2,sse,popcnt` features are available.
    pub unsafe fn new_unchecked() -> Self {
        Self(())
    }

    #[inline(always)]
    pub fn as_sse42(&self) -> Sse42Descriptor {
        // SAFETY: `AvxDescriptor` invariant is a strict superset of `Sse42Descriptor`, including `sse4.2`..`sse` and `popcnt`.
        unsafe { Sse42Descriptor::new_unchecked() }
    }
}

impl SimdDescriptor for AvxDescriptor {
    const BYTES: usize = 32;
    const IS_EMULATED: bool = false;
    const HAS_FAST_BYTE_EXPAND_COMPRESS: bool = false;
    type Descriptor256 = Self;
    type Descriptor128 = Sse42Descriptor;

    #[inline(always)]
    fn new() -> Option<Self> {
        if cfg!(all(
            target_feature = "avx2",
            target_feature = "fma",
            target_feature = "f16c",
            target_feature = "bmi1",
            target_feature = "bmi2",
            target_feature = "lzcnt",
            target_feature = "sse4.2",
            target_feature = "popcnt",
        )) || cached_tier() >= TIER_AVX
        {
            // SAFETY: target features were verified via `cfg!` or cached runtime detection.
            Some(unsafe { Self::new_unchecked() })
        } else {
            None
        }
    }

    #[inline(always)]
    fn maybe_downgrade_256bit(self) -> Self::Descriptor256 {
        self
    }

    #[inline(always)]
    fn maybe_downgrade_128bit(self) -> Self::Descriptor128 {
        self.as_sse42()
    }

    fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt")]
        #[inline(never)]
        fn inner<R>(d: AvxDescriptor, f: impl FnOnce(AvxDescriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt`.
        unsafe { inner(self, f) }
    }

    #[cold]
    #[inline(never)]
    fn call_cold<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[cold]
        #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt")]
        #[inline(never)]
        fn inner<R>(d: AvxDescriptor, f: impl FnOnce(AvxDescriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt`.
        unsafe { inner(self, f) }
    }

    #[inline(always)]
    fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt")]
        #[inline]
        fn inner<R>(d: AvxDescriptor, f: impl FnOnce(AvxDescriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt`.
        unsafe { inner(self, f) }
    }

    #[inline(always)]
    fn prefetch_t0<T: ?Sized>(self, r: &T) {
        // SAFETY: descriptor invariant guarantees `sse4.2` (which implies `sse`).
        unsafe { arch_ops::prefetch_t0(r) };
    }

    #[inline(always)]
    fn prefetch_et0<T: ?Sized>(self, r: &T) {
        // SAFETY: descriptor invariant guarantees `sse4.2` (which implies `sse`).
        unsafe { arch_ops::prefetch_et0(r) };
    }

    #[inline(always)]
    fn try_avx<F: TypeFamily<Self> + TypeFamily<AvxDescriptor>, P, IndRet>(
        self,
        p: P,
        d_args: <F as TypeFamily<Self>>::Args,
        f: impl FnOnce(
            AvxDescriptor,
            P,
            <F as TypeFamily<AvxDescriptor>>::Args,
        ) -> <F as TypeFamily<AvxDescriptor>>::Ret<IndRet>,
    ) -> Result<<F as TypeFamily<Self>>::Ret<IndRet>, (P, <F as TypeFamily<Self>>::Args)> {
        self.call_inlined(
            #[inline(always)]
            |d| Ok(f(d, p, d_args)),
        )
    }
}

#[derive(Clone, Copy)]
pub struct Avx512<const ICL: bool>(());

pub type Avx512Descriptor = Avx512<false>;
pub type Avx512IclDescriptor = Avx512<true>;

impl<const ICL: bool> std::fmt::Debug for Avx512<ICL> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if ICL {
            "Avx512IclDescriptor"
        } else {
            "Avx512Descriptor"
        })
    }
}

impl<const ICL: bool> Avx512<ICL> {
    #[inline(always)]
    pub fn as_avx512(&self) -> Avx512Descriptor {
        // SAFETY: both `Avx512<false>` and `Avx512<true>` guarantee base AVX-512 (`avx512f..dq`).
        unsafe { Avx512Descriptor::new_unchecked() }
    }

    #[inline(always)]
    pub fn as_avx(&self) -> AvxDescriptor {
        // SAFETY: `Avx512<ICL>` invariant is a strict superset of `AvxDescriptor`, including `avx2`..`sse` and `popcnt`.
        unsafe { AvxDescriptor::new_unchecked() }
    }

    #[inline(always)]
    pub(super) fn as_icl(self) -> Option<Avx512IclDescriptor> {
        if ICL {
            // SAFETY: `ICL == true` guarantees the `Avx512IclDescriptor` invariant.
            Some(unsafe { Avx512IclDescriptor::new_unchecked() })
        } else {
            None
        }
    }
}

impl Avx512Descriptor {
    /// # Safety
    /// Caller must guarantee `avx512f,avx512bw,avx512vl,avx512dq,avx2,avx,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,sse4.1,ssse3,sse3,sse2,sse,popcnt` features are available.
    pub unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

impl Avx512IclDescriptor {
    /// # Safety
    /// Caller must guarantee `avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx512bitalg,avx512vpopcntdq,avx2,avx,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,sse4.1,ssse3,sse3,sse2,sse,popcnt` features are available.
    pub unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

macro_rules! impl_avx512_descriptor {
    ($descr:ident, $fast_byte_ec:expr, $tier:ident, [$($tf:literal),+ $(,)?], $enable:literal, $try_method:ident) => {
        impl SimdDescriptor for $descr {
            const BYTES: usize = 64;
            const IS_EMULATED: bool = false;
            const HAS_FAST_BYTE_EXPAND_COMPRESS: bool = $fast_byte_ec;
            type Descriptor256 = AvxDescriptor;
            type Descriptor128 = Sse42Descriptor;

            #[inline(always)]
            fn new() -> Option<Self> {
                if cfg!(all($(target_feature = $tf),+)) || cached_tier() >= $tier {
                    // SAFETY: target features were verified via `cfg!` or cached runtime detection.
                    Some(unsafe { Self::new_unchecked() })
                } else {
                    None
                }
            }

            #[inline(always)]
            fn maybe_downgrade_256bit(self) -> Self::Descriptor256 {
                self.as_avx()
            }

            #[inline(always)]
            fn maybe_downgrade_128bit(self) -> Self::Descriptor128 {
                self.as_avx().as_sse42()
            }

            fn call<R>(self, f: impl FnOnce(Self) -> R) -> R {
                #[target_feature(enable = $enable)]
                #[inline(never)]
                fn inner<R>(d: $descr, f: impl FnOnce($descr) -> R) -> R {
                    f(d)
                }
                // SAFETY: descriptor invariant guarantees the target features in `$enable`.
                unsafe { inner(self, f) }
            }

            #[cold]
            #[inline(never)]
            fn call_cold<R>(self, f: impl FnOnce(Self) -> R) -> R {
                #[cold]
                #[target_feature(enable = $enable)]
                #[inline(never)]
                fn inner<R>(d: $descr, f: impl FnOnce($descr) -> R) -> R {
                    f(d)
                }
                // SAFETY: descriptor invariant guarantees the target features in `$enable`.
                unsafe { inner(self, f) }
            }

            #[inline(always)]
            fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
                #[target_feature(enable = $enable)]
                #[inline]
                fn inner<R>(d: $descr, f: impl FnOnce($descr) -> R) -> R {
                    f(d)
                }
                // SAFETY: descriptor invariant guarantees the target features in `$enable`.
                unsafe { inner(self, f) }
            }

            #[inline(always)]
            fn prefetch_t0<T: ?Sized>(self, r: &T) {
                // SAFETY: descriptor invariant guarantees `sse4.2` (which implies `sse`).
                unsafe { arch_ops::prefetch_t0(r) };
            }

            #[inline(always)]
            fn prefetch_et0<T: ?Sized>(self, r: &T) {
                // SAFETY: descriptor invariant guarantees `sse4.2` (which implies `sse`).
                unsafe { arch_ops::prefetch_et0(r) };
            }

            #[inline(always)]
            fn $try_method<F: TypeFamily<Self> + TypeFamily<$descr>, P, IndRet>(
                self,
                p: P,
                d_args: <F as TypeFamily<Self>>::Args,
                f: impl FnOnce(
                    $descr,
                    P,
                    <F as TypeFamily<$descr>>::Args,
                ) -> <F as TypeFamily<$descr>>::Ret<IndRet>,
            ) -> Result<<F as TypeFamily<Self>>::Ret<IndRet>, (P, <F as TypeFamily<Self>>::Args)>
            {
                self.call_inlined(
                    #[inline(always)]
                    |d| Ok(f(d, p, d_args)),
                )
            }
        }
    };
}

impl_avx512_descriptor!(
    Avx512Descriptor,
    false,
    TIER_AVX512,
    [
        "avx512f", "avx512bw", "avx512vl", "avx512dq", "avx2", "fma", "f16c", "bmi1", "bmi2",
        "lzcnt", "sse4.2", "popcnt",
    ],
    "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt",
    try_avx512
);

impl_avx512_descriptor!(
    Avx512IclDescriptor,
    true,
    TIER_AVX512_ICL,
    [
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512dq",
        "avx512vbmi",
        "avx512vbmi2",
        "avx512bitalg",
        "avx512vpopcntdq",
        "avx2",
        "fma",
        "f16c",
        "bmi1",
        "bmi2",
        "lzcnt",
        "sse4.2",
        "popcnt",
    ],
    "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx512bitalg,avx512vpopcntdq,avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt",
    try_avx512icl
);

#[allow(unused_macros)]
macro_rules! impl_x86_call {
    ($descr:ident, $feat:literal, $d:expr, || -> $ret:ty $body:block) => {{
        #[target_feature(enable = $feat)]
        #[inline]
        fn inner() -> $ret $body
        let _d: $crate::x86_64::$descr = $d;
        // SAFETY: descriptor invariant guarantees required target features.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner() }
    }};
    ($descr:ident, $feat:literal, $d:expr, |$($arg:ident : $aty:ty),+ $(,)?| $(-> $ret:ty)? $body:block) => {{
        #[target_feature(enable = $feat)]
        #[inline]
        fn inner($($arg: $aty),+) $(-> $ret)? $body
        let _d: $crate::x86_64::$descr = $d;
        // SAFETY: descriptor invariant guarantees required target features.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner($($arg),+) }
    }};
}

#[allow(unused_macros)]
macro_rules! sse42_call {
    ($d:expr, $($rest:tt)*) => {
        $crate::x86_64::impl_x86_call!(Sse42Descriptor, "sse4.2,popcnt", $d, $($rest)*)
    };
}

#[allow(unused_macros)]
macro_rules! sse42_shift {
    ($d:expr, $amt:ident, |$a:ident : $aty:ty| -> $ret:ty $body:block) => {{
        #[target_feature(enable = "sse4.2,popcnt")]
        #[inline]
        fn inner<const $amt: u32>($a: $aty) -> $ret $body
        let _d: $crate::x86_64::Sse42Descriptor = $d;
        // SAFETY: descriptor invariant guarantees `sse4.2,popcnt`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner::<$amt>($a) }
    }};
}

#[allow(unused_imports)]
pub(super) use {sse42_call, sse42_shift};

#[allow(unused_macros)]
macro_rules! avx_call {
    ($d:expr, $($rest:tt)*) => {
        $crate::x86_64::impl_x86_call!(
            AvxDescriptor,
            "avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt",
            $d,
            $($rest)*
        )
    };
}

#[allow(unused_macros)]
macro_rules! avx_shift {
    ($d:expr, $amt:ident, |$a:ident : $aty:ty| -> $ret:ty $body:block) => {{
        #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt")]
        #[inline]
        fn inner<const $amt: u32>($a: $aty) -> $ret $body
        let _d: $crate::x86_64::AvxDescriptor = $d;
        // SAFETY: descriptor invariant guarantees `avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner::<$amt>($a) }
    }};
}

#[allow(unused_imports)]
pub(super) use {avx_call, avx_shift};

#[allow(unused_macros)]
macro_rules! avx512_call {
    ($d:expr, $($rest:tt)*) => {
        $crate::x86_64::impl_x86_call!(
            Avx512Descriptor,
            "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt",
            $d.as_avx512(),
            $($rest)*
        )
    };
}

#[allow(unused_macros)]
macro_rules! avx512_shift {
    ($d:expr, $amt:ident, |$a:ident : $aty:ty| -> $ret:ty $body:block) => {{
        #[target_feature(
            enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt"
        )]
        #[inline]
        fn inner<const $amt: u32>($a: $aty) -> $ret $body
        let _d: $crate::x86_64::Avx512Descriptor = $d.as_avx512();
        // SAFETY: descriptor invariant guarantees `avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner::<$amt>($a) }
    }};
}

#[allow(unused_macros)]
macro_rules! avx512icl_call {
    ($d:expr, $($rest:tt)*) => {
        $crate::x86_64::impl_x86_call!(
            Avx512IclDescriptor,
            "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx512bitalg,avx512vpopcntdq,avx2,fma,f16c,bmi1,bmi2,lzcnt,sse4.2,popcnt",
            $d,
            $($rest)*
        )
    };
}

#[allow(unused_imports)]
pub(crate) use impl_x86_call;
#[allow(unused_imports)]
pub(super) use {avx512_call, avx512_shift, avx512icl_call};

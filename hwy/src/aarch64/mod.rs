// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(unsafe_code, unused_unsafe)]
#![allow(clippy::identity_op)]

pub(super) mod arch_ops;
pub(super) mod neon;

use std::sync::atomic::{AtomicU8, Ordering};

use crate::{SimdDescriptor, SimdDescriptor128, TypeFamily};

static CACHED_NEON: AtomicU8 = AtomicU8::new(0);

#[cold]
#[inline(never)]
fn init_neon() -> u8 {
    let val = if std::arch::is_aarch64_feature_detected!("neon") {
        2
    } else {
        1
    };
    CACHED_NEON.store(val, Ordering::Relaxed);
    val
}

#[inline(always)]
fn cached_neon() -> u8 {
    let v = CACHED_NEON.load(Ordering::Relaxed);
    if v != 0 { v } else { init_neon() }
}

#[derive(Clone, Copy, Debug)]
pub struct NeonDescriptor(());

impl NeonDescriptor {
    /// # Safety
    /// Caller must guarantee `neon` features are available.
    pub unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

impl SimdDescriptor128 for NeonDescriptor {}

impl SimdDescriptor for NeonDescriptor {
    const BYTES: usize = 16;
    const IS_EMULATED: bool = false;
    const HAS_FAST_BYTE_EXPAND_COMPRESS: bool = false;
    type Descriptor256 = Self;
    type Descriptor128 = Self;

    #[inline(always)]
    fn new() -> Option<Self> {
        if cfg!(target_feature = "neon") || cached_neon() == 2 {
            // SAFETY: target feature was verified via `cfg!` or cached runtime detection.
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
        #[target_feature(enable = "neon")]
        #[inline(never)]
        fn inner<R>(d: NeonDescriptor, f: impl FnOnce(NeonDescriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `neon`.
        unsafe { inner(self, f) }
    }

    #[cold]
    #[inline(never)]
    fn call_cold<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[cold]
        #[target_feature(enable = "neon")]
        #[inline(never)]
        fn inner<R>(d: NeonDescriptor, f: impl FnOnce(NeonDescriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `neon`.
        unsafe { inner(self, f) }
    }

    #[inline(always)]
    fn call_inlined<R>(self, f: impl FnOnce(Self) -> R) -> R {
        #[target_feature(enable = "neon")]
        #[inline]
        fn inner<R>(d: NeonDescriptor, f: impl FnOnce(NeonDescriptor) -> R) -> R {
            f(d)
        }
        // SAFETY: descriptor invariant guarantees `neon`.
        unsafe { inner(self, f) }
    }

    #[inline(always)]
    fn prefetch_t0<T: ?Sized>(self, r: &T) {
        // SAFETY: descriptor invariant guarantees `neon`.
        unsafe { arch_ops::prefetch_t0(r) };
    }

    #[inline(always)]
    fn prefetch_et0<T: ?Sized>(self, r: &T) {
        // SAFETY: descriptor invariant guarantees `neon`.
        unsafe { arch_ops::prefetch_et0(r) };
    }

    #[inline(always)]
    fn try_neon<F: TypeFamily<Self> + TypeFamily<NeonDescriptor>, P, IndRet>(
        self,
        p: P,
        d_args: <F as TypeFamily<Self>>::Args,
        f: impl FnOnce(
            NeonDescriptor,
            P,
            <F as TypeFamily<NeonDescriptor>>::Args,
        ) -> <F as TypeFamily<NeonDescriptor>>::Ret<IndRet>,
    ) -> Result<<F as TypeFamily<Self>>::Ret<IndRet>, (P, <F as TypeFamily<Self>>::Args)> {
        self.call_inlined(
            #[inline(always)]
            |d| Ok(f(d, p, d_args)),
        )
    }
}

#[allow(unused_macros)]
macro_rules! neon_call {
    ($d:expr, || -> $ret:ty $body:block) => {{
        #[target_feature(enable = "neon")]
        #[inline]
        fn inner() -> $ret $body
        let _d: $crate::aarch64::NeonDescriptor = $d;
        // SAFETY: descriptor invariant guarantees `neon`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner() }
    }};
    ($d:expr, |$($arg:ident : $aty:ty),+ $(,)?| $(-> $ret:ty)? $body:block) => {{
        #[target_feature(enable = "neon")]
        #[inline]
        fn inner($($arg: $aty),+) $(-> $ret)? $body
        let _d: $crate::aarch64::NeonDescriptor = $d;
        // SAFETY: descriptor invariant guarantees `neon`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner($($arg),+) }
    }};
}

#[allow(unused_macros)]
macro_rules! neon_shift {
    ($d:expr, $amt:ident, |$a:ident : $aty:ty| -> $ret:ty $body:block) => {{
        #[target_feature(enable = "neon")]
        #[inline]
        fn inner<const $amt: u32>($a: $aty) -> $ret $body
        let _d: $crate::aarch64::NeonDescriptor = $d;
        // SAFETY: descriptor invariant guarantees `neon`.
        #[allow(unsafe_code, unused_unsafe)]
        unsafe { inner::<$amt>($a) }
    }};
}

#[allow(unused_imports)]
pub(super) use {neon_call, neon_shift};

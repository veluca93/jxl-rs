// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::{
    ArithElement, ComparableElement, DemoteTo, Emu128Descriptor, F32Vec, F64Vec, FloatElement,
    I8Vec, I16Vec, I32Vec, I64Vec, IntElement, MaskPack2, MaskPack4, MaskWidth, MulElement,
    PromoteTo, SatElement, SignedElement, SimdBlock128, SimdDescriptor, SimdElement, SimdMask,
    SimdVec, U8Vec, U16Vec, U32Vec, U64Vec, W8, W16, W32, W64, simd_specialize, simd_test,
};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn fill_inputs<T: Copy>(
    seed: u64,
    n: usize,
    boundary: &[T],
    mut from_rng: impl FnMut(&mut Rng) -> T,
) -> Vec<T> {
    let mut rng = Rng(seed.max(1));
    let total = n.max(boundary.len()).next_multiple_of(64);
    (0..total)
        .map(|i| {
            if i < boundary.len() {
                boundary[i]
            } else {
                from_rng(&mut rng)
            }
        })
        .collect()
}

trait TestScalar: SimdElement + PartialEq {
    fn boundary() -> Vec<Self>;
    fn from_rng(rng: &mut Rng) -> Self;
    fn check_eq(expected: Self, actual: Self, ctx: &str) {
        assert_eq!(expected, actual, "{ctx}");
    }
}

impl TestScalar for f32 {
    fn boundary() -> Vec<Self> {
        vec![
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -1.5, -2.5, 123.75, -123.75, 1e-4, -1e4,
        ]
    }
    fn from_rng(rng: &mut Rng) -> Self {
        let m = (rng.next_u64() & 0xFFFF) as f32 / 1024.0;
        let s = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        s * (0.25 + m)
    }
    fn check_eq(e: Self, a: Self, ctx: &str) {
        if e == 0.0 && a == 0.0 {
            return;
        }
        assert!(
            (e - a).abs() <= 1e-6 * (1.0 + e.abs().max(a.abs())),
            "{ctx}: expected {e}, got {a}"
        );
    }
}

impl TestScalar for f64 {
    fn boundary() -> Vec<Self> {
        vec![
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -1.5, -2.5, 123.75, -123.75, 1e-8, -1e8,
        ]
    }
    fn from_rng(rng: &mut Rng) -> Self {
        let m = (rng.next_u64() & 0xFFFF_FFFF) as f64 / 65536.0;
        let s = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        s * (0.25 + m)
    }
    fn check_eq(e: Self, a: Self, ctx: &str) {
        if e == 0.0 && a == 0.0 {
            return;
        }
        assert!(
            (e - a).abs() <= 1e-12 * (1.0 + e.abs().max(a.abs())),
            "{ctx}: expected {e}, got {a}"
        );
    }
}

macro_rules! impl_test_scalar_int {
    ($($t:ty),*) => {
        $(impl TestScalar for $t {
            fn boundary() -> Vec<Self> {
                vec![0, 1, <$t>::MIN, <$t>::MAX, <$t>::MIN.wrapping_add(1), <$t>::MAX.wrapping_sub(1), 7 as $t, (!0u64) as $t, 0x55u64 as $t, 0xAAu64 as $t]
            }
            fn from_rng(rng: &mut Rng) -> Self {
                rng.next_u64() as $t
            }
        })*
    };
}
impl_test_scalar_int!(i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! check_against_emu {
    ($d:expr, $t:ty, $d_ty:ty, $a:expr, $b:expr, $c:expr, |$darg:ident, $va:ident, $vb:ident, $vc:ident| $body:expr, $ctx:expr) => {{
        let ed = Emu128Descriptor::new().unwrap();
        let elen = SimdVec::<$t, Emu128Descriptor>::LEN;
        let dlen = SimdVec::<$t, $d_ty>::LEN;
        let mut out_d = vec![<$t>::default(); dlen];
        let mut out_e = vec![<$t>::default(); dlen];
        for off in (0..$a.len().min($b.len()).min($c.len()) - dlen + 1).step_by(dlen) {
            let va = SimdVec::<$t, $d_ty>::load($d, &$a[off..]);
            let vb = SimdVec::<$t, $d_ty>::load($d, &$b[off..]);
            let vc = SimdVec::<$t, $d_ty>::load($d, &$c[off..]);
            let res_d = {
                let ($darg, $va, $vb, $vc) = ($d, va, vb, vc);
                $body
            };
            res_d.store(&mut out_d);
            for chunk in (0..dlen).step_by(elen) {
                let eva = SimdVec::<$t, Emu128Descriptor>::load(ed, &$a[off + chunk..]);
                let evb = SimdVec::<$t, Emu128Descriptor>::load(ed, &$b[off + chunk..]);
                let evc = SimdVec::<$t, Emu128Descriptor>::load(ed, &$c[off + chunk..]);
                let res_e = {
                    let ($darg, $va, $vb, $vc) = (ed, eva, evb, evc);
                    $body
                };
                res_e.store(&mut out_e[chunk..]);
            }
            for i in 0..dlen {
                TestScalar::check_eq(out_e[i], out_d[i], $ctx);
            }
        }
    }};
}

fn test_lane_arith_cmp<T: TestScalar + ComparableElement + MulElement, D: SimdDescriptor>(
    d: D,
    seed: u64,
) {
    let bnd = T::boundary();
    let a = fill_inputs(seed, 64, &bnd, T::from_rng);
    let rev: Vec<T> = bnd.iter().copied().rev().collect();
    let b = fill_inputs(seed ^ 0x9E37_79B9_7F4A_7C15, 64, &rev, T::from_rng);
    let c = fill_inputs(seed ^ 0xBF58_476D_1CE4_E5B9, 64, &bnd, T::from_rng);

    check_against_emu!(d, T, D, a, b, c, |_d, va, vb, _vc| va + vb, "add");
    check_against_emu!(d, T, D, a, b, c, |_d, va, vb, _vc| va - vb, "sub");
    check_against_emu!(d, T, D, a, b, c, |_d, va, vb, _vc| va * vb, "mul");
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, _vc| {
            let mut x = va;
            x += vb;
            x -= va;
            x *= vb;
            x
        },
        "assign"
    );
    check_against_emu!(d, T, D, a, b, c, |_d, va, vb, _vc| va.min(vb), "min");
    check_against_emu!(d, T, D, a, b, c, |_d, va, vb, _vc| va.max(vb), "max");
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, vc| va.eq(vb).if_then_else(va, vc),
        "eq"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, vc| va.gt(vb).if_then_else(va, vc),
        "gt"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, vc| va.lt(vb).if_then_else(va, vc),
        "lt"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, vc| va.ge(vb).if_then_else(va, vc),
        "ge"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, vc| va.le(vb).if_then_else(va, vc),
        "le"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, _vc| va.eq_zero().if_then_else_zero(vb),
        "eqz_zero"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, vb, _vc| va.eq_zero().if_then_zero_else(vb),
        "eqz_zero_else"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        c,
        |_d, va, _vb, vc| va.eq(va).if_then_zero_else(vc),
        "zero_else"
    );

    let dlen = SimdVec::<T, D>::LEN;
    let va = SimdVec::load(d, &a);
    assert_eq!(SimdVec::<T, _>::zero(d).extract_lane0(), T::default());
    assert_eq!(SimdVec::splat(d, a[3]).extract_lane0(), a[3]);
    assert_eq!(va.extract_lane0(), a[0]);

    let mut arr = SimdVec::<T, D>::make_array_slice(&a[..dlen])[0];
    SimdVec::<T, D>::load_array(d, &arr)
        .bitcast::<u8>()
        .bitcast::<T>()
        .store_array(&mut arr);
    assert_eq!(arr.as_ref(), &a[..dlen]);
    let mut dst_mut = vec![T::default(); dlen];
    SimdVec::<T, D>::make_array_slice_mut(&mut dst_mut)[0] = arr;
    assert_eq!(dst_mut, a[..dlen]);
}

#[inline]
fn test_interleave<T: TestScalar + PartialEq, D: SimdDescriptor>(d: D, seed: u64) {
    let bnd = T::boundary();
    let len = SimdVec::<T, D>::LEN;
    let total = 4 * len;
    let src = fill_inputs(seed, total, &bnd, T::from_rng);
    let va = SimdVec::load(d, &src);
    let vb = SimdVec::load(d, &src[len..]);
    let vc = SimdVec::load(d, &src[2 * len..]);
    let vd = SimdVec::load(d, &src[3 * len..]);

    let mut buf2 = vec![T::default(); 2 * len];
    SimdVec::store_interleaved_2(va, vb, &mut buf2);
    for i in 0..len {
        assert_eq!(buf2[2 * i], src[i]);
        assert_eq!(buf2[2 * i + 1], src[len + i]);
    }
    let (da, db) = SimdVec::load_deinterleaved_2(d, &buf2);
    let mut out = vec![T::default(); len];
    da.store(&mut out);
    assert_eq!(out, src[..len]);
    db.store(&mut out);
    assert_eq!(out, src[len..2 * len]);

    let mut buf3 = vec![T::default(); 3 * len];
    SimdVec::store_interleaved_3(va, vb, vc, &mut buf3);
    for i in 0..len {
        assert_eq!(buf3[3 * i], src[i]);
        assert_eq!(buf3[3 * i + 1], src[len + i]);
        assert_eq!(buf3[3 * i + 2], src[2 * len + i]);
    }
    let (la, lb, lc) = SimdVec::load_deinterleaved_3(d, &buf3);
    la.store(&mut out);
    assert_eq!(out, src[..len]);
    lb.store(&mut out);
    assert_eq!(out, src[len..2 * len]);
    lc.store(&mut out);
    assert_eq!(out, src[2 * len..3 * len]);

    let mut buf4 = vec![T::default(); 4 * len];
    SimdVec::store_interleaved_4(va, vb, vc, vd, &mut buf4);
    for i in 0..len {
        assert_eq!(buf4[4 * i], src[i]);
        assert_eq!(buf4[4 * i + 1], src[len + i]);
        assert_eq!(buf4[4 * i + 2], src[2 * len + i]);
        assert_eq!(buf4[4 * i + 3], src[3 * len + i]);
    }
    let (fa, fb, fc, fd) = SimdVec::load_deinterleaved_4(d, &buf4);
    fa.store(&mut out);
    assert_eq!(out, src[..len]);
    fb.store(&mut out);
    assert_eq!(out, src[len..2 * len]);
    fc.store(&mut out);
    assert_eq!(out, src[2 * len..3 * len]);
    fd.store(&mut out);
    assert_eq!(out, src[3 * len..4 * len]);

    let (b128_0, b128_1) = va.interleave_blocks_128(vb);
    let mut out2 = vec![T::default(); len];
    b128_0.store(&mut out);
    b128_1.store(&mut out2);
    if D::BYTES == 16 {
        assert_eq!(out, src[..len]);
        assert_eq!(out2, src[len..2 * len]);
    } else {
        let blk = 16 / std::mem::size_of::<T>();
        for pair in (0..D::BYTES / 16).step_by(2) {
            assert_eq!(
                &out[pair * blk..(pair + 1) * blk],
                &src[pair * blk..(pair + 1) * blk]
            );
            assert_eq!(
                &out[(pair + 1) * blk..(pair + 2) * blk],
                &src[len + pair * blk..len + (pair + 1) * blk]
            );
            assert_eq!(
                &out2[pair * blk..(pair + 1) * blk],
                &src[(pair + 1) * blk..(pair + 2) * blk]
            );
            assert_eq!(
                &out2[(pair + 1) * blk..(pair + 2) * blk],
                &src[len + (pair + 1) * blk..len + (pair + 2) * blk]
            );
        }
    }

    let (b256_0, b256_1) = va.interleave_blocks_256(vb);
    b256_0.store(&mut out);
    b256_1.store(&mut out2);
    if D::BYTES <= 32 {
        assert_eq!(out, src[..len]);
        assert_eq!(out2, src[len..2 * len]);
    } else {
        let half = len / 2;
        assert_eq!(&out[..half], &src[..half]);
        assert_eq!(&out[half..], &src[len..len + half]);
        assert_eq!(&out2[..half], &src[half..len]);
        assert_eq!(&out2[half..], &src[len + half..2 * len]);
    }
}

#[inline]
fn test_signed_ops<T: TestScalar + SignedElement + MulElement, D: SimdDescriptor>(d: D, seed: u64) {
    let bnd = T::boundary();
    let a = fill_inputs(seed, 64, &bnd, T::from_rng);
    check_against_emu!(d, T, D, a, a, a, |_d, va, _vb, _vc| -va, "neg_op");
    check_against_emu!(d, T, D, a, a, a, |_d, va, _vb, _vc| va.neg(), "neg_fn");
    check_against_emu!(d, T, D, a, a, a, |_d, va, _vb, _vc| va.abs(), "abs");
    check_against_emu!(
        d,
        T,
        D,
        a,
        a,
        a,
        |_d, va, vb, vc| va.lt_zero().if_then_else(vb, vc),
        "lt_zero"
    );
}

#[inline]
fn test_float_ops<T, D: SimdDescriptor>(d: D, seed: u64)
where
    T: TestScalar + FloatElement + PartialOrd + std::ops::Neg<Output = T>,
    f64: From<T>,
{
    let bnd = T::boundary();
    let a = fill_inputs(seed, 64, &bnd, T::from_rng);
    let b = fill_inputs(seed ^ 17, 64, &a[..8], T::from_rng);
    let c = fill_inputs(seed ^ 33, 64, &bnd, T::from_rng);
    let nonzero: Vec<T> = b
        .iter()
        .map(|&v| if v == T::default() { bnd[2] } else { v })
        .collect();
    let pos: Vec<T> = a
        .iter()
        .map(|&v| if v < T::default() { -v } else { v })
        .collect();

    check_against_emu!(d, T, D, a, nonzero, c, |_d, va, vb, _vc| va / vb, "div_op");
    check_against_emu!(
        d,
        T,
        D,
        a,
        nonzero,
        c,
        |_d, va, vb, _vc| va.div(vb),
        "div_fn"
    );
    check_against_emu!(d, T, D, pos, a, a, |_d, va, _vb, _vc| va.sqrt(), "sqrt");
    check_against_emu!(d, T, D, a, a, a, |_d, va, _vb, _vc| va.floor(), "floor");
    check_against_emu!(d, T, D, a, a, a, |_d, va, _vb, _vc| va.ceil(), "ceil");
    check_against_emu!(d, T, D, a, a, a, |_d, va, _vb, _vc| va.round(), "round");
    check_against_emu!(d, T, D, a, a, a, |_d, va, _vb, _vc| va.trunc(), "trunc");
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        a,
        |_d, va, vb, _vc| va.copysign(vb),
        "copysign"
    );

    let len = SimdVec::<T, D>::LEN;
    let va = SimdVec::load(d, &a);
    let vb = SimdVec::load(d, &b);
    let vc = SimdVec::load(d, &c);
    let mut fma_out = vec![T::default(); len];
    let mut fnma_out = vec![T::default(); len];
    va.mul_add(vb, vc).store(&mut fma_out);
    va.neg_mul_add(vb, vc).store(&mut fnma_out);
    for i in 0..len {
        let (x, y, z) = (f64::from(a[i]), f64::from(b[i]), f64::from(c[i]));
        let scale = (x * y).abs() + z.abs();
        let e1 = x.mul_add(y, z);
        let e2 = (-x).mul_add(y, z);
        assert!((f64::from(fma_out[i]) - e1).abs() <= 1e-5 * (1.0 + scale));
        assert!((f64::from(fnma_out[i]) - e2).abs() <= 1e-5 * (1.0 + scale));
    }
}

#[inline]
fn test_int_ops<T: TestScalar + IntElement, D: SimdDescriptor, const MID: u32, const HI: u32>(
    d: D,
    seed: u64,
) {
    let bnd = T::boundary();
    let a = fill_inputs(seed, 64, &bnd, T::from_rng);
    let b = fill_inputs(seed ^ 55, 64, &bnd, T::from_rng);
    let cnts: Vec<T> = (0..a.len())
        .map(|i| T::from_u8((i as u32 % <T as crate::sealed::IntElement>::BITS) as u8))
        .collect();

    check_against_emu!(d, T, D, a, b, cnts, |_d, va, vb, _vc| va & vb, "band");
    check_against_emu!(d, T, D, a, b, cnts, |_d, va, vb, _vc| va | vb, "bor");
    check_against_emu!(d, T, D, a, b, cnts, |_d, va, vb, _vc| va ^ vb, "bxor");
    check_against_emu!(d, T, D, a, b, cnts, |_d, va, _vb, _vc| !va, "bnot");
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, vb, _vc| va.andnot(vb),
        "andnot"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| crate::shl!(va, 0),
        "shl0"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| crate::shr!(va, 0),
        "shr0"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| crate::shl!(va, 1),
        "shl1"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| crate::shr!(va, 1),
        "shr1"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.shl::<MID>(),
        "shl_mid"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.shr::<MID>(),
        "shr_mid"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.shl::<HI>(),
        "shl_hi"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.shr::<HI>(),
        "shr_hi"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.shl_vec(_vc),
        "shl_vec"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.shr_vec(_vc),
        "shr_vec"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.count_ones(),
        "count_ones"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.leading_zeros(),
        "clz"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        cnts,
        |_d, va, _vb, _vc| va.trailing_zeros(),
        "ctz"
    );
}

#[inline]
fn test_sat_ops<T: TestScalar + SatElement, D: SimdDescriptor>(d: D, seed: u64) {
    let bnd = T::boundary();
    let a = fill_inputs(seed, 64, &bnd, T::from_rng);
    let b = fill_inputs(seed ^ 77, 64, &bnd, T::from_rng);
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        a,
        |_d, va, vb, _vc| va.sat_add(vb),
        "sat_add"
    );
    check_against_emu!(
        d,
        T,
        D,
        a,
        b,
        a,
        |_d, va, vb, _vc| va.sat_sub(vb),
        "sat_sub"
    );
}

#[inline]
fn test_promote_demote<N, W, D: SimdDescriptor>(
    d: D,
    seed: u64,
    expected_lo_hi: fn(&[N]) -> Vec<W>,
    expected_demote: fn(&[W]) -> Vec<N>,
) where
    N: TestScalar + PromoteTo<W>,
    W: TestScalar + DemoteTo<N>,
{
    let nlen = SimdVec::<N, D>::LEN;
    let wlen = SimdVec::<W, D>::LEN;
    let src = fill_inputs(seed, nlen, &N::boundary(), N::from_rng);
    let vn = SimdVec::load(d, &src);
    let (mut lo, mut hi) = (vec![W::default(); wlen], vec![W::default(); wlen]);
    vn.promote_lo().store(&mut lo);
    vn.promote_hi().store(&mut hi);
    let exp = expected_lo_hi(&src[..nlen]);
    assert_eq!(lo, exp[..wlen]);
    assert_eq!(hi, exp[wlen..]);

    let wide = fill_inputs(seed ^ 99, 2 * wlen, &W::boundary(), W::from_rng);
    let (vlo, vhi) = (
        SimdVec::<W, D>::load(d, &wide),
        SimdVec::<W, D>::load(d, &wide[wlen..]),
    );
    let mut dem = vec![N::default(); nlen];
    vlo.demote_to(vhi).store(&mut dem);
    assert_eq!(dem, expected_demote(&wide[..2 * wlen]));
}

#[inline]
fn test_masks<W: MaskWidth, T: TestScalar + ComparableElement<Mask = W>, D: SimdDescriptor>(d: D) {
    let bnd = T::boundary();
    let len = SimdVec::<T, D>::LEN;
    let (zeros, ones) = (vec![T::default(); len], vec![bnd[1]; len]);
    let mut mixed = zeros.clone();
    mixed[0] = bnd[1];
    let v0 = SimdVec::load(d, &zeros);
    let v1 = SimdVec::load(d, &ones);
    let vm = SimdVec::load(d, &mixed);
    let m_false = v0.gt(v1);
    let m_true = v1.gt(v0);
    let m_one = vm.gt(v0);
    assert!(!m_false.all() && !m_false.any());
    assert!(m_true.all() && m_true.any());
    assert!(!m_one.all() && m_one.any());
    let m_true2 = m_true;
    assert!(
        (m_one & m_true).any() && (m_one | m_false).any() && (m_true ^ m_true2).eq_zero_check()
    );
    let mut mc = m_one;
    mc &= m_true;
    mc |= m_false;
    mc ^= !m_true;
    assert_eq!(mc.any(), m_one.any());
    assert!(m_one.andnot(m_true).any());
    assert!(!m_one.andnot(m_one).any());
}

trait MaskEqZeroCheck {
    fn eq_zero_check(self) -> bool;
}
impl<W: MaskWidth, D: SimdDescriptor> MaskEqZeroCheck for SimdMask<W, D> {
    fn eq_zero_check(self) -> bool {
        !self.any()
    }
}

#[simd_test]
fn test_all_types_and_ops<D: SimdDescriptor>(d: D) {
    test_lane_arith_cmp::<f32, D>(d, 1);
    test_lane_arith_cmp::<f64, D>(d, 2);
    test_lane_arith_cmp::<i8, D>(d, 3);
    test_lane_arith_cmp::<u8, D>(d, 4);
    test_lane_arith_cmp::<i16, D>(d, 5);
    test_lane_arith_cmp::<u16, D>(d, 6);
    test_lane_arith_cmp::<i32, D>(d, 7);
    test_lane_arith_cmp::<u32, D>(d, 8);
    test_lane_arith_cmp::<i64, D>(d, 9);
    test_lane_arith_cmp::<u64, D>(d, 10);

    test_interleave::<f32, D>(d, 11);
    test_interleave::<f64, D>(d, 12);
    test_interleave::<i8, D>(d, 13);
    test_interleave::<u8, D>(d, 14);
    test_interleave::<i16, D>(d, 15);
    test_interleave::<u16, D>(d, 16);
    test_interleave::<i32, D>(d, 17);
    test_interleave::<u32, D>(d, 18);
    test_interleave::<i64, D>(d, 19);
    test_interleave::<u64, D>(d, 20);

    test_signed_ops::<f32, D>(d, 21);
    test_signed_ops::<f64, D>(d, 22);
    test_signed_ops::<i8, D>(d, 23);
    test_signed_ops::<i16, D>(d, 24);
    test_signed_ops::<i32, D>(d, 25);
    test_signed_ops::<i64, D>(d, 26);

    test_float_ops::<f32, D>(d, 27);
    test_float_ops::<f64, D>(d, 28);

    test_int_ops::<i8, D, 3, 7>(d, 29);
    test_int_ops::<u8, D, 3, 7>(d, 30);
    test_int_ops::<i16, D, 7, 15>(d, 31);
    test_int_ops::<u16, D, 7, 15>(d, 32);
    test_int_ops::<i32, D, 15, 31>(d, 33);
    test_int_ops::<u32, D, 15, 31>(d, 34);
    test_int_ops::<i64, D, 31, 63>(d, 35);
    test_int_ops::<u64, D, 31, 63>(d, 36);

    test_sat_ops::<i8, D>(d, 37);
    test_sat_ops::<u8, D>(d, 38);
    test_sat_ops::<i16, D>(d, 39);
    test_sat_ops::<u16, D>(d, 40);

    test_masks::<W8, i8, D>(d);
    test_masks::<W16, i16, D>(d);
    test_masks::<W32, i32, D>(d);
    test_masks::<W64, i64, D>(d);

    test_promote_demote::<f32, f64, D>(
        d,
        41,
        |s| s.iter().map(|&x| x as f64).collect(),
        |w| w.iter().map(|&x| x as f32).collect(),
    );
    test_promote_demote::<i8, i16, D>(
        d,
        42,
        |s| s.iter().map(|&x| x as i16).collect(),
        |w| {
            w.iter()
                .map(|&x| x.clamp(i8::MIN as i16, i8::MAX as i16) as i8)
                .collect()
        },
    );
    test_promote_demote::<u8, u16, D>(
        d,
        43,
        |s| s.iter().map(|&x| x as u16).collect(),
        |w| w.iter().map(|&x| x.min(u8::MAX as u16) as u8).collect(),
    );
    test_promote_demote::<i16, i32, D>(
        d,
        44,
        |s| s.iter().map(|&x| x as i32).collect(),
        |w| {
            w.iter()
                .map(|&x| x.clamp(i16::MIN as i32, i16::MAX as i32) as i16)
                .collect()
        },
    );
    test_promote_demote::<u16, u32, D>(
        d,
        45,
        |s| s.iter().map(|&x| x as u32).collect(),
        |w| w.iter().map(|&x| x.min(u16::MAX as u32) as u16).collect(),
    );
    test_promote_demote::<i32, i64, D>(
        d,
        46,
        |s| s.iter().map(|&x| x as i64).collect(),
        |w| {
            w.iter()
                .map(|&x| x.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
                .collect()
        },
    );
    test_promote_demote::<u32, u64, D>(
        d,
        47,
        |s| s.iter().map(|&x| x as u64).collect(),
        |w| w.iter().map(|&x| x.min(u32::MAX as u64) as u32).collect(),
    );

    // Asymmetric u8->i16, u16->i32, u32->i64 promote + signed->unsigned i16->u8, i32->u16 demote
    let u8s = fill_inputs(48, U8Vec::<D>::LEN, &u8::boundary(), u8::from_rng);
    let (mut plo, mut phi) = (vec![0i16; I16Vec::<D>::LEN], vec![0i16; I16Vec::<D>::LEN]);
    U8Vec::load(d, &u8s).promote_lo::<i16>().store(&mut plo);
    U8Vec::load(d, &u8s).promote_hi::<i16>().store(&mut phi);
    assert_eq!(
        plo.iter().chain(phi.iter()).copied().collect::<Vec<_>>(),
        u8s[..U8Vec::<D>::LEN]
            .iter()
            .map(|&x| x as i16)
            .collect::<Vec<_>>()
    );
    let i16s = fill_inputs(49, 2 * I16Vec::<D>::LEN, &i16::boundary(), i16::from_rng);
    let mut u8d = vec![0u8; U8Vec::<D>::LEN];
    I16Vec::load(d, &i16s)
        .demote_to(I16Vec::load(d, &i16s[I16Vec::<D>::LEN..]))
        .store(&mut u8d);
    assert_eq!(
        u8d,
        i16s[..U8Vec::<D>::LEN]
            .iter()
            .map(|&x| x.clamp(0, 255) as u8)
            .collect::<Vec<_>>()
    );
    let i32s = fill_inputs(50, 2 * I32Vec::<D>::LEN, &i32::boundary(), i32::from_rng);
    let mut u16d = vec![0u16; U16Vec::<D>::LEN];
    I32Vec::load(d, &i32s)
        .demote_to(I32Vec::load(d, &i32s[I32Vec::<D>::LEN..]))
        .store(&mut u16d);
    assert_eq!(
        u16d,
        i32s[..U16Vec::<D>::LEN]
            .iter()
            .map(|&x| x.clamp(0, 65535) as u16)
            .collect::<Vec<_>>()
    );
    let u16s = fill_inputs(51, U16Vec::<D>::LEN, &u16::boundary(), u16::from_rng);
    let (mut p32l, mut p32h) = (vec![0i32; I32Vec::<D>::LEN], vec![0i32; I32Vec::<D>::LEN]);
    U16Vec::load(d, &u16s).promote_lo::<i32>().store(&mut p32l);
    U16Vec::load(d, &u16s).promote_hi::<i32>().store(&mut p32h);
    assert_eq!(
        p32l.iter().chain(p32h.iter()).copied().collect::<Vec<_>>(),
        u16s[..U16Vec::<D>::LEN]
            .iter()
            .map(|&x| x as i32)
            .collect::<Vec<_>>()
    );
    let u32s = fill_inputs(52, U32Vec::<D>::LEN, &u32::boundary(), u32::from_rng);
    let (mut p64l, mut p64h) = (vec![0i64; I64Vec::<D>::LEN], vec![0i64; I64Vec::<D>::LEN]);
    U32Vec::load(d, &u32s).promote_lo::<i64>().store(&mut p64l);
    U32Vec::load(d, &u32s).promote_hi::<i64>().store(&mut p64h);
    assert_eq!(
        p64l.iter().chain(p64h.iter()).copied().collect::<Vec<_>>(),
        u32s[..U32Vec::<D>::LEN]
            .iter()
            .map(|&x| x as i64)
            .collect::<Vec<_>>()
    );
}

#[simd_test]
fn test_extra_conversions_and_lut<D: SimdDescriptor>(d: D) {
    let flen = F32Vec::<D>::LEN;
    let fvals: Vec<f32> = (0..flen).map(|i| (i as f32) * 3.5 + 0.5).collect();
    let (mut u8o, mut u16o, mut i32o) = (vec![0u8; flen], vec![0u16; flen], vec![0i32; flen]);
    let fv = F32Vec::load(d, &fvals);
    fv.round_store_u8(&mut u8o);
    fv.round_store_u16(&mut u16o);
    fv.as_i32().store(&mut i32o);
    for i in 0..flen {
        assert_eq!(u8o[i], fvals[i].round_ties_even() as u8);
        assert_eq!(u16o[i], fvals[i].round_ties_even() as u16);
        assert_eq!(i32o[i], fvals[i] as i32);
    }
    let mut back_f = vec![0.0f32; flen];
    I32Vec::load(d, &i32o).as_f32().store(&mut back_f);
    assert_eq!(back_f, i32o.iter().map(|&x| x as f32).collect::<Vec<_>>());

    let dlen = F64Vec::<D>::LEN;
    let f64s: Vec<f64> = (0..dlen).map(|i| (i as f64) * -12.75 + 1.25).collect();
    let mut i64o = vec![0i64; dlen];
    F64Vec::load(d, &f64s).as_i64().store(&mut i64o);
    assert_eq!(i64o, f64s.iter().map(|&x| x as i64).collect::<Vec<_>>());
    let mut f64_back = vec![0.0f64; dlen];
    I64Vec::load(d, &i64o).as_f64().store(&mut f64_back);
    assert_eq!(f64_back, i64o.iter().map(|&x| x as f64).collect::<Vec<_>>());

    let src16 = [
        -32768i16, -1, 0, 1, 42, 32767, 100, -100, 1, 2, 3, 4, 5, 6, 7, 8,
    ];
    let srcu16 = [0u16, 1, 65535, 32768, 12, 99, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    I32Vec::load_from_i16(d, &src16).store(&mut i32o);
    assert_eq!(
        i32o,
        src16[..flen].iter().map(|&x| x as i32).collect::<Vec<_>>()
    );
    I32Vec::load_from_u16(d, &srcu16).store(&mut i32o);
    assert_eq!(
        i32o,
        srcu16[..flen].iter().map(|&x| x as i32).collect::<Vec<_>>()
    );
    let iv_src = [
        0x1000_0001i32,
        -0x2000_0000,
        0x7FFF_FFFF,
        i32::MIN,
        4,
        -5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
    ];
    let iv = I32Vec::load(d, &iv_src);
    iv.store_u16(&mut u16o);
    iv.store_u8(&mut u8o);
    iv.mul_wide_take_high(iv).store(&mut i32o);
    for i in 0..flen {
        assert_eq!(u16o[i], iv_src[i] as u16);
        assert_eq!(u8o[i], iv_src[i] as u8);
        assert_eq!(
            i32o[i],
            ((iv_src[i] as i64 * iv_src[i] as i64) >> 32) as i32
        );
    }

    let i16_src = fill_inputs(53, I16Vec::<D>::LEN, &src16, i16::from_rng);
    let i16v = I16Vec::load(d, &i16_src);
    let mut i16u8 = vec![0u8; I16Vec::<D>::LEN];
    let mut i16hi = vec![0i16; I16Vec::<D>::LEN];
    i16v.store_u8(&mut i16u8);
    i16v.mul_wide_take_high(i16v).store(&mut i16hi);
    for i in 0..I16Vec::<D>::LEN {
        assert_eq!(i16u8[i], i16_src[i] as u8);
        assert_eq!(
            i16hi[i],
            ((i16_src[i] as i32 * i16_src[i] as i32) >> 16) as i16
        );
    }

    let mut s8 = vec![0.0f32; 8 * flen];
    F32Vec::store_interleaved_8(fv, fv, fv, fv, fv, fv, fv, fv, &mut s8);
    for i in 0..flen {
        for c in 0..8 {
            assert_eq!(s8[8 * i + c], fvals[i]);
        }
    }

    let blen = U8Vec::<D>::LEN;
    let tbl: Vec<u8> = (0..blen).map(|i| (i * 7 + 13) as u8).collect();
    let idx_cases = [0u8, 15, 16, 17, 31, 127, 128, 255];
    let mut idx = vec![0u8; blen];
    for i in 0..blen {
        idx[i] = idx_cases[i % idx_cases.len()];
    }
    let mut out_u8 = vec![0u8; blen];
    U8Vec::load(d, &tbl)
        .table_lookup_bytes_or_zero(U8Vec::load(d, &idx))
        .store(&mut out_u8);
    for i in 0..blen {
        let base = (i / 16) * 16;
        let expected = if idx[i] < 16 {
            tbl[base + idx[i] as usize]
        } else {
            0
        };
        assert_eq!(out_u8[i], expected, "u8 lut idx={}", idx[i]);
    }

    // Also test constant shifts across wider shift amounts (`0`, mid, `BITS-1`).
    assert_eq!(crate::shl!(I8Vec::splat(d, 1), 7).extract_lane0(), i8::MIN);
    assert_eq!(crate::shr!(I8Vec::splat(d, -128), 7).extract_lane0(), -1);
    assert_eq!(crate::shr!(U8Vec::splat(d, 0x80), 7).extract_lane0(), 1);
    assert_eq!(
        crate::shl!(I16Vec::splat(d, 1), 15).extract_lane0(),
        i16::MIN
    );
    assert_eq!(
        crate::shr!(I64Vec::splat(d, i64::MIN), 63).extract_lane0(),
        -1
    );
    assert_eq!(
        crate::shr!(U64Vec::splat(d, u64::MAX), 63).extract_lane0(),
        1
    );
}

#[simd_test]
fn test_load_store_partial<D: SimdDescriptor>(d: D) {
    let len = F32Vec::<D>::LEN;
    let src: Vec<f32> = (1..=(len + 3)).map(|i| i as f32).collect();
    for count in [0, 1, len / 2, len - 1, len, len + 2] {
        let mut full = vec![-1.0f32; len];
        F32Vec::load_partial(d, &src[..count]).store(&mut full);
        for i in 0..len {
            assert_eq!(full[i], if i < count { src[i] } else { 0.0 });
        }
        let mut dst = vec![-99.0f32; len + 4];
        let store_count = count.min(len);
        F32Vec::load(d, &src).store_partial(&mut dst[..store_count]);
        for (i, &val) in dst.iter().enumerate() {
            assert_eq!(val, if i < store_count { src[i] } else { -99.0 });
        }
    }
}

#[simd_test]
fn test_prepare_table_bf16_8<D: SimdDescriptor>(d: D) {
    let lut: [f32; 8] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0];
    let len = F32Vec::<D>::LEN;
    let prepared = F32Vec::prepare_table_bf16_8(d, &lut);
    let indices: Vec<i32> = (0..len).map(|i| (i % 8) as i32).collect();
    let mut output = vec![0.0f32; len];
    F32Vec::table_lookup_bf16_8(d, prepared, I32Vec::load(d, &indices)).store(&mut output);
    for i in 0..len {
        let exp = lut[indices[i] as usize];
        assert!((output[i] - exp).abs() < 0.01 * exp.max(1.0));
    }
}

#[simd_test]
fn test_f16_all_u16_values<D: SimdDescriptor>(d: D) {
    let len = F32Vec::<D>::LEN;
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let (mut f32_buf, mut rt_buf) = (vec![0.0f32; len], vec![0u16; len]);
    for chunk in all.chunks_exact(len) {
        let v = F32Vec::load_f16_bits(d, chunk);
        v.store(&mut f32_buf);
        v.store_f16_bits(&mut rt_buf);
        for i in 0..len {
            let s = crate::f16::from_bits(chunk[i]).to_f32();
            if s.is_nan() {
                assert!(f32_buf[i].is_nan());
                assert_eq!((rt_buf[i] >> 10) & 0x1F, 0x1F);
                assert_ne!(rt_buf[i] & 0x03FF, 0);
            } else {
                assert_eq!(f32_buf[i].to_bits(), s.to_bits());
                assert_eq!(rt_buf[i], chunk[i]);
            }
        }
    }
}

#[simd_test]
fn test_f16_store_scalar_equivalent<D: SimdDescriptor>(d: D) {
    let len = F32Vec::<D>::LEN;
    let src = fill_inputs(999, len * 4, &f32::boundary(), f32::from_rng);
    let mut out = vec![0u16; len];
    for chunk in src.chunks_exact(len) {
        F32Vec::load(d, chunk).store_f16_bits(&mut out);
        for i in 0..len {
            assert_eq!(out[i], crate::f16::from_f32(chunk[i]).to_bits());
        }
    }
}

#[simd_test]
fn test_call_and_inlined<D: SimdDescriptor>(d: D) {
    let a = d.call(|d| F32Vec::splat(d, 3.0) + F32Vec::splat(d, 4.0));
    let b = d.call_inlined(|d| F32Vec::splat(d, 2.0) * F32Vec::splat(d, 5.0));
    assert_eq!(a.extract_lane0(), 7.0);
    assert_eq!(b.extract_lane0(), 10.0);
}

#[test]
fn test_simd_specialize_dispatch_and_lifetimes() {
    #[cfg(target_arch = "x86_64")]
    fn tag_avx512icl(d: crate::Avx512IclDescriptor, src: &[f32], dst: &mut [f32]) -> &'static str {
        let len = F32Vec::<crate::Avx512IclDescriptor>::LEN;
        let _ = (d, len);
        dst[0] = src[0] + 1024.0;
        "avx512icl"
    }
    #[cfg(target_arch = "x86_64")]
    fn tag_avx512(d: crate::Avx512Descriptor, src: &[f32], dst: &mut [f32]) -> &'static str {
        let len = F32Vec::<crate::Avx512Descriptor>::LEN;
        let _ = (d, len);
        dst[0] = src[0] + 512.0;
        "avx512"
    }
    #[cfg(target_arch = "x86_64")]
    fn tag_avx(d: crate::AvxDescriptor, src: &[f32], dst: &mut [f32]) -> &'static str {
        let _ = d;
        dst[0] = src[0] + 256.0;
        "avx"
    }
    #[cfg(target_arch = "x86_64")]
    fn tag_sse42(d: crate::Sse42Descriptor, src: &[f32], dst: &mut [f32]) -> &'static str {
        let _ = d;
        dst[0] = src[0] + 128.0;
        "sse42"
    }
    #[cfg(target_arch = "aarch64")]
    fn tag_neon(d: crate::NeonDescriptor, src: &[f32], dst: &mut [f32]) -> &'static str {
        let _ = d;
        dst[0] = src[0] + 64.0;
        "neon"
    }
    #[cfg(target_arch = "wasm32")]
    fn tag_simd128(d: crate::Simd128Descriptor, src: &[f32], dst: &mut [f32]) -> &'static str {
        let _ = d;
        dst[0] = src[0] + 32.0;
        "simd128"
    }
    fn tag_emu128(_d: Emu128Descriptor, src: &[f32], dst: &mut [f32]) -> &'static str {
        dst[0] = src[0] + 1.0;
        "emu128"
    }

    #[simd_specialize(
        Avx512IclDescriptor => tag_avx512icl,
        Avx512Descriptor => tag_avx512,
        AvxDescriptor => tag_avx,
        Sse42Descriptor => tag_sse42,
        NeonDescriptor => tag_neon,
        Simd128Descriptor => tag_simd128,
        Emu128Descriptor => tag_emu128,
    )]
    fn dispatch_tag<D: SimdDescriptor>(_d: D, src: &[f32], dst: &mut [f32]) -> &'static str {
        dst[0] = src[0];
        "fallback"
    }

    #[simd_specialize(AvxDescriptor => tag_avx)]
    fn partial_avx_only<D: SimdDescriptor>(_d: D, src: &[f32], dst: &mut [f32]) -> &'static str {
        dst[0] = src[0] + 9.0;
        "fallback"
    }

    let mut dst = [0.0f32; 1];
    assert_eq!(
        dispatch_tag(Emu128Descriptor::new().unwrap(), &[2.0], &mut dst),
        "emu128"
    );
    assert_eq!(dst[0], 3.0);
    assert_eq!(
        partial_avx_only(Emu128Descriptor::new().unwrap(), &[2.0], &mut dst),
        "fallback"
    );
    assert_eq!(dst[0], 11.0);

    #[cfg(target_arch = "x86_64")]
    {
        if let Some(d) = crate::Sse42Descriptor::new() {
            assert_eq!(dispatch_tag(d, &[2.0], &mut dst), "sse42");
            assert_eq!(dst[0], 130.0);
            assert_eq!(partial_avx_only(d, &[2.0], &mut dst), "fallback");
            assert_eq!(dst[0], 11.0);
        }
        if let Some(d) = crate::AvxDescriptor::new() {
            assert_eq!(dispatch_tag(d, &[2.0], &mut dst), "avx");
            assert_eq!(dst[0], 258.0);
            assert_eq!(partial_avx_only(d, &[2.0], &mut dst), "avx");
            assert_eq!(dst[0], 258.0);
        }
        if let Some(d) = crate::Avx512Descriptor::new() {
            assert_eq!(dispatch_tag(d, &[2.0], &mut dst), "avx512");
            assert_eq!(dst[0], 514.0);
            assert_eq!(partial_avx_only(d, &[2.0], &mut dst), "fallback");
            assert_eq!(dst[0], 11.0);
        }
        if let Some(d) = crate::Avx512IclDescriptor::new() {
            assert_eq!(dispatch_tag(d, &[2.0], &mut dst), "avx512icl");
            assert_eq!(dst[0], 1026.0);
            assert_eq!(partial_avx_only(d, &[2.0], &mut dst), "fallback");
            assert_eq!(dst[0], 11.0);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(d) = crate::NeonDescriptor::new() {
        assert_eq!(dispatch_tag(d, &[2.0], &mut dst), "neon");
        assert_eq!(dst[0], 66.0);
        assert_eq!(partial_avx_only(d, &[2.0], &mut dst), "fallback");
        assert_eq!(dst[0], 11.0);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(d) = crate::Simd128Descriptor::new() {
        assert_eq!(dispatch_tag(d, &[2.0], &mut dst), "simd128");
        assert_eq!(dst[0], 34.0);
        assert_eq!(partial_avx_only(d, &[2.0], &mut dst), "fallback");
        assert_eq!(dst[0], 11.0);
    }
}

#[simd_test]
fn test_simd_specialize_elided_ret_mut_early_return_and_result<D: SimdDescriptor>(d: D) {
    #[cfg(target_arch = "x86_64")]
    fn slice_prefix_avx(_d: crate::AvxDescriptor, a: &[f32], mut n: usize, _: u32) -> &[f32] {
        if n == 0 {
            return &[];
        }
        n = n.min(a.len());
        &a[..n]
    }
    #[simd_specialize(AvxDescriptor => slice_prefix_avx)]
    fn slice_prefix<D: SimdDescriptor>(_d: D, a: &[f32], mut n: usize, _: u32) -> &[f32] {
        if n == 0 {
            return &[];
        }
        n = n.min(a.len());
        &a[..n]
    }

    let data = [1.0f32, 2.0, 3.0, 4.0];
    assert_eq!(slice_prefix(d, &data, 2, 0), &[1.0, 2.0]);
    assert!(slice_prefix(d, &data, 0, 1).is_empty());

    #[cfg(target_arch = "x86_64")]
    fn checked_first_sse42(_d: crate::Sse42Descriptor, src: &[i32]) -> Result<i32, &'static str> {
        src.first().copied().ok_or("empty")
    }
    #[simd_specialize(Sse42Descriptor => checked_first_sse42)]
    fn checked_first<D: SimdDescriptor>(d: D, src: &[i32]) -> Result<i32, &'static str> {
        let _ = d;
        let first = *src.first().ok_or("empty")?;
        Ok(first + 1 - 1)
    }

    assert_eq!(checked_first(d, &[42, 7]), Ok(42));
    assert_eq!(checked_first(d, &[]), Err("empty"));
}

#[simd_test]
fn test_simd_specialize_vec_value_args_and_return<D: SimdDescriptor>(d: D) {
    #[cfg(target_arch = "x86_64")]
    fn scale_bias_avx512icl<T: FloatElement, const N: usize>(
        d: crate::Avx512IclDescriptor,
        v: SimdVec<T, crate::Avx512IclDescriptor>,
        gain: T,
    ) -> SimdVec<T, crate::Avx512IclDescriptor> {
        v * SimdVec::splat(d, gain)
            + SimdVec::load(
                d,
                &[gain; 16][..SimdVec::<T, crate::Avx512IclDescriptor>::LEN.max(N)],
            )
    }
    #[cfg(target_arch = "x86_64")]
    fn scale_bias_avx512<T: FloatElement, const N: usize>(
        d: crate::Avx512Descriptor,
        v: SimdVec<T, crate::Avx512Descriptor>,
        gain: T,
    ) -> SimdVec<T, crate::Avx512Descriptor> {
        v * SimdVec::splat(d, gain)
            + SimdVec::load(
                d,
                &[gain; 16][..SimdVec::<T, crate::Avx512Descriptor>::LEN.max(N)],
            )
    }
    #[cfg(target_arch = "aarch64")]
    fn scale_bias_neon<T: FloatElement, const N: usize>(
        d: crate::NeonDescriptor,
        v: SimdVec<T, crate::NeonDescriptor>,
        gain: T,
    ) -> SimdVec<T, crate::NeonDescriptor> {
        let _ = N;
        v * SimdVec::splat(d, gain) + SimdVec::splat(d, gain)
    }
    fn scale_bias_emu128<T: FloatElement, const N: usize>(
        d: Emu128Descriptor,
        v: SimdVec<T, Emu128Descriptor>,
        gain: T,
    ) -> SimdVec<T, Emu128Descriptor> {
        let _ = N;
        v * SimdVec::splat(d, gain) + SimdVec::splat(d, gain)
    }

    #[simd_specialize(
        Avx512IclDescriptor => scale_bias_avx512icl,
        Avx512Descriptor => scale_bias_avx512,
        NeonDescriptor => scale_bias_neon,
        Emu128Descriptor => scale_bias_emu128,
    )]
    fn scale_bias<T, D: SimdDescriptor, const N: usize>(
        d: D,
        v: SimdVec<T, D>,
        gain: T,
    ) -> SimdVec<T, D>
    where
        T: FloatElement,
    {
        let _ = N;
        v * SimdVec::splat(d, gain) + SimdVec::splat(d, gain)
    }

    let x = F32Vec::splat(d, 3.0);
    let y = scale_bias::<f32, D, 4>(d, x, 2.0);
    assert_eq!(y.extract_lane0(), 8.0);
    let xd = F64Vec::splat(d, 5.0);
    let yd = scale_bias::<f64, D, 2>(d, xd, 3.0);
    assert_eq!(yd.extract_lane0(), 18.0);
}

#[simd_test]
fn test_simd_specialize_vec_refs_and_mixed_params<D: SimdDescriptor>(d: D) {
    #[cfg(target_arch = "x86_64")]
    fn pick_vec_avx<'a, T: AsRef<[u8]>, const K: usize>(
        d: crate::AvxDescriptor,
        extra: &T,
        vecs: &'a mut [F32Vec<crate::AvxDescriptor>],
        mut count: usize,
        arr: &[F32Vec<crate::AvxDescriptor>; K],
        _: u32,
    ) -> &'a F32Vec<crate::AvxDescriptor> {
        count += extra.as_ref().len() + arr.len();
        vecs[0] += F32Vec::splat(d, count as f32);
        &vecs[0]
    }
    fn pick_vec_emu128<'a, T: AsRef<[u8]>, const K: usize>(
        d: Emu128Descriptor,
        extra: &T,
        vecs: &'a mut [F32Vec<Emu128Descriptor>],
        mut count: usize,
        arr: &[F32Vec<Emu128Descriptor>; K],
        _: u32,
    ) -> &'a F32Vec<Emu128Descriptor> {
        count += extra.as_ref().len() + arr.len();
        vecs[0] += F32Vec::splat(d, count as f32);
        &vecs[0]
    }

    #[simd_specialize(AvxDescriptor => pick_vec_avx, Emu128Descriptor => pick_vec_emu128)]
    fn pick_vec<'a, D: SimdDescriptor, T: AsRef<[u8]>, const K: usize>(
        d: D,
        extra: &T,
        vecs: &'a mut [F32Vec<D>],
        mut count: usize,
        arr: &[F32Vec<D>; K],
        _: u32,
    ) -> &'a F32Vec<D> {
        count += extra.as_ref().len() + arr.len();
        vecs[0] += F32Vec::splat(d, count as f32);
        &vecs[0]
    }

    let local_ref: &[u8] = &[1u8, 2, 3];
    let mut vecs = [F32Vec::splat(d, 10.0)];
    let arr = [F32Vec::splat(d, 0.0); 4];
    let mut out = vec![0.0f32; F32Vec::<D>::LEN];
    pick_vec::<D, &[u8], 4>(d, &local_ref, &mut vecs, 5, &arr, 99).store(&mut out);
    assert_eq!(out[0], 22.0);
}

fn check_bitmask_for_width<W, T, D>(d: D, zero: T, one: T)
where
    W: MaskWidth,
    T: SimdElement + ComparableElement<Mask = W>,
    D: SimdDescriptor,
{
    let len = SimdVec::<T, D>::LEN;
    assert_eq!(SimdMask::<W, D>::LEN, len);
    let full_mask = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };

    let v_zero = SimdVec::splat(d, zero);
    let v_one = SimdVec::splat(d, one);
    assert_eq!(v_zero.eq(v_one).to_bitmask(), 0);
    assert_eq!(v_one.eq(v_one).to_bitmask(), full_mask);

    for lane in 0..len {
        let mut buf = vec![zero; len];
        buf[lane] = one;
        let m = SimdVec::load(d, &buf).eq(v_one);
        let single = 1u64 << lane;
        assert_eq!(m.to_bitmask(), single, "single lane={lane} len={len}");
        assert_eq!(
            (!m).to_bitmask(),
            full_mask ^ single,
            "inverted lane={lane} len={len}"
        );
    }

    for pat in [
        0x5555_5555_5555_5555u64,
        0xAAAA_AAAA_AAAA_AAAAu64,
        0x8000_0001_8000_0001u64,
        0xF00F_0FF0_C33C_3CC3u64,
        0x8000_0000_0000_0000u64,
        0x0000_0000_8000_0000u64,
    ] {
        let expected = pat & full_mask;
        let buf: Vec<T> = (0..len)
            .map(|i| {
                if ((expected >> i) & 1) != 0 {
                    one
                } else {
                    zero
                }
            })
            .collect();
        let m = SimdVec::load(d, &buf).eq(v_one);
        assert_eq!(m.to_bitmask(), expected, "pattern={pat:#x} len={len}");
    }

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let raw: u64 = u.arbitrary()?;
        let expected = raw & full_mask;
        let buf: Vec<T> = (0..len)
            .map(|i| {
                if ((expected >> i) & 1) != 0 {
                    one
                } else {
                    zero
                }
            })
            .collect();
        let m = SimdVec::load(d, &buf).eq(v_one);
        assert_eq!(m.to_bitmask(), expected);
        Ok(())
    });
}

#[simd_test]
fn test_mask_to_bitmask<D: SimdDescriptor>(d: D) {
    check_bitmask_for_width::<W8, u8, D>(d, 0, 1);
    check_bitmask_for_width::<W16, u16, D>(d, 0, 1);
    check_bitmask_for_width::<W32, u32, D>(d, 0, 1);
    check_bitmask_for_width::<W64, u64, D>(d, 0, 1);

    // Also test float comparison masks (`__m128`/`__m256`/`__mmask*` on x86).
    check_bitmask_for_width::<W32, f32, D>(d, 0.0, 1.0);
    check_bitmask_for_width::<W64, f64, D>(d, 0.0, 1.0);
}

fn check_slide_n<
    T: SimdElement + PartialEq + std::fmt::Debug,
    D: SimdDescriptor,
    const N: usize,
>(
    d: D,
    prev: &[T],
    curr: &[T],
    next: &[T],
) {
    let len = SimdVec::<T, D>::LEN;
    let vp = SimdVec::load(d, prev);
    let vc = SimdVec::load(d, curr);
    let vn = SimdVec::load(d, next);

    let mut out_r = vec![T::default(); len];
    vc.slide_right::<N>(vp).store(&mut out_r);
    for i in 0..len {
        let exp = if i < N {
            prev[len - N + i]
        } else {
            curr[i - N]
        };
        assert_eq!(out_r[i], exp, "slide_right N={N} lane={i} len={len}");
    }

    let mut out_l = vec![T::default(); len];
    vc.slide_left::<N>(vn).store(&mut out_l);
    for i in 0..len {
        let exp = if i + N < len {
            curr[i + N]
        } else {
            next[i + N - len]
        };
        assert_eq!(out_l[i], exp, "slide_left N={N} lane={i} len={len}");
    }
}

macro_rules! check_slides_list {
    ($d:expr, $t:ty, $d_ty:ty, $prev:expr, $curr:expr, $next:expr, [$($n:literal),* $(,)?]) => {{
        $(check_slide_n::<$t, $d_ty, $n>($d, $prev, $curr, $next);)*
    }};
}

fn check_slides_up_to_128b<D: SimdDescriptor>(d: D) {
    let p8: Vec<u8> = (0..64).map(|i| (i + 1) as u8).collect();
    let c8: Vec<u8> = (0..64).map(|i| (i + 101) as u8).collect();
    let n8: Vec<u8> = (0..64).map(|i| (i + 201) as u8).collect();
    check_slides_list!(
        d,
        u8,
        D,
        &p8,
        &c8,
        &n8,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );

    let p16: Vec<u16> = (0..32).map(|i| (0x100 + i) as u16).collect();
    let c16: Vec<u16> = (0..32).map(|i| (0x200 + i) as u16).collect();
    let n16: Vec<u16> = (0..32).map(|i| (0x300 + i) as u16).collect();
    check_slides_list!(d, u16, D, &p16, &c16, &n16, [0, 1, 2, 3, 4, 5, 6, 7, 8]);

    let p32: Vec<u32> = (0..16).map(|i| 0x1000_0000 + i as u32).collect();
    let c32: Vec<u32> = (0..16).map(|i| 0x2000_0000 + i as u32).collect();
    let n32: Vec<u32> = (0..16).map(|i| 0x3000_0000 + i as u32).collect();
    check_slides_list!(d, u32, D, &p32, &c32, &n32, [0, 1, 2, 3, 4]);

    let pi32: Vec<i32> = (0..16).map(|i| -1000 + i).collect();
    let ci32: Vec<i32> = (0..16).map(|i| 2000 + i).collect();
    let ni32: Vec<i32> = (0..16).map(|i| -3000 + i).collect();
    check_slides_list!(d, i32, D, &pi32, &ci32, &ni32, [0, 1, 2, 3, 4]);

    let p64: Vec<u64> = (0..8).map(|i| 0x0102_0304_0506_0700 + i).collect();
    let c64: Vec<u64> = (0..8).map(|i| 0x1112_1314_1516_1700 + i).collect();
    let n64: Vec<u64> = (0..8).map(|i| 0x2122_2324_2526_2700 + i).collect();
    check_slides_list!(d, u64, D, &p64, &c64, &n64, [0, 1, 2]);
}

#[simd_test]
fn test_slide_right_and_left<D: SimdDescriptor>(d: D) {
    check_slides_up_to_128b(d);

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let len = U32Vec::<D>::LEN;
        let mut prev = vec![0u32; len];
        let mut curr = vec![0u32; len];
        let mut next = vec![0u32; len];
        for i in 0..len {
            prev[i] = u.arbitrary()?;
            curr[i] = u.arbitrary()?;
            next[i] = u.arbitrary()?;
        }
        check_slides_list!(d, u32, D, &prev, &curr, &next, [0, 1, 2, 3, 4]);
        Ok(())
    });
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
#[test]
fn test_slide_wide_avx_all_offsets() {
    let Some(d) = crate::AvxDescriptor::new() else {
        return;
    };
    d.call(|d| {
        let p8: Vec<u8> = (0..32).map(|i| (i + 1) as u8).collect();
        let c8: Vec<u8> = (0..32).map(|i| (i + 65) as u8).collect();
        let n8: Vec<u8> = (0..32).map(|i| (i + 129) as u8).collect();
        check_slides_list!(
            d,
            u8,
            crate::AvxDescriptor,
            &p8,
            &c8,
            &n8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32
            ]
        );
        let p16: Vec<u16> = (0..16).map(|i| (0x100 + i) as u16).collect();
        let c16: Vec<u16> = (0..16).map(|i| (0x200 + i) as u16).collect();
        let n16: Vec<u16> = (0..16).map(|i| (0x300 + i) as u16).collect();
        check_slides_list!(
            d,
            u16,
            crate::AvxDescriptor,
            &p16,
            &c16,
            &n16,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
        let p32: Vec<u32> = (0..8).map(|i| 100 + i as u32).collect();
        let c32: Vec<u32> = (0..8).map(|i| 200 + i as u32).collect();
        let n32: Vec<u32> = (0..8).map(|i| 300 + i as u32).collect();
        check_slides_list!(
            d,
            u32,
            crate::AvxDescriptor,
            &p32,
            &c32,
            &n32,
            [0, 1, 2, 3, 4, 5, 6, 7, 8]
        );
        let p64: Vec<u64> = (0..4).map(|i| 1000 + i).collect();
        let c64: Vec<u64> = (0..4).map(|i| 2000 + i).collect();
        let n64: Vec<u64> = (0..4).map(|i| 3000 + i).collect();
        check_slides_list!(
            d,
            u64,
            crate::AvxDescriptor,
            &p64,
            &c64,
            &n64,
            [0, 1, 2, 3, 4]
        );
    });
}

#[cfg(all(target_arch = "x86_64", any(feature = "avx512", feature = "avx512icl")))]
fn check_slide_wide_512<D: SimdDescriptor>(d: D) {
    let p8: Vec<u8> = (0..64).map(|i| (i + 1) as u8).collect();
    let c8: Vec<u8> = (0..64).map(|i| (i + 65) as u8).collect();
    let n8: Vec<u8> = (0..64).map(|i| (i + 129) as u8).collect();
    check_slides_list!(
        d,
        u8,
        D,
        &p8,
        &c8,
        &n8,
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
            46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64
        ]
    );
    let p16: Vec<u16> = (0..32).map(|i| (0x100 + i) as u16).collect();
    let c16: Vec<u16> = (0..32).map(|i| (0x200 + i) as u16).collect();
    let n16: Vec<u16> = (0..32).map(|i| (0x300 + i) as u16).collect();
    check_slides_list!(
        d,
        u16,
        D,
        &p16,
        &c16,
        &n16,
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31, 32
        ]
    );
    let p32: Vec<u32> = (0..16).map(|i| 100 + i as u32).collect();
    let c32: Vec<u32> = (0..16).map(|i| 200 + i as u32).collect();
    let n32: Vec<u32> = (0..16).map(|i| 300 + i as u32).collect();
    check_slides_list!(
        d,
        u32,
        D,
        &p32,
        &c32,
        &n32,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );
    let p64: Vec<u64> = (0..8).map(|i| 1000 + i).collect();
    let c64: Vec<u64> = (0..8).map(|i| 2000 + i).collect();
    let n64: Vec<u64> = (0..8).map(|i| 3000 + i).collect();
    check_slides_list!(d, u64, D, &p64, &c64, &n64, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[test]
fn test_slide_wide_avx512_all_offsets() {
    let Some(d) = crate::Avx512Descriptor::new() else {
        return;
    };
    d.call(check_slide_wide_512);
}

#[cfg(all(target_arch = "x86_64", feature = "avx512icl"))]
#[test]
fn test_slide_wide_avx512icl_all_offsets() {
    let Some(d) = crate::Avx512IclDescriptor::new() else {
        return;
    };
    d.call(check_slide_wide_512);
}

#[simd_test]
fn test_madd_to_i32<D: SimdDescriptor>(d: D) {
    let n16 = I16Vec::<D>::LEN;
    let n32 = I32Vec::<D>::LEN;

    // Explicit check of `(-32768, -32768)` wrapping to `i32::MIN` and boundary pairs.
    let mut corner_a = vec![0i16; n16];
    let mut corner_b = vec![0i16; n16];
    let pairs: [(i16, i16, i16, i16); 4] = [
        (i16::MIN, i16::MIN, i16::MIN, i16::MIN),
        (i16::MAX, i16::MAX, i16::MAX, i16::MAX),
        (i16::MIN, i16::MAX, i16::MIN, 1),
        (-1, 1, 12345, -23456),
    ];
    for k in 0..n32 {
        let (a0, b0, a1, b1) = pairs[k % pairs.len()];
        corner_a[2 * k] = a0;
        corner_b[2 * k] = b0;
        corner_a[2 * k + 1] = a1;
        corner_b[2 * k + 1] = b1;
    }
    let mut out = vec![0i32; n32];
    I16Vec::load(d, &corner_a)
        .madd_to_i32(I16Vec::load(d, &corner_b))
        .store(&mut out);
    assert_eq!(out[0], i32::MIN);
    for k in 0..n32 {
        let exp = (corner_a[2 * k] as i32 * corner_b[2 * k] as i32)
            .wrapping_add(corner_a[2 * k + 1] as i32 * corner_b[2 * k + 1] as i32);
        assert_eq!(out[k], exp, "corner pair k={k}");
    }

    let bnd = i16::boundary();
    let a = fill_inputs(701, 4 * n16, &bnd, i16::from_rng);
    let b = fill_inputs(702, 4 * n16, &bnd, i16::from_rng);
    for chunk in (0..a.len()).step_by(n16) {
        I16Vec::load(d, &a[chunk..])
            .madd_to_i32(I16Vec::load(d, &b[chunk..]))
            .store(&mut out);
        for k in 0..n32 {
            let exp = (a[chunk + 2 * k] as i32 * b[chunk + 2 * k] as i32)
                .wrapping_add(a[chunk + 2 * k + 1] as i32 * b[chunk + 2 * k + 1] as i32);
            assert_eq!(out[k], exp);
        }
    }

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let mut va = vec![0i16; n16];
        let mut vb = vec![0i16; n16];
        for i in 0..n16 {
            va[i] = u.arbitrary()?;
            vb[i] = u.arbitrary()?;
        }
        I16Vec::load(d, &va)
            .madd_to_i32(I16Vec::load(d, &vb))
            .store(&mut out);
        for k in 0..n32 {
            let exp = (va[2 * k] as i32 * vb[2 * k] as i32)
                .wrapping_add(va[2 * k + 1] as i32 * vb[2 * k + 1] as i32);
            assert_eq!(out[k], exp);
        }
        Ok(())
    });
}

macro_rules! check_int_reductions {
    ($d:expr, $t:ty, $d_ty:ty, $seed:expr) => {{
        let len = SimdVec::<$t, $d_ty>::LEN;
        assert_eq!(SimdVec::<$t, $d_ty>::zero($d).reduce_add(), 0);
        assert_eq!(SimdVec::<$t, $d_ty>::zero($d).reduce_or(), 0);
        assert_eq!(SimdVec::<$t, $d_ty>::zero($d).reduce_and(), 0);
        assert_eq!(SimdVec::<$t, $d_ty>::splat($d, !0).reduce_or(), !0);
        assert_eq!(SimdVec::<$t, $d_ty>::splat($d, !0).reduce_and(), !0);

        for lane in 0..len {
            for bit in 0..<$t>::BITS {
                let val = (1 as $t).wrapping_shl(bit);
                let mut only_one = vec![0 as $t; len];
                only_one[lane] = val;
                let v = SimdVec::<$t, $d_ty>::load($d, &only_one);
                assert_eq!(v.reduce_add(), val, "add lane={lane} bit={bit}");
                assert_eq!(v.reduce_or(), val, "or lane={lane} bit={bit}");
                assert_eq!(
                    v.reduce_and(),
                    if len == 1 { val } else { 0 },
                    "and lane={lane} bit={bit}"
                );

                let mut all_but_one = vec![!0 as $t; len];
                all_but_one[lane] = !val;
                let vn = SimdVec::<$t, $d_ty>::load($d, &all_but_one);
                assert_eq!(vn.reduce_and(), !val, "and-clear lane={lane} bit={bit}");
            }
        }

        let bnd = <$t>::boundary();
        let inputs = fill_inputs($seed, 4 * len, &bnd, <$t>::from_rng);
        for chunk in inputs.chunks_exact(len) {
            let v = SimdVec::<$t, $d_ty>::load($d, chunk);
            let exp_add = chunk.iter().copied().fold(0 as $t, <$t>::wrapping_add);
            let exp_or = chunk.iter().copied().fold(0 as $t, |a, b| a | b);
            let exp_and = chunk.iter().copied().fold(!0 as $t, |a, b| a & b);
            assert_eq!(v.reduce_add(), exp_add);
            assert_eq!(v.reduce_or(), exp_or);
            assert_eq!(v.reduce_and(), exp_and);
        }

        #[cfg(not(miri))]
        arbtest::arbtest(|u| {
            let mut buf = vec![0 as $t; len];
            for slot in &mut buf {
                *slot = u.arbitrary()?;
            }
            let v = SimdVec::<$t, $d_ty>::load($d, &buf);
            assert_eq!(
                v.reduce_add(),
                buf.iter().copied().fold(0 as $t, <$t>::wrapping_add)
            );
            assert_eq!(
                v.reduce_or(),
                buf.iter().copied().fold(0 as $t, |a, b| a | b)
            );
            assert_eq!(
                v.reduce_and(),
                buf.iter().copied().fold(!0 as $t, |a, b| a & b)
            );
            Ok(())
        });
    }};
}

fn generic_sum<T: ArithElement, D: SimdDescriptor>(v: SimdVec<T, D>) -> T {
    v.reduce_add()
}

#[simd_test]
fn test_reductions_and_prefetch<D: SimdDescriptor>(d: D) {
    check_int_reductions!(d, i8, D, 801);
    check_int_reductions!(d, u8, D, 802);
    check_int_reductions!(d, i16, D, 803);
    check_int_reductions!(d, u16, D, 804);
    check_int_reductions!(d, i32, D, 805);
    check_int_reductions!(d, u32, D, 806);
    check_int_reductions!(d, i64, D, 807);
    check_int_reductions!(d, u64, D, 808);

    // Float `reduce_add` (including through generic `T: ArithElement`).
    let f32s: Vec<f32> = (0..F32Vec::<D>::LEN)
        .map(|i| (i as f32) * 1.5 - 3.0)
        .collect();
    let exp32: f32 = f32s.iter().sum();
    let got32 = generic_sum(F32Vec::load(d, &f32s));
    assert!((got32 - exp32).abs() <= 1e-5, "got32={got32} exp32={exp32}");

    let f64s: Vec<f64> = (0..F64Vec::<D>::LEN)
        .map(|i| (i as f64) * 2.25 - 1.5)
        .collect();
    let exp64: f64 = f64s.iter().sum();
    let got64 = generic_sum(F64Vec::load(d, &f64s));
    assert!(
        (got64 - exp64).abs() <= 1e-12,
        "got64={got64} exp64={exp64}"
    );

    // Prefetch helpers: ZST, single-cacheline, multi-cacheline, unsized slices, and inside `d.call`.
    let zst = ();
    let empty_arr = [0u8; 0];
    let scalar = 42u64;
    let line = [7u8; 64];
    #[repr(C)]
    struct Big([u8; 300]);
    let big = Big([0xAB; 300]);

    d.prefetch_t0(&zst);
    d.prefetch_et0(&zst);
    d.prefetch_t0(&empty_arr);
    d.prefetch_et0(&empty_arr);
    d.prefetch_t0(&scalar);
    d.prefetch_et0(&scalar);
    d.prefetch_t0(&line);
    d.prefetch_et0(&line);
    d.prefetch_t0(&big);
    d.prefetch_et0(&big);
    d.prefetch_t0(&big.0[..]);
    d.prefetch_et0(&big.0[..0]);

    let scalar_ops = d.call(|d| {
        d.prefetch_t0(&big);
        d.prefetch_et0(&line);
        let x = std::hint::black_box(0x0010_0800u64);
        (
            x.trailing_zeros(),
            x.leading_zeros(),
            x >> std::hint::black_box(5),
        )
    });
    assert_eq!(scalar_ops, (11, 43, 0x0010_0800u64 >> 5));
}

#[test]
fn test_simd_dispatch_descriptors_and_cold() {
    #[crate::simd_dispatch(dispatch_selected, descriptors = [Avx512, Avx, Neon, Simd128])]
    fn selected_impl<D: SimdDescriptor>(_d: D, x: &mut [u32; 2]) -> (usize, bool) {
        x[0] += 1;
        x[1] += D::BYTES as u32;
        (D::BYTES, D::IS_EMULATED)
    }

    #[crate::simd_dispatch(dispatch_selected_icl, descriptors = [Avx512Icl, Avx, Neon, Simd128])]
    fn selected_icl_impl<D: SimdDescriptor>(_d: D, x: &mut [u32; 2]) -> (usize, bool) {
        x[0] += 1;
        x[1] += D::BYTES as u32;
        (D::BYTES, D::IS_EMULATED)
    }

    #[crate::simd_dispatch(dispatch_with_cold, cold = [Sse42])]
    fn cold_impl<D: SimdDescriptor>(_d: D, x: u32) -> u32 {
        x + D::BYTES as u32
    }

    #[crate::simd_dispatch(dispatch_emu_only, descriptors = [Emu128])]
    fn emu_only_impl<D: SimdDescriptor>(_d: D, x: u32) -> (usize, bool, u32) {
        (D::BYTES, D::IS_EMULATED, x * 3)
    }

    let mut arr = [10, 20];
    let (bytes, emu) = dispatch_selected(&mut arr);
    assert_eq!(arr, [11, 20 + bytes as u32]);
    let mut arr_icl = [10, 20];
    let (bytes_icl, emu_icl) = dispatch_selected_icl(&mut arr_icl);
    assert_eq!(arr_icl, [11, 20 + bytes_icl as u32]);
    #[cfg(target_arch = "x86_64")]
    {
        if crate::Avx512Descriptor::new().is_some() {
            assert_eq!((bytes, emu), (64, false));
        } else if crate::AvxDescriptor::new().is_some() {
            assert_eq!((bytes, emu), (32, false));
        } else {
            // Sse42 omitted from `descriptors`, so pre-AVX2 falls back to Emu128.
            assert_eq!((bytes, emu), (16, true));
        }
        if crate::Avx512IclDescriptor::new().is_some() {
            assert_eq!((bytes_icl, emu_icl), (64, false));
        } else if crate::AvxDescriptor::new().is_some() {
            assert_eq!((bytes_icl, emu_icl), (32, false));
        } else {
            assert_eq!((bytes_icl, emu_icl), (16, true));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::NeonDescriptor::new().is_some() {
        assert_eq!((bytes, emu), (16, false));
        assert_eq!((bytes_icl, emu_icl), (16, false));
    }
    #[cfg(target_arch = "wasm32")]
    if crate::Simd128Descriptor::new().is_some() {
        assert_eq!((bytes, emu), (16, false));
        assert_eq!((bytes_icl, emu_icl), (16, false));
    }

    let cold_out = dispatch_with_cold(5);
    assert!(cold_out >= 21);

    assert_eq!(dispatch_emu_only(7), (16, true, 21));
}

fn mask_from_bits<W, T, D>(d: D, bits: u64, zero: T, one: T) -> SimdMask<W, D>
where
    W: MaskWidth,
    T: SimdElement + ComparableElement<Mask = W>,
    D: SimdDescriptor,
{
    let len = SimdVec::<T, D>::LEN;
    let buf: Vec<T> = (0..len)
        .map(|i| if ((bits >> i) & 1) != 0 { one } else { zero })
        .collect();
    SimdVec::load(d, &buf).eq(SimdVec::splat(d, one))
}

macro_rules! check_ge_le_for_int {
    ($d:expr, $t:ty, $d_ty:ty, $seed:expr) => {{
        let msb: $t = (1 as $t).wrapping_shl(<$t>::BITS - 1);
        let corners = [
            0 as $t,
            1 as $t,
            !(0 as $t),
            <$t>::MIN,
            <$t>::MAX,
            <$t>::MIN.wrapping_add(1),
            <$t>::MAX.wrapping_sub(1),
            msb,
            msb.wrapping_sub(1),
        ];
        let len = SimdVec::<$t, $d_ty>::LEN;
        let full = if len == 64 {
            u64::MAX
        } else {
            (1u64 << len) - 1
        };

        for &x in &corners {
            let vx = SimdVec::<$t, $d_ty>::splat($d, x);
            for &y in &corners {
                let vy = SimdVec::<$t, $d_ty>::splat($d, y);
                assert_eq!(
                    vx.ge(vy).to_bitmask(),
                    if x >= y { full } else { 0 },
                    "splat ge x={x:?} y={y:?}"
                );
                assert_eq!(
                    vx.le(vy).to_bitmask(),
                    if x <= y { full } else { 0 },
                    "splat le x={x:?} y={y:?}"
                );
            }
        }

        let bnd = <$t>::boundary();
        let a = fill_inputs($seed, 4 * len, &bnd, <$t>::from_rng);
        let b = fill_inputs($seed ^ 0xA5A5_5A5A_1234_5678, 4 * len, &bnd, <$t>::from_rng);
        for (ca, cb) in a.chunks_exact(len).zip(b.chunks_exact(len)) {
            let va = SimdVec::<$t, $d_ty>::load($d, ca);
            let vb = SimdVec::<$t, $d_ty>::load($d, cb);
            let exp_ge: u64 = ca
                .iter()
                .zip(cb)
                .enumerate()
                .fold(0u64, |acc, (i, (x, y))| acc | ((u64::from(x >= y)) << i));
            let exp_le: u64 = ca
                .iter()
                .zip(cb)
                .enumerate()
                .fold(0u64, |acc, (i, (x, y))| acc | ((u64::from(x <= y)) << i));
            assert_eq!(va.ge(vb).to_bitmask(), exp_ge);
            assert_eq!(va.le(vb).to_bitmask(), exp_le);
        }

        #[cfg(not(miri))]
        arbtest::arbtest(|u| {
            let mut va_buf = vec![0 as $t; len];
            let mut vb_buf = vec![0 as $t; len];
            for i in 0..len {
                va_buf[i] = u.arbitrary()?;
                vb_buf[i] = u.arbitrary()?;
            }
            let va = SimdVec::<$t, $d_ty>::load($d, &va_buf);
            let vb = SimdVec::<$t, $d_ty>::load($d, &vb_buf);
            let exp_ge: u64 = va_buf
                .iter()
                .zip(&vb_buf)
                .enumerate()
                .fold(0u64, |acc, (i, (x, y))| acc | ((u64::from(x >= y)) << i));
            let exp_le: u64 = va_buf
                .iter()
                .zip(&vb_buf)
                .enumerate()
                .fold(0u64, |acc, (i, (x, y))| acc | ((u64::from(x <= y)) << i));
            assert_eq!(va.ge(vb).to_bitmask(), exp_ge);
            assert_eq!(va.le(vb).to_bitmask(), exp_le);
            Ok(())
        });
    }};
}

#[simd_test]
fn test_ge_le_int<D: SimdDescriptor>(d: D) {
    check_ge_le_for_int!(d, i8, D, 1001);
    check_ge_le_for_int!(d, u8, D, 1002);
    check_ge_le_for_int!(d, i16, D, 1003);
    check_ge_le_for_int!(d, u16, D, 1004);
    check_ge_le_for_int!(d, i32, D, 1005);
    check_ge_le_for_int!(d, u32, D, 1006);
    check_ge_le_for_int!(d, i64, D, 1007);
    check_ge_le_for_int!(d, u64, D, 1008);
}

fn check_ge_le_for_float<T, D: SimdDescriptor>(d: D, special: &[T])
where
    T: TestScalar + FloatElement + PartialOrd,
    T::Mask: MaskPack4,
{
    let len = SimdVec::<T, D>::LEN;
    let n = special.len();
    let pairs: Vec<(T, T)> = special
        .iter()
        .flat_map(|&x| special.iter().map(move |&y| (x, y)))
        .collect();
    for chunk in pairs.chunks(len) {
        let mut a = vec![special[0]; len];
        let mut b = vec![special[0]; len];
        for (i, &(x, y)) in chunk.iter().enumerate() {
            a[i] = x;
            b[i] = y;
        }
        let va = SimdVec::load(d, &a);
        let vb = SimdVec::load(d, &b);
        let ge = va.ge(vb);
        let le = va.le(vb);
        let exp_ge: u64 = a
            .iter()
            .zip(&b)
            .enumerate()
            .fold(0u64, |acc, (i, (x, y))| acc | (u64::from(x >= y) << i));
        let exp_le: u64 = a
            .iter()
            .zip(&b)
            .enumerate()
            .fold(0u64, |acc, (i, (x, y))| acc | (u64::from(x <= y) << i));
        assert_eq!(ge.to_bitmask(), exp_ge);
        assert_eq!(le.to_bitmask(), exp_le);
        assert_eq!(
            ge.first_true(),
            (0..len).find(|&i| a[i] >= b[i]).unwrap_or(len)
        );
        assert_eq!(
            ge.first_false(),
            (0..len)
                .find(|&i| {
                    let g = a[i] >= b[i];
                    !g
                })
                .unwrap_or(len)
        );
        assert_eq!(
            le.last_true(),
            (0..len).rfind(|&i| a[i] <= b[i]).unwrap_or(len)
        );
        assert_eq!(
            le.last_false(),
            (0..len)
                .rfind(|&i| {
                    let l = a[i] <= b[i];
                    !l
                })
                .unwrap_or(len)
        );
    }

    // Exercise float mask `to_bitmask_2` and `to_bitmask_4` on non-trivial special pairs.
    let mut v0_buf = vec![special[0]; len];
    let k = len.min(n);
    v0_buf[..k].copy_from_slice(&special[..k]);
    let v0 = SimdVec::load(d, &v0_buf);
    let v1_buf: Vec<T> = special.iter().copied().rev().cycle().take(len).collect();
    let v1 = SimdVec::load(d, &v1_buf);
    let m0 = v0.ge(v1);
    let m1 = v1.ge(v0);
    let m2 = v0.le(v1);
    let m3 = v1.le(v0);
    assert_eq!(
        m0.to_bitmask_2(m1),
        m0.to_bitmask() | (m1.to_bitmask() << len)
    );
    assert_eq!(
        m0.to_bitmask_4(m1, m2, m3),
        m0.to_bitmask()
            | (m1.to_bitmask() << len)
            | (m2.to_bitmask() << (2 * len))
            | (m3.to_bitmask() << (3 * len))
    );

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let mut a = vec![special[0]; len];
        let mut b = vec![special[0]; len];
        for i in 0..len {
            let pick_a: usize = u.int_in_range(0..=n)?;
            let pick_b: usize = u.int_in_range(0..=n)?;
            a[i] = if pick_a < n {
                special[pick_a]
            } else {
                T::boundary()[i % T::boundary().len()]
            };
            b[i] = if pick_b < n {
                special[pick_b]
            } else {
                T::boundary()[(i + 3) % T::boundary().len()]
            };
        }
        let va = SimdVec::load(d, &a);
        let vb = SimdVec::load(d, &b);
        let exp_ge: u64 = a
            .iter()
            .zip(&b)
            .enumerate()
            .fold(0u64, |acc, (i, (x, y))| acc | (u64::from(x >= y) << i));
        let exp_le: u64 = a
            .iter()
            .zip(&b)
            .enumerate()
            .fold(0u64, |acc, (i, (x, y))| acc | (u64::from(x <= y) << i));
        assert_eq!(va.ge(vb).to_bitmask(), exp_ge);
        assert_eq!(va.le(vb).to_bitmask(), exp_le);
        Ok(())
    });
}

#[simd_test]
fn test_ge_le_float<D: SimdDescriptor>(d: D) {
    let f32_special = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7FC0_0001),
        f32::NEG_INFINITY,
        f32::MIN,
        -1.5,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        0.5,
        1.5,
        f32::MAX,
        f32::INFINITY,
    ];
    check_ge_le_for_float::<f32, D>(d, &f32_special);

    let f64_special = [
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7FF8_0000_0000_0001),
        f64::NEG_INFINITY,
        f64::MIN,
        -2.25,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        0.75,
        2.25,
        f64::MAX,
        f64::INFINITY,
    ];
    check_ge_le_for_float::<f64, D>(d, &f64_special);
}

fn check_broadcast_128<T, D>(d: D, block: &SimdBlock128<T>)
where
    T: SimdElement + PartialEq + std::fmt::Debug,
    D: SimdDescriptor,
{
    let len = SimdVec::<T, D>::LEN;
    let slice = block.as_ref();
    let mut out = vec![T::default(); len];
    SimdVec::<T, D>::load_dup128_array(d, block).store(&mut out);
    for (i, &got) in out.iter().enumerate() {
        assert_eq!(
            got,
            slice[i % slice.len()],
            "load_dup128_array lane={i} len={len}"
        );
    }
    SimdVec::<T, D>::load_dup128(d, slice).store(&mut out);
    for (i, &got) in out.iter().enumerate() {
        assert_eq!(
            got,
            slice[i % slice.len()],
            "load_dup128 lane={i} len={len}"
        );
    }
    let v128 = SimdVec::<T, D::Descriptor128>::load(d.maybe_downgrade_128bit(), slice);
    SimdVec::<T, D>::broadcast_128(d, v128).store(&mut out);
    for (i, &got) in out.iter().enumerate() {
        assert_eq!(
            got,
            slice[i % slice.len()],
            "broadcast_128 lane={i} len={len}"
        );
    }
}

#[simd_test]
fn test_broadcast_128<D: SimdDescriptor>(d: D) {
    check_broadcast_128::<f32, D>(d, &[-0.0, 1.5, -2.25, 3.75]);
    check_broadcast_128::<f64, D>(d, &[-0.0, 42.125]);
    check_broadcast_128::<i8, D>(
        d,
        &[
            -128, -64, -1, 0, 1, 17, 63, 127, -12, 34, -56, 78, -90, 100, -111, 120,
        ],
    );
    check_broadcast_128::<u8, D>(d, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 255]);
    check_broadcast_128::<i16, D>(d, &[-32768, -1, 0, 1, 42, -999, 12345, 32767]);
    check_broadcast_128::<u16, D>(d, &[0, 1, 255, 256, 1024, 32767, 32768, 65535]);
    check_broadcast_128::<i32, D>(d, &[i32::MIN, -42, 1337, i32::MAX]);
    check_broadcast_128::<u32, D>(d, &[0, 0x1234_5678, 0x8000_0000, u32::MAX]);
    check_broadcast_128::<i64, D>(d, &[i64::MIN, i64::MAX]);
    check_broadcast_128::<u64, D>(d, &[0x0123_4567_89AB_CDEF, u64::MAX]);
}

#[simd_test]
fn test_table_lookup_nibbles<D: SimdDescriptor>(d: D) {
    let blen = U8Vec::<D>::LEN;
    let tbl128: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(5));
    let broadcast_tbl = U8Vec::load_dup128_array(d, &tbl128);
    let multi_tbl_vec: Vec<u8> = (0..blen)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(11))
        .collect();
    let multi_tbl = U8Vec::load(d, &multi_tbl_vec);

    let (mut out_lo_b, mut out_hi_b) = (vec![0u8; blen], vec![0u8; blen]);
    let (mut out_lo_m, mut out_hi_m) = (vec![0u8; blen], vec![0u8; blen]);

    let all_bytes: Vec<u8> = (0..=255u8).collect();
    for base in (0..all_bytes.len()).step_by(blen) {
        let mut idx = vec![0u8; blen];
        for i in 0..blen {
            idx[i] = all_bytes[(base + i) % 256];
        }
        let vidx = U8Vec::load(d, &idx);
        broadcast_tbl
            .table_lookup_nibbles_lo(vidx)
            .store(&mut out_lo_b);
        broadcast_tbl
            .table_lookup_nibbles_hi(vidx)
            .store(&mut out_hi_b);
        multi_tbl.table_lookup_nibbles_lo(vidx).store(&mut out_lo_m);
        multi_tbl.table_lookup_nibbles_hi(vidx).store(&mut out_hi_m);

        for i in 0..blen {
            let block_base = i & !15;
            let lo_nib = (idx[i] & 0x0F) as usize;
            let hi_nib = (idx[i] >> 4) as usize;
            assert_eq!(out_lo_b[i], tbl128[lo_nib]);
            assert_eq!(out_hi_b[i], tbl128[hi_nib]);
            assert_eq!(out_lo_m[i], multi_tbl_vec[block_base + lo_nib]);
            assert_eq!(out_hi_m[i], multi_tbl_vec[block_base + hi_nib]);
        }
    }
}

fn check_mask_scan_width<W, T, D>(d: D, zero: T, one: T)
where
    W: MaskWidth,
    T: SimdElement + ComparableElement<Mask = W>,
    D: SimdDescriptor,
{
    let len = SimdMask::<W, D>::LEN;
    let full = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };

    let check = |bits: u64, ctx: &str| {
        let m = mask_from_bits::<W, T, D>(d, bits, zero, one);
        let exp_ft = (0..len).find(|&i| ((bits >> i) & 1) != 0).unwrap_or(len);
        let exp_ff = (0..len).find(|&i| ((bits >> i) & 1) == 0).unwrap_or(len);
        let exp_lt = (0..len).rfind(|&i| ((bits >> i) & 1) != 0).unwrap_or(len);
        let exp_lf = (0..len).rfind(|&i| ((bits >> i) & 1) == 0).unwrap_or(len);
        assert_eq!(
            m.first_true(),
            exp_ft,
            "{ctx} first_true bits={bits:#x} len={len}"
        );
        assert_eq!(
            m.first_false(),
            exp_ff,
            "{ctx} first_false bits={bits:#x} len={len}"
        );
        assert_eq!(
            m.last_true(),
            exp_lt,
            "{ctx} last_true bits={bits:#x} len={len}"
        );
        assert_eq!(
            m.last_false(),
            exp_lf,
            "{ctx} last_false bits={bits:#x} len={len}"
        );
    };

    check(0, "all_false");
    check(full, "all_true");
    for k in 0..len {
        check(1u64 << k, "single_true");
        check(full ^ (1u64 << k), "single_false");
    }
    let key_indices = [0, 1, len / 2 - 1, len / 2, len - 2, len - 1];
    for (ai, &i) in key_indices.iter().enumerate() {
        for &j in &key_indices[ai + 1..] {
            if i < j && j < len {
                let pair = (1u64 << i) | (1u64 << j);
                check(pair, "pair_true");
                check(full ^ pair, "pair_false");
            }
        }
    }
    #[cfg(not(miri))]
    for i in 0..len {
        for j in (i + 1)..len {
            let pair = (1u64 << i) | (1u64 << j);
            check(pair, "pair_true");
            check(full ^ pair, "pair_false");
        }
    }
    for pat in [
        0x5555_5555_5555_5555u64,
        0xAAAA_AAAA_AAAA_AAAAu64,
        0xF00F_0FF0_C33C_3CC3u64,
        0x0000_0000_FFFF_0000u64,
        0x0001_0000_8000_0000u64,
    ] {
        check(pat & full, "pattern");
    }

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let bits = u.arbitrary::<u64>()? & full;
        check(bits, "arb");
        Ok(())
    });
}

#[simd_test]
fn test_mask_scan<D: SimdDescriptor>(d: D) {
    check_mask_scan_width::<W8, u8, D>(d, 0, 1);
    check_mask_scan_width::<W16, u16, D>(d, 0, 1);
    check_mask_scan_width::<W32, u32, D>(d, 0, 1);
    check_mask_scan_width::<W64, u64, D>(d, 0, 1);
}

fn check_pack2<W, T, D>(d: D, zero: T, one: T)
where
    W: MaskPack2,
    T: SimdElement + ComparableElement<Mask = W>,
    D: SimdDescriptor,
{
    let len = SimdMask::<W, D>::LEN;
    let full = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };

    let check = |b0: u64, b1: u64, ctx: &str| {
        let m0 = mask_from_bits::<W, T, D>(d, b0, zero, one);
        let m1 = mask_from_bits::<W, T, D>(d, b1, zero, one);
        let expected = (b0 & full) | ((b1 & full) << len);
        assert_eq!(m0.to_bitmask_2(m1), expected, "{ctx} len={len}");
    };

    check(0, 0, "zeros");
    check(full, full, "ones");
    check(full, 0, "hi_zero");
    check(0, full, "lo_zero");
    for k in 0..len {
        check(1u64 << k, 0, "single_0");
        check(0, 1u64 << k, "single_1");
        check(1u64 << k, 1u64 << (len - 1 - k), "diag");
    }
    check(
        0x5555_5555_5555_5555u64 & full,
        0xAAAA_AAAA_AAAA_AAAAu64 & full,
        "alt",
    );

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let b0 = u.arbitrary::<u64>()? & full;
        let b1 = u.arbitrary::<u64>()? & full;
        check(b0, b1, "arb");
        Ok(())
    });
}

fn check_pack4<W, T, D>(d: D, zero: T, one: T)
where
    W: MaskPack4,
    T: SimdElement + ComparableElement<Mask = W>,
    D: SimdDescriptor,
{
    let len = SimdMask::<W, D>::LEN;
    let full = (1u64 << len) - 1;

    let check = |b0: u64, b1: u64, b2: u64, b3: u64, ctx: &str| {
        let m0 = mask_from_bits::<W, T, D>(d, b0, zero, one);
        let m1 = mask_from_bits::<W, T, D>(d, b1, zero, one);
        let m2 = mask_from_bits::<W, T, D>(d, b2, zero, one);
        let m3 = mask_from_bits::<W, T, D>(d, b3, zero, one);
        let expected = (b0 & full)
            | ((b1 & full) << len)
            | ((b2 & full) << (2 * len))
            | ((b3 & full) << (3 * len));
        assert_eq!(m0.to_bitmask_4(m1, m2, m3), expected, "{ctx} len={len}");
    };

    check(0, 0, 0, 0, "zeros");
    check(full, full, full, full, "ones");
    check(full, 0, full, 0, "checker_a");
    check(0, full, 0, full, "checker_b");
    for k in 0..len {
        let bit = 1u64 << k;
        check(bit, 0, 0, 0, "single_0");
        check(0, bit, 0, 0, "single_1");
        check(0, 0, bit, 0, "single_2");
        check(0, 0, 0, bit, "single_3");
    }
    check(
        0x5555 & full,
        0xAAAA & full,
        0x3333 & full,
        0xCCCC & full,
        "mixed_patterns",
    );

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let b0 = u.arbitrary::<u64>()? & full;
        let b1 = u.arbitrary::<u64>()? & full;
        let b2 = u.arbitrary::<u64>()? & full;
        let b3 = u.arbitrary::<u64>()? & full;
        check(b0, b1, b2, b3, "arb");
        Ok(())
    });
}

#[simd_test]
fn test_mask_pack_2_4<D: SimdDescriptor>(d: D) {
    check_pack2::<W16, u16, D>(d, 0, 1);
    check_pack2::<W32, u32, D>(d, 0, 1);
    check_pack2::<W64, u64, D>(d, 0, 1);
    check_pack4::<W32, u32, D>(d, 0, 1);
    check_pack4::<W64, u64, D>(d, 0, 1);
}

#[simd_test]
fn test_load_dup128_and_msb0_and_table64<D: SimdDescriptor>(d: D) {
    let bytes16: [u8; 16] = std::array::from_fn(|i| (i * 11 + 3) as u8);
    let mut out8 = vec![0u8; U8Vec::<D>::LEN];
    U8Vec::load_dup128(d, &bytes16).store(&mut out8);
    for (i, &b) in out8.iter().enumerate() {
        assert_eq!(b, bytes16[i % 16], "load_dup128 u8 lane={i}");
    }
    U8Vec::load_dup128_array(d, &bytes16).store(&mut out8);
    for (i, &b) in out8.iter().enumerate() {
        assert_eq!(b, bytes16[i % 16], "load_dup128_array lane={i}");
    }

    let u32_4 = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    let mut out32 = vec![0u32; U32Vec::<D>::LEN];
    U32Vec::load_dup128(d, &u32_4).store(&mut out32);
    for (i, &w) in out32.iter().enumerate() {
        assert_eq!(w, u32_4[i % 4], "load_dup128 u32 lane={i}");
    }

    // `table_lookup_bytes_msb0` across values with bit 7 cleared (>15 aliases low nibble) and set
    // (0).
    let tbl: Vec<u8> = (0..U8Vec::<D>::LEN).map(|i| (i * 5 + 7) as u8).collect();
    let idx_cases = [0u8, 1, 15, 16, 17, 31, 63, 127, 128, 129, 255];
    let idx: Vec<u8> = (0..U8Vec::<D>::LEN)
        .map(|i| idx_cases[i % idx_cases.len()])
        .collect();
    U8Vec::load(d, &tbl)
        .table_lookup_bytes_msb0(U8Vec::load(d, &idx))
        .store(&mut out8);
    for i in 0..U8Vec::<D>::LEN {
        let lane_base = (i / 16) * 16;
        let expected = if (idx[i] & 0x80) != 0 {
            0
        } else {
            tbl[lane_base + (idx[i] & 0x0F) as usize]
        };
        assert_eq!(out8[i], expected, "msb0 lane={i} idx={:#x}", idx[i]);
    }

    // `U8Table64::lookup_in_range` and `U8Table64::lookup` across all 64 indices.
    let table64: [u8; 64] = std::array::from_fn(|i| ((i * 37 + 19) & 0xFF) as u8);
    let prepared = U8Vec::prepare_table_64(d, &table64);
    for base in (0..64).step_by(U8Vec::<D>::LEN.min(64)) {
        let idxs: Vec<u8> = (0..U8Vec::<D>::LEN)
            .map(|k| ((base + k) % 64) as u8)
            .collect();
        prepared
            .lookup_in_range(U8Vec::load(d, &idxs))
            .store(&mut out8);
        for k in 0..U8Vec::<D>::LEN {
            assert_eq!(out8[k], table64[idxs[k] as usize]);
        }
        let high_idxs: Vec<u8> = idxs.iter().map(|&x| x | 0xC0).collect();
        prepared.lookup(U8Vec::load(d, &high_idxs)).store(&mut out8);
        for k in 0..U8Vec::<D>::LEN {
            assert_eq!(out8[k], table64[(high_idxs[k] & 0x3F) as usize]);
        }
    }
}

fn check_from_bitmask_width<W: MaskWidth, D: SimdDescriptor>(d: D) {
    let len = SimdMask::<W, D>::LEN;
    let full = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    assert_eq!(SimdMask::<W, D>::from_bitmask(d, 0).to_bitmask(), 0);
    assert_eq!(
        SimdMask::<W, D>::from_bitmask(d, u64::MAX).to_bitmask(),
        full
    );
    for n in 0..=len + 2 {
        let exp = if n.min(len) >= 64 {
            u64::MAX
        } else {
            (1u64 << n.min(len)) - 1
        };
        assert_eq!(
            SimdMask::<W, D>::first_n(d, n).to_bitmask(),
            exp,
            "first_n({n}) len={len}"
        );
    }
    for lane in 0..len {
        let b = 1u64 << lane;
        assert_eq!(SimdMask::<W, D>::from_bitmask(d, b).to_bitmask(), b);
    }
    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let raw: u64 = u.arbitrary()?;
        assert_eq!(
            SimdMask::<W, D>::from_bitmask(d, raw).to_bitmask(),
            raw & full
        );
        Ok(())
    });
}

#[simd_test]
fn test_mask_from_bitmask_and_u32_lane_tables<D: SimdDescriptor>(d: D) {
    check_from_bitmask_width::<W8, D>(d);
    check_from_bitmask_width::<W16, D>(d);
    check_from_bitmask_width::<W32, D>(d);
    check_from_bitmask_width::<W64, D>(d);

    let len = U32Vec::<D>::LEN;
    let a: Vec<u32> = (0..len).map(|i| 0x1000_0000 + i as u32 * 13).collect();
    let b: Vec<u32> = (0..len).map(|i| 0x2000_0000 + i as u32 * 29).collect();
    let va = U32Vec::load(d, &a);
    let vb = U32Vec::load(d, &b);
    let mut out = vec![0u32; len];

    for shift in 0..(2 * len) {
        let idxs: Vec<u32> = (0..len).map(|i| ((i + shift) ^ 1) as u32).collect();
        let vi = U32Vec::load(d, &idxs);
        va.table_lookup_lanes(vi).store(&mut out);
        for k in 0..len {
            assert_eq!(out[k], a[(idxs[k] as usize) & (len - 1)]);
        }
        U32Vec::two_tables_lookup_lanes(va, vb, vi).store(&mut out);
        for k in 0..len {
            let idx = (idxs[k] as usize) & (2 * len - 1);
            let exp = if idx < len { a[idx] } else { b[idx - len] };
            assert_eq!(out[k], exp);
        }
    }

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let mut idxs = vec![0u32; len];
        for x in &mut idxs {
            *x = u.arbitrary()?;
        }
        let vi = U32Vec::load(d, &idxs);
        va.table_lookup_lanes(vi).store(&mut out);
        for k in 0..len {
            assert_eq!(out[k], a[(idxs[k] as usize) & (len - 1)]);
        }
        U32Vec::two_tables_lookup_lanes(va, vb, vi).store(&mut out);
        for k in 0..len {
            let idx = (idxs[k] as usize) & (2 * len - 1);
            let exp = if idx < len { a[idx] } else { b[idx - len] };
            assert_eq!(out[k], exp);
        }
        Ok(())
    });
}

#[simd_test]
fn test_u8_compress_store<D: SimdDescriptor>(d: D) {
    let len = U8Vec::<D>::LEN;
    let src: Vec<u8> = (0..len).map(|i| (i * 7 + 1) as u8).collect();
    let v = U8Vec::load(d, &src);

    let full_bits = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut patterns = vec![
        0u64,
        full_bits,
        1u64,
        1u64 << (len - 1),
        0x5555_5555_5555_5555u64 & full_bits,
        0xAAAA_AAAA_AAAA_AAAAu64 & full_bits,
        0x00FF_0F0F_F00F_1234u64 & full_bits,
    ];
    for step in 0..len {
        patterns.push(1u64 << step);
    }

    for &pat in &patterns {
        let mask = crate::Mask8::<D>::from_bitmask(d, pat);
        let expected: Vec<u8> = src
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| if ((pat >> i) & 1) != 0 { Some(b) } else { None })
            .collect();

        // Exact-sized destination buffer (no extra slack).
        let mut exact = vec![0xCCu8; expected.len()];
        let w_exact = v.compress_store(mask, &mut exact);
        assert_eq!(w_exact, expected.len());
        assert_eq!(exact, expected);

        // Over-provisioned destination buffer (slack path, verifying sentinel tail is fine).
        let mut slack = vec![0xAAu8; len + 32];
        let w_slack = v.compress_store(mask, &mut slack);
        assert_eq!(w_slack, expected.len());
        assert_eq!(&slack[..w_slack], expected.as_slice());

        // Exact D::BYTES destination buffer (hits register fast path even at exact `D::BYTES`).
        let mut bytes_exact = vec![0x55u8; len];
        let w_bytes = v.compress_store(mask, &mut bytes_exact);
        assert_eq!(w_bytes, expected.len());
        assert_eq!(&bytes_exact[..w_bytes], expected.as_slice());
    }
}

#[simd_test]
fn test_load_2x128<D: SimdDescriptor>(d: D) {
    if D::BYTES < 32 {
        return;
    }
    let lo: [u8; 16] = std::array::from_fn(|i| (10 + i) as u8);
    let hi: [u8; 16] = std::array::from_fn(|i| (100 + i) as u8);
    let mut out = vec![0u8; D::BYTES];
    U8Vec::load_2x128_array(d, &lo, &hi).store(&mut out);
    assert_eq!(&out[..16], &lo);
    assert_eq!(&out[16..32], &hi);
    for &b in &out[32..] {
        assert_eq!(b, 0);
    }
}

#[simd_test]
fn test_u8_table_64_128_and_expand_compress<D: SimdDescriptor>(d: D) {
    let mut table128 = [0u8; 128];
    for (i, slot) in table128.iter_mut().enumerate() {
        *slot = ((i * 37 + 13) & 0xFF) as u8;
    }
    let table64: [u8; 64] = table128[..64].try_into().unwrap();
    let prep64 = U8Vec::prepare_table_64(d, &table64);
    let prep128 = U8Vec::prepare_table_128(d, &table128);

    let mut idx_arr = vec![0u8; D::BYTES];
    let mut src_arr = vec![0u8; D::BYTES];
    let mut base_arr = vec![0u8; D::BYTES];
    for i in 0..D::BYTES {
        idx_arr[i] = ((i * 29 + 5) & 0xFF) as u8;
        src_arr[i] = (i * 7 + 1) as u8;
        base_arr[i] = (200usize.wrapping_sub(i)) as u8;
    }

    let idx = U8Vec::load(d, &idx_arr);
    let mut out64 = vec![0u8; D::BYTES];
    prep64.lookup(idx).store(&mut out64);
    let mut out128 = vec![0u8; D::BYTES];
    prep128.lookup(idx).store(&mut out128);
    let mut out64_ir = vec![0u8; D::BYTES];
    prep64
        .lookup_in_range(idx & U8Vec::splat(d, 0x3F))
        .store(&mut out64_ir);
    let mut out128_ir = vec![0u8; D::BYTES];
    prep128
        .lookup_in_range(idx & U8Vec::splat(d, 0x7F))
        .store(&mut out128_ir);

    for i in 0..D::BYTES {
        let v = idx_arr[i];
        assert_eq!(out64[i], table64[(v & 0x3F) as usize]);
        assert_eq!(out64_ir[i], table64[(v & 0x3F) as usize]);
        assert_eq!(out128[i], table128[(v & 0x7F) as usize]);
        assert_eq!(out128_ir[i], table128[(v & 0x7F) as usize]);
    }

    let src = U8Vec::load(d, &src_arr);
    let base = U8Vec::load(d, &base_arr);
    for mask_bits in [
        0u64,
        !0u64,
        0xAAAA_5555_0F0F_3333u64,
        0x1234_5678_9ABC_DEF0u64,
    ] {
        let mut ez = vec![0u8; D::BYTES];
        src.expand_zero(mask_bits).store(&mut ez);
        let mut lez = vec![0u8; D::BYTES];
        U8Vec::load_expand_zero(d, mask_bits, &src_arr).store(&mut lez);
        let mut em = vec![0u8; D::BYTES];
        src.expand_merge(base, mask_bits).store(&mut em);
        let mut lem = vec![0u8; D::BYTES];
        U8Vec::load_expand_merge(d, base, mask_bits, &src_arr).store(&mut lem);
        let mut cz = vec![0u8; D::BYTES];
        src.compress_zero(mask_bits).store(&mut cz);

        let mut k = 0usize;
        let mut ck = 0usize;
        let mut exp_cz = vec![0u8; D::BYTES];
        for i in 0..D::BYTES {
            let bit = ((mask_bits >> i) & 1) != 0;
            assert_eq!(ez[i], if bit { src_arr[k] } else { 0 });
            assert_eq!(lez[i], ez[i]);
            assert_eq!(em[i], if bit { src_arr[k] } else { base_arr[i] });
            assert_eq!(lem[i], em[i]);
            if bit {
                k += 1;
                exp_cz[ck] = src_arr[i];
                ck += 1;
            }
        }
        assert_eq!(cz, exp_cz);
    }
}

#[simd_test]
fn test_count_ones_sum_to_u64_and_slide_up<D: SimdDescriptor>(d: D) {
    let bytes: Vec<u8> = (0..D::BYTES)
        .map(|i| ((i * 53 + 17) & 0xFF) as u8)
        .collect();
    let vu8 = U8Vec::load(d, &bytes);
    let expected_sum: u64 = bytes.iter().map(|&b| b as u64).sum();
    assert_eq!(vu8.sum_to_u64(), expected_sum);

    // Check hardware/fallback count_ones across all signed/unsigned integer widths.
    let mut c_u8 = vec![0u8; D::BYTES];
    vu8.count_ones().store(&mut c_u8);
    for i in 0..D::BYTES {
        assert_eq!(c_u8[i], bytes[i].count_ones() as u8);
    }

    let i8s: Vec<i8> = bytes.iter().map(|&b| b as i8).collect();
    let mut c_i8 = vec![0i8; D::BYTES];
    I8Vec::load(d, &i8s).count_ones().store(&mut c_i8);
    for i in 0..D::BYTES {
        assert_eq!(c_i8[i], i8s[i].count_ones() as i8);
    }

    let u16s: Vec<u16> = (0..U16Vec::<D>::LEN)
        .map(|i| ((i * 0x1357 + 0x9AB) & 0xFFFF) as u16)
        .collect();
    let mut c_u16 = vec![0u16; U16Vec::<D>::LEN];
    U16Vec::load(d, &u16s).count_ones().store(&mut c_u16);
    for i in 0..u16s.len() {
        assert_eq!(c_u16[i], u16s[i].count_ones() as u16);
    }

    let u32s: Vec<u32> = (0..U32Vec::<D>::LEN)
        .map(|i| (i as u32).wrapping_mul(0x9E37_79B9))
        .collect();
    let mut c_u32 = vec![0u32; U32Vec::<D>::LEN];
    U32Vec::load(d, &u32s).count_ones().store(&mut c_u32);
    for i in 0..u32s.len() {
        assert_eq!(c_u32[i], u32s[i].count_ones());
    }

    let u64s: Vec<u64> = (0..U64Vec::<D>::LEN)
        .map(|i| (i as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 1)
        .collect();
    let mut c_u64 = vec![0u64; U64Vec::<D>::LEN];
    U64Vec::load(d, &u64s).count_ones().store(&mut c_u64);
    for i in 0..u64s.len() {
        assert_eq!(c_u64[i], u64s[i].count_ones() as u64);
    }

    macro_rules! check_slide_up {
        ($blocks:expr) => {{
            let mut got = vec![0u8; D::BYTES];
            vu8.slide_up_128_blocks::<$blocks>().store(&mut got);
            let shift = $blocks * 16;
            for i in 0..D::BYTES {
                let exp = if i < shift { 0 } else { bytes[i - shift] };
                assert_eq!(got[i], exp, "blocks={} lane={}", $blocks, i);
            }
        }};
    }
    check_slide_up!(0);
    check_slide_up!(1);
    check_slide_up!(2);
    check_slide_up!(3);
    check_slide_up!(4);

    macro_rules! check_shift_bytes_up_in_128 {
        ($shift:expr) => {{
            let shift: usize = $shift;
            let mut got = vec![0u8; D::BYTES];
            vu8.shift_bytes_up_in_128::<$shift>().store(&mut got);
            for (i, &got_b) in got.iter().enumerate() {
                let in_lane = i % 16;
                let exp = if in_lane < shift { 0 } else { bytes[i - shift] };
                assert_eq!(got_b, exp, "shift={shift} lane={i}");
            }
        }};
    }
    check_shift_bytes_up_in_128!(0);
    check_shift_bytes_up_in_128!(1);
    check_shift_bytes_up_in_128!(2);
    check_shift_bytes_up_in_128!(4);
    check_shift_bytes_up_in_128!(8);
    check_shift_bytes_up_in_128!(15);
    check_shift_bytes_up_in_128!(16);
}

#[simd_test]
fn test_u8_compress_store_buffer_sizes<D: SimdDescriptor>(d: D) {
    let len = U8Vec::<D>::LEN;
    let src: Vec<u8> = (0..len).map(|i| (i * 11 + 3) as u8).collect();
    let v = U8Vec::load(d, &src);
    let full_bits = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut masks = vec![0u64, full_bits, 0xAAAA_AAAA_AAAA_AAAAu64 & full_bits, 1u64];
    for bit in 0..len {
        masks.push(1u64 << bit);
    }
    for pat in masks {
        let mask = crate::Mask8::from_bitmask(d, pat);
        let expected: Vec<u8> = src
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(i, b)| (((pat >> i) & 1) != 0).then_some(b))
            .collect();
        for cap in expected.len()..=(len + 4).min(72) {
            let mut dst = vec![0x99u8; cap];
            let w = v.compress_store(mask, &mut dst);
            assert_eq!(w, expected.len());
            assert_eq!(&dst[..w], expected.as_slice());
        }
    }
}

#[simd_test]
fn test_u32_compress_zero<D: SimdDescriptor>(d: D) {
    let len = U32Vec::<D>::LEN;
    let src_arr: Vec<u32> = (0..len)
        .map(|i| 0x1020_3000u32 + (i as u32) * 0x0102_0305u32)
        .collect();
    let v = U32Vec::load(d, &src_arr);
    let mut patterns: Vec<u64> = if len <= 8 {
        (0..(1u64 << len)).collect()
    } else {
        let mut p: Vec<u64> = (0u64..256).collect();
        p.extend([
            0u64,
            u64::MAX,
            0xFFFF,
            0xAAAA,
            0x5555,
            0xF00F,
            0x0FF0,
            0x8001,
            0xCAFE_BABEu64,
        ]);
        for bit in 0..len {
            p.push(1u64 << bit);
            p.push(!(1u64 << bit));
        }
        p
    };
    patterns.push(u64::MAX);
    let mut got = vec![0u32; len];
    for mask_bits in patterns {
        v.compress_zero(mask_bits).store(&mut got);
        let mut exp = vec![0u32; len];
        let mut k = 0usize;
        for (i, &val) in src_arr.iter().enumerate() {
            if ((mask_bits >> i) & 1) != 0 {
                exp[k] = val;
                k += 1;
            }
        }
        assert_eq!(
            got, exp,
            "u32 compress_zero mismatch for mask {mask_bits:#x}"
        );
    }
}

#[simd_test]
fn test_u8_compress_store_short_dest_panics<D: SimdDescriptor>(d: D) {
    let len = U8Vec::<D>::LEN;
    let src: Vec<u8> = (0..len).map(|i| i as u8).collect();
    let v = U8Vec::load(d, &src);
    let mask = crate::Mask8::from_bitmask(d, 0x0F);
    let mut short_dst = [0u8; 3];
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = v.compress_store(mask, &mut short_dst);
    }))
    .expect_err("compress_store with len < active lanes should panic");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&'static str>().copied())
        .unwrap_or("");
    assert!(
        msg.contains("compress_store dest len"),
        "unexpected panic message: {msg:?}"
    );
}

#[simd_test]
fn test_lt16_or_msb_concat_even_and_u32_load_expand<D: SimdDescriptor>(d: D) {
    let b_len = U8Vec::<D>::LEN;
    let tbl: Vec<u8> = (0..b_len).map(|i| (i * 9 + 11) as u8).collect();
    let valid_idx = [0u8, 1, 5, 15, 128, 129, 200, 255];
    let idx: Vec<u8> = (0..b_len).map(|i| valid_idx[i % valid_idx.len()]).collect();
    let mut out8 = vec![0u8; b_len];
    U8Vec::load(d, &tbl)
        .table_lookup_bytes_lt16_or_msb(U8Vec::load(d, &idx))
        .store(&mut out8);
    for i in 0..b_len {
        let lane_base = (i / 16) * 16;
        let exp = if idx[i] < 16 {
            tbl[lane_base + idx[i] as usize]
        } else {
            0
        };
        assert_eq!(out8[i], exp, "lt16_or_msb lane={i}");
    }

    let lo: Vec<u8> = (0..b_len).map(|i| (i * 3 + 1) as u8).collect();
    let hi: Vec<u8> = (0..b_len).map(|i| (i * 5 + 7) as u8).collect();
    U8Vec::concat_even_bytes(U8Vec::load(d, &lo), U8Vec::load(d, &hi)).store(&mut out8);
    let half = b_len / 2;
    for i in 0..half {
        assert_eq!(out8[i], lo[2 * i], "concat_even lo i={i}");
        assert_eq!(out8[half + i], hi[2 * i], "concat_even hi i={i}");
    }

    let u32_len = U32Vec::<D>::LEN;
    let raw_u8: Vec<u8> = (0..u32_len).map(|i| (i * 17 + 5) as u8).collect();
    let v32 = U32Vec::load_from_u8(d, &raw_u8);
    let mut out32 = vec![0u32; u32_len];
    v32.store(&mut out32);
    for i in 0..u32_len {
        assert_eq!(out32[i], raw_u8[i] as u32, "load_from_u8 i={i}");
    }

    let full = if u32_len == 64 {
        u64::MAX
    } else {
        (1u64 << u32_len) - 1
    };
    let mut patterns = vec![0u64, full, 0xAAAA & full, 0x5555 & full, 0xA55A & full];
    for bit in 0..u32_len {
        patterns.push(1u64 << bit);
        patterns.push(!(1u64 << bit) & full);
    }
    let src32_arr: Vec<u32> = (0..u32_len).map(|i| 0x0102_0300u32 + i as u32).collect();
    let src32 = U32Vec::load(d, &src32_arr);
    for pat in patterns {
        let mask = crate::Mask32::<D>::from_bitmask(d, pat);
        src32.expand_zero(mask).store(&mut out32);
        let mut k = 0usize;
        for (i, &got) in out32.iter().enumerate() {
            let exp = if ((pat >> i) & 1) != 0 {
                let v = src32_arr[k];
                k += 1;
                v
            } else {
                0
            };
            assert_eq!(got, exp, "u32 expand_zero pat={pat:#x} i={i}");
        }
    }
}

#[simd_test]
fn test_u8_load_low64_zero_and_two_tables_lookup_128<D: SimdDescriptor>(d: D) {
    let b_len = U8Vec::<D>::LEN;
    let patterns = [
        [0u8; 8],
        [0xFFu8; 8],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [0x80, 0x7F, 0x00, 0x55, 0xAA, 0x13, 0x37, 0x99],
    ];
    let mut out8 = vec![0xCCu8; b_len];
    for pat in patterns {
        U8Vec::load_low64_zero(d, &pat).store(&mut out8);
        assert_eq!(&out8[..8], &pat, "load_low64_zero low 8 mismatch");
        assert!(
            out8[8..].iter().all(|&x| x == 0),
            "load_low64_zero upper bytes not zeroed: {:?}",
            &out8[8..]
        );
    }

    let d128 = d.maybe_downgrade_128bit();
    let a: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(3));
    let b: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(101));
    let va = U8Vec::load_dup128_array(d128, &a);
    let vb = U8Vec::load_dup128_array(d128, &b);
    let mut got16 = [0u8; 16];

    // All 16 shift patterns from `offset in 16..32` plus boundary indices (`0, 15, 16, 31`).
    for off in 16..32 {
        let idx: [u8; 16] = core::array::from_fn(|j| (32 - off + j) as u8);
        let vi = U8Vec::load_dup128_array(d128, &idx);
        U8Vec::two_tables_lookup_128_in_range(d, va, vb, vi).store(&mut got16);
        for j in 0..16 {
            let s = idx[j] as usize;
            let exp = if s < 16 { a[s] } else { b[s - 16] };
            assert_eq!(got16[j], exp, "two_tables_lookup_128 off={off} j={j}");
        }
    }
    let boundary_idx: [u8; 16] = [0, 15, 16, 31, 31, 16, 15, 0, 1, 14, 17, 30, 8, 24, 7, 23];
    U8Vec::two_tables_lookup_128_in_range(d, va, vb, U8Vec::load_dup128_array(d128, &boundary_idx))
        .store(&mut got16);
    for j in 0..16 {
        let s = boundary_idx[j] as usize;
        let exp = if s < 16 { a[s] } else { b[s - 16] };
        assert_eq!(got16[j], exp, "two_tables_lookup_128 boundary j={j}");
    }

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let mut idx = [0u8; 16];
        for x in &mut idx {
            *x = u.arbitrary::<u8>()? & 31;
        }
        let vi = U8Vec::load_dup128_array(d128, &idx);
        U8Vec::two_tables_lookup_128_in_range(d, va, vb, vi).store(&mut got16);
        for j in 0..16 {
            let s = idx[j] as usize;
            let exp = if s < 16 { a[s] } else { b[s - 16] };
            assert_eq!(got16[j], exp);
        }
        Ok(())
    });
}

#[simd_test]
fn test_popcount_bytes<D: SimdDescriptor>(d: D) {
    let mut lengths: Vec<usize> = (0..=520).collect();
    lengths.extend_from_slice(&[959, 960, 961, 1024, 1500, 1919, 1920, 1921, 3840]);
    for &len in &lengths {
        for offset in 0..8 {
            if offset > 0 && len > 520 {
                continue;
            }
            let mut buf = vec![0xA5u8; len + offset + 8];
            for (i, slot) in buf[offset..offset + len].iter_mut().enumerate() {
                *slot = ((i.wrapping_mul(37) ^ (i >> 3) ^ offset.wrapping_mul(13)) & 0xFF) as u8;
            }
            let data = &buf[offset..offset + len];
            let expected: usize = data.iter().map(|b| b.count_ones() as usize).sum();
            assert_eq!(
                d.popcount_bytes(data),
                expected,
                "popcount_bytes len={len} offset={offset}"
            );
        }
    }
    for len in 0..=64 {
        let zeros = vec![0u8; len];
        assert_eq!(
            d.popcount_bytes(&zeros),
            0,
            "popcount_bytes zeros len={len}"
        );
        let ones = vec![0xFFu8; len];
        assert_eq!(
            d.popcount_bytes(&ones),
            len * 8,
            "popcount_bytes ones len={len}"
        );
    }
    let all_ones = vec![0xFFu8; 33 * 1024 + 17];
    assert_eq!(d.popcount_bytes(&all_ones), all_ones.len() * 8);
}

#[simd_test]
fn test_u8_partition_store<D: SimdDescriptor>(d: D) {
    let len = U8Vec::<D>::LEN;
    let src: Vec<u8> = (0..len).map(|i| (i * 11 + 3) as u8).collect();
    let v = U8Vec::load(d, &src);

    let full_bits = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mut patterns = vec![
        0u64,
        full_bits,
        1u64,
        1u64 << (len - 1),
        0x5555_5555_5555_5555u64 & full_bits,
        0xAAAA_AAAA_AAAA_AAAAu64 & full_bits,
        0x00FF_0F0F_F00F_1234u64 & full_bits,
    ];
    for step in 0..len {
        patterns.push(1u64 << step);
    }

    for &pat in &patterns {
        let mask = crate::Mask8::<D>::from_bitmask(d, pat);
        let exp_l: Vec<u8> = src
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| if ((pat >> i) & 1) != 0 { Some(b) } else { None })
            .collect();
        let exp_r: Vec<u8> = src
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| if ((pat >> i) & 1) == 0 { Some(b) } else { None })
            .collect();

        let mut exact_l = vec![0xCCu8; exp_l.len()];
        let mut exact_r = vec![0xDDu8; exp_r.len()];
        let (nl, nr) = v.partition_store(mask, &mut exact_l, &mut exact_r);
        assert_eq!((nl, nr), (exp_l.len(), exp_r.len()));
        assert_eq!(exact_l, exp_l);
        assert_eq!(exact_r, exp_r);

        let mut slack_l = vec![0xAAu8; len + 16];
        let mut slack_r = vec![0x55u8; len + 16];
        let (nl_s, nr_s) = v.partition_store(mask, &mut slack_l, &mut slack_r);
        assert_eq!((nl_s, nr_s), (exp_l.len(), exp_r.len()));
        assert_eq!(&slack_l[..nl_s], exp_l.as_slice());
        assert_eq!(&slack_r[..nr_s], exp_r.as_slice());
    }
}

#[simd_test]
fn test_mask8_to_bitmask_x4<D: SimdDescriptor>(d: D) {
    let d128 = d.maybe_downgrade_128bit();
    let pats: [u64; 4] = [0xA55A, 0x00FF, 0xF00F, 0x1234];
    let m0 = crate::Mask8::from_bitmask(d128, pats[0]);
    let m1 = crate::Mask8::from_bitmask(d128, pats[1]);
    let m2 = crate::Mask8::from_bitmask(d128, pats[2]);
    let m3 = crate::Mask8::from_bitmask(d128, pats[3]);
    let expected = pats[0] | (pats[1] << 16) | (pats[2] << 32) | (pats[3] << 48);
    assert_eq!(crate::Mask8::to_bitmask_x4(m0, m1, m2, m3), expected);

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let p0 = u.arbitrary::<u16>()? as u64;
        let p1 = u.arbitrary::<u16>()? as u64;
        let p2 = u.arbitrary::<u16>()? as u64;
        let p3 = u.arbitrary::<u16>()? as u64;
        let got = crate::Mask8::to_bitmask_x4(
            crate::Mask8::from_bitmask(d128, p0),
            crate::Mask8::from_bitmask(d128, p1),
            crate::Mask8::from_bitmask(d128, p2),
            crate::Mask8::from_bitmask(d128, p3),
        );
        assert_eq!(got, p0 | (p1 << 16) | (p2 << 32) | (p3 << 48));
        Ok(())
    });
}

#[simd_test]
fn test_compare_le_edges<D: SimdDescriptor>(d: D) {
    fn check_slice<
        T: crate::ComparableElement + PartialOrd + Copy + std::fmt::Debug,
        D: SimdDescriptor,
    >(
        d: D,
        vals_a: &[T],
        vals_b: &[T],
    ) {
        let n = SimdVec::<T, D>::LEN;
        let a_buf: Vec<T> = (0..n).map(|i| vals_a[i % vals_a.len()]).collect();
        let b_buf: Vec<T> = (0..n).map(|i| vals_b[i % vals_b.len()]).collect();
        let got = SimdVec::load(d, &a_buf)
            .le(SimdVec::load(d, &b_buf))
            .to_bitmask();
        let mut exp = 0u64;
        for i in 0..n {
            if a_buf[i] <= b_buf[i] {
                exp |= 1u64 << i;
            }
        }
        assert_eq!(got, exp, "le mismatch for {}", std::any::type_name::<T>());
    }

    check_slice(
        d,
        &[0u8, 1, 127, 128, 254, 255, 128, 0],
        &[0u8, 0, 128, 127, 255, 254, 128, 255],
    );
    check_slice(
        d,
        &[i8::MIN, -1, 0, 1, i8::MAX, -127, 10],
        &[i8::MIN, 0, -1, 1, i8::MAX - 1, i8::MIN, 10],
    );
    check_slice(
        d,
        &[0u16, 1, 0x7FFF, 0x8000, u16::MAX],
        &[0u16, 0, 0x8000, 0x7FFF, u16::MAX],
    );
    check_slice(
        d,
        &[i16::MIN, -1, 0, 1, i16::MAX],
        &[i16::MIN, 0, -1, 1, i16::MAX - 1],
    );
    check_slice(
        d,
        &[0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX],
        &[0u32, 0, 0x8000_0000, 0x7FFF_FFFF, u32::MAX],
    );
    check_slice(
        d,
        &[i32::MIN, -1, 0, 1, i32::MAX],
        &[i32::MIN, 0, -1, 1, i32::MAX - 1],
    );
    check_slice(
        d,
        &[0u64, 1, i64::MAX as u64, 1u64 << 63, u64::MAX],
        &[0u64, 0, 1u64 << 63, i64::MAX as u64, u64::MAX],
    );
    check_slice(
        d,
        &[i64::MIN, -1, 0, 1, i64::MAX],
        &[i64::MIN, 0, -1, 1, i64::MAX - 1],
    );
    check_slice(
        d,
        &[
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            1.0,
            f32::INFINITY,
            f32::NAN,
            2.0,
            1.0,
        ],
        &[
            f32::NEG_INFINITY,
            0.0,
            -1.0,
            1.0,
            f32::NAN,
            f32::NAN,
            1.0,
            f32::INFINITY,
        ],
    );
    check_slice(
        d,
        &[f64::NEG_INFINITY, -0.0, 0.0, 1.0, f64::INFINITY, f64::NAN],
        &[f64::NEG_INFINITY, 0.0, -1.0, f64::NAN, f64::NAN, 0.0],
    );
}

#[simd_test]
fn test_u8_broadcast_128<D: SimdDescriptor>(d: D) {
    let d128 = d.maybe_downgrade_128bit();
    let src: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(19).wrapping_add(7));
    let v128 = U8Vec::load(d128, &src);
    let mut out = vec![0u8; D::BYTES];
    U8Vec::broadcast_128(d, v128).store(&mut out);
    for (i, &got) in out.iter().enumerate() {
        assert_eq!(got, src[i % 16], "broadcast_128 byte {i}");
    }
}

#[simd_test]
fn test_u32_msb_to_bitmask<D: SimdDescriptor>(d: D) {
    let len = U32Vec::<D>::LEN;
    let base: Vec<u32> = (0..len)
        .map(|i| match i % 4 {
            0 => 0,
            1 => 0x8000_0000,
            2 => 0x7FFF_FFFF,
            _ => 0x8000_0001 | ((i as u32) << 4),
        })
        .collect();
    let got = U32Vec::load(d, &base).msb_to_bitmask();
    let mut exp = 0u64;
    for (i, &v) in base.iter().enumerate() {
        if (v >> 31) != 0 {
            exp |= 1u64 << i;
        }
    }
    assert_eq!(got, exp);

    #[cfg(not(miri))]
    arbtest::arbtest(|u| {
        let mut vals = vec![0u32; len];
        let mut expected = 0u64;
        for (i, slot) in vals.iter_mut().enumerate() {
            let v = u.arbitrary::<u32>()?;
            *slot = v;
            if (v >> 31) != 0 {
                expected |= 1u64 << i;
            }
        }
        assert_eq!(U32Vec::load(d, &vals).msb_to_bitmask(), expected);
        Ok(())
    });
}

#[cfg(feature = "aes")]
#[test]
fn test_aes_fips197_and_descriptors() {
    // NIST FIPS 197 Appendix C.1 AES-128 test vector.
    let key: [u8; 16] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f,
    ];
    let pt: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];
    let expected_ct: [u8; 16] = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5,
        0x5a,
    ];

    let mut rks_sw = [[0u8; 16]; 11];
    crate::aes::expand_aes128_keys_sw(&key, &mut rks_sw);
    assert_eq!(crate::aes::encrypt_rounds_sw(&rks_sw, &pt), expected_ct);

    if let Some(d128) = crate::aes::Aes128Descriptor::new() {
        let (rks_hw, ct_hw, enc1, last1) = d128.call(|d| {
            let mut rks = [[0u8; 16]; 11];
            d.expand_aes128_keys(&key, &mut rks);
            let b_pt = crate::aes::AesBlock128::load(d, &pt);
            let b_rk = crate::aes::AesBlock128::load(d, &rks[1]);
            let ct = d.encrypt_rounds(&rks, b_pt).to_bytes();
            let e1 = b_pt.aesenc(b_rk).to_bytes();
            let l1 = b_pt.aesenclast(b_rk).to_bytes();
            (rks, ct, e1, l1)
        });
        assert_eq!(rks_hw, rks_sw);
        assert_eq!(ct_hw, expected_ct);
        assert_eq!(enc1, crate::aes::aesenc_sw(&pt, &rks_sw[1]));
        assert_eq!(last1, crate::aes::aesenclast_sw(&pt, &rks_sw[1]));
    }

    if let Some(d256) = crate::aes::Vaes256Descriptor::new() {
        let mut msg256 = [0u8; 32];
        msg256[..16].copy_from_slice(&pt);
        msg256[16..].copy_from_slice(&expected_ct);
        let mut rk256 = [0u8; 32];
        rk256[..16].copy_from_slice(&rks_sw[1]);
        rk256[16..].copy_from_slice(&rks_sw[2]);
        let (out_enc, out_last, folded) = d256.call(|d| {
            let v = crate::aes::AesBlock256::load(d, &msg256);
            let k = crate::aes::AesBlock256::load(d, &rk256);
            let mut e = [0u8; 32];
            let mut l = [0u8; 32];
            let enc = v.aesenc(k);
            enc.store(&mut e);
            v.aesenclast(k).store(&mut l);
            let folded = d.as_aes128().call_inlined(|_| enc.xor_halves().to_bytes());
            (e, l, folded)
        });
        assert_eq!(&out_enc[..16], &crate::aes::aesenc_sw(&pt, &rks_sw[1]));
        assert_eq!(
            &out_enc[16..],
            &crate::aes::aesenc_sw(&expected_ct, &rks_sw[2])
        );
        assert_eq!(&out_last[..16], &crate::aes::aesenclast_sw(&pt, &rks_sw[1]));
        assert_eq!(
            &out_last[16..],
            &crate::aes::aesenclast_sw(&expected_ct, &rks_sw[2])
        );
        let exp_folded: [u8; 16] = std::array::from_fn(|i| out_enc[i] ^ out_enc[16 + i]);
        assert_eq!(folded, exp_folded);
    }

    if let Some(d_vl) = crate::aes::Aes128Avx512VlDescriptor::new() {
        let (rks_hw, ct_hw, e1, l1, x3) = d_vl.call(|d| {
            let mut rks = [[0u8; 16]; 11];
            d.expand_aes128_keys(&key, &mut rks);
            let b_pt = crate::aes::AesBlock128Vl::load(d, &pt);
            let b_rk1 = crate::aes::AesBlock128Vl::load(d, &rks[1]);
            let b_rk2 = crate::aes::AesBlock128Vl::load(d, &rks[2]);
            let ct = d.encrypt_rounds(&rks, b_pt).to_bytes();
            let e1 = b_pt.aesenc(b_rk1).to_bytes();
            let l1 = b_pt.aesenclast(b_rk1).to_bytes();
            let x3 = b_pt.xor3(b_rk1, b_rk2).to_bytes();
            let _ = d.call_inlined(|d_in| {
                let mut tmp = crate::aes::AesBlock128Vl::zero(d_in);
                tmp ^= b_rk1;
                tmp
            });
            (rks, ct, e1, l1, x3)
        });
        assert_eq!(rks_hw, rks_sw);
        assert_eq!(ct_hw, expected_ct);
        assert_eq!(e1, crate::aes::aesenc_sw(&pt, &rks_sw[1]));
        assert_eq!(l1, crate::aes::aesenclast_sw(&pt, &rks_sw[1]));
        let exp_x3: [u8; 16] = std::array::from_fn(|i| pt[i] ^ rks_sw[1][i] ^ rks_sw[2][i]);
        assert_eq!(x3, exp_x3);
    }

    if let Some(d256_vl) = crate::aes::VaesAvx512VlDescriptor::new() {
        let mut msg256 = [0u8; 32];
        msg256[..16].copy_from_slice(&pt);
        msg256[16..].copy_from_slice(&expected_ct);
        let mut rk256 = [0u8; 32];
        rk256[..16].copy_from_slice(&rks_sw[1]);
        rk256[16..].copy_from_slice(&rks_sw[2]);
        let mut rk256_b = [0u8; 32];
        rk256_b[..16].copy_from_slice(&rks_sw[3]);
        rk256_b[16..].copy_from_slice(&rks_sw[4]);
        let (out_enc, out_last, out_x3, folded) = d256_vl.call(|d| {
            let v = crate::aes::AesBlock256Vl::load(d, &msg256);
            let k = crate::aes::AesBlock256Vl::load(d, &rk256);
            let k2 = crate::aes::AesBlock256Vl::load(d, &rk256_b);
            let mut e = [0u8; 32];
            let mut l = [0u8; 32];
            let mut x3 = [0u8; 32];
            let enc = v.aesenc(k);
            enc.store(&mut e);
            v.aesenclast(k).store(&mut l);
            v.xor3(k, k2).store(&mut x3);
            let folded = d.call_inlined(|d_in| {
                let mut z = crate::aes::AesBlock256Vl::zero(d_in);
                z ^= enc;
                let _ = d_in.as_vaes256();
                z.xor_halves().to_bytes()
            });
            (e, l, x3, folded)
        });
        assert_eq!(&out_enc[..16], &crate::aes::aesenc_sw(&pt, &rks_sw[1]));
        assert_eq!(
            &out_enc[16..],
            &crate::aes::aesenc_sw(&expected_ct, &rks_sw[2])
        );
        assert_eq!(&out_last[..16], &crate::aes::aesenclast_sw(&pt, &rks_sw[1]));
        assert_eq!(
            &out_last[16..],
            &crate::aes::aesenclast_sw(&expected_ct, &rks_sw[2])
        );
        let exp_x3: [u8; 32] = std::array::from_fn(|i| msg256[i] ^ rk256[i] ^ rk256_b[i]);
        assert_eq!(out_x3, exp_x3);
        let exp_folded: [u8; 16] = std::array::from_fn(|i| out_enc[i] ^ out_enc[16 + i]);
        assert_eq!(folded, exp_folded);
    }
}

#[test]
fn test_avx512_tier_split_and_default_dispatch() {
    #[crate::simd_dispatch(dispatch_default_info)]
    fn default_info_impl<D: SimdDescriptor>(_d: D) -> (usize, bool, bool) {
        (D::BYTES, D::IS_EMULATED, D::HAS_FAST_BYTE_EXPAND_COMPRESS)
    }

    #[cfg(target_arch = "x86_64")]
    fn shared_512<const ICL: bool>(_d: crate::Avx512<ICL>, x: u32) -> (u32, bool) {
        (x + 512, ICL)
    }

    #[simd_specialize(
        Avx512IclDescriptor => shared_512,
        Avx512Descriptor => shared_512,
    )]
    fn dispatch_shared_512<D: SimdDescriptor>(_d: D, x: u32) -> (u32, bool) {
        (x, false)
    }

    assert_eq!(
        dispatch_shared_512(Emu128Descriptor::new().unwrap(), 7),
        (7, false)
    );

    let info = dispatch_default_info();
    #[cfg(target_arch = "x86_64")]
    {
        const {
            assert!(crate::Avx512IclDescriptor::BYTES == 64);
            assert!(crate::Avx512Descriptor::BYTES == 64);
            assert!(crate::Avx512IclDescriptor::HAS_FAST_BYTE_EXPAND_COMPRESS);
            assert!(!crate::Avx512Descriptor::HAS_FAST_BYTE_EXPAND_COMPRESS);
        }
        assert_ne!(
            std::any::TypeId::of::<crate::Avx512Descriptor>(),
            std::any::TypeId::of::<crate::Avx512IclDescriptor>()
        );
        #[cfg(feature = "all-simd")]
        const {
            assert!(cfg!(feature = "avx512icl"));
        }
        if let Some(d) = crate::Avx512Descriptor::new() {
            assert_eq!(format!("{d:?}"), "Avx512Descriptor");
            assert_eq!(dispatch_shared_512(d, 7), (519, false));
        }
        if let Some(icl) = crate::Avx512IclDescriptor::new() {
            assert_eq!(format!("{icl:?}"), "Avx512IclDescriptor");
            assert!(crate::Avx512Descriptor::new().is_some());
            let _: crate::Avx512Descriptor = icl.as_avx512();
            let _: crate::AvxDescriptor = icl.as_avx();
            assert_eq!(dispatch_shared_512(icl, 7), (519, true));
        }
        let expected = if cfg!(feature = "avx512icl") && crate::Avx512IclDescriptor::new().is_some()
        {
            (64, false, true)
        } else if cfg!(feature = "avx512") && crate::Avx512Descriptor::new().is_some() {
            (64, false, false)
        } else if cfg!(feature = "avx") && crate::AvxDescriptor::new().is_some() {
            (32, false, false)
        } else if cfg!(feature = "sse42") && crate::Sse42Descriptor::new().is_some() {
            (16, false, false)
        } else {
            (16, true, false)
        };
        assert_eq!(info, expected);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = info;
}

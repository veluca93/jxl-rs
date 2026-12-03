// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::wrong_self_convention,
    dead_code
)]

use std::fmt::Debug;

use crate::{W8, W16, W32, W64, generic_ops};

pub trait MaskWidth: Sized + Copy + Debug + Send + Sync + 'static {
    type Raw<D: crate::SimdDescriptor>: Copy + Debug + Send + Sync + 'static;
    fn mask_and<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn mask_or<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn mask_xor<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn mask_not<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn mask_andnot<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn mask_all<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> bool;
    fn mask_any<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> bool;
    fn mask_to_bitmask<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> u64;
    fn mask_first_true<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize;
    fn mask_first_false<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize;
    fn mask_last_true<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize;
    fn mask_last_false<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize;
    fn mask_from_bitmask<D: crate::SimdDescriptor>(d: D, bits: u64) -> Self::Raw<D>;
}

pub trait MaskPack2Width: MaskWidth {
    fn mask_to_bitmask_2<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> u64;
}

pub trait MaskPack4Width: MaskPack2Width {
    fn mask_to_bitmask_4<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
        c: Self::Raw<D>,
        e: Self::Raw<D>,
    ) -> u64;
}

pub trait Element: Copy + Default + Debug + Send + Sync + 'static {
    const ZERO: Self;
    type Raw<D: crate::SimdDescriptor>: Copy + Debug + Send + Sync + 'static;
    type Array<D: crate::SimdDescriptor>: AsRef<[Self]>
        + AsMut<[Self]>
        + Copy
        + Debug
        + Send
        + Sync
        + 'static;
    type Block128: AsRef<[Self]> + AsMut<[Self]> + Copy + Debug + Send + Sync + 'static;
    fn zero<D: crate::SimdDescriptor>(d: D) -> Self::Raw<D>;
    fn splat<D: crate::SimdDescriptor>(d: D, v: Self) -> Self::Raw<D>;
    fn extract_lane0<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self;
    fn load<D: crate::SimdDescriptor>(d: D, mem: &[Self]) -> Self::Raw<D>;
    fn store<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, dest: &mut [Self]);
    fn load_array<D: crate::SimdDescriptor>(d: D, mem: &Self::Array<D>) -> Self::Raw<D>;
    fn store_array<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, dest: &mut Self::Array<D>);
    fn load_dup128_array<D: crate::SimdDescriptor>(d: D, mem: &Self::Block128) -> Self::Raw<D>;
    fn load_dup128<D: crate::SimdDescriptor>(d: D, mem: &[Self]) -> Self::Raw<D>;
    fn zero_array<D: crate::SimdDescriptor>() -> Self::Array<D>;
    fn slice_as_array<D: crate::SimdDescriptor>(slice: &[Self]) -> &[Self::Array<D>];
    fn slice_as_array_mut<D: crate::SimdDescriptor>(slice: &mut [Self]) -> &mut [Self::Array<D>];
    fn to_raw_bytes<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> D::RawBytes;
    fn from_raw_bytes<D: crate::SimdDescriptor>(d: D, a: D::RawBytes) -> Self::Raw<D>;
    fn interleave_lo<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn interleave_hi<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn store_interleaved_2<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
        dest: &mut [Self],
    );
    fn store_interleaved_3<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
        c: Self::Raw<D>,
        dest: &mut [Self],
    );
    fn store_interleaved_4<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
        c: Self::Raw<D>,
        e: Self::Raw<D>,
        dest: &mut [Self],
    );
    fn load_deinterleaved_2<D: crate::SimdDescriptor>(
        d: D,
        src: &[Self],
    ) -> (Self::Raw<D>, Self::Raw<D>);
    fn load_deinterleaved_3<D: crate::SimdDescriptor>(
        d: D,
        src: &[Self],
    ) -> (Self::Raw<D>, Self::Raw<D>, Self::Raw<D>);
    fn load_deinterleaved_4<D: crate::SimdDescriptor>(
        d: D,
        src: &[Self],
    ) -> (Self::Raw<D>, Self::Raw<D>, Self::Raw<D>, Self::Raw<D>);
}

pub trait ComparableElement: Element {
    type Mask: crate::MaskWidth;
    fn eq<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
    ) -> <Self::Mask as MaskWidth>::Raw<D>;
    fn gt<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
    ) -> <Self::Mask as MaskWidth>::Raw<D>;
    fn ge<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        b: Self::Raw<D>,
    ) -> <Self::Mask as MaskWidth>::Raw<D>;
    fn eq_zero<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
    ) -> <Self::Mask as MaskWidth>::Raw<D>;
    fn min<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn max<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn mask_select<D: crate::SimdDescriptor>(
        d: D,
        mask: <Self::Mask as MaskWidth>::Raw<D>,
        if_true: Self::Raw<D>,
        if_false: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn mask_select_zero<D: crate::SimdDescriptor>(
        d: D,
        mask: <Self::Mask as MaskWidth>::Raw<D>,
        if_true: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn mask_zero_select<D: crate::SimdDescriptor>(
        d: D,
        mask: <Self::Mask as MaskWidth>::Raw<D>,
        if_false: Self::Raw<D>,
    ) -> Self::Raw<D>;
}

pub trait ArithElement: Element {
    fn add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn sub<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn reduce_add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self;
}

pub trait MulElement: ArithElement {
    fn mul<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
}

pub trait SignedElement: ComparableElement + ArithElement {
    fn neg<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn abs<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn lt_zero<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
    ) -> <Self::Mask as MaskWidth>::Raw<D>;
}

pub trait FloatElement: SignedElement + MulElement {
    fn div<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn mul_add<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        mul: Self::Raw<D>,
        add: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn neg_mul_add<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        mul: Self::Raw<D>,
        add: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn sqrt<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn floor<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn ceil<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn round<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn trunc<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn copysign<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        sign: Self::Raw<D>,
    ) -> Self::Raw<D>;
}

pub trait IntElement: ComparableElement + ArithElement + MulElement {
    const BITS: u32;
    const IS_SIGNED: bool;
    const ONE: Self;
    fn from_u8(v: u8) -> Self;
    fn bit_and<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn bit_or<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn bit_xor<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn bit_not<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn andnot<D: crate::SimdDescriptor>(d: D, not_a: Self::Raw<D>, b: Self::Raw<D>)
    -> Self::Raw<D>;
    fn shl<D: crate::SimdDescriptor, const AMOUNT: u32>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn shr<D: crate::SimdDescriptor, const AMOUNT: u32>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
    fn shl_vec<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        counts: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn shr_vec<D: crate::SimdDescriptor>(
        d: D,
        a: Self::Raw<D>,
        counts: Self::Raw<D>,
    ) -> Self::Raw<D>;
    fn reduce_or<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self;
    fn reduce_and<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self;
    fn count_ones<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D>;
}

pub trait SatElement: IntElement {
    fn sat_add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
    fn sat_sub<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D>;
}

pub trait PromoteElement<W: Element>: Element {
    fn promote_lo<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> W::Raw<D>;
    fn promote_hi<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> W::Raw<D>;
}

pub trait DemoteElement<N: Element>: Element {
    fn demote_to<D: crate::SimdDescriptor>(d: D, lo: Self::Raw<D>, hi: Self::Raw<D>) -> N::Raw<D>;
}

pub trait MaskBackend<W: MaskWidth>: Copy {
    type MaskRaw: Copy + Debug + Send + Sync + 'static;
    fn mask_and(self, a: Self::MaskRaw, b: Self::MaskRaw) -> Self::MaskRaw;
    fn mask_or(self, a: Self::MaskRaw, b: Self::MaskRaw) -> Self::MaskRaw;
    fn mask_xor(self, a: Self::MaskRaw, b: Self::MaskRaw) -> Self::MaskRaw;
    fn mask_not(self, a: Self::MaskRaw) -> Self::MaskRaw;
    fn mask_andnot(self, a: Self::MaskRaw, b: Self::MaskRaw) -> Self::MaskRaw;
    fn mask_all(self, a: Self::MaskRaw) -> bool;
    fn mask_any(self, a: Self::MaskRaw) -> bool;
    fn mask_to_bitmask(self, a: Self::MaskRaw) -> u64;
    fn mask_first_true(self, a: Self::MaskRaw) -> usize;
    fn mask_first_false(self, a: Self::MaskRaw) -> usize;
    fn mask_last_true(self, a: Self::MaskRaw) -> usize;
    fn mask_last_false(self, a: Self::MaskRaw) -> usize;
    fn mask_from_bitmask(self, bits: u64) -> Self::MaskRaw;
}

pub trait MaskPack2Backend<W: MaskPack2Width>: MaskBackend<W> {
    fn mask_to_bitmask_2(self, a: Self::MaskRaw, b: Self::MaskRaw) -> u64;
}

pub trait MaskPack4Backend<W: MaskPack4Width>: MaskPack2Backend<W> {
    fn mask_to_bitmask_4(
        self,
        a: Self::MaskRaw,
        b: Self::MaskRaw,
        c: Self::MaskRaw,
        e: Self::MaskRaw,
    ) -> u64;
}

pub trait BytesBackend: Copy {
    type RawBytes: Copy + Debug + Send + Sync + 'static;
    fn load_dup128_bytes(self, mem: &[u8; 16]) -> Self::RawBytes;
    #[inline(always)]
    fn load_2x128_bytes(self, _lo: &[u8; 16], _hi: &[u8; 16]) -> Self::RawBytes {
        unreachable!("<256-bit descriptor")
    }
    fn broadcast_128_bytes(
        self,
        v: <Self::Descriptor128 as BytesBackend>::RawBytes,
    ) -> Self::RawBytes
    where
        Self: crate::SimdDescriptor;
    fn combine_shift_right_bytes(
        self,
        lo: Self::RawBytes,
        hi: Self::RawBytes,
        offset: usize,
    ) -> Self::RawBytes;
    fn slide_up_128_blocks<const BLOCKS: usize>(self, a: Self::RawBytes) -> Self::RawBytes;
    fn shift_bytes_up_in_128<const BYTES: usize>(self, a: Self::RawBytes) -> Self::RawBytes;
    #[inline(always)]
    fn interleave_128_halves(
        self,
        _a: Self::RawBytes,
        _b: Self::RawBytes,
    ) -> (Self::RawBytes, Self::RawBytes) {
        unreachable!("128-bit descriptor")
    }
    #[inline(always)]
    fn interleave_256_halves(
        self,
        _a: Self::RawBytes,
        _b: Self::RawBytes,
    ) -> (Self::RawBytes, Self::RawBytes) {
        unreachable!("<512-bit descriptor")
    }
}

pub trait LaneBackend<T: Copy + Default + Debug + 'static>: BytesBackend {
    type Raw: Copy + Debug + Send + Sync + 'static;
    type Array: AsRef<[T]> + AsMut<[T]> + Copy + Debug + Send + Sync + 'static;
    fn zero(self) -> Self::Raw;
    fn splat(self, v: T) -> Self::Raw;
    fn extract_lane0(self, a: Self::Raw) -> T;
    fn load(self, mem: &[T]) -> Self::Raw;
    fn store(self, a: Self::Raw, dest: &mut [T]);
    fn load_array(self, mem: &Self::Array) -> Self::Raw;
    fn store_array(self, a: Self::Raw, dest: &mut Self::Array);
    fn load_dup128_array(self, mem: &<T as Element>::Block128) -> Self::Raw
    where
        T: Element;
    fn load_dup128(self, mem: &[T]) -> Self::Raw;
    fn zero_array() -> Self::Array;
    fn slice_as_array(slice: &[T]) -> &[Self::Array];
    fn slice_as_array_mut(slice: &mut [T]) -> &mut [Self::Array];
    fn to_raw_bytes(self, a: Self::Raw) -> Self::RawBytes;
    fn from_raw_bytes(self, a: Self::RawBytes) -> Self::Raw;
    fn interleave_lo(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn interleave_hi(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    #[inline(always)]
    fn store_interleaved_2(
        self,
        a: <Self as LaneBackend<T>>::Raw,
        b: <Self as LaneBackend<T>>::Raw,
        dest: &mut [T],
    ) where
        Self: crate::SimdDescriptor,
    {
        generic_ops::store_interleaved_2(self, a, b, dest);
    }
    #[inline(always)]
    fn store_interleaved_3(
        self,
        a: <Self as LaneBackend<T>>::Raw,
        b: <Self as LaneBackend<T>>::Raw,
        c: <Self as LaneBackend<T>>::Raw,
        dest: &mut [T],
    ) where
        Self: crate::SimdDescriptor,
    {
        generic_ops::store_interleaved_3(self, a, b, c, dest);
    }
    #[inline(always)]
    fn store_interleaved_4(
        self,
        a: <Self as LaneBackend<T>>::Raw,
        b: <Self as LaneBackend<T>>::Raw,
        c: <Self as LaneBackend<T>>::Raw,
        e: <Self as LaneBackend<T>>::Raw,
        dest: &mut [T],
    ) where
        Self: crate::SimdDescriptor,
    {
        generic_ops::store_interleaved_4(self, a, b, c, e, dest);
    }
    #[inline(always)]
    fn load_deinterleaved_2(
        self,
        src: &[T],
    ) -> (<Self as LaneBackend<T>>::Raw, <Self as LaneBackend<T>>::Raw)
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::load_deinterleaved_2(self, src)
    }
    #[inline(always)]
    fn load_deinterleaved_3(
        self,
        src: &[T],
    ) -> (
        <Self as LaneBackend<T>>::Raw,
        <Self as LaneBackend<T>>::Raw,
        <Self as LaneBackend<T>>::Raw,
    )
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::load_deinterleaved_3(self, src)
    }
    #[inline(always)]
    fn load_deinterleaved_4(
        self,
        src: &[T],
    ) -> (
        <Self as LaneBackend<T>>::Raw,
        <Self as LaneBackend<T>>::Raw,
        <Self as LaneBackend<T>>::Raw,
        <Self as LaneBackend<T>>::Raw,
    )
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::load_deinterleaved_4(self, src)
    }
}

pub trait CompareBackend<T: ComparableElement>: LaneBackend<T> + MaskBackend<T::Mask> {
    fn eq(self, a: Self::Raw, b: Self::Raw) -> <Self as MaskBackend<T::Mask>>::MaskRaw;
    fn gt(self, a: Self::Raw, b: Self::Raw) -> <Self as MaskBackend<T::Mask>>::MaskRaw;
    fn ge(self, a: Self::Raw, b: Self::Raw) -> <Self as MaskBackend<T::Mask>>::MaskRaw;
    fn eq_zero(self, a: Self::Raw) -> <Self as MaskBackend<T::Mask>>::MaskRaw;
    fn min(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn max(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn mask_select(
        self,
        mask: <Self as MaskBackend<T::Mask>>::MaskRaw,
        if_true: Self::Raw,
        if_false: Self::Raw,
    ) -> Self::Raw;
    fn mask_select_zero(
        self,
        mask: <Self as MaskBackend<T::Mask>>::MaskRaw,
        if_true: Self::Raw,
    ) -> Self::Raw;
    fn mask_zero_select(
        self,
        mask: <Self as MaskBackend<T::Mask>>::MaskRaw,
        if_false: Self::Raw,
    ) -> Self::Raw;
}

pub trait ArithBackend<T: ArithElement>: LaneBackend<T> {
    fn add(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn sub(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn reduce_add(self, a: Self::Raw) -> T;
}

pub trait MulBackend<T: MulElement>: ArithBackend<T> {
    fn mul(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
}

pub trait SignedBackend<T: SignedElement>: CompareBackend<T> + ArithBackend<T> {
    fn neg(self, a: Self::Raw) -> Self::Raw;
    fn abs(self, a: Self::Raw) -> Self::Raw;
    fn lt_zero(self, a: Self::Raw) -> <Self as MaskBackend<T::Mask>>::MaskRaw;
}

pub trait FloatBackend<T: FloatElement>: SignedBackend<T> + MulBackend<T> {
    fn div(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn mul_add(self, a: Self::Raw, mul: Self::Raw, add: Self::Raw) -> Self::Raw;
    fn neg_mul_add(self, a: Self::Raw, mul: Self::Raw, add: Self::Raw) -> Self::Raw;
    fn sqrt(self, a: Self::Raw) -> Self::Raw;
    fn floor(self, a: Self::Raw) -> Self::Raw;
    fn ceil(self, a: Self::Raw) -> Self::Raw;
    fn round(self, a: Self::Raw) -> Self::Raw;
    fn trunc(self, a: Self::Raw) -> Self::Raw;
    fn copysign(self, a: Self::Raw, sign: Self::Raw) -> Self::Raw;
}

pub trait IntBitBackend<T: IntElement>: CompareBackend<T> + MulBackend<T> {
    fn bit_and(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn bit_or(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn bit_xor(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn bit_not(self, a: Self::Raw) -> Self::Raw;
    fn andnot(self, not_a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn shl<const AMOUNT: u32>(self, a: Self::Raw) -> Self::Raw;
    fn shr<const AMOUNT: u32>(self, a: Self::Raw) -> Self::Raw;
    #[inline(always)]
    fn shl_vec(
        self,
        a: <Self as LaneBackend<T>>::Raw,
        counts: <Self as LaneBackend<T>>::Raw,
    ) -> <Self as LaneBackend<T>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::shl_vec_default::<T, Self>(self, a, counts)
    }
    #[inline(always)]
    fn shr_vec(
        self,
        a: <Self as LaneBackend<T>>::Raw,
        counts: <Self as LaneBackend<T>>::Raw,
    ) -> <Self as LaneBackend<T>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::shr_vec_default::<T, Self>(self, a, counts)
    }
    fn reduce_or(self, a: Self::Raw) -> T;
    fn reduce_and(self, a: Self::Raw) -> T;
    #[inline(always)]
    fn count_ones(self, a: <Self as LaneBackend<T>>::Raw) -> <Self as LaneBackend<T>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::int_count_ones_default::<T, Self>(self, a)
    }
}

pub trait SatBackend<T: SatElement>: IntBitBackend<T> {
    fn sat_add(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
    fn sat_sub(self, a: Self::Raw, b: Self::Raw) -> Self::Raw;
}

pub trait F32ExtraBackend: LaneBackend<f32> + LaneBackend<i32> {
    fn f32_as_i32(self, a: <Self as LaneBackend<f32>>::Raw) -> <Self as LaneBackend<i32>>::Raw;
    fn f32_round_store_u8(self, a: <Self as LaneBackend<f32>>::Raw, dest: &mut [u8]);
    fn f32_round_store_u16(self, a: <Self as LaneBackend<f32>>::Raw, dest: &mut [u16]);
    fn f32_load_f16_bits(self, mem: &[u16]) -> <Self as LaneBackend<f32>>::Raw;
    fn f32_store_f16_bits(self, a: <Self as LaneBackend<f32>>::Raw, dest: &mut [u16]);
}

pub trait F64ExtraBackend: LaneBackend<f64> + LaneBackend<f32> + LaneBackend<i64> {
    fn f64_as_i64(self, a: <Self as LaneBackend<f64>>::Raw) -> <Self as LaneBackend<i64>>::Raw;
    fn f64_from_f32_lo(self, a: <Self as LaneBackend<f32>>::Raw)
    -> <Self as LaneBackend<f64>>::Raw;
    fn f64_from_f32_hi(self, a: <Self as LaneBackend<f32>>::Raw)
    -> <Self as LaneBackend<f64>>::Raw;
    fn f64_to_f32(
        self,
        lo: <Self as LaneBackend<f64>>::Raw,
        hi: <Self as LaneBackend<f64>>::Raw,
    ) -> <Self as LaneBackend<f32>>::Raw;
}

pub trait I32ExtraBackend: LaneBackend<i32> + LaneBackend<f32> {
    fn i32_as_f32(self, a: <Self as LaneBackend<i32>>::Raw) -> <Self as LaneBackend<f32>>::Raw;
    fn i32_load_from_i16(self, mem: &[i16]) -> <Self as LaneBackend<i32>>::Raw;
    fn i32_load_from_u16(self, mem: &[u16]) -> <Self as LaneBackend<i32>>::Raw;
    fn i32_store_u16(self, a: <Self as LaneBackend<i32>>::Raw, dest: &mut [u16]);
    fn i32_store_u8(self, a: <Self as LaneBackend<i32>>::Raw, dest: &mut [u8]);
    fn i32_mul_wide_take_high(
        self,
        a: <Self as LaneBackend<i32>>::Raw,
        b: <Self as LaneBackend<i32>>::Raw,
    ) -> <Self as LaneBackend<i32>>::Raw;
}

pub trait I64ExtraBackend: LaneBackend<i64> + LaneBackend<f64> {
    fn i64_as_f64(self, a: <Self as LaneBackend<i64>>::Raw) -> <Self as LaneBackend<f64>>::Raw;
}

pub trait I16ExtraBackend: LaneBackend<i16> + LaneBackend<i32> {
    fn i16_store_u8(self, a: <Self as LaneBackend<i16>>::Raw, dest: &mut [u8]);
    fn i16_mul_wide_take_high(
        self,
        a: <Self as LaneBackend<i16>>::Raw,
        b: <Self as LaneBackend<i16>>::Raw,
    ) -> <Self as LaneBackend<i16>>::Raw;
    fn i16_madd_to_i32(
        self,
        a: <Self as LaneBackend<i16>>::Raw,
        b: <Self as LaneBackend<i16>>::Raw,
    ) -> <Self as LaneBackend<i32>>::Raw;
}

pub trait U8ExtraBackend: LaneBackend<u8> {
    fn u8_swizzle_128_or_zero(
        self,
        a: <Self as LaneBackend<u8>>::Raw,
        indices: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;
    fn u8_swizzle_128_nibbles_lo(
        self,
        a: <Self as LaneBackend<u8>>::Raw,
        indices: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;
    fn u8_swizzle_128_nibbles_hi(
        self,
        a: <Self as LaneBackend<u8>>::Raw,
        indices: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;
    fn u8_swizzle_128_msb0(
        self,
        a: <Self as LaneBackend<u8>>::Raw,
        indices: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;
    fn u8_swizzle_128_lt16_or_msb(
        self,
        a: <Self as LaneBackend<u8>>::Raw,
        indices: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;
    fn u8_concat_even(
        self,
        lo: <Self as LaneBackend<u8>>::Raw,
        hi: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;
    fn u8_load_low64_zero(self, mem: &[u8; 8]) -> <Self as LaneBackend<u8>>::Raw;
    fn u8_two_tables_lookup_128_in_range(
        self,
        a: <Self::Descriptor128 as LaneBackend<u8>>::Raw,
        b: <Self::Descriptor128 as LaneBackend<u8>>::Raw,
        indices: <Self::Descriptor128 as LaneBackend<u8>>::Raw,
    ) -> <Self::Descriptor128 as LaneBackend<u8>>::Raw
    where
        Self: crate::SimdDescriptor;
    #[inline(always)]
    fn u8_partition_store(
        self,
        v: <Self as LaneBackend<u8>>::Raw,
        mask: <Self as MaskBackend<W8>>::MaskRaw,
        left: &mut [u8],
        right: &mut [u8],
    ) -> (usize, usize)
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u8_partition_store_default(
            crate::SimdVec(v, self),
            crate::SimdMask(mask, self),
            left,
            right,
        )
    }
    #[inline(always)]
    fn u8_expand_zero(
        self,
        mask_bits: u64,
        src: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u8_expand_zero_default(self, mask_bits, src)
    }
    #[inline(always)]
    fn u8_expand_merge(
        self,
        base: <Self as LaneBackend<u8>>::Raw,
        mask_bits: u64,
        src: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u8_expand_merge_default(self, base, mask_bits, src)
    }
    #[inline(always)]
    fn u8_load_expand_zero(self, mask_bits: u64, mem: &[u8]) -> <Self as LaneBackend<u8>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        let src = <Self as LaneBackend<u8>>::load(self, mem);
        self.u8_expand_zero(mask_bits, src)
    }
    #[inline(always)]
    fn u8_load_expand_merge(
        self,
        base: <Self as LaneBackend<u8>>::Raw,
        mask_bits: u64,
        mem: &[u8],
    ) -> <Self as LaneBackend<u8>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        let src = <Self as LaneBackend<u8>>::load(self, mem);
        self.u8_expand_merge(base, mask_bits, src)
    }
    #[inline(always)]
    fn u8_compress_zero(
        self,
        mask_bits: u64,
        src: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u8_compress_zero_default(self, mask_bits, src)
    }
    #[inline(always)]
    fn u8_compress_store(
        self,
        v: <Self as LaneBackend<u8>>::Raw,
        mask: <Self as MaskBackend<W8>>::MaskRaw,
        dest: &mut [u8],
    ) -> usize
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u8_compress_store_default(
            crate::SimdVec(v, self),
            crate::SimdMask(mask, self),
            dest,
        )
    }
    #[inline(always)]
    fn u8_sum_to_u64(self, a: <Self as LaneBackend<u8>>::Raw) -> u64
    where
        Self: crate::SimdDescriptor,
    {
        let mut arr = <u8 as Element>::zero_array::<Self>();
        <u8 as Element>::store_array(self, a, &mut arr);
        arr.as_ref().iter().map(|&x| x as u64).sum()
    }
}

pub trait U32ExtraBackend: LaneBackend<u32> + MaskBackend<W32> {
    fn u32_table_lookup_lanes(
        self,
        a: <Self as LaneBackend<u32>>::Raw,
        indices: <Self as LaneBackend<u32>>::Raw,
    ) -> <Self as LaneBackend<u32>>::Raw;
    fn u32_two_tables_lookup_lanes(
        self,
        a: <Self as LaneBackend<u32>>::Raw,
        b: <Self as LaneBackend<u32>>::Raw,
        indices: <Self as LaneBackend<u32>>::Raw,
    ) -> <Self as LaneBackend<u32>>::Raw;
    fn u32_load_from_u8(self, mem: &[u8]) -> <Self as LaneBackend<u32>>::Raw;
    #[inline(always)]
    fn u32_expand_zero(
        self,
        mask: <Self as MaskBackend<W32>>::MaskRaw,
        src: <Self as LaneBackend<u32>>::Raw,
    ) -> <Self as LaneBackend<u32>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u32_expand_zero_default(self, mask, src)
    }
    #[inline(always)]
    fn u32_compress_zero(
        self,
        mask_bits: u64,
        src: <Self as LaneBackend<u32>>::Raw,
    ) -> <Self as LaneBackend<u32>>::Raw
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u32_compress_zero_default(self, mask_bits, src)
    }
}

pub trait DescriptorSealed:
    BytesBackend
    + MaskBackend<W8>
    + MaskBackend<W16>
    + MaskBackend<W32>
    + MaskBackend<W64>
    + MaskPack2Backend<W16>
    + MaskPack2Backend<W32>
    + MaskPack2Backend<W64>
    + MaskPack4Backend<W32>
    + MaskPack4Backend<W64>
    + LaneBackend<f32>
    + LaneBackend<f64>
    + LaneBackend<i8>
    + LaneBackend<u8>
    + LaneBackend<i16>
    + LaneBackend<u16>
    + LaneBackend<i32>
    + LaneBackend<u32>
    + LaneBackend<i64>
    + LaneBackend<u64>
    + CompareBackend<f32>
    + CompareBackend<f64>
    + CompareBackend<i8>
    + CompareBackend<u8>
    + CompareBackend<i16>
    + CompareBackend<u16>
    + CompareBackend<i32>
    + CompareBackend<u32>
    + CompareBackend<i64>
    + CompareBackend<u64>
    + ArithBackend<f32>
    + ArithBackend<f64>
    + ArithBackend<i8>
    + ArithBackend<u8>
    + ArithBackend<i16>
    + ArithBackend<u16>
    + ArithBackend<i32>
    + ArithBackend<u32>
    + ArithBackend<i64>
    + ArithBackend<u64>
    + MulBackend<f32>
    + MulBackend<f64>
    + MulBackend<i8>
    + MulBackend<u8>
    + MulBackend<i16>
    + MulBackend<u16>
    + MulBackend<i32>
    + MulBackend<u32>
    + MulBackend<i64>
    + MulBackend<u64>
    + SignedBackend<f32>
    + SignedBackend<f64>
    + SignedBackend<i8>
    + SignedBackend<i16>
    + SignedBackend<i32>
    + SignedBackend<i64>
    + FloatBackend<f32>
    + FloatBackend<f64>
    + IntBitBackend<i8>
    + IntBitBackend<u8>
    + IntBitBackend<i16>
    + IntBitBackend<u16>
    + IntBitBackend<i32>
    + IntBitBackend<u32>
    + IntBitBackend<i64>
    + IntBitBackend<u64>
    + SatBackend<i8>
    + SatBackend<u8>
    + SatBackend<i16>
    + SatBackend<u16>
    + F32ExtraBackend
    + F64ExtraBackend
    + I32ExtraBackend
    + I64ExtraBackend
    + I16ExtraBackend
    + U8ExtraBackend
    + U32ExtraBackend
    + Sized
    + Copy
    + Debug
    + Send
    + Sync
    + 'static
{
    type RawBf16Table8: Copy + Debug + Send + Sync + 'static;
    type RawU8Table64: Copy + Debug + Send + Sync + 'static;
    type RawU8Table128: Copy + Debug + Send + Sync + 'static;

    fn prepare_table_bf16_8(self, table: &[f32; 8]) -> Self::RawBf16Table8;
    fn table_lookup_bf16_8(
        self,
        table: Self::RawBf16Table8,
        indices: <Self as LaneBackend<i32>>::Raw,
    ) -> <Self as LaneBackend<f32>>::Raw;
    fn prepare_u8_table_64(self, table: &[u8; 64]) -> Self::RawU8Table64;
    fn u8_table_lookup_64_in_range(
        self,
        table: Self::RawU8Table64,
        indices: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;
    fn prepare_u8_table_128(self, table: &[u8; 128]) -> Self::RawU8Table128;
    fn u8_table_lookup_128_in_range(
        self,
        table: Self::RawU8Table128,
        indices: <Self as LaneBackend<u8>>::Raw,
    ) -> <Self as LaneBackend<u8>>::Raw;

    #[inline(always)]
    fn bytes_popcount(self, slice: &[u8]) -> usize {
        generic_ops::popcount_bytes_generic(slice)
    }

    #[inline(always)]
    fn w8_mask_to_bitmask_x4(
        self,
        m0: <Self as MaskBackend<W8>>::MaskRaw,
        m1: <Self as MaskBackend<W8>>::MaskRaw,
        m2: <Self as MaskBackend<W8>>::MaskRaw,
        m3: <Self as MaskBackend<W8>>::MaskRaw,
    ) -> u64
    where
        Self: crate::SimdDescriptor,
    {
        assert_eq!(Self::BYTES, 16, "to_bitmask_x4 requires D::BYTES == 16");
        <Self as MaskBackend<W8>>::mask_to_bitmask(self, m0)
            | (<Self as MaskBackend<W8>>::mask_to_bitmask(self, m1) << 16)
            | (<Self as MaskBackend<W8>>::mask_to_bitmask(self, m2) << 32)
            | (<Self as MaskBackend<W8>>::mask_to_bitmask(self, m3) << 48)
    }

    #[inline(always)]
    fn u32_msb_to_bitmask(self, a: <Self as LaneBackend<u32>>::Raw) -> u64
    where
        Self: crate::SimdDescriptor,
    {
        generic_ops::u32_msb_to_bitmask_default(self, a)
    }
}

macro_rules! impl_mask_width {
    ($($w:ty),*) => {
        $(impl MaskWidth for $w {
            type Raw<D: crate::SimdDescriptor> = <D as MaskBackend<$w>>::MaskRaw;
            #[inline(always)] fn mask_and<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as MaskBackend<$w>>::mask_and(d, a, b) }
            #[inline(always)] fn mask_or<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as MaskBackend<$w>>::mask_or(d, a, b) }
            #[inline(always)] fn mask_xor<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as MaskBackend<$w>>::mask_xor(d, a, b) }
            #[inline(always)] fn mask_not<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as MaskBackend<$w>>::mask_not(d, a) }
            #[inline(always)] fn mask_andnot<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as MaskBackend<$w>>::mask_andnot(d, a, b) }
            #[inline(always)] fn mask_all<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> bool { <D as MaskBackend<$w>>::mask_all(d, a) }
            #[inline(always)] fn mask_any<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> bool { <D as MaskBackend<$w>>::mask_any(d, a) }
            #[inline(always)] fn mask_to_bitmask<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> u64 { <D as MaskBackend<$w>>::mask_to_bitmask(d, a) }
            #[inline(always)] fn mask_first_true<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize { <D as MaskBackend<$w>>::mask_first_true(d, a) }
            #[inline(always)] fn mask_first_false<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize { <D as MaskBackend<$w>>::mask_first_false(d, a) }
            #[inline(always)] fn mask_last_true<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize { <D as MaskBackend<$w>>::mask_last_true(d, a) }
            #[inline(always)] fn mask_last_false<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> usize { <D as MaskBackend<$w>>::mask_last_false(d, a) }
            #[inline(always)] fn mask_from_bitmask<D: crate::SimdDescriptor>(d: D, bits: u64) -> Self::Raw<D> { <D as MaskBackend<$w>>::mask_from_bitmask(d, bits) }
        })*
    };
}
impl_mask_width!(W8, W16, W32, W64);

macro_rules! impl_mask_pack2 {
    ($($w:ty),*) => {
        $(impl MaskPack2Width for $w {
            #[inline(always)] fn mask_to_bitmask_2<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> u64 { <D as MaskPack2Backend<$w>>::mask_to_bitmask_2(d, a, b) }
        })*
    };
}
impl_mask_pack2!(W16, W32, W64);

macro_rules! impl_mask_pack4 {
    ($($w:ty),*) => {
        $(impl MaskPack4Width for $w {
            #[inline(always)] fn mask_to_bitmask_4<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>, c: Self::Raw<D>, e: Self::Raw<D>) -> u64 { <D as MaskPack4Backend<$w>>::mask_to_bitmask_4(d, a, b, c, e) }
        })*
    };
}
impl_mask_pack4!(W32, W64);

macro_rules! impl_elements {
    ($(($t:ty, $z:expr, $n128:literal)),*) => {
        $(impl Element for $t {
            const ZERO: Self = $z;
            type Raw<D: crate::SimdDescriptor> = <D as LaneBackend<$t>>::Raw;
            type Array<D: crate::SimdDescriptor> = <D as LaneBackend<$t>>::Array;
            type Block128 = [$t; $n128];
            #[inline(always)] fn zero<D: crate::SimdDescriptor>(d: D) -> Self::Raw<D> { <D as LaneBackend<$t>>::zero(d) }
            #[inline(always)] fn splat<D: crate::SimdDescriptor>(d: D, v: Self) -> Self::Raw<D> { <D as LaneBackend<$t>>::splat(d, v) }
            #[inline(always)] fn extract_lane0<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self { <D as LaneBackend<$t>>::extract_lane0(d, a) }
            #[inline(always)] fn load<D: crate::SimdDescriptor>(d: D, mem: &[Self]) -> Self::Raw<D> { <D as LaneBackend<$t>>::load(d, mem) }
            #[inline(always)] fn store<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, dest: &mut [Self]) { <D as LaneBackend<$t>>::store(d, a, dest); }
            #[inline(always)] fn load_array<D: crate::SimdDescriptor>(d: D, mem: &Self::Array<D>) -> Self::Raw<D> { <D as LaneBackend<$t>>::load_array(d, mem) }
            #[inline(always)] fn store_array<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, dest: &mut Self::Array<D>) { <D as LaneBackend<$t>>::store_array(d, a, dest); }
            #[inline(always)] fn load_dup128_array<D: crate::SimdDescriptor>(d: D, mem: &Self::Block128) -> Self::Raw<D> { <D as LaneBackend<$t>>::load_dup128_array(d, mem) }
            #[inline(always)] fn load_dup128<D: crate::SimdDescriptor>(d: D, mem: &[Self]) -> Self::Raw<D> { <D as LaneBackend<$t>>::load_dup128(d, mem) }
            #[inline(always)] fn zero_array<D: crate::SimdDescriptor>() -> Self::Array<D> { <D as LaneBackend<$t>>::zero_array() }
            #[inline(always)] fn slice_as_array<D: crate::SimdDescriptor>(s: &[Self]) -> &[Self::Array<D>] { <D as LaneBackend<$t>>::slice_as_array(s) }
            #[inline(always)] fn slice_as_array_mut<D: crate::SimdDescriptor>(s: &mut [Self]) -> &mut [Self::Array<D>] { <D as LaneBackend<$t>>::slice_as_array_mut(s) }
            #[inline(always)] fn to_raw_bytes<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> D::RawBytes { <D as LaneBackend<$t>>::to_raw_bytes(d, a) }
            #[inline(always)] fn from_raw_bytes<D: crate::SimdDescriptor>(d: D, a: D::RawBytes) -> Self::Raw<D> { <D as LaneBackend<$t>>::from_raw_bytes(d, a) }
            #[inline(always)] fn interleave_lo<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as LaneBackend<$t>>::interleave_lo(d, a, b) }
            #[inline(always)] fn interleave_hi<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as LaneBackend<$t>>::interleave_hi(d, a, b) }
            #[inline(always)] fn store_interleaved_2<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>, dest: &mut [Self]) { <D as LaneBackend<$t>>::store_interleaved_2(d, a, b, dest); }
            #[inline(always)] fn store_interleaved_3<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>, c: Self::Raw<D>, dest: &mut [Self]) { <D as LaneBackend<$t>>::store_interleaved_3(d, a, b, c, dest); }
            #[inline(always)] fn store_interleaved_4<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>, c: Self::Raw<D>, e: Self::Raw<D>, dest: &mut [Self]) { <D as LaneBackend<$t>>::store_interleaved_4(d, a, b, c, e, dest); }
            #[inline(always)] fn load_deinterleaved_2<D: crate::SimdDescriptor>(d: D, src: &[Self]) -> (Self::Raw<D>, Self::Raw<D>) { <D as LaneBackend<$t>>::load_deinterleaved_2(d, src) }
            #[inline(always)] fn load_deinterleaved_3<D: crate::SimdDescriptor>(d: D, src: &[Self]) -> (Self::Raw<D>, Self::Raw<D>, Self::Raw<D>) { <D as LaneBackend<$t>>::load_deinterleaved_3(d, src) }
            #[inline(always)] fn load_deinterleaved_4<D: crate::SimdDescriptor>(d: D, src: &[Self]) -> (Self::Raw<D>, Self::Raw<D>, Self::Raw<D>, Self::Raw<D>) { <D as LaneBackend<$t>>::load_deinterleaved_4(d, src) }
        })*
    };
}
impl_elements!(
    (f32, 0.0, 4),
    (f64, 0.0, 2),
    (i8, 0, 16),
    (u8, 0, 16),
    (i16, 0, 8),
    (u16, 0, 8),
    (i32, 0, 4),
    (u32, 0, 4),
    (i64, 0, 2),
    (u64, 0, 2)
);

macro_rules! impl_comparable {
    ($(($t:ty, $w:ty)),*) => {
        $(impl ComparableElement for $t {
            type Mask = $w;
            #[inline(always)] fn eq<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> <Self::Mask as MaskWidth>::Raw<D> { <D as CompareBackend<Self>>::eq(d, a, b) }
            #[inline(always)] fn gt<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> <Self::Mask as MaskWidth>::Raw<D> { <D as CompareBackend<Self>>::gt(d, a, b) }
            #[inline(always)] fn ge<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> <Self::Mask as MaskWidth>::Raw<D> { <D as CompareBackend<Self>>::ge(d, a, b) }
            #[inline(always)] fn eq_zero<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> <Self::Mask as MaskWidth>::Raw<D> { <D as CompareBackend<Self>>::eq_zero(d, a) }
            #[inline(always)] fn min<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as CompareBackend<Self>>::min(d, a, b) }
            #[inline(always)] fn max<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as CompareBackend<Self>>::max(d, a, b) }
            #[inline(always)] fn mask_select<D: crate::SimdDescriptor>(d: D, m: <Self::Mask as MaskWidth>::Raw<D>, t: Self::Raw<D>, f: Self::Raw<D>) -> Self::Raw<D> { <D as CompareBackend<Self>>::mask_select(d, m, t, f) }
            #[inline(always)] fn mask_select_zero<D: crate::SimdDescriptor>(d: D, m: <Self::Mask as MaskWidth>::Raw<D>, t: Self::Raw<D>) -> Self::Raw<D> { <D as CompareBackend<Self>>::mask_select_zero(d, m, t) }
            #[inline(always)] fn mask_zero_select<D: crate::SimdDescriptor>(d: D, m: <Self::Mask as MaskWidth>::Raw<D>, f: Self::Raw<D>) -> Self::Raw<D> { <D as CompareBackend<Self>>::mask_zero_select(d, m, f) }
        })*
    };
}
impl_comparable!(
    (f32, W32),
    (f64, W64),
    (i8, W8),
    (u8, W8),
    (i16, W16),
    (u16, W16),
    (i32, W32),
    (u32, W32),
    (i64, W64),
    (u64, W64)
);

macro_rules! impl_arith {
    ($($t:ty),*) => {
        $(impl ArithElement for $t {
            #[inline(always)] fn add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as ArithBackend<Self>>::add(d, a, b) }
            #[inline(always)] fn sub<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as ArithBackend<Self>>::sub(d, a, b) }
            #[inline(always)] fn reduce_add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self { <D as ArithBackend<Self>>::reduce_add(d, a) }
        })*
    };
}
impl_arith!(f32, f64, i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! impl_mul {
    ($($t:ty),*) => {
        $(impl MulElement for $t {
            #[inline(always)] fn mul<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as MulBackend<Self>>::mul(d, a, b) }
        })*
    };
}
impl_mul!(f32, f64, i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! impl_signed {
    ($($t:ty),*) => {
        $(impl SignedElement for $t {
            #[inline(always)] fn neg<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as SignedBackend<Self>>::neg(d, a) }
            #[inline(always)] fn abs<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as SignedBackend<Self>>::abs(d, a) }
            #[inline(always)] fn lt_zero<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> <Self::Mask as MaskWidth>::Raw<D> { <D as SignedBackend<Self>>::lt_zero(d, a) }
        })*
    };
}
impl_signed!(f32, f64, i8, i16, i32, i64);

macro_rules! impl_float {
    ($($t:ty),*) => {
        $(impl FloatElement for $t {
            #[inline(always)] fn div<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::div(d, a, b) }
            #[inline(always)] fn mul_add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, m: Self::Raw<D>, ad: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::mul_add(d, a, m, ad) }
            #[inline(always)] fn neg_mul_add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, m: Self::Raw<D>, ad: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::neg_mul_add(d, a, m, ad) }
            #[inline(always)] fn sqrt<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::sqrt(d, a) }
            #[inline(always)] fn floor<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::floor(d, a) }
            #[inline(always)] fn ceil<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::ceil(d, a) }
            #[inline(always)] fn round<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::round(d, a) }
            #[inline(always)] fn trunc<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::trunc(d, a) }
            #[inline(always)] fn copysign<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, s: Self::Raw<D>) -> Self::Raw<D> { <D as FloatBackend<Self>>::copysign(d, a, s) }
        })*
    };
}
impl_float!(f32, f64);

macro_rules! impl_int {
    ($(($t:ty, $s:expr)),*) => {
        $(impl IntElement for $t {
            const BITS: u32 = <$t>::BITS;
            const IS_SIGNED: bool = $s;
            const ONE: Self = 1;
            #[inline(always)] fn from_u8(v: u8) -> Self { v as $t }
            #[inline(always)] fn bit_and<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::bit_and(d, a, b) }
            #[inline(always)] fn bit_or<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::bit_or(d, a, b) }
            #[inline(always)] fn bit_xor<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::bit_xor(d, a, b) }
            #[inline(always)] fn bit_not<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::bit_not(d, a) }
            #[inline(always)] fn andnot<D: crate::SimdDescriptor>(d: D, na: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::andnot(d, na, b) }
            #[inline(always)] fn shl<D: crate::SimdDescriptor, const N: u32>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::shl::<N>(d, a) }
            #[inline(always)] fn shr<D: crate::SimdDescriptor, const N: u32>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::shr::<N>(d, a) }
            #[inline(always)] fn shl_vec<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, c: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::shl_vec(d, a, c) }
            #[inline(always)] fn shr_vec<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, c: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::shr_vec(d, a, c) }
            #[inline(always)] fn reduce_or<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self { <D as IntBitBackend<Self>>::reduce_or(d, a) }
            #[inline(always)] fn reduce_and<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self { <D as IntBitBackend<Self>>::reduce_and(d, a) }
            #[inline(always)] fn count_ones<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> Self::Raw<D> { <D as IntBitBackend<Self>>::count_ones(d, a) }
        })*
    };
}
impl_int!(
    (i8, true),
    (u8, false),
    (i16, true),
    (u16, false),
    (i32, true),
    (u32, false),
    (i64, true),
    (u64, false)
);

macro_rules! impl_sat {
    ($($t:ty),*) => {
        $(impl SatElement for $t {
            #[inline(always)] fn sat_add<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as SatBackend<Self>>::sat_add(d, a, b) }
            #[inline(always)] fn sat_sub<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>, b: Self::Raw<D>) -> Self::Raw<D> { <D as SatBackend<Self>>::sat_sub(d, a, b) }
        })*
    };
}
impl_sat!(i8, u8, i16, u16);

impl PromoteElement<f64> for f32 {
    #[inline(always)]
    fn promote_lo<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> <f64 as Element>::Raw<D> {
        d.f64_from_f32_lo(a)
    }
    #[inline(always)]
    fn promote_hi<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> <f64 as Element>::Raw<D> {
        d.f64_from_f32_hi(a)
    }
}

impl DemoteElement<f32> for f64 {
    #[inline(always)]
    fn demote_to<D: crate::SimdDescriptor>(
        d: D,
        lo: Self::Raw<D>,
        hi: Self::Raw<D>,
    ) -> <f32 as Element>::Raw<D> {
        d.f64_to_f32(lo, hi)
    }
}

macro_rules! impl_int_promote {
    ($(($s:ty, $w:ty)),*) => {
        $(impl PromoteElement<$w> for $s {
            #[inline(always)]
            fn promote_lo<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> <$w as Element>::Raw<D> {
                generic_ops::promote_int_lo::<Self, $w, D>(d, a, |x| x as $w)
            }
            #[inline(always)]
            fn promote_hi<D: crate::SimdDescriptor>(d: D, a: Self::Raw<D>) -> <$w as Element>::Raw<D> {
                generic_ops::promote_int_hi::<Self, $w, D>(d, a, |x| x as $w)
            }
        })*
    };
}
impl_int_promote!(
    (i8, i16),
    (u8, u16),
    (u8, i16),
    (i16, i32),
    (u16, u32),
    (u16, i32),
    (i32, i64),
    (u32, u64),
    (u32, i64)
);

macro_rules! impl_int_demote {
    ($(($w:ty, $n:ty, $lo:expr, $hi:expr)),*) => {
        $(impl DemoteElement<$n> for $w {
            #[inline(always)]
            fn demote_to<D: crate::SimdDescriptor>(d: D, lo: Self::Raw<D>, hi: Self::Raw<D>) -> <$n as Element>::Raw<D> {
                <$n as Element>::from_raw_bytes(
                    d,
                    generic_ops::demote_int::<Self, $n, D>(d, lo, hi, $lo, $hi, |x| x.clamp($lo, $hi) as $n),
                )
            }
        })*
    };
}
impl_int_demote!(
    (i16, i8, i8::MIN as i16, i8::MAX as i16),
    (i16, u8, 0, u8::MAX as i16),
    (u16, u8, 0, u8::MAX as u16),
    (i32, i16, i16::MIN as i32, i16::MAX as i32),
    (i32, u16, 0, u16::MAX as i32),
    (u32, u16, 0, u16::MAX as u32),
    (i64, i32, i32::MIN as i64, i32::MAX as i64),
    (u64, u32, 0, u32::MAX as u64)
);

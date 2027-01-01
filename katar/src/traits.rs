macro_rules! define_io_ops {
    ($ty:ident, $lanes:ident, $mask:ident) => {
        paste::paste! {
            /// Loads the first `LANES` elements of `src`.
            ///
            /// # Panics
            ///
            /// Panics if `src.len()` is shorter than the lane count.
            #[inline(always)]
            fn [<load_ $ty>](self, src: &[$ty]) -> Self::$ty {
                assert!(src.len() >= Self::$lanes);
                unsafe { self.[<load_unchecked_ $ty>](src) }
            }

            /// Loads the first `LANES` elements of `src`, setting lanes whose
            /// mask bit is unset to zero.
            ///
            /// # Panics
            ///
            /// Panics if `src.len()` is shorter than the lane count.
            #[inline(always)]
            fn [<load_masked_ $ty>](self, src: &[$ty], mask: Self::$mask) -> Self::$ty {
                assert!(src.len() >= Self::$lanes);
                unsafe { self.[<load_masked_unchecked_ $ty>](src, mask) }
            }

            /// Stores the vector into the first `LANES` elements of `dst`.
            ///
            /// # Panics
            ///
            /// Panics if `dst.len()` is shorter than the lane count.
            #[inline(always)]
            fn [<store_ $ty>](self, dst: &mut [$ty], value: Self::$ty) {
                assert!(dst.len() >= Self::$lanes);
                unsafe { self.[<store_unchecked_ $ty>](dst, value) }
            }

            /// Stores the vector into the first `LANES` elements of `dst`,
            /// leaving lanes whose mask bit is unset unchanged.
            ///
            /// # Panics
            ///
            /// Panics if `dst.len()` is shorter than the lane count.
            #[inline(always)]
            fn [<store_masked_ $ty>](self, dst: &mut [$ty], value: Self::$ty, mask: Self::$mask) {
                assert!(dst.len() >= Self::$lanes);
                unsafe { self.[<store_masked_unchecked_ $ty>](dst, value, mask) }
            }

            /// Returns a vector with every lane set to `value`.
            fn [<splat_ $ty>](self, value: $ty) -> Self::$ty;

            /// Loads the first `LANES` elements of `src`.
            ///
            /// # Safety
            ///
            /// UB if `src.len()` is shorter than the lane count.
            #[inline(always)]
            unsafe fn [<load_unchecked_ $ty>](self, src: &[$ty]) -> Self::$ty {
                unsafe { self.[<load_unchecked_raw_ptr_ $ty>](src.as_ptr()) }
            }

            /// Loads the first `LANES` elements of `src`, setting lanes whose
            /// mask bit is unset to zero.
            ///
            /// # Safety
            ///
            /// UB if `src.len()` is shorter than the lane count.
            #[inline(always)]
            unsafe fn [<load_masked_unchecked_ $ty>](self, src: &[$ty], mask: Self::$mask) -> Self::$ty {
                unsafe { self.[<load_masked_unchecked_raw_ptr_ $ty>](src.as_ptr(), mask) }
            }

            /// Stores the vector into the first `LANES` elements of `dst`.
            ///
            /// # Safety
            ///
            /// UB if `dst.len()` is shorter than the lane count.
            #[inline(always)]
            unsafe fn [<store_unchecked_ $ty>](self, dst: &mut [$ty], value: Self::$ty) {
                unsafe { self.[<store_unchecked_raw_ptr_ $ty>](dst.as_mut_ptr(), value) }
            }

            /// Stores the vector into the first `LANES` elements of `dst`,
            /// leaving lanes whose mask bit is unset unchanged.
            ///
            /// # Safety
            ///
            /// UB if `dst.len()` is shorter than the lane count.
            #[inline(always)]
            unsafe fn [<store_masked_unchecked_ $ty>](self, dst: &mut [$ty], value: Self::$ty, mask: Self::$mask) {
                unsafe { self.[<store_masked_unchecked_raw_ptr_ $ty>](dst.as_mut_ptr(), value, mask) }
            }

            /// Loads the first `LANES` elements from `src`.
            ///
            /// # Safety
            ///
            /// UB if `src` is not valid for reads of `LANES` elements.
            unsafe fn [<load_unchecked_raw_ptr_ $ty>](self, src: *const $ty) -> Self::$ty;

            /// Loads from `src`, setting lanes whose mask bit is unset to zero.
            /// Inactive lanes are not read.
            ///
            /// # Safety
            ///
            /// UB if any active lane of `src` is not valid for reads, or if
            /// `src` is not properly aligned for the element type.
            unsafe fn [<load_masked_unchecked_raw_ptr_ $ty>](self, src: *const $ty, mask: Self::$mask) -> Self::$ty;

            /// Stores the vector into the first `LANES` elements at `dst`.
            ///
            /// # Safety
            ///
            /// UB if `dst` is not valid for writes of `LANES` elements.
            unsafe fn [<store_unchecked_raw_ptr_ $ty>](self, dst: *mut $ty, value: Self::$ty);

            /// Stores `value` into `dst` for active lanes only, leaving
            /// inactive lanes untouched without reading them.
            ///
            /// # Safety
            ///
            /// UB if any active lane of `dst` is not valid for writes, or if
            /// `dst` is not properly aligned for the element type.
            unsafe fn [<store_masked_unchecked_raw_ptr_ $ty>](self, dst: *mut $ty, value: Self::$ty, mask: Self::$mask);
        }
    };
}

macro_rules! define_simd_unary_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                /// Element-wise unary operation.
                fn [<$name _ $ty>](self, a: Self::$ty) -> Self::$ty;
            }
        )*
    };
}

macro_rules! define_simd_binary_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                /// Element-wise binary operation.
                fn [<$name _ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty;
            }
        )*
    };
}

macro_rules! define_simd_ternary_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                /// Element-wise ternary operation.
                fn [<$name _ $ty>](self, a: Self::$ty, b: Self::$ty, c: Self::$ty) -> Self::$ty;
            }
        )*
    };
}

macro_rules! define_simd_reduce_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                /// Horizontal reduction over all lanes.
                fn [<reduce_ $name _ $ty>](self, a: Self::$ty) -> $ty;
            }
        )*
    };
}

macro_rules! define_simd_compare_ops {
    ($ty:ident, $mask:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                /// Element-wise comparison producing a lane mask.
                fn [<$name _ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$mask;
            }
        )*
    };
}

macro_rules! define_simd_shift_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                /// Shifts every lane by `n` bits (left for `shl`, right for `shr`).
                fn [<$name _ $ty>](self, a: Self::$ty, n: u32) -> Self::$ty;
            }
        )*
    };
}

macro_rules! define_simd_permute_ops {
    ($ty:ident, $ity:ident) => {
        paste::paste! {
            /// Permutes the lanes of `a` according to per-lane indices in `idx`.
            fn [<permute_ $ty>](self, a: Self::$ty, idx: Self::$ity) -> Self::$ty;

            /// Interleaves `a` and `b` according to per-lane indices in `idx`.
            fn [<shuffle_ $ty>](self, a: Self::$ty, b: Self::$ty, idx: Self::$ity) -> Self::$ty;
        }
    };
}

macro_rules! define_simd_lane_ops {
    ($ty:ident) => {
        paste::paste! {
            /// Extracts lane `LANE` as a scalar.
            ///
            /// # Panics
            ///
            /// Panics if LANE >= Self::[<$ty _lanes>].
            fn [<extract_ $ty>]<const LANE: usize>(self, v: Self::$ty) -> $ty;

            /// Returns a copy of `v` with lane `LANE` set to `x`.
            ///
            /// # Panics
            ///
            /// Panics if LANE >= Self::[<$ty _lanes>].
            fn [<insert_ $ty>]<const LANE: usize>(self, v: Self::$ty, x: $ty) -> Self::$ty;
        }
    };
}

macro_rules! define_bitman_ops {
    ($ty:ident) => {
        paste::paste! {
            fn [<count_ones_ $ty>](self, a: Self::$ty) -> Self::$ty;
            fn [<leading_zeros_ $ty>](self, a: Self::$ty) -> Self::$ty;
            fn [<trailing_zeros_ $ty>](self, a: Self::$ty) -> Self::$ty;
        }
    };
}

/// Mask trait.
pub trait MaskSimd: Copy + Sync + Send + 'static {
    /// Returns a mask with every lanes set to 'value'
    fn splat(value: bool) -> Self;
    /// Returns a mask after NOT operation.
    fn not(self) -> Self;
    /// Returns a mask after OR operation with 'other'.
    fn or(self, other: Self) -> Self;
    /// Returns a mask after AND operation with 'other'.
    fn and(self, other: Self) -> Self;
    /// Returns a mask after XOR operation with 'other'.
    fn xor(self, other: Self) -> Self;
    /// Returns 'true' if all lanes are 'false'
    fn none(self) -> bool;
    /// Returns 'true' if least one value is 'true'
    fn any(self) -> bool;
    /// Returns 'true' if all lanes are 'true'
    fn all(self) -> bool;
    /// Returns the mask as a bitset: bit `i` is set if lane `i` is true.
    fn to_bits(self) -> u64;
    /// Creates a mask from a bitset: bit `i` sets lane `i`.
    ///
    /// Bits beyond the mask's lane count are ignored.
    fn from_bits(bits: u64) -> Self;
    /// Alias for [`MaskSimd::from_bits`].
    fn from_mask(bits: u64) -> Self {
        Self::from_bits(bits)
    }
}

/// Simd trait.
pub trait Simd: FloatSimd + IntegerSimd {}

/// Float operations trait.
pub trait FloatSimd: Copy + Sync + Send + 'static {
    type f32: Copy + Sync + Send + 'static;
    type f64: Copy + Sync + Send + 'static;

    type mf32: MaskSimd;
    type mf64: MaskSimd;

    const f32_lanes: usize;
    const f64_lanes: usize;

    define_io_ops!(f32, f32_lanes, mf32);
    define_io_ops!(f64, f64_lanes, mf64);

    define_simd_unary_ops!(f32, abs, neg, sqrt, bitnot);
    define_simd_unary_ops!(f64, abs, neg, sqrt, bitnot);

    define_simd_binary_ops!(f32, add, sub, mul, div, min, max, bitand, bitor, bitxor, bitandnot);
    define_simd_binary_ops!(f64, add, sub, mul, div, min, max, bitand, bitor, bitxor, bitandnot);

    define_simd_ternary_ops!(f32, mul_add, mul_sub, nmul_add, nmul_sub);
    define_simd_ternary_ops!(f64, mul_add, mul_sub, nmul_add, nmul_sub);

    define_simd_reduce_ops!(f32, sum, max, min);
    define_simd_reduce_ops!(f64, sum, max, min);

    define_simd_compare_ops!(f32, mf32, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(f64, mf64, eq, ne, lt, le, gt, ge);

    define_simd_lane_ops!(f32);
    define_simd_lane_ops!(f64);

    /// Per lane: `mask ? a : b`.
    fn select_f32(self, mask: Self::mf32, a: Self::f32, b: Self::f32) -> Self::f32;
    /// Per lane: `mask ? a : b`.
    fn select_f64(self, mask: Self::mf64, a: Self::f64, b: Self::f64) -> Self::f64;
}

/// Integer operations trait.
pub trait IntegerSimd: Copy + Sync + Send + 'static {
    type u8: Copy + Sync + Send + 'static;
    type u16: Copy + Sync + Send + 'static;
    type u32: Copy + Sync + Send + 'static;
    type u64: Copy + Sync + Send + 'static;

    type i8: Copy + Sync + Send + 'static;
    type i16: Copy + Sync + Send + 'static;
    type i32: Copy + Sync + Send + 'static;
    type i64: Copy + Sync + Send + 'static;

    type m8: MaskSimd;
    type m16: MaskSimd;
    type m32: MaskSimd;
    type m64: MaskSimd;

    const i8_lanes: usize;
    const i16_lanes: usize;
    const i32_lanes: usize;
    const i64_lanes: usize;

    define_io_ops!(u8, i8_lanes, m8);
    define_io_ops!(i8, i8_lanes, m8);
    define_io_ops!(u16, i16_lanes, m16);
    define_io_ops!(i16, i16_lanes, m16);
    define_io_ops!(u32, i32_lanes, m32);
    define_io_ops!(i32, i32_lanes, m32);
    define_io_ops!(u64, i64_lanes, m64);
    define_io_ops!(i64, i64_lanes, m64);

    define_bitman_ops!(u8);
    define_bitman_ops!(i8);
    define_bitman_ops!(u16);
    define_bitman_ops!(i16);
    define_bitman_ops!(u32);
    define_bitman_ops!(i32);
    define_bitman_ops!(u64);
    define_bitman_ops!(i64);

    define_simd_unary_ops!(u8, bitnot);
    define_simd_unary_ops!(u16, bitnot);
    define_simd_unary_ops!(u32, bitnot);
    define_simd_unary_ops!(u64, bitnot);

    define_simd_unary_ops!(i8, bitnot, abs, neg);
    define_simd_unary_ops!(i16, bitnot, abs, neg);
    define_simd_unary_ops!(i32, bitnot, abs, neg);
    define_simd_unary_ops!(i64, bitnot, abs, neg);

    #[rustfmt::skip]    define_simd_binary_ops!(u8, add, sub ,mul, min, max, bitand, bitor, bitxor, bitandnot, avg_round, saturating_add, saturating_sub, shlv, shrv);
    #[rustfmt::skip]    define_simd_binary_ops!(i8, add, sub, mul, min, max, bitand, bitor, bitxor, bitandnot, avg_round, saturating_add, saturating_sub, shlv, shrv);
    #[rustfmt::skip]    define_simd_binary_ops!(u16, add, sub, mul, min, max, bitand, bitor, bitxor, bitandnot, saturating_add, avg_round, saturating_sub, shlv, shrv);
    #[rustfmt::skip]    define_simd_binary_ops!(i16, add, sub, mul, min, max, bitand, bitor, bitxor, bitandnot, saturating_add, avg_round, saturating_sub, shlv, shrv);
    #[rustfmt::skip]    define_simd_binary_ops!(u32, add, sub, mul, min, max, bitand, bitor, bitxor, bitandnot, saturating_add, avg_round, saturating_sub, shlv, shrv);
    #[rustfmt::skip]    define_simd_binary_ops!(i32, add, sub, mul, min, max, bitand, bitor, bitxor, bitandnot, saturating_add, avg_round, saturating_sub, shlv, shrv);
    #[rustfmt::skip]    define_simd_binary_ops!(u64, add, sub, mul, min, max, bitand, bitor, bitxor, bitandnot, saturating_add, avg_round, saturating_sub, shlv, shrv);
    #[rustfmt::skip]    define_simd_binary_ops!(i64, add, sub, mul, min, max, bitand, bitor, bitxor, bitandnot, saturating_add, avg_round, saturating_sub, shlv, shrv);

    define_simd_compare_ops!(u8, m8, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(i8, m8, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(u16, m16, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(i16, m16, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(u32, m32, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(i32, m32, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(u64, m64, eq, ne, lt, le, gt, ge);
    define_simd_compare_ops!(i64, m64, eq, ne, lt, le, gt, ge);

    define_simd_reduce_ops!(u8, sum, max, min);
    define_simd_reduce_ops!(i8, sum, max, min);
    define_simd_reduce_ops!(u16, sum, max, min);
    define_simd_reduce_ops!(i16, sum, max, min);
    define_simd_reduce_ops!(u32, sum, max, min);
    define_simd_reduce_ops!(i32, sum, max, min);
    define_simd_reduce_ops!(u64, sum, max, min);
    define_simd_reduce_ops!(i64, sum, max, min);

    define_simd_shift_ops!(u8, shl, shr);
    define_simd_shift_ops!(i8, shl, shr);
    define_simd_shift_ops!(u16, shl, shr);
    define_simd_shift_ops!(i16, shl, shr);
    define_simd_shift_ops!(u32, shl, shr);
    define_simd_shift_ops!(i32, shl, shr);
    define_simd_shift_ops!(u64, shl, shr);
    define_simd_shift_ops!(i64, shl, shr);

    define_simd_lane_ops!(u8);
    define_simd_lane_ops!(i8);
    define_simd_lane_ops!(u16);
    define_simd_lane_ops!(i16);
    define_simd_lane_ops!(u32);
    define_simd_lane_ops!(i32);
    define_simd_lane_ops!(u64);
    define_simd_lane_ops!(i64);

    define_simd_permute_ops!(u8, u8);
    define_simd_permute_ops!(i8, u8);
    define_simd_permute_ops!(u16, u16);
    define_simd_permute_ops!(i16, u16);
    define_simd_permute_ops!(u32, u32);
    define_simd_permute_ops!(i32, u32);
    define_simd_permute_ops!(u64, u64);
    define_simd_permute_ops!(i64, u64);

    /// Per lane: `mask ? a : b`.
    fn select_u8(self, mask: Self::m8, a: Self::u8, b: Self::u8) -> Self::u8;
    /// Per lane: `mask ? a : b`.
    fn select_i8(self, mask: Self::m8, a: Self::i8, b: Self::i8) -> Self::i8;
    /// Per lane: `mask ? a : b`.
    fn select_u16(self, mask: Self::m16, a: Self::u16, b: Self::u16) -> Self::u16;
    /// Per lane: `mask ? a : b`.
    fn select_i16(self, mask: Self::m16, a: Self::i16, b: Self::i16) -> Self::i16;
    /// Per lane: `mask ? a : b`.
    fn select_u32(self, mask: Self::m32, a: Self::u32, b: Self::u32) -> Self::u32;
    /// Per lane: `mask ? a : b`.
    fn select_i32(self, mask: Self::m32, a: Self::i32, b: Self::i32) -> Self::i32;
    /// Per lane: `mask ? a : b`.
    fn select_u64(self, mask: Self::m64, a: Self::u64, b: Self::u64) -> Self::u64;
    /// Per lane: `mask ? a : b`.
    fn select_i64(self, mask: Self::m64, a: Self::i64, b: Self::i64) -> Self::i64;

    /// Widens the low half of the lanes from `u8` to `u16`.
    fn widen_low_u8_to_u16(self, x: Self::u8) -> Self::u16;
    /// Widens the high half of the lanes from `u8` to `u16`.
    fn widen_high_u8_to_u16(self, x: Self::u8) -> Self::u16;
    /// Widens the low half of the lanes from `i8` to `i16`.
    fn widen_low_i8_to_i16(self, x: Self::i8) -> Self::i16;
    /// Widens the high half of the lanes from `i8` to `i16`.
    fn widen_high_i8_to_i16(self, x: Self::i8) -> Self::i16;

    /// Widens the low half of the lanes from `u16` to `u32`.
    fn widen_low_u16_to_u32(self, x: Self::u16) -> Self::u32;
    /// Widens the high half of the lanes from `u16` to `u32`.
    fn widen_high_u16_to_u32(self, x: Self::u16) -> Self::u32;
    /// Widens the low half of the lanes from `i16` to `i32`.
    fn widen_low_i16_to_i32(self, x: Self::i16) -> Self::i32;
    /// Widens the high half of the lanes from `i16` to `i32`.
    fn widen_high_i16_to_i32(self, x: Self::i16) -> Self::i32;

    /// Widens the low half of the lanes from `u32` to `u64`.
    fn widen_low_u32_to_u64(self, x: Self::u32) -> Self::u64;
    /// Widens the high half of the lanes from `u32` to `u64`.
    fn widen_high_u32_to_u64(self, x: Self::u32) -> Self::u64;
    /// Widens the low half of the lanes from `i32` to `i64`.
    fn widen_low_i32_to_i64(self, x: Self::i32) -> Self::i64;
    /// Widens the high half of the lanes from `i32` to `i64`.
    fn widen_high_i32_to_i64(self, x: Self::i32) -> Self::i64;

    /// Narrows two `u16` vectors to one `u8` vector with saturation; `lo` lanes come first.
    fn narrow_saturating_u16_to_u8(self, lo: Self::u16, hi: Self::u16) -> Self::u8;
    /// Narrows two `i16` vectors to one `i8` vector with saturation; `lo` lanes come first.
    fn narrow_saturating_i16_to_i8(self, lo: Self::i16, hi: Self::i16) -> Self::i8;
    /// Narrows two `u32` vectors to one `u16` vector with saturation; `lo` lanes come first.
    fn narrow_saturating_u32_to_u16(self, lo: Self::u32, hi: Self::u32) -> Self::u16;
    /// Narrows two `i32` vectors to one `i16` vector with saturation; `lo` lanes come first.
    fn narrow_saturating_i32_to_i16(self, lo: Self::i32, hi: Self::i32) -> Self::i16;
    /// Narrows two `u64` vectors to one `u32` vector with saturation; `lo` lanes come first.
    fn narrow_saturating_u64_to_u32(self, lo: Self::u64, hi: Self::u64) -> Self::u32;
    /// Narrows two `i64` vectors to one `i32` vector with saturation; `lo` lanes come first.
    fn narrow_saturating_i64_to_i32(self, lo: Self::i64, hi: Self::i64) -> Self::i32;
}

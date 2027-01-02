use crate::traits::{FloatSimd, IntegerSimd, MaskSimd, Simd};
use core::ops::{Add, Div, Mul, Neg, Sub};

macro_rules! define_io_ops {
    ($ty:ident, $lanes:expr, $mask:ident) => {
        paste::paste! {
            #[inline(always)] fn [<splat_ $ty>](self, value: $ty) -> Self::$ty { [value; $lanes] }
            #[inline(always)] unsafe fn [<load_unchecked_raw_ptr_ $ty>](self, src: *const $ty) -> Self::$ty { core::array::from_fn(|i| unsafe { *src.add(i) }) }
            #[inline(always)] unsafe fn [<store_unchecked_raw_ptr_ $ty>](self, dst: *mut $ty, value: Self::$ty) { for i in 0..$lanes { unsafe { *dst.add(i) = value[i] }} }

            #[inline(always)]
            fn [<load_masked_ $ty>](self, src: &[$ty], mask: Self::$mask) -> Self::$ty {
                assert!(src.len() >= $lanes);
                unsafe { self.[<load_masked_unchecked_ $ty>](src, mask) }
            }

            #[inline(always)]
            fn [<store_masked_ $ty>](self, dst: &mut [$ty], value: Self::$ty, mask: Self::$mask) {
                assert!(dst.len() >= $lanes);
                unsafe { self.[<store_masked_unchecked_ $ty>](dst, value, mask) }
            }

            #[inline(always)]
            unsafe fn [<load_masked_unchecked_ $ty>](self, src: &[$ty], mask: Self::$mask) -> Self::$ty {
                let loaded = unsafe { self.[<load_unchecked_raw_ptr_ $ty>](src.as_ptr()) };
                let zero = self.[<splat_ $ty>](0 as $ty);
                self.[<select_ $ty>](mask, loaded, zero)
            }

            #[inline(always)]
            unsafe fn [<store_masked_unchecked_ $ty>](self, dst: &mut [$ty], value: Self::$ty, mask: Self::$mask) {
                let old = unsafe { self.[<load_unchecked_raw_ptr_ $ty>](dst.as_ptr()) };
                let merged = self.[<select_ $ty>](mask, value, old);
                unsafe { self.[<store_unchecked_raw_ptr_ $ty>](dst.as_mut_ptr(), merged) };
            }

            #[inline(always)]
            unsafe fn [<load_masked_unchecked_raw_ptr_ $ty>](self, src: *const $ty, mask: Self::$mask) -> Self::$ty {
                core::array::from_fn(|i| {
                    if mask.0[i] { unsafe { *src.add(i) } } else { 0 as $ty }
                })
            }

            #[inline(always)]
            unsafe fn [<store_masked_unchecked_raw_ptr_ $ty>](self, dst: *mut $ty, value: Self::$ty, mask: Self::$mask) {
                for i in 0..$lanes {
                    if mask.0[i] {
                        unsafe { *dst.add(i) = value[i] }
                    }
                }
            }
        }
    };
}

macro_rules! define_unary_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                #[inline(always)]
                fn [<$name _ $ty>](self, a: Self::$ty) -> Self::$ty {
                    core::array::from_fn(|i| a[i].$name())
                }
            }
        )*
    };
}

macro_rules! define_wrapping_unary_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                #[inline(always)]
                fn [<$name _ $ty>](self, a: Self::$ty) -> Self::$ty {
                    core::array::from_fn(|i| a[i].[<wrapping_ $name>]())
                }
            }
        )*
    };
}

macro_rules! define_binary_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                #[inline(always)]
                fn [<$name _ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                    core::array::from_fn(|i| a[i].$name(b[i]))
                }
            }
        )*
    };
}

macro_rules! define_wrapping_binary_ops {
    ($ty:ident, $($name:ident),*) => {
        $(
            paste::paste! {
                #[inline(always)]
                fn [<$name _ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                    core::array::from_fn(|i| a[i].[<wrapping_ $name>](b[i]))
                }
            }
        )*
    };
}

macro_rules! define_fma_ops {
    ($ty:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<mul_add_ $ty>](self, a: Self::$ty, b: Self::$ty, c: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i] * b[i] + c[i])
            }

            #[inline(always)]
            fn [<mul_sub_ $ty>](self, a: Self::$ty, b: Self::$ty, c: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i] * b[i] - c[i])
            }

            #[inline(always)]
            fn [<nmul_add_ $ty>](self, a: Self::$ty, b: Self::$ty, c: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| -(a[i] * b[i]) + c[i])
            }

            #[inline(always)]
            fn [<nmul_sub_ $ty>](self, a: Self::$ty, b: Self::$ty, c: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| -(a[i] * b[i]) - c[i])
            }
        }
    };
}

macro_rules! define_reduce_ops {
    ($ty:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<reduce_sum_ $ty>](self, a: Self::$ty) -> $ty {
                a.into_iter().sum()
            }

            #[inline(always)]
            fn [<reduce_min_ $ty>](self, a: Self::$ty) -> $ty {
                a.into_iter().reduce(|a, b| a.min(b)).unwrap()
            }

            #[inline(always)]
            fn [<reduce_max_ $ty>](self, a: Self::$ty) -> $ty {
                a.into_iter().reduce(|a, b| a.max(b)).unwrap()
            }
        }
    };
}

macro_rules! define_wrapping_reduce_ops {
    ($ty:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<reduce_sum_ $ty>](self, a: Self::$ty) -> $ty {
                a.into_iter().fold(0, |acc, x| acc.wrapping_add(x))
            }

            #[inline(always)]
            fn [<reduce_min_ $ty>](self, a: Self::$ty) -> $ty {
                a.into_iter().reduce(|a, b| a.min(b)).unwrap()
            }

            #[inline(always)]
            fn [<reduce_max_ $ty>](self, a: Self::$ty) -> $ty {
                a.into_iter().reduce(|a, b| a.max(b)).unwrap()
            }
        }
    };
}

macro_rules! define_select_op {
    ($ty:ident, $mask:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<select_ $ty>](self, mask: Self::$mask, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    if mask.0[i] { a[i] } else { b[i] }
                })
            }
        }
    };
}

macro_rules! define_extract_and_insert_ops {
    ($ty:ident, $tyt:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<insert_ $ty>]<const LANE: usize>(self, v: Self::$ty, x: $ty) -> Self::$ty {
                assert!(LANE < Self::$tyt);
                let mut v = v;
                v[LANE] = x; v
            }

            #[inline(always)]
            fn [<extract_ $ty>]<const LANE: usize>(self, v: Self::$ty) -> $ty {
                assert!(LANE < Self::$tyt);
                v[LANE]
            }
        }
    };
}

macro_rules! define_compare_ops {
    ($ty:ident, $mask:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<eq_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$mask {
                ScalarMask(core::array::from_fn(|i| a[i] == b[i]))
            }

            #[inline(always)]
            fn [<ne_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$mask {
                ScalarMask(core::array::from_fn(|i| a[i] != b[i]))
            }

            #[inline(always)]
            fn [<lt_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$mask {
                ScalarMask(core::array::from_fn(|i| a[i] < b[i]))
            }

            #[inline(always)]
            fn [<le_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$mask {
                ScalarMask(core::array::from_fn(|i| a[i] <= b[i]))
            }

            #[inline(always)]
            fn [<gt_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$mask {
                ScalarMask(core::array::from_fn(|i| a[i] > b[i]))
            }

            #[inline(always)]
            fn [<ge_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$mask {
                ScalarMask(core::array::from_fn(|i| a[i] >= b[i]))
            }
        }
    };
}

macro_rules! define_bit_ops {
    ($ty:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<bitnot_ $ty>](self, a: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    <$ty>::from_bits(!a[i].to_bits())
                })
            }

            #[inline(always)]
            fn [<bitand_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    <$ty>::from_bits(a[i].to_bits() & b[i].to_bits())
                })
            }

            #[inline(always)]
            fn [<bitor_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    <$ty>::from_bits(a[i].to_bits() | b[i].to_bits())
                })
            }

            #[inline(always)]
            fn [<bitxor_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    <$ty>::from_bits(a[i].to_bits() ^ b[i].to_bits())
                })
            }

            #[inline(always)]
            fn [<bitandnot_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    <$ty>::from_bits(!a[i].to_bits() & b[i].to_bits())
                })
            }
        }
    };
}

macro_rules! define_integer_bit_ops {
    ($ty:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<bitnot_ $ty>](self, a: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| !a[i])
            }

            #[inline(always)]
            fn [<bitand_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i] & b[i])
            }

            #[inline(always)]
            fn [<bitor_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i] | b[i])
            }

            #[inline(always)]
            fn [<bitxor_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i] ^ b[i])
            }

            #[inline(always)]
            fn [<bitandnot_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| !a[i] & b[i])
            }
        }
    };
}

macro_rules! define_bitman_ops {
    ($ty:ident) => {
        paste::paste! {
            #[inline(always)]
            fn [<count_ones_ $ty>](self, a: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i].count_ones() as $ty)
            }

            #[inline(always)]
            fn [<leading_zeros_ $ty>](self, a: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i].leading_zeros() as $ty)
            }

            #[inline(always)]
            fn [<trailing_zeros_ $ty>](self, a: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| a[i].trailing_zeros() as $ty)
            }
        }
    };
}

macro_rules! define_widen_ops {
    ($src:ident, $dst:ident, $lanes:expr) => {
        paste::paste! {
            #[inline(always)]
            fn [<widen_low_ $src _to_ $dst>](self, x: Self::$src) -> Self::$dst {
                core::array::from_fn(|i| x[i] as _)
            }

            #[inline(always)]
            fn [<widen_high_ $src _to_ $dst>](self, x: Self::$src) -> Self::$dst {
                core::array::from_fn(|i| x[i + $lanes] as _)
            }
        }
    };
}

macro_rules! define_narrow_saturating_ops {
    ($src:ident, $dst:ident, $lanes:expr) => {
        paste::paste! {
            #[inline(always)]
            fn [<narrow_saturating_ $src _to_ $dst>](self, lo: Self::$src, hi: Self::$src) -> Self::$dst {
                core::array::from_fn(|i| {
                    let value = if i < $lanes { lo[i] } else { hi[i - $lanes] };

                    value.clamp(
                        <$dst>::MIN as $src,
                        <$dst>::MAX as $src,
                    ) as _
                })
            }
        }
    };
}

macro_rules! define_avg_shiftv_ops {
    ($ty:ident, $bits:expr, $fill:expr) => {
        paste::paste! {
            #[inline(always)]
            fn [<avg_round_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    let sum = a[i] as i128 + b[i] as i128 + 1;
                    sum.div_euclid(2) as _
                })
            }

            #[inline(always)]
            fn [<shlv_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    let shift = b[i] as u64;
                    if shift >= $bits as u64 {
                        0
                    } else {
                        a[i].wrapping_shl(shift as u32)
                    }
                })
            }

            #[inline(always)]
            fn [<shrv_ $ty>](self, a: Self::$ty, b: Self::$ty) -> Self::$ty {
                core::array::from_fn(|i| {
                    let shift = b[i] as u64;
                    if shift >= $bits as u64 {
                        ($fill)(a[i])
                    } else {
                        a[i] >> shift as u32
                    }
                })
            }
        }
    };
}

macro_rules! define_shift_ops {
    ($ty:ident, $bits:expr, $lanes:expr, $signed:tt) => {
        paste::paste! {
            #[inline(always)]
            fn [<shl_ $ty>](self, a: Self::$ty, shift: u32) -> Self::$ty {
                if shift >= $bits {
                    [0; $lanes]
                } else {
                    a.map(|x| x.wrapping_shl(shift))
                }
            }

            #[allow(unused_comparisons)]
            #[inline(always)]
            fn [<shr_ $ty>](self, a: Self::$ty, shift: u32) -> Self::$ty {
                if shift >= $bits {
                    a.map(|x| { if $signed && x < 0 { !0 } else { 0 } })
                } else {
                    a.map(|x| x >> shift)
                }
            }
        }
    };
}

macro_rules! define_permute_shuffle_ops {
    ($ty:ident, $idx:ident, $lanes:expr) => {
        paste::paste! {
            #[inline(always)]
            fn [<permute_ $ty>](self, a: Self::$ty, indices: Self::$idx) -> Self::$ty {
                core::array::from_fn(|i| {
                    let index = indices[i] as u64;
                    if index < $lanes as u64 {
                        a[index as usize]
                    } else {
                        0
                    }
                })
            }

            #[inline(always)]
            fn [<shuffle_ $ty>](self, lo: Self::$ty, hi: Self::$ty, indices: Self::$idx) -> Self::$ty {
                core::array::from_fn(|i| {
                    let index = indices[i] as u64;
                    let lanes = $lanes as u64;

                    if index < lanes {
                        lo[index as usize]
                    } else if index < lanes * 2 {
                        hi[(index - lanes) as usize]
                    } else {
                        0
                    }
                })
            }
        }
    };
}

#[derive(Clone, Copy)]
pub struct ScalarMask<const LANES: usize>([bool; LANES]);

impl<const LANES: usize> MaskSimd for ScalarMask<LANES> {
    #[inline(always)]
    fn splat(value: bool) -> Self {
        ScalarMask([value; LANES])
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        ScalarMask(core::array::from_fn(|i| self.0[i] | other.0[i]))
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        ScalarMask(core::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    #[inline(always)]
    fn not(self) -> Self {
        ScalarMask(core::array::from_fn(|i| !self.0[i]))
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        ScalarMask(core::array::from_fn(|i| self.0[i] ^ other.0[i]))
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0.into_iter().any(|x| x)
    }

    #[inline(always)]
    fn all(self) -> bool {
        self.0.into_iter().all(|x| x)
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        let mut bits = 0u64;
        for (i, &lane) in self.0.iter().enumerate() {
            if lane {
                bits |= 1u64 << i;
            }
        }
        bits
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        ScalarMask(core::array::from_fn(|i| ((bits >> i) & 1) != 0))
    }
}

#[derive(Clone, Copy)]
pub struct Scalar;

impl Simd for Scalar {}

impl FloatSimd for Scalar {
    type f32 = [f32; Self::f32_lanes];
    type f64 = [f64; Self::f64_lanes];

    type mf32 = ScalarMask<4>;
    type mf64 = ScalarMask<2>;

    const f32_lanes: usize = 4;
    const f64_lanes: usize = 2;

    define_io_ops!(f32, Self::f32_lanes, mf32);
    define_io_ops!(f64, Self::f64_lanes, mf64);

    define_unary_ops!(f32, abs, neg);
    define_unary_ops!(f64, abs, neg);

    #[inline(always)]
    fn sqrt_f32(self, a: Self::f32) -> Self::f32 {
        core::array::from_fn(|i| libm::sqrtf(a[i]))
    }

    #[inline(always)]
    fn sqrt_f64(self, a: Self::f64) -> Self::f64 {
        core::array::from_fn(|i| libm::sqrt(a[i]))
    }

    define_binary_ops!(f32, add, sub, mul, div, min, max);
    define_binary_ops!(f64, add, sub, mul, div, min, max);

    define_fma_ops!(f32);
    define_fma_ops!(f64);

    define_reduce_ops!(f32);
    define_reduce_ops!(f64);

    define_extract_and_insert_ops!(f32, f32_lanes);
    define_extract_and_insert_ops!(f64, f64_lanes);

    define_bit_ops!(f32);
    define_bit_ops!(f64);

    define_compare_ops!(f32, mf32);
    define_compare_ops!(f64, mf64);

    define_select_op!(f32, mf32);
    define_select_op!(f64, mf64);
}

impl IntegerSimd for Scalar {
    type u8 = [u8; Self::i8_lanes];
    type i8 = [i8; Self::i8_lanes];

    type u16 = [u16; Self::i16_lanes];
    type i16 = [i16; Self::i16_lanes];

    type u32 = [u32; Self::i32_lanes];
    type i32 = [i32; Self::i32_lanes];

    type u64 = [u64; Self::i64_lanes];
    type i64 = [i64; Self::i64_lanes];

    type m8 = ScalarMask<16>;
    type m16 = ScalarMask<8>;
    type m32 = ScalarMask<4>;
    type m64 = ScalarMask<2>;

    const i8_lanes: usize = 16;
    const i16_lanes: usize = 8;
    const i32_lanes: usize = 4;
    const i64_lanes: usize = 2;

    define_io_ops!(u8, Self::i8_lanes, m8);
    define_io_ops!(i8, Self::i8_lanes, m8);
    define_io_ops!(u16, Self::i16_lanes, m16);
    define_io_ops!(i16, Self::i16_lanes, m16);
    define_io_ops!(u32, Self::i32_lanes, m32);
    define_io_ops!(i32, Self::i32_lanes, m32);
    define_io_ops!(u64, Self::i64_lanes, m64);
    define_io_ops!(i64, Self::i64_lanes, m64);

    define_integer_bit_ops!(u8);
    define_integer_bit_ops!(i8);
    define_integer_bit_ops!(u16);
    define_integer_bit_ops!(i16);
    define_integer_bit_ops!(u32);
    define_integer_bit_ops!(i32);
    define_integer_bit_ops!(u64);
    define_integer_bit_ops!(i64);

    define_bitman_ops!(u8);
    define_bitman_ops!(i8);
    define_bitman_ops!(u16);
    define_bitman_ops!(i16);
    define_bitman_ops!(u32);
    define_bitman_ops!(i32);
    define_bitman_ops!(u64);
    define_bitman_ops!(i64);

    define_wrapping_unary_ops!(i8, abs, neg);
    define_wrapping_unary_ops!(i16, abs, neg);
    define_wrapping_unary_ops!(i32, abs, neg);
    define_wrapping_unary_ops!(i64, abs, neg);

    define_wrapping_binary_ops!(i8, add, sub, mul);
    define_wrapping_binary_ops!(u8, add, sub, mul);
    define_binary_ops!(i8, min, max, saturating_add, saturating_sub);
    define_binary_ops!(u8, min, max, saturating_add, saturating_sub);

    define_wrapping_binary_ops!(i16, add, sub, mul);
    define_wrapping_binary_ops!(u16, add, sub, mul);
    define_binary_ops!(i16, min, max, saturating_add, saturating_sub);
    define_binary_ops!(u16, min, max, saturating_add, saturating_sub);

    define_wrapping_binary_ops!(i32, add, sub, mul);
    define_wrapping_binary_ops!(u32, add, sub, mul);
    define_binary_ops!(i32, min, max, saturating_add, saturating_sub);
    define_binary_ops!(u32, min, max, saturating_add, saturating_sub);

    define_wrapping_binary_ops!(i64, add, sub, mul);
    define_wrapping_binary_ops!(u64, add, sub, mul);
    define_binary_ops!(i64, min, max, saturating_add, saturating_sub);
    define_binary_ops!(u64, min, max, saturating_add, saturating_sub);

    define_wrapping_reduce_ops!(u8);
    define_wrapping_reduce_ops!(i8);
    define_wrapping_reduce_ops!(u16);
    define_wrapping_reduce_ops!(i16);
    define_wrapping_reduce_ops!(u32);
    define_wrapping_reduce_ops!(i32);
    define_wrapping_reduce_ops!(u64);
    define_wrapping_reduce_ops!(i64);

    define_extract_and_insert_ops!(u8, i8_lanes);
    define_extract_and_insert_ops!(i8, i8_lanes);
    define_extract_and_insert_ops!(u16, i16_lanes);
    define_extract_and_insert_ops!(i16, i16_lanes);
    define_extract_and_insert_ops!(u32, i32_lanes);
    define_extract_and_insert_ops!(i32, i32_lanes);
    define_extract_and_insert_ops!(u64, i64_lanes);
    define_extract_and_insert_ops!(i64, i64_lanes);

    define_compare_ops!(u8, m8);
    define_compare_ops!(i8, m8);
    define_compare_ops!(u16, m16);
    define_compare_ops!(i16, m16);
    define_compare_ops!(u32, m32);
    define_compare_ops!(i32, m32);
    define_compare_ops!(u64, m64);
    define_compare_ops!(i64, m64);

    define_select_op!(u8, m8);
    define_select_op!(i8, m8);
    define_select_op!(u16, m16);
    define_select_op!(i16, m16);
    define_select_op!(u32, m32);
    define_select_op!(i32, m32);
    define_select_op!(u64, m64);
    define_select_op!(i64, m64);

    define_avg_shiftv_ops!(u8, 8, |_| 0);
    define_avg_shiftv_ops!(i8, 8, |x| if x < 0 { -1 } else { 0 });
    define_avg_shiftv_ops!(u16, 16, |_| 0);
    define_avg_shiftv_ops!(i16, 16, |x| if x < 0 { -1 } else { 0 });
    define_avg_shiftv_ops!(u32, 32, |_| 0);
    define_avg_shiftv_ops!(i32, 32, |x| if x < 0 { -1 } else { 0 });
    define_avg_shiftv_ops!(u64, 64, |_| 0);
    define_avg_shiftv_ops!(i64, 64, |x| if x < 0 { -1 } else { 0 });

    define_shift_ops!(u8, 8, 16, false);
    define_shift_ops!(i8, 8, 16, true);
    define_shift_ops!(u16, 16, 8, false);
    define_shift_ops!(i16, 16, 8, true);
    define_shift_ops!(u32, 32, 4, false);
    define_shift_ops!(i32, 32, 4, true);
    define_shift_ops!(u64, 64, 2, false);
    define_shift_ops!(i64, 64, 2, true);

    define_permute_shuffle_ops!(u8, u8, 16);
    define_permute_shuffle_ops!(i8, u8, 16);
    define_permute_shuffle_ops!(u16, u16, 8);
    define_permute_shuffle_ops!(i16, u16, 8);
    define_permute_shuffle_ops!(u32, u32, 4);
    define_permute_shuffle_ops!(i32, u32, 4);
    define_permute_shuffle_ops!(u64, u64, 2);
    define_permute_shuffle_ops!(i64, u64, 2);

    define_widen_ops!(u8, u16, Self::i16_lanes);
    define_widen_ops!(i8, i16, Self::i16_lanes);
    define_widen_ops!(u16, u32, Self::i32_lanes);
    define_widen_ops!(i16, i32, Self::i32_lanes);
    define_widen_ops!(u32, u64, Self::i64_lanes);
    define_widen_ops!(i32, i64, Self::i64_lanes);

    define_narrow_saturating_ops!(u16, u8, Self::i16_lanes);
    define_narrow_saturating_ops!(i16, i8, Self::i16_lanes);
    define_narrow_saturating_ops!(u32, u16, Self::i32_lanes);
    define_narrow_saturating_ops!(i32, i16, Self::i32_lanes);
    define_narrow_saturating_ops!(u64, u32, Self::i64_lanes);
    define_narrow_saturating_ops!(i64, i32, Self::i64_lanes);
}

#[cfg(test)]
mod tests {
    use super::{Scalar, ScalarMask};
    use crate::traits::{FloatSimd, IntegerSimd};

    #[test]
    fn io_chain_f32() {
        let simd = Scalar;
        let src = [1.0f32, 2.0, 3.0, 4.0];

        assert_eq!(simd.load_f32(&src), src);
        assert_eq!(unsafe { simd.load_unchecked_f32(&src) }, src);
        assert_eq!(unsafe { simd.load_unchecked_raw_ptr_f32(src.as_ptr()) }, src);

        let mut dst = [0.0f32; 4];
        simd.store_f32(&mut dst, src);
        assert_eq!(dst, src);

        dst = [0.0; 4];
        unsafe { simd.store_unchecked_f32(&mut dst, src) };
        assert_eq!(dst, src);

        dst = [0.0; 4];
        unsafe { simd.store_unchecked_raw_ptr_f32(dst.as_mut_ptr(), src) };
        assert_eq!(dst, src);
    }

    #[test]
    fn masked_raw_ptr_does_not_touch_inactive_lanes() {
        let simd = Scalar;
        let mask = ScalarMask([true, true, false, false]);

        let src = [10u32, 20];
        assert_eq!(unsafe { simd.load_masked_unchecked_raw_ptr_u32(src.as_ptr(), mask) }, [10, 20, 0, 0]);

        let mut dst = [0u32, 0];
        unsafe { simd.store_masked_unchecked_raw_ptr_u32(dst.as_mut_ptr(), [1, 2, 3, 4], mask) };
        assert_eq!(dst, [1, 2]);
    }

    #[test]
    fn masked_slice_io() {
        let simd = Scalar;
        let mask = ScalarMask([true, false, true, false]);
        let src = [1u32, 2, 3, 4];

        assert_eq!(simd.load_masked_u32(&src, mask), [1, 0, 3, 0]);

        let mut dst = [10u32, 20, 30, 40];
        simd.store_masked_u32(&mut dst, [1, 2, 3, 4], mask);
        assert_eq!(dst, [1, 20, 3, 40]);
    }

    #[test]
    #[should_panic]
    fn load_checks_len() {
        Scalar.load_f32(&[1.0, 2.0]);
    }

    #[test]
    #[should_panic]
    fn store_checks_len() {
        let mut dst = [0.0f32; 2];
        Scalar.store_f32(&mut dst, [1.0; 4]);
    }

    #[test]
    #[should_panic]
    fn load_masked_checks_len() {
        Scalar.load_masked_f32(&[1.0, 2.0], ScalarMask([true; 4]));
    }

    #[test]
    #[should_panic]
    fn store_masked_checks_len() {
        let mut dst = [0.0f32; 2];
        Scalar.store_masked_f32(&mut dst, [1.0; 4], ScalarMask([true; 4]));
    }
}

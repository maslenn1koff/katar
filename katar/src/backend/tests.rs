extern crate std;

use super::fallback::Scalar;
use crate::traits::{FloatSimd, IntegerSimd, MaskSimd};
use std::vec::Vec;

fn lane_mask(lanes: usize) -> u64 {
    if lanes >= 64 { u64::MAX } else { (1u64 << lanes) - 1 }
}

fn mask_patterns(lanes: usize) -> [u64; 7] {
    let full = lane_mask(lanes);
    [
        0,
        full,
        0xAAAA_AAAA_AAAA_AAAA & full,
        0x5555_5555_5555_5555 & full,
        1 & full,
        (1u64 << (lanes - 1)) & full,
        0x0F0F_0F0F_0F0F_0F0F & full,
    ]
}

fn assert_close_f32(actual: f32, expected: f32) {
    assert!((actual - expected).abs() <= 1.0e-5f32.max(expected.abs() * 1.0e-5), "expected {expected}, got {actual}");
}

fn assert_close_f64(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1.0e-12f64.max(expected.abs() * 1.0e-12), "expected {expected}, got {actual}");
}

macro_rules! bits_for {
    ($a:expr, $b:expr, $lanes:expr, $op:tt) => {{
        let (a, b) = (&$a, &$b);
        let mut bits = 0u64;
        for i in 0..$lanes {
            if a[i] $op b[i] {
                bits |= 1u64 << i;
            }
        }
        bits
    }};
}

macro_rules! assert_same {
    (IntegerSimd, $x:expr, $y:expr) => {
        assert_eq!($x, $y)
    };
    (FloatSimd, $x:expr, $y:expr) => {
        assert_eq!($x.to_bits(), $y.to_bits())
    };
}

macro_rules! int_vec_helpers {
    ($ty:ident, $lanes:ident, $load:ident, $store:ident) => {
        fn $load<S: IntegerSimd>(simd: S, values: &[$ty]) -> S::$ty { simd.$load(values) }
        fn $store<S: IntegerSimd>(simd: S, value: S::$ty) -> Vec<$ty> {
            let mut out = std::vec![0 as $ty; S::$lanes];
            simd.$store(&mut out, value);
            out
        }
    };
}

macro_rules! float_vec_helpers {
    ($ty:ident, $lanes:ident, $load:ident, $store:ident) => {
        fn $load<S: FloatSimd>(simd: S, values: &[$ty]) -> S::$ty { simd.$load(values) }
        fn $store<S: FloatSimd>(simd: S, value: S::$ty) -> Vec<$ty> {
            let mut out = std::vec![0.0 as $ty; S::$lanes];
            simd.$store(&mut out, value);
            out
        }
    };
}

int_vec_helpers!(u8, i8_lanes, load_u8, store_u8);
int_vec_helpers!(i8, i8_lanes, load_i8, store_i8);
int_vec_helpers!(u16, i16_lanes, load_u16, store_u16);
int_vec_helpers!(i16, i16_lanes, load_i16, store_i16);
int_vec_helpers!(u32, i32_lanes, load_u32, store_u32);
int_vec_helpers!(i32, i32_lanes, load_i32, store_i32);
int_vec_helpers!(u64, i64_lanes, load_u64, store_u64);
int_vec_helpers!(i64, i64_lanes, load_i64, store_i64);
float_vec_helpers!(f32, f32_lanes, load_f32, store_f32);
float_vec_helpers!(f64, f64_lanes, load_f64, store_f64);

macro_rules! each_int {
    ($check:ident, $simd:expr, $s:ident) => {
        $check!($simd, $s, u8, i8_lanes, m8, load_u8, store_u8, splat_u8, load_u8);
        $check!($simd, $s, i8, i8_lanes, m8, load_i8, store_i8, splat_i8, load_u8);
        $check!($simd, $s, u16, i16_lanes, m16, load_u16, store_u16, splat_u16, load_u16);
        $check!($simd, $s, i16, i16_lanes, m16, load_i16, store_i16, splat_i16, load_u16);
        $check!($simd, $s, u32, i32_lanes, m32, load_u32, store_u32, splat_u32, load_u32);
        $check!($simd, $s, i32, i32_lanes, m32, load_i32, store_i32, splat_i32, load_u32);
        $check!($simd, $s, u64, i64_lanes, m64, load_u64, store_u64, splat_u64, load_u64);
        $check!($simd, $s, i64, i64_lanes, m64, load_i64, store_i64, splat_i64, load_u64);
    };
}

macro_rules! each_float {
    ($check:ident, $simd:expr, $s:ident) => {
        $check!($simd, $s, f32, f32_lanes, mf32, load_f32, store_f32, splat_f32, assert_close_f32);
        $check!($simd, $s, f64, f64_lanes, mf64, load_f64, store_f64, splat_f64, assert_close_f64);
    };
}

macro_rules! each_signed {
    ($check:ident, $simd:expr, $s:ident) => {
        $check!($simd, $s, i8, i8_lanes, load_i8, store_i8);
        $check!($simd, $s, i16, i16_lanes, load_i16, store_i16);
        $check!($simd, $s, i32, i32_lanes, load_i32, store_i32);
        $check!($simd, $s, i64, i64_lanes, load_i64, store_i64);
    };
}

fn test_mask_basics<M: MaskSimd>(lanes: usize) {
    let full = lane_mask(lanes);
    let patterns = mask_patterns(lanes);
    let extra = if lanes < 64 { !full } else { 0 };

    for bits in patterns {
        let mask = M::from_bits(bits | extra);
        assert_eq!(mask.to_bits(), bits);
        assert_eq!(M::from_mask(bits | extra).to_bits(), bits);
        assert_eq!((mask.none(), mask.any(), mask.all()), (bits == 0, bits != 0, bits == full));
        let inverted = mask.not();
        assert_eq!(inverted.to_bits(), (!bits) & full);
        assert_eq!((inverted.not().to_bits(), inverted.none(), inverted.all()), (bits, bits == full, bits == 0));
        assert_eq!(mask.and(M::splat(true)).to_bits(), bits);
        assert_eq!(mask.or(M::splat(false)).to_bits(), bits);
        assert_eq!(mask.xor(M::splat(false)).to_bits(), bits);
    }

    assert_eq!((M::splat(false).to_bits(), M::splat(true).to_bits()), (0, full));
    assert!(M::splat(true).all() && M::splat(false).none());
    let (a, b) = (patterns[2], patterns[3]);
    let (ma, mb) = (M::from_bits(a | extra), M::from_bits(b | extra));
    assert_eq!((ma.and(mb).to_bits(), ma.or(mb).to_bits(), ma.xor(mb).to_bits()), (a & b, a | b, a ^ b));
}

macro_rules! check_io {
    ($simd:expr, $trait:ident, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $make_values:expr, $zero:expr, $sentinel:expr, $splat_value:expr) => {{
        let lanes = $s::$lanes;
        let values: Vec<$ty> = ($make_values)(lanes);
        let (zero, sentinel, splat_value): ($ty, $ty, $ty) = ($zero, $sentinel, $splat_value);
        let vector = $load($simd, &values);
        assert_eq!($store($simd, vector), values);
        assert_eq!($store($simd, $simd.$splat(splat_value)), std::vec![splat_value; lanes]);
        paste::paste! {
            assert_eq!($store($simd, unsafe { $simd.[<load_unchecked_ $ty>](&values) }), values);
            let mut out = std::vec![zero; lanes];
            unsafe { $simd.[<store_unchecked_ $ty>](&mut out, vector) };
            assert_eq!(out, values);
            out.fill(zero);
            unsafe {
                $simd.[<store_unchecked_raw_ptr_ $ty>](
                    out.as_mut_ptr(),
                    $simd.[<load_unchecked_raw_ptr_ $ty>](values.as_ptr()),
                );
            }
            assert_eq!(out, values);

            for bits in mask_patterns(lanes) {
                let mask = <<$s as $trait>::$mask as MaskSimd>::from_bits(bits | !lane_mask(lanes));
                assert_eq!(mask.to_bits(), bits);
                let masked_out = $store($simd, $simd.[<load_masked_ $ty>](&values, mask));
                let mut dst = std::vec![sentinel; lanes];
                $simd.[<store_masked_ $ty>](&mut dst, vector, mask);
                for i in 0..lanes {
                    let active = (bits >> i) & 1 != 0;
                    assert_eq!(masked_out[i], if active { values[i] } else { zero });
                    assert_eq!(dst[i], if active { values[i] } else { sentinel });
                }
                let raw = unsafe { $simd.[<load_masked_unchecked_raw_ptr_ $ty>](values.as_ptr(), mask) };
                assert_eq!($store($simd, raw), masked_out);
                let mut raw_dst = std::vec![sentinel; lanes];
                unsafe { $simd.[<store_masked_unchecked_raw_ptr_ $ty>](raw_dst.as_mut_ptr(), vector, mask) };
                assert_eq!(raw_dst, dst);
            }

            let first = <<$s as $trait>::$mask as MaskSimd>::from_bits(1);
            let single = [values[0]];
            let loaded = $store($simd, unsafe { $simd.[<load_masked_unchecked_raw_ptr_ $ty>](single.as_ptr(), first) });
            assert_eq!(loaded[0], values[0]);
            assert!(loaded[1..].iter().all(|&v| v == zero));
            let mut one_dst = [sentinel];
            unsafe { $simd.[<store_masked_unchecked_raw_ptr_ $ty>](one_dst.as_mut_ptr(), vector, first) };
            assert_eq!(one_dst[0], values[0]);
        }
    }};
}

macro_rules! check_int_io {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {
        check_io!(
            $simd,
            IntegerSimd,
            $s,
            $ty,
            $lanes,
            $mask,
            $load,
            $store,
            $splat,
            |lanes| (0..lanes).map(|i| (i as $ty).wrapping_add(1)).collect(),
            0 as $ty,
            77 as $ty,
            7 as $ty
        );
    };
}

macro_rules! check_float_io {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $close:ident) => {
        check_io!(
            $simd,
            FloatSimd,
            $s,
            $ty,
            $lanes,
            $mask,
            $load,
            $store,
            $splat,
            |lanes| (0..lanes).map(|i| (i as $ty) * (0.5 as $ty) + (0.25 as $ty)).collect(),
            0.0 as $ty,
            -7.5 as $ty,
            7.25 as $ty
        );
    };
}

fn test_int_io<S: IntegerSimd>(simd: S) {
    each_int!(check_int_io, simd, S);
}
fn test_float_io<S: FloatSimd>(simd: S) {
    each_float!(check_float_io, simd, S);
}

fn test_int_masks<S: IntegerSimd>(_simd: S) {
    test_mask_basics::<<S as IntegerSimd>::m8>(S::i8_lanes);
    test_mask_basics::<<S as IntegerSimd>::m16>(S::i16_lanes);
    test_mask_basics::<<S as IntegerSimd>::m32>(S::i32_lanes);
    test_mask_basics::<<S as IntegerSimd>::m64>(S::i64_lanes);
}

fn test_float_masks<S: FloatSimd>(_simd: S) {
    test_mask_basics::<<S as FloatSimd>::mf32>(S::f32_lanes);
    test_mask_basics::<<S as FloatSimd>::mf64>(S::f64_lanes);
}

macro_rules! check_int_bitwise {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {{
        let lanes = $s::$lanes;
        let a: Vec<$ty> = (0..lanes).map(|i| (i as $ty).wrapping_mul(37).wrapping_add(0x55)).collect();
        let b: Vec<$ty> = (0..lanes).map(|i| (i as $ty).wrapping_mul(13).wrapping_add(0x0f)).collect();
        let (av, bv) = ($load($simd, &a), $load($simd, &b));
        paste::paste! {
            let and = $store($simd, $simd.[<bitand_ $ty>](av, bv));
            let or = $store($simd, $simd.[<bitor_ $ty>](av, bv));
            let xor = $store($simd, $simd.[<bitxor_ $ty>](av, bv));
            let not = $store($simd, $simd.[<bitnot_ $ty>](av));
            let andnot = $store($simd, $simd.[<bitandnot_ $ty>](av, bv));
            for i in 0..lanes {
                assert_eq!(and[i], a[i] & b[i]);
                assert_eq!(or[i], a[i] | b[i]);
                assert_eq!(xor[i], a[i] ^ b[i]);
                assert_eq!(not[i], !a[i]);
                assert_eq!(andnot[i], !a[i] & b[i]);
            }
        }
    }};
}

fn test_int_bitwise<S: IntegerSimd>(simd: S) {
    each_int!(check_int_bitwise, simd, S);
}

macro_rules! check_int_bitman {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {{
        let lanes = $s::$lanes;
        let bits = <$ty>::BITS;
        let raw = [
            0u64,
            u64::MAX,
            1,
            1u64 << (bits - 1),
            1u64 << (bits / 2),
            1u64 | (1u64 << (bits - 1)),
            0xAAAA_AAAA_AAAA_AAAA,
            0x5555_5555_5555_5555,
        ];
        let values: Vec<$ty> = (0..lanes).map(|i| raw[i % raw.len()] as $ty).collect();
        let vector = $load($simd, &values);
        paste::paste! {
            let ones = $store($simd, $simd.[<count_ones_ $ty>](vector));
            let leading = $store($simd, $simd.[<leading_zeros_ $ty>](vector));
            let trailing = $store($simd, $simd.[<trailing_zeros_ $ty>](vector));
            for i in 0..lanes {
                assert_eq!(ones[i], values[i].count_ones() as $ty);
                assert_eq!(leading[i], values[i].leading_zeros() as $ty);
                assert_eq!(trailing[i], values[i].trailing_zeros() as $ty);
            }
        }
    }};
}

fn test_int_bitman<S: IntegerSimd>(simd: S) {
    each_int!(check_int_bitman, simd, S);
}

macro_rules! check_int_arithmetic {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {{
        let lanes = $s::$lanes;
        let a: Vec<$ty> = (0..lanes)
            .map(|i| match i % 4 {
                0 => <$ty>::MAX,
                1 => <$ty>::MIN,
                2 => 1 as $ty,
                _ => (i as $ty).wrapping_mul(37).wrapping_add(11),
            })
            .collect();
        let b: Vec<$ty> = (0..lanes)
            .map(|i| match i % 4 {
                0 => 1 as $ty,
                1 => 1 as $ty,
                2 => <$ty>::MAX,
                _ => (i as $ty).wrapping_mul(19).wrapping_add(5),
            })
            .collect();
        let (av, bv) = ($load($simd, &a), $load($simd, &b));
        paste::paste! {
            let results = [
                ($store($simd, $simd.[<add_ $ty>](av, bv)), 0),
                ($store($simd, $simd.[<sub_ $ty>](av, bv)), 1),
                ($store($simd, $simd.[<mul_ $ty>](av, bv)), 2),
                ($store($simd, $simd.[<min_ $ty>](av, bv)), 3),
                ($store($simd, $simd.[<max_ $ty>](av, bv)), 4),
                ($store($simd, $simd.[<saturating_add_ $ty>](av, bv)), 5),
                ($store($simd, $simd.[<saturating_sub_ $ty>](av, bv)), 6),
            ];
            for (result, op) in results {
                for i in 0..lanes {
                    let expected = match op {
                        0 => a[i].wrapping_add(b[i]), 1 => a[i].wrapping_sub(b[i]), 2 => a[i].wrapping_mul(b[i]),
                        3 => a[i].min(b[i]), 4 => a[i].max(b[i]), 5 => a[i].saturating_add(b[i]), _ => a[i].saturating_sub(b[i]),
                    };
                    assert_eq!(result[i], expected);
                }
            }
        }
    }};
}

macro_rules! check_signed_unary {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $load:ident, $store:ident) => {{
        let lanes = $s::$lanes;
        let values: Vec<$ty> = (0..lanes)
            .map(|i| match i % 5 {
                0 => <$ty>::MIN,
                1 => <$ty>::MIN.wrapping_add(1),
                2 => -1 as $ty,
                3 => 0 as $ty,
                _ => <$ty>::MAX,
            })
            .collect();
        let vector = $load($simd, &values);
        paste::paste! {
            let abs = $store($simd, $simd.[<abs_ $ty>](vector));
            let neg = $store($simd, $simd.[<neg_ $ty>](vector));
            for i in 0..lanes {
                assert_eq!(abs[i], values[i].wrapping_abs());
                assert_eq!(neg[i], values[i].wrapping_neg());
            }
        }
    }};
}

fn test_int_arithmetic<S: IntegerSimd>(simd: S) {
    each_int!(check_int_arithmetic, simd, S);
    each_signed!(check_signed_unary, simd, S);
}

macro_rules! check_int_avg_round {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {{
        let lanes = $s::$lanes;
        let a: Vec<$ty> = (0..lanes)
            .map(|i| match i % 4 {
                0 => 1 as $ty,
                1 => <$ty>::MAX,
                2 => <$ty>::MIN,
                _ => (i as $ty).wrapping_mul(3),
            })
            .collect();
        let b: Vec<$ty> = (0..lanes)
            .map(|i| match i % 4 {
                0 => 2 as $ty,
                1 => <$ty>::MAX,
                2 => <$ty>::MIN,
                _ => (i as $ty).wrapping_mul(5).wrapping_add(1),
            })
            .collect();
        let result = paste::paste! { $store($simd, $simd.[<avg_round_ $ty>]($load($simd, &a), $load($simd, &b))) };
        for i in 0..lanes {
            let sum = a[i] as i128 + b[i] as i128 + 1;
            assert_eq!(result[i], sum.div_euclid(2) as $ty);
        }
    }};
}

fn test_int_avg_round<S: IntegerSimd>(simd: S) {
    each_int!(check_int_avg_round, simd, S);
}

macro_rules! shift_fill {
    (signed, $ty:ident, $value:expr) => {
        if $value < 0 { -1 as $ty } else { 0 }
    };
    (unsigned, $ty:ident, $value:expr) => {
        0
    };
}

macro_rules! negative_shift {
    (signed, $ty:ident) => {
        -1 as $ty
    };
    (unsigned, $ty:ident) => {
        1 as $ty
    };
}

macro_rules! check_int_shift {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident, $kind:tt) => {{
        let lanes = $s::$lanes;
        let bits = <$ty>::BITS;
        let values: Vec<$ty> = (0..lanes)
            .map(|i| match i % 5 {
                0 => <$ty>::MAX,
                1 => <$ty>::MIN,
                2 => 1 as $ty,
                3 => (1 as $ty).wrapping_shl(bits - 1),
                _ => (i as $ty).wrapping_mul(37).wrapping_add(0x51),
            })
            .collect();
        let vector = $load($simd, &values);
        paste::paste! {
            for shift in [0u32, 1, 3, bits / 2, bits - 1, bits, bits + 1, 127] {
                let (left, right) = ($store($simd, $simd.[<shl_ $ty>](vector, shift)), $store($simd, $simd.[<shr_ $ty>](vector, shift)));
                for i in 0..lanes {
                    assert_eq!(left[i], if shift >= bits { 0 } else { values[i].wrapping_shl(shift) });
                    assert_eq!(right[i], if shift >= bits { shift_fill!($kind, $ty, values[i]) } else { values[i] >> shift });
                }
            }
            let shift_values: Vec<$ty> = (0..lanes).map(|i| match i % 8 {
                0 => 0 as $ty, 1 => 1 as $ty, 2 => 3 as $ty, 3 => (bits / 2) as $ty, 4 => (bits - 1) as $ty,
                5 => bits as $ty, 6 => <$ty>::MAX, _ => negative_shift!($kind, $ty),
            }).collect();
            let shift_vector = $load($simd, &shift_values);
            let (left, right) = ($store($simd, $simd.[<shlv_ $ty>](vector, shift_vector)), $store($simd, $simd.[<shrv_ $ty>](vector, shift_vector)));
            for i in 0..lanes {
                let shift = shift_values[i] as u64;
                assert_eq!(left[i], if shift >= bits as u64 { 0 } else { values[i].wrapping_shl(shift as u32) });
                assert_eq!(right[i], if shift >= bits as u64 { shift_fill!($kind, $ty, values[i]) } else { values[i] >> shift as u32 });
            }
        }
    }};
}

fn test_int_shift<S: IntegerSimd>(simd: S) {
    check_int_shift!(simd, S, u8, i8_lanes, m8, load_u8, store_u8, splat_u8, load_u8, unsigned);
    check_int_shift!(simd, S, i8, i8_lanes, m8, load_i8, store_i8, splat_i8, load_u8, signed);
    check_int_shift!(simd, S, u16, i16_lanes, m16, load_u16, store_u16, splat_u16, load_u16, unsigned);
    check_int_shift!(simd, S, i16, i16_lanes, m16, load_i16, store_i16, splat_i16, load_u16, signed);
    check_int_shift!(simd, S, u32, i32_lanes, m32, load_u32, store_u32, splat_u32, load_u32, unsigned);
    check_int_shift!(simd, S, i32, i32_lanes, m32, load_i32, store_i32, splat_i32, load_u32, signed);
    check_int_shift!(simd, S, u64, i64_lanes, m64, load_u64, store_u64, splat_u64, load_u64, unsigned);
    check_int_shift!(simd, S, i64, i64_lanes, m64, load_i64, store_i64, splat_i64, load_u64, signed);
}

macro_rules! check_compare_select {
    ($simd:expr, $trait:ident, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $make_a:expr, $make_b:expr) => {{
        let lanes = $s::$lanes;
        let a: Vec<$ty> = ($make_a)(lanes);
        let b: Vec<$ty> = ($make_b)(&a, lanes);
        let (av, bv) = ($load($simd, &a), $load($simd, &b));
        paste::paste! {
            let masks = [
                ($simd.[<eq_ $ty>](av, bv), bits_for!(a, b, lanes, ==)),
                ($simd.[<ne_ $ty>](av, bv), bits_for!(a, b, lanes, !=)),
                ($simd.[<lt_ $ty>](av, bv), bits_for!(a, b, lanes, <)),
                ($simd.[<le_ $ty>](av, bv), bits_for!(a, b, lanes, <=)),
                ($simd.[<gt_ $ty>](av, bv), bits_for!(a, b, lanes, >)),
                ($simd.[<ge_ $ty>](av, bv), bits_for!(a, b, lanes, >=)),
            ];
            let full = lane_mask(lanes);
            for (mask, expected) in masks {
                assert_eq!(mask.to_bits(), expected);
                assert_eq!((mask.all(), mask.any(), mask.none()), (expected == full, expected != 0, expected == 0));
            }
            let selected = $store($simd, $simd.[<select_ $ty>]($simd.[<lt_ $ty>](av, bv), av, bv));
            for i in 0..lanes {
                let expected = if a[i] < b[i] { a[i] } else { b[i] };
                assert_same!($trait, selected[i], expected);
            }
            for bits in mask_patterns(lanes) {
                let mask = <<$s as $trait>::$mask as MaskSimd>::from_bits(bits);
                let selected = $store($simd, $simd.[<select_ $ty>](mask, av, bv));
                for i in 0..lanes {
                    let expected = if (bits >> i) & 1 != 0 { a[i] } else { b[i] };
                    assert_same!($trait, selected[i], expected);
                }
            }
        }
    }};
}

macro_rules! check_int_compare_select {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {
        check_compare_select!(
            $simd,
            IntegerSimd,
            $s,
            $ty,
            $lanes,
            $mask,
            $load,
            $store,
            |lanes| (0..lanes).map(|i| (i as $ty).wrapping_mul(7).wrapping_sub(20)).collect(),
            |a: &Vec<$ty>, lanes| (0..lanes)
                .map(|i| match i % 4 {
                    0 => a[i],
                    1 => a[i].wrapping_sub(1),
                    2 => a[i].wrapping_add(1),
                    _ => a[i].wrapping_mul(2).wrapping_add(1),
                })
                .collect()
        );
    };
}

fn test_int_compare_select<S: IntegerSimd>(simd: S) {
    each_int!(check_int_compare_select, simd, S);
}

macro_rules! check_int_reduce {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {{
        let lanes = $s::$lanes;
        let base: Vec<$ty> = (0..lanes).map(|i| (i as $ty).wrapping_mul(17).wrapping_add(3)).collect();
        paste::paste! {
            for variant in 0..2 {
                let mut values = base.clone();
                let (min, max) = if variant == 0 { (<$ty>::MIN, <$ty>::MAX) } else { (<$ty>::MAX, <$ty>::MIN) };
                values[0] = min;
                values[lanes - 1] = max;
                let vector = $load($simd, &values);
                let expected_sum = values.iter().fold(0 as $ty, |acc, &v| acc.wrapping_add(v));
                assert_eq!($simd.[<reduce_sum_ $ty>](vector), expected_sum);
                assert_eq!($simd.[<reduce_min_ $ty>](vector), *values.iter().min().unwrap());
                assert_eq!($simd.[<reduce_max_ $ty>](vector), *values.iter().max().unwrap());
            }
            let max_vector = $load($simd, &std::vec![<$ty>::MAX; lanes]);
            assert_eq!($simd.[<reduce_sum_ $ty>](max_vector), <$ty>::MAX.wrapping_mul(lanes as $ty));
        }
    }};
}

fn test_int_reduce<S: IntegerSimd>(simd: S) {
    each_int!(check_int_reduce, simd, S);
}

macro_rules! check_lane_ops {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $load:ident, $store:ident, $splat:ident, $base:expr, $first:expr, $second:expr, $third:expr) => {{
        let lanes = $s::$lanes;
        let (base, first, second, third): ($ty, $ty, $ty, $ty) = ($base, $first, $second, $third);
        paste::paste! {
            let mut value = $simd.[<splat_ $ty>](base);
            value = $simd.[<insert_ $ty>]::<0>(value, first);
            value = $simd.[<insert_ $ty>]::<1>(value, second);
            assert_eq!($simd.[<extract_ $ty>]::<0>(value), first);
            assert_eq!($simd.[<extract_ $ty>]::<1>(value), second);
            value = $simd.[<insert_ $ty>]::<0>(value, third);
            let stored = $store($simd, value);
            assert_eq!(stored.len(), lanes);
            assert_eq!((stored[0], stored[1]), (third, second));
            assert!(stored[2..].iter().all(|&v| v == base));
        }
    }};
}

macro_rules! check_int_lane_ops {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $load_idx:ident) => {
        check_lane_ops!($simd, $s, $ty, $lanes, $load, $store, $splat, 7 as $ty, 42 as $ty, 43 as $ty, 44 as $ty);
    };
}

fn test_int_lane_ops<S: IntegerSimd>(simd: S) {
    each_int!(check_int_lane_ops, simd, S);
}

macro_rules! check_permute_shuffle {
    ($simd:expr, $s:ident, $ty:ident, $ity:ident, $lanes:ident, $load:ident, $load_idx:ident, $store:ident) => {{
        let lanes = $s::$lanes;
        let values: Vec<$ty> = (0..lanes).map(|i| (i as $ty).wrapping_mul(11).wrapping_add(3)).collect();
        let hi: Vec<$ty> = (0..lanes).map(|i| (i as $ty).wrapping_mul(29).wrapping_add(101)).collect();
        let perm_indices: Vec<$ity> = (0..lanes)
            .map(|i| match i % 5 {
                0 => ((i * 7 + 3) % (lanes + 5)) as $ity,
                1 => (lanes + 1) as $ity,
                2 => <$ity>::MAX,
                3 => (lanes - 1 - (i % lanes)) as $ity,
                _ => ((i * 3 + 1) % lanes) as $ity,
            })
            .collect();
        let shuf_indices: Vec<$ity> = (0..lanes)
            .map(|i| match i % 5 {
                0 => ((i * 11 + 5) % (lanes * 2 + 5)) as $ity,
                1 => (lanes * 2 + 1) as $ity,
                2 => <$ity>::MAX,
                3 => (lanes + (i % lanes)) as $ity,
                _ => ((i * 5 + 2) % (lanes * 2)) as $ity,
            })
            .collect();
        paste::paste! {
            let permuted = $store($simd, $simd.[<permute_ $ty>]($load($simd, &values), $load_idx($simd, &perm_indices)));
            for i in 0..lanes {
                let index = perm_indices[i] as u64;
                assert_eq!(permuted[i], if index < lanes as u64 { values[index as usize] } else { 0 as $ty });
            }
            let shuffled = $store($simd, $simd.[<shuffle_ $ty>]($load($simd, &values), $load($simd, &hi), $load_idx($simd, &shuf_indices)));
            for i in 0..lanes {
                let index = shuf_indices[i] as u64;
                let expected = if index < lanes as u64 {
                    values[index as usize]
                } else if index < (lanes * 2) as u64 {
                    hi[(index - lanes as u64) as usize]
                } else {
                    0 as $ty
                };
                assert_eq!(shuffled[i], expected);
            }
        }
    }};
}

fn test_int_permute_shuffle<S: IntegerSimd>(simd: S) {
    check_permute_shuffle!(simd, S, u8, u8, i8_lanes, load_u8, load_u8, store_u8);
    check_permute_shuffle!(simd, S, i8, u8, i8_lanes, load_i8, load_u8, store_i8);
    check_permute_shuffle!(simd, S, u16, u16, i16_lanes, load_u16, load_u16, store_u16);
    check_permute_shuffle!(simd, S, i16, u16, i16_lanes, load_i16, load_u16, store_i16);
    check_permute_shuffle!(simd, S, u32, u32, i32_lanes, load_u32, load_u32, store_u32);
    check_permute_shuffle!(simd, S, i32, u32, i32_lanes, load_i32, load_u32, store_i32);
    check_permute_shuffle!(simd, S, u64, u64, i64_lanes, load_u64, load_u64, store_u64);
    check_permute_shuffle!(simd, S, i64, u64, i64_lanes, load_i64, load_u64, store_i64);
}

macro_rules! check_widen {
    ($simd:expr, $s:ident, $src:ident, $dst:ident, $src_lanes:ident, $dst_lanes:ident, $load:ident, $store:ident) => {{
        let (src_lanes, dst_lanes) = ($s::$src_lanes, $s::$dst_lanes);
        assert_eq!(src_lanes, dst_lanes * 2);
        let values: Vec<$src> = (0..src_lanes).map(|i| (i as $src).wrapping_mul(37).wrapping_sub(100)).collect();
        let vector = $load($simd, &values);
        paste::paste! {
            let low = $store($simd, $simd.[<widen_low_ $src _to_ $dst>](vector));
            let high = $store($simd, $simd.[<widen_high_ $src _to_ $dst>](vector));
            for i in 0..dst_lanes {
                assert_eq!(low[i], values[i] as $dst);
                assert_eq!(high[i], values[i + dst_lanes] as $dst);
            }
        }
    }};
}

macro_rules! check_narrow {
    ($simd:expr, $s:ident, $src:ident, $dst:ident, $src_lanes:ident, $dst_lanes:ident, $load:ident, $store:ident) => {{
        let (src_lanes, dst_lanes) = ($s::$src_lanes, $s::$dst_lanes);
        assert_eq!(dst_lanes, src_lanes * 2);
        let bounds: [$src; 8] = [
            <$src>::MIN,
            <$src>::MAX,
            <$dst>::MIN as $src,
            <$dst>::MAX as $src,
            (<$dst>::MIN as $src).wrapping_sub(1),
            (<$dst>::MAX as $src).wrapping_add(1),
            0 as $src,
            1 as $src,
        ];
        let lo: Vec<$src> = (0..src_lanes).map(|i| bounds[i % 8]).collect();
        let hi: Vec<$src> = (0..src_lanes).map(|i| bounds[(i + 3) % 8]).collect();
        let narrowed = paste::paste! { $store($simd, $simd.[<narrow_saturating_ $src _to_ $dst>]($load($simd, &lo), $load($simd, &hi))) };
        for i in 0..src_lanes {
            assert_eq!(narrowed[i], lo[i].clamp(<$dst>::MIN as $src, <$dst>::MAX as $src) as $dst);
            assert_eq!(narrowed[i + src_lanes], hi[i].clamp(<$dst>::MIN as $src, <$dst>::MAX as $src) as $dst);
        }
    }};
}

fn test_int_widen_narrow<S: IntegerSimd>(simd: S) {
    check_widen!(simd, S, u8, u16, i8_lanes, i16_lanes, load_u8, store_u16);
    check_widen!(simd, S, i8, i16, i8_lanes, i16_lanes, load_i8, store_i16);
    check_widen!(simd, S, u16, u32, i16_lanes, i32_lanes, load_u16, store_u32);
    check_widen!(simd, S, i16, i32, i16_lanes, i32_lanes, load_i16, store_i32);
    check_widen!(simd, S, u32, u64, i32_lanes, i64_lanes, load_u32, store_u64);
    check_widen!(simd, S, i32, i64, i32_lanes, i64_lanes, load_i32, store_i64);
    check_narrow!(simd, S, u16, u8, i16_lanes, i8_lanes, load_u16, store_u8);
    check_narrow!(simd, S, i16, i8, i16_lanes, i8_lanes, load_i16, store_i8);
    check_narrow!(simd, S, u32, u16, i32_lanes, i16_lanes, load_u32, store_u16);
    check_narrow!(simd, S, i32, i16, i32_lanes, i16_lanes, load_i32, store_i16);
    check_narrow!(simd, S, u64, u32, i64_lanes, i32_lanes, load_u64, store_u32);
    check_narrow!(simd, S, i64, i32, i64_lanes, i32_lanes, load_i64, store_i32);
}

macro_rules! check_float_arithmetic {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $close:ident) => {{
        let lanes = $s::$lanes;
        let a: Vec<$ty> = (0..lanes).map(|i| ((i + 1) as $ty) * (0.5 as $ty)).collect();
        let b: Vec<$ty> = (0..lanes).map(|i| [1.0 as $ty, 2.0, 4.0, 0.5][i % 4]).collect();
        let negatives: Vec<$ty> = a.iter().enumerate().map(|(i, &v)| if i % 2 == 0 { -v } else { v }).collect();
        let squares: Vec<$ty> = (0..lanes)
            .map(|i| {
                let v = (i + 1) as $ty;
                v * v
            })
            .collect();
        let (av, bv, nv) = ($load($simd, &a), $load($simd, &b), $load($simd, &negatives));
        paste::paste! {
            let results = [
                ($store($simd, $simd.[<add_ $ty>](av, bv)), 0),
                ($store($simd, $simd.[<sub_ $ty>](av, bv)), 1),
                ($store($simd, $simd.[<mul_ $ty>](av, bv)), 2),
                ($store($simd, $simd.[<div_ $ty>](av, bv)), 3),
                ($store($simd, $simd.[<min_ $ty>](av, bv)), 4),
                ($store($simd, $simd.[<max_ $ty>](av, bv)), 5),
                ($store($simd, $simd.[<abs_ $ty>](nv)), 6),
                ($store($simd, $simd.[<neg_ $ty>](av)), 7),
                ($store($simd, $simd.[<sqrt_ $ty>]($load($simd, &squares))), 8),
            ];
            for (result, op) in results {
                for i in 0..lanes {
                    let expected = match op {
                        0 => a[i] + b[i], 1 => a[i] - b[i], 2 => a[i] * b[i], 3 => a[i] / b[i],
                        4 => a[i].min(b[i]), 5 => a[i].max(b[i]), 6 => negatives[i].abs(), 7 => -a[i], _ => (i + 1) as $ty,
                    };
                    $close(result[i], expected);
                }
            }
        }
    }};
}

fn test_float_arithmetic<S: FloatSimd>(simd: S) {
    each_float!(check_float_arithmetic, simd, S);
}

macro_rules! check_float_bitwise {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $close:ident) => {{
        let lanes = $s::$lanes;
        let one = 1.0 as $ty;
        let a: Vec<$ty> = (0..lanes)
            .map(|i| {
                let v = (i as $ty) + one;
                if i % 2 == 0 { v } else { -v }
            })
            .collect();
        let b: Vec<$ty> = (0..lanes).map(|i| (i as $ty) * (2.0 as $ty) + (0.5 as $ty)).collect();
        let (av, bv) = ($load($simd, &a), $load($simd, &b));
        paste::paste! {
            let and = $store($simd, $simd.[<bitand_ $ty>](av, bv));
            let or = $store($simd, $simd.[<bitor_ $ty>](av, bv));
            let xor = $store($simd, $simd.[<bitxor_ $ty>](av, bv));
            let not = $store($simd, $simd.[<bitnot_ $ty>](av));
            let andnot = $store($simd, $simd.[<bitandnot_ $ty>](av, bv));
            for i in 0..lanes {
                let (x, y) = (a[i].to_bits(), b[i].to_bits());
                assert_eq!((and[i].to_bits(), or[i].to_bits(), xor[i].to_bits()), (x & y, x | y, x ^ y));
                assert_eq!((not[i].to_bits(), andnot[i].to_bits()), (!x, !x & y));
            }
        }
    }};
}

fn test_float_bitwise<S: FloatSimd>(simd: S) {
    each_float!(check_float_bitwise, simd, S);
}

macro_rules! check_float_fma {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $close:ident) => {{
        let lanes = $s::$lanes;
        let x: Vec<$ty> = (0..lanes).map(|i| ((i + 1) as $ty) * (0.5 as $ty)).collect();
        let y: Vec<$ty> = (0..lanes).map(|i| (i + 2) as $ty).collect();
        let z: Vec<$ty> = (0..lanes).map(|i| (i as $ty) * (0.25 as $ty) + (1.0 as $ty)).collect();
        let (xv, yv, zv) = ($load($simd, &x), $load($simd, &y), $load($simd, &z));
        paste::paste! {
            let results = [
                ($store($simd, $simd.[<mul_add_ $ty>](xv, yv, zv)), 0),
                ($store($simd, $simd.[<mul_sub_ $ty>](xv, yv, zv)), 1),
                ($store($simd, $simd.[<nmul_add_ $ty>](xv, yv, zv)), 2),
                ($store($simd, $simd.[<nmul_sub_ $ty>](xv, yv, zv)), 3),
            ];
            for (result, op) in results {
                for i in 0..lanes {
                    let product = x[i] * y[i];
                    let expected = match op { 0 => product + z[i], 1 => product - z[i], 2 => -product + z[i], _ => -product - z[i] };
                    $close(result[i], expected);
                }
            }
        }
    }};
}

fn test_float_fma<S: FloatSimd>(simd: S) {
    each_float!(check_float_fma, simd, S);
}

macro_rules! check_float_reduce {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $close:ident) => {{
        let lanes = $s::$lanes;
        let extreme = 100.0 as $ty;
        paste::paste! {
            for variant in 0..2 {
                let mut values: Vec<$ty> = (0..lanes).map(|i| ((i + 1) as $ty) * (0.5 as $ty)).collect();
                let (first, last) = if variant == 0 { (-extreme, extreme) } else { (extreme, -extreme) };
                values[0] = first;
                values[lanes - 1] = last;
                let vector = $load($simd, &values);
                let expected_sum = values.iter().fold(0.0 as $ty, |acc, &v| acc + v);
                let expected_min = values.iter().copied().reduce(|a, b| a.min(b)).unwrap();
                let expected_max = values.iter().copied().reduce(|a, b| a.max(b)).unwrap();
                $close($simd.[<reduce_sum_ $ty>](vector), expected_sum);
                $close($simd.[<reduce_min_ $ty>](vector), expected_min);
                $close($simd.[<reduce_max_ $ty>](vector), expected_max);
            }
        }
    }};
}

fn test_float_reduce<S: FloatSimd>(simd: S) {
    each_float!(check_float_reduce, simd, S);
}

macro_rules! check_float_compare_select {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $close:ident) => {
        check_compare_select!(
            $simd,
            FloatSimd,
            $s,
            $ty,
            $lanes,
            $mask,
            $load,
            $store,
            |lanes| {
                let seed: [$ty; 8] = [1.0, 1.0, 2.0, -1.0, 0.0, -0.0, <$ty>::NAN, <$ty>::INFINITY];
                (0..lanes).map(|i| seed[i % 8]).collect()
            },
            |_a: &Vec<$ty>, lanes| {
                let seed: [$ty; 8] = [1.0, 2.0, 1.0, 0.0, -0.0, 0.0, <$ty>::NAN, <$ty>::NEG_INFINITY];
                (0..lanes).map(|i| seed[i % 8]).collect()
            }
        );
    };
}

fn test_float_compare_select<S: FloatSimd>(simd: S) {
    each_float!(check_float_compare_select, simd, S);
}

macro_rules! check_float_lane_ops {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $mask:ident, $load:ident, $store:ident, $splat:ident, $close:ident) => {
        check_lane_ops!($simd, $s, $ty, $lanes, $load, $store, $splat, 1.5, 2.5, 3.5, 3.5);
    };
}

fn test_float_lane_ops<S: FloatSimd>(simd: S) {
    each_float!(check_float_lane_ops, simd, S);
}

macro_rules! backend_tests {
    ($name:ident, $backend:expr, $enabled:expr, [$($case:ident => $test:ident),* $(,)?]) => {
        mod $name {
            use super::*;

            $(
                #[test]
                fn $case() {
                    if $enabled {
                        $test($backend);
                    }
                }
            )*
        }
    };
}

macro_rules! register_backend {
    ($name:ident, $backend:expr, $enabled:expr) => {
        backend_tests!($name, $backend, $enabled, [
            int_load_store_splat_and_masked_io => test_int_io,
            int_mask_bits => test_int_masks,
            float_load_store_splat_and_masked_io => test_float_io,
            float_mask_bits => test_float_masks,
            int_bitand_bitor_bitxor_bitnot_bitandnot => test_int_bitwise,
            int_count_ones_leading_zeros_trailing_zeros => test_int_bitman,
            int_add_sub_mul_abs_neg_min_max_saturating => test_int_arithmetic,
            int_shl_shr_shlv_shrv => test_int_shift,
            int_avg_round => test_int_avg_round,
            int_compare_select => test_int_compare_select,
            int_reduce_sum_min_max => test_int_reduce,
            int_extract_insert => test_int_lane_ops,
            int_permute_shuffle => test_int_permute_shuffle,
            int_widen_narrow => test_int_widen_narrow,
            float_add_sub_mul_div_min_max_abs_neg_sqrt => test_float_arithmetic,
            float_bitand_bitor_bitxor_bitnot_bitandnot => test_float_bitwise,
            float_mul_add_mul_sub_nmul_add_nmul_sub => test_float_fma,
            float_reduce_sum_min_max => test_float_reduce,
            float_compare_select => test_float_compare_select,
            float_extract_insert => test_float_lane_ops,
        ]);
    };
}

register_backend!(scalar_fallback, Scalar, true);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
register_backend!(sse2, crate::backend::x86::sse2::Sse2, crate::is_x86_feature_detected!("sse2"));

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
register_backend!(
    sse4_1,
    crate::backend::x86::sse4_1::Sse4_1,
    crate::is_x86_feature_detected!("sse2") && crate::is_x86_feature_detected!("sse4.1")
);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
register_backend!(
    avx2_fma,
    crate::backend::x86::avx2::Avx2Fma,
    crate::is_x86_feature_detected!("avx2") && crate::is_x86_feature_detected!("fma")
);

#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
register_backend!(
    avx512,
    crate::backend::x86::avx512::Avx512Software::new(),
    crate::is_x86_feature_detected!("avx512f") && crate::is_x86_feature_detected!("avx512bw") && crate::is_x86_feature_detected!("avx512dq")
);

#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
register_backend!(
    avx512_ex,
    crate::backend::x86::avx512::Avx512Native::new(),
    crate::is_x86_feature_detected!("avx512f")
        && crate::is_x86_feature_detected!("avx512bw")
        && crate::is_x86_feature_detected!("avx512dq")
        && crate::is_x86_feature_detected!("avx512bitalg")
        && crate::is_x86_feature_detected!("avx512cd")
        && crate::is_x86_feature_detected!("avx512vpopcntdq")
);

#[cfg(target_arch = "aarch64")]
register_backend!(neon, crate::backend::aarch64::neon::Neon, true);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
register_backend!(wasm32, crate::backend::wasm32::Wasm, true);

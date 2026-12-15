extern crate std;

use super::fallback::Scalar;
use crate::traits::{FloatSimd, IntegerSimd, MaskSimd};
use std::vec::Vec;

macro_rules! int_vec_helpers {
    ($ty:ident, $lanes:ident, $load:ident, $store:ident) => {
        fn $load<S: IntegerSimd>(simd: S, values: &[$ty]) -> S::$ty {
            simd.$load(values)
        }

        fn $store<S: IntegerSimd>(simd: S, value: S::$ty) -> Vec<$ty> {
            let mut out = std::vec![0 as $ty; S::$lanes];
            simd.$store(&mut out, value);
            out
        }
    };
}

macro_rules! float_vec_helpers {
    ($ty:ident, $lanes:ident, $load:ident, $store:ident) => {
        fn $load<S: FloatSimd>(simd: S, values: &[$ty]) -> S::$ty {
            simd.$load(values)
        }

        fn $store<S: FloatSimd>(simd: S, value: S::$ty) -> Vec<$ty> {
            let mut out = std::vec![0.0 as $ty; S::$lanes];
            simd.$store(&mut out, value);
            out
        }
    };
}

int_vec_helpers!(u8, b8_lanes, load_u8, store_u8);
int_vec_helpers!(i8, b8_lanes, load_i8, store_i8);
int_vec_helpers!(u16, b16_lanes, load_u16, store_u16);
int_vec_helpers!(i16, b16_lanes, load_i16, store_i16);
int_vec_helpers!(u32, b32_lanes, load_u32, store_u32);
int_vec_helpers!(i32, b32_lanes, load_i32, store_i32);
int_vec_helpers!(u64, b64_lanes, load_u64, store_u64);
int_vec_helpers!(i64, b64_lanes, load_i64, store_i64);

float_vec_helpers!(f32, f32_lanes, load_f32, store_f32);
float_vec_helpers!(f64, f64_lanes, load_f64, store_f64);

macro_rules! check_int_io {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $load:ident, $store:ident, $splat:ident) => {{
        let values: Vec<$ty> = (0..$s::$lanes).map(|i| i as $ty).collect();
        let vector = $load($simd, &values);
        assert_eq!($store($simd, vector), values);
        paste::paste! {
            let raw_vector = unsafe {
                $simd.[<load_unchecked_raw_ptr_ $ty>](values.as_ptr())
            };
            let mut raw_out = std::vec![0 as $ty; $s::$lanes];
            unsafe {
                $simd.[<store_unchecked_raw_ptr_ $ty>](
                    raw_out.as_mut_ptr(),
                    raw_vector,
                );
            }
            assert_eq!(raw_out, values);
        }
        assert_eq!(
            $store($simd, $simd.$splat(7 as $ty)),
            std::vec![7 as $ty; $s::$lanes]
        );
    }};
}

macro_rules! check_float_io {
    ($simd:expr, $s:ident, $ty:ident, $lanes:ident, $load:ident, $store:ident, $splat:ident) => {{
        let values: Vec<$ty> = (0..$s::$lanes).map(|i| i as $ty).collect();
        let vector = $load($simd, &values);
        assert_eq!($store($simd, vector), values);
        paste::paste! {
            let raw_vector = unsafe {
                $simd.[<load_unchecked_raw_ptr_ $ty>](values.as_ptr())
            };
            let mut raw_out = std::vec![0.0 as $ty; $s::$lanes];
            unsafe {
                $simd.[<store_unchecked_raw_ptr_ $ty>](
                    raw_out.as_mut_ptr(),
                    raw_vector,
                );
            }
            assert_eq!(raw_out, values);
        }
        assert_eq!(
            $store($simd, $simd.$splat(7.0)),
            std::vec![7.0; $s::$lanes]
        );
    }};
}

fn test_int_io<S: IntegerSimd>(simd: S) {
    check_int_io!(simd, S, u8, b8_lanes, load_u8, store_u8, splat_u8);
    check_int_io!(simd, S, i8, b8_lanes, load_i8, store_i8, splat_i8);
    check_int_io!(simd, S, u16, b16_lanes, load_u16, store_u16, splat_u16);
    check_int_io!(simd, S, i16, b16_lanes, load_i16, store_i16, splat_i16);
    check_int_io!(simd, S, u32, b32_lanes, load_u32, store_u32, splat_u32);
    check_int_io!(simd, S, i32, b32_lanes, load_i32, store_i32, splat_i32);
    check_int_io!(simd, S, u64, b64_lanes, load_u64, store_u64, splat_u64);
    check_int_io!(simd, S, i64, b64_lanes, load_i64, store_i64, splat_i64);
}

fn test_float_io<S: FloatSimd>(simd: S) {
    check_float_io!(simd, S, f32, f32_lanes, load_f32, store_f32, splat_f32);
    check_float_io!(simd, S, f64, f64_lanes, load_f64, store_f64, splat_f64);
}

fn test_int_bitwise<S: IntegerSimd>(simd: S) {
    let lanes = S::b8_lanes;
    let a = simd.splat_u8(0b1010_1010);
    let b = simd.splat_u8(0b0000_1111);

    assert_eq!(store_u8(simd, simd.bitand_u8(a, b)), std::vec![0b0000_1010; lanes]);
    assert_eq!(store_u8(simd, simd.bitor_u8(a, b)), std::vec![0b1010_1111; lanes]);
    assert_eq!(store_u8(simd, simd.bitxor_u8(a, b)), std::vec![0b1010_0101; lanes]);
    assert_eq!(store_u8(simd, simd.bitnot_u8(a)), std::vec![0b0101_0101; lanes]);
    assert_eq!(store_u8(simd, simd.bitandnot_u8(a, b)), std::vec![0b0000_0101; lanes]);
}

fn test_int_bitman<S: IntegerSimd>(simd: S) {
    let lanes = S::b8_lanes;

    let mut values = std::vec![0u8; lanes];
    for (i, value) in values.iter_mut().enumerate() {
        *value = if i < lanes / 2 { 0x00 } else { 0xFF };
    }

    let ones = store_u8(simd, simd.count_ones_u8(load_u8(simd, &values)));
    let leading = store_u8(simd, simd.leading_zeros_u8(load_u8(simd, &values)));

    for i in 0..lanes {
        assert_eq!(ones[i], if i < lanes / 2 { 0 } else { 8 });
        assert_eq!(leading[i], if i < lanes / 2 { 8 } else { 0 });
    }

    let mut trailing_values = std::vec![0u8; lanes];
    for (i, value) in trailing_values.iter_mut().enumerate() {
        *value = match i % 4 {
            0 => 0x00,
            1 => 0x01,
            2 => 0x80,
            _ => 0xFF,
        };
    }

    let trailing = store_u8(simd, simd.trailing_zeros_u8(load_u8(simd, &trailing_values)));

    for i in 0..lanes {
        assert_eq!(trailing[i], [8, 0, 7, 0][i % 4]);
    }

    let signed_values: Vec<i8> = (0..lanes).map(|i| if i < lanes / 2 { 0 } else { -1 }).collect();
    let signed_ones = store_i8(simd, simd.count_ones_i8(load_i8(simd, &signed_values)));

    for (i, value) in signed_ones.iter().enumerate() {
        assert_eq!(*value, if i < lanes / 2 { 0 } else { 8 });
    }

    let lanes64 = S::b64_lanes;
    let wide_values: Vec<u64> = (0..lanes64).map(|i| if i % 2 == 0 { 0 } else { u64::MAX }).collect();
    let wide_ones = store_u64(simd, simd.count_ones_u64(load_u64(simd, &wide_values)));

    for (i, value) in wide_ones.iter().enumerate() {
        assert_eq!(*value, if i % 2 == 0 { 0 } else { 64 });
    }
}

fn test_int_arithmetic<S: IntegerSimd>(simd: S) {
    let lanes = S::b8_lanes;
    let zero = simd.splat_u8(0);
    let one = simd.splat_u8(1);
    let max = simd.splat_u8(255);

    assert_eq!(store_u8(simd, simd.add_u8(max, one)), std::vec![0; lanes]);
    assert_eq!(store_u8(simd, simd.sub_u8(zero, one)), std::vec![255; lanes]);
    assert_eq!(store_u8(simd, simd.mul_u8(simd.splat_u8(200), simd.splat_u8(2))), std::vec![144; lanes]);
    assert_eq!(store_u8(simd, simd.min_u8(max, one)), std::vec![1; lanes]);
    assert_eq!(store_u8(simd, simd.max_u8(max, one)), std::vec![255; lanes]);
    assert_eq!(store_u8(simd, simd.saturating_add_u8(max, one)), std::vec![255; lanes]);
    assert_eq!(store_u8(simd, simd.saturating_sub_u8(zero, one)), std::vec![0; lanes]);

    let signed_max = simd.splat_i8(127);
    let signed_min = simd.splat_i8(-128);
    let signed_one = simd.splat_i8(1);

    assert_eq!(store_i8(simd, simd.add_i8(signed_max, signed_one)), std::vec![-128; lanes]);
    assert_eq!(store_i8(simd, simd.sub_i8(signed_min, signed_one)), std::vec![127; lanes]);
    assert_eq!(store_i8(simd, simd.mul_i8(simd.splat_i8(100), simd.splat_i8(2))), std::vec![-56; lanes]);
    assert_eq!(store_i8(simd, simd.abs_i8(signed_min)), std::vec![-128; lanes]);
    assert_eq!(store_i8(simd, simd.neg_i8(signed_min)), std::vec![-128; lanes]);
}

fn test_int_shift<S: IntegerSimd>(simd: S) {
    let lanes8 = S::b8_lanes;
    let lanes64 = S::b64_lanes;

    assert_eq!(store_u8(simd, simd.shl_u8(simd.splat_u8(0x81), 1)), std::vec![0x02; lanes8]);
    assert_eq!(store_u8(simd, simd.shr_u8(simd.splat_u8(0x81), 1)), std::vec![0x40; lanes8]);
    assert_eq!(store_u8(simd, simd.shl_u8(simd.splat_u8(0x81), 8)), std::vec![0; lanes8]);
    assert_eq!(store_u8(simd, simd.shr_u8(simd.splat_u8(0x81), 8)), std::vec![0; lanes8]);

    assert_eq!(store_i8(simd, simd.shr_i8(simd.splat_i8(-2), 1)), std::vec![-1; lanes8]);
    assert_eq!(store_i8(simd, simd.shr_i8(simd.splat_i8(-2), 8)), std::vec![-1; lanes8]);
    assert_eq!(store_i8(simd, simd.shl_i8(simd.splat_i8(1), 7)), std::vec![-128; lanes8]);

    assert_eq!(store_u8(simd, simd.shlv_u8(simd.splat_u8(1), simd.splat_u8(8))), std::vec![0; lanes8]);
    assert_eq!(store_u8(simd, simd.shrv_u8(simd.splat_u8(1), simd.splat_u8(8))), std::vec![0; lanes8]);

    assert_eq!(store_u64(simd, simd.shlv_u64(simd.splat_u64(1), simd.splat_u64(1))), std::vec![2; lanes64]);
    assert_eq!(store_u64(simd, simd.shlv_u64(simd.splat_u64(1), simd.splat_u64(1u64 << 32))), std::vec![0; lanes64]);
    assert_eq!(store_u64(simd, simd.shrv_u64(simd.splat_u64(1), simd.splat_u64(1u64 << 32))), std::vec![0; lanes64]);
    assert_eq!(store_i64(simd, simd.shrv_i64(simd.splat_i64(-2), simd.splat_i64(1))), std::vec![-1; S::b64_lanes]);
}

fn test_int_avg_round<S: IntegerSimd>(simd: S) {
    let lanes8 = S::b8_lanes;

    assert_eq!(store_u8(simd, simd.avg_round_u8(simd.splat_u8(1), simd.splat_u8(2))), std::vec![2; lanes8]);
    assert_eq!(store_u8(simd, simd.avg_round_u8(simd.splat_u8(255), simd.splat_u8(255))), std::vec![255; lanes8]);
    assert_eq!(store_i8(simd, simd.avg_round_i8(simd.splat_i8(-2), simd.splat_i8(-1))), std::vec![-1; lanes8]);
}

fn test_int_compare_select<S: IntegerSimd>(simd: S) {
    let lanes = S::b8_lanes;
    let mut a = std::vec![0u8; lanes];
    let mut b = std::vec![0u8; lanes];

    for i in 0..lanes {
        a[i] = i as u8;
        b[i] = if i < lanes / 2 { (i as u8) + 1 } else { i as u8 };
    }

    let av = load_u8(simd, &a);
    let bv = load_u8(simd, &b);

    assert!(simd.le_u8(av, bv).all());
    assert!(simd.eq_u8(av, av).all());
    assert!(simd.ne_u8(av, bv).any());

    let selected = store_u8(simd, simd.select_u8(simd.lt_u8(av, bv), simd.splat_u8(1), simd.splat_u8(0)));

    for (i, value) in selected.iter().enumerate() {
        assert_eq!(*value, if i < lanes / 2 { 1 } else { 0 });
    }
}

fn test_int_reduce<S: IntegerSimd>(simd: S) {
    let lanes = S::b8_lanes;

    assert_eq!(simd.reduce_sum_u8(simd.splat_u8(1)), lanes as u8);
    assert_eq!(simd.reduce_sum_u8(simd.splat_u8(255)), 255u8.wrapping_mul(lanes as u8));
    assert_eq!(simd.reduce_sum_i8(simd.splat_i8(-1)), 0i8.wrapping_sub(lanes as i8));

    let mut values = std::vec![5u8; lanes];
    values[0] = 10;
    values[1] = 3;

    assert_eq!(simd.reduce_min_u8(load_u8(simd, &values)), 3);
    assert_eq!(simd.reduce_max_u8(load_u8(simd, &values)), 10);

    let mut signed_values = std::vec![-5i8; lanes];
    signed_values[0] = -10;
    signed_values[1] = -3;

    assert_eq!(simd.reduce_min_i8(load_i8(simd, &signed_values)), -10);
    assert_eq!(simd.reduce_max_i8(load_i8(simd, &signed_values)), -3);

    let lanes64 = S::b64_lanes;
    assert_eq!(simd.reduce_sum_u64(simd.splat_u64(u64::MAX)), u64::MAX.wrapping_mul(lanes64 as u64));
}

fn test_int_lane_ops<S: IntegerSimd>(simd: S) {
    let value = simd.splat_u8(7);
    let value = simd.insert_u8::<0>(value, 42);
    let value = simd.insert_u8::<1>(value, 43);

    assert_eq!(simd.extract_u8::<0>(value), 42);
    assert_eq!(simd.extract_u8::<1>(value), 43);
    assert_eq!(simd.extract_u8::<2>(value), 7);

    let value = simd.splat_i64(-7);
    let value = simd.insert_i64::<0>(value, 42);

    assert_eq!(simd.extract_i64::<0>(value), 42);
    assert_eq!(simd.extract_i64::<1>(value), -7);
}

fn test_int_permute_shuffle<S: IntegerSimd>(simd: S) {
    let lanes = S::b8_lanes;
    let values: Vec<u8> = (0..lanes).map(|i| i as u8).collect();
    let mut indices: Vec<u8> = (0..lanes).map(|i| i as u8).collect();
    indices[0] = u8::MAX;

    let permuted = store_u8(simd, simd.permute_u8(load_u8(simd, &values), load_u8(simd, &indices)));

    assert_eq!(permuted[0], 0);
    for i in 1..lanes {
        assert_eq!(permuted[i], values[i]);
    }

    let lo: Vec<u8> = (0..lanes).map(|i| i as u8).collect();
    let hi: Vec<u8> = (0..lanes).map(|i| (i as u8).wrapping_add(100)).collect();
    let mut shuffle_indices = std::vec![u8::MAX; lanes];
    shuffle_indices[0] = 0;
    shuffle_indices[1] = lanes as u8;

    let shuffled = store_u8(simd, simd.shuffle_u8(load_u8(simd, &lo), load_u8(simd, &hi), load_u8(simd, &shuffle_indices)));

    assert_eq!(shuffled[0], 0);
    assert_eq!(shuffled[1], 100);
    for value in shuffled.iter().skip(2) {
        assert_eq!(*value, 0);
    }

    let lanes64 = S::b64_lanes;
    let values64: Vec<u64> = (0..lanes64).map(|i| i as u64).collect();
    let mut indices64: Vec<u64> = (0..lanes64).map(|i| i as u64).collect();
    indices64[0] = 1u64 << 32;

    let permuted64 = store_u64(simd, simd.permute_u64(load_u64(simd, &values64), load_u64(simd, &indices64)));

    assert_eq!(permuted64[0], 0);
    for i in 1..lanes64 {
        assert_eq!(permuted64[i], values64[i]);
    }
}

fn test_int_widen_narrow<S: IntegerSimd>(simd: S) {
    let lanes8 = S::b8_lanes;
    let lanes16 = S::b16_lanes;

    let values8: Vec<u8> = (0..lanes8).map(|i| i as u8).collect();
    let low = store_u16(simd, simd.widen_low_u8_to_u16(load_u8(simd, &values8)));
    let high = store_u16(simd, simd.widen_high_u8_to_u16(load_u8(simd, &values8)));

    assert_eq!(low, values8[..lanes16].iter().map(|&value| value as u16).collect::<Vec<_>>());
    assert_eq!(high, values8[lanes16..].iter().map(|&value| value as u16).collect::<Vec<_>>());

    let signed_values8: Vec<i8> = (0..lanes8).map(|i| (i as i8).wrapping_sub(lanes8 as i8 / 2)).collect();
    let signed_low = store_i16(simd, simd.widen_low_i8_to_i16(load_i8(simd, &signed_values8)));

    assert_eq!(signed_low, signed_values8[..lanes16].iter().map(|&value| value as i16).collect::<Vec<_>>());

    let mut lo16 = std::vec![0u16; lanes16];
    let mut hi16 = std::vec![0u16; lanes16];

    for i in 0..lanes16 {
        lo16[i] = if i % 2 == 0 { 255 } else { 256u16.saturating_add(i as u16) };
        hi16[i] = if i % 2 == 0 { 0 } else { u16::MAX };
    }

    let narrowed = store_u8(simd, simd.narrow_saturating_u16_to_u8(load_u16(simd, &lo16), load_u16(simd, &hi16)));

    for i in 0..lanes16 {
        assert_eq!(narrowed[i], lo16[i].min(255) as u8);
        assert_eq!(narrowed[i + lanes16], hi16[i].min(255) as u8);
    }

    let mut lo_i16 = std::vec![0i16; lanes16];
    let mut hi_i16 = std::vec![0i16; lanes16];

    for i in 0..lanes16 {
        lo_i16[i] = if i % 2 == 0 { -128 } else { 128i16.saturating_add(i as i16) };
        hi_i16[i] = if i % 2 == 0 { -129 } else { 127 };
    }

    let narrowed = store_i8(simd, simd.narrow_saturating_i16_to_i8(load_i16(simd, &lo_i16), load_i16(simd, &hi_i16)));

    for i in 0..lanes16 {
        assert_eq!(narrowed[i], lo_i16[i].clamp(i8::MIN as i16, i8::MAX as i16) as i8);
        assert_eq!(narrowed[i + lanes16], hi_i16[i].clamp(i8::MIN as i16, i8::MAX as i16) as i8);
    }
}

fn test_float_arithmetic<S: FloatSimd>(simd: S) {
    let lanes32 = S::f32_lanes;
    let values: Vec<f32> = (1..=lanes32).map(|i| i as f32).collect();
    let a = load_f32(simd, &values);
    let b = load_f32(simd, &values);

    assert_eq!(store_f32(simd, simd.add_f32(a, b)), values.iter().map(|value| value + value).collect::<Vec<_>>());
    assert_eq!(store_f32(simd, simd.sub_f32(a, b)), std::vec![0.0; lanes32]);
    assert_eq!(store_f32(simd, simd.mul_f32(a, b)), values.iter().map(|value| value * value).collect::<Vec<_>>());
    assert_eq!(store_f32(simd, simd.div_f32(a, b)), std::vec![1.0; lanes32]);
    assert_eq!(store_f32(simd, simd.min_f32(a, b)), values);
    assert_eq!(store_f32(simd, simd.max_f32(a, b)), values);

    let negatives: Vec<f32> = values.iter().map(|value| -value).collect();
    assert_eq!(store_f32(simd, simd.abs_f32(load_f32(simd, &negatives))), values);
    assert_eq!(store_f32(simd, simd.neg_f32(a)), negatives);

    let squares: Vec<f32> = (1..=lanes32).map(|i| (i * i) as f32).collect();
    assert_eq!(store_f32(simd, simd.sqrt_f32(load_f32(simd, &squares))), values);

    let lanes64 = S::f64_lanes;
    let values64: Vec<f64> = (1..=lanes64).map(|i| i as f64).collect();
    let a64 = load_f64(simd, &values64);
    let b64 = load_f64(simd, &values64);

    assert_eq!(store_f64(simd, simd.add_f64(a64, b64)), values64.iter().map(|value| value + value).collect::<Vec<_>>());

    let squares64: Vec<f64> = (1..=lanes64).map(|i| (i * i) as f64).collect();
    assert_eq!(store_f64(simd, simd.sqrt_f64(load_f64(simd, &squares64))), values64);
}

fn test_float_bitwise<S: FloatSimd>(simd: S) {
    let lanes = S::f32_lanes;
    let values: Vec<f32> = (1..=lanes).map(|i| i as f32).collect();
    let a = load_f32(simd, &values);

    let not_twice = simd.bitnot_f32(simd.bitnot_f32(a));
    assert_eq!(
        store_f32(simd, not_twice).iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        store_f32(simd, simd.bitand_f32(a, a)).iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        store_f32(simd, simd.bitor_f32(a, a)).iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
    );
    assert!(store_f32(simd, simd.bitxor_f32(a, a)).iter().all(|value| value.to_bits() == 0));
    assert!(store_f32(simd, simd.bitandnot_f32(a, a)).iter().all(|value| value.to_bits() == 0));
}

fn test_float_fma<S: FloatSimd>(simd: S) {
    let lanes = S::f32_lanes;
    let x = simd.splat_f32(2.0);
    let y = simd.splat_f32(3.0);
    let z = simd.splat_f32(4.0);

    assert_eq!(store_f32(simd, simd.mul_add_f32(x, y, z)), std::vec![10.0; lanes]);
    assert_eq!(store_f32(simd, simd.mul_sub_f32(x, y, z)), std::vec![2.0; lanes]);
    assert_eq!(store_f32(simd, simd.nmul_add_f32(x, y, z)), std::vec![-2.0; lanes]);
    assert_eq!(store_f32(simd, simd.nmul_sub_f32(x, y, z)), std::vec![-10.0; lanes]);
}

fn test_float_reduce<S: FloatSimd>(simd: S) {
    let lanes = S::f32_lanes;
    let values: Vec<f32> = (1..=lanes).map(|i| i as f32).collect();
    let a = load_f32(simd, &values);

    assert_eq!(simd.reduce_sum_f32(a), values.iter().sum::<f32>());
    assert_eq!(simd.reduce_min_f32(a), 1.0);
    assert_eq!(simd.reduce_max_f32(a), lanes as f32);
}

fn test_float_compare_select<S: FloatSimd>(simd: S) {
    let lanes = S::f32_lanes;
    let values: Vec<f32> = (0..lanes).map(|i| i as f32).collect();
    let lowered: Vec<f32> = (0..lanes).map(|i| if i < lanes / 2 { (i as f32) - 1.0 } else { i as f32 }).collect();

    let a = load_f32(simd, &values);
    let b = load_f32(simd, &lowered);

    assert!(simd.eq_f32(a, a).all());
    assert!(simd.lt_f32(a, simd.add_f32(a, simd.splat_f32(1.0))).all());
    assert!(simd.gt_f32(a, b).any());

    let selected = store_f32(simd, simd.select_f32(simd.gt_f32(a, b), simd.splat_f32(1.0), simd.splat_f32(0.0)));

    for (i, value) in selected.iter().enumerate() {
        assert_eq!(*value, if i < lanes / 2 { 1.0 } else { 0.0 });
    }
}

fn test_float_lane_ops<S: FloatSimd>(simd: S) {
    let value = simd.splat_f32(1.5);
    let value = simd.insert_f32::<0>(value, 2.5);

    assert_eq!(simd.extract_f32::<0>(value), 2.5);
    assert_eq!(simd.extract_f32::<1>(value), 1.5);

    let value = simd.splat_f64(-7.5);
    let value = simd.insert_f64::<0>(value, 42.5);

    assert_eq!(simd.extract_f64::<0>(value), 42.5);
    assert_eq!(simd.extract_f64::<1>(value), -7.5);
}

macro_rules! backend_tests {
    ($name:ident, $backend:expr) => {
        backend_tests!($name, $backend, true);
    };

    ($name:ident, $backend:expr, $enabled:expr) => {
        mod $name {
            use super::*;

            #[test]
            fn int_load_store_splat() {
                if $enabled {
                    test_int_io($backend);
                }
            }

            #[test]
            fn float_load_store_splat() {
                if $enabled {
                    test_float_io($backend);
                }
            }

            #[test]
            fn int_bitand_bitor_bitxor_bitnot_bitandnot() {
                if $enabled {
                    test_int_bitwise($backend);
                }
            }

            #[test]
            fn int_count_ones_leading_zeros_trailing_zeros() {
                if $enabled {
                    test_int_bitman($backend);
                }
            }

            #[test]
            fn int_add_sub_mul_abs_neg_min_max_saturating() {
                if $enabled {
                    test_int_arithmetic($backend);
                }
            }

            #[test]
            fn int_shl_shr_shlv_shrv() {
                if $enabled {
                    test_int_shift($backend);
                }
            }

            #[test]
            fn int_avg_round() {
                if $enabled {
                    test_int_avg_round($backend);
                }
            }

            #[test]
            fn int_compare_select() {
                if $enabled {
                    test_int_compare_select($backend);
                }
            }

            #[test]
            fn int_reduce_sum_min_max() {
                if $enabled {
                    test_int_reduce($backend);
                }
            }

            #[test]
            fn int_extract_insert() {
                if $enabled {
                    test_int_lane_ops($backend);
                }
            }

            #[test]
            fn int_permute_shuffle() {
                if $enabled {
                    test_int_permute_shuffle($backend);
                }
            }

            #[test]
            fn int_widen_narrow() {
                if $enabled {
                    test_int_widen_narrow($backend);
                }
            }

            #[test]
            fn float_add_sub_mul_div_min_max_abs_neg_sqrt() {
                if $enabled {
                    test_float_arithmetic($backend);
                }
            }

            #[test]
            fn float_bitand_bitor_bitxor_bitnot_bitandnot() {
                if $enabled {
                    test_float_bitwise($backend);
                }
            }

            #[test]
            fn float_mul_add_mul_sub_nmul_add_nmul_sub() {
                if $enabled {
                    test_float_fma($backend);
                }
            }

            #[test]
            fn float_reduce_sum_min_max() {
                if $enabled {
                    test_float_reduce($backend);
                }
            }

            #[test]
            fn float_compare_select() {
                if $enabled {
                    test_float_compare_select($backend);
                }
            }

            #[test]
            fn float_extract_insert() {
                if $enabled {
                    test_float_lane_ops($backend);
                }
            }
        }
    };
}

backend_tests!(scalar_fallback, Scalar);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
backend_tests!(sse2, crate::backend::x86::sse2::Sse2, crate::is_x86_feature_detected!("sse2"));

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
backend_tests!(
    sse4_1,
    crate::backend::x86::sse4_1::Sse4_1,
    crate::is_x86_feature_detected!("sse2") && crate::is_x86_feature_detected!("sse4.1")
);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
backend_tests!(
    avx2_fma,
    crate::backend::x86::avx2::Avx2Fma,
    crate::is_x86_feature_detected!("avx2") && crate::is_x86_feature_detected!("fma")
);

#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
backend_tests!(
    avx512,
    crate::backend::x86::avx512::Avx512Software::new(),
    crate::is_x86_feature_detected!("avx512f") && crate::is_x86_feature_detected!("avx512bw") && crate::is_x86_feature_detected!("avx512dq")
);

#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
backend_tests!(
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
backend_tests!(neon, crate::backend::aarch64::neon::Neon);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
backend_tests!(wasm32, crate::backend::wasm32::Wasm);

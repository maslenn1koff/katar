#![cfg_attr(not(target_feature = "simd128"), allow(dead_code))]

macro_rules! define_scalar_masked_io {
    ($ty:ident, $lanes:expr, $mask:ident) => {
        paste::paste! {
            #[inline(always)]
            unsafe fn [<load_masked_unchecked_raw_ptr_ $ty>](self, src: *const $ty, mask: Self::$mask) -> Self::$ty {
                let bits = mask.to_bits();
                #[repr(align(16))]
                struct Aligned<T>(T);
                let mut buffer = Aligned([0 as $ty; $lanes]);
                let mut lane = 0;
                while lane < $lanes {
                    if (bits >> lane) & 1 != 0 {
                        unsafe { buffer.0[lane] = *src.add(lane); }
                    }
                    lane += 1;
                }
                unsafe { self.[<load_unchecked_raw_ptr_ $ty>](buffer.0.as_ptr()) }
            }

            #[inline(always)]
            unsafe fn [<store_masked_unchecked_raw_ptr_ $ty>](self, dst: *mut $ty, value: Self::$ty, mask: Self::$mask) {
                let bits = mask.to_bits();
                #[repr(align(16))]
                struct Aligned<T>(T);
                let mut buffer = Aligned([0 as $ty; $lanes]);
                unsafe { self.[<store_unchecked_raw_ptr_ $ty>](buffer.0.as_mut_ptr(), value); }
                let mut lane = 0;
                while lane < $lanes {
                    if (bits >> lane) & 1 != 0 {
                        unsafe { *dst.add(lane) = buffer.0[lane]; }
                    }
                    lane += 1;
                }
            }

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
        }
    };
}

use crate::traits::{FloatSimd, IntegerSimd, MaskSimd, Simd};
use core::arch::wasm32::*;

#[derive(Copy, Clone)]
pub struct WasmMaskF32(v128);

impl MaskSimd for WasmMaskF32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(i32x4_splat(if v { -1 } else { 0 }))
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }

    #[inline(always)]
    fn all(self) -> bool {
        i32x4_all_true(self.0)
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        let bytes: [u8; 16] = unsafe { core::mem::transmute(self.0) };
        let mut bits = 0u64;
        for i in 0..4 {
            if bytes[i * 4] != 0 {
                bits |= 1u64 << i;
            }
        }
        bits
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        let mut bytes = [0u8; 16];
        for i in 0..4 {
            if ((bits >> i) & 1) != 0 {
                for j in 0..4 {
                    bytes[i * 4 + j] = 0xFF;
                }
            }
        }
        Self(unsafe { core::mem::transmute(bytes) })
    }
}

#[derive(Copy, Clone)]
pub struct WasmMaskF64(v128);

impl MaskSimd for WasmMaskF64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(i64x2_splat(if v { -1 } else { 0 }))
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }

    #[inline(always)]
    fn all(self) -> bool {
        i64x2_all_true(self.0)
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        let bytes: [u8; 16] = unsafe { core::mem::transmute(self.0) };
        let mut bits = 0u64;
        for i in 0..2 {
            if bytes[i * 8] != 0 {
                bits |= 1u64 << i;
            }
        }
        bits
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        let mut bytes = [0u8; 16];
        for i in 0..2 {
            if ((bits >> i) & 1) != 0 {
                for j in 0..8 {
                    bytes[i * 8 + j] = 0xFF;
                }
            }
        }
        Self(unsafe { core::mem::transmute(bytes) })
    }
}

#[derive(Copy, Clone)]
pub struct WasmMaskI8(v128);

impl MaskSimd for WasmMaskI8 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(i8x16_splat(if v { -1 } else { 0 }))
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }

    #[inline(always)]
    fn all(self) -> bool {
        i8x16_all_true(self.0)
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        let bytes: [u8; 16] = unsafe { core::mem::transmute(self.0) };
        let mut bits = 0u64;
        for i in 0..16 {
            if bytes[i * 1] != 0 {
                bits |= 1u64 << i;
            }
        }
        bits
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        let mut bytes = [0u8; 16];
        for i in 0..16 {
            if ((bits >> i) & 1) != 0 {
                for j in 0..1 {
                    bytes[i * 1 + j] = 0xFF;
                }
            }
        }
        Self(unsafe { core::mem::transmute(bytes) })
    }
}

#[derive(Copy, Clone)]
pub struct WasmMaskI16(v128);

impl MaskSimd for WasmMaskI16 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(i16x8_splat(if v { -1 } else { 0 }))
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }

    #[inline(always)]
    fn all(self) -> bool {
        i16x8_all_true(self.0)
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        let bytes: [u8; 16] = unsafe { core::mem::transmute(self.0) };
        let mut bits = 0u64;
        for i in 0..8 {
            if bytes[i * 2] != 0 {
                bits |= 1u64 << i;
            }
        }
        bits
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        let mut bytes = [0u8; 16];
        for i in 0..8 {
            if ((bits >> i) & 1) != 0 {
                for j in 0..2 {
                    bytes[i * 2 + j] = 0xFF;
                }
            }
        }
        Self(unsafe { core::mem::transmute(bytes) })
    }
}

#[derive(Copy, Clone)]
pub struct WasmMaskI32(v128);

impl MaskSimd for WasmMaskI32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(i32x4_splat(if v { -1 } else { 0 }))
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }

    #[inline(always)]
    fn all(self) -> bool {
        i32x4_all_true(self.0)
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        let bytes: [u8; 16] = unsafe { core::mem::transmute(self.0) };
        let mut bits = 0u64;
        for i in 0..4 {
            if bytes[i * 4] != 0 {
                bits |= 1u64 << i;
            }
        }
        bits
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        let mut bytes = [0u8; 16];
        for i in 0..4 {
            if ((bits >> i) & 1) != 0 {
                for j in 0..4 {
                    bytes[i * 4 + j] = 0xFF;
                }
            }
        }
        Self(unsafe { core::mem::transmute(bytes) })
    }
}

#[derive(Copy, Clone)]
pub struct WasmMaskI64(v128);

impl MaskSimd for WasmMaskI64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(i64x2_splat(if v { -1 } else { 0 }))
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(v128_or(self.0, other.0))
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(v128_and(self.0, other.0))
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(v128_xor(self.0, other.0))
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }

    #[inline(always)]
    fn all(self) -> bool {
        i64x2_all_true(self.0)
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        let bytes: [u8; 16] = unsafe { core::mem::transmute(self.0) };
        let mut bits = 0u64;
        for i in 0..2 {
            if bytes[i * 8] != 0 {
                bits |= 1u64 << i;
            }
        }
        bits
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        let mut bytes = [0u8; 16];
        for i in 0..2 {
            if ((bits >> i) & 1) != 0 {
                for j in 0..8 {
                    bytes[i * 8 + j] = 0xFF;
                }
            }
        }
        Self(unsafe { core::mem::transmute(bytes) })
    }
}

#[derive(Clone, Copy)]
pub struct Wasm;

impl Simd for Wasm {}

impl FloatSimd for Wasm {
    type f32 = v128;
    type f64 = v128;

    type mf32 = WasmMaskF32;
    type mf64 = WasmMaskF64;

    const f32_lanes: usize = 4;
    const f64_lanes: usize = 2;

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f32(self, src: *const f32) -> Self::f32 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f64(self, src: *const f64) -> Self::f64 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f32(self, dst: *mut f32, value: Self::f32) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f64(self, dst: *mut f64, value: Self::f64) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    define_scalar_masked_io!(f32, 4, mf32);
    define_scalar_masked_io!(f64, 2, mf64);

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::f32 {
        f32x4_splat(value)
    }

    #[inline(always)]
    fn splat_f64(self, value: f64) -> Self::f64 {
        f64x2_splat(value)
    }

    #[inline(always)]
    fn load_f32(self, src: &[f32]) -> Self::f32 {
        assert!(src.len() >= Self::f32_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_f64(self, src: &[f64]) -> Self::f64 {
        assert!(src.len() >= Self::f64_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn store_f32(self, dst: &mut [f32], value: Self::f32) {
        assert!(dst.len() >= Self::f32_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_f64(self, dst: &mut [f64], value: Self::f64) {
        assert!(dst.len() >= Self::f64_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_f32(self, src: &[f32]) -> Self::f32 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_f64(self, src: &[f64]) -> Self::f64 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f32(self, dst: &mut [f32], value: Self::f32) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f64(self, dst: &mut [f64], value: Self::f64) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn abs_f32(self, a: Self::f32) -> Self::f32 {
        f32x4_abs(a)
    }

    #[inline(always)]
    fn abs_f64(self, a: Self::f64) -> Self::f64 {
        f64x2_abs(a)
    }

    #[inline(always)]
    fn neg_f32(self, a: Self::f32) -> Self::f32 {
        f32x4_neg(a)
    }

    #[inline(always)]
    fn neg_f64(self, a: Self::f64) -> Self::f64 {
        f64x2_neg(a)
    }

    #[inline(always)]
    fn sqrt_f32(self, a: Self::f32) -> Self::f32 {
        f32x4_sqrt(a)
    }

    #[inline(always)]
    fn sqrt_f64(self, a: Self::f64) -> Self::f64 {
        f64x2_sqrt(a)
    }

    #[inline(always)]
    fn add_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        f32x4_add(a, b)
    }

    #[inline(always)]
    fn add_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        f64x2_add(a, b)
    }

    #[inline(always)]
    fn sub_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        f32x4_sub(a, b)
    }

    #[inline(always)]
    fn sub_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        f64x2_sub(a, b)
    }

    #[inline(always)]
    fn mul_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        f32x4_mul(a, b)
    }

    #[inline(always)]
    fn mul_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        f64x2_mul(a, b)
    }

    #[inline(always)]
    fn div_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        f32x4_div(a, b)
    }

    #[inline(always)]
    fn div_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        f64x2_div(a, b)
    }

    #[inline(always)]
    fn min_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        f32x4_min(a, b)
    }

    #[inline(always)]
    fn min_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        f64x2_min(a, b)
    }

    #[inline(always)]
    fn max_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        f32x4_max(a, b)
    }

    #[inline(always)]
    fn max_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        f64x2_max(a, b)
    }

    #[inline(always)]
    fn bitnot_f32(self, a: Self::f32) -> Self::f32 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_f64(self, a: Self::f64) -> Self::f64 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitand_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitand_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitxor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn bitandnot_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn mul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        f32x4_add(f32x4_mul(a, b), c)
    }

    #[inline(always)]
    fn mul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        f64x2_add(f64x2_mul(a, b), c)
    }

    #[inline(always)]
    fn mul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        f32x4_sub(f32x4_mul(a, b), c)
    }

    #[inline(always)]
    fn mul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        f64x2_sub(f64x2_mul(a, b), c)
    }

    #[inline(always)]
    fn nmul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        f32x4_sub(c, f32x4_mul(a, b))
    }

    #[inline(always)]
    fn nmul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        f64x2_sub(c, f64x2_mul(a, b))
    }

    #[inline(always)]
    fn nmul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        f32x4_sub(f32x4_neg(f32x4_mul(a, b)), c)
    }

    #[inline(always)]
    fn nmul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        f64x2_sub(f64x2_neg(f64x2_mul(a, b)), c)
    }

    #[inline(always)]
    fn reduce_sum_f32(self, a: Self::f32) -> f32 {
        let mut data = [0.0f32; 4];
        self.store_f32(&mut data, a);
        data.into_iter().sum()
    }

    #[inline(always)]
    fn reduce_sum_f64(self, a: Self::f64) -> f64 {
        let mut data = [0.0f64; 2];
        self.store_f64(&mut data, a);
        data.into_iter().sum()
    }

    #[inline(always)]
    fn reduce_max_f32(self, a: Self::f32) -> f32 {
        let mut data = [0.0f32; 4];
        self.store_f32(&mut data, a);
        data.into_iter().reduce(|a, b| a.max(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_max_f64(self, a: Self::f64) -> f64 {
        let mut data = [0.0f64; 2];
        self.store_f64(&mut data, a);
        data.into_iter().reduce(|a, b| a.max(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_min_f32(self, a: Self::f32) -> f32 {
        let mut data = [0.0f32; 4];
        self.store_f32(&mut data, a);
        data.into_iter().reduce(|a, b| a.min(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_min_f64(self, a: Self::f64) -> f64 {
        let mut data = [0.0f64; 2];
        self.store_f64(&mut data, a);
        data.into_iter().reduce(|a, b| a.min(b)).unwrap()
    }

    #[inline(always)]
    fn eq_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        WasmMaskF32(f32x4_eq(a, b))
    }

    #[inline(always)]
    fn eq_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        WasmMaskF64(f64x2_eq(a, b))
    }

    #[inline(always)]
    fn ne_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        WasmMaskF32(f32x4_ne(a, b))
    }

    #[inline(always)]
    fn ne_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        WasmMaskF64(f64x2_ne(a, b))
    }

    #[inline(always)]
    fn lt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        WasmMaskF32(f32x4_lt(a, b))
    }

    #[inline(always)]
    fn lt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        WasmMaskF64(f64x2_lt(a, b))
    }

    #[inline(always)]
    fn le_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        WasmMaskF32(f32x4_le(a, b))
    }

    #[inline(always)]
    fn le_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        WasmMaskF64(f64x2_le(a, b))
    }

    #[inline(always)]
    fn gt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        WasmMaskF32(f32x4_gt(a, b))
    }

    #[inline(always)]
    fn gt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        WasmMaskF64(f64x2_gt(a, b))
    }

    #[inline(always)]
    fn ge_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        WasmMaskF32(f32x4_ge(a, b))
    }

    #[inline(always)]
    fn ge_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        WasmMaskF64(f64x2_ge(a, b))
    }

    #[inline(always)]
    fn select_f32(self, mask: Self::mf32, a: Self::f32, b: Self::f32) -> Self::f32 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_f64(self, mask: Self::mf64, a: Self::f64, b: Self::f64) -> Self::f64 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn extract_f32<const LANE: usize>(self, v: Self::f32) -> f32 {
        assert!(LANE < 4);
        f32x4_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_f32<const LANE: usize>(self, v: Self::f32, x: f32) -> Self::f32 {
        assert!(LANE < 4);
        f32x4_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_f64<const LANE: usize>(self, v: Self::f64) -> f64 {
        assert!(LANE < 2);
        f64x2_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_f64<const LANE: usize>(self, v: Self::f64, x: f64) -> Self::f64 {
        assert!(LANE < 2);
        f64x2_replace_lane::<LANE>(v, x)
    }
}

impl IntegerSimd for Wasm {
    type u8 = v128;
    type i8 = v128;
    type u16 = v128;
    type i16 = v128;
    type u32 = v128;
    type i32 = v128;
    type u64 = v128;
    type i64 = v128;

    type m8 = WasmMaskI8;
    type m16 = WasmMaskI16;
    type m32 = WasmMaskI32;
    type m64 = WasmMaskI64;

    const i8_lanes: usize = 16;
    const i16_lanes: usize = 8;
    const i32_lanes: usize = 4;
    const i64_lanes: usize = 2;

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u8(self, src: *const u8) -> Self::u8 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i8(self, src: *const i8) -> Self::i8 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u16(self, src: *const u16) -> Self::u16 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i16(self, src: *const i16) -> Self::i16 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u32(self, src: *const u32) -> Self::u32 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i32(self, src: *const i32) -> Self::i32 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u64(self, src: *const u64) -> Self::u64 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i64(self, src: *const i64) -> Self::i64 {
        unsafe { v128_load(src as *const v128) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u8(self, dst: *mut u8, value: Self::u8) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i8(self, dst: *mut i8, value: Self::i8) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u16(self, dst: *mut u16, value: Self::u16) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i16(self, dst: *mut i16, value: Self::i16) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u32(self, dst: *mut u32, value: Self::u32) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i32(self, dst: *mut i32, value: Self::i32) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u64(self, dst: *mut u64, value: Self::u64) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i64(self, dst: *mut i64, value: Self::i64) {
        unsafe { v128_store(dst as *mut v128, value) }
    }

    define_scalar_masked_io!(u8, 16, m8);
    define_scalar_masked_io!(i8, 16, m8);
    define_scalar_masked_io!(u16, 8, m16);
    define_scalar_masked_io!(i16, 8, m16);
    define_scalar_masked_io!(u32, 4, m32);
    define_scalar_masked_io!(i32, 4, m32);
    define_scalar_masked_io!(u64, 2, m64);
    define_scalar_masked_io!(i64, 2, m64);

    #[inline(always)]
    fn splat_u8(self, value: u8) -> Self::u8 {
        u8x16_splat(value)
    }

    #[inline(always)]
    fn splat_i8(self, value: i8) -> Self::i8 {
        i8x16_splat(value)
    }

    #[inline(always)]
    fn splat_u16(self, value: u16) -> Self::u16 {
        u16x8_splat(value)
    }

    #[inline(always)]
    fn splat_i16(self, value: i16) -> Self::i16 {
        i16x8_splat(value)
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::u32 {
        u32x4_splat(value)
    }

    #[inline(always)]
    fn splat_i32(self, value: i32) -> Self::i32 {
        i32x4_splat(value)
    }

    #[inline(always)]
    fn splat_u64(self, value: u64) -> Self::u64 {
        u64x2_splat(value)
    }

    #[inline(always)]
    fn splat_i64(self, value: i64) -> Self::i64 {
        i64x2_splat(value)
    }

    #[inline(always)]
    fn load_u8(self, src: &[u8]) -> Self::u8 {
        assert!(src.len() >= Self::i8_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_i8(self, src: &[i8]) -> Self::i8 {
        assert!(src.len() >= Self::i8_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_u16(self, src: &[u16]) -> Self::u16 {
        assert!(src.len() >= Self::i16_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_i16(self, src: &[i16]) -> Self::i16 {
        assert!(src.len() >= Self::i16_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_u32(self, src: &[u32]) -> Self::u32 {
        assert!(src.len() >= Self::i32_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_i32(self, src: &[i32]) -> Self::i32 {
        assert!(src.len() >= Self::i32_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_u64(self, src: &[u64]) -> Self::u64 {
        assert!(src.len() >= Self::i64_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn load_i64(self, src: &[i64]) -> Self::i64 {
        assert!(src.len() >= Self::i64_lanes);
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    fn store_u8(self, dst: &mut [u8], value: Self::u8) {
        assert!(dst.len() >= Self::i8_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_i8(self, dst: &mut [i8], value: Self::i8) {
        assert!(dst.len() >= Self::i8_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_u16(self, dst: &mut [u16], value: Self::u16) {
        assert!(dst.len() >= Self::i16_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_i16(self, dst: &mut [i16], value: Self::i16) {
        assert!(dst.len() >= Self::i16_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_u32(self, dst: &mut [u32], value: Self::u32) {
        assert!(dst.len() >= Self::i32_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_i32(self, dst: &mut [i32], value: Self::i32) {
        assert!(dst.len() >= Self::i32_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_u64(self, dst: &mut [u64], value: Self::u64) {
        assert!(dst.len() >= Self::i64_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn store_i64(self, dst: &mut [i64], value: Self::i64) {
        assert!(dst.len() >= Self::i64_lanes);
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u8(self, src: &[u8]) -> Self::u8 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i8(self, src: &[i8]) -> Self::i8 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u16(self, src: &[u16]) -> Self::u16 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i16(self, src: &[i16]) -> Self::i16 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u32(self, src: &[u32]) -> Self::u32 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i32(self, src: &[i32]) -> Self::i32 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u64(self, src: &[u64]) -> Self::u64 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i64(self, src: &[i64]) -> Self::i64 {
        unsafe { v128_load(src.as_ptr() as *const v128) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u8(self, dst: &mut [u8], value: Self::u8) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i8(self, dst: &mut [i8], value: Self::i8) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u16(self, dst: &mut [u16], value: Self::u16) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i16(self, dst: &mut [i16], value: Self::i16) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u32(self, dst: &mut [u32], value: Self::u32) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i32(self, dst: &mut [i32], value: Self::i32) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u64(self, dst: &mut [u64], value: Self::u64) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i64(self, dst: &mut [i64], value: Self::i64) {
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, value) }
    }

    #[inline(always)]
    fn count_ones_u8(self, a: Self::u8) -> Self::u8 {
        i8x16_popcnt(a)
    }

    #[inline(always)]
    fn count_ones_i8(self, a: Self::i8) -> Self::i8 {
        i8x16_popcnt(a)
    }

    #[inline(always)]
    fn count_ones_u16(self, a: Self::u16) -> Self::u16 {
        i16x8_extadd_pairwise_u8x16(i8x16_popcnt(a))
    }

    #[inline(always)]
    fn count_ones_i16(self, a: Self::i16) -> Self::i16 {
        self.count_ones_u16(a)
    }

    #[inline(always)]
    fn count_ones_u32(self, a: Self::u32) -> Self::u32 {
        i32x4_extadd_pairwise_u16x8(i16x8_extadd_pairwise_u8x16(i8x16_popcnt(a)))
    }

    #[inline(always)]
    fn count_ones_i32(self, a: Self::i32) -> Self::i32 {
        self.count_ones_u32(a)
    }

    #[inline(always)]
    fn count_ones_u64(self, a: Self::u64) -> Self::u64 {
        let mut x = self.sub_u64(a, self.bitand_u64(self.shr_u64(a, 1), self.splat_u64(0x5555_5555_5555_5555)));
        x = self.add_u64(
            self.bitand_u64(x, self.splat_u64(0x3333_3333_3333_3333)),
            self.bitand_u64(self.shr_u64(x, 2), self.splat_u64(0x3333_3333_3333_3333)),
        );
        x = self.bitand_u64(self.add_u64(x, self.shr_u64(x, 4)), self.splat_u64(0x0f0f_0f0f_0f0f_0f0f));
        x = self.add_u64(x, self.shr_u64(x, 8));
        x = self.add_u64(x, self.shr_u64(x, 16));
        x = self.add_u64(x, self.shr_u64(x, 32));
        self.bitand_u64(x, self.splat_u64(0x7f))
    }

    #[inline(always)]
    fn count_ones_i64(self, a: Self::i64) -> Self::i64 {
        self.count_ones_u64(a)
    }

    #[inline(always)]
    fn leading_zeros_u8(self, a: Self::u8) -> Self::u8 {
        let zero = self.splat_u8(0);
        let mut x = a;
        let mut count = zero;

        let mask = self.le_u8(x, self.splat_u8(0x0F));
        count = self.add_u8(count, self.select_u8(mask, self.splat_u8(4), zero));
        x = self.select_u8(mask, self.shl_u8(x, 4), x);
        let mask = self.le_u8(x, self.splat_u8(0x3F));
        count = self.add_u8(count, self.select_u8(mask, self.splat_u8(2), zero));
        x = self.select_u8(mask, self.shl_u8(x, 2), x);
        let mask = self.le_u8(x, self.splat_u8(0x7F));
        count = self.add_u8(count, self.select_u8(mask, self.splat_u8(1), zero));
        self.select_u8(self.eq_u8(a, zero), self.splat_u8(8), count)
    }

    #[inline(always)]
    fn leading_zeros_i8(self, a: Self::i8) -> Self::i8 {
        self.leading_zeros_u8(a)
    }

    #[inline(always)]
    fn leading_zeros_u16(self, a: Self::u16) -> Self::u16 {
        let zero = self.splat_u16(0);
        let mut x = a;
        let mut count = zero;

        let mask = self.le_u16(x, self.splat_u16(0x00FF));
        count = self.add_u16(count, self.select_u16(mask, self.splat_u16(8), zero));
        x = self.select_u16(mask, self.shl_u16(x, 8), x);
        let mask = self.le_u16(x, self.splat_u16(0x0FFF));
        count = self.add_u16(count, self.select_u16(mask, self.splat_u16(4), zero));
        x = self.select_u16(mask, self.shl_u16(x, 4), x);
        let mask = self.le_u16(x, self.splat_u16(0x3FFF));
        count = self.add_u16(count, self.select_u16(mask, self.splat_u16(2), zero));
        x = self.select_u16(mask, self.shl_u16(x, 2), x);
        let mask = self.le_u16(x, self.splat_u16(0x7FFF));
        count = self.add_u16(count, self.select_u16(mask, self.splat_u16(1), zero));
        self.select_u16(self.eq_u16(a, zero), self.splat_u16(16), count)
    }

    #[inline(always)]
    fn leading_zeros_i16(self, a: Self::i16) -> Self::i16 {
        self.leading_zeros_u16(a)
    }

    #[inline(always)]
    fn leading_zeros_u32(self, a: Self::u32) -> Self::u32 {
        let zero = self.splat_u32(0);
        let mut x = a;
        let mut count = zero;

        let mask = self.le_u32(x, self.splat_u32(0x0000_ffff));
        count = self.add_u32(count, self.select_u32(mask, self.splat_u32(16), zero));
        x = self.select_u32(mask, self.shl_u32(x, 16), x);
        let mask = self.le_u32(x, self.splat_u32(0x00ff_ffff));
        count = self.add_u32(count, self.select_u32(mask, self.splat_u32(8), zero));
        x = self.select_u32(mask, self.shl_u32(x, 8), x);
        let mask = self.le_u32(x, self.splat_u32(0x0fff_ffff));
        count = self.add_u32(count, self.select_u32(mask, self.splat_u32(4), zero));
        x = self.select_u32(mask, self.shl_u32(x, 4), x);
        let mask = self.le_u32(x, self.splat_u32(0x3fff_ffff));
        count = self.add_u32(count, self.select_u32(mask, self.splat_u32(2), zero));
        x = self.select_u32(mask, self.shl_u32(x, 2), x);
        let mask = self.le_u32(x, self.splat_u32(0x7fff_ffff));
        count = self.add_u32(count, self.select_u32(mask, self.splat_u32(1), zero));
        self.select_u32(self.eq_u32(a, zero), self.splat_u32(32), count)
    }

    #[inline(always)]
    fn leading_zeros_i32(self, a: Self::i32) -> Self::i32 {
        self.leading_zeros_u32(a)
    }

    #[inline(always)]
    fn leading_zeros_u64(self, a: Self::u64) -> Self::u64 {
        let zero = self.splat_u64(0);
        let mut x = a;
        let mut count = zero;

        let mask = self.le_u64(x, self.splat_u64(0x0000_0000_ffff_ffff));
        count = self.add_u64(count, self.select_u64(mask, self.splat_u64(32), zero));
        x = self.select_u64(mask, self.shl_u64(x, 32), x);
        let mask = self.le_u64(x, self.splat_u64(0x0000_ffff_ffff_ffff));
        count = self.add_u64(count, self.select_u64(mask, self.splat_u64(16), zero));
        x = self.select_u64(mask, self.shl_u64(x, 16), x);
        let mask = self.le_u64(x, self.splat_u64(0x00ff_ffff_ffff_ffff));
        count = self.add_u64(count, self.select_u64(mask, self.splat_u64(8), zero));
        x = self.select_u64(mask, self.shl_u64(x, 8), x);
        let mask = self.le_u64(x, self.splat_u64(0x0fff_ffff_ffff_ffff));
        count = self.add_u64(count, self.select_u64(mask, self.splat_u64(4), zero));
        x = self.select_u64(mask, self.shl_u64(x, 4), x);
        let mask = self.le_u64(x, self.splat_u64(0x3fff_ffff_ffff_ffff));
        count = self.add_u64(count, self.select_u64(mask, self.splat_u64(2), zero));
        x = self.select_u64(mask, self.shl_u64(x, 2), x);
        let mask = self.le_u64(x, self.splat_u64(0x7fff_ffff_ffff_ffff));
        count = self.add_u64(count, self.select_u64(mask, self.splat_u64(1), zero));
        self.select_u64(self.eq_u64(a, zero), self.splat_u64(64), count)
    }

    #[inline(always)]
    fn leading_zeros_i64(self, a: Self::i64) -> Self::i64 {
        self.leading_zeros_u64(a)
    }

    #[inline(always)]
    fn trailing_zeros_u8(self, a: Self::u8) -> Self::u8 {
        let low = self.bitand_u8(a, self.sub_u8(self.splat_u8(0), a));
        self.count_ones_u8(self.sub_u8(low, self.splat_u8(1)))
    }

    #[inline(always)]
    fn trailing_zeros_i8(self, a: Self::i8) -> Self::i8 {
        self.trailing_zeros_u8(a)
    }

    #[inline(always)]
    fn trailing_zeros_u16(self, a: Self::u16) -> Self::u16 {
        let low = self.bitand_u16(a, self.sub_u16(self.splat_u16(0), a));
        self.count_ones_u16(self.sub_u16(low, self.splat_u16(1)))
    }

    #[inline(always)]
    fn trailing_zeros_i16(self, a: Self::i16) -> Self::i16 {
        self.trailing_zeros_u16(a)
    }

    #[inline(always)]
    fn trailing_zeros_u32(self, a: Self::u32) -> Self::u32 {
        let zero = self.splat_u32(0);
        let low_bit = self.bitand_u32(a, self.sub_u32(zero, a));
        let count = self.sub_u32(self.splat_u32(31), self.leading_zeros_u32(low_bit));
        self.select_u32(self.eq_u32(a, zero), self.splat_u32(32), count)
    }

    #[inline(always)]
    fn trailing_zeros_i32(self, a: Self::i32) -> Self::i32 {
        self.trailing_zeros_u32(a)
    }

    #[inline(always)]
    fn trailing_zeros_u64(self, a: Self::u64) -> Self::u64 {
        let zero = self.splat_u64(0);
        let low_bit = self.bitand_u64(a, self.sub_u64(zero, a));
        let count = self.sub_u64(self.splat_u64(63), self.leading_zeros_u64(low_bit));
        self.select_u64(self.eq_u64(a, zero), self.splat_u64(64), count)
    }

    #[inline(always)]
    fn trailing_zeros_i64(self, a: Self::i64) -> Self::i64 {
        self.trailing_zeros_u64(a)
    }

    #[inline(always)]
    fn bitnot_u8(self, a: Self::u8) -> Self::u8 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_i8(self, a: Self::i8) -> Self::i8 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_u16(self, a: Self::u16) -> Self::u16 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_i16(self, a: Self::i16) -> Self::i16 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_u32(self, a: Self::u32) -> Self::u32 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_i32(self, a: Self::i32) -> Self::i32 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_u64(self, a: Self::u64) -> Self::u64 {
        v128_not(a)
    }

    #[inline(always)]
    fn bitnot_i64(self, a: Self::i64) -> Self::i64 {
        v128_not(a)
    }

    #[inline(always)]
    fn abs_i8(self, a: Self::i8) -> Self::i8 {
        i8x16_abs(a)
    }

    #[inline(always)]
    fn abs_i16(self, a: Self::i16) -> Self::i16 {
        i16x8_abs(a)
    }

    #[inline(always)]
    fn abs_i32(self, a: Self::i32) -> Self::i32 {
        i32x4_abs(a)
    }

    #[inline(always)]
    fn abs_i64(self, a: Self::i64) -> Self::i64 {
        i64x2_abs(a)
    }

    #[inline(always)]
    fn neg_i8(self, a: Self::i8) -> Self::i8 {
        i8x16_neg(a)
    }

    #[inline(always)]
    fn neg_i16(self, a: Self::i16) -> Self::i16 {
        i16x8_neg(a)
    }

    #[inline(always)]
    fn neg_i32(self, a: Self::i32) -> Self::i32 {
        i32x4_neg(a)
    }

    #[inline(always)]
    fn neg_i64(self, a: Self::i64) -> Self::i64 {
        i64x2_neg(a)
    }

    #[inline(always)]
    fn add_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        i8x16_add(a, b)
    }

    #[inline(always)]
    fn sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        i8x16_sub(a, b)
    }

    #[inline(always)]
    fn mul_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        let mask = i16x8_splat(0x00FF);
        let lo = i16x8_mul(v128_and(a, mask), v128_and(b, mask));
        let hi = i16x8_mul(u16x8_shr(a, 8), u16x8_shr(b, 8));
        v128_or(v128_and(lo, mask), i16x8_shl(hi, 8))
    }

    #[inline(always)]
    fn min_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        u8x16_min(a, b)
    }

    #[inline(always)]
    fn max_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        u8x16_max(a, b)
    }

    #[inline(always)]
    fn bitand_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        u8x16_avgr(a, b)
    }

    #[inline(always)]
    fn saturating_add_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        u8x16_add_sat(a, b)
    }

    #[inline(always)]
    fn saturating_sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        u8x16_sub_sat(a, b)
    }

    #[inline(always)]
    fn add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        i8x16_add(a, b)
    }

    #[inline(always)]
    fn sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        i8x16_sub(a, b)
    }

    #[inline(always)]
    fn mul_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        self.mul_u8(a, b)
    }

    #[inline(always)]
    fn min_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        i8x16_min(a, b)
    }

    #[inline(always)]
    fn max_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        i8x16_max(a, b)
    }

    #[inline(always)]
    fn bitand_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        let sign = i8x16_splat(i8::MIN);
        v128_xor(u8x16_avgr(v128_xor(a, sign), v128_xor(b, sign)), sign)
    }

    #[inline(always)]
    fn saturating_add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        i8x16_add_sat(a, b)
    }

    #[inline(always)]
    fn saturating_sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        i8x16_sub_sat(a, b)
    }

    #[inline(always)]
    fn add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        i16x8_add(a, b)
    }

    #[inline(always)]
    fn sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        i16x8_sub(a, b)
    }

    #[inline(always)]
    fn mul_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        i16x8_mul(a, b)
    }

    #[inline(always)]
    fn min_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        u16x8_min(a, b)
    }

    #[inline(always)]
    fn max_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        u16x8_max(a, b)
    }

    #[inline(always)]
    fn bitand_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        u16x8_avgr(a, b)
    }

    #[inline(always)]
    fn saturating_add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        u16x8_add_sat(a, b)
    }

    #[inline(always)]
    fn saturating_sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        u16x8_sub_sat(a, b)
    }

    #[inline(always)]
    fn add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        i16x8_add(a, b)
    }

    #[inline(always)]
    fn sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        i16x8_sub(a, b)
    }

    #[inline(always)]
    fn mul_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        i16x8_mul(a, b)
    }

    #[inline(always)]
    fn min_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        i16x8_min(a, b)
    }

    #[inline(always)]
    fn max_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        i16x8_max(a, b)
    }

    #[inline(always)]
    fn bitand_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        let sign = i16x8_splat(i16::MIN);
        v128_xor(u16x8_avgr(v128_xor(a, sign), v128_xor(b, sign)), sign)
    }

    #[inline(always)]
    fn saturating_add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        i16x8_add_sat(a, b)
    }

    #[inline(always)]
    fn saturating_sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        i16x8_sub_sat(a, b)
    }

    #[inline(always)]
    fn add_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        i32x4_add(a, b)
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        i32x4_sub(a, b)
    }

    #[inline(always)]
    fn mul_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        i32x4_mul(a, b)
    }

    #[inline(always)]
    fn min_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        u32x4_min(a, b)
    }

    #[inline(always)]
    fn max_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        u32x4_max(a, b)
    }

    #[inline(always)]
    fn bitand_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        let and = v128_and(a, b);
        let xor = v128_xor(a, b);
        let half = u32x4_shr(xor, 1);
        let odd = v128_and(xor, u32x4_splat(1));
        i32x4_add(and, i32x4_add(half, odd))
    }

    #[inline(always)]
    fn saturating_add_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        let sum = self.add_u32(a, b);
        let overflow = self.lt_u32(sum, a);
        self.select_u32(overflow, self.splat_u32(u32::MAX), sum)
    }

    #[inline(always)]
    fn saturating_sub_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        let difference = self.sub_u32(a, b);
        let underflow = self.lt_u32(a, b);
        self.select_u32(underflow, self.splat_u32(0), difference)
    }

    #[inline(always)]
    fn add_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        i32x4_add(a, b)
    }

    #[inline(always)]
    fn sub_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        i32x4_sub(a, b)
    }

    #[inline(always)]
    fn mul_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        i32x4_mul(a, b)
    }

    #[inline(always)]
    fn min_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        i32x4_min(a, b)
    }

    #[inline(always)]
    fn max_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        i32x4_max(a, b)
    }

    #[inline(always)]
    fn bitand_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        let and = v128_and(a, b);
        let xor = v128_xor(a, b);
        let half = i32x4_shr(xor, 1);
        let odd = v128_and(xor, i32x4_splat(1));
        i32x4_add(and, i32x4_add(half, odd))
    }

    #[inline(always)]
    fn saturating_add_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        let zero = self.splat_i32(0);
        let sum = self.add_i32(a, b);
        let a_negative = self.lt_i32(a, zero);
        let b_negative = self.lt_i32(b, zero);
        let sum_negative = self.lt_i32(sum, zero);
        let overflow = a_negative.xor(b_negative).not().and(a_negative.xor(sum_negative));
        let limit = self.select_i32(a_negative, self.splat_i32(i32::MIN), self.splat_i32(i32::MAX));
        self.select_i32(overflow, limit, sum)
    }

    #[inline(always)]
    fn saturating_sub_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        let zero = self.splat_i32(0);
        let difference = self.sub_i32(a, b);
        let a_negative = self.lt_i32(a, zero);
        let b_negative = self.lt_i32(b, zero);
        let difference_negative = self.lt_i32(difference, zero);
        let overflow = a_negative.xor(b_negative).and(a_negative.xor(difference_negative));
        let limit = self.select_i32(a_negative, self.splat_i32(i32::MIN), self.splat_i32(i32::MAX));
        self.select_i32(overflow, limit, difference)
    }

    #[inline(always)]
    fn add_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        i64x2_add(a, b)
    }

    #[inline(always)]
    fn sub_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        i64x2_sub(a, b)
    }

    #[inline(always)]
    fn mul_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        i64x2_mul(a, b)
    }

    #[inline(always)]
    fn min_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        let k = i64x2_splat(i64::MIN);
        let mask = i64x2_gt(v128_xor(a, k), v128_xor(b, k));
        v128_bitselect(b, a, mask)
    }

    #[inline(always)]
    fn max_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        let k = i64x2_splat(i64::MIN);
        let mask = i64x2_gt(v128_xor(a, k), v128_xor(b, k));
        v128_bitselect(a, b, mask)
    }

    #[inline(always)]
    fn bitand_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        let and = v128_and(a, b);
        let xor = v128_xor(a, b);
        let half = u64x2_shr(xor, 1);
        let odd = v128_and(xor, u64x2_splat(1));
        i64x2_add(and, i64x2_add(half, odd))
    }

    #[inline(always)]
    fn saturating_add_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        let sum = self.add_u64(a, b);
        let overflow = self.lt_u64(sum, a);
        self.select_u64(overflow, self.splat_u64(u64::MAX), sum)
    }

    #[inline(always)]
    fn saturating_sub_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        let difference = self.sub_u64(a, b);
        let underflow = self.lt_u64(a, b);
        self.select_u64(underflow, self.splat_u64(0), difference)
    }

    #[inline(always)]
    fn add_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        i64x2_add(a, b)
    }

    #[inline(always)]
    fn sub_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        i64x2_sub(a, b)
    }

    #[inline(always)]
    fn mul_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        i64x2_mul(a, b)
    }

    #[inline(always)]
    fn min_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        v128_bitselect(b, a, i64x2_gt(a, b))
    }

    #[inline(always)]
    fn max_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        v128_bitselect(a, b, i64x2_gt(a, b))
    }

    #[inline(always)]
    fn bitand_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn bitor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        v128_or(a, b)
    }

    #[inline(always)]
    fn bitxor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        v128_xor(a, b)
    }

    #[inline(always)]
    fn bitandnot_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        v128_andnot(b, a)
    }

    #[inline(always)]
    fn avg_round_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        let and = v128_and(a, b);
        let xor = v128_xor(a, b);
        let half = i64x2_shr(xor, 1);
        let odd = v128_and(xor, i64x2_splat(1));
        i64x2_add(and, i64x2_add(half, odd))
    }

    #[inline(always)]
    fn saturating_add_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        let zero = self.splat_i64(0);
        let sum = self.add_i64(a, b);
        let a_negative = self.lt_i64(a, zero);
        let b_negative = self.lt_i64(b, zero);
        let sum_negative = self.lt_i64(sum, zero);
        let overflow = a_negative.xor(b_negative).not().and(a_negative.xor(sum_negative));
        let limit = self.select_i64(a_negative, self.splat_i64(i64::MIN), self.splat_i64(i64::MAX));
        self.select_i64(overflow, limit, sum)
    }

    #[inline(always)]
    fn saturating_sub_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        let zero = self.splat_i64(0);
        let difference = self.sub_i64(a, b);
        let a_negative = self.lt_i64(a, zero);
        let b_negative = self.lt_i64(b, zero);
        let difference_negative = self.lt_i64(difference, zero);
        let overflow = a_negative.xor(b_negative).and(a_negative.xor(difference_negative));
        let limit = self.select_i64(a_negative, self.splat_i64(i64::MIN), self.splat_i64(i64::MAX));
        self.select_i64(overflow, limit, difference)
    }

    #[inline(always)]
    fn eq_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        WasmMaskI8(i8x16_eq(a, b))
    }

    #[inline(always)]
    fn ne_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        WasmMaskI8(i8x16_ne(a, b))
    }

    #[inline(always)]
    fn lt_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        WasmMaskI8(u8x16_lt(a, b))
    }

    #[inline(always)]
    fn le_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        WasmMaskI8(u8x16_le(a, b))
    }

    #[inline(always)]
    fn gt_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        WasmMaskI8(u8x16_gt(a, b))
    }

    #[inline(always)]
    fn ge_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        WasmMaskI8(u8x16_ge(a, b))
    }

    #[inline(always)]
    fn eq_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        WasmMaskI8(i8x16_eq(a, b))
    }

    #[inline(always)]
    fn ne_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        WasmMaskI8(i8x16_ne(a, b))
    }

    #[inline(always)]
    fn lt_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        WasmMaskI8(i8x16_lt(a, b))
    }

    #[inline(always)]
    fn le_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        WasmMaskI8(i8x16_le(a, b))
    }

    #[inline(always)]
    fn gt_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        WasmMaskI8(i8x16_gt(a, b))
    }

    #[inline(always)]
    fn ge_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        WasmMaskI8(i8x16_ge(a, b))
    }

    #[inline(always)]
    fn eq_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        WasmMaskI16(i16x8_eq(a, b))
    }

    #[inline(always)]
    fn ne_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        WasmMaskI16(i16x8_ne(a, b))
    }

    #[inline(always)]
    fn lt_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        WasmMaskI16(u16x8_lt(a, b))
    }

    #[inline(always)]
    fn le_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        WasmMaskI16(u16x8_le(a, b))
    }

    #[inline(always)]
    fn gt_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        WasmMaskI16(u16x8_gt(a, b))
    }

    #[inline(always)]
    fn ge_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        WasmMaskI16(u16x8_ge(a, b))
    }

    #[inline(always)]
    fn eq_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        WasmMaskI16(i16x8_eq(a, b))
    }

    #[inline(always)]
    fn ne_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        WasmMaskI16(i16x8_ne(a, b))
    }

    #[inline(always)]
    fn lt_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        WasmMaskI16(i16x8_lt(a, b))
    }

    #[inline(always)]
    fn le_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        WasmMaskI16(i16x8_le(a, b))
    }

    #[inline(always)]
    fn gt_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        WasmMaskI16(i16x8_gt(a, b))
    }

    #[inline(always)]
    fn ge_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        WasmMaskI16(i16x8_ge(a, b))
    }

    #[inline(always)]
    fn eq_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        WasmMaskI32(i32x4_eq(a, b))
    }

    #[inline(always)]
    fn ne_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        WasmMaskI32(i32x4_ne(a, b))
    }

    #[inline(always)]
    fn lt_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        WasmMaskI32(u32x4_lt(a, b))
    }

    #[inline(always)]
    fn le_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        WasmMaskI32(u32x4_le(a, b))
    }

    #[inline(always)]
    fn gt_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        WasmMaskI32(u32x4_gt(a, b))
    }

    #[inline(always)]
    fn ge_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        WasmMaskI32(u32x4_ge(a, b))
    }

    #[inline(always)]
    fn eq_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        WasmMaskI32(i32x4_eq(a, b))
    }

    #[inline(always)]
    fn ne_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        WasmMaskI32(i32x4_ne(a, b))
    }

    #[inline(always)]
    fn lt_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        WasmMaskI32(i32x4_lt(a, b))
    }

    #[inline(always)]
    fn le_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        WasmMaskI32(i32x4_le(a, b))
    }

    #[inline(always)]
    fn gt_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        WasmMaskI32(i32x4_gt(a, b))
    }

    #[inline(always)]
    fn ge_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        WasmMaskI32(i32x4_ge(a, b))
    }

    #[inline(always)]
    fn eq_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        WasmMaskI64(i64x2_eq(a, b))
    }

    #[inline(always)]
    fn ne_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        WasmMaskI64(i64x2_ne(a, b))
    }

    #[inline(always)]
    fn lt_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        self.gt_u64(b, a)
    }

    #[inline(always)]
    fn le_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        self.gt_u64(a, b).not()
    }

    #[inline(always)]
    fn gt_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        let sign = i64x2_splat(i64::MIN);
        WasmMaskI64(i64x2_gt(v128_xor(a, sign), v128_xor(b, sign)))
    }

    #[inline(always)]
    fn ge_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        self.lt_u64(a, b).not()
    }

    #[inline(always)]
    fn eq_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        WasmMaskI64(i64x2_eq(a, b))
    }

    #[inline(always)]
    fn ne_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        WasmMaskI64(i64x2_ne(a, b))
    }

    #[inline(always)]
    fn lt_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        WasmMaskI64(i64x2_lt(a, b))
    }

    #[inline(always)]
    fn le_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        WasmMaskI64(i64x2_le(a, b))
    }

    #[inline(always)]
    fn gt_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        WasmMaskI64(i64x2_gt(a, b))
    }

    #[inline(always)]
    fn ge_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        WasmMaskI64(i64x2_ge(a, b))
    }

    #[inline(always)]
    fn select_u8(self, mask: Self::m8, a: Self::u8, b: Self::u8) -> Self::u8 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_i8(self, mask: Self::m8, a: Self::i8, b: Self::i8) -> Self::i8 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_u16(self, mask: Self::m16, a: Self::u16, b: Self::u16) -> Self::u16 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_i16(self, mask: Self::m16, a: Self::i16, b: Self::i16) -> Self::i16 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_u32(self, mask: Self::m32, a: Self::u32, b: Self::u32) -> Self::u32 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_i32(self, mask: Self::m32, a: Self::i32, b: Self::i32) -> Self::i32 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_u64(self, mask: Self::m64, a: Self::u64, b: Self::u64) -> Self::u64 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn select_i64(self, mask: Self::m64, a: Self::i64, b: Self::i64) -> Self::i64 {
        v128_bitselect(a, b, mask.0)
    }

    #[inline(always)]
    fn shl_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        if n >= 8 { i8x16_splat(0) } else { i8x16_shl(a, n) }
    }

    #[inline(always)]
    fn shr_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        if n >= 8 { i8x16_splat(0) } else { u8x16_shr(a, n) }
    }

    #[inline(always)]
    fn shl_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        if n >= 8 { i8x16_splat(0) } else { i8x16_shl(a, n) }
    }

    #[inline(always)]
    fn shr_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        if n >= 8 { i8x16_shr(a, 7) } else { i8x16_shr(a, n) }
    }

    #[inline(always)]
    fn shl_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        if n >= 16 { i16x8_splat(0) } else { i16x8_shl(a, n) }
    }

    #[inline(always)]
    fn shr_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        if n >= 16 { i16x8_splat(0) } else { u16x8_shr(a, n) }
    }

    #[inline(always)]
    fn shl_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        if n >= 16 { i16x8_splat(0) } else { i16x8_shl(a, n) }
    }

    #[inline(always)]
    fn shr_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        if n >= 16 { i16x8_shr(a, 15) } else { i16x8_shr(a, n) }
    }

    #[inline(always)]
    fn shl_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        if n >= 32 { i32x4_splat(0) } else { i32x4_shl(a, n) }
    }

    #[inline(always)]
    fn shr_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        if n >= 32 { i32x4_splat(0) } else { u32x4_shr(a, n) }
    }

    #[inline(always)]
    fn shl_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        if n >= 32 { i32x4_splat(0) } else { i32x4_shl(a, n) }
    }

    #[inline(always)]
    fn shr_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        if n >= 32 { i32x4_shr(a, 31) } else { i32x4_shr(a, n) }
    }

    #[inline(always)]
    fn shl_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        if n >= 64 { i64x2_splat(0) } else { i64x2_shl(a, n) }
    }

    #[inline(always)]
    fn shr_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        if n >= 64 { i64x2_splat(0) } else { u64x2_shr(a, n) }
    }

    #[inline(always)]
    fn shl_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        if n >= 64 { i64x2_splat(0) } else { i64x2_shl(a, n) }
    }

    #[inline(always)]
    fn shr_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        if n >= 64 { i64x2_shr(a, 63) } else { i64x2_shr(a, n) }
    }

    #[inline(always)]
    fn shlv_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        let mut data = [0u8; 16];
        let mut shifts = [0u8; 16];
        self.store_u8(&mut data, a);
        self.store_u8(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_u8(&data)
    }

    #[inline(always)]
    fn shrv_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        let mut data = [0u8; 16];
        let mut shifts = [0u8; 16];
        self.store_u8(&mut data, a);
        self.store_u8(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { 0 } else { data[i] >> shift as u32 };
        }
        self.load_u8(&data)
    }

    #[inline(always)]
    fn shlv_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        self.shlv_u8(a, b)
    }

    #[inline(always)]
    fn shrv_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        let mut data = [0i8; 16];
        let mut shifts = [0i8; 16];
        self.store_i8(&mut data, a);
        self.store_i8(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { if data[i] < 0 { -1 } else { 0 } } else { data[i] >> shift as u32 };
        }
        self.load_i8(&data)
    }

    #[inline(always)]
    fn shlv_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        let mut data = [0u16; 8];
        let mut shifts = [0u16; 8];
        self.store_u16(&mut data, a);
        self.store_u16(&mut shifts, b);
        for i in 0..8 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_u16(&data)
    }

    #[inline(always)]
    fn shrv_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        let mut data = [0u16; 8];
        let mut shifts = [0u16; 8];
        self.store_u16(&mut data, a);
        self.store_u16(&mut shifts, b);
        for i in 0..8 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { 0 } else { data[i] >> shift as u32 };
        }
        self.load_u16(&data)
    }

    #[inline(always)]
    fn shlv_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        self.shlv_u16(a, b)
    }

    #[inline(always)]
    fn shrv_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        let mut data = [0i16; 8];
        let mut shifts = [0i16; 8];
        self.store_i16(&mut data, a);
        self.store_i16(&mut shifts, b);
        for i in 0..8 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { if data[i] < 0 { -1 } else { 0 } } else { data[i] >> shift as u32 };
        }
        self.load_i16(&data)
    }

    #[inline(always)]
    fn shlv_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        let mut data = [0u32; 4];
        let mut shifts = [0u32; 4];
        self.store_u32(&mut data, a);
        self.store_u32(&mut shifts, b);
        for i in 0..4 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 32 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_u32(&data)
    }

    #[inline(always)]
    fn shrv_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        let mut data = [0u32; 4];
        let mut shifts = [0u32; 4];
        self.store_u32(&mut data, a);
        self.store_u32(&mut shifts, b);
        for i in 0..4 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 32 { 0 } else { data[i] >> shift as u32 };
        }
        self.load_u32(&data)
    }

    #[inline(always)]
    fn shlv_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        self.shlv_u32(a, b)
    }

    #[inline(always)]
    fn shrv_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        let mut data = [0i32; 4];
        let mut shifts = [0i32; 4];
        self.store_i32(&mut data, a);
        self.store_i32(&mut shifts, b);
        for i in 0..4 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 32 { if data[i] < 0 { -1 } else { 0 } } else { data[i] >> shift as u32 };
        }
        self.load_i32(&data)
    }

    #[inline(always)]
    fn shlv_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        let mut data = [0u64; 2];
        let mut shifts = [0u64; 2];
        self.store_u64(&mut data, a);
        self.store_u64(&mut shifts, b);
        for i in 0..2 {
            let shift = shifts[i];
            data[i] = if shift >= 64 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_u64(&data)
    }

    #[inline(always)]
    fn shrv_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        let mut data = [0u64; 2];
        let mut shifts = [0u64; 2];
        self.store_u64(&mut data, a);
        self.store_u64(&mut shifts, b);
        for i in 0..2 {
            let shift = shifts[i];
            data[i] = if shift >= 64 { 0 } else { data[i] >> shift as u32 };
        }
        self.load_u64(&data)
    }

    #[inline(always)]
    fn shlv_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        self.shlv_u64(a, b)
    }

    #[inline(always)]
    fn shrv_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        let mut data = [0i64; 2];
        let mut shifts = [0i64; 2];
        self.store_i64(&mut data, a);
        self.store_i64(&mut shifts, b);
        for i in 0..2 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 64 { if data[i] < 0 { -1 } else { 0 } } else { data[i] >> shift as u32 };
        }
        self.load_i64(&data)
    }

    #[inline(always)]
    fn reduce_sum_u8(self, a: Self::u8) -> u8 {
        let x = i8x16_add(a, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(a, a));
        let x = i8x16_add(x, i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = i8x16_add(x, i8x16_shuffle::<2, 3, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = i8x16_add(x, i8x16_shuffle::<1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10>(x, x));
        u8x16_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_max_u8(self, a: Self::u8) -> u8 {
        let x = u8x16_max(a, u8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(a, a));
        let x = u8x16_max(x, u8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = u8x16_max(x, u8x16_shuffle::<2, 3, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = u8x16_max(x, u8x16_shuffle::<1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10>(x, x));
        u8x16_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_min_u8(self, a: Self::u8) -> u8 {
        let x = u8x16_min(a, u8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(a, a));
        let x = u8x16_min(x, u8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = u8x16_min(x, u8x16_shuffle::<2, 3, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = u8x16_min(x, u8x16_shuffle::<1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10>(x, x));
        u8x16_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_sum_i8(self, a: Self::i8) -> i8 {
        self.reduce_sum_u8(a) as i8
    }

    #[inline(always)]
    fn reduce_max_i8(self, a: Self::i8) -> i8 {
        let x = i8x16_max(a, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(a, a));
        let x = i8x16_max(x, i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = i8x16_max(x, i8x16_shuffle::<2, 3, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = i8x16_max(x, i8x16_shuffle::<1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10>(x, x));
        i8x16_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_min_i8(self, a: Self::i8) -> i8 {
        let x = i8x16_min(a, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(a, a));
        let x = i8x16_min(x, i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = i8x16_min(x, i8x16_shuffle::<2, 3, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7>(x, x));
        let x = i8x16_min(x, i8x16_shuffle::<1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10>(x, x));
        i8x16_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_sum_u16(self, a: Self::u16) -> u16 {
        let x = i16x8_add(a, i16x8_shuffle::<4, 5, 6, 7, 0, 1, 2, 3>(a, a));
        let x = i16x8_add(x, i16x8_shuffle::<2, 3, 0, 1, 0, 1, 2, 3>(x, x));
        let x = i16x8_add(x, i16x8_shuffle::<1, 0, 1, 2, 0, 1, 2, 3>(x, x));
        u16x8_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_max_u16(self, a: Self::u16) -> u16 {
        let x = u16x8_max(a, u16x8_shuffle::<4, 5, 6, 7, 0, 1, 2, 3>(a, a));
        let x = u16x8_max(x, u16x8_shuffle::<2, 3, 0, 1, 0, 1, 2, 3>(x, x));
        let x = u16x8_max(x, u16x8_shuffle::<1, 0, 1, 2, 0, 1, 2, 3>(x, x));
        u16x8_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_min_u16(self, a: Self::u16) -> u16 {
        let x = u16x8_min(a, u16x8_shuffle::<4, 5, 6, 7, 0, 1, 2, 3>(a, a));
        let x = u16x8_min(x, u16x8_shuffle::<2, 3, 0, 1, 0, 1, 2, 3>(x, x));
        let x = u16x8_min(x, u16x8_shuffle::<1, 0, 1, 2, 0, 1, 2, 3>(x, x));
        u16x8_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_sum_i16(self, a: Self::i16) -> i16 {
        self.reduce_sum_u16(a) as i16
    }

    #[inline(always)]
    fn reduce_max_i16(self, a: Self::i16) -> i16 {
        let x = i16x8_max(a, i16x8_shuffle::<4, 5, 6, 7, 0, 1, 2, 3>(a, a));
        let x = i16x8_max(x, i16x8_shuffle::<2, 3, 0, 1, 0, 1, 2, 3>(x, x));
        let x = i16x8_max(x, i16x8_shuffle::<1, 0, 1, 2, 0, 1, 2, 3>(x, x));
        i16x8_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_min_i16(self, a: Self::i16) -> i16 {
        let x = i16x8_min(a, i16x8_shuffle::<4, 5, 6, 7, 0, 1, 2, 3>(a, a));
        let x = i16x8_min(x, i16x8_shuffle::<2, 3, 0, 1, 0, 1, 2, 3>(x, x));
        let x = i16x8_min(x, i16x8_shuffle::<1, 0, 1, 2, 0, 1, 2, 3>(x, x));
        i16x8_extract_lane::<0>(x)
    }

    #[inline(always)]
    fn reduce_sum_u32(self, a: Self::u32) -> u32 {
        let mut data = [0u32; 4];
        self.store_u32(&mut data, a);
        data.into_iter().fold(0, |acc, x| acc.wrapping_add(x))
    }

    #[inline(always)]
    fn reduce_max_u32(self, a: Self::u32) -> u32 {
        let mut data = [0u32; 4];
        self.store_u32(&mut data, a);
        data.into_iter().reduce(|a, b| a.max(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_min_u32(self, a: Self::u32) -> u32 {
        let mut data = [0u32; 4];
        self.store_u32(&mut data, a);
        data.into_iter().reduce(|a, b| a.min(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_sum_i32(self, a: Self::i32) -> i32 {
        let mut data = [0i32; 4];
        self.store_i32(&mut data, a);
        data.into_iter().fold(0, |acc, x| acc.wrapping_add(x))
    }

    #[inline(always)]
    fn reduce_max_i32(self, a: Self::i32) -> i32 {
        let mut data = [0i32; 4];
        self.store_i32(&mut data, a);
        data.into_iter().reduce(|a, b| a.max(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_min_i32(self, a: Self::i32) -> i32 {
        let mut data = [0i32; 4];
        self.store_i32(&mut data, a);
        data.into_iter().reduce(|a, b| a.min(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_sum_u64(self, a: Self::u64) -> u64 {
        let mut data = [0u64; 2];
        self.store_u64(&mut data, a);
        data.into_iter().fold(0, |acc, x| acc.wrapping_add(x))
    }

    #[inline(always)]
    fn reduce_max_u64(self, a: Self::u64) -> u64 {
        let mut data = [0u64; 2];
        self.store_u64(&mut data, a);
        data.into_iter().reduce(|a, b| a.max(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_min_u64(self, a: Self::u64) -> u64 {
        let mut data = [0u64; 2];
        self.store_u64(&mut data, a);
        data.into_iter().reduce(|a, b| a.min(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_sum_i64(self, a: Self::i64) -> i64 {
        let mut data = [0i64; 2];
        self.store_i64(&mut data, a);
        data.into_iter().fold(0, |acc, x| acc.wrapping_add(x))
    }

    #[inline(always)]
    fn reduce_max_i64(self, a: Self::i64) -> i64 {
        let mut data = [0i64; 2];
        self.store_i64(&mut data, a);
        data.into_iter().reduce(|a, b| a.max(b)).unwrap()
    }

    #[inline(always)]
    fn reduce_min_i64(self, a: Self::i64) -> i64 {
        let mut data = [0i64; 2];
        self.store_i64(&mut data, a);
        data.into_iter().reduce(|a, b| a.min(b)).unwrap()
    }

    #[inline(always)]
    fn extract_u8<const LANE: usize>(self, v: Self::u8) -> u8 {
        assert!(LANE < 16);
        u8x16_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_u8<const LANE: usize>(self, v: Self::u8, x: u8) -> Self::u8 {
        assert!(LANE < 16);
        u8x16_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_i8<const LANE: usize>(self, v: Self::i8) -> i8 {
        assert!(LANE < 16);
        i8x16_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_i8<const LANE: usize>(self, v: Self::i8, x: i8) -> Self::i8 {
        assert!(LANE < 16);
        i8x16_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_u16<const LANE: usize>(self, v: Self::u16) -> u16 {
        assert!(LANE < 8);
        u16x8_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_u16<const LANE: usize>(self, v: Self::u16, x: u16) -> Self::u16 {
        assert!(LANE < 8);
        u16x8_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_i16<const LANE: usize>(self, v: Self::i16) -> i16 {
        assert!(LANE < 8);
        i16x8_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_i16<const LANE: usize>(self, v: Self::i16, x: i16) -> Self::i16 {
        assert!(LANE < 8);
        i16x8_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_u32<const LANE: usize>(self, v: Self::u32) -> u32 {
        assert!(LANE < 4);
        u32x4_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_u32<const LANE: usize>(self, v: Self::u32, x: u32) -> Self::u32 {
        assert!(LANE < 4);
        u32x4_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_i32<const LANE: usize>(self, v: Self::i32) -> i32 {
        assert!(LANE < 4);
        i32x4_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_i32<const LANE: usize>(self, v: Self::i32, x: i32) -> Self::i32 {
        assert!(LANE < 4);
        i32x4_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_u64<const LANE: usize>(self, v: Self::u64) -> u64 {
        assert!(LANE < 2);
        u64x2_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_u64<const LANE: usize>(self, v: Self::u64, x: u64) -> Self::u64 {
        assert!(LANE < 2);
        u64x2_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn extract_i64<const LANE: usize>(self, v: Self::i64) -> i64 {
        assert!(LANE < 2);
        i64x2_extract_lane::<LANE>(v)
    }

    #[inline(always)]
    fn insert_i64<const LANE: usize>(self, v: Self::i64, x: i64) -> Self::i64 {
        assert!(LANE < 2);
        i64x2_replace_lane::<LANE>(v, x)
    }

    #[inline(always)]
    fn permute_u8(self, a: Self::u8, idx: Self::u8) -> Self::u8 {
        i8x16_swizzle(a, idx)
    }

    #[inline(always)]
    fn shuffle_u8(self, lo: Self::u8, hi: Self::u8, idx: Self::u8) -> Self::u8 {
        v128_or(i8x16_swizzle(lo, idx), i8x16_swizzle(hi, i8x16_sub(idx, i8x16_splat(16))))
    }

    #[inline(always)]
    fn permute_i8(self, a: Self::i8, idx: Self::u8) -> Self::i8 {
        i8x16_swizzle(a, idx)
    }

    #[inline(always)]
    fn shuffle_i8(self, lo: Self::i8, hi: Self::i8, idx: Self::u8) -> Self::i8 {
        self.shuffle_u8(lo, hi, idx)
    }

    #[inline(always)]
    fn permute_u16(self, a: Self::u16, idx: Self::u16) -> Self::u16 {
        let bytes = i16x8_add(i16x8_mul(idx, i16x8_splat(0x0202)), i16x8_splat(0x0100));
        i8x16_swizzle(a, bytes)
    }

    #[inline(always)]
    fn shuffle_u16(self, lo: Self::u16, hi: Self::u16, idx: Self::u16) -> Self::u16 {
        let bytes = i16x8_add(i16x8_mul(idx, i16x8_splat(0x0202)), i16x8_splat(0x0100));
        v128_or(i8x16_swizzle(lo, bytes), i8x16_swizzle(hi, i8x16_sub(bytes, i8x16_splat(16))))
    }

    #[inline(always)]
    fn permute_i16(self, a: Self::i16, idx: Self::u16) -> Self::i16 {
        self.permute_u16(a, idx)
    }

    #[inline(always)]
    fn shuffle_i16(self, lo: Self::i16, hi: Self::i16, idx: Self::u16) -> Self::i16 {
        self.shuffle_u16(lo, hi, idx)
    }

    #[inline(always)]
    fn permute_u32(self, a: Self::u32, idx: Self::u32) -> Self::u32 {
        let bytes = i32x4_add(i32x4_mul(idx, i32x4_splat(0x04040404)), i32x4_splat(0x03020100));
        i8x16_swizzle(a, bytes)
    }

    #[inline(always)]
    fn shuffle_u32(self, lo: Self::u32, hi: Self::u32, idx: Self::u32) -> Self::u32 {
        let bytes = i32x4_add(i32x4_mul(idx, i32x4_splat(0x04040404)), i32x4_splat(0x03020100));
        v128_or(i8x16_swizzle(lo, bytes), i8x16_swizzle(hi, i8x16_sub(bytes, i8x16_splat(16))))
    }

    #[inline(always)]
    fn permute_i32(self, a: Self::i32, idx: Self::u32) -> Self::i32 {
        self.permute_u32(a, idx)
    }

    #[inline(always)]
    fn shuffle_i32(self, lo: Self::i32, hi: Self::i32, idx: Self::u32) -> Self::i32 {
        self.shuffle_u32(lo, hi, idx)
    }

    #[inline(always)]
    fn permute_u64(self, a: Self::u64, idx: Self::u64) -> Self::u64 {
        let bcast = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8>(i64x2_shl(idx, 3), i64x2_shl(idx, 3));
        let bytes = i8x16_add(bcast, i64x2_splat(0x0706050403020100));
        i8x16_swizzle(a, bytes)
    }

    #[inline(always)]
    fn shuffle_u64(self, lo: Self::u64, hi: Self::u64, idx: Self::u64) -> Self::u64 {
        let bcast = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8>(i64x2_shl(idx, 3), i64x2_shl(idx, 3));
        let bytes = i8x16_add(bcast, i64x2_splat(0x0706050403020100));
        v128_or(i8x16_swizzle(lo, bytes), i8x16_swizzle(hi, i8x16_sub(bytes, i8x16_splat(16))))
    }

    #[inline(always)]
    fn permute_i64(self, a: Self::i64, idx: Self::u64) -> Self::i64 {
        self.permute_u64(a, idx)
    }

    #[inline(always)]
    fn shuffle_i64(self, lo: Self::i64, hi: Self::i64, idx: Self::u64) -> Self::i64 {
        self.shuffle_u64(lo, hi, idx)
    }

    #[inline(always)]
    fn widen_low_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        i16x8_extend_low_u8x16(x)
    }

    #[inline(always)]
    fn widen_high_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        i16x8_extend_high_u8x16(x)
    }

    #[inline(always)]
    fn widen_low_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        i16x8_extend_low_i8x16(x)
    }

    #[inline(always)]
    fn widen_high_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        i16x8_extend_high_i8x16(x)
    }

    #[inline(always)]
    fn widen_low_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        i32x4_extend_low_u16x8(x)
    }

    #[inline(always)]
    fn widen_high_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        i32x4_extend_high_u16x8(x)
    }

    #[inline(always)]
    fn widen_low_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        i32x4_extend_low_i16x8(x)
    }

    #[inline(always)]
    fn widen_high_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        i32x4_extend_high_i16x8(x)
    }

    #[inline(always)]
    fn widen_low_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        i64x2_extend_low_u32x4(x)
    }

    #[inline(always)]
    fn widen_high_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        i64x2_extend_high_u32x4(x)
    }

    #[inline(always)]
    fn widen_low_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        i64x2_extend_low_i32x4(x)
    }

    #[inline(always)]
    fn widen_high_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        i64x2_extend_high_i32x4(x)
    }

    #[inline(always)]
    fn narrow_saturating_u16_to_u8(self, lo: Self::u16, hi: Self::u16) -> Self::u8 {
        let max = u16x8_splat(u8::MAX as u16);
        u8x16_narrow_i16x8(u16x8_min(lo, max), u16x8_min(hi, max))
    }

    #[inline(always)]
    fn narrow_saturating_i16_to_i8(self, lo: Self::i16, hi: Self::i16) -> Self::i8 {
        i8x16_narrow_i16x8(lo, hi)
    }

    #[inline(always)]
    fn narrow_saturating_u32_to_u16(self, lo: Self::u32, hi: Self::u32) -> Self::u16 {
        let max = u32x4_splat(u16::MAX as u32);
        u16x8_narrow_i32x4(u32x4_min(lo, max), u32x4_min(hi, max))
    }

    #[inline(always)]
    fn narrow_saturating_i32_to_i16(self, lo: Self::i32, hi: Self::i32) -> Self::i16 {
        i16x8_narrow_i32x4(lo, hi)
    }

    #[inline(always)]
    fn narrow_saturating_u64_to_u32(self, lo: Self::u64, hi: Self::u64) -> Self::u32 {
        let mut x = [0u64; 2];
        let mut y = [0u64; 2];
        self.store_u64(&mut x, lo);
        self.store_u64(&mut y, hi);
        let mut out = [0u32; 4];
        for (dst, src) in out.iter_mut().zip(x.iter()) {
            *dst = (*src).min(u32::MAX as u64) as u32;
        }
        for (dst, src) in out.iter_mut().skip(2).zip(y.iter()) {
            *dst = (*src).min(u32::MAX as u64) as u32;
        }
        self.load_u32(&out)
    }

    #[inline(always)]
    fn narrow_saturating_i64_to_i32(self, lo: Self::i64, hi: Self::i64) -> Self::i32 {
        let mut x = [0i64; 2];
        let mut y = [0i64; 2];
        self.store_i64(&mut x, lo);
        self.store_i64(&mut y, hi);
        let mut out = [0i32; 4];
        for (dst, src) in out.iter_mut().zip(x.iter()) {
            *dst = (*src).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        for (dst, src) in out.iter_mut().skip(2).zip(y.iter()) {
            *dst = (*src).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        self.load_i32(&out)
    }
}

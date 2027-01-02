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
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[derive(Copy, Clone, Debug)]
pub struct Sse2MaskF32(__m128);

impl MaskSimd for Sse2MaskF32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm_castsi128_ps(_mm_set1_epi32(if v { -1 } else { 0 }))) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm_and_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm_or_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm_xor_ps(self.0, _mm_castsi128_ps(_mm_set1_epi32(-1)))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm_xor_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm_movemask_ps(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm_movemask_ps(self.0) == 0b1111 }
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        unsafe { _mm_movemask_ps(self.0) as u64 }
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(unsafe {
            let bits = _mm_set1_epi32(bits as i32);
            let lane_bits = _mm_setr_epi32(1, 2, 4, 8);
            _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(bits, lane_bits), lane_bits))
        })
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Sse2MaskF64(__m128d);

impl MaskSimd for Sse2MaskF64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm_castsi128_pd(_mm_set1_epi32(if v { -1 } else { 0 }))) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm_and_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm_or_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm_xor_pd(self.0, _mm_castsi128_pd(_mm_set1_epi32(-1)))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm_xor_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm_movemask_pd(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm_movemask_pd(self.0) == 0b11 }
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        unsafe { _mm_movemask_pd(self.0) as u64 }
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(unsafe {
            let lo = if bits & 1 != 0 { -1i64 } else { 0 };
            let hi = if bits & 2 != 0 { -1i64 } else { 0 };
            _mm_castsi128_pd(_mm_set_epi64x(hi, lo))
        })
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Sse2MaskI8(__m128i);

impl MaskSimd for Sse2MaskI8 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm_set1_epi8(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm_and_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm_or_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, _mm_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) == 0xFFFF }
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        unsafe { _mm_movemask_epi8(self.0) as u32 as u64 }
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(unsafe {
            let m0 = bits as u32 & 0xF;
            let m1 = (bits >> 4) as u32 & 0xF;
            let m2 = (bits >> 8) as u32 & 0xF;
            let m3 = (bits >> 12) as u32 & 0xF;
            _mm_setr_epi32(
                (((m0 * 0x00204081) & 0x01010101) * 0xFF) as i32,
                (((m1 * 0x00204081) & 0x01010101) * 0xFF) as i32,
                (((m2 * 0x00204081) & 0x01010101) * 0xFF) as i32,
                (((m3 * 0x00204081) & 0x01010101) * 0xFF) as i32,
            )
        })
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Sse2MaskI16(__m128i);

impl MaskSimd for Sse2MaskI16 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm_set1_epi16(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm_and_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm_or_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, _mm_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) == 0xFFFF }
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        unsafe {
            let mask = _mm_movemask_epi8(self.0) as u32;
            let mut bits = 0u64;
            for i in 0..8 {
                if (mask & (1 << (i * 2))) != 0 {
                    bits |= 1u64 << i;
                }
            }
            bits
        }
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(unsafe {
            let m0 = bits as u32 & 3;
            let m1 = (bits >> 2) as u32 & 3;
            let m2 = (bits >> 4) as u32 & 3;
            let m3 = (bits >> 6) as u32 & 3;
            _mm_setr_epi32(
                (((m0 * 0x8001) & 0x00010001) * 0xFFFF) as i32,
                (((m1 * 0x8001) & 0x00010001) * 0xFFFF) as i32,
                (((m2 * 0x8001) & 0x00010001) * 0xFFFF) as i32,
                (((m3 * 0x8001) & 0x00010001) * 0xFFFF) as i32,
            )
        })
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Sse2MaskI32(__m128i);

impl MaskSimd for Sse2MaskI32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm_set1_epi32(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm_and_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm_or_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, _mm_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) == 0xFFFF }
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        unsafe { _mm_movemask_ps(_mm_castsi128_ps(self.0)) as u64 }
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(unsafe {
            let bits = _mm_set1_epi32(bits as i32);
            let lane_bits = _mm_setr_epi32(1, 2, 4, 8);
            _mm_cmpeq_epi32(_mm_and_si128(bits, lane_bits), lane_bits)
        })
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Sse2MaskI64(__m128i);

impl MaskSimd for Sse2MaskI64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm_set1_epi64x(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm_and_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm_or_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, _mm_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm_xor_si128(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm_movemask_epi8(self.0) == 0xFFFF }
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        unsafe { _mm_movemask_pd(_mm_castsi128_pd(self.0)) as u64 }
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(unsafe {
            let lo = if bits & 1 != 0 { -1i64 } else { 0 };
            let hi = if bits & 2 != 0 { -1i64 } else { 0 };
            _mm_set_epi64x(hi, lo)
        })
    }
}

#[derive(Clone, Copy)]
pub struct Sse2;

impl FloatSimd for Sse2 {
    type f32 = __m128;
    type f64 = __m128d;
    type mf32 = Sse2MaskF32;
    type mf64 = Sse2MaskF64;

    const f32_lanes: usize = 4;
    const f64_lanes: usize = 2;

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f32(self, src: *const f32) -> Self::f32 {
        unsafe { _mm_loadu_ps(src) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f64(self, src: *const f64) -> Self::f64 {
        unsafe { _mm_loadu_pd(src) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f32(self, dst: *mut f32, value: Self::f32) {
        unsafe { _mm_storeu_ps(dst, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f64(self, dst: *mut f64, value: Self::f64) {
        unsafe { _mm_storeu_pd(dst, value) }
    }

    define_scalar_masked_io!(f32, 4, mf32);
    define_scalar_masked_io!(f64, 2, mf64);

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::f32 {
        unsafe { _mm_set1_ps(value) }
    }

    #[inline(always)]
    fn splat_f64(self, value: f64) -> Self::f64 {
        unsafe { _mm_set1_pd(value) }
    }

    #[inline(always)]
    fn load_f32(self, src: &[f32]) -> Self::f32 {
        assert!(src.len() >= Self::f32_lanes);
        unsafe { _mm_loadu_ps(src.as_ptr()) }
    }

    #[inline(always)]
    fn load_f64(self, src: &[f64]) -> Self::f64 {
        assert!(src.len() >= Self::f64_lanes);
        unsafe { _mm_loadu_pd(src.as_ptr()) }
    }

    #[inline(always)]
    fn store_f32(self, dst: &mut [f32], value: Self::f32) {
        assert!(dst.len() >= Self::f32_lanes);
        unsafe { _mm_storeu_ps(dst.as_mut_ptr(), value) };
    }

    #[inline(always)]
    fn store_f64(self, dst: &mut [f64], value: Self::f64) {
        assert!(dst.len() >= Self::f64_lanes);
        unsafe { _mm_storeu_pd(dst.as_mut_ptr(), value) };
    }

    #[inline(always)]
    unsafe fn load_unchecked_f32(self, src: &[f32]) -> Self::f32 {
        unsafe { _mm_loadu_ps(src.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_f64(self, src: &[f64]) -> Self::f64 {
        unsafe { _mm_loadu_pd(src.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f32(self, dst: &mut [f32], value: Self::f32) {
        unsafe { _mm_storeu_ps(dst.as_mut_ptr(), value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f64(self, dst: &mut [f64], value: Self::f64) {
        unsafe { _mm_storeu_pd(dst.as_mut_ptr(), value) }
    }

    #[inline(always)]
    fn abs_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm_andnot_ps(_mm_set1_ps(-0.0), a) }
    }

    #[inline(always)]
    fn abs_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm_andnot_pd(_mm_set1_pd(-0.0), a) }
    }

    #[inline(always)]
    fn add_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_add_ps(a, b) }
    }

    #[inline(always)]
    fn add_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_add_pd(a, b) }
    }

    #[inline(always)]
    fn sub_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_sub_ps(a, b) }
    }

    #[inline(always)]
    fn sub_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_sub_pd(a, b) }
    }

    #[inline(always)]
    fn mul_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_mul_ps(a, b) }
    }

    #[inline(always)]
    fn mul_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_mul_pd(a, b) }
    }

    #[inline(always)]
    fn div_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_div_ps(a, b) }
    }

    #[inline(always)]
    fn div_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_div_pd(a, b) }
    }

    #[inline(always)]
    fn max_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_max_ps(a, b) }
    }

    #[inline(always)]
    fn max_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_max_pd(a, b) }
    }

    #[inline(always)]
    fn min_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_min_ps(a, b) }
    }

    #[inline(always)]
    fn min_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_min_pd(a, b) }
    }

    #[inline(always)]
    fn neg_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm_xor_ps(a, _mm_set1_ps(-0.0)) }
    }

    #[inline(always)]
    fn neg_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm_xor_pd(a, _mm_set1_pd(-0.0)) }
    }

    #[inline(always)]
    fn sqrt_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm_sqrt_ps(a) }
    }

    #[inline(always)]
    fn sqrt_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm_sqrt_pd(a) }
    }

    #[inline(always)]
    fn mul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm_add_ps(_mm_mul_ps(a, b), c) }
    }

    #[inline(always)]
    fn mul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm_add_pd(_mm_mul_pd(a, b), c) }
    }

    #[inline(always)]
    fn mul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm_sub_ps(_mm_mul_ps(a, b), c) }
    }

    #[inline(always)]
    fn mul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm_sub_pd(_mm_mul_pd(a, b), c) }
    }

    #[inline(always)]
    fn nmul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm_sub_ps(c, _mm_mul_ps(a, b)) }
    }

    #[inline(always)]
    fn nmul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm_sub_pd(c, _mm_mul_pd(a, b)) }
    }

    #[inline(always)]
    fn nmul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm_sub_ps(_mm_xor_ps(_mm_mul_ps(a, b), _mm_set1_ps(-0.0)), c) }
    }

    #[inline(always)]
    fn nmul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm_sub_pd(_mm_xor_pd(_mm_mul_pd(a, b), _mm_set1_pd(-0.0)), c) }
    }

    #[inline(always)]
    fn eq_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Sse2MaskF32(_mm_cmpeq_ps(a, b)) }
    }

    #[inline(always)]
    fn eq_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Sse2MaskF64(_mm_cmpeq_pd(a, b)) }
    }

    #[inline(always)]
    fn ge_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Sse2MaskF32(_mm_cmpge_ps(a, b)) }
    }

    #[inline(always)]
    fn ge_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Sse2MaskF64(_mm_cmpge_pd(a, b)) }
    }

    #[inline(always)]
    fn gt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Sse2MaskF32(_mm_cmpgt_ps(a, b)) }
    }

    #[inline(always)]
    fn gt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Sse2MaskF64(_mm_cmpgt_pd(a, b)) }
    }

    #[inline(always)]
    fn le_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Sse2MaskF32(_mm_cmple_ps(a, b)) }
    }

    #[inline(always)]
    fn le_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Sse2MaskF64(_mm_cmple_pd(a, b)) }
    }

    #[inline(always)]
    fn lt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Sse2MaskF32(_mm_cmplt_ps(a, b)) }
    }

    #[inline(always)]
    fn lt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Sse2MaskF64(_mm_cmplt_pd(a, b)) }
    }

    #[inline(always)]
    fn ne_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Sse2MaskF32(_mm_cmpneq_ps(a, b)) }
    }

    #[inline(always)]
    fn ne_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Sse2MaskF64(_mm_cmpneq_pd(a, b)) }
    }

    #[inline(always)]
    fn select_f32(self, mask: Self::mf32, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_or_ps(_mm_and_ps(mask.0, a), _mm_andnot_ps(mask.0, b)) }
    }

    #[inline(always)]
    fn select_f64(self, mask: Self::mf64, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_or_pd(_mm_and_pd(mask.0, a), _mm_andnot_pd(mask.0, b)) }
    }

    #[inline(always)]
    fn bitand_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_and_ps(a, b) }
    }

    #[inline(always)]
    fn bitor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_or_ps(a, b) }
    }

    #[inline(always)]
    fn bitxor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_xor_ps(a, b) }
    }

    #[inline(always)]
    fn bitand_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_and_pd(a, b) }
    }

    #[inline(always)]
    fn bitor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_or_pd(a, b) }
    }

    #[inline(always)]
    fn bitxor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_xor_pd(a, b) }
    }

    #[inline(always)]
    fn bitnot_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm_xor_ps(a, _mm_castsi128_ps(_mm_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn bitnot_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm_xor_pd(a, _mm_castsi128_pd(_mm_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn bitandnot_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm_andnot_ps(a, b) }
    }

    #[inline(always)]
    fn bitandnot_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm_andnot_pd(a, b) }
    }

    #[inline(always)]
    fn reduce_max_f32(self, a: Self::f32) -> f32 {
        unsafe {
            let s = _mm_max_ps(a, _mm_movehl_ps(a, a));
            let s = _mm_max_ss(s, _mm_shuffle_ps::<0x55>(s, s));
            _mm_cvtss_f32(s)
        }
    }

    #[inline(always)]
    fn reduce_max_f64(self, a: Self::f64) -> f64 {
        unsafe {
            let s = _mm_max_sd(a, _mm_unpackhi_pd(a, a));
            _mm_cvtsd_f64(s)
        }
    }

    #[inline(always)]
    fn reduce_min_f32(self, a: Self::f32) -> f32 {
        unsafe {
            let s = _mm_min_ps(a, _mm_movehl_ps(a, a));
            let s = _mm_min_ss(s, _mm_shuffle_ps::<0x55>(s, s));
            _mm_cvtss_f32(s)
        }
    }

    #[inline(always)]
    fn reduce_min_f64(self, a: Self::f64) -> f64 {
        unsafe {
            let s = _mm_min_sd(a, _mm_unpackhi_pd(a, a));
            _mm_cvtsd_f64(s)
        }
    }

    #[inline(always)]
    fn reduce_sum_f32(self, a: Self::f32) -> f32 {
        unsafe {
            let s = _mm_add_ps(a, _mm_movehl_ps(a, a));
            let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
            _mm_cvtss_f32(s)
        }
    }

    #[inline(always)]
    fn reduce_sum_f64(self, a: Self::f64) -> f64 {
        unsafe {
            let s = _mm_add_sd(a, _mm_unpackhi_pd(a, a));
            _mm_cvtsd_f64(s)
        }
    }

    #[inline(always)]
    fn extract_f32<const LANE: usize>(self, v: Self::f32) -> f32 {
        assert!(LANE < 4);
        unsafe { f32::from_bits(self.extract_u32::<LANE>(_mm_castps_si128(v))) }
    }

    #[inline(always)]
    fn insert_f32<const LANE: usize>(self, v: Self::f32, x: f32) -> Self::f32 {
        assert!(LANE < 4);
        unsafe { _mm_castsi128_ps(self.insert_u32::<LANE>(_mm_castps_si128(v), x.to_bits())) }
    }

    #[inline(always)]
    fn extract_f64<const LANE: usize>(self, v: Self::f64) -> f64 {
        assert!(LANE < 2);
        unsafe { f64::from_bits(self.extract_u64::<LANE>(_mm_castpd_si128(v))) }
    }

    #[inline(always)]
    fn insert_f64<const LANE: usize>(self, v: Self::f64, x: f64) -> Self::f64 {
        assert!(LANE < 2);
        unsafe { _mm_castsi128_pd(self.insert_u64::<LANE>(_mm_castpd_si128(v), x.to_bits())) }
    }
}

impl IntegerSimd for Sse2 {
    type u8 = __m128i;
    type i8 = __m128i;
    type u16 = __m128i;
    type i16 = __m128i;
    type u32 = __m128i;
    type i32 = __m128i;
    type u64 = __m128i;
    type i64 = __m128i;

    type m8 = Sse2MaskI8;
    type m16 = Sse2MaskI16;
    type m32 = Sse2MaskI32;
    type m64 = Sse2MaskI64;

    const i8_lanes: usize = 16;
    const i16_lanes: usize = 8;
    const i32_lanes: usize = 4;
    const i64_lanes: usize = 2;

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u8(self, src: *const u8) -> Self::u8 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i8(self, src: *const i8) -> Self::i8 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u16(self, src: *const u16) -> Self::u16 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i16(self, src: *const i16) -> Self::i16 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u32(self, src: *const u32) -> Self::u32 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i32(self, src: *const i32) -> Self::i32 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u64(self, src: *const u64) -> Self::u64 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i64(self, src: *const i64) -> Self::i64 {
        unsafe { _mm_loadu_si128(src as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u8(self, dst: *mut u8, value: Self::u8) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i8(self, dst: *mut i8, value: Self::i8) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u16(self, dst: *mut u16, value: Self::u16) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i16(self, dst: *mut i16, value: Self::i16) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u32(self, dst: *mut u32, value: Self::u32) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i32(self, dst: *mut i32, value: Self::i32) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u64(self, dst: *mut u64, value: Self::u64) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i64(self, dst: *mut i64, value: Self::i64) {
        unsafe { _mm_storeu_si128(dst as *mut __m128i, value) }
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
        unsafe { _mm_set1_epi8(value as i8) }
    }

    #[inline(always)]
    fn splat_i8(self, value: i8) -> Self::i8 {
        unsafe { _mm_set1_epi8(value) }
    }

    #[inline(always)]
    fn splat_u16(self, value: u16) -> Self::u16 {
        unsafe { _mm_set1_epi16(value as i16) }
    }

    #[inline(always)]
    fn splat_i16(self, value: i16) -> Self::i16 {
        unsafe { _mm_set1_epi16(value) }
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::u32 {
        unsafe { _mm_set1_epi32(value as i32) }
    }

    #[inline(always)]
    fn splat_i32(self, value: i32) -> Self::i32 {
        unsafe { _mm_set1_epi32(value) }
    }

    #[inline(always)]
    fn splat_u64(self, value: u64) -> Self::u64 {
        unsafe { _mm_set1_epi64x(value as i64) }
    }

    #[inline(always)]
    fn splat_i64(self, value: i64) -> Self::i64 {
        unsafe { _mm_set1_epi64x(value) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u8(self, src: &[u8]) -> Self::u8 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i8(self, src: &[i8]) -> Self::i8 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u16(self, src: &[u16]) -> Self::u16 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i16(self, src: &[i16]) -> Self::i16 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u32(self, src: &[u32]) -> Self::u32 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i32(self, src: &[i32]) -> Self::i32 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u64(self, src: &[u64]) -> Self::u64 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i64(self, src: &[i64]) -> Self::i64 {
        unsafe { _mm_loadu_si128(src.as_ptr() as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u8(self, dst: &mut [u8], value: Self::u8) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i8(self, dst: &mut [i8], value: Self::i8) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u16(self, dst: &mut [u16], value: Self::u16) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i16(self, dst: &mut [i16], value: Self::i16) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u32(self, dst: &mut [u32], value: Self::u32) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i32(self, dst: &mut [i32], value: Self::i32) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u64(self, dst: &mut [u64], value: Self::u64) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i64(self, dst: &mut [i64], value: Self::i64) {
        unsafe { _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, value) }
    }

    #[inline(always)]
    fn bitnot_u8(self, a: Self::u8) -> Self::u8 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i8(self, a: Self::i8) -> Self::i8 {
        unsafe {
            let sign = _mm_cmpgt_epi8(_mm_setzero_si128(), a);
            _mm_sub_epi8(_mm_xor_si128(a, sign), sign)
        }
    }

    #[inline(always)]
    fn neg_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm_sub_epi8(_mm_setzero_si128(), a) }
    }

    #[inline(always)]
    fn bitnot_u16(self, a: Self::u16) -> Self::u16 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i16(self, a: Self::i16) -> Self::i16 {
        unsafe {
            let sign = _mm_srai_epi16(a, 15);
            _mm_sub_epi16(_mm_xor_si128(a, sign), sign)
        }
    }

    #[inline(always)]
    fn neg_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm_sub_epi16(_mm_setzero_si128(), a) }
    }

    #[inline(always)]
    fn bitnot_u32(self, a: Self::u32) -> Self::u32 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i32(self, a: Self::i32) -> Self::i32 {
        unsafe {
            let sign = _mm_srai_epi32(a, 31);
            _mm_sub_epi32(_mm_xor_si128(a, sign), sign)
        }
    }

    #[inline(always)]
    fn neg_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm_sub_epi32(_mm_setzero_si128(), a) }
    }

    #[inline(always)]
    fn bitnot_u64(self, a: Self::u64) -> Self::u64 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i64(self, a: Self::i64) -> Self::i64 {
        let negative = self.lt_i64(a, self.splat_i64(0));
        let sign = self.select_i64(negative, self.splat_i64(-1), self.splat_i64(0));
        self.sub_i64(self.bitxor_i64(a, sign), sign)
    }

    #[inline(always)]
    fn neg_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { _mm_sub_epi64(_mm_setzero_si128(), a) }
    }

    #[inline(always)]
    fn count_ones_u8(self, a: Self::u8) -> Self::u8 {
        unsafe {
            let x = _mm_sub_epi8(a, _mm_and_si128(_mm_srli_epi16(a, 1), _mm_set1_epi8(0x55)));
            let x = _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x33)), _mm_and_si128(_mm_srli_epi16(x, 2), _mm_set1_epi8(0x33)));
            _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x0F)), _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F)))
        }
    }

    #[inline(always)]
    fn count_ones_i8(self, a: Self::i8) -> Self::i8 {
        self.count_ones_u8(a)
    }

    #[inline(always)]
    fn count_ones_u16(self, a: Self::u16) -> Self::u16 {
        unsafe {
            let x = _mm_sub_epi8(a, _mm_and_si128(_mm_srli_epi16(a, 1), _mm_set1_epi8(0x55)));
            let x = _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x33)), _mm_and_si128(_mm_srli_epi16(x, 2), _mm_set1_epi8(0x33)));
            let x = _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x0F)), _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F)));
            _mm_add_epi16(_mm_and_si128(x, _mm_set1_epi16(0x00FF)), _mm_srli_epi16(x, 8))
        }
    }

    #[inline(always)]
    fn count_ones_i16(self, a: Self::i16) -> Self::i16 {
        self.count_ones_u16(a)
    }

    #[inline(always)]
    fn count_ones_u32(self, a: Self::u32) -> Self::u32 {
        unsafe {
            let x = _mm_sub_epi8(a, _mm_and_si128(_mm_srli_epi16(a, 1), _mm_set1_epi8(0x55)));
            let x = _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x33)), _mm_and_si128(_mm_srli_epi16(x, 2), _mm_set1_epi8(0x33)));
            let x = _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x0F)), _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F)));
            let x = _mm_add_epi16(_mm_and_si128(x, _mm_set1_epi16(0x00FF)), _mm_srli_epi16(x, 8));
            _mm_add_epi32(_mm_and_si128(x, _mm_set1_epi32(0x0000FFFF)), _mm_srli_epi32(x, 16))
        }
    }

    #[inline(always)]
    fn count_ones_i32(self, a: Self::i32) -> Self::i32 {
        self.count_ones_u32(a)
    }

    #[inline(always)]
    fn count_ones_u64(self, a: Self::u64) -> Self::u64 {
        unsafe {
            let x = _mm_sub_epi8(a, _mm_and_si128(_mm_srli_epi16(a, 1), _mm_set1_epi8(0x55)));
            let x = _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x33)), _mm_and_si128(_mm_srli_epi16(x, 2), _mm_set1_epi8(0x33)));
            let x = _mm_add_epi8(_mm_and_si128(x, _mm_set1_epi8(0x0F)), _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F)));
            let x = _mm_add_epi16(_mm_and_si128(x, _mm_set1_epi16(0x00FF)), _mm_srli_epi16(x, 8));
            let x = _mm_add_epi32(_mm_and_si128(x, _mm_set1_epi32(0x0000FFFF)), _mm_srli_epi32(x, 16));
            _mm_add_epi64(_mm_and_si128(x, _mm_set1_epi64x(0x00000000FFFFFFFF)), _mm_srli_epi64(x, 32))
        }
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
        let low = self.bitand_u32(a, self.sub_u32(self.splat_u32(0), a));
        self.count_ones_u32(self.sub_u32(low, self.splat_u32(1)))
    }

    #[inline(always)]
    fn trailing_zeros_i32(self, a: Self::i32) -> Self::i32 {
        self.trailing_zeros_u32(a)
    }

    #[inline(always)]
    fn trailing_zeros_u64(self, a: Self::u64) -> Self::u64 {
        let low = self.bitand_u64(a, self.sub_u64(self.splat_u64(0), a));
        self.count_ones_u64(self.sub_u64(low, self.splat_u64(1)))
    }

    #[inline(always)]
    fn trailing_zeros_i64(self, a: Self::i64) -> Self::i64 {
        self.trailing_zeros_u64(a)
    }

    #[inline(always)]
    fn add_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_add_epi8(a, b) }
    }

    #[inline(always)]
    fn sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_sub_epi8(a, b) }
    }

    #[inline(always)]
    fn mul_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe {
            let mask = _mm_set1_epi16(0x00FF);
            let lo = _mm_mullo_epi16(_mm_and_si128(a, mask), _mm_and_si128(b, mask));
            let hi = _mm_mullo_epi16(_mm_srli_epi16::<8>(a), _mm_srli_epi16::<8>(b));
            _mm_or_si128(_mm_and_si128(lo, mask), _mm_slli_epi16::<8>(hi))
        }
    }

    #[inline(always)]
    fn min_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_min_epu8(a, b) }
    }

    #[inline(always)]
    fn max_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_max_epu8(a, b) }
    }

    #[inline(always)]
    fn bitand_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_andnot_si128(a, b) }
    }

    #[inline(always)]
    fn saturating_add_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_adds_epu8(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_subs_epu8(a, b) }
    }

    #[inline(always)]
    fn avg_round_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_avg_epu8(a, b) }
    }

    #[inline(always)]
    fn add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_add_epi8(a, b) }
    }

    #[inline(always)]
    fn sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_sub_epi8(a, b) }
    }

    #[inline(always)]
    fn mul_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        self.mul_u8(a, b)
    }

    #[inline(always)]
    fn min_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe {
            let sign = _mm_set1_epi8(i8::MIN);
            _mm_xor_si128(_mm_min_epu8(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn max_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe {
            let sign = _mm_set1_epi8(i8::MIN);
            _mm_xor_si128(_mm_max_epu8(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn bitand_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_andnot_si128(a, b) }
    }

    #[inline(always)]
    fn saturating_add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_adds_epi8(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_subs_epi8(a, b) }
    }

    #[inline(always)]
    fn avg_round_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe {
            let sign = _mm_set1_epi8(i8::MIN);
            _mm_xor_si128(_mm_avg_epu8(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_add_epi16(a, b) }
    }

    #[inline(always)]
    fn sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_sub_epi16(a, b) }
    }

    #[inline(always)]
    fn mul_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_mullo_epi16(a, b) }
    }

    #[inline(always)]
    fn min_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe {
            let sign = _mm_set1_epi16(i16::MIN);
            _mm_xor_si128(_mm_min_epi16(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn max_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe {
            let sign = _mm_set1_epi16(i16::MIN);
            _mm_xor_si128(_mm_max_epi16(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn bitand_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_andnot_si128(a, b) }
    }

    #[inline(always)]
    fn saturating_add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_adds_epu16(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_subs_epu16(a, b) }
    }

    #[inline(always)]
    fn avg_round_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_avg_epu16(a, b) }
    }

    #[inline(always)]
    fn add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_add_epi16(a, b) }
    }

    #[inline(always)]
    fn sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_sub_epi16(a, b) }
    }

    #[inline(always)]
    fn mul_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_mullo_epi16(a, b) }
    }

    #[inline(always)]
    fn min_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_min_epi16(a, b) }
    }

    #[inline(always)]
    fn max_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_max_epi16(a, b) }
    }

    #[inline(always)]
    fn bitand_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_andnot_si128(a, b) }
    }

    #[inline(always)]
    fn saturating_add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_adds_epi16(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_subs_epi16(a, b) }
    }

    #[inline(always)]
    fn avg_round_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe {
            let sign = _mm_set1_epi16(i16::MIN);
            _mm_xor_si128(_mm_avg_epu16(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn add_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn mul_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe {
            let lo = _mm_mul_epu32(a, b);
            let hi = _mm_mul_epu32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b));
            _mm_unpacklo_epi64(_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi))
        }
    }

    #[inline(always)]
    fn min_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe {
            let sign = _mm_set1_epi32(i32::MIN);
            let mask = _mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign));
            _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a))
        }
    }

    #[inline(always)]
    fn max_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe {
            let sign = _mm_set1_epi32(i32::MIN);
            let mask = _mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign));
            _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
        }
    }

    #[inline(always)]
    fn bitand_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm_andnot_si128(a, b) }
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
    fn avg_round_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe {
            let and = _mm_and_si128(a, b);
            let xor = _mm_xor_si128(a, b);
            let half = _mm_srli_epi32(xor, 1);
            let odd = _mm_and_si128(xor, _mm_set1_epi32(1));
            _mm_add_epi32(and, _mm_add_epi32(half, odd))
        }
    }

    #[inline(always)]
    fn add_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn mul_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        self.mul_u32(a, b)
    }

    #[inline(always)]
    fn min_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe {
            let mask = _mm_cmpgt_epi32(a, b);
            _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a))
        }
    }

    #[inline(always)]
    fn max_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe {
            let mask = _mm_cmpgt_epi32(a, b);
            _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
        }
    }

    #[inline(always)]
    fn bitand_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm_andnot_si128(a, b) }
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
    fn avg_round_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe {
            let and = _mm_and_si128(a, b);
            let xor = _mm_xor_si128(a, b);
            let half = _mm_srai_epi32(xor, 1);
            let odd = _mm_and_si128(xor, _mm_set1_epi32(1));
            _mm_add_epi32(and, _mm_add_epi32(half, odd))
        }
    }

    #[inline(always)]
    fn add_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm_add_epi64(a, b) }
    }

    #[inline(always)]
    fn sub_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn mul_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe {
            let a_hi = _mm_srli_epi64(a, 32);
            let b_hi = _mm_srli_epi64(b, 32);
            let lo = _mm_mul_epu32(a, b);
            let cross = _mm_add_epi64(_mm_mul_epu32(a_hi, b), _mm_mul_epu32(a, b_hi));
            _mm_add_epi64(lo, _mm_slli_epi64(cross, 32))
        }
    }

    #[inline(always)]
    fn min_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe {
            let mask = self.gt_u64(a, b).0;
            _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a))
        }
    }

    #[inline(always)]
    fn max_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe {
            let mask = self.gt_u64(a, b).0;
            _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
        }
    }

    #[inline(always)]
    fn bitand_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm_andnot_si128(a, b) }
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
    fn avg_round_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe {
            let and = _mm_and_si128(a, b);
            let xor = _mm_xor_si128(a, b);
            let half = _mm_srli_epi64(xor, 1);
            let odd = _mm_and_si128(xor, _mm_set1_epi64x(1));
            _mm_add_epi64(and, _mm_add_epi64(half, odd))
        }
    }

    #[inline(always)]
    fn add_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm_add_epi64(a, b) }
    }

    #[inline(always)]
    fn sub_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn mul_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let a_hi = _mm_srli_epi64(a, 32);
            let b_hi = _mm_srli_epi64(b, 32);
            let lo = _mm_mul_epu32(a, b);
            let cross = _mm_add_epi64(_mm_mul_epu32(a_hi, b), _mm_mul_epu32(a, b_hi));
            _mm_add_epi64(lo, _mm_slli_epi64(cross, 32))
        }
    }

    #[inline(always)]
    fn min_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let mask = self.gt_i64(a, b).0;
            _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a))
        }
    }

    #[inline(always)]
    fn max_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let mask = self.gt_i64(a, b).0;
            _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
        }
    }

    #[inline(always)]
    fn bitand_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm_and_si128(a, b) }
    }

    #[inline(always)]
    fn bitor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm_or_si128(a, b) }
    }

    #[inline(always)]
    fn bitxor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm_xor_si128(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm_andnot_si128(a, b) }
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
    fn avg_round_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let sign = _mm_set1_epi64x(i64::MIN);
            _mm_xor_si128(self.avg_round_u64(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn eq_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        unsafe { Sse2MaskI8(_mm_cmpeq_epi8(a, b)) }
    }

    #[inline(always)]
    fn ne_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        self.eq_u8(a, b).not()
    }

    #[inline(always)]
    fn lt_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        self.gt_u8(b, a)
    }

    #[inline(always)]
    fn le_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        self.gt_u8(a, b).not()
    }

    #[inline(always)]
    fn gt_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        unsafe {
            let sign = _mm_set1_epi8(i8::MIN);
            Sse2MaskI8(_mm_cmpgt_epi8(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)))
        }
    }

    #[inline(always)]
    fn ge_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        self.lt_u8(a, b).not()
    }

    #[inline(always)]
    fn eq_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        unsafe { Sse2MaskI8(_mm_cmpeq_epi8(a, b)) }
    }

    #[inline(always)]
    fn ne_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        self.eq_i8(a, b).not()
    }

    #[inline(always)]
    fn lt_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        self.gt_i8(b, a)
    }

    #[inline(always)]
    fn le_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        self.gt_i8(a, b).not()
    }

    #[inline(always)]
    fn gt_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        unsafe { Sse2MaskI8(_mm_cmpgt_epi8(a, b)) }
    }

    #[inline(always)]
    fn ge_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        self.lt_i8(a, b).not()
    }

    #[inline(always)]
    fn eq_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        unsafe { Sse2MaskI16(_mm_cmpeq_epi16(a, b)) }
    }

    #[inline(always)]
    fn ne_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        self.eq_u16(a, b).not()
    }

    #[inline(always)]
    fn lt_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        self.gt_u16(b, a)
    }

    #[inline(always)]
    fn le_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        self.gt_u16(a, b).not()
    }

    #[inline(always)]
    fn gt_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        unsafe {
            let sign = _mm_set1_epi16(i16::MIN);
            Sse2MaskI16(_mm_cmpgt_epi16(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)))
        }
    }

    #[inline(always)]
    fn ge_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        self.lt_u16(a, b).not()
    }

    #[inline(always)]
    fn eq_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        unsafe { Sse2MaskI16(_mm_cmpeq_epi16(a, b)) }
    }

    #[inline(always)]
    fn ne_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        self.eq_i16(a, b).not()
    }

    #[inline(always)]
    fn lt_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        self.gt_i16(b, a)
    }

    #[inline(always)]
    fn le_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        self.gt_i16(a, b).not()
    }

    #[inline(always)]
    fn gt_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        unsafe { Sse2MaskI16(_mm_cmpgt_epi16(a, b)) }
    }

    #[inline(always)]
    fn ge_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        self.lt_i16(a, b).not()
    }

    #[inline(always)]
    fn eq_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        unsafe { Sse2MaskI32(_mm_cmpeq_epi32(a, b)) }
    }

    #[inline(always)]
    fn ne_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        self.eq_u32(a, b).not()
    }

    #[inline(always)]
    fn lt_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        self.gt_u32(b, a)
    }

    #[inline(always)]
    fn le_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        self.gt_u32(a, b).not()
    }

    #[inline(always)]
    fn gt_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        unsafe {
            let sign = _mm_set1_epi32(i32::MIN);
            Sse2MaskI32(_mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)))
        }
    }

    #[inline(always)]
    fn ge_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        self.lt_u32(a, b).not()
    }

    #[inline(always)]
    fn eq_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        unsafe { Sse2MaskI32(_mm_cmpeq_epi32(a, b)) }
    }

    #[inline(always)]
    fn ne_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        self.eq_i32(a, b).not()
    }

    #[inline(always)]
    fn lt_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        self.gt_i32(b, a)
    }

    #[inline(always)]
    fn le_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        self.gt_i32(a, b).not()
    }

    #[inline(always)]
    fn gt_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        unsafe { Sse2MaskI32(_mm_cmpgt_epi32(a, b)) }
    }

    #[inline(always)]
    fn ge_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        self.lt_i32(a, b).not()
    }

    #[inline(always)]
    fn eq_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        unsafe {
            let a_hi = _mm_srli_epi64(a, 32);
            let b_hi = _mm_srli_epi64(b, 32);
            let hi_eq = _mm_cmpeq_epi32(a_hi, b_hi);
            let lo_eq = _mm_cmpeq_epi32(a, b);
            Sse2MaskI64(_mm_shuffle_epi32(_mm_and_si128(hi_eq, lo_eq), 0b10_10_00_00))
        }
    }

    #[inline(always)]
    fn ne_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        self.eq_u64(a, b).not()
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
        unsafe {
            let sign = _mm_set1_epi32(i32::MIN);
            let a_hi = _mm_srli_epi64(a, 32);
            let b_hi = _mm_srli_epi64(b, 32);
            let hi_gt = _mm_cmpgt_epi32(_mm_xor_si128(a_hi, sign), _mm_xor_si128(b_hi, sign));
            let hi_eq = _mm_cmpeq_epi32(a_hi, b_hi);
            let lo_gt = _mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign));
            Sse2MaskI64(_mm_shuffle_epi32(_mm_or_si128(hi_gt, _mm_and_si128(hi_eq, lo_gt)), 0b10_10_00_00))
        }
    }

    #[inline(always)]
    fn ge_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        self.lt_u64(a, b).not()
    }

    #[inline(always)]
    fn eq_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        self.eq_u64(a, b)
    }

    #[inline(always)]
    fn ne_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        self.eq_i64(a, b).not()
    }

    #[inline(always)]
    fn lt_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        self.gt_i64(b, a)
    }

    #[inline(always)]
    fn le_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        self.gt_i64(a, b).not()
    }

    #[inline(always)]
    fn gt_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        unsafe {
            let sign = _mm_set1_epi64x(i64::MIN);
            self.gt_u64(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign))
        }
    }

    #[inline(always)]
    fn ge_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        self.lt_i64(a, b).not()
    }

    #[inline(always)]
    fn shl_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        unsafe {
            if n >= 8 {
                return _mm_setzero_si128();
            }
            let mask = _mm_set1_epi16((0x00FFu16 | (0xFF00u16 << n)) as i16);
            _mm_and_si128(_mm_sll_epi16(a, _mm_cvtsi32_si128(n as i32)), mask)
        }
    }

    #[inline(always)]
    fn shr_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        unsafe {
            if n >= 8 {
                return _mm_setzero_si128();
            }
            let mask = _mm_set1_epi16((0xFF00u16 | (0xFFu16 >> n)) as i16);
            _mm_and_si128(_mm_srl_epi16(a, _mm_cvtsi32_si128(n as i32)), mask)
        }
    }

    #[inline(always)]
    fn shl_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        self.shl_u8(a, n)
    }

    #[inline(always)]
    fn shr_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        unsafe {
            let sign = _mm_cmpgt_epi8(_mm_setzero_si128(), a);
            if n >= 8 {
                return sign;
            }
            let fill = _mm_and_si128(sign, _mm_set1_epi8((0xFFu16 << (8 - n)) as u8 as i8));
            _mm_or_si128(self.shr_u8(a, n), fill)
        }
    }
    #[inline(always)]
    fn shl_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        unsafe { _mm_sll_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        unsafe { _mm_srl_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        unsafe { _mm_sll_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        unsafe { _mm_sra_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        unsafe { _mm_sll_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        unsafe { _mm_srl_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        unsafe { _mm_sll_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        unsafe { _mm_sra_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        unsafe { _mm_sll_epi64(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        unsafe { _mm_srl_epi64(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        unsafe { _mm_sll_epi64(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        let mut data = [0i64; 2];
        self.store_i64(&mut data, a);
        for value in data.iter_mut() {
            *value = if n >= 64 { if *value < 0 { -1 } else { 0 } } else { *value >> n };
        }
        self.load_i64(&data)
    }
    #[inline(always)]
    fn select_u8(self, mask: Self::m8, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn select_i8(self, mask: Self::m8, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn select_u16(self, mask: Self::m16, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn select_i16(self, mask: Self::m16, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn select_u32(self, mask: Self::m32, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn select_i32(self, mask: Self::m32, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn select_u64(self, mask: Self::m64, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn select_i64(self, mask: Self::m64, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm_or_si128(_mm_and_si128(mask.0, a), _mm_andnot_si128(mask.0, b)) }
    }

    #[inline(always)]
    fn widen_low_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        unsafe { _mm_unpacklo_epi8(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    fn widen_high_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        unsafe { _mm_unpackhi_epi8(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    fn widen_low_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        unsafe {
            let sign = _mm_cmpgt_epi8(_mm_setzero_si128(), x);
            _mm_unpacklo_epi8(x, sign)
        }
    }

    #[inline(always)]
    fn widen_high_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        unsafe {
            let sign = _mm_cmpgt_epi8(_mm_setzero_si128(), x);
            _mm_unpackhi_epi8(x, sign)
        }
    }

    #[inline(always)]
    fn widen_low_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        unsafe { _mm_unpacklo_epi16(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    fn widen_high_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        unsafe { _mm_unpackhi_epi16(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    fn widen_low_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        unsafe { _mm_unpacklo_epi16(x, _mm_srai_epi16(x, 15)) }
    }

    #[inline(always)]
    fn widen_high_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        unsafe { _mm_unpackhi_epi16(x, _mm_srai_epi16(x, 15)) }
    }

    #[inline(always)]
    fn widen_low_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        unsafe { _mm_unpacklo_epi32(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    fn widen_high_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        unsafe { _mm_unpackhi_epi32(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    fn widen_low_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        unsafe { _mm_unpacklo_epi32(x, _mm_srai_epi32(x, 31)) }
    }

    #[inline(always)]
    fn widen_high_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        unsafe { _mm_unpackhi_epi32(x, _mm_srai_epi32(x, 31)) }
    }

    #[inline(always)]
    fn narrow_saturating_u16_to_u8(self, lo: Self::u16, hi: Self::u16) -> Self::u8 {
        unsafe {
            let max = _mm_set1_epi16(u8::MAX as i16);
            let lo = _mm_sub_epi16(lo, _mm_subs_epu16(lo, max));
            let hi = _mm_sub_epi16(hi, _mm_subs_epu16(hi, max));
            _mm_packus_epi16(lo, hi)
        }
    }

    #[inline(always)]
    fn narrow_saturating_i16_to_i8(self, lo: Self::i16, hi: Self::i16) -> Self::i8 {
        unsafe { _mm_packs_epi16(lo, hi) }
    }

    #[inline(always)]
    fn narrow_saturating_u32_to_u16(self, lo: Self::u32, hi: Self::u32) -> Self::u16 {
        let max = self.splat_u32(u16::MAX as u32);
        unsafe {
            let bias = _mm_set1_epi32(0x8000);
            let lo = _mm_sub_epi32(self.min_u32(lo, max), bias);
            let hi = _mm_sub_epi32(self.min_u32(hi, max), bias);
            _mm_add_epi16(_mm_packs_epi32(lo, hi), _mm_set1_epi16(i16::MIN))
        }
    }

    #[inline(always)]
    fn narrow_saturating_i32_to_i16(self, lo: Self::i32, hi: Self::i32) -> Self::i16 {
        unsafe { _mm_packs_epi32(lo, hi) }
    }

    #[inline(always)]
    fn narrow_saturating_u64_to_u32(self, lo: Self::u64, hi: Self::u64) -> Self::u32 {
        let mut x = [0u64; 2];
        let mut y = [0u64; 2];
        self.store_u64(&mut x, lo);
        self.store_u64(&mut y, hi);
        let mut output = [0u32; 4];
        for (dst, src) in output.iter_mut().zip(x.iter()) {
            *dst = (*src).min(u32::MAX as u64) as u32;
        }
        for (dst, src) in output.iter_mut().skip(2).zip(y.iter()) {
            *dst = (*src).min(u32::MAX as u64) as u32;
        }
        self.load_u32(&output)
    }

    #[inline(always)]
    fn narrow_saturating_i64_to_i32(self, lo: Self::i64, hi: Self::i64) -> Self::i32 {
        let mut x = [0i64; 2];
        let mut y = [0i64; 2];
        self.store_i64(&mut x, lo);
        self.store_i64(&mut y, hi);
        let mut output = [0i32; 4];
        for (dst, src) in output.iter_mut().zip(x.iter()) {
            *dst = (*src).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        for (dst, src) in output.iter_mut().skip(2).zip(y.iter()) {
            *dst = (*src).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        self.load_i32(&output)
    }

    #[inline(always)]
    fn reduce_sum_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let s = _mm_sad_epu8(a, _mm_setzero_si128());
            _mm_cvtsi128_si32(_mm_add_epi64(s, _mm_srli_si128::<8>(s))) as u8
        }
    }

    #[inline(always)]
    fn reduce_max_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let x = _mm_max_epu8(a, _mm_srli_si128::<8>(a));
            let x = _mm_max_epu8(x, _mm_srli_si128::<4>(x));
            let x = _mm_max_epu8(x, _mm_srli_si128::<2>(x));
            let x = _mm_max_epu8(x, _mm_srli_si128::<1>(x));
            _mm_cvtsi128_si32(x) as u8
        }
    }

    #[inline(always)]
    fn reduce_min_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let x = _mm_min_epu8(a, _mm_srli_si128::<8>(a));
            let x = _mm_min_epu8(x, _mm_srli_si128::<4>(x));
            let x = _mm_min_epu8(x, _mm_srli_si128::<2>(x));
            let x = _mm_min_epu8(x, _mm_srli_si128::<1>(x));
            _mm_cvtsi128_si32(x) as u8
        }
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
    fn extract_u8<const LANE: usize>(self, v: Self::u8) -> u8 {
        assert!(LANE < 16);
        unsafe {
            let dword = match LANE / 4 {
                0 => _mm_shuffle_epi32::<0x00>(v),
                1 => _mm_shuffle_epi32::<0x55>(v),
                2 => _mm_shuffle_epi32::<0xAA>(v),
                _ => _mm_shuffle_epi32::<0xFF>(v),
            };
            ((_mm_cvtsi128_si32(dword) as u32) >> ((LANE % 4) * 8)) as u8
        }
    }

    #[inline(always)]
    fn insert_u8<const LANE: usize>(self, v: Self::u8, x: u8) -> Self::u8 {
        assert!(LANE < 16);
        unsafe {
            let shift = ((LANE % 4) * 8) as i32;
            let dword = match LANE / 4 {
                0 => _mm_setr_epi32(-1, 0, 0, 0),
                1 => _mm_setr_epi32(0, -1, 0, 0),
                2 => _mm_setr_epi32(0, 0, -1, 0),
                _ => _mm_setr_epi32(0, 0, 0, -1),
            };
            let mask = _mm_and_si128(dword, _mm_set1_epi32(0xFF << shift));
            let value = _mm_and_si128(_mm_set1_epi32((x as i32) << shift), mask);
            _mm_or_si128(_mm_andnot_si128(mask, v), value)
        }
    }

    #[inline(always)]
    fn permute_u8(self, a: Self::u8, indices: Self::u8) -> Self::u8 {
        let mut data = [0u8; 16];
        let mut idx = [0u8; 16];
        self.store_u8(&mut data, a);
        self.store_u8(&mut idx, indices);
        let mut out = [0u8; 16];
        for i in 0..16 {
            let index = idx[i] as u64;
            if index < 16 {
                out[i] = data[index as usize];
            }
        }
        self.load_u8(&out)
    }

    #[inline(always)]
    fn shuffle_u8(self, lo: Self::u8, hi: Self::u8, indices: Self::u8) -> Self::u8 {
        let mut lo_data = [0u8; 16];
        let mut hi_data = [0u8; 16];
        let mut idx = [0u8; 16];
        self.store_u8(&mut lo_data, lo);
        self.store_u8(&mut hi_data, hi);
        self.store_u8(&mut idx, indices);
        let mut out = [0u8; 16];
        for i in 0..16 {
            let index = idx[i] as u64;
            out[i] = if index < 16 {
                lo_data[index as usize]
            } else if index < 32 {
                hi_data[(index - 16) as usize]
            } else {
                0
            };
        }
        self.load_u8(&out)
    }

    #[inline(always)]
    fn reduce_sum_i8(self, a: Self::i8) -> i8 {
        self.reduce_sum_u8(a) as i8
    }

    #[inline(always)]
    fn reduce_max_i8(self, a: Self::i8) -> i8 {
        let x = self.max_i8(a, unsafe { _mm_srli_si128::<8>(a) });
        let x = self.max_i8(x, unsafe { _mm_srli_si128::<4>(x) });
        let x = self.max_i8(x, unsafe { _mm_srli_si128::<2>(x) });
        let x = self.max_i8(x, unsafe { _mm_srli_si128::<1>(x) });
        unsafe { _mm_cvtsi128_si32(x) as i8 }
    }

    #[inline(always)]
    fn reduce_min_i8(self, a: Self::i8) -> i8 {
        let x = self.min_i8(a, unsafe { _mm_srli_si128::<8>(a) });
        let x = self.min_i8(x, unsafe { _mm_srli_si128::<4>(x) });
        let x = self.min_i8(x, unsafe { _mm_srli_si128::<2>(x) });
        let x = self.min_i8(x, unsafe { _mm_srli_si128::<1>(x) });
        unsafe { _mm_cvtsi128_si32(x) as i8 }
    }

    #[inline(always)]
    fn shlv_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        let mut data = [0i8; 16];
        let mut shifts = [0i8; 16];
        self.store_i8(&mut data, a);
        self.store_i8(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_i8(&data)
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
    fn extract_i8<const LANE: usize>(self, v: Self::i8) -> i8 {
        assert!(LANE < 16);
        self.extract_u8::<LANE>(v) as i8
    }

    #[inline(always)]
    fn insert_i8<const LANE: usize>(self, v: Self::i8, x: i8) -> Self::i8 {
        assert!(LANE < 16);
        self.insert_u8::<LANE>(v, x as u8)
    }

    #[inline(always)]
    fn permute_i8(self, a: Self::i8, indices: Self::u8) -> Self::i8 {
        let mut data = [0i8; 16];
        let mut idx = [0u8; 16];
        self.store_i8(&mut data, a);
        self.store_u8(&mut idx, indices);
        let mut out = [0i8; 16];
        for i in 0..16 {
            let index = idx[i] as u64;
            if index < 16 {
                out[i] = data[index as usize];
            }
        }
        self.load_i8(&out)
    }

    #[inline(always)]
    fn shuffle_i8(self, lo: Self::i8, hi: Self::i8, indices: Self::u8) -> Self::i8 {
        let mut lo_data = [0i8; 16];
        let mut hi_data = [0i8; 16];
        let mut idx = [0u8; 16];
        self.store_i8(&mut lo_data, lo);
        self.store_i8(&mut hi_data, hi);
        self.store_u8(&mut idx, indices);
        let mut out = [0i8; 16];
        for i in 0..16 {
            let index = idx[i] as u64;
            out[i] = if index < 16 {
                lo_data[index as usize]
            } else if index < 32 {
                hi_data[(index - 16) as usize]
            } else {
                0
            };
        }
        self.load_i8(&out)
    }

    #[inline(always)]
    fn reduce_sum_u16(self, a: Self::u16) -> u16 {
        unsafe {
            let s = _mm_madd_epi16(a, _mm_set1_epi16(1));
            let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
            _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128::<4>(s))) as u16
        }
    }

    #[inline(always)]
    fn reduce_max_u16(self, a: Self::u16) -> u16 {
        let x = self.max_u16(a, unsafe { _mm_srli_si128::<8>(a) });
        let x = self.max_u16(x, unsafe { _mm_srli_si128::<4>(x) });
        let x = self.max_u16(x, unsafe { _mm_srli_si128::<2>(x) });
        unsafe { _mm_cvtsi128_si32(x) as u16 }
    }

    #[inline(always)]
    fn reduce_min_u16(self, a: Self::u16) -> u16 {
        let x = self.min_u16(a, unsafe { _mm_srli_si128::<8>(a) });
        let x = self.min_u16(x, unsafe { _mm_srli_si128::<4>(x) });
        let x = self.min_u16(x, unsafe { _mm_srli_si128::<2>(x) });
        unsafe { _mm_cvtsi128_si32(x) as u16 }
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
    fn extract_u16<const LANE: usize>(self, v: Self::u16) -> u16 {
        assert!(LANE < 8);
        unsafe {
            let dword = match LANE / 2 {
                0 => _mm_shuffle_epi32::<0x00>(v),
                1 => _mm_shuffle_epi32::<0x55>(v),
                2 => _mm_shuffle_epi32::<0xAA>(v),
                _ => _mm_shuffle_epi32::<0xFF>(v),
            };
            ((_mm_cvtsi128_si32(dword) as u32) >> ((LANE % 2) * 16)) as u16
        }
    }

    #[inline(always)]
    fn insert_u16<const LANE: usize>(self, v: Self::u16, x: u16) -> Self::u16 {
        assert!(LANE < 8);
        unsafe {
            let shift = ((LANE % 2) * 16) as i32;
            let dword = match LANE / 2 {
                0 => _mm_setr_epi32(-1, 0, 0, 0),
                1 => _mm_setr_epi32(0, -1, 0, 0),
                2 => _mm_setr_epi32(0, 0, -1, 0),
                _ => _mm_setr_epi32(0, 0, 0, -1),
            };
            let mask = _mm_and_si128(dword, _mm_set1_epi32(0xFFFF << shift));
            let value = _mm_and_si128(_mm_set1_epi32((x as i32) << shift), mask);
            _mm_or_si128(_mm_andnot_si128(mask, v), value)
        }
    }

    #[inline(always)]
    fn permute_u16(self, a: Self::u16, indices: Self::u16) -> Self::u16 {
        let mut data = [0u16; 8];
        let mut idx = [0u16; 8];
        self.store_u16(&mut data, a);
        self.store_u16(&mut idx, indices);
        let mut out = [0u16; 8];
        for i in 0..8 {
            let index = idx[i] as u64;
            if index < 8 {
                out[i] = data[index as usize];
            }
        }
        self.load_u16(&out)
    }

    #[inline(always)]
    fn shuffle_u16(self, lo: Self::u16, hi: Self::u16, indices: Self::u16) -> Self::u16 {
        let mut lo_data = [0u16; 8];
        let mut hi_data = [0u16; 8];
        let mut idx = [0u16; 8];
        self.store_u16(&mut lo_data, lo);
        self.store_u16(&mut hi_data, hi);
        self.store_u16(&mut idx, indices);
        let mut out = [0u16; 8];
        for i in 0..8 {
            let index = idx[i] as u64;
            out[i] = if index < 8 {
                lo_data[index as usize]
            } else if index < 16 {
                hi_data[(index - 8) as usize]
            } else {
                0
            };
        }
        self.load_u16(&out)
    }

    #[inline(always)]
    fn reduce_sum_i16(self, a: Self::i16) -> i16 {
        self.reduce_sum_u16(a) as i16
    }

    #[inline(always)]
    fn reduce_max_i16(self, a: Self::i16) -> i16 {
        unsafe {
            let x = _mm_max_epi16(a, _mm_srli_si128::<8>(a));
            let x = _mm_max_epi16(x, _mm_srli_si128::<4>(x));
            let x = _mm_max_epi16(x, _mm_srli_si128::<2>(x));
            _mm_cvtsi128_si32(x) as i16
        }
    }

    #[inline(always)]
    fn reduce_min_i16(self, a: Self::i16) -> i16 {
        unsafe {
            let x = _mm_min_epi16(a, _mm_srli_si128::<8>(a));
            let x = _mm_min_epi16(x, _mm_srli_si128::<4>(x));
            let x = _mm_min_epi16(x, _mm_srli_si128::<2>(x));
            _mm_cvtsi128_si32(x) as i16
        }
    }

    #[inline(always)]
    fn shlv_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        let mut data = [0i16; 8];
        let mut shifts = [0i16; 8];
        self.store_i16(&mut data, a);
        self.store_i16(&mut shifts, b);
        for i in 0..8 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_i16(&data)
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
    fn extract_i16<const LANE: usize>(self, v: Self::i16) -> i16 {
        assert!(LANE < 8);
        self.extract_u16::<LANE>(v) as i16
    }

    #[inline(always)]
    fn insert_i16<const LANE: usize>(self, v: Self::i16, x: i16) -> Self::i16 {
        assert!(LANE < 8);
        self.insert_u16::<LANE>(v, x as u16)
    }

    #[inline(always)]
    fn permute_i16(self, a: Self::i16, indices: Self::u16) -> Self::i16 {
        let mut data = [0i16; 8];
        let mut idx = [0u16; 8];
        self.store_i16(&mut data, a);
        self.store_u16(&mut idx, indices);
        let mut out = [0i16; 8];
        for i in 0..8 {
            let index = idx[i] as u64;
            if index < 8 {
                out[i] = data[index as usize];
            }
        }
        self.load_i16(&out)
    }

    #[inline(always)]
    fn shuffle_i16(self, lo: Self::i16, hi: Self::i16, indices: Self::u16) -> Self::i16 {
        let mut lo_data = [0i16; 8];
        let mut hi_data = [0i16; 8];
        let mut idx = [0u16; 8];
        self.store_i16(&mut lo_data, lo);
        self.store_i16(&mut hi_data, hi);
        self.store_u16(&mut idx, indices);
        let mut out = [0i16; 8];
        for i in 0..8 {
            let index = idx[i] as u64;
            out[i] = if index < 8 {
                lo_data[index as usize]
            } else if index < 16 {
                hi_data[(index - 8) as usize]
            } else {
                0
            };
        }
        self.load_i16(&out)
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
    fn extract_u32<const LANE: usize>(self, v: Self::u32) -> u32 {
        assert!(LANE < 4);
        unsafe {
            let dword = match LANE {
                0 => _mm_shuffle_epi32::<0x00>(v),
                1 => _mm_shuffle_epi32::<0x55>(v),
                2 => _mm_shuffle_epi32::<0xAA>(v),
                _ => _mm_shuffle_epi32::<0xFF>(v),
            };
            _mm_cvtsi128_si32(dword) as u32
        }
    }

    #[inline(always)]
    fn insert_u32<const LANE: usize>(self, v: Self::u32, x: u32) -> Self::u32 {
        assert!(LANE < 4);
        unsafe {
            let mask = match LANE {
                0 => _mm_setr_epi32(-1, 0, 0, 0),
                1 => _mm_setr_epi32(0, -1, 0, 0),
                2 => _mm_setr_epi32(0, 0, -1, 0),
                _ => _mm_setr_epi32(0, 0, 0, -1),
            };
            _mm_or_si128(_mm_andnot_si128(mask, v), _mm_and_si128(mask, _mm_set1_epi32(x as i32)))
        }
    }

    #[inline(always)]
    fn permute_u32(self, a: Self::u32, indices: Self::u32) -> Self::u32 {
        let mut data = [0u32; 4];
        let mut idx = [0u32; 4];
        self.store_u32(&mut data, a);
        self.store_u32(&mut idx, indices);
        let mut out = [0u32; 4];
        for i in 0..4 {
            let index = idx[i] as u64;
            if index < 4 {
                out[i] = data[index as usize];
            }
        }
        self.load_u32(&out)
    }

    #[inline(always)]
    fn shuffle_u32(self, lo: Self::u32, hi: Self::u32, indices: Self::u32) -> Self::u32 {
        let mut lo_data = [0u32; 4];
        let mut hi_data = [0u32; 4];
        let mut idx = [0u32; 4];
        self.store_u32(&mut lo_data, lo);
        self.store_u32(&mut hi_data, hi);
        self.store_u32(&mut idx, indices);
        let mut out = [0u32; 4];
        for i in 0..4 {
            let index = idx[i] as u64;
            out[i] = if index < 4 {
                lo_data[index as usize]
            } else if index < 8 {
                hi_data[(index - 4) as usize]
            } else {
                0
            };
        }
        self.load_u32(&out)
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
    fn shlv_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        let mut data = [0i32; 4];
        let mut shifts = [0i32; 4];
        self.store_i32(&mut data, a);
        self.store_i32(&mut shifts, b);
        for i in 0..4 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 32 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_i32(&data)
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
    fn extract_i32<const LANE: usize>(self, v: Self::i32) -> i32 {
        assert!(LANE < 4);
        self.extract_u32::<LANE>(v) as i32
    }

    #[inline(always)]
    fn insert_i32<const LANE: usize>(self, v: Self::i32, x: i32) -> Self::i32 {
        assert!(LANE < 4);
        self.insert_u32::<LANE>(v, x as u32)
    }

    #[inline(always)]
    fn permute_i32(self, a: Self::i32, indices: Self::u32) -> Self::i32 {
        let mut data = [0i32; 4];
        let mut idx = [0u32; 4];
        self.store_i32(&mut data, a);
        self.store_u32(&mut idx, indices);
        let mut out = [0i32; 4];
        for i in 0..4 {
            let index = idx[i] as u64;
            if index < 4 {
                out[i] = data[index as usize];
            }
        }
        self.load_i32(&out)
    }

    #[inline(always)]
    fn shuffle_i32(self, lo: Self::i32, hi: Self::i32, indices: Self::u32) -> Self::i32 {
        let mut lo_data = [0i32; 4];
        let mut hi_data = [0i32; 4];
        let mut idx = [0u32; 4];
        self.store_i32(&mut lo_data, lo);
        self.store_i32(&mut hi_data, hi);
        self.store_u32(&mut idx, indices);
        let mut out = [0i32; 4];
        for i in 0..4 {
            let index = idx[i] as u64;
            out[i] = if index < 4 {
                lo_data[index as usize]
            } else if index < 8 {
                hi_data[(index - 4) as usize]
            } else {
                0
            };
        }
        self.load_i32(&out)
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
    fn extract_u64<const LANE: usize>(self, v: Self::u64) -> u64 {
        assert!(LANE < 2);
        unsafe {
            let (lo, hi) = match LANE {
                0 => (_mm_cvtsi128_si32(v), _mm_cvtsi128_si32(_mm_srli_si128::<4>(v))),
                _ => (_mm_cvtsi128_si32(_mm_srli_si128::<8>(v)), _mm_cvtsi128_si32(_mm_srli_si128::<12>(v))),
            };
            (lo as u32 as u64) | ((hi as u32 as u64) << 32)
        }
    }

    #[inline(always)]
    fn insert_u64<const LANE: usize>(self, v: Self::u64, x: u64) -> Self::u64 {
        assert!(LANE < 2);
        let lo = x as u32 as i32;
        let hi = (x >> 32) as u32 as i32;
        unsafe {
            match LANE {
                0 => _mm_set_epi32(_mm_cvtsi128_si32(_mm_srli_si128::<12>(v)), _mm_cvtsi128_si32(_mm_srli_si128::<8>(v)), hi, lo),
                _ => _mm_set_epi32(hi, lo, _mm_cvtsi128_si32(_mm_srli_si128::<4>(v)), _mm_cvtsi128_si32(v)),
            }
        }
    }

    #[inline(always)]
    fn permute_u64(self, a: Self::u64, indices: Self::u64) -> Self::u64 {
        let mut data = [0u64; 2];
        let mut idx = [0u64; 2];
        self.store_u64(&mut data, a);
        self.store_u64(&mut idx, indices);
        let mut out = [0u64; 2];
        for i in 0..2 {
            let index = idx[i];
            if index < 2 {
                out[i] = data[index as usize];
            }
        }
        self.load_u64(&out)
    }

    #[inline(always)]
    fn shuffle_u64(self, lo: Self::u64, hi: Self::u64, indices: Self::u64) -> Self::u64 {
        let mut lo_data = [0u64; 2];
        let mut hi_data = [0u64; 2];
        let mut idx = [0u64; 2];
        self.store_u64(&mut lo_data, lo);
        self.store_u64(&mut hi_data, hi);
        self.store_u64(&mut idx, indices);
        let mut out = [0u64; 2];
        for i in 0..2 {
            let index = idx[i];
            out[i] = if index < 2 {
                lo_data[index as usize]
            } else if index < 4 {
                hi_data[(index - 2) as usize]
            } else {
                0
            };
        }
        self.load_u64(&out)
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
    fn shlv_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        let mut data = [0i64; 2];
        let mut shifts = [0i64; 2];
        self.store_i64(&mut data, a);
        self.store_i64(&mut shifts, b);
        for i in 0..2 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 64 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_i64(&data)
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
    fn extract_i64<const LANE: usize>(self, v: Self::i64) -> i64 {
        assert!(LANE < 2);
        self.extract_u64::<LANE>(v) as i64
    }

    #[inline(always)]
    fn insert_i64<const LANE: usize>(self, v: Self::i64, x: i64) -> Self::i64 {
        assert!(LANE < 2);
        self.insert_u64::<LANE>(v, x as u64)
    }

    #[inline(always)]
    fn permute_i64(self, a: Self::i64, indices: Self::u64) -> Self::i64 {
        let mut data = [0i64; 2];
        let mut idx = [0u64; 2];
        self.store_i64(&mut data, a);
        self.store_u64(&mut idx, indices);
        let mut out = [0i64; 2];
        for i in 0..2 {
            let index = idx[i];
            if index < 2 {
                out[i] = data[index as usize];
            }
        }
        self.load_i64(&out)
    }

    #[inline(always)]
    fn shuffle_i64(self, lo: Self::i64, hi: Self::i64, indices: Self::u64) -> Self::i64 {
        let mut lo_data = [0i64; 2];
        let mut hi_data = [0i64; 2];
        let mut idx = [0u64; 2];
        self.store_i64(&mut lo_data, lo);
        self.store_i64(&mut hi_data, hi);
        self.store_u64(&mut idx, indices);
        let mut out = [0i64; 2];
        for i in 0..2 {
            let index = idx[i];
            out[i] = if index < 2 {
                lo_data[index as usize]
            } else if index < 4 {
                hi_data[(index - 2) as usize]
            } else {
                0
            };
        }
        self.load_i64(&out)
    }
}

impl Simd for Sse2 {}

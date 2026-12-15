use crate::traits::{FloatSimd, IntegerSimd, MaskSimd, Simd};
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[derive(Copy, Clone)]
pub struct AvxMaskF32(__m256);

impl MaskSimd for AvxMaskF32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm256_castsi256_ps(_mm256_set1_epi32(if v { -1 } else { 0 }))) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm256_and_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm256_xor_ps(self.0, _mm256_castsi256_ps(_mm256_set1_epi32(-1)))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm256_movemask_ps(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm256_movemask_ps(self.0) == 0b1111_1111 }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct AvxMaskF64(__m256d);

impl MaskSimd for AvxMaskF64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm256_castsi256_pd(_mm256_set1_epi64x(if v { -1 } else { 0 }))) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm256_and_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm256_xor_pd(self.0, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm256_movemask_pd(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm256_movemask_pd(self.0) == 0b1111 }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct AvxMaskI8(__m256i);

impl MaskSimd for AvxMaskI8 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm256_set1_epi8(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm256_and_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, _mm256_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) == -1 }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct AvxMaskI16(__m256i);

impl MaskSimd for AvxMaskI16 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm256_set1_epi16(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm256_and_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, _mm256_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) == -1 }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct AvxMaskI32(__m256i);

impl MaskSimd for AvxMaskI32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm256_set1_epi32(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm256_and_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, _mm256_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) == -1 }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct AvxMaskI64(__m256i);

impl MaskSimd for AvxMaskI64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        unsafe { Self(_mm256_set1_epi64x(if v { -1 } else { 0 })) }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        unsafe { Self(_mm256_and_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn not(self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, _mm256_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_si256(self.0, other.0)) }
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) != 0 }
    }

    #[inline(always)]
    fn all(self) -> bool {
        unsafe { _mm256_movemask_epi8(self.0) == -1 }
    }
}

#[derive(Clone, Copy)]
pub struct Avx2Fma;

impl FloatSimd for Avx2Fma {
    type f32 = __m256;
    type f64 = __m256d;

    type mf32 = AvxMaskF32;
    type mf64 = AvxMaskF64;

    const f32_lanes: usize = 8;
    const f64_lanes: usize = 4;

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::f32 {
        unsafe { _mm256_set1_ps(value) }
    }

    #[inline(always)]
    fn splat_f64(self, value: f64) -> Self::f64 {
        unsafe { _mm256_set1_pd(value) }
    }

    #[inline(always)]
    fn load_f32(self, src: &[f32]) -> Self::f32 {
        assert!(src.len() >= Self::f32_lanes);
        unsafe { _mm256_loadu_ps(src.as_ptr()) }
    }

    #[inline(always)]
    fn load_f64(self, src: &[f64]) -> Self::f64 {
        assert!(src.len() >= Self::f64_lanes);
        unsafe { _mm256_loadu_pd(src.as_ptr()) }
    }

    #[inline(always)]
    fn store_f32(self, dst: &mut [f32], value: Self::f32) {
        assert!(dst.len() >= Self::f32_lanes);
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), value) };
    }

    #[inline(always)]
    fn store_f64(self, dst: &mut [f64], value: Self::f64) {
        assert!(dst.len() >= Self::f64_lanes);
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), value) };
    }

    #[inline(always)]
    unsafe fn load_unchecked_f32(self, src: &[f32]) -> Self::f32 {
        unsafe { _mm256_loadu_ps(src.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_f64(self, src: &[f64]) -> Self::f64 {
        unsafe { _mm256_loadu_pd(src.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f32(self, src: *const f32) -> Self::f32 {
        unsafe { _mm256_loadu_ps(src) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f64(self, src: *const f64) -> Self::f64 {
        unsafe { _mm256_loadu_pd(src) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f32(self, dst: &mut [f32], value: Self::f32) {
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f64(self, dst: &mut [f64], value: Self::f64) {
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f32(self, dst: *mut f32, value: Self::f32) {
        unsafe { _mm256_storeu_ps(dst, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f64(self, dst: *mut f64, value: Self::f64) {
        unsafe { _mm256_storeu_pd(dst, value) }
    }

    #[inline(always)]
    fn abs_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0), a) }
    }

    #[inline(always)]
    fn abs_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm256_andnot_pd(_mm256_set1_pd(-0.0), a) }
    }

    #[inline(always)]
    fn add_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_add_ps(a, b) }
    }

    #[inline(always)]
    fn add_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_add_pd(a, b) }
    }

    #[inline(always)]
    fn sub_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_sub_ps(a, b) }
    }

    #[inline(always)]
    fn sub_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_sub_pd(a, b) }
    }

    #[inline(always)]
    fn mul_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_mul_ps(a, b) }
    }

    #[inline(always)]
    fn mul_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_mul_pd(a, b) }
    }

    #[inline(always)]
    fn div_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_div_ps(a, b) }
    }

    #[inline(always)]
    fn div_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_div_pd(a, b) }
    }

    #[inline(always)]
    fn max_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_max_ps(a, b) }
    }

    #[inline(always)]
    fn max_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_max_pd(a, b) }
    }

    #[inline(always)]
    fn min_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_min_ps(a, b) }
    }

    #[inline(always)]
    fn min_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_min_pd(a, b) }
    }

    #[inline(always)]
    fn neg_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm256_xor_ps(a, _mm256_set1_ps(-0.0)) }
    }

    #[inline(always)]
    fn neg_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm256_xor_pd(a, _mm256_set1_pd(-0.0)) }
    }

    #[inline(always)]
    fn sqrt_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm256_sqrt_ps(a) }
    }

    #[inline(always)]
    fn sqrt_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm256_sqrt_pd(a) }
    }

    #[inline(always)]
    fn mul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm256_fmadd_ps(a, b, c) }
    }

    #[inline(always)]
    fn mul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm256_fmadd_pd(a, b, c) }
    }

    #[inline(always)]
    fn mul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm256_fmsub_ps(a, b, c) }
    }

    #[inline(always)]
    fn mul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm256_fmsub_pd(a, b, c) }
    }

    #[inline(always)]
    fn nmul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm256_fnmadd_ps(a, b, c) }
    }

    #[inline(always)]
    fn nmul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm256_fnmadd_pd(a, b, c) }
    }

    #[inline(always)]
    fn nmul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm256_fnmsub_ps(a, b, c) }
    }

    #[inline(always)]
    fn nmul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm256_fnmsub_pd(a, b, c) }
    }

    #[inline(always)]
    fn eq_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { AvxMaskF32(_mm256_cmp_ps::<_CMP_EQ_OQ>(a, b)) }
    }

    #[inline(always)]
    fn eq_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { AvxMaskF64(_mm256_cmp_pd::<_CMP_EQ_OQ>(a, b)) }
    }

    #[inline(always)]
    fn ge_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { AvxMaskF32(_mm256_cmp_ps::<_CMP_GE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn ge_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { AvxMaskF64(_mm256_cmp_pd::<_CMP_GE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn gt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { AvxMaskF32(_mm256_cmp_ps::<_CMP_GT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn gt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { AvxMaskF64(_mm256_cmp_pd::<_CMP_GT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn le_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { AvxMaskF32(_mm256_cmp_ps::<_CMP_LE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn le_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { AvxMaskF64(_mm256_cmp_pd::<_CMP_LE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn lt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { AvxMaskF32(_mm256_cmp_ps::<_CMP_LT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn lt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { AvxMaskF64(_mm256_cmp_pd::<_CMP_LT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn ne_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { AvxMaskF32(_mm256_cmp_ps::<_CMP_NEQ_UQ>(a, b)) }
    }

    #[inline(always)]
    fn ne_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { AvxMaskF64(_mm256_cmp_pd::<_CMP_NEQ_UQ>(a, b)) }
    }

    #[inline(always)]
    fn select_f32(self, mask: Self::mf32, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_blendv_ps(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_f64(self, mask: Self::mf64, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_blendv_pd(b, a, mask.0) }
    }

    #[inline(always)]
    fn bitand_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_and_ps(a, b) }
    }

    #[inline(always)]
    fn bitor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_or_ps(a, b) }
    }

    #[inline(always)]
    fn bitxor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_xor_ps(a, b) }
    }

    #[inline(always)]
    fn bitand_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_and_pd(a, b) }
    }

    #[inline(always)]
    fn bitor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_or_pd(a, b) }
    }

    #[inline(always)]
    fn bitxor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_xor_pd(a, b) }
    }

    #[inline(always)]
    fn bitnot_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm256_xor_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn bitnot_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))) }
    }

    #[inline(always)]
    fn bitandnot_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm256_andnot_ps(a, b) }
    }

    #[inline(always)]
    fn bitandnot_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm256_andnot_pd(a, b) }
    }

    #[inline(always)]
    fn reduce_max_f32(self, a: Self::f32) -> f32 {
        unsafe {
            let s = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_max_ss(s, _mm_movehdup_ps(s));
            _mm_cvtss_f32(s)
        }
    }

    #[inline(always)]
    fn reduce_max_f64(self, a: Self::f64) -> f64 {
        unsafe {
            let s = _mm_max_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd::<1>(a));
            let s = _mm_max_sd(s, _mm_unpackhi_pd(s, s));
            _mm_cvtsd_f64(s)
        }
    }

    #[inline(always)]
    fn reduce_min_f32(self, a: Self::f32) -> f32 {
        unsafe {
            let s = _mm_min_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let s = _mm_min_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_min_ss(s, _mm_movehdup_ps(s));
            _mm_cvtss_f32(s)
        }
    }

    #[inline(always)]
    fn reduce_min_f64(self, a: Self::f64) -> f64 {
        unsafe {
            let s = _mm_min_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd::<1>(a));
            let s = _mm_min_sd(s, _mm_unpackhi_pd(s, s));
            _mm_cvtsd_f64(s)
        }
    }

    #[inline(always)]
    fn reduce_sum_f32(self, a: Self::f32) -> f32 {
        unsafe {
            let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_movehdup_ps(s));
            _mm_cvtss_f32(s)
        }
    }

    #[inline(always)]
    fn reduce_sum_f64(self, a: Self::f64) -> f64 {
        unsafe {
            let s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd::<1>(a));
            let s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
            _mm_cvtsd_f64(s)
        }
    }

    #[inline(always)]
    fn extract_f32<const LANE: usize>(self, v: Self::f32) -> f32 {
        assert!(LANE < 8);
        unsafe {
            let dword = _mm256_permutevar8x32_epi32(_mm256_castps_si256(v), _mm256_set1_epi32(LANE as i32));
            f32::from_bits(_mm256_cvtsi256_si32(dword) as u32)
        }
    }

    #[inline(always)]
    fn insert_f32<const LANE: usize>(self, v: Self::f32, x: f32) -> Self::f32 {
        assert!(LANE < 8);
        unsafe {
            let mask = _mm256_cmpeq_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(LANE as i32));
            _mm256_castsi256_ps(_mm256_blendv_epi8(_mm256_castps_si256(v), _mm256_set1_epi32(x.to_bits() as i32), mask))
        }
    }

    #[inline(always)]
    fn extract_f64<const LANE: usize>(self, v: Self::f64) -> f64 {
        assert!(LANE < 4);
        unsafe { f64::from_bits(self.extract_u64::<LANE>(_mm256_castpd_si256(v))) }
    }

    #[inline(always)]
    fn insert_f64<const LANE: usize>(self, v: Self::f64, x: f64) -> Self::f64 {
        assert!(LANE < 4);
        unsafe { _mm256_castsi256_pd(self.insert_u64::<LANE>(_mm256_castpd_si256(v), x.to_bits())) }
    }
}

impl IntegerSimd for Avx2Fma {
    type u8 = __m256i;
    type i8 = __m256i;
    type u16 = __m256i;
    type i16 = __m256i;
    type u32 = __m256i;
    type i32 = __m256i;
    type u64 = __m256i;
    type i64 = __m256i;

    type m8 = AvxMaskI8;
    type m16 = AvxMaskI16;
    type m32 = AvxMaskI32;
    type m64 = AvxMaskI64;

    const b8_lanes: usize = 32;
    const b16_lanes: usize = 16;
    const b32_lanes: usize = 8;
    const b64_lanes: usize = 4;

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u8(self, src: *const u8) -> Self::u8 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i8(self, src: *const i8) -> Self::i8 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u16(self, src: *const u16) -> Self::u16 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i16(self, src: *const i16) -> Self::i16 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u32(self, src: *const u32) -> Self::u32 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i32(self, src: *const i32) -> Self::i32 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u64(self, src: *const u64) -> Self::u64 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i64(self, src: *const i64) -> Self::i64 {
        unsafe { _mm256_loadu_si256(src as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u8(self, dst: *mut u8, value: Self::u8) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i8(self, dst: *mut i8, value: Self::i8) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u16(self, dst: *mut u16, value: Self::u16) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i16(self, dst: *mut i16, value: Self::i16) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u32(self, dst: *mut u32, value: Self::u32) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i32(self, dst: *mut i32, value: Self::i32) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u64(self, dst: *mut u64, value: Self::u64) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i64(self, dst: *mut i64, value: Self::i64) {
        unsafe { _mm256_storeu_si256(dst as *mut __m256i, value) }
    }

    #[inline(always)]
    fn splat_u8(self, value: u8) -> Self::u8 {
        unsafe { _mm256_set1_epi8(value as i8) }
    }

    #[inline(always)]
    fn splat_i8(self, value: i8) -> Self::i8 {
        unsafe { _mm256_set1_epi8(value) }
    }

    #[inline(always)]
    fn splat_u16(self, value: u16) -> Self::u16 {
        unsafe { _mm256_set1_epi16(value as i16) }
    }

    #[inline(always)]
    fn splat_i16(self, value: i16) -> Self::i16 {
        unsafe { _mm256_set1_epi16(value) }
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::u32 {
        unsafe { _mm256_set1_epi32(value as i32) }
    }

    #[inline(always)]
    fn splat_i32(self, value: i32) -> Self::i32 {
        unsafe { _mm256_set1_epi32(value) }
    }

    #[inline(always)]
    fn splat_u64(self, value: u64) -> Self::u64 {
        unsafe { _mm256_set1_epi64x(value as i64) }
    }

    #[inline(always)]
    fn splat_i64(self, value: i64) -> Self::i64 {
        unsafe { _mm256_set1_epi64x(value) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u8(self, src: &[u8]) -> Self::u8 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i8(self, src: &[i8]) -> Self::i8 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u16(self, src: &[u16]) -> Self::u16 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i16(self, src: &[i16]) -> Self::i16 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u32(self, src: &[u32]) -> Self::u32 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i32(self, src: &[i32]) -> Self::i32 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u64(self, src: &[u64]) -> Self::u64 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i64(self, src: &[i64]) -> Self::i64 {
        unsafe { _mm256_loadu_si256(src.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u8(self, dst: &mut [u8], value: Self::u8) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i8(self, dst: &mut [i8], value: Self::i8) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u16(self, dst: &mut [u16], value: Self::u16) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i16(self, dst: &mut [i16], value: Self::i16) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u32(self, dst: &mut [u32], value: Self::u32) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i32(self, dst: &mut [i32], value: Self::i32) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u64(self, dst: &mut [u64], value: Self::u64) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i64(self, dst: &mut [i64], value: Self::i64) {
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, value) }
    }

    #[inline(always)]
    fn bitnot_u8(self, a: Self::u8) -> Self::u8 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm256_abs_epi8(a) }
    }

    #[inline(always)]
    fn neg_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm256_sub_epi8(_mm256_setzero_si256(), a) }
    }

    #[inline(always)]
    fn bitnot_u16(self, a: Self::u16) -> Self::u16 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm256_abs_epi16(a) }
    }

    #[inline(always)]
    fn neg_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm256_sub_epi16(_mm256_setzero_si256(), a) }
    }

    #[inline(always)]
    fn bitnot_u32(self, a: Self::u32) -> Self::u32 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm256_abs_epi32(a) }
    }

    #[inline(always)]
    fn neg_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm256_sub_epi32(_mm256_setzero_si256(), a) }
    }

    #[inline(always)]
    fn bitnot_u64(self, a: Self::u64) -> Self::u64 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { _mm256_xor_si256(a, _mm256_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i64(self, a: Self::i64) -> Self::i64 {
        let negative = self.lt_i64(a, self.splat_i64(0));
        let sign = self.select_i64(negative, self.splat_i64(-1), self.splat_i64(0));
        self.sub_i64(self.bitxor_i64(a, sign), sign)
    }

    #[inline(always)]
    fn neg_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { _mm256_sub_epi64(_mm256_setzero_si256(), a) }
    }

    #[inline(always)]
    fn count_ones_u8(self, a: Self::u8) -> Self::u8 {
        unsafe {
            let x = _mm256_sub_epi8(a, _mm256_and_si256(_mm256_srli_epi16(a, 1), _mm256_set1_epi8(0x55)));
            let x = _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x33)),
                _mm256_and_si256(_mm256_srli_epi16(x, 2), _mm256_set1_epi8(0x33)),
            );
            _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x0F)),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), _mm256_set1_epi8(0x0F)),
            )
        }
    }

    #[inline(always)]
    fn count_ones_i8(self, a: Self::i8) -> Self::i8 {
        self.count_ones_u8(a)
    }

    #[inline(always)]
    fn count_ones_u16(self, a: Self::u16) -> Self::u16 {
        unsafe {
            let x = _mm256_sub_epi8(a, _mm256_and_si256(_mm256_srli_epi16(a, 1), _mm256_set1_epi8(0x55)));
            let x = _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x33)),
                _mm256_and_si256(_mm256_srli_epi16(x, 2), _mm256_set1_epi8(0x33)),
            );
            let x = _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x0F)),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), _mm256_set1_epi8(0x0F)),
            );
            _mm256_add_epi16(_mm256_and_si256(x, _mm256_set1_epi16(0x00FF)), _mm256_srli_epi16(x, 8))
        }
    }

    #[inline(always)]
    fn count_ones_i16(self, a: Self::i16) -> Self::i16 {
        self.count_ones_u16(a)
    }

    #[inline(always)]
    fn count_ones_u32(self, a: Self::u32) -> Self::u32 {
        unsafe {
            let x = _mm256_sub_epi8(a, _mm256_and_si256(_mm256_srli_epi16(a, 1), _mm256_set1_epi8(0x55)));
            let x = _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x33)),
                _mm256_and_si256(_mm256_srli_epi16(x, 2), _mm256_set1_epi8(0x33)),
            );
            let x = _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x0F)),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), _mm256_set1_epi8(0x0F)),
            );
            let x = _mm256_add_epi16(_mm256_and_si256(x, _mm256_set1_epi16(0x00FF)), _mm256_srli_epi16(x, 8));
            _mm256_add_epi32(_mm256_and_si256(x, _mm256_set1_epi32(0x0000FFFF)), _mm256_srli_epi32(x, 16))
        }
    }

    #[inline(always)]
    fn count_ones_i32(self, a: Self::i32) -> Self::i32 {
        self.count_ones_u32(a)
    }

    #[inline(always)]
    fn count_ones_u64(self, a: Self::u64) -> Self::u64 {
        unsafe {
            let x = _mm256_sub_epi8(a, _mm256_and_si256(_mm256_srli_epi16(a, 1), _mm256_set1_epi8(0x55)));
            let x = _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x33)),
                _mm256_and_si256(_mm256_srli_epi16(x, 2), _mm256_set1_epi8(0x33)),
            );
            let x = _mm256_add_epi8(
                _mm256_and_si256(x, _mm256_set1_epi8(0x0F)),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), _mm256_set1_epi8(0x0F)),
            );
            let x = _mm256_add_epi16(_mm256_and_si256(x, _mm256_set1_epi16(0x00FF)), _mm256_srli_epi16(x, 8));
            let x = _mm256_add_epi32(_mm256_and_si256(x, _mm256_set1_epi32(0x0000FFFF)), _mm256_srli_epi32(x, 16));
            _mm256_add_epi64(_mm256_and_si256(x, _mm256_set1_epi64x(0x00000000FFFFFFFF)), _mm256_srli_epi64(x, 32))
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
        unsafe { _mm256_add_epi8(a, b) }
    }

    #[inline(always)]
    fn sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_sub_epi8(a, b) }
    }

    #[inline(always)]
    fn mul_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe {
            let mask = _mm256_set1_epi16(0x00FF);
            let lo = _mm256_mullo_epi16(_mm256_and_si256(a, mask), _mm256_and_si256(b, mask));
            let hi = _mm256_mullo_epi16(_mm256_srli_epi16::<8>(a), _mm256_srli_epi16::<8>(b));
            _mm256_or_si256(_mm256_and_si256(lo, mask), _mm256_slli_epi16::<8>(hi))
        }
    }

    #[inline(always)]
    fn min_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_min_epu8(a, b) }
    }

    #[inline(always)]
    fn max_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_max_epu8(a, b) }
    }

    #[inline(always)]
    fn bitand_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_andnot_si256(a, b) }
    }

    #[inline(always)]
    fn saturating_add_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_adds_epu8(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_subs_epu8(a, b) }
    }

    #[inline(always)]
    fn avg_round_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_avg_epu8(a, b) }
    }

    #[inline(always)]
    fn add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_add_epi8(a, b) }
    }

    #[inline(always)]
    fn sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_sub_epi8(a, b) }
    }

    #[inline(always)]
    fn mul_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        self.mul_u8(a, b)
    }

    #[inline(always)]
    fn min_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_min_epi8(a, b) }
    }

    #[inline(always)]
    fn max_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_max_epi8(a, b) }
    }

    #[inline(always)]
    fn bitand_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_andnot_si256(a, b) }
    }

    #[inline(always)]
    fn saturating_add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_adds_epi8(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_subs_epi8(a, b) }
    }

    #[inline(always)]
    fn avg_round_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe {
            let sign = _mm256_set1_epi8(i8::MIN);
            _mm256_xor_si256(_mm256_avg_epu8(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_add_epi16(a, b) }
    }

    #[inline(always)]
    fn sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_sub_epi16(a, b) }
    }

    #[inline(always)]
    fn mul_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_mullo_epi16(a, b) }
    }

    #[inline(always)]
    fn min_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_min_epu16(a, b) }
    }

    #[inline(always)]
    fn max_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_max_epu16(a, b) }
    }

    #[inline(always)]
    fn bitand_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_andnot_si256(a, b) }
    }

    #[inline(always)]
    fn saturating_add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_adds_epu16(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_subs_epu16(a, b) }
    }

    #[inline(always)]
    fn avg_round_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_avg_epu16(a, b) }
    }

    #[inline(always)]
    fn add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_add_epi16(a, b) }
    }

    #[inline(always)]
    fn sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_sub_epi16(a, b) }
    }

    #[inline(always)]
    fn mul_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_mullo_epi16(a, b) }
    }

    #[inline(always)]
    fn min_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_min_epi16(a, b) }
    }

    #[inline(always)]
    fn max_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_max_epi16(a, b) }
    }

    #[inline(always)]
    fn bitand_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_andnot_si256(a, b) }
    }

    #[inline(always)]
    fn saturating_add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_adds_epi16(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_subs_epi16(a, b) }
    }

    #[inline(always)]
    fn avg_round_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe {
            let sign = _mm256_set1_epi16(i16::MIN);
            _mm256_xor_si256(_mm256_avg_epu16(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn add_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn mul_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_mullo_epi32(a, b) }
    }

    #[inline(always)]
    fn min_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_min_epu32(a, b) }
    }

    #[inline(always)]
    fn max_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_max_epu32(a, b) }
    }

    #[inline(always)]
    fn bitand_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_andnot_si256(a, b) }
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
            let and = _mm256_and_si256(a, b);
            let xor = _mm256_xor_si256(a, b);
            let half = _mm256_srli_epi32(xor, 1);
            let odd = _mm256_and_si256(xor, _mm256_set1_epi32(1));
            _mm256_add_epi32(and, _mm256_add_epi32(half, odd))
        }
    }

    #[inline(always)]
    fn add_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn mul_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_mullo_epi32(a, b) }
    }

    #[inline(always)]
    fn min_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_min_epi32(a, b) }
    }

    #[inline(always)]
    fn max_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_max_epi32(a, b) }
    }

    #[inline(always)]
    fn bitand_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_andnot_si256(a, b) }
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
            let and = _mm256_and_si256(a, b);
            let xor = _mm256_xor_si256(a, b);
            let half = _mm256_srai_epi32(xor, 1);
            let odd = _mm256_and_si256(xor, _mm256_set1_epi32(1));
            _mm256_add_epi32(and, _mm256_add_epi32(half, odd))
        }
    }

    #[inline(always)]
    fn add_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_add_epi64(a, b) }
    }

    #[inline(always)]
    fn sub_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn mul_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe {
            let a_hi = _mm256_srli_epi64(a, 32);
            let b_hi = _mm256_srli_epi64(b, 32);
            let lo = _mm256_mul_epu32(a, b);
            let cross = _mm256_add_epi64(_mm256_mul_epu32(a_hi, b), _mm256_mul_epu32(a, b_hi));
            _mm256_add_epi64(lo, _mm256_slli_epi64(cross, 32))
        }
    }

    #[inline(always)]
    fn min_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe {
            let mask = self.gt_u64(a, b).0;
            _mm256_blendv_epi8(a, b, mask)
        }
    }

    #[inline(always)]
    fn max_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe {
            let mask = self.gt_u64(a, b).0;
            _mm256_blendv_epi8(b, a, mask)
        }
    }

    #[inline(always)]
    fn bitand_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_andnot_si256(a, b) }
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
            let and = _mm256_and_si256(a, b);
            let xor = _mm256_xor_si256(a, b);
            let half = _mm256_srli_epi64(xor, 1);
            let odd = _mm256_and_si256(xor, _mm256_set1_epi64x(1));
            _mm256_add_epi64(and, _mm256_add_epi64(half, odd))
        }
    }

    #[inline(always)]
    fn add_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_add_epi64(a, b) }
    }

    #[inline(always)]
    fn sub_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn mul_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let a_hi = _mm256_srli_epi64(a, 32);
            let b_hi = _mm256_srli_epi64(b, 32);
            let lo = _mm256_mul_epu32(a, b);
            let cross = _mm256_add_epi64(_mm256_mul_epu32(a_hi, b), _mm256_mul_epu32(a, b_hi));
            _mm256_add_epi64(lo, _mm256_slli_epi64(cross, 32))
        }
    }

    #[inline(always)]
    fn min_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let mask = self.gt_i64(a, b).0;
            _mm256_blendv_epi8(a, b, mask)
        }
    }

    #[inline(always)]
    fn max_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let mask = self.gt_i64(a, b).0;
            _mm256_blendv_epi8(b, a, mask)
        }
    }

    #[inline(always)]
    fn bitand_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_and_si256(a, b) }
    }

    #[inline(always)]
    fn bitor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_or_si256(a, b) }
    }

    #[inline(always)]
    fn bitxor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_andnot_si256(a, b) }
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
            let sign = _mm256_set1_epi64x(i64::MIN);
            _mm256_xor_si256(self.avg_round_u64(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn eq_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        unsafe { AvxMaskI8(_mm256_cmpeq_epi8(a, b)) }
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
            let sign = _mm256_set1_epi8(i8::MIN);
            AvxMaskI8(_mm256_cmpgt_epi8(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)))
        }
    }

    #[inline(always)]
    fn ge_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        self.lt_u8(a, b).not()
    }

    #[inline(always)]
    fn eq_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        unsafe { AvxMaskI8(_mm256_cmpeq_epi8(a, b)) }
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
        unsafe { AvxMaskI8(_mm256_cmpgt_epi8(a, b)) }
    }

    #[inline(always)]
    fn ge_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        self.lt_i8(a, b).not()
    }

    #[inline(always)]
    fn eq_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        unsafe { AvxMaskI16(_mm256_cmpeq_epi16(a, b)) }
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
            let sign = _mm256_set1_epi16(i16::MIN);
            AvxMaskI16(_mm256_cmpgt_epi16(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)))
        }
    }

    #[inline(always)]
    fn ge_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        self.lt_u16(a, b).not()
    }

    #[inline(always)]
    fn eq_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        unsafe { AvxMaskI16(_mm256_cmpeq_epi16(a, b)) }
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
        unsafe { AvxMaskI16(_mm256_cmpgt_epi16(a, b)) }
    }

    #[inline(always)]
    fn ge_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        self.lt_i16(a, b).not()
    }

    #[inline(always)]
    fn eq_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        unsafe { AvxMaskI32(_mm256_cmpeq_epi32(a, b)) }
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
            let sign = _mm256_set1_epi32(i32::MIN);
            AvxMaskI32(_mm256_cmpgt_epi32(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)))
        }
    }

    #[inline(always)]
    fn ge_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        self.lt_u32(a, b).not()
    }

    #[inline(always)]
    fn eq_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        unsafe { AvxMaskI32(_mm256_cmpeq_epi32(a, b)) }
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
        unsafe { AvxMaskI32(_mm256_cmpgt_epi32(a, b)) }
    }

    #[inline(always)]
    fn ge_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        self.lt_i32(a, b).not()
    }

    #[inline(always)]
    fn eq_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        unsafe { AvxMaskI64(_mm256_cmpeq_epi64(a, b)) }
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
            let sign = _mm256_set1_epi64x(i64::MIN);
            AvxMaskI64(_mm256_cmpgt_epi64(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)))
        }
    }

    #[inline(always)]
    fn ge_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        self.lt_u64(a, b).not()
    }

    #[inline(always)]
    fn eq_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        unsafe { AvxMaskI64(_mm256_cmpeq_epi64(a, b)) }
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
        unsafe { AvxMaskI64(_mm256_cmpgt_epi64(a, b)) }
    }

    #[inline(always)]
    fn ge_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        self.lt_i64(a, b).not()
    }

    #[inline(always)]
    fn shl_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        unsafe {
            if n >= 8 {
                return _mm256_setzero_si256();
            }
            let mask = _mm256_set1_epi16((0x00FFu16 | (0xFF00u16 << n)) as i16);
            _mm256_and_si256(_mm256_sll_epi16(a, _mm_cvtsi32_si128(n as i32)), mask)
        }
    }

    #[inline(always)]
    fn shr_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        unsafe {
            if n >= 8 {
                return _mm256_setzero_si256();
            }
            let mask = _mm256_set1_epi16((0xFF00u16 | (0xFFu16 >> n)) as i16);
            _mm256_and_si256(_mm256_srl_epi16(a, _mm_cvtsi32_si128(n as i32)), mask)
        }
    }

    #[inline(always)]
    fn shl_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        self.shl_u8(a, n)
    }

    #[inline(always)]
    fn shr_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        unsafe {
            let sign = _mm256_cmpgt_epi8(_mm256_setzero_si256(), a);
            if n >= 8 {
                return sign;
            }
            let fill = _mm256_and_si256(sign, _mm256_set1_epi8((0xFFu16 << (8 - n)) as u8 as i8));
            _mm256_or_si256(self.shr_u8(a, n), fill)
        }
    }
    #[inline(always)]
    fn shl_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        unsafe { _mm256_sll_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        unsafe { _mm256_srl_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        unsafe { _mm256_sll_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        unsafe { _mm256_sra_epi16(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        unsafe { _mm256_sll_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        unsafe { _mm256_srl_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        unsafe { _mm256_sll_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        unsafe { _mm256_sra_epi32(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        unsafe { _mm256_sll_epi64(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        unsafe { _mm256_srl_epi64(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shl_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        unsafe { _mm256_sll_epi64(a, _mm_cvtsi32_si128(n as i32)) }
    }

    #[inline(always)]
    fn shr_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        unsafe {
            let sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), a);
            if n >= 64 {
                return sign;
            }
            let s = _mm256_srl_epi64(a, _mm_cvtsi32_si128(n as i32));
            let fill = _mm256_and_si256(sign, _mm256_sll_epi64(_mm256_set1_epi64x(-1), _mm_cvtsi32_si128((64 - n) as i32)));
            _mm256_or_si256(s, fill)
        }
    }
    #[inline(always)]
    fn select_u8(self, mask: Self::m8, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_i8(self, mask: Self::m8, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_u16(self, mask: Self::m16, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_i16(self, mask: Self::m16, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_u32(self, mask: Self::m32, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_i32(self, mask: Self::m32, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_u64(self, mask: Self::m64, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn select_i64(self, mask: Self::m64, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_blendv_epi8(b, a, mask.0) }
    }

    #[inline(always)]
    fn widen_low_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        unsafe { _mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)) }
    }

    #[inline(always)]
    fn widen_high_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        unsafe { _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        unsafe { _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x)) }
    }

    #[inline(always)]
    fn widen_high_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        unsafe { _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        unsafe { _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)) }
    }

    #[inline(always)]
    fn widen_high_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        unsafe { _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        unsafe { _mm256_cvtepi16_epi32(_mm256_castsi256_si128(x)) }
    }

    #[inline(always)]
    fn widen_high_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        unsafe { _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        unsafe { _mm256_cvtepu32_epi64(_mm256_castsi256_si128(x)) }
    }

    #[inline(always)]
    fn widen_high_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        unsafe { _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        unsafe { _mm256_cvtepi32_epi64(_mm256_castsi256_si128(x)) }
    }

    #[inline(always)]
    fn widen_high_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        unsafe { _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(x)) }
    }

    #[inline(always)]
    fn narrow_saturating_u16_to_u8(self, lo: Self::u16, hi: Self::u16) -> Self::u8 {
        unsafe {
            let max = _mm256_set1_epi16(u8::MAX as i16);
            let lo = _mm256_min_epu16(lo, max);
            let hi = _mm256_min_epu16(hi, max);
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(lo, hi))
        }
    }

    #[inline(always)]
    fn narrow_saturating_i16_to_i8(self, lo: Self::i16, hi: Self::i16) -> Self::i8 {
        unsafe { _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(lo, hi)) }
    }

    #[inline(always)]
    fn narrow_saturating_u32_to_u16(self, lo: Self::u32, hi: Self::u32) -> Self::u16 {
        unsafe {
            let max = _mm256_set1_epi32(u16::MAX as i32);
            let lo = _mm256_min_epu32(lo, max);
            let hi = _mm256_min_epu32(hi, max);
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(lo, hi))
        }
    }

    #[inline(always)]
    fn narrow_saturating_i32_to_i16(self, lo: Self::i32, hi: Self::i32) -> Self::i16 {
        unsafe { _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(lo, hi)) }
    }

    #[inline(always)]
    fn narrow_saturating_u64_to_u32(self, lo: Self::u64, hi: Self::u64) -> Self::u32 {
        let mut x = [0u64; 4];
        let mut y = [0u64; 4];
        self.store_u64(&mut x, lo);
        self.store_u64(&mut y, hi);
        let mut output = [0u32; 8];
        for (dst, src) in output.iter_mut().zip(x.iter()) {
            *dst = (*src).min(u32::MAX as u64) as u32;
        }
        for (dst, src) in output.iter_mut().skip(4).zip(y.iter()) {
            *dst = (*src).min(u32::MAX as u64) as u32;
        }
        self.load_u32(&output)
    }

    #[inline(always)]
    fn narrow_saturating_i64_to_i32(self, lo: Self::i64, hi: Self::i64) -> Self::i32 {
        let mut x = [0i64; 4];
        let mut y = [0i64; 4];
        self.store_i64(&mut x, lo);
        self.store_i64(&mut y, hi);
        let mut output = [0i32; 8];
        for (dst, src) in output.iter_mut().zip(x.iter()) {
            *dst = (*src).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        for (dst, src) in output.iter_mut().skip(4).zip(y.iter()) {
            *dst = (*src).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        self.load_i32(&output)
    }

    #[inline(always)]
    fn reduce_sum_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let s = _mm256_sad_epu8(a, _mm256_setzero_si256());
            let lo = _mm256_castsi256_si128(s);
            let hi = _mm256_extracti128_si256::<1>(s);
            let t = _mm_add_epi64(lo, hi);
            let t = _mm_add_epi64(t, _mm_unpackhi_epi64(t, t));
            _mm_cvtsi128_si32(t) as u8
        }
    }

    #[inline(always)]
    fn reduce_max_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let x = _mm256_max_epu8(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_max_epu8(x, _mm_srli_si128::<8>(x));
            let x = _mm_max_epu8(x, _mm_srli_si128::<4>(x));
            let x = _mm_max_epu8(x, _mm_srli_si128::<2>(x));
            let x = _mm_max_epu8(x, _mm_srli_si128::<1>(x));
            _mm_cvtsi128_si32(x) as u8
        }
    }

    #[inline(always)]
    fn reduce_min_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let x = _mm256_min_epu8(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_min_epu8(x, _mm_srli_si128::<8>(x));
            let x = _mm_min_epu8(x, _mm_srli_si128::<4>(x));
            let x = _mm_min_epu8(x, _mm_srli_si128::<2>(x));
            let x = _mm_min_epu8(x, _mm_srli_si128::<1>(x));
            _mm_cvtsi128_si32(x) as u8
        }
    }

    #[inline(always)]
    fn shlv_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        let mut data = [0u8; 32];
        let mut shifts = [0u8; 32];
        self.store_u8(&mut data, a);
        self.store_u8(&mut shifts, b);
        for i in 0..32 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_u8(&data)
    }

    #[inline(always)]
    fn shrv_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        let mut data = [0u8; 32];
        let mut shifts = [0u8; 32];
        self.store_u8(&mut data, a);
        self.store_u8(&mut shifts, b);
        for i in 0..32 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { 0 } else { data[i] >> shift as u32 };
        }
        self.load_u8(&data)
    }

    #[inline(always)]
    fn extract_u8<const LANE: usize>(self, v: Self::u8) -> u8 {
        assert!(LANE < 32);
        unsafe {
            let dword = _mm256_permutevar8x32_epi32(v, _mm256_set1_epi32((LANE / 4) as i32));
            ((_mm256_cvtsi256_si32(dword) as u32) >> ((LANE % 4) * 8)) as u8
        }
    }

    #[inline(always)]
    fn insert_u8<const LANE: usize>(self, v: Self::u8, x: u8) -> Self::u8 {
        assert!(LANE < 32);
        unsafe {
            let shift = ((LANE % 4) * 8) as i32;
            let dword = _mm256_cmpeq_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32((LANE / 4) as i32));
            let mask = _mm256_and_si256(dword, _mm256_set1_epi32(0xFF << shift));
            let value = _mm256_and_si256(_mm256_set1_epi32((x as i32) << shift), mask);
            _mm256_or_si256(_mm256_andnot_si256(mask, v), value)
        }
    }

    #[inline(always)]
    fn permute_u8(self, a: Self::u8, indices: Self::u8) -> Self::u8 {
        let mut data = [0u8; 32];
        let mut idx = [0u8; 32];
        self.store_u8(&mut data, a);
        self.store_u8(&mut idx, indices);
        let mut out = [0u8; 32];
        for i in 0..32 {
            let index = idx[i] as u64;
            if index < 32 {
                out[i] = data[index as usize];
            }
        }
        self.load_u8(&out)
    }

    #[inline(always)]
    fn shuffle_u8(self, lo: Self::u8, hi: Self::u8, indices: Self::u8) -> Self::u8 {
        let mut lo_data = [0u8; 32];
        let mut hi_data = [0u8; 32];
        let mut idx = [0u8; 32];
        self.store_u8(&mut lo_data, lo);
        self.store_u8(&mut hi_data, hi);
        self.store_u8(&mut idx, indices);
        let mut out = [0u8; 32];
        for i in 0..32 {
            let index = idx[i] as u64;
            out[i] = if index < 32 {
                lo_data[index as usize]
            } else if index < 64 {
                hi_data[(index - 32) as usize]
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
        unsafe {
            let x = _mm256_max_epi8(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_max_epi8(x, _mm_srli_si128::<8>(x));
            let x = _mm_max_epi8(x, _mm_srli_si128::<4>(x));
            let x = _mm_max_epi8(x, _mm_srli_si128::<2>(x));
            let x = _mm_max_epi8(x, _mm_srli_si128::<1>(x));
            _mm_cvtsi128_si32(x) as i8
        }
    }

    #[inline(always)]
    fn reduce_min_i8(self, a: Self::i8) -> i8 {
        unsafe {
            let x = _mm256_min_epi8(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_min_epi8(x, _mm_srli_si128::<8>(x));
            let x = _mm_min_epi8(x, _mm_srli_si128::<4>(x));
            let x = _mm_min_epi8(x, _mm_srli_si128::<2>(x));
            let x = _mm_min_epi8(x, _mm_srli_si128::<1>(x));
            _mm_cvtsi128_si32(x) as i8
        }
    }

    #[inline(always)]
    fn shlv_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        let mut data = [0i8; 32];
        let mut shifts = [0i8; 32];
        self.store_i8(&mut data, a);
        self.store_i8(&mut shifts, b);
        for i in 0..32 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_i8(&data)
    }

    #[inline(always)]
    fn shrv_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        let mut data = [0i8; 32];
        let mut shifts = [0i8; 32];
        self.store_i8(&mut data, a);
        self.store_i8(&mut shifts, b);
        for i in 0..32 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 8 { if data[i] < 0 { -1 } else { 0 } } else { data[i] >> shift as u32 };
        }
        self.load_i8(&data)
    }

    #[inline(always)]
    fn extract_i8<const LANE: usize>(self, v: Self::i8) -> i8 {
        assert!(LANE < 32);
        self.extract_u8::<LANE>(v) as i8
    }

    #[inline(always)]
    fn insert_i8<const LANE: usize>(self, v: Self::i8, x: i8) -> Self::i8 {
        assert!(LANE < 32);
        self.insert_u8::<LANE>(v, x as u8)
    }

    #[inline(always)]
    fn permute_i8(self, a: Self::i8, indices: Self::u8) -> Self::i8 {
        let mut data = [0i8; 32];
        let mut idx = [0u8; 32];
        self.store_i8(&mut data, a);
        self.store_u8(&mut idx, indices);
        let mut out = [0i8; 32];
        for i in 0..32 {
            let index = idx[i] as u64;
            if index < 32 {
                out[i] = data[index as usize];
            }
        }
        self.load_i8(&out)
    }

    #[inline(always)]
    fn shuffle_i8(self, lo: Self::i8, hi: Self::i8, indices: Self::u8) -> Self::i8 {
        let mut lo_data = [0i8; 32];
        let mut hi_data = [0i8; 32];
        let mut idx = [0u8; 32];
        self.store_i8(&mut lo_data, lo);
        self.store_i8(&mut hi_data, hi);
        self.store_u8(&mut idx, indices);
        let mut out = [0i8; 32];
        for i in 0..32 {
            let index = idx[i] as u64;
            out[i] = if index < 32 {
                lo_data[index as usize]
            } else if index < 64 {
                hi_data[(index - 32) as usize]
            } else {
                0
            };
        }
        self.load_i8(&out)
    }

    #[inline(always)]
    fn reduce_sum_u16(self, a: Self::u16) -> u16 {
        unsafe {
            let s = _mm256_madd_epi16(a, _mm256_set1_epi16(1));
            let lo = _mm256_castsi256_si128(s);
            let hi = _mm256_extracti128_si256::<1>(s);
            let t = _mm_add_epi32(lo, hi);
            let t = _mm_hadd_epi32(t, t);
            let t = _mm_hadd_epi32(t, t);
            _mm_cvtsi128_si32(t) as u16
        }
    }

    #[inline(always)]
    fn reduce_max_u16(self, a: Self::u16) -> u16 {
        unsafe {
            let x = _mm256_max_epu16(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_max_epu16(x, _mm_srli_si128::<8>(x));
            let x = _mm_max_epu16(x, _mm_srli_si128::<4>(x));
            let x = _mm_max_epu16(x, _mm_srli_si128::<2>(x));
            _mm_cvtsi128_si32(x) as u16
        }
    }

    #[inline(always)]
    fn reduce_min_u16(self, a: Self::u16) -> u16 {
        unsafe {
            let x = _mm256_min_epu16(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_min_epu16(x, _mm_srli_si128::<8>(x));
            let x = _mm_min_epu16(x, _mm_srli_si128::<4>(x));
            let x = _mm_min_epu16(x, _mm_srli_si128::<2>(x));
            _mm_cvtsi128_si32(x) as u16
        }
    }

    #[inline(always)]
    fn shlv_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        let mut data = [0u16; 16];
        let mut shifts = [0u16; 16];
        self.store_u16(&mut data, a);
        self.store_u16(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_u16(&data)
    }

    #[inline(always)]
    fn shrv_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        let mut data = [0u16; 16];
        let mut shifts = [0u16; 16];
        self.store_u16(&mut data, a);
        self.store_u16(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { 0 } else { data[i] >> shift as u32 };
        }
        self.load_u16(&data)
    }

    #[inline(always)]
    fn extract_u16<const LANE: usize>(self, v: Self::u16) -> u16 {
        assert!(LANE < 16);
        unsafe {
            let dword = _mm256_permutevar8x32_epi32(v, _mm256_set1_epi32((LANE / 2) as i32));
            ((_mm256_cvtsi256_si32(dword) as u32) >> ((LANE % 2) * 16)) as u16
        }
    }

    #[inline(always)]
    fn insert_u16<const LANE: usize>(self, v: Self::u16, x: u16) -> Self::u16 {
        assert!(LANE < 16);
        unsafe {
            let shift = ((LANE % 2) * 16) as i32;
            let dword = _mm256_cmpeq_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32((LANE / 2) as i32));
            let mask = _mm256_and_si256(dword, _mm256_set1_epi32(0xFFFF << shift));
            let value = _mm256_and_si256(_mm256_set1_epi32((x as i32) << shift), mask);
            _mm256_or_si256(_mm256_andnot_si256(mask, v), value)
        }
    }

    #[inline(always)]
    fn permute_u16(self, a: Self::u16, indices: Self::u16) -> Self::u16 {
        let mut data = [0u16; 16];
        let mut idx = [0u16; 16];
        self.store_u16(&mut data, a);
        self.store_u16(&mut idx, indices);
        let mut out = [0u16; 16];
        for i in 0..16 {
            let index = idx[i] as u64;
            if index < 16 {
                out[i] = data[index as usize];
            }
        }
        self.load_u16(&out)
    }

    #[inline(always)]
    fn shuffle_u16(self, lo: Self::u16, hi: Self::u16, indices: Self::u16) -> Self::u16 {
        let mut lo_data = [0u16; 16];
        let mut hi_data = [0u16; 16];
        let mut idx = [0u16; 16];
        self.store_u16(&mut lo_data, lo);
        self.store_u16(&mut hi_data, hi);
        self.store_u16(&mut idx, indices);
        let mut out = [0u16; 16];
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
        self.load_u16(&out)
    }

    #[inline(always)]
    fn reduce_sum_i16(self, a: Self::i16) -> i16 {
        self.reduce_sum_u16(a) as i16
    }

    #[inline(always)]
    fn reduce_max_i16(self, a: Self::i16) -> i16 {
        unsafe {
            let x = _mm256_max_epi16(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_max_epi16(x, _mm_srli_si128::<8>(x));
            let x = _mm_max_epi16(x, _mm_srli_si128::<4>(x));
            let x = _mm_max_epi16(x, _mm_srli_si128::<2>(x));
            _mm_cvtsi128_si32(x) as i16
        }
    }

    #[inline(always)]
    fn reduce_min_i16(self, a: Self::i16) -> i16 {
        unsafe {
            let x = _mm256_min_epi16(a, _mm256_permute2x128_si256::<0x01>(a, a));
            let x = _mm256_castsi256_si128(x);
            let x = _mm_min_epi16(x, _mm_srli_si128::<8>(x));
            let x = _mm_min_epi16(x, _mm_srli_si128::<4>(x));
            let x = _mm_min_epi16(x, _mm_srli_si128::<2>(x));
            _mm_cvtsi128_si32(x) as i16
        }
    }

    #[inline(always)]
    fn shlv_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        let mut data = [0i16; 16];
        let mut shifts = [0i16; 16];
        self.store_i16(&mut data, a);
        self.store_i16(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { 0 } else { data[i].wrapping_shl(shift as u32) };
        }
        self.load_i16(&data)
    }

    #[inline(always)]
    fn shrv_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        let mut data = [0i16; 16];
        let mut shifts = [0i16; 16];
        self.store_i16(&mut data, a);
        self.store_i16(&mut shifts, b);
        for i in 0..16 {
            let shift = shifts[i] as u64;
            data[i] = if shift >= 16 { if data[i] < 0 { -1 } else { 0 } } else { data[i] >> shift as u32 };
        }
        self.load_i16(&data)
    }

    #[inline(always)]
    fn extract_i16<const LANE: usize>(self, v: Self::i16) -> i16 {
        assert!(LANE < 16);
        self.extract_u16::<LANE>(v) as i16
    }

    #[inline(always)]
    fn insert_i16<const LANE: usize>(self, v: Self::i16, x: i16) -> Self::i16 {
        assert!(LANE < 16);
        self.insert_u16::<LANE>(v, x as u16)
    }

    #[inline(always)]
    fn permute_i16(self, a: Self::i16, indices: Self::u16) -> Self::i16 {
        let mut data = [0i16; 16];
        let mut idx = [0u16; 16];
        self.store_i16(&mut data, a);
        self.store_u16(&mut idx, indices);
        let mut out = [0i16; 16];
        for i in 0..16 {
            let index = idx[i] as u64;
            if index < 16 {
                out[i] = data[index as usize];
            }
        }
        self.load_i16(&out)
    }

    #[inline(always)]
    fn shuffle_i16(self, lo: Self::i16, hi: Self::i16, indices: Self::u16) -> Self::i16 {
        let mut lo_data = [0i16; 16];
        let mut hi_data = [0i16; 16];
        let mut idx = [0u16; 16];
        self.store_i16(&mut lo_data, lo);
        self.store_i16(&mut hi_data, hi);
        self.store_u16(&mut idx, indices);
        let mut out = [0i16; 16];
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
        self.load_i16(&out)
    }

    #[inline(always)]
    fn reduce_sum_u32(self, a: Self::u32) -> u32 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let s = _mm_add_epi32(lo, hi);
            let s = _mm_hadd_epi32(s, s);
            let s = _mm_hadd_epi32(s, s);
            _mm_cvtsi128_si32(s) as u32
        }
    }

    #[inline(always)]
    fn reduce_max_u32(self, a: Self::u32) -> u32 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let x = _mm_max_epu32(lo, hi);
            let x = _mm_max_epu32(x, _mm_shuffle_epi32::<0x4E>(x));
            _mm_cvtsi128_si32(_mm_max_epu32(x, _mm_shuffle_epi32::<0xB1>(x))) as u32
        }
    }

    #[inline(always)]
    fn reduce_min_u32(self, a: Self::u32) -> u32 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let x = _mm_min_epu32(lo, hi);
            let x = _mm_min_epu32(x, _mm_shuffle_epi32::<0x4E>(x));
            _mm_cvtsi128_si32(_mm_min_epu32(x, _mm_shuffle_epi32::<0xB1>(x))) as u32
        }
    }

    #[inline(always)]
    fn shlv_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_sllv_epi32(a, b) }
    }

    #[inline(always)]
    fn shrv_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm256_srlv_epi32(a, b) }
    }

    #[inline(always)]
    fn extract_u32<const LANE: usize>(self, v: Self::u32) -> u32 {
        assert!(LANE < 8);
        unsafe {
            let dword = _mm256_permutevar8x32_epi32(v, _mm256_set1_epi32(LANE as i32));
            _mm256_cvtsi256_si32(dword) as u32
        }
    }

    #[inline(always)]
    fn insert_u32<const LANE: usize>(self, v: Self::u32, x: u32) -> Self::u32 {
        assert!(LANE < 8);
        unsafe {
            let mask = _mm256_cmpeq_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(LANE as i32));
            _mm256_blendv_epi8(v, _mm256_set1_epi32(x as i32), mask)
        }
    }

    #[inline(always)]
    fn permute_u32(self, a: Self::u32, indices: Self::u32) -> Self::u32 {
        unsafe {
            let valid = _mm256_cmpeq_epi32(_mm256_and_si256(indices, _mm256_set1_epi32(-8)), _mm256_setzero_si256());
            _mm256_and_si256(_mm256_permutevar8x32_epi32(a, indices), valid)
        }
    }

    #[inline(always)]
    fn shuffle_u32(self, lo: Self::u32, hi: Self::u32, indices: Self::u32) -> Self::u32 {
        unsafe {
            let hi_indices = _mm256_sub_epi32(indices, _mm256_set1_epi32(8));
            let lo_part = _mm256_permutevar8x32_epi32(lo, indices);
            let hi_part = _mm256_permutevar8x32_epi32(hi, hi_indices);
            let sel_hi = _mm256_cmpeq_epi32(_mm256_and_si256(indices, _mm256_set1_epi32(8)), _mm256_set1_epi32(8));
            let valid = _mm256_cmpeq_epi32(_mm256_and_si256(indices, _mm256_set1_epi32(-16)), _mm256_setzero_si256());
            _mm256_and_si256(_mm256_blendv_epi8(lo_part, hi_part, sel_hi), valid)
        }
    }

    #[inline(always)]
    fn reduce_sum_i32(self, a: Self::i32) -> i32 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let s = _mm_add_epi32(lo, hi);
            let s = _mm_hadd_epi32(s, s);
            let s = _mm_hadd_epi32(s, s);
            _mm_cvtsi128_si32(s)
        }
    }

    #[inline(always)]
    fn reduce_max_i32(self, a: Self::i32) -> i32 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let x = _mm_max_epi32(lo, hi);
            let x = _mm_max_epi32(x, _mm_shuffle_epi32::<0x4E>(x));
            _mm_cvtsi128_si32(_mm_max_epi32(x, _mm_shuffle_epi32::<0xB1>(x)))
        }
    }

    #[inline(always)]
    fn reduce_min_i32(self, a: Self::i32) -> i32 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let x = _mm_min_epi32(lo, hi);
            let x = _mm_min_epi32(x, _mm_shuffle_epi32::<0x4E>(x));
            _mm_cvtsi128_si32(_mm_min_epi32(x, _mm_shuffle_epi32::<0xB1>(x)))
        }
    }

    #[inline(always)]
    fn shlv_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_sllv_epi32(a, b) }
    }

    #[inline(always)]
    fn shrv_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm256_srav_epi32(a, b) }
    }

    #[inline(always)]
    fn extract_i32<const LANE: usize>(self, v: Self::i32) -> i32 {
        assert!(LANE < 8);
        self.extract_u32::<LANE>(v) as i32
    }

    #[inline(always)]
    fn insert_i32<const LANE: usize>(self, v: Self::i32, x: i32) -> Self::i32 {
        assert!(LANE < 8);
        self.insert_u32::<LANE>(v, x as u32)
    }

    #[inline(always)]
    fn permute_i32(self, a: Self::i32, indices: Self::u32) -> Self::i32 {
        self.permute_u32(a, indices)
    }

    #[inline(always)]
    fn shuffle_i32(self, lo: Self::i32, hi: Self::i32, indices: Self::u32) -> Self::i32 {
        self.shuffle_u32(lo, hi, indices)
    }

    #[inline(always)]
    fn reduce_sum_u64(self, a: Self::u64) -> u64 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let s = _mm_add_epi64(lo, hi);
            let s = _mm_add_epi64(s, _mm_srli_si128::<8>(s));
            let lo = _mm_cvtsi128_si32(s) as u32 as u64;
            let hi = _mm_extract_epi32::<1>(s) as u32 as u64;
            (hi << 32) | lo
        }
    }

    #[inline(always)]
    fn reduce_max_u64(self, a: Self::u64) -> u64 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let sign = _mm_set1_epi64x(i64::MIN);
            let mask = _mm_cmpgt_epi64(_mm_xor_si128(hi, sign), _mm_xor_si128(lo, sign));
            let r = _mm_blendv_epi8(lo, hi, mask);
            (_mm_cvtsi128_si32(r) as u32 as u64) | ((_mm_cvtsi128_si32(_mm_srli_si128::<4>(r)) as u32 as u64) << 32)
        }
    }

    #[inline(always)]
    fn reduce_min_u64(self, a: Self::u64) -> u64 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let sign = _mm_set1_epi64x(i64::MIN);
            let mask = _mm_cmpgt_epi64(_mm_xor_si128(hi, sign), _mm_xor_si128(lo, sign));
            let r = _mm_blendv_epi8(hi, lo, mask);
            (_mm_cvtsi128_si32(r) as u32 as u64) | ((_mm_cvtsi128_si32(_mm_srli_si128::<4>(r)) as u32 as u64) << 32)
        }
    }

    #[inline(always)]
    fn shlv_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_sllv_epi64(a, b) }
    }

    #[inline(always)]
    fn shrv_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm256_srlv_epi64(a, b) }
    }

    #[inline(always)]
    fn extract_u64<const LANE: usize>(self, v: Self::u64) -> u64 {
        assert!(LANE < 4);
        let (lo, hi) = unsafe {
            match LANE {
                0 => (_mm256_extract_epi32::<0>(v), _mm256_extract_epi32::<1>(v)),
                1 => (_mm256_extract_epi32::<2>(v), _mm256_extract_epi32::<3>(v)),
                2 => (_mm256_extract_epi32::<4>(v), _mm256_extract_epi32::<5>(v)),
                _ => (_mm256_extract_epi32::<6>(v), _mm256_extract_epi32::<7>(v)),
            }
        };
        (lo as u32 as u64) | ((hi as u32 as u64) << 32)
    }

    #[inline(always)]
    fn insert_u64<const LANE: usize>(self, v: Self::u64, x: u64) -> Self::u64 {
        assert!(LANE < 4);
        let lo = x as u32 as i32;
        let hi = (x >> 32) as u32 as i32;
        unsafe {
            match LANE {
                0 => _mm256_insert_epi32::<0>(_mm256_insert_epi32::<1>(v, hi), lo),
                1 => _mm256_insert_epi32::<2>(_mm256_insert_epi32::<3>(v, hi), lo),
                2 => _mm256_insert_epi32::<4>(_mm256_insert_epi32::<5>(v, hi), lo),
                _ => _mm256_insert_epi32::<6>(_mm256_insert_epi32::<7>(v, hi), lo),
            }
        }
    }

    #[inline(always)]
    fn permute_u64(self, a: Self::u64, indices: Self::u64) -> Self::u64 {
        unsafe {
            let valid = _mm256_cmpeq_epi64(_mm256_and_si256(indices, _mm256_set1_epi64x(!3)), _mm256_setzero_si256());
            let idx = _mm256_add_epi32(
                _mm256_slli_epi32::<1>(_mm256_permutevar8x32_epi32(indices, _mm256_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6))),
                _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1),
            );
            _mm256_and_si256(_mm256_permutevar8x32_epi32(a, idx), valid)
        }
    }

    #[inline(always)]
    fn shuffle_u64(self, lo: Self::u64, hi: Self::u64, indices: Self::u64) -> Self::u64 {
        unsafe {
            let valid = _mm256_cmpeq_epi64(_mm256_and_si256(indices, _mm256_set1_epi64x(!7)), _mm256_setzero_si256());
            let local = _mm256_and_si256(indices, _mm256_set1_epi64x(3));
            let idx = _mm256_add_epi32(
                _mm256_slli_epi32::<1>(_mm256_permutevar8x32_epi32(local, _mm256_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6))),
                _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1),
            );
            let lo_part = _mm256_permutevar8x32_epi32(lo, idx);
            let hi_part = _mm256_permutevar8x32_epi32(hi, idx);
            let sel_hi = _mm256_cmpeq_epi64(_mm256_and_si256(indices, _mm256_set1_epi64x(4)), _mm256_set1_epi64x(4));
            _mm256_and_si256(_mm256_blendv_epi8(lo_part, hi_part, sel_hi), valid)
        }
    }

    #[inline(always)]
    fn reduce_sum_i64(self, a: Self::i64) -> i64 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let s = _mm_add_epi64(lo, hi);
            let s = _mm_add_epi64(s, _mm_srli_si128::<8>(s));
            let lo = _mm_cvtsi128_si32(s) as u32 as u64;
            let hi = _mm_extract_epi32::<1>(s) as u32 as u64;
            ((hi << 32) | lo) as i64
        }
    }

    #[inline(always)]
    fn reduce_max_i64(self, a: Self::i64) -> i64 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let mask = _mm_cmpgt_epi64(hi, lo);
            let r = _mm_blendv_epi8(lo, hi, mask);
            ((_mm_cvtsi128_si32(r) as u32 as u64) | ((_mm_cvtsi128_si32(_mm_srli_si128::<4>(r)) as u32 as u64) << 32)) as i64
        }
    }

    #[inline(always)]
    fn reduce_min_i64(self, a: Self::i64) -> i64 {
        unsafe {
            let lo = _mm256_castsi256_si128(a);
            let hi = _mm256_extracti128_si256::<1>(a);
            let mask = _mm_cmpgt_epi64(hi, lo);
            let r = _mm_blendv_epi8(hi, lo, mask);
            ((_mm_cvtsi128_si32(r) as u32 as u64) | ((_mm_cvtsi128_si32(_mm_srli_si128::<4>(r)) as u32 as u64) << 32)) as i64
        }
    }

    #[inline(always)]
    fn shlv_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm256_sllv_epi64(a, b) }
    }

    #[inline(always)]
    fn shrv_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe {
            let zero = _mm256_setzero_si256();
            let ones = _mm256_set1_epi64x(-1);
            let mask = _mm256_sllv_epi64(ones, _mm256_and_si256(_mm256_sub_epi64(_mm256_set1_epi64x(64), b), _mm256_set1_epi64x(63)));
            let mask = _mm256_andnot_si256(_mm256_cmpeq_epi64(b, zero), mask);
            let big = _mm256_cmpeq_epi64(_mm256_srli_epi64::<6>(b), zero);
            let mask = _mm256_or_si256(mask, _mm256_andnot_si256(big, ones));
            let sign = _mm256_cmpgt_epi64(zero, a);
            _mm256_or_si256(_mm256_srlv_epi64(a, b), _mm256_and_si256(sign, mask))
        }
    }

    #[inline(always)]
    fn extract_i64<const LANE: usize>(self, v: Self::i64) -> i64 {
        assert!(LANE < 4);
        self.extract_u64::<LANE>(v) as i64
    }

    #[inline(always)]
    fn insert_i64<const LANE: usize>(self, v: Self::i64, x: i64) -> Self::i64 {
        assert!(LANE < 4);
        self.insert_u64::<LANE>(v, x as u64)
    }

    #[inline(always)]
    fn permute_i64(self, a: Self::i64, indices: Self::u64) -> Self::i64 {
        self.permute_u64(a, indices)
    }

    #[inline(always)]
    fn shuffle_i64(self, lo: Self::i64, hi: Self::i64, indices: Self::u64) -> Self::i64 {
        self.shuffle_u64(lo, hi, indices)
    }
}

impl Simd for Avx2Fma {}

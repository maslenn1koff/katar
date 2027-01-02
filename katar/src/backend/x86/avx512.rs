use crate::traits::{FloatSimd, IntegerSimd, MaskSimd, Simd};
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::marker::PhantomData;

#[derive(Copy, Clone)]
pub struct Avx512MaskF32(__mmask16);

impl MaskSimd for Avx512MaskF32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(if v { !0 } else { 0 })
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    fn all(self) -> bool {
        self.0 == !0
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        self.0 as u64
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(bits as u16)
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Avx512MaskF64(__mmask8);

impl MaskSimd for Avx512MaskF64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(if v { !0 } else { 0 })
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    fn all(self) -> bool {
        self.0 == !0
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        self.0 as u64
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(bits as u8)
    }
}

#[derive(Copy, Clone, Debug)]
#[allow(dead_code)]
pub struct Avx512MaskI8(__mmask64);

impl MaskSimd for Avx512MaskI8 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(if v { u64::MAX } else { 0 })
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    fn all(self) -> bool {
        self.0 == u64::MAX
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(bits)
    }
}

#[derive(Copy, Clone, Debug)]
#[allow(dead_code)]
pub struct Avx512MaskI16(__mmask32);

impl MaskSimd for Avx512MaskI16 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(if v { u32::MAX } else { 0 })
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    fn all(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        self.0 as u64
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(bits as u32)
    }
}

#[derive(Copy, Clone, Debug)]
#[allow(dead_code)]
pub struct Avx512MaskI32(__mmask16);

impl MaskSimd for Avx512MaskI32 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(if v { u16::MAX } else { 0 })
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    fn all(self) -> bool {
        self.0 == u16::MAX
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        self.0 as u64
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(bits as u16)
    }
}

#[derive(Copy, Clone, Debug)]
#[allow(dead_code)]
pub struct Avx512MaskI64(__mmask8);

impl MaskSimd for Avx512MaskI64 {
    #[inline(always)]
    fn splat(v: bool) -> Self {
        Self(if v { u8::MAX } else { 0 })
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    #[inline(always)]
    fn none(self) -> bool {
        !self.any()
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    fn all(self) -> bool {
        self.0 == u8::MAX
    }

    #[inline(always)]
    fn to_bits(self) -> u64 {
        self.0 as u64
    }

    #[inline(always)]
    fn from_bits(bits: u64) -> Self {
        Self(bits as u8)
    }
}

#[allow(dead_code)]
pub trait Avx512IntegerExt: Copy + Send + Sync + 'static {
    #[inline(always)]
    unsafe fn count_ones_u8(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u8; 64];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).count_ones() as u8;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn count_ones_u16(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u16; 32];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).count_ones() as u16;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn count_ones_u32(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u32; 16];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).count_ones();
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn count_ones_u64(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u64; 8];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).count_ones() as u64;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn leading_zeros_u8(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u8; 64];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).leading_zeros() as u8;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn leading_zeros_u16(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u16; 32];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).leading_zeros() as u16;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn leading_zeros_u32(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u32; 16];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).leading_zeros();
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn leading_zeros_u64(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u64; 8];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).leading_zeros() as u64;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u8(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u8; 64];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).trailing_zeros() as u8;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u16(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u16; 32];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).trailing_zeros() as u16;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u32(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u32; 16];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).trailing_zeros();
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u64(a: __m512i) -> __m512i {
        unsafe {
            let mut data = [0u64; 8];
            _mm512_storeu_si512(data.as_mut_ptr() as *mut __m512i, a);
            for value in data.iter_mut() {
                *value = (*value).trailing_zeros() as u64;
            }
            _mm512_loadu_si512(data.as_ptr() as *const __m512i)
        }
    }
}

#[derive(Copy, Clone)]
#[allow(dead_code)]
pub struct Avx512SoftwareExt;

impl Avx512IntegerExt for Avx512SoftwareExt {}

#[derive(Copy, Clone)]
#[allow(dead_code)]
pub struct Avx512NativeExt;

impl Avx512IntegerExt for Avx512NativeExt {
    #[inline(always)]
    unsafe fn count_ones_u8(a: __m512i) -> __m512i {
        unsafe { _mm512_popcnt_epi8(a) }
    }

    #[inline(always)]
    unsafe fn count_ones_u16(a: __m512i) -> __m512i {
        unsafe { _mm512_popcnt_epi16(a) }
    }

    #[inline(always)]
    unsafe fn count_ones_u32(a: __m512i) -> __m512i {
        unsafe { _mm512_popcnt_epi32(a) }
    }

    #[inline(always)]
    unsafe fn count_ones_u64(a: __m512i) -> __m512i {
        unsafe { _mm512_popcnt_epi64(a) }
    }

    #[inline(always)]
    unsafe fn leading_zeros_u32(a: __m512i) -> __m512i {
        unsafe { _mm512_lzcnt_epi32(a) }
    }

    #[inline(always)]
    unsafe fn leading_zeros_u64(a: __m512i) -> __m512i {
        unsafe { _mm512_lzcnt_epi64(a) }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u8(a: __m512i) -> __m512i {
        unsafe {
            let low = _mm512_and_si512(a, _mm512_sub_epi8(_mm512_setzero_si512(), a));
            _mm512_popcnt_epi8(_mm512_sub_epi8(low, _mm512_set1_epi8(1)))
        }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u16(a: __m512i) -> __m512i {
        unsafe {
            let low = _mm512_and_si512(a, _mm512_sub_epi16(_mm512_setzero_si512(), a));
            _mm512_popcnt_epi16(_mm512_sub_epi16(low, _mm512_set1_epi16(1)))
        }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u32(a: __m512i) -> __m512i {
        unsafe {
            let low = _mm512_and_si512(a, _mm512_sub_epi32(_mm512_setzero_si512(), a));
            _mm512_popcnt_epi32(_mm512_sub_epi32(low, _mm512_set1_epi32(1)))
        }
    }

    #[inline(always)]
    unsafe fn trailing_zeros_u64(a: __m512i) -> __m512i {
        unsafe {
            let low = _mm512_and_si512(a, _mm512_sub_epi64(_mm512_setzero_si512(), a));
            _mm512_popcnt_epi64(_mm512_sub_epi64(low, _mm512_set1_epi64(1)))
        }
    }
}

#[derive(Clone, Copy)]
pub struct Avx512F<E: Avx512IntegerExt = Avx512SoftwareExt> {
    _ext: PhantomData<E>,
}

impl<E: Avx512IntegerExt> Avx512F<E> {
    #[inline(always)]
    pub fn new() -> Self {
        Self { _ext: PhantomData }
    }
}

pub type Avx512Software = Avx512F<Avx512SoftwareExt>;
#[allow(dead_code)]
pub type Avx512Native = Avx512F<Avx512NativeExt>;

impl<E: Avx512IntegerExt> FloatSimd for Avx512F<E> {
    type f32 = __m512;
    type f64 = __m512d;

    type mf32 = Avx512MaskF32;
    type mf64 = Avx512MaskF64;

    const f32_lanes: usize = 16;
    const f64_lanes: usize = 8;

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f32(self, src: *const f32) -> Self::f32 {
        unsafe { _mm512_loadu_ps(src) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_f64(self, src: *const f64) -> Self::f64 {
        unsafe { _mm512_loadu_pd(src) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f32(self, dst: *mut f32, value: Self::f32) {
        unsafe { _mm512_storeu_ps(dst, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_f64(self, dst: *mut f64, value: Self::f64) {
        unsafe { _mm512_storeu_pd(dst, value) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_f32(self, src: *const f32, mask: Self::mf32) -> Self::f32 {
        unsafe { _mm512_maskz_loadu_ps(mask.0, src) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_f64(self, src: *const f64, mask: Self::mf64) -> Self::f64 {
        unsafe { _mm512_maskz_loadu_pd(mask.0, src) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_f32(self, dst: *mut f32, value: Self::f32, mask: Self::mf32) {
        unsafe { _mm512_mask_storeu_ps(dst, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_f64(self, dst: *mut f64, value: Self::f64, mask: Self::mf64) {
        unsafe { _mm512_mask_storeu_pd(dst, mask.0, value) }
    }

    #[inline(always)]
    fn load_masked_f32(self, src: &[f32], mask: Self::mf32) -> Self::f32 {
        assert!(src.len() >= Self::f32_lanes);
        unsafe { self.load_masked_unchecked_f32(src, mask) }
    }

    #[inline(always)]
    fn store_masked_f32(self, dst: &mut [f32], value: Self::f32, mask: Self::mf32) {
        assert!(dst.len() >= Self::f32_lanes);
        unsafe { self.store_masked_unchecked_f32(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_f32(self, src: &[f32], mask: Self::mf32) -> Self::f32 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_f32(src.as_ptr()) };
        let zero = self.splat_f32(0.0);
        self.select_f32(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_f32(self, dst: &mut [f32], value: Self::f32, mask: Self::mf32) {
        let old = unsafe { self.load_unchecked_raw_ptr_f32(dst.as_ptr()) };
        let merged = self.select_f32(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_f32(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_f64(self, src: &[f64], mask: Self::mf64) -> Self::f64 {
        assert!(src.len() >= Self::f64_lanes);
        unsafe { self.load_masked_unchecked_f64(src, mask) }
    }

    #[inline(always)]
    fn store_masked_f64(self, dst: &mut [f64], value: Self::f64, mask: Self::mf64) {
        assert!(dst.len() >= Self::f64_lanes);
        unsafe { self.store_masked_unchecked_f64(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_f64(self, src: &[f64], mask: Self::mf64) -> Self::f64 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_f64(src.as_ptr()) };
        let zero = self.splat_f64(0.0);
        self.select_f64(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_f64(self, dst: &mut [f64], value: Self::f64, mask: Self::mf64) {
        let old = unsafe { self.load_unchecked_raw_ptr_f64(dst.as_ptr()) };
        let merged = self.select_f64(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_f64(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn splat_f32(self, value: f32) -> Self::f32 {
        unsafe { _mm512_set1_ps(value) }
    }

    #[inline(always)]
    fn splat_f64(self, value: f64) -> Self::f64 {
        unsafe { _mm512_set1_pd(value) }
    }

    #[inline(always)]
    fn load_f32(self, src: &[f32]) -> Self::f32 {
        assert!(src.len() >= Self::f32_lanes);
        unsafe { _mm512_loadu_ps(src.as_ptr()) }
    }

    #[inline(always)]
    fn load_f64(self, src: &[f64]) -> Self::f64 {
        assert!(src.len() >= Self::f64_lanes);
        unsafe { _mm512_loadu_pd(src.as_ptr()) }
    }

    #[inline(always)]
    fn store_f32(self, dst: &mut [f32], value: Self::f32) {
        assert!(dst.len() >= Self::f32_lanes);
        unsafe { _mm512_storeu_ps(dst.as_mut_ptr(), value) };
    }

    #[inline(always)]
    fn store_f64(self, dst: &mut [f64], value: Self::f64) {
        assert!(dst.len() >= Self::f64_lanes);
        unsafe { _mm512_storeu_pd(dst.as_mut_ptr(), value) };
    }

    #[inline(always)]
    unsafe fn load_unchecked_f32(self, src: &[f32]) -> Self::f32 {
        unsafe { _mm512_loadu_ps(src.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_f64(self, src: &[f64]) -> Self::f64 {
        unsafe { _mm512_loadu_pd(src.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f32(self, dst: &mut [f32], value: Self::f32) {
        unsafe { _mm512_storeu_ps(dst.as_mut_ptr(), value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_f64(self, dst: &mut [f64], value: Self::f64) {
        unsafe { _mm512_storeu_pd(dst.as_mut_ptr(), value) }
    }

    #[inline(always)]
    fn abs_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm512_andnot_ps(_mm512_set1_ps(-0.0), a) }
    }

    #[inline(always)]
    fn abs_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm512_andnot_pd(_mm512_set1_pd(-0.0), a) }
    }

    #[inline(always)]
    fn add_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_add_ps(a, b) }
    }

    #[inline(always)]
    fn add_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_add_pd(a, b) }
    }

    #[inline(always)]
    fn sub_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_sub_ps(a, b) }
    }

    #[inline(always)]
    fn sub_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_sub_pd(a, b) }
    }

    #[inline(always)]
    fn mul_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_mul_ps(a, b) }
    }

    #[inline(always)]
    fn mul_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_mul_pd(a, b) }
    }

    #[inline(always)]
    fn div_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_div_ps(a, b) }
    }

    #[inline(always)]
    fn div_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_div_pd(a, b) }
    }

    #[inline(always)]
    fn max_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_max_ps(a, b) }
    }

    #[inline(always)]
    fn max_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_max_pd(a, b) }
    }

    #[inline(always)]
    fn min_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_min_ps(a, b) }
    }

    #[inline(always)]
    fn min_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_min_pd(a, b) }
    }

    #[inline(always)]
    fn neg_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm512_xor_ps(a, _mm512_set1_ps(-0.0)) }
    }

    #[inline(always)]
    fn neg_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm512_xor_pd(a, _mm512_set1_pd(-0.0)) }
    }

    #[inline(always)]
    fn sqrt_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm512_sqrt_ps(a) }
    }

    #[inline(always)]
    fn sqrt_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm512_sqrt_pd(a) }
    }

    #[inline(always)]
    fn mul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm512_fmadd_ps(a, b, c) }
    }

    #[inline(always)]
    fn mul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm512_fmadd_pd(a, b, c) }
    }

    #[inline(always)]
    fn mul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm512_fmsub_ps(a, b, c) }
    }

    #[inline(always)]
    fn mul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm512_fmsub_pd(a, b, c) }
    }

    #[inline(always)]
    fn nmul_add_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm512_fnmadd_ps(a, b, c) }
    }

    #[inline(always)]
    fn nmul_add_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm512_fnmadd_pd(a, b, c) }
    }

    #[inline(always)]
    fn nmul_sub_f32(self, a: Self::f32, b: Self::f32, c: Self::f32) -> Self::f32 {
        unsafe { _mm512_fnmsub_ps(a, b, c) }
    }

    #[inline(always)]
    fn nmul_sub_f64(self, a: Self::f64, b: Self::f64, c: Self::f64) -> Self::f64 {
        unsafe { _mm512_fnmsub_pd(a, b, c) }
    }

    #[inline(always)]
    fn eq_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Avx512MaskF32(_mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, b)) }
    }

    #[inline(always)]
    fn eq_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Avx512MaskF64(_mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, b)) }
    }

    #[inline(always)]
    fn ge_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Avx512MaskF32(_mm512_cmp_ps_mask::<_CMP_GE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn ge_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Avx512MaskF64(_mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn gt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Avx512MaskF32(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn gt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Avx512MaskF64(_mm512_cmp_pd_mask::<_CMP_GT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn le_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Avx512MaskF32(_mm512_cmp_ps_mask::<_CMP_LE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn le_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Avx512MaskF64(_mm512_cmp_pd_mask::<_CMP_LE_OQ>(a, b)) }
    }

    #[inline(always)]
    fn lt_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Avx512MaskF32(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn lt_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Avx512MaskF64(_mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b)) }
    }

    #[inline(always)]
    fn ne_f32(self, a: Self::f32, b: Self::f32) -> Self::mf32 {
        unsafe { Avx512MaskF32(_mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(a, b)) }
    }

    #[inline(always)]
    fn ne_f64(self, a: Self::f64, b: Self::f64) -> Self::mf64 {
        unsafe { Avx512MaskF64(_mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(a, b)) }
    }

    #[inline(always)]
    fn select_f32(self, mask: Self::mf32, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_mask_blend_ps(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_f64(self, mask: Self::mf64, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_mask_blend_pd(mask.0, b, a) }
    }

    #[inline(always)]
    fn bitand_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_and_ps(a, b) }
    }

    #[inline(always)]
    fn bitor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_or_ps(a, b) }
    }

    #[inline(always)]
    fn bitxor_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_xor_ps(a, b) }
    }

    #[inline(always)]
    fn bitand_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_and_pd(a, b) }
    }

    #[inline(always)]
    fn bitor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_or_pd(a, b) }
    }

    #[inline(always)]
    fn bitxor_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_xor_pd(a, b) }
    }

    #[inline(always)]
    fn bitnot_f32(self, a: Self::f32) -> Self::f32 {
        unsafe { _mm512_xor_ps(a, _mm512_castsi512_ps(_mm512_set1_epi32(-1))) }
    }

    #[inline(always)]
    fn bitnot_f64(self, a: Self::f64) -> Self::f64 {
        unsafe { _mm512_xor_pd(a, _mm512_castsi512_pd(_mm512_set1_epi64(-1))) }
    }

    #[inline(always)]
    fn bitandnot_f32(self, a: Self::f32, b: Self::f32) -> Self::f32 {
        unsafe { _mm512_andnot_ps(a, b) }
    }

    #[inline(always)]
    fn bitandnot_f64(self, a: Self::f64, b: Self::f64) -> Self::f64 {
        unsafe { _mm512_andnot_pd(a, b) }
    }

    #[inline(always)]
    fn reduce_max_f32(self, a: Self::f32) -> f32 {
        unsafe { _mm512_reduce_max_ps(a) }
    }

    #[inline(always)]
    fn reduce_max_f64(self, a: Self::f64) -> f64 {
        unsafe { _mm512_reduce_max_pd(a) }
    }

    #[inline(always)]
    fn reduce_min_f32(self, a: Self::f32) -> f32 {
        unsafe { _mm512_reduce_min_ps(a) }
    }

    #[inline(always)]
    fn reduce_min_f64(self, a: Self::f64) -> f64 {
        unsafe { _mm512_reduce_min_pd(a) }
    }

    #[inline(always)]
    fn reduce_sum_f32(self, a: Self::f32) -> f32 {
        unsafe { _mm512_reduce_add_ps(a) }
    }

    #[inline(always)]
    fn reduce_sum_f64(self, a: Self::f64) -> f64 {
        unsafe { _mm512_reduce_add_pd(a) }
    }

    #[inline(always)]
    fn extract_f32<const LANE: usize>(self, v: Self::f32) -> f32 {
        assert!(LANE < 16);

        let mut data = [0.0f32; 16];
        self.store_f32(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_f32<const LANE: usize>(self, v: Self::f32, x: f32) -> Self::f32 {
        assert!(LANE < 16);

        let mut data = [0.0f32; 16];
        self.store_f32(&mut data, v);
        data[LANE] = x;
        self.load_f32(&data)
    }

    #[inline(always)]
    fn extract_f64<const LANE: usize>(self, v: Self::f64) -> f64 {
        assert!(LANE < 8);

        let mut data = [0.0f64; 8];
        self.store_f64(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_f64<const LANE: usize>(self, v: Self::f64, x: f64) -> Self::f64 {
        assert!(LANE < 8);

        let mut data = [0.0f64; 8];
        self.store_f64(&mut data, v);
        data[LANE] = x;
        self.load_f64(&data)
    }
}

impl<E: Avx512IntegerExt> Simd for Avx512F<E> {}

impl<E: Avx512IntegerExt> IntegerSimd for Avx512F<E> {
    type u8 = __m512i;
    type i8 = __m512i;
    type u16 = __m512i;
    type i16 = __m512i;
    type u32 = __m512i;
    type i32 = __m512i;
    type u64 = __m512i;
    type i64 = __m512i;

    type m8 = Avx512MaskI8;
    type m16 = Avx512MaskI16;
    type m32 = Avx512MaskI32;
    type m64 = Avx512MaskI64;

    const i8_lanes: usize = 64;
    const i16_lanes: usize = 32;
    const i32_lanes: usize = 16;
    const i64_lanes: usize = 8;

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u8(self, src: *const u8) -> Self::u8 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i8(self, src: *const i8) -> Self::i8 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u16(self, src: *const u16) -> Self::u16 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i16(self, src: *const i16) -> Self::i16 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u32(self, src: *const u32) -> Self::u32 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i32(self, src: *const i32) -> Self::i32 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_u64(self, src: *const u64) -> Self::u64 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_raw_ptr_i64(self, src: *const i64) -> Self::i64 {
        unsafe { _mm512_loadu_si512(src as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u8(self, dst: *mut u8, value: Self::u8) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i8(self, dst: *mut i8, value: Self::i8) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u16(self, dst: *mut u16, value: Self::u16) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i16(self, dst: *mut i16, value: Self::i16) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u32(self, dst: *mut u32, value: Self::u32) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i32(self, dst: *mut i32, value: Self::i32) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_u64(self, dst: *mut u64, value: Self::u64) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_raw_ptr_i64(self, dst: *mut i64, value: Self::i64) {
        unsafe { _mm512_storeu_si512(dst as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_u8(self, src: *const u8, mask: Self::m8) -> Self::u8 {
        unsafe { _mm512_maskz_loadu_epi8(mask.0, src as *const i8) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_i8(self, src: *const i8, mask: Self::m8) -> Self::i8 {
        unsafe { _mm512_maskz_loadu_epi8(mask.0, src) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_u16(self, src: *const u16, mask: Self::m16) -> Self::u16 {
        unsafe { _mm512_maskz_loadu_epi16(mask.0, src as *const i16) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_i16(self, src: *const i16, mask: Self::m16) -> Self::i16 {
        unsafe { _mm512_maskz_loadu_epi16(mask.0, src) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_u32(self, src: *const u32, mask: Self::m32) -> Self::u32 {
        unsafe { _mm512_maskz_loadu_epi32(mask.0, src as *const i32) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_i32(self, src: *const i32, mask: Self::m32) -> Self::i32 {
        unsafe { _mm512_maskz_loadu_epi32(mask.0, src) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_u64(self, src: *const u64, mask: Self::m64) -> Self::u64 {
        unsafe { _mm512_maskz_loadu_epi64(mask.0, src as *const i64) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_raw_ptr_i64(self, src: *const i64, mask: Self::m64) -> Self::i64 {
        unsafe { _mm512_maskz_loadu_epi64(mask.0, src) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_u8(self, dst: *mut u8, value: Self::u8, mask: Self::m8) {
        unsafe { _mm512_mask_storeu_epi8(dst as *mut i8, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_i8(self, dst: *mut i8, value: Self::i8, mask: Self::m8) {
        unsafe { _mm512_mask_storeu_epi8(dst, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_u16(self, dst: *mut u16, value: Self::u16, mask: Self::m16) {
        unsafe { _mm512_mask_storeu_epi16(dst as *mut i16, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_i16(self, dst: *mut i16, value: Self::i16, mask: Self::m16) {
        unsafe { _mm512_mask_storeu_epi16(dst, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_u32(self, dst: *mut u32, value: Self::u32, mask: Self::m32) {
        unsafe { _mm512_mask_storeu_epi32(dst as *mut i32, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_i32(self, dst: *mut i32, value: Self::i32, mask: Self::m32) {
        unsafe { _mm512_mask_storeu_epi32(dst, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_u64(self, dst: *mut u64, value: Self::u64, mask: Self::m64) {
        unsafe { _mm512_mask_storeu_epi64(dst as *mut i64, mask.0, value) }
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_raw_ptr_i64(self, dst: *mut i64, value: Self::i64, mask: Self::m64) {
        unsafe { _mm512_mask_storeu_epi64(dst, mask.0, value) }
    }

    #[inline(always)]
    fn load_masked_u8(self, src: &[u8], mask: Self::m8) -> Self::u8 {
        assert!(src.len() >= Self::i8_lanes);
        unsafe { self.load_masked_unchecked_u8(src, mask) }
    }

    #[inline(always)]
    fn store_masked_u8(self, dst: &mut [u8], value: Self::u8, mask: Self::m8) {
        assert!(dst.len() >= Self::i8_lanes);
        unsafe { self.store_masked_unchecked_u8(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_u8(self, src: &[u8], mask: Self::m8) -> Self::u8 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_u8(src.as_ptr()) };
        let zero = self.splat_u8(0);
        self.select_u8(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_u8(self, dst: &mut [u8], value: Self::u8, mask: Self::m8) {
        let old = unsafe { self.load_unchecked_raw_ptr_u8(dst.as_ptr()) };
        let merged = self.select_u8(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_u8(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_i8(self, src: &[i8], mask: Self::m8) -> Self::i8 {
        assert!(src.len() >= Self::i8_lanes);
        unsafe { self.load_masked_unchecked_i8(src, mask) }
    }

    #[inline(always)]
    fn store_masked_i8(self, dst: &mut [i8], value: Self::i8, mask: Self::m8) {
        assert!(dst.len() >= Self::i8_lanes);
        unsafe { self.store_masked_unchecked_i8(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_i8(self, src: &[i8], mask: Self::m8) -> Self::i8 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_i8(src.as_ptr()) };
        let zero = self.splat_i8(0);
        self.select_i8(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_i8(self, dst: &mut [i8], value: Self::i8, mask: Self::m8) {
        let old = unsafe { self.load_unchecked_raw_ptr_i8(dst.as_ptr()) };
        let merged = self.select_i8(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_i8(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_u16(self, src: &[u16], mask: Self::m16) -> Self::u16 {
        assert!(src.len() >= Self::i16_lanes);
        unsafe { self.load_masked_unchecked_u16(src, mask) }
    }

    #[inline(always)]
    fn store_masked_u16(self, dst: &mut [u16], value: Self::u16, mask: Self::m16) {
        assert!(dst.len() >= Self::i16_lanes);
        unsafe { self.store_masked_unchecked_u16(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_u16(self, src: &[u16], mask: Self::m16) -> Self::u16 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_u16(src.as_ptr()) };
        let zero = self.splat_u16(0);
        self.select_u16(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_u16(self, dst: &mut [u16], value: Self::u16, mask: Self::m16) {
        let old = unsafe { self.load_unchecked_raw_ptr_u16(dst.as_ptr()) };
        let merged = self.select_u16(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_u16(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_i16(self, src: &[i16], mask: Self::m16) -> Self::i16 {
        assert!(src.len() >= Self::i16_lanes);
        unsafe { self.load_masked_unchecked_i16(src, mask) }
    }

    #[inline(always)]
    fn store_masked_i16(self, dst: &mut [i16], value: Self::i16, mask: Self::m16) {
        assert!(dst.len() >= Self::i16_lanes);
        unsafe { self.store_masked_unchecked_i16(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_i16(self, src: &[i16], mask: Self::m16) -> Self::i16 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_i16(src.as_ptr()) };
        let zero = self.splat_i16(0);
        self.select_i16(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_i16(self, dst: &mut [i16], value: Self::i16, mask: Self::m16) {
        let old = unsafe { self.load_unchecked_raw_ptr_i16(dst.as_ptr()) };
        let merged = self.select_i16(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_i16(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_u32(self, src: &[u32], mask: Self::m32) -> Self::u32 {
        assert!(src.len() >= Self::i32_lanes);
        unsafe { self.load_masked_unchecked_u32(src, mask) }
    }

    #[inline(always)]
    fn store_masked_u32(self, dst: &mut [u32], value: Self::u32, mask: Self::m32) {
        assert!(dst.len() >= Self::i32_lanes);
        unsafe { self.store_masked_unchecked_u32(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_u32(self, src: &[u32], mask: Self::m32) -> Self::u32 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_u32(src.as_ptr()) };
        let zero = self.splat_u32(0);
        self.select_u32(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_u32(self, dst: &mut [u32], value: Self::u32, mask: Self::m32) {
        let old = unsafe { self.load_unchecked_raw_ptr_u32(dst.as_ptr()) };
        let merged = self.select_u32(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_u32(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_i32(self, src: &[i32], mask: Self::m32) -> Self::i32 {
        assert!(src.len() >= Self::i32_lanes);
        unsafe { self.load_masked_unchecked_i32(src, mask) }
    }

    #[inline(always)]
    fn store_masked_i32(self, dst: &mut [i32], value: Self::i32, mask: Self::m32) {
        assert!(dst.len() >= Self::i32_lanes);
        unsafe { self.store_masked_unchecked_i32(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_i32(self, src: &[i32], mask: Self::m32) -> Self::i32 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_i32(src.as_ptr()) };
        let zero = self.splat_i32(0);
        self.select_i32(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_i32(self, dst: &mut [i32], value: Self::i32, mask: Self::m32) {
        let old = unsafe { self.load_unchecked_raw_ptr_i32(dst.as_ptr()) };
        let merged = self.select_i32(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_i32(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_u64(self, src: &[u64], mask: Self::m64) -> Self::u64 {
        assert!(src.len() >= Self::i64_lanes);
        unsafe { self.load_masked_unchecked_u64(src, mask) }
    }

    #[inline(always)]
    fn store_masked_u64(self, dst: &mut [u64], value: Self::u64, mask: Self::m64) {
        assert!(dst.len() >= Self::i64_lanes);
        unsafe { self.store_masked_unchecked_u64(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_u64(self, src: &[u64], mask: Self::m64) -> Self::u64 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_u64(src.as_ptr()) };
        let zero = self.splat_u64(0);
        self.select_u64(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_u64(self, dst: &mut [u64], value: Self::u64, mask: Self::m64) {
        let old = unsafe { self.load_unchecked_raw_ptr_u64(dst.as_ptr()) };
        let merged = self.select_u64(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_u64(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn load_masked_i64(self, src: &[i64], mask: Self::m64) -> Self::i64 {
        assert!(src.len() >= Self::i64_lanes);
        unsafe { self.load_masked_unchecked_i64(src, mask) }
    }

    #[inline(always)]
    fn store_masked_i64(self, dst: &mut [i64], value: Self::i64, mask: Self::m64) {
        assert!(dst.len() >= Self::i64_lanes);
        unsafe { self.store_masked_unchecked_i64(dst, value, mask) }
    }

    #[inline(always)]
    unsafe fn load_masked_unchecked_i64(self, src: &[i64], mask: Self::m64) -> Self::i64 {
        let loaded = unsafe { self.load_unchecked_raw_ptr_i64(src.as_ptr()) };
        let zero = self.splat_i64(0);
        self.select_i64(mask, loaded, zero)
    }

    #[inline(always)]
    unsafe fn store_masked_unchecked_i64(self, dst: &mut [i64], value: Self::i64, mask: Self::m64) {
        let old = unsafe { self.load_unchecked_raw_ptr_i64(dst.as_ptr()) };
        let merged = self.select_i64(mask, value, old);
        unsafe { self.store_unchecked_raw_ptr_i64(dst.as_mut_ptr(), merged) };
    }

    #[inline(always)]
    fn splat_u8(self, value: u8) -> Self::u8 {
        unsafe { _mm512_set1_epi8(value as i8) }
    }

    #[inline(always)]
    fn splat_i8(self, value: i8) -> Self::i8 {
        unsafe { _mm512_set1_epi8(value) }
    }

    #[inline(always)]
    fn splat_u16(self, value: u16) -> Self::u16 {
        unsafe { _mm512_set1_epi16(value as i16) }
    }

    #[inline(always)]
    fn splat_i16(self, value: i16) -> Self::i16 {
        unsafe { _mm512_set1_epi16(value) }
    }

    #[inline(always)]
    fn splat_u32(self, value: u32) -> Self::u32 {
        unsafe { _mm512_set1_epi32(value as i32) }
    }

    #[inline(always)]
    fn splat_i32(self, value: i32) -> Self::i32 {
        unsafe { _mm512_set1_epi32(value) }
    }

    #[inline(always)]
    fn splat_u64(self, value: u64) -> Self::u64 {
        unsafe { _mm512_set1_epi64(value as i64) }
    }

    #[inline(always)]
    fn splat_i64(self, value: i64) -> Self::i64 {
        unsafe { _mm512_set1_epi64(value) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u8(self, src: &[u8]) -> Self::u8 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i8(self, src: &[i8]) -> Self::i8 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u16(self, src: &[u16]) -> Self::u16 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i16(self, src: &[i16]) -> Self::i16 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u32(self, src: &[u32]) -> Self::u32 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i32(self, src: &[i32]) -> Self::i32 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_u64(self, src: &[u64]) -> Self::u64 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn load_unchecked_i64(self, src: &[i64]) -> Self::i64 {
        unsafe { _mm512_loadu_si512(src.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u8(self, dst: &mut [u8], value: Self::u8) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i8(self, dst: &mut [i8], value: Self::i8) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u16(self, dst: &mut [u16], value: Self::u16) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i16(self, dst: &mut [i16], value: Self::i16) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u32(self, dst: &mut [u32], value: Self::u32) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i32(self, dst: &mut [i32], value: Self::i32) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_u64(self, dst: &mut [u64], value: Self::u64) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    unsafe fn store_unchecked_i64(self, dst: &mut [i64], value: Self::i64) {
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, value) }
    }

    #[inline(always)]
    fn bitnot_u8(self, a: Self::u8) -> Self::u8 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm512_abs_epi8(a) }
    }

    #[inline(always)]
    fn neg_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { _mm512_sub_epi8(_mm512_setzero_si512(), a) }
    }

    #[inline(always)]
    fn bitnot_u16(self, a: Self::u16) -> Self::u16 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm512_abs_epi16(a) }
    }

    #[inline(always)]
    fn neg_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { _mm512_sub_epi16(_mm512_setzero_si512(), a) }
    }

    #[inline(always)]
    fn bitnot_u32(self, a: Self::u32) -> Self::u32 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm512_abs_epi32(a) }
    }

    #[inline(always)]
    fn neg_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { _mm512_sub_epi32(_mm512_setzero_si512(), a) }
    }

    #[inline(always)]
    fn bitnot_u64(self, a: Self::u64) -> Self::u64 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn bitnot_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { _mm512_xor_si512(a, _mm512_set1_epi32(-1)) }
    }

    #[inline(always)]
    fn abs_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { _mm512_abs_epi64(a) }
    }

    #[inline(always)]
    fn neg_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { _mm512_sub_epi64(_mm512_setzero_si512(), a) }
    }

    #[inline(always)]
    fn count_ones_u8(self, a: Self::u8) -> Self::u8 {
        unsafe { E::count_ones_u8(a) }
    }

    #[inline(always)]
    fn count_ones_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { E::count_ones_u8(a) }
    }

    #[inline(always)]
    fn count_ones_u16(self, a: Self::u16) -> Self::u16 {
        unsafe { E::count_ones_u16(a) }
    }

    #[inline(always)]
    fn count_ones_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { E::count_ones_u16(a) }
    }

    #[inline(always)]
    fn count_ones_u32(self, a: Self::u32) -> Self::u32 {
        unsafe { E::count_ones_u32(a) }
    }

    #[inline(always)]
    fn count_ones_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { E::count_ones_u32(a) }
    }

    #[inline(always)]
    fn count_ones_u64(self, a: Self::u64) -> Self::u64 {
        unsafe { E::count_ones_u64(a) }
    }

    #[inline(always)]
    fn count_ones_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { E::count_ones_u64(a) }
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
        unsafe { E::leading_zeros_u32(a) }
    }

    #[inline(always)]
    fn leading_zeros_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { E::leading_zeros_u32(a) }
    }

    #[inline(always)]
    fn leading_zeros_u64(self, a: Self::u64) -> Self::u64 {
        unsafe { E::leading_zeros_u64(a) }
    }

    #[inline(always)]
    fn leading_zeros_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { E::leading_zeros_u64(a) }
    }

    #[inline(always)]
    fn trailing_zeros_u8(self, a: Self::u8) -> Self::u8 {
        unsafe { E::trailing_zeros_u8(a) }
    }

    #[inline(always)]
    fn trailing_zeros_i8(self, a: Self::i8) -> Self::i8 {
        unsafe { E::trailing_zeros_u8(a) }
    }

    #[inline(always)]
    fn trailing_zeros_u16(self, a: Self::u16) -> Self::u16 {
        unsafe { E::trailing_zeros_u16(a) }
    }

    #[inline(always)]
    fn trailing_zeros_i16(self, a: Self::i16) -> Self::i16 {
        unsafe { E::trailing_zeros_u16(a) }
    }

    #[inline(always)]
    fn trailing_zeros_u32(self, a: Self::u32) -> Self::u32 {
        unsafe { E::trailing_zeros_u32(a) }
    }

    #[inline(always)]
    fn trailing_zeros_i32(self, a: Self::i32) -> Self::i32 {
        unsafe { E::trailing_zeros_u32(a) }
    }

    #[inline(always)]
    fn trailing_zeros_u64(self, a: Self::u64) -> Self::u64 {
        unsafe { E::trailing_zeros_u64(a) }
    }

    #[inline(always)]
    fn trailing_zeros_i64(self, a: Self::i64) -> Self::i64 {
        unsafe { E::trailing_zeros_u64(a) }
    }

    #[inline(always)]
    fn add_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_add_epi8(a, b) }
    }

    #[inline(always)]
    fn sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_sub_epi8(a, b) }
    }

    #[inline(always)]
    fn mul_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe {
            let mask = _mm512_set1_epi16(0x00FF);
            let lo = _mm512_mullo_epi16(_mm512_and_si512(a, mask), _mm512_and_si512(b, mask));
            let hi = _mm512_mullo_epi16(_mm512_srli_epi16::<8>(a), _mm512_srli_epi16::<8>(b));
            _mm512_or_si512(_mm512_and_si512(lo, mask), _mm512_slli_epi16::<8>(hi))
        }
    }

    #[inline(always)]
    fn min_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_min_epu8(a, b) }
    }

    #[inline(always)]
    fn max_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_max_epu8(a, b) }
    }

    #[inline(always)]
    fn bitand_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_andnot_si512(a, b) }
    }

    #[inline(always)]
    fn saturating_add_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_adds_epu8(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_subs_epu8(a, b) }
    }

    #[inline(always)]
    fn avg_round_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_avg_epu8(a, b) }
    }

    #[inline(always)]
    fn add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_add_epi8(a, b) }
    }

    #[inline(always)]
    fn sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_sub_epi8(a, b) }
    }

    #[inline(always)]
    fn mul_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        self.mul_u8(a, b)
    }

    #[inline(always)]
    fn min_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_min_epi8(a, b) }
    }

    #[inline(always)]
    fn max_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_max_epi8(a, b) }
    }

    #[inline(always)]
    fn bitand_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_andnot_si512(a, b) }
    }

    #[inline(always)]
    fn saturating_add_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_adds_epi8(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_subs_epi8(a, b) }
    }

    #[inline(always)]
    fn avg_round_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe {
            let sign = _mm512_set1_epi8(i8::MIN);
            _mm512_xor_si512(_mm512_avg_epu8(_mm512_xor_si512(a, sign), _mm512_xor_si512(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_add_epi16(a, b) }
    }

    #[inline(always)]
    fn sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_sub_epi16(a, b) }
    }

    #[inline(always)]
    fn mul_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_mullo_epi16(a, b) }
    }

    #[inline(always)]
    fn min_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_min_epu16(a, b) }
    }

    #[inline(always)]
    fn max_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_max_epu16(a, b) }
    }

    #[inline(always)]
    fn bitand_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_andnot_si512(a, b) }
    }

    #[inline(always)]
    fn saturating_add_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_adds_epu16(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_subs_epu16(a, b) }
    }

    #[inline(always)]
    fn avg_round_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_avg_epu16(a, b) }
    }

    #[inline(always)]
    fn add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_add_epi16(a, b) }
    }

    #[inline(always)]
    fn sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_sub_epi16(a, b) }
    }

    #[inline(always)]
    fn mul_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_mullo_epi16(a, b) }
    }

    #[inline(always)]
    fn min_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_min_epi16(a, b) }
    }

    #[inline(always)]
    fn max_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_max_epi16(a, b) }
    }

    #[inline(always)]
    fn bitand_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_andnot_si512(a, b) }
    }

    #[inline(always)]
    fn saturating_add_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_adds_epi16(a, b) }
    }

    #[inline(always)]
    fn saturating_sub_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_subs_epi16(a, b) }
    }

    #[inline(always)]
    fn avg_round_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe {
            let sign = _mm512_set1_epi16(i16::MIN);
            _mm512_xor_si512(_mm512_avg_epu16(_mm512_xor_si512(a, sign), _mm512_xor_si512(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn add_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn mul_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_mullo_epi32(a, b) }
    }

    #[inline(always)]
    fn min_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_min_epu32(a, b) }
    }

    #[inline(always)]
    fn max_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_max_epu32(a, b) }
    }

    #[inline(always)]
    fn bitand_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_andnot_si512(a, b) }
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
            let and = _mm512_and_si512(a, b);
            let xor = _mm512_xor_si512(a, b);
            let half = _mm512_srli_epi32(xor, 1);
            let odd = _mm512_and_si512(xor, _mm512_set1_epi32(1));
            _mm512_add_epi32(and, _mm512_add_epi32(half, odd))
        }
    }

    #[inline(always)]
    fn add_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_add_epi32(a, b) }
    }

    #[inline(always)]
    fn sub_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_sub_epi32(a, b) }
    }

    #[inline(always)]
    fn mul_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_mullo_epi32(a, b) }
    }

    #[inline(always)]
    fn min_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_min_epi32(a, b) }
    }

    #[inline(always)]
    fn max_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_max_epi32(a, b) }
    }

    #[inline(always)]
    fn bitand_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_andnot_si512(a, b) }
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
            let and = _mm512_and_si512(a, b);
            let xor = _mm512_xor_si512(a, b);
            let half = _mm512_srai_epi32(xor, 1);
            let odd = _mm512_and_si512(xor, _mm512_set1_epi32(1));
            _mm512_add_epi32(and, _mm512_add_epi32(half, odd))
        }
    }

    #[inline(always)]
    fn add_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_add_epi64(a, b) }
    }

    #[inline(always)]
    fn sub_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn mul_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_mullo_epi64(a, b) }
    }

    #[inline(always)]
    fn min_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_min_epu64(a, b) }
    }

    #[inline(always)]
    fn max_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_max_epu64(a, b) }
    }

    #[inline(always)]
    fn bitand_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_andnot_si512(a, b) }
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
            let and = _mm512_and_si512(a, b);
            let xor = _mm512_xor_si512(a, b);
            let half = _mm512_srli_epi64(xor, 1);
            let odd = _mm512_and_si512(xor, _mm512_set1_epi64(1));
            _mm512_add_epi64(and, _mm512_add_epi64(half, odd))
        }
    }

    #[inline(always)]
    fn add_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_add_epi64(a, b) }
    }

    #[inline(always)]
    fn sub_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_sub_epi64(a, b) }
    }

    #[inline(always)]
    fn mul_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_mullo_epi64(a, b) }
    }

    #[inline(always)]
    fn min_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_min_epi64(a, b) }
    }

    #[inline(always)]
    fn max_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_max_epi64(a, b) }
    }

    #[inline(always)]
    fn bitand_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_and_si512(a, b) }
    }

    #[inline(always)]
    fn bitor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_or_si512(a, b) }
    }

    #[inline(always)]
    fn bitxor_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn bitandnot_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_andnot_si512(a, b) }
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
            let sign = _mm512_set1_epi64(i64::MIN);
            _mm512_xor_si512(self.avg_round_u64(_mm512_xor_si512(a, sign), _mm512_xor_si512(b, sign)), sign)
        }
    }

    #[inline(always)]
    fn eq_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        unsafe { Avx512MaskI8(_mm512_cmpeq_epi8_mask(a, b)) }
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
        unsafe { Avx512MaskI8(_mm512_cmpgt_epu8_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_u8(self, a: Self::u8, b: Self::u8) -> Self::m8 {
        self.lt_u8(a, b).not()
    }

    #[inline(always)]
    fn eq_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        unsafe { Avx512MaskI8(_mm512_cmpeq_epi8_mask(a, b)) }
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
        unsafe { Avx512MaskI8(_mm512_cmpgt_epi8_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_i8(self, a: Self::i8, b: Self::i8) -> Self::m8 {
        self.lt_i8(a, b).not()
    }

    #[inline(always)]
    fn eq_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        unsafe { Avx512MaskI16(_mm512_cmpeq_epi16_mask(a, b)) }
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
        unsafe { Avx512MaskI16(_mm512_cmpgt_epu16_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_u16(self, a: Self::u16, b: Self::u16) -> Self::m16 {
        self.lt_u16(a, b).not()
    }

    #[inline(always)]
    fn eq_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        unsafe { Avx512MaskI16(_mm512_cmpeq_epi16_mask(a, b)) }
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
        unsafe { Avx512MaskI16(_mm512_cmpgt_epi16_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_i16(self, a: Self::i16, b: Self::i16) -> Self::m16 {
        self.lt_i16(a, b).not()
    }

    #[inline(always)]
    fn eq_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        unsafe { Avx512MaskI32(_mm512_cmpeq_epi32_mask(a, b)) }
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
        unsafe { Avx512MaskI32(_mm512_cmpgt_epu32_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_u32(self, a: Self::u32, b: Self::u32) -> Self::m32 {
        self.lt_u32(a, b).not()
    }

    #[inline(always)]
    fn eq_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        unsafe { Avx512MaskI32(_mm512_cmpeq_epi32_mask(a, b)) }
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
        unsafe { Avx512MaskI32(_mm512_cmpgt_epi32_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_i32(self, a: Self::i32, b: Self::i32) -> Self::m32 {
        self.lt_i32(a, b).not()
    }

    #[inline(always)]
    fn eq_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        unsafe { Avx512MaskI64(_mm512_cmpeq_epi64_mask(a, b)) }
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
        unsafe { Avx512MaskI64(_mm512_cmpgt_epu64_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_u64(self, a: Self::u64, b: Self::u64) -> Self::m64 {
        self.lt_u64(a, b).not()
    }

    #[inline(always)]
    fn eq_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        unsafe { Avx512MaskI64(_mm512_cmpeq_epi64_mask(a, b)) }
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
        unsafe { Avx512MaskI64(_mm512_cmpgt_epi64_mask(a, b)) }
    }

    #[inline(always)]
    fn ge_i64(self, a: Self::i64, b: Self::i64) -> Self::m64 {
        self.lt_i64(a, b).not()
    }

    #[inline(always)]
    fn shl_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        unsafe {
            if n >= 8 {
                return _mm512_setzero_si512();
            }
            let mask = _mm512_set1_epi16((0x00FFu16 | (0xFF00u16 << n)) as i16);
            _mm512_and_si512(_mm512_sll_epi16(a, _mm_cvtsi32_si128(n as i32)), mask)
        }
    }

    #[inline(always)]
    fn shr_u8(self, a: Self::u8, n: u32) -> Self::u8 {
        unsafe {
            if n >= 8 {
                return _mm512_setzero_si512();
            }
            let mask = _mm512_set1_epi16((0xFF00u16 | (0xFFu16 >> n)) as i16);
            _mm512_and_si512(_mm512_srl_epi16(a, _mm_cvtsi32_si128(n as i32)), mask)
        }
    }

    #[inline(always)]
    fn shl_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        self.shl_u8(a, n)
    }

    #[inline(always)]
    fn shr_i8(self, a: Self::i8, n: u32) -> Self::i8 {
        unsafe {
            let sign = _mm512_movepi8_mask(a);
            if n >= 8 {
                return _mm512_maskz_set1_epi8(sign, -1);
            }
            let fill = _mm512_maskz_set1_epi8(sign, (0xFFu16 << (8 - n)) as u8 as i8);
            _mm512_or_si512(self.shr_u8(a, n), fill)
        }
    }
    #[inline(always)]
    fn shl_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        unsafe { _mm512_sllv_epi16(a, _mm512_set1_epi16(n as i16)) }
    }

    #[inline(always)]
    fn shr_u16(self, a: Self::u16, n: u32) -> Self::u16 {
        unsafe { _mm512_srlv_epi16(a, _mm512_set1_epi16(n as i16)) }
    }

    #[inline(always)]
    fn shl_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        unsafe { _mm512_sllv_epi16(a, _mm512_set1_epi16(n as i16)) }
    }

    #[inline(always)]
    fn shr_i16(self, a: Self::i16, n: u32) -> Self::i16 {
        unsafe { _mm512_srav_epi16(a, _mm512_set1_epi16(n as i16)) }
    }

    #[inline(always)]
    fn shl_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        unsafe { _mm512_sllv_epi32(a, _mm512_set1_epi32(n as i32)) }
    }

    #[inline(always)]
    fn shr_u32(self, a: Self::u32, n: u32) -> Self::u32 {
        unsafe { _mm512_srlv_epi32(a, _mm512_set1_epi32(n as i32)) }
    }

    #[inline(always)]
    fn shl_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        unsafe { _mm512_sllv_epi32(a, _mm512_set1_epi32(n as i32)) }
    }

    #[inline(always)]
    fn shr_i32(self, a: Self::i32, n: u32) -> Self::i32 {
        unsafe { _mm512_srav_epi32(a, _mm512_set1_epi32(n as i32)) }
    }

    #[inline(always)]
    fn shl_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        unsafe { _mm512_sllv_epi64(a, _mm512_set1_epi64(n as i64)) }
    }

    #[inline(always)]
    fn shr_u64(self, a: Self::u64, n: u32) -> Self::u64 {
        unsafe { _mm512_srlv_epi64(a, _mm512_set1_epi64(n as i64)) }
    }

    #[inline(always)]
    fn shl_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        unsafe { _mm512_sllv_epi64(a, _mm512_set1_epi64(n as i64)) }
    }

    #[inline(always)]
    fn shr_i64(self, a: Self::i64, n: u32) -> Self::i64 {
        unsafe { _mm512_srav_epi64(a, _mm512_set1_epi64(n as i64)) }
    }
    #[inline(always)]
    fn select_u8(self, mask: Self::m8, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe { _mm512_mask_blend_epi8(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_i8(self, mask: Self::m8, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe { _mm512_mask_blend_epi8(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_u16(self, mask: Self::m16, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_mask_blend_epi16(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_i16(self, mask: Self::m16, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_mask_blend_epi16(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_u32(self, mask: Self::m32, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_mask_blend_epi32(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_i32(self, mask: Self::m32, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_mask_blend_epi32(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_u64(self, mask: Self::m64, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_mask_blend_epi64(mask.0, b, a) }
    }

    #[inline(always)]
    fn select_i64(self, mask: Self::m64, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_mask_blend_epi64(mask.0, b, a) }
    }

    #[inline(always)]
    fn widen_low_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        unsafe { _mm512_cvtepu8_epi16(_mm512_castsi512_si256(x)) }
    }

    #[inline(always)]
    fn widen_high_u8_to_u16(self, x: Self::u8) -> Self::u16 {
        unsafe { _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        unsafe { _mm512_cvtepi8_epi16(_mm512_castsi512_si256(x)) }
    }

    #[inline(always)]
    fn widen_high_i8_to_i16(self, x: Self::i8) -> Self::i16 {
        unsafe { _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        unsafe { _mm512_cvtepu16_epi32(_mm512_castsi512_si256(x)) }
    }

    #[inline(always)]
    fn widen_high_u16_to_u32(self, x: Self::u16) -> Self::u32 {
        unsafe { _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        unsafe { _mm512_cvtepi16_epi32(_mm512_castsi512_si256(x)) }
    }

    #[inline(always)]
    fn widen_high_i16_to_i32(self, x: Self::i16) -> Self::i32 {
        unsafe { _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        unsafe { _mm512_cvtepu32_epi64(_mm512_castsi512_si256(x)) }
    }

    #[inline(always)]
    fn widen_high_u32_to_u64(self, x: Self::u32) -> Self::u64 {
        unsafe { _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(x)) }
    }

    #[inline(always)]
    fn widen_low_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        unsafe { _mm512_cvtepi32_epi64(_mm512_castsi512_si256(x)) }
    }

    #[inline(always)]
    fn widen_high_i32_to_i64(self, x: Self::i32) -> Self::i64 {
        unsafe { _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(x)) }
    }

    #[inline(always)]
    fn narrow_saturating_u16_to_u8(self, lo: Self::u16, hi: Self::u16) -> Self::u8 {
        unsafe {
            let lo = _mm512_cvtusepi16_epi8(lo);
            let hi = _mm512_cvtusepi16_epi8(hi);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        }
    }

    #[inline(always)]
    fn narrow_saturating_i16_to_i8(self, lo: Self::i16, hi: Self::i16) -> Self::i8 {
        unsafe {
            let lo = _mm512_cvtsepi16_epi8(lo);
            let hi = _mm512_cvtsepi16_epi8(hi);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        }
    }

    #[inline(always)]
    fn narrow_saturating_u32_to_u16(self, lo: Self::u32, hi: Self::u32) -> Self::u16 {
        unsafe {
            let lo = _mm512_cvtusepi32_epi16(lo);
            let hi = _mm512_cvtusepi32_epi16(hi);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        }
    }

    #[inline(always)]
    fn narrow_saturating_i32_to_i16(self, lo: Self::i32, hi: Self::i32) -> Self::i16 {
        unsafe {
            let lo = _mm512_cvtsepi32_epi16(lo);
            let hi = _mm512_cvtsepi32_epi16(hi);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        }
    }

    #[inline(always)]
    fn narrow_saturating_u64_to_u32(self, lo: Self::u64, hi: Self::u64) -> Self::u32 {
        unsafe {
            let lo = _mm512_cvtusepi64_epi32(lo);
            let hi = _mm512_cvtusepi64_epi32(hi);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        }
    }

    #[inline(always)]
    fn narrow_saturating_i64_to_i32(self, lo: Self::i64, hi: Self::i64) -> Self::i32 {
        unsafe {
            let lo = _mm512_cvtsepi64_epi32(lo);
            let hi = _mm512_cvtsepi64_epi32(hi);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        }
    }

    #[inline(always)]
    fn reduce_sum_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let s = _mm512_sad_epu8(a, _mm512_setzero_si512());
            _mm512_reduce_add_epi64(s) as u8
        }
    }

    #[inline(always)]
    fn reduce_max_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let x0 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(a));
            let x1 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(a));
            let x2 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(a));
            let x3 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(a));
            _mm512_reduce_max_epu32(_mm512_max_epu32(_mm512_max_epu32(x0, x1), _mm512_max_epu32(x2, x3))) as u8
        }
    }

    #[inline(always)]
    fn reduce_min_u8(self, a: Self::u8) -> u8 {
        unsafe {
            let x0 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(a));
            let x1 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(a));
            let x2 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(a));
            let x3 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(a));
            _mm512_reduce_min_epu32(_mm512_min_epu32(_mm512_min_epu32(x0, x1), _mm512_min_epu32(x2, x3))) as u8
        }
    }

    #[inline(always)]
    fn shlv_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe {
            let mask = _mm512_set1_epi16(0x00FF);
            let lo = _mm512_and_si512(_mm512_sllv_epi16(_mm512_and_si512(a, mask), _mm512_and_si512(b, mask)), mask);
            let hi = _mm512_slli_epi16::<8>(_mm512_sllv_epi16(_mm512_srli_epi16::<8>(a), _mm512_srli_epi16::<8>(b)));
            _mm512_or_si512(lo, hi)
        }
    }

    #[inline(always)]
    fn shrv_u8(self, a: Self::u8, b: Self::u8) -> Self::u8 {
        unsafe {
            let mask = _mm512_set1_epi16(0x00FF);
            let lo = _mm512_srlv_epi16(_mm512_and_si512(a, mask), _mm512_and_si512(b, mask));
            let hi = _mm512_slli_epi16::<8>(_mm512_srlv_epi16(_mm512_srli_epi16::<8>(a), _mm512_srli_epi16::<8>(b)));
            _mm512_or_si512(lo, hi)
        }
    }

    #[inline(always)]
    fn extract_u8<const LANE: usize>(self, v: Self::u8) -> u8 {
        assert!(LANE < 64);

        let mut data = [0u8; 64];
        self.store_u8(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_u8<const LANE: usize>(self, v: Self::u8, x: u8) -> Self::u8 {
        assert!(LANE < 64);

        let mut data = [0u8; 64];
        self.store_u8(&mut data, v);
        data[LANE] = x;
        self.load_u8(&data)
    }

    #[inline(always)]
    fn permute_u8(self, a: Self::u8, indices: Self::u8) -> Self::u8 {
        let mut data = [0u8; 64];
        let mut idx = [0u8; 64];
        self.store_u8(&mut data, a);
        self.store_u8(&mut idx, indices);
        let mut out = [0u8; 64];
        for i in 0..64 {
            let index = idx[i] as u64;
            if index < 64 {
                out[i] = data[index as usize];
            }
        }
        self.load_u8(&out)
    }

    #[inline(always)]
    fn shuffle_u8(self, lo: Self::u8, hi: Self::u8, indices: Self::u8) -> Self::u8 {
        let mut lo_data = [0u8; 64];
        let mut hi_data = [0u8; 64];
        let mut idx = [0u8; 64];
        self.store_u8(&mut lo_data, lo);
        self.store_u8(&mut hi_data, hi);
        self.store_u8(&mut idx, indices);
        let mut out = [0u8; 64];
        for i in 0..64 {
            let index = idx[i] as u64;
            out[i] = if index < 64 {
                lo_data[index as usize]
            } else if index < 128 {
                hi_data[(index - 64) as usize]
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
            let x0 = _mm512_cvtepi8_epi32(_mm512_castsi512_si128(a));
            let x1 = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<1>(a));
            let x2 = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<2>(a));
            let x3 = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<3>(a));
            _mm512_reduce_max_epi32(_mm512_max_epi32(_mm512_max_epi32(x0, x1), _mm512_max_epi32(x2, x3))) as i8
        }
    }

    #[inline(always)]
    fn reduce_min_i8(self, a: Self::i8) -> i8 {
        unsafe {
            let x0 = _mm512_cvtepi8_epi32(_mm512_castsi512_si128(a));
            let x1 = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<1>(a));
            let x2 = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<2>(a));
            let x3 = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32::<3>(a));
            _mm512_reduce_min_epi32(_mm512_min_epi32(_mm512_min_epi32(x0, x1), _mm512_min_epi32(x2, x3))) as i8
        }
    }

    #[inline(always)]
    fn shlv_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        self.shlv_u8(a, b)
    }

    #[inline(always)]
    fn shrv_i8(self, a: Self::i8, b: Self::i8) -> Self::i8 {
        unsafe {
            let sign = _mm512_movepi8_mask(a);
            let shift = _mm512_sub_epi8(_mm512_set1_epi8(8), _mm512_min_epu8(b, _mm512_set1_epi8(8)));
            let fill = self.shlv_u8(_mm512_maskz_set1_epi8(sign, -1), shift);
            _mm512_or_si512(self.shrv_u8(a, b), fill)
        }
    }

    #[inline(always)]
    fn extract_i8<const LANE: usize>(self, v: Self::i8) -> i8 {
        assert!(LANE < 64);

        let mut data = [0i8; 64];
        self.store_i8(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_i8<const LANE: usize>(self, v: Self::i8, x: i8) -> Self::i8 {
        assert!(LANE < 64);

        let mut data = [0i8; 64];
        self.store_i8(&mut data, v);
        data[LANE] = x;
        self.load_i8(&data)
    }

    #[inline(always)]
    fn permute_i8(self, a: Self::i8, indices: Self::u8) -> Self::i8 {
        let mut data = [0i8; 64];
        let mut idx = [0u8; 64];
        self.store_i8(&mut data, a);
        self.store_u8(&mut idx, indices);
        let mut out = [0i8; 64];
        for i in 0..64 {
            let index = idx[i] as u64;
            if index < 64 {
                out[i] = data[index as usize];
            }
        }
        self.load_i8(&out)
    }

    #[inline(always)]
    fn shuffle_i8(self, lo: Self::i8, hi: Self::i8, indices: Self::u8) -> Self::i8 {
        let mut lo_data = [0i8; 64];
        let mut hi_data = [0i8; 64];
        let mut idx = [0u8; 64];
        self.store_i8(&mut lo_data, lo);
        self.store_i8(&mut hi_data, hi);
        self.store_u8(&mut idx, indices);
        let mut out = [0i8; 64];
        for i in 0..64 {
            let index = idx[i] as u64;
            out[i] = if index < 64 {
                lo_data[index as usize]
            } else if index < 128 {
                hi_data[(index - 64) as usize]
            } else {
                0
            };
        }
        self.load_i8(&out)
    }

    #[inline(always)]
    fn reduce_sum_u16(self, a: Self::u16) -> u16 {
        unsafe {
            let s = _mm512_madd_epi16(a, _mm512_set1_epi16(1));
            _mm512_reduce_add_epi32(s) as u16
        }
    }

    #[inline(always)]
    fn reduce_max_u16(self, a: Self::u16) -> u16 {
        unsafe {
            let lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a));
            let hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(a));
            (_mm512_reduce_max_epu32(lo)).max(_mm512_reduce_max_epu32(hi)) as u16
        }
    }

    #[inline(always)]
    fn reduce_min_u16(self, a: Self::u16) -> u16 {
        unsafe {
            let lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a));
            let hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(a));
            (_mm512_reduce_min_epu32(lo)).min(_mm512_reduce_min_epu32(hi)) as u16
        }
    }

    #[inline(always)]
    fn shlv_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_sllv_epi16(a, b) }
    }

    #[inline(always)]
    fn shrv_u16(self, a: Self::u16, b: Self::u16) -> Self::u16 {
        unsafe { _mm512_srlv_epi16(a, b) }
    }

    #[inline(always)]
    fn extract_u16<const LANE: usize>(self, v: Self::u16) -> u16 {
        assert!(LANE < 32);

        let mut data = [0u16; 32];
        self.store_u16(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_u16<const LANE: usize>(self, v: Self::u16, x: u16) -> Self::u16 {
        assert!(LANE < 32);

        let mut data = [0u16; 32];
        self.store_u16(&mut data, v);
        data[LANE] = x;
        self.load_u16(&data)
    }

    #[inline(always)]
    fn permute_u16(self, a: Self::u16, indices: Self::u16) -> Self::u16 {
        unsafe {
            let mask = _mm512_cmplt_epu16_mask(indices, _mm512_set1_epi16(32));
            _mm512_maskz_permutexvar_epi16(mask, indices, a)
        }
    }

    #[inline(always)]
    fn shuffle_u16(self, lo: Self::u16, hi: Self::u16, indices: Self::u16) -> Self::u16 {
        unsafe {
            let mask = _mm512_cmplt_epu16_mask(indices, _mm512_set1_epi16(64));
            _mm512_maskz_permutex2var_epi16(mask, lo, indices, hi)
        }
    }

    #[inline(always)]
    fn reduce_sum_i16(self, a: Self::i16) -> i16 {
        self.reduce_sum_u16(a) as i16
    }

    #[inline(always)]
    fn reduce_max_i16(self, a: Self::i16) -> i16 {
        unsafe {
            let lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a));
            let hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(a));
            (_mm512_reduce_max_epi32(lo)).max(_mm512_reduce_max_epi32(hi)) as i16
        }
    }

    #[inline(always)]
    fn reduce_min_i16(self, a: Self::i16) -> i16 {
        unsafe {
            let lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a));
            let hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(a));
            (_mm512_reduce_min_epi32(lo)).min(_mm512_reduce_min_epi32(hi)) as i16
        }
    }

    #[inline(always)]
    fn shlv_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_sllv_epi16(a, b) }
    }

    #[inline(always)]
    fn shrv_i16(self, a: Self::i16, b: Self::i16) -> Self::i16 {
        unsafe { _mm512_srav_epi16(a, b) }
    }

    #[inline(always)]
    fn extract_i16<const LANE: usize>(self, v: Self::i16) -> i16 {
        assert!(LANE < 32);

        let mut data = [0i16; 32];
        self.store_i16(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_i16<const LANE: usize>(self, v: Self::i16, x: i16) -> Self::i16 {
        assert!(LANE < 32);

        let mut data = [0i16; 32];
        self.store_i16(&mut data, v);
        data[LANE] = x;
        self.load_i16(&data)
    }

    #[inline(always)]
    fn permute_i16(self, a: Self::i16, indices: Self::u16) -> Self::i16 {
        unsafe {
            let mask = _mm512_cmplt_epu16_mask(indices, _mm512_set1_epi16(32));
            _mm512_maskz_permutexvar_epi16(mask, indices, a)
        }
    }

    #[inline(always)]
    fn shuffle_i16(self, lo: Self::i16, hi: Self::i16, indices: Self::u16) -> Self::i16 {
        unsafe {
            let mask = _mm512_cmplt_epu16_mask(indices, _mm512_set1_epi16(64));
            _mm512_maskz_permutex2var_epi16(mask, lo, indices, hi)
        }
    }

    #[inline(always)]
    fn reduce_sum_u32(self, a: Self::u32) -> u32 {
        unsafe { _mm512_reduce_add_epi32(a) as u32 }
    }

    #[inline(always)]
    fn reduce_max_u32(self, a: Self::u32) -> u32 {
        unsafe { _mm512_reduce_max_epu32(a) }
    }

    #[inline(always)]
    fn reduce_min_u32(self, a: Self::u32) -> u32 {
        unsafe { _mm512_reduce_min_epu32(a) }
    }

    #[inline(always)]
    fn shlv_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_sllv_epi32(a, b) }
    }

    #[inline(always)]
    fn shrv_u32(self, a: Self::u32, b: Self::u32) -> Self::u32 {
        unsafe { _mm512_srlv_epi32(a, b) }
    }

    #[inline(always)]
    fn extract_u32<const LANE: usize>(self, v: Self::u32) -> u32 {
        assert!(LANE < 16);

        let mut data = [0u32; 16];
        self.store_u32(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_u32<const LANE: usize>(self, v: Self::u32, x: u32) -> Self::u32 {
        assert!(LANE < 16);

        let mut data = [0u32; 16];
        self.store_u32(&mut data, v);
        data[LANE] = x;
        self.load_u32(&data)
    }

    #[inline(always)]
    fn permute_u32(self, a: Self::u32, indices: Self::u32) -> Self::u32 {
        unsafe {
            let mask = _mm512_cmplt_epu32_mask(indices, _mm512_set1_epi32(16));
            _mm512_maskz_permutexvar_epi32(mask, indices, a)
        }
    }

    #[inline(always)]
    fn shuffle_u32(self, lo: Self::u32, hi: Self::u32, indices: Self::u32) -> Self::u32 {
        unsafe {
            let mask = _mm512_cmplt_epu32_mask(indices, _mm512_set1_epi32(32));
            _mm512_maskz_permutex2var_epi32(mask, lo, indices, hi)
        }
    }

    #[inline(always)]
    fn reduce_sum_i32(self, a: Self::i32) -> i32 {
        unsafe { _mm512_reduce_add_epi32(a) }
    }

    #[inline(always)]
    fn reduce_max_i32(self, a: Self::i32) -> i32 {
        unsafe { _mm512_reduce_max_epi32(a) }
    }

    #[inline(always)]
    fn reduce_min_i32(self, a: Self::i32) -> i32 {
        unsafe { _mm512_reduce_min_epi32(a) }
    }

    #[inline(always)]
    fn shlv_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_sllv_epi32(a, b) }
    }

    #[inline(always)]
    fn shrv_i32(self, a: Self::i32, b: Self::i32) -> Self::i32 {
        unsafe { _mm512_srav_epi32(a, b) }
    }

    #[inline(always)]
    fn extract_i32<const LANE: usize>(self, v: Self::i32) -> i32 {
        assert!(LANE < 16);

        let mut data = [0i32; 16];
        self.store_i32(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_i32<const LANE: usize>(self, v: Self::i32, x: i32) -> Self::i32 {
        assert!(LANE < 16);

        let mut data = [0i32; 16];
        self.store_i32(&mut data, v);
        data[LANE] = x;
        self.load_i32(&data)
    }

    #[inline(always)]
    fn permute_i32(self, a: Self::i32, indices: Self::u32) -> Self::i32 {
        unsafe {
            let mask = _mm512_cmplt_epu32_mask(indices, _mm512_set1_epi32(16));
            _mm512_maskz_permutexvar_epi32(mask, indices, a)
        }
    }

    #[inline(always)]
    fn shuffle_i32(self, lo: Self::i32, hi: Self::i32, indices: Self::u32) -> Self::i32 {
        unsafe {
            let mask = _mm512_cmplt_epu32_mask(indices, _mm512_set1_epi32(32));
            _mm512_maskz_permutex2var_epi32(mask, lo, indices, hi)
        }
    }

    #[inline(always)]
    fn reduce_sum_u64(self, a: Self::u64) -> u64 {
        unsafe { _mm512_reduce_add_epi64(a) as u64 }
    }

    #[inline(always)]
    fn reduce_max_u64(self, a: Self::u64) -> u64 {
        unsafe { _mm512_reduce_max_epu64(a) }
    }

    #[inline(always)]
    fn reduce_min_u64(self, a: Self::u64) -> u64 {
        unsafe { _mm512_reduce_min_epu64(a) }
    }

    #[inline(always)]
    fn shlv_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_sllv_epi64(a, b) }
    }

    #[inline(always)]
    fn shrv_u64(self, a: Self::u64, b: Self::u64) -> Self::u64 {
        unsafe { _mm512_srlv_epi64(a, b) }
    }

    #[inline(always)]
    fn extract_u64<const LANE: usize>(self, v: Self::u64) -> u64 {
        assert!(LANE < 8);

        let mut data = [0u64; 8];
        self.store_u64(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_u64<const LANE: usize>(self, v: Self::u64, x: u64) -> Self::u64 {
        assert!(LANE < 8);

        let mut data = [0u64; 8];
        self.store_u64(&mut data, v);
        data[LANE] = x;
        self.load_u64(&data)
    }

    #[inline(always)]
    fn permute_u64(self, a: Self::u64, indices: Self::u64) -> Self::u64 {
        unsafe {
            let mask = _mm512_cmplt_epu64_mask(indices, _mm512_set1_epi64(8));
            _mm512_maskz_permutexvar_epi64(mask, indices, a)
        }
    }

    #[inline(always)]
    fn shuffle_u64(self, lo: Self::u64, hi: Self::u64, indices: Self::u64) -> Self::u64 {
        unsafe {
            let mask = _mm512_cmplt_epu64_mask(indices, _mm512_set1_epi64(16));
            _mm512_maskz_permutex2var_epi64(mask, lo, indices, hi)
        }
    }

    #[inline(always)]
    fn reduce_sum_i64(self, a: Self::i64) -> i64 {
        unsafe { _mm512_reduce_add_epi64(a) }
    }

    #[inline(always)]
    fn reduce_max_i64(self, a: Self::i64) -> i64 {
        unsafe { _mm512_reduce_max_epi64(a) }
    }

    #[inline(always)]
    fn reduce_min_i64(self, a: Self::i64) -> i64 {
        unsafe { _mm512_reduce_min_epi64(a) }
    }

    #[inline(always)]
    fn shlv_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_sllv_epi64(a, b) }
    }

    #[inline(always)]
    fn shrv_i64(self, a: Self::i64, b: Self::i64) -> Self::i64 {
        unsafe { _mm512_srav_epi64(a, b) }
    }

    #[inline(always)]
    fn extract_i64<const LANE: usize>(self, v: Self::i64) -> i64 {
        assert!(LANE < 8);

        let mut data = [0i64; 8];
        self.store_i64(&mut data, v);
        data[LANE]
    }

    #[inline(always)]
    fn insert_i64<const LANE: usize>(self, v: Self::i64, x: i64) -> Self::i64 {
        assert!(LANE < 8);

        let mut data = [0i64; 8];
        self.store_i64(&mut data, v);
        data[LANE] = x;
        self.load_i64(&data)
    }

    #[inline(always)]
    fn permute_i64(self, a: Self::i64, indices: Self::u64) -> Self::i64 {
        unsafe {
            let mask = _mm512_cmplt_epu64_mask(indices, _mm512_set1_epi64(8));
            _mm512_maskz_permutexvar_epi64(mask, indices, a)
        }
    }

    #[inline(always)]
    fn shuffle_i64(self, lo: Self::i64, hi: Self::i64, indices: Self::u64) -> Self::i64 {
        unsafe {
            let mask = _mm512_cmplt_epu64_mask(indices, _mm512_set1_epi64(16));
            _mm512_maskz_permutex2var_epi64(mask, lo, indices, hi)
        }
    }
}

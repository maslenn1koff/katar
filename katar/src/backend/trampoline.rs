#[cfg(target_arch = "aarch64")]
use crate::{SimdOp, backend::aarch64};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::{SimdOp, backend::x86};

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
/// # Safety
/// Trampoline for NEON.
pub unsafe fn trampoline_neon<Op: SimdOp>(op: Op) -> Op::Result {
    op.call(aarch64::neon::Neon)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
/// # Safety
/// Trampoline for SSE2.
pub unsafe fn trampoline_sse2<Op: SimdOp>(op: Op) -> Op::Result {
    op.call(x86::sse2::Sse2)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2,sse4.1")]
/// # Safety
/// Trampoline for SSE4.1.
pub unsafe fn trampoline_sse4_1<Op: SimdOp>(op: Op) -> Op::Result {
    op.call(x86::sse4_1::Sse4_1)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
/// # Safety
/// Trampoline for AVX2 + FMA.
pub unsafe fn trampoline_avx2_fma<Op: SimdOp>(op: Op) -> Op::Result {
    op.call(x86::avx2::Avx2Fma)
}

#[cfg(feature = "avx512")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
/// # Safety
/// Trampoline for AVX512.
pub unsafe fn trampoline_avx512<Op: SimdOp>(op: Op) -> Op::Result {
    op.call(x86::avx512::Avx512Software::new())
}

#[cfg(feature = "avx512")]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512bitalg,avx512cd,avx512vpopcntdq")]
/// # Safety
/// Trampoline for AVX512Ex.
pub unsafe fn trampoline_avx512ex<Op: SimdOp>(op: Op) -> Op::Result {
    op.call(x86::avx512::Avx512Native::new())
}

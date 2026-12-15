pub mod fallback;

macro_rules! define_raw_ptr_io_ops {
    ($ty:ident, $lanes:ident) => {
        paste::paste! {
            #[inline(always)]
            unsafe fn [<load_unchecked_raw_ptr_ $ty>](
                self,
                src: *const $ty,
            ) -> Self::$ty {
                let src = unsafe { core::slice::from_raw_parts(src, Self::$lanes) };
                unsafe { self.[<load_unchecked_ $ty>](src) }
            }

            #[inline(always)]
            unsafe fn [<store_unchecked_raw_ptr_ $ty>](
                self,
                dst: *mut $ty,
                value: Self::$ty,
            ) {
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(dst, Self::$lanes)
                };
                unsafe { self.[<store_unchecked_ $ty>](dst, value) }
            }
        }
    };
}

#[cfg(target_arch = "wasm32")]
pub mod wasm32;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod x86;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;

pub mod trampoline;

#[cfg(test)]
mod tests;

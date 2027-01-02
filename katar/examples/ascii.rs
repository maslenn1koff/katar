use katar::prelude::*;

struct AsciiLowerCase<'a>(&'a mut [u8]);

impl SimdOp for AsciiLowerCase<'_> {
    type Result = ();

    #[inline(always)]
    fn call<S: Simd>(self, simd: S) {
        let case_bit = simd.splat_u8(0x20);
        let lower_bound = simd.splat_u8(b'a');
        let range = simd.splat_u8(26);

        let mut chunks = self.0.chunks_exact_mut(S::i8_lanes);
        for chunk in &mut chunks {
            let x = unsafe { simd.load_unchecked_u8(chunk) };
            let x_conv = simd.bitor_u8(x, case_bit);
            let mask = simd.lt_u8(simd.sub_u8(x_conv, lower_bound), range);
            let result = simd.select_u8(mask, x_conv, x);
            unsafe { simd.store_unchecked_u8(chunk, result) };
        }

        for byte in chunks.into_remainder() {
            if byte.is_ascii_uppercase() {
                *byte |= 0x20;
            }
        }
    }
}

fn main() {
    let mut data = *b"HELLo WoRlD!!! 123";

    let ctx = SimdContext::new();
    ctx.dispatch(AsciiLowerCase(&mut data));

    assert_eq!(&data, b"hello world!!! 123");
    println!("running on {:?}", ctx.backend());
}

use katar::prelude::*;

struct Dot<'a>(&'a [f32], &'a [f32]);

impl<'a> SimdOp for Dot<'a> {
    type Result = f32;

    #[inline(always)]
    fn call<S: Simd>(self, simd: S) -> Self::Result {
        assert_eq!(self.0.len(), self.1.len());

        let (x_head, x_tail) = chunks_simd_f32::<4, _>(&simd, self.0);
        let (y_head, y_tail) = chunks_simd_f32::<4, _>(&simd, self.1);
        let (small_x_head, x_tail) = chunks_simd_f32::<1, _>(&simd, x_tail);
        let (small_y_head, y_tail) = chunks_simd_f32::<1, _>(&simd, y_tail);

        let mut acc = [simd.splat_f32(0.0); 4];

        for (x, y) in x_head.zip(y_head) {
            acc[0] = simd.mul_add_f32(x[0], y[0], acc[0]);
            acc[1] = simd.mul_add_f32(x[1], y[1], acc[1]);
            acc[2] = simd.mul_add_f32(x[2], y[2], acc[2]);
            acc[3] = simd.mul_add_f32(x[3], y[3], acc[3]);
        }

        for (x, y) in small_x_head.zip(small_y_head) {
            acc[0] = simd.mul_add_f32(x[0], y[0], acc[0]);
        }

        acc[0] = simd.add_f32(acc[0], acc[1]);
        acc[1] = simd.add_f32(acc[2], acc[3]);
        acc[0] = simd.add_f32(acc[0], acc[1]);

        let mut product = simd.reduce_sum_f32(acc[0]);
        for (x, y) in x_tail.iter().zip(y_tail.iter()) {
            product += x * y;
        }

        product
    }
}

fn main() {
    let x = vec![1.0; 4096];
    let y = vec![2.0; 4096];

    let ctx = SimdContext::new();
    let product = ctx.dispatch(Dot(&x, &y));
    println!("dot product: {product}");
    println!("running on {:?}", ctx.backend());
}

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use katar::prelude::*;
use std::hint::black_box;

const LENS: [usize; 5] = [256, 4 * 1024, 16 * 1024, 32 * 1024, 64 * 1024];

struct KatarDot<'a>(&'a [f32], &'a [f32]);

impl<'a> SimdOp for KatarDot<'a> {
    type Result = f32;

    #[inline(always)]
    fn call<S: Simd>(self, simd: S) -> Self::Result {
        let (x_head, x_tail) = chunks_simd_f32::<8, _>(&simd, self.0);
        let (y_head, y_tail) = chunks_simd_f32::<8, _>(&simd, self.1);
        let (small_x_head, x_tail) = chunks_simd_f32::<1, _>(&simd, x_tail);
        let (small_y_head, y_tail) = chunks_simd_f32::<1, _>(&simd, y_tail);
        let mut acc = [simd.splat_f32(0.0); 8];

        for (xs, ys) in x_head.zip(y_head) {
            acc[0] = simd.mul_add_f32(xs[0], ys[0], acc[0]);
            acc[1] = simd.mul_add_f32(xs[1], ys[1], acc[1]);
            acc[2] = simd.mul_add_f32(xs[2], ys[2], acc[2]);
            acc[3] = simd.mul_add_f32(xs[3], ys[3], acc[3]);
            acc[4] = simd.mul_add_f32(xs[4], ys[4], acc[4]);
            acc[5] = simd.mul_add_f32(xs[5], ys[5], acc[5]);
            acc[6] = simd.mul_add_f32(xs[6], ys[6], acc[6]);
            acc[7] = simd.mul_add_f32(xs[7], ys[7], acc[7]);
        }

        for (xs, ys) in small_x_head.zip(small_y_head) {
            acc[0] = simd.mul_add_f32(xs[0], ys[0], acc[0]);
        }

        acc[0] = simd.add_f32(acc[0], acc[1]);
        acc[1] = simd.add_f32(acc[2], acc[3]);
        acc[2] = simd.add_f32(acc[4], acc[5]);
        acc[3] = simd.add_f32(acc[6], acc[7]);
        acc[0] = simd.add_f32(acc[0], acc[1]);
        acc[1] = simd.add_f32(acc[2], acc[3]);
        acc[0] = simd.add_f32(acc[0], acc[1]);

        let mut result = simd.reduce_sum_f32(acc[0]);
        for (x, y) in x_tail.iter().zip(y_tail) {
            result += x * y;
        }
        result
    }
}

struct PulpDot<'a>(&'a [f32], &'a [f32]);

impl<'a> pulp::WithSimd for PulpDot<'a> {
    type Output = f32;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        struct Dispatch<'a, S>(S, &'a [f32], &'a [f32]);

        impl<'a, S: pulp::Simd> pulp::NullaryFnOnce for Dispatch<'a, S> {
            type Output = f32;

            #[inline(always)]
            fn call(self) -> Self::Output {
                let Self(simd, x, y) = self;

                let (x_head, x_tail) = S::as_simd_f32s(x);
                let (y_head, y_tail) = S::as_simd_f32s(y);
                let (x_vectors, x_remainder) = pulp::as_arrays::<8, _>(x_head);
                let (y_vectors, y_remainder) = pulp::as_arrays::<8, _>(y_head);
                let mut acc = [simd.splat_f32s(0.0); 8];

                for (xs, ys) in x_vectors.iter().zip(y_vectors) {
                    for i in 0..8 {
                        acc[i] = simd.mul_add_f32s(xs[i], ys[i], acc[i]);
                    }
                }

                for (x, y) in x_remainder.iter().zip(y_remainder) {
                    acc[0] = simd.mul_add_f32s(*x, *y, acc[0]);
                }

                acc[0] = simd.add_f32s(acc[0], acc[1]);
                acc[1] = simd.add_f32s(acc[2], acc[3]);
                acc[2] = simd.add_f32s(acc[4], acc[5]);
                acc[3] = simd.add_f32s(acc[6], acc[7]);
                acc[0] = simd.add_f32s(acc[0], acc[1]);
                acc[1] = simd.add_f32s(acc[2], acc[3]);
                acc[0] = simd.add_f32s(acc[0], acc[1]);

                let mut result = simd.reduce_sum_f32s(acc[0]);
                for (x, y) in x_tail.iter().zip(y_tail) {
                    result += x * y;
                }
                result
            }
        }

        simd.vectorize(Dispatch(simd, self.0, self.1))
    }
}

#[inline(always)]
fn dot_fearless<S: fearless_simd::Simd>(simd: S, x: &[f32], y: &[f32]) -> f32 {
    use fearless_simd::prelude::*;

    let lanes = S::f32s::LEN;
    let block_len = lanes * 8;
    let head_len = x.len() / block_len * block_len;
    let (x_head, x_tail) = x.split_at(head_len);
    let (y_head, y_tail) = y.split_at(head_len);
    let mut acc = [S::f32s::splat(simd, 0.0); 8];

    for (xs, ys) in x_head.chunks_exact(block_len).zip(y_head.chunks_exact(block_len)) {
        for (i, acc_i) in acc.iter_mut().enumerate() {
            let start = i * lanes;
            let end = start + lanes;
            let xv = S::f32s::from_slice(simd, &xs[start..end]);
            let yv = S::f32s::from_slice(simd, &ys[start..end]);
            *acc_i = xv.mul_add(yv, *acc_i);
        }
    }

    acc[0] += acc[1];
    acc[2] += acc[3];
    acc[4] += acc[5];
    acc[6] += acc[7];
    acc[0] += acc[2];
    acc[4] += acc[6];
    acc[0] += acc[4];

    let mut result = acc[0].as_slice().iter().copied().sum::<f32>();
    for (x, y) in x_tail.iter().zip(y_tail) {
        result += x * y;
    }
    result
}

fn bench_dot(c: &mut Criterion) {
    let context = SimdContext::new();
    let pulp_arch = pulp::Arch::new();
    let fearless_level = fearless_simd::Level::new();

    let mut group = c.benchmark_group("dot");

    for len in LENS {
        let x = vec![1.25_f32; len];
        let y = vec![0.75_f32; len];

        let x = x.as_slice();
        let y = y.as_slice();

        group.bench_function(BenchmarkId::new("katar", len), |b| {
            b.iter(|| black_box(context.dispatch(KatarDot(black_box(x), black_box(y)))));
        });

        group.bench_function(BenchmarkId::new("pulp", len), |b| {
            b.iter(|| black_box(pulp_arch.dispatch(PulpDot(black_box(x), black_box(y)))));
        });

        group.bench_function(BenchmarkId::new("fearless_simd", len), |b| {
            b.iter(|| {
                black_box(fearless_simd::dispatch!(
                    fearless_level,
                    simd => dot_fearless(simd, black_box(x), black_box(y))
                ))
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_dot);
criterion_main!(benches);

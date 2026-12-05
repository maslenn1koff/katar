use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use katar::prelude::*;
use std::hint::black_box;

const LENS: [usize; 5] = [256, 4 * 1024, 16 * 1024, 32 * 1024, 64 * 1024];

struct KatarLowercase<'a>(&'a mut [u8]);

impl<'a> SimdOp for KatarLowercase<'a> {
    type Result = ();

    #[inline(always)]
    fn call<S: Simd>(self, simd: S) {
        let case_bit = simd.splat_u8(0x20);
        let lower_bound = simd.splat_u8(b'a');
        let range = simd.splat_u8(26);

        let mut chunks = self.0.chunks_exact_mut(S::b8_lanes);
        for block in &mut chunks {
            let x = unsafe { simd.load_unchecked_u8(block) };
            let x_conv = simd.bitor_u8(x, case_bit);
            let mask = simd.lt_u8(simd.sub_u8(x_conv, lower_bound), range);
            let result = simd.select_u8(mask, x_conv, x);
            unsafe { simd.store_unchecked_u8(block, result) };
        }

        for byte in chunks.into_remainder() {
            if byte.is_ascii_uppercase() {
                *byte |= 0x20;
            }
        }
    }
}

struct PulpLowercase<'a>(&'a mut [u8]);

impl<'a> pulp::WithSimd for PulpLowercase<'a> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        struct Dispatch<'a, S>(S, &'a mut [u8]);

        impl<'a, S: pulp::Simd> pulp::NullaryFnOnce for Dispatch<'a, S> {
            type Output = ();

            #[inline(always)]
            fn call(self) {
                let Self(simd, data) = self;
                let (vectors, tail) = S::as_mut_simd_u8s(data);
                let case_bit = simd.splat_u8s(0x20);
                let lower_bound = simd.splat_u8s(b'a');
                let range = simd.splat_u8s(26);

                for block in vectors {
                    let original = *block;
                    let converted = simd.or_u8s(original, case_bit);
                    let mask = simd.less_than_u8s(simd.sub_u8s(converted, lower_bound), range);
                    let mask = simd.transmute_u8s_m8s(mask);
                    let inverse_mask = simd.not_u8s(mask);

                    *block = simd.or_u8s(simd.and_u8s(mask, converted), simd.and_u8s(inverse_mask, original));
                }

                for byte in tail {
                    if byte.is_ascii_uppercase() {
                        *byte |= 0x20;
                    }
                }
            }
        }

        simd.vectorize(Dispatch(simd, self.0))
    }
}

#[inline(always)]
fn lowercase_fearless<S: fearless_simd::Simd>(simd: S, data: &mut [u8]) {
    use fearless_simd::prelude::*;
    use fearless_simd::u8x64;

    let case_bit = simd.splat_u8x64(0x20);
    let lower_bound = simd.splat_u8x64(b'a');
    let range = simd.splat_u8x64(26);

    let (chunks, remainder) = data.as_chunks_mut::<64>();
    for block in chunks {
        let x = u8x64::<S>::from_slice(simd, block);
        let converted = simd.or_u8x64(x, case_bit);
        let mask = simd.simd_lt_u8x64(simd.sub_u8x64(converted, lower_bound), range);
        simd.select_u8x64(mask, converted, x).store_slice(block);
    }

    for byte in remainder {
        if byte.is_ascii_uppercase() {
            *byte |= 0x20;
        }
    }
}

fn bench_ascii_lowercase(c: &mut Criterion) {
    let context = SimdContext::new();
    let pulp_arch = pulp::Arch::new();
    let fearless_level = fearless_simd::Level::new();

    let mut group = c.benchmark_group("ascii_lowercase");

    for len in LENS {
        let input: Vec<u8> = (0..len)
            .map(|i| match i % 4 {
                0 => b'A' + (i % 26) as u8,
                1 => b'a' + (i % 26) as u8,
                2 => b'0' + (i % 10) as u8,
                _ => b'!',
            })
            .collect();

        group.bench_function(BenchmarkId::new("katar", len), |b| {
            b.iter_batched(
                || input.clone(),
                |mut data| {
                    context.dispatch(KatarLowercase(&mut data));
                    black_box(data)
                },
                BatchSize::SmallInput,
            );
        });

        group.bench_function(BenchmarkId::new("pulp", len), |b| {
            b.iter_batched(
                || input.clone(),
                |mut data| {
                    pulp_arch.dispatch(PulpLowercase(&mut data));
                    black_box(data)
                },
                BatchSize::SmallInput,
            );
        });

        group.bench_function(BenchmarkId::new("fearless_simd", len), |b| {
            b.iter_batched(
                || input.clone(),
                |mut data| {
                    fearless_simd::dispatch!(fearless_level, simd => lowercase_fearless(simd, &mut data));
                    black_box(data)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

criterion_group!(benches, bench_ascii_lowercase);
criterion_main!(benches);

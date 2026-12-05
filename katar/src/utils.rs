use crate::traits::Simd;
use core::iter::ExactSizeIterator;

macro_rules! define_chunks_simd {
    ($ty:ident, $lanes:ident) => {
        paste::paste! {
            /// Splits a slice of `$ty` values into an iterator of arrays of `N` SIMD vectors, plus a remaining slice of `$ty` values.
            pub fn [<chunks_simd_ $ty>]<'a, const N: usize, S: Simd>(simd: &'a S, src: &'a [$ty]) -> (impl ExactSizeIterator<Item = [S::$ty; N]> + 'a, &'a [$ty]) {
                assert!(N > 0);
                assert!(S::$lanes > 0);

                let block = S::$lanes * N;
                let count = src.len() / block;
                let (head, tail) = src.split_at(count * block);
                let vectors = head.chunks_exact(block).map(move |chunk| {
                    unsafe {
                        core::array::from_fn(|i| simd.[<load_unchecked_ $ty>](chunk.get_unchecked(i * S::$lanes..)))
                    }
                });

                (vectors, tail)
            }
        }
    };
}

define_chunks_simd!(f32, b32_lanes);
define_chunks_simd!(f64, b64_lanes);
define_chunks_simd!(u8, b8_lanes);
define_chunks_simd!(i8, b8_lanes);
define_chunks_simd!(u16, b16_lanes);
define_chunks_simd!(i16, b16_lanes);
define_chunks_simd!(u32, b32_lanes);
define_chunks_simd!(i32, b32_lanes);
define_chunks_simd!(u64, b64_lanes);
define_chunks_simd!(i64, b64_lanes);

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::backend::fallback::Scalar;
    use crate::traits::{FloatSimd, IntegerSimd};
    use std::vec::Vec;

    macro_rules! test_chunks_simd {
        ($name:ident, $ty:ident, $lanes:ident, $chunks:ident) => {
            #[test]
            fn $name() {
                let simd = Scalar;
                let lanes = Scalar::$lanes;
                const N: usize = 2;
                let block = lanes * N;
                let len = block * 2 + block / 2;
                let src: Vec<$ty> = (0..len).map(|i| i as $ty).collect();

                let (chunks, tail) = $chunks::<N, Scalar>(&simd, &src);

                assert_eq!(chunks.len(), 2);
                assert_eq!(tail, &src[block * 2..]);

                for (chunk_index, chunk) in chunks.enumerate() {
                    for (vector_index, vector) in chunk.iter().enumerate() {
                        let start = chunk_index * block + vector_index * lanes;
                        assert_eq!(&vector[..], &src[start..start + lanes]);
                    }
                }
            }
        };
    }

    test_chunks_simd!(chunks_f32, f32, f32_lanes, chunks_simd_f32);
    test_chunks_simd!(chunks_f64, f64, f64_lanes, chunks_simd_f64);
    test_chunks_simd!(chunks_u8, u8, b8_lanes, chunks_simd_u8);
    test_chunks_simd!(chunks_i8, i8, b8_lanes, chunks_simd_i8);
    test_chunks_simd!(chunks_u16, u16, b16_lanes, chunks_simd_u16);
    test_chunks_simd!(chunks_i16, i16, b16_lanes, chunks_simd_i16);
    test_chunks_simd!(chunks_u32, u32, b32_lanes, chunks_simd_u32);
    test_chunks_simd!(chunks_i32, i32, b32_lanes, chunks_simd_i32);
    test_chunks_simd!(chunks_u64, u64, b64_lanes, chunks_simd_u64);
    test_chunks_simd!(chunks_i64, i64, b64_lanes, chunks_simd_i64);

    #[test]
    fn chunks_exact_multiple_single_vector() {
        let simd = Scalar;
        let lanes = Scalar::b32_lanes;
        let src: Vec<u32> = (0..lanes * 3).map(|i| i as u32).collect();

        let (chunks, tail) = chunks_simd_u32::<1, Scalar>(&simd, &src);

        assert_eq!(chunks.len(), 3);
        assert!(tail.is_empty());

        for (chunk_index, chunk) in chunks.enumerate() {
            assert_eq!(&chunk[0][..], &src[chunk_index * lanes..(chunk_index + 1) * lanes]);
        }
    }

    #[test]
    fn chunks_three_vectors_per_item() {
        let simd = Scalar;
        let lanes = Scalar::b8_lanes;
        let block = lanes * 3;
        let src: Vec<u8> = (0..block * 2 + 1).map(|i| i as u8).collect();

        let (chunks, tail) = chunks_simd_u8::<3, Scalar>(&simd, &src);

        assert_eq!(chunks.len(), 2);
        assert_eq!(tail, &src[block * 2..]);

        for (chunk_index, chunk) in chunks.enumerate() {
            for (vector_index, vector) in chunk.iter().enumerate() {
                let start = chunk_index * block + vector_index * lanes;
                assert_eq!(&vector[..], &src[start..start + lanes]);
            }
        }
    }

    #[test]
    fn chunks_empty_input() {
        let simd = Scalar;
        let src: [u8; 0] = [];

        let (chunks, tail) = chunks_simd_u8::<2, Scalar>(&simd, &src);

        assert_eq!(chunks.len(), 0);
        assert!(tail.is_empty());
    }

    #[test]
    fn chunks_partial_block() {
        let simd = Scalar;
        let len = Scalar::b16_lanes * 2 - 1;
        let src: Vec<i16> = (0..len).map(|i| i as i16).collect();

        let (chunks, tail) = chunks_simd_i16::<2, Scalar>(&simd, &src);

        assert_eq!(chunks.len(), 0);
        assert_eq!(tail, &src[..]);
    }

    #[test]
    fn chunks_exact_size_iterator() {
        let simd = Scalar;
        let lanes = Scalar::b8_lanes;
        let src: Vec<u8> = (0..lanes * 4).map(|i| i as u8).collect();

        let (mut chunks, _) = chunks_simd_u8::<2, Scalar>(&simd, &src);

        assert_eq!(chunks.size_hint(), (2, Some(2)));
        assert!(chunks.next().is_some());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks.size_hint(), (1, Some(1)));
    }

    #[test]
    #[should_panic]
    fn chunks_zero_vectors_per_item_panics() {
        let simd = Scalar;
        let src = [0u8; 16];

        let _ = chunks_simd_u8::<0, Scalar>(&simd, &src);
    }
}

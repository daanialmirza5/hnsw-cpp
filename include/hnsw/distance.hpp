// Distance kernels used by the index.
//
// Every kernel has a portable scalar version. When the compiler targets AVX2
// (`-mavx2` on GCC/Clang, `/arch:AVX2` on MSVC) the vectorised versions are
// used instead; FMA is used only when the compiler says it is available.
#pragma once

#include <cstddef>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace hnsw {

enum class Metric {
    L2,            // squared Euclidean distance
    InnerProduct,  // 1 - <a, b>; equals cosine distance for unit vectors
};

namespace detail {

inline float l2_sq_scalar(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float dot_scalar(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

#if defined(__AVX2__)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline __m256 madd(__m256 a, __m256 b, __m256 acc) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, acc);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), acc);
#endif
}

inline float l2_sq_avx2(const float* a, const float* b, std::size_t dim) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = madd(d0, d0, acc0);
        acc1 = madd(d1, d1, acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = madd(d0, d0, acc0);
    }
    float sum = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float dot_avx2(const float* a, const float* b, std::size_t dim) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = madd(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = madd(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        acc0 = madd(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
#endif

}  // namespace detail

/// True when the AVX2 kernels were compiled in.
constexpr bool simd_enabled() {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

inline float l2_sq(const float* a, const float* b, std::size_t dim) {
#if defined(__AVX2__)
    return detail::l2_sq_avx2(a, b, dim);
#else
    return detail::l2_sq_scalar(a, b, dim);
#endif
}

inline float dot(const float* a, const float* b, std::size_t dim) {
#if defined(__AVX2__)
    return detail::dot_avx2(a, b, dim);
#else
    return detail::dot_scalar(a, b, dim);
#endif
}

inline float distance(Metric metric, const float* a, const float* b, std::size_t dim) {
    return metric == Metric::L2 ? l2_sq(a, b, dim) : 1.0f - dot(a, b, dim);
}

}  // namespace hnsw

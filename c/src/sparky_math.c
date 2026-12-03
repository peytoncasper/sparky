#include "sparky.h"

#include <math.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define SPARKY_USE_NEON 1
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define SPARKY_USE_AVX2 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define SPARKY_USE_WASM_SIMD 1
#endif

static inline size_t blocks_for_cols(size_t n) {
    return (n / 32u) + ((n % 32u) != 0u ? 1u : 0u);
}

void sparky_q8_0_quantize(const float *src, sparky_q8_block_t *dst, size_t n) {
    size_t n_blocks = blocks_for_cols(n);
    for (size_t b = 0; b < n_blocks; ++b) {
        size_t base = b * 32u;
        size_t rem = (base + 32u <= n) ? 32u : (n - base);
        float amax = 0.0f;
        for (size_t i = 0; i < rem; ++i) {
            float v = src[base + i];
            if (!isfinite(v)) v = 0.0f;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        /* Match export_spky.py threshold (1e-12f) to prevent subnormal 127/amax -> +inf UB */
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst[b].scale = scale;
        for (size_t i = 0; i < 32u; ++i) {
            float v = (i < rem) ? src[base + i] : 0.0f;
            if (!isfinite(v)) v = 0.0f;
            float scaled = v * inv;
            if (scaled > 127.0f) scaled = 127.0f;
            if (scaled < -127.0f) scaled = -127.0f;
            int q = (int)lrintf(scaled);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[b].qs[i] = (int8_t)q;
        }
    }
}

void sparky_q4_0_quantize(const float *src, sparky_q4_block_t *dst, size_t n) {
    size_t n_blocks = blocks_for_cols(n);
    for (size_t b = 0; b < n_blocks; ++b) {
        size_t base = b * 32u;
        size_t rem = (base + 32u <= n) ? 32u : (n - base);
        float amax = 0.0f;
        for (size_t i = 0; i < rem; ++i) {
            float v = src[base + i];
            if (!isfinite(v)) v = 0.0f;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        float scale = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
        float inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        dst[b].scale = scale;
        for (size_t j = 0; j < 16u; ++j) {
            float v0 = (j < rem) ? src[base + j] : 0.0f;
            float v1 = (j + 16u < rem) ? src[base + j + 16u] : 0.0f;
            if (!isfinite(v0)) v0 = 0.0f;
            if (!isfinite(v1)) v1 = 0.0f;
            float s0 = v0 * inv, s1 = v1 * inv;
            if (s0 > 7.0f) s0 = 7.0f;
            if (s0 < -7.0f) s0 = -7.0f;
            if (s1 > 7.0f) s1 = 7.0f;
            if (s1 < -7.0f) s1 = -7.0f;
            int q0 = (int)lrintf(s0);
            int q1 = (int)lrintf(s1);
            if (q0 > 7) q0 = 7;
            if (q0 < -7) q0 = -7;
            if (q1 > 7) q1 = 7;
            if (q1 < -7) q1 = -7;
            dst[b].qs[j] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

float sparky_dot_f32(const float *a, const float *b, uint32_t n) {
#if defined(SPARKY_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t sum4 = vaddq_f32(acc0, acc1);
    float s = vaddvq_f32(sum4);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(SPARKY_USE_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float s = _mm_cvtss_f32(s4);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(SPARKY_USE_AVX2)
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            uint32_t i = 0;
            for (; i + 8u <= cols; i += 8u) {
                __m256 wv = _mm256_loadu_ps(w + i);
                c0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a0 + i), c0);
                c1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a1 + i), c1);
                c2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a2 + i), c2);
                c3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a3 + i), c3);
            }
            float s0 = avx2_hsum_f32(c0), s1 = avx2_hsum_f32(c1);
            float s2 = avx2_hsum_f32(c2), s3 = avx2_hsum_f32(c3);
            for (; i < cols; ++i) { float wi = w[i]; s0 += wi * a0[i]; s1 += wi * a1[i]; s2 += wi * a2[i]; s3 += wi * a3[i]; }
#elif defined(SPARKY_USE_WASM_SIMD)
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(a + i),     wasm_v128_load(b + i)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4)));
    }
    v128_t sum4 = wasm_f32x4_add(acc0, acc1);
    float tmp[4];
    wasm_v128_store(tmp, sum4);
    float s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

void sparky_axpy_f32(float *y, const float *x, float a, uint32_t n) {
#if defined(SPARKY_USE_NEON)
    float32x4_t va = vdupq_n_f32(a);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t y0 = vfmaq_f32(vld1q_f32(y + i),     vld1q_f32(x + i),     va);
        float32x4_t y1 = vfmaq_f32(vld1q_f32(y + i + 4), vld1q_f32(x + i + 4), va);
        vst1q_f32(y + i,     y0);
        vst1q_f32(y + i + 4, y1);
    }
    for (; i < n; ++i) y[i] += a * x[i];
#elif defined(SPARKY_USE_AVX2)
    __m256 va = _mm256_set1_ps(a);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vy = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), va, _mm256_loadu_ps(y + i));
        _mm256_storeu_ps(y + i, vy);
    }
    for (; i < n; ++i) y[i] += a * x[i];
#elif defined(SPARKY_USE_AVX2)
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            uint32_t i = 0;
            for (; i + 8u <= cols; i += 8u) {
                __m256 wv = _mm256_loadu_ps(w + i);
                c0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a0 + i), c0);
                c1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a1 + i), c1);
                c2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a2 + i), c2);
                c3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a3 + i), c3);
            }
            float s0 = avx2_hsum_f32(c0), s1 = avx2_hsum_f32(c1);
            float s2 = avx2_hsum_f32(c2), s3 = avx2_hsum_f32(c3);
            for (; i < cols; ++i) { float wi = w[i]; s0 += wi * a0[i]; s1 += wi * a1[i]; s2 += wi * a2[i]; s3 += wi * a3[i]; }
#elif defined(SPARKY_USE_WASM_SIMD)
    v128_t va = wasm_f32x4_splat(a);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        v128_t y0 = wasm_f32x4_add(wasm_v128_load(y + i),     wasm_f32x4_mul(wasm_v128_load(x + i),     va));
        v128_t y1 = wasm_f32x4_add(wasm_v128_load(y + i + 4), wasm_f32x4_mul(wasm_v128_load(x + i + 4), va));
        wasm_v128_store(y + i,     y0);
        wasm_v128_store(y + i + 4, y1);
    }
    for (; i < n; ++i) y[i] += a * x[i];
#else
    for (uint32_t i = 0; i < n; ++i) y[i] += a * x[i];
#endif
}

static inline float dot_q8_f32(const sparky_q8_block_t *blocks, const float *x, uint32_t cols) {
    size_t n_blocks = blocks_for_cols(cols);
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const sparky_q8_block_t *blk = &blocks[b];
        const float *xp = x + b * 32u;
        uint32_t rem = ((b + 1u) * 32u <= cols) ? 32u : (cols - (uint32_t)(b * 32u));
        float bsum = 0.0f;
#if defined(SPARKY_USE_NEON)
        if (rem == 32u) {
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (int k = 0; k < 32; k += 8) {
                int8x8_t q8 = vld1_s8(blk->qs + k);
                int16x8_t q16 = vmovl_s8(q8);
                float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                acc0 = vfmaq_f32(acc0, f0, vld1q_f32(xp + k));
                acc1 = vfmaq_f32(acc1, f1, vld1q_f32(xp + k + 4));
            }
            bsum = vaddvq_f32(vaddq_f32(acc0, acc1));
        } else {
            for (uint32_t i = 0; i < rem; ++i) bsum += (float)blk->qs[i] * xp[i];
        }
#elif defined(SPARKY_USE_AVX2)
        if (rem == 32u) {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m128i qlo = _mm_loadu_si128((const __m128i *)(const void *)blk->qs);
            __m128i qhi = _mm_loadu_si128((const __m128i *)(const void *)(blk->qs + 16));
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qlo));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qlo, 8)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qhi));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qhi, 8)));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp),      acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp + 8),  acc1);
            acc0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp + 16), acc0);
            acc1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp + 24), acc1);
            acc0 = _mm256_add_ps(acc0, acc1);
            __m128 hi = _mm256_extractf128_ps(acc0, 1);
            __m128 lo = _mm256_castps256_ps128(acc0);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            bsum = _mm_cvtss_f32(s4);
        } else {
            for (uint32_t i = 0; i < rem; ++i) bsum += (float)blk->qs[i] * xp[i];
        }
#elif defined(SPARKY_USE_AVX2)
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            uint32_t i = 0;
            for (; i + 8u <= cols; i += 8u) {
                __m256 wv = _mm256_loadu_ps(w + i);
                c0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a0 + i), c0);
                c1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a1 + i), c1);
                c2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a2 + i), c2);
                c3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a3 + i), c3);
            }
            float s0 = avx2_hsum_f32(c0), s1 = avx2_hsum_f32(c1);
            float s2 = avx2_hsum_f32(c2), s3 = avx2_hsum_f32(c3);
            for (; i < cols; ++i) { float wi = w[i]; s0 += wi * a0[i]; s1 += wi * a1[i]; s2 += wi * a2[i]; s3 += wi * a3[i]; }
#elif defined(SPARKY_USE_WASM_SIMD)
        if (rem == 32u) {
            v128_t acc0 = wasm_f32x4_splat(0.0f);
            v128_t acc1 = wasm_f32x4_splat(0.0f);
            for (int k = 0; k < 32; k += 8) {
                v128_t q16 = wasm_i16x8_load8x8(blk->qs + k);
                v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q16));
                v128_t f1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q16));
                acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(f0, wasm_v128_load(xp + k)));
                acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(f1, wasm_v128_load(xp + k + 4)));
            }
            v128_t sum4 = wasm_f32x4_add(acc0, acc1);
            float tmp[4];
            wasm_v128_store(tmp, sum4);
            bsum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        } else {
            for (uint32_t i = 0; i < rem; ++i) bsum += (float)blk->qs[i] * xp[i];
        }
#else
        for (uint32_t i = 0; i < rem; ++i) {
            bsum += (float)blk->qs[i] * xp[i];
        }
#endif
        total += blk->scale * bsum;
    }
    return total;
}

static inline float dot_q4_f32(const sparky_q4_block_t *blocks, const float *x, uint32_t cols) {
    size_t n_blocks = blocks_for_cols(cols);
    float total = 0.0f;
#if defined(SPARKY_USE_NEON)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t  bias8  = vdupq_n_s8(8);
#elif defined(SPARKY_USE_AVX2)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8  = _mm_set1_epi8(8);
#elif defined(SPARKY_USE_WASM_SIMD)
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t bias8  = wasm_i8x16_splat(8);
#endif
    for (size_t b = 0; b < n_blocks; ++b) {
        const sparky_q4_block_t *blk = &blocks[b];
        const float *xp = x + b * 32u;
        uint32_t rem = ((b + 1u) * 32u <= cols) ? 32u : (cols - (uint32_t)(b * 32u));
        float bsum = 0.0f;
        if (rem == 32u) {
#if defined(SPARKY_USE_NEON)
            uint8x16_t raw = vld1q_u8(blk->qs);
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), bias8);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
            int16x8_t w0l = vmovl_s8(vget_low_s8(w0)),  w0h = vmovl_s8(vget_high_s8(w0));
            int16x8_t w1l = vmovl_s8(vget_low_s8(w1)),  w1h = vmovl_s8(vget_high_s8(w1));
            float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0l))),  vld1q_f32(xp + 0));
            float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0l))), vld1q_f32(xp + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0h))),  vld1q_f32(xp + 8));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0h))), vld1q_f32(xp + 12));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1l))),  vld1q_f32(xp + 16));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1l))), vld1q_f32(xp + 20));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1h))),  vld1q_f32(xp + 24));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1h))), vld1q_f32(xp + 28));
            bsum = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(SPARKY_USE_AVX2)
            __m128i raw = _mm_loadu_si128((const __m128i *)blk->qs);
            __m128i w0 = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
            __m128i w1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
            __m256 acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0)), _mm256_loadu_ps(xp + 0));
            __m256 acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0, 8))), _mm256_loadu_ps(xp + 8));
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1)), _mm256_loadu_ps(xp + 16), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8))), _mm256_loadu_ps(xp + 24), acc1);
            __m256 sum = _mm256_add_ps(acc0, acc1);
            __m128 lo = _mm256_castps256_ps128(sum);
            __m128 hi = _mm256_extractf128_ps(sum, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            bsum = _mm_cvtss_f32(s);
#elif defined(SPARKY_USE_WASM_SIMD)
            v128_t raw = wasm_v128_load(blk->qs);
            v128_t w0 = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), bias8);
            v128_t w1 = wasm_i8x16_sub(wasm_u8x16_shr(raw, 4), bias8);
            v128_t w0l = wasm_i16x8_extend_low_i8x16(w0),  w0h = wasm_i16x8_extend_high_i8x16(w0);
            v128_t w1l = wasm_i16x8_extend_low_i8x16(w1),  w1h = wasm_i16x8_extend_high_i8x16(w1);
            v128_t acc0 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w0l)),  wasm_v128_load(xp + 0));
            v128_t acc1 = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w0l)), wasm_v128_load(xp + 4));
            acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w0h)),  wasm_v128_load(xp + 8)));
            acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w0h)), wasm_v128_load(xp + 12)));
            acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w1l)),  wasm_v128_load(xp + 16)));
            acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w1l)), wasm_v128_load(xp + 20)));
            acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w1h)),  wasm_v128_load(xp + 24)));
            acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w1h)), wasm_v128_load(xp + 28)));
            v128_t sum4 = wasm_f32x4_add(acc0, acc1);
            float tmp[4];
            wasm_v128_store(tmp, sum4);
            bsum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#else
            for (uint32_t j = 0; j < 16u; ++j) {
                uint8_t byte = blk->qs[j];
                int q0 = (int)(byte & 0x0Fu) - 8;
                int q1 = (int)(byte >> 4) - 8;
                bsum += (float)q0 * xp[j] + (float)q1 * xp[j + 16u];
            }
#endif
        } else {
            for (uint32_t j = 0; j < 16u; ++j) {
                uint8_t byte = blk->qs[j];
                if (j < rem) bsum += (float)((int)(byte & 0x0Fu) - 8) * xp[j];
                if (j + 16u < rem) bsum += (float)((int)(byte >> 4) - 8) * xp[j + 16u];
            }
        }
        total += blk->scale * bsum;
    }
    return total;
}

#if defined(SPARKY_USE_WASM_SIMD)
static inline int32_t wasm_hsum_i32x4(v128_t v) {
    v128_t s = wasm_i32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    s = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));
    return wasm_i32x4_extract_lane(s, 0);
}

static inline int32_t wasm_dot_i16x8_x4(v128_t w0l, v128_t w0h, v128_t w1l, v128_t w1h, const int8_t *a) {
    v128_t a0 = wasm_v128_load(a);
    v128_t a1 = wasm_v128_load(a + 16);
    v128_t d0 = wasm_i32x4_dot_i16x8(w0l, wasm_i16x8_extend_low_i8x16(a0));
    v128_t d1 = wasm_i32x4_dot_i16x8(w0h, wasm_i16x8_extend_high_i8x16(a0));
    v128_t d2 = wasm_i32x4_dot_i16x8(w1l, wasm_i16x8_extend_low_i8x16(a1));
    v128_t d3 = wasm_i32x4_dot_i16x8(w1h, wasm_i16x8_extend_high_i8x16(a1));
    return wasm_hsum_i32x4(wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3)));
}
#elif defined(SPARKY_USE_NEON)
static inline int32_t neon_dot_i8x32(int8x16_t w0, int8x16_t w1, const int8_t *a) {
    int8x16_t a0 = vld1q_s8(a);
    int8x16_t a1 = vld1q_s8(a + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, a0);
    acc = vdotq_s32(acc, w1, a1);
    return vaddvq_s32(acc);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(a0));
    int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(a0));
    int16x8_t p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(a1));
    int16x8_t p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(a1));
    int32x4_t s = vpaddlq_s16(p0);
    s = vpadalq_s16(s, p1);
    s = vpadalq_s16(s, p2);
    s = vpadalq_s16(s, p3);
    return vaddvq_s32(s);
#endif
}
#elif defined(SPARKY_USE_AVX2)
static inline int32_t avx2_dot_i8x32(__m256i w, const int8_t *a) {
    __m256i av = _mm256_loadu_si256((const __m256i *)a);
    __m256i aw = _mm256_sign_epi8(w, w);
    __m256i sa = _mm256_sign_epi8(av, w);
    __m256i p16 = _mm256_maddubs_epi16(aw, sa);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i lo = _mm256_castsi256_si128(p32);
    __m128i hi = _mm256_extracti128_si256(p32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float avx2_hsum_f32(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#else
static inline int32_t scalar_dot_i8x32(const int8_t *w, const int8_t *a) {
    int32_t s = 0;
    for (int k = 0; k < 32; ++k) s += (int32_t)w[k] * (int32_t)a[k];
    return s;
}
#endif

void sparky_gemm_q8_act_tile(
    const sparky_mat_t *M,
    const sparky_q8_block_t *X_q8,
    uint32_t x_bpr,
    uint32_t T,
    float *Y,
    uint32_t y_stride
) {
    if (T == 0 || M->rows == 0) return;
    size_t bpr = blocks_for_cols(M->cols);
    const sparky_q8_block_t *x0 = X_q8;
    const sparky_q8_block_t *x1 = (T > 1u) ? (X_q8 + (size_t)x_bpr) : x0;
    const sparky_q8_block_t *x2 = (T > 2u) ? (X_q8 + (size_t)2u * x_bpr) : x0;
    const sparky_q8_block_t *x3 = (T > 3u) ? (X_q8 + (size_t)3u * x_bpr) : x0;

    if (M->quant_mode == SPARKY_QUANT_Q8_0) {
        for (uint32_t r = 0; r < M->rows; ++r) {
            const sparky_q8_block_t *wrow = M->q8 + (size_t)r * bpr;
            if (T == 4u) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (size_t b = 0; b < bpr; ++b) {
                    float ws = wrow[b].scale;
#if defined(SPARKY_USE_WASM_SIMD)
                    v128_t w0 = wasm_v128_load(wrow[b].qs);
                    v128_t w1 = wasm_v128_load(wrow[b].qs + 16);
                    v128_t w0l = wasm_i16x8_extend_low_i8x16(w0);
                    v128_t w0h = wasm_i16x8_extend_high_i8x16(w0);
                    v128_t w1l = wasm_i16x8_extend_low_i8x16(w1);
                    v128_t w1h = wasm_i16x8_extend_high_i8x16(w1);
                    s0 += (ws * x0[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x3[b].qs);
#elif defined(SPARKY_USE_NEON)
                    int8x16_t w0 = vld1q_s8(wrow[b].qs);
                    int8x16_t w1 = vld1q_s8(wrow[b].qs + 16);
                    s0 += (ws * x0[b].scale) * (float)neon_dot_i8x32(w0, w1, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)neon_dot_i8x32(w0, w1, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)neon_dot_i8x32(w0, w1, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)neon_dot_i8x32(w0, w1, x3[b].qs);
#elif defined(SPARKY_USE_AVX2)
                    __m256i wv = _mm256_loadu_si256((const __m256i *)wrow[b].qs);
                    s0 += (ws * x0[b].scale) * (float)avx2_dot_i8x32(wv, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)avx2_dot_i8x32(wv, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)avx2_dot_i8x32(wv, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)avx2_dot_i8x32(wv, x3[b].qs);
#else
                    s0 += (ws * x0[b].scale) * (float)scalar_dot_i8x32(wrow[b].qs, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)scalar_dot_i8x32(wrow[b].qs, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)scalar_dot_i8x32(wrow[b].qs, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)scalar_dot_i8x32(wrow[b].qs, x3[b].qs);
#endif
                }
                Y[r] = s0;
                Y[y_stride + r] = s1;
                Y[2u * y_stride + r] = s2;
                Y[3u * y_stride + r] = s3;
            } else {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (size_t b = 0; b < bpr; ++b) {
                    float ws = wrow[b].scale;
#if defined(SPARKY_USE_WASM_SIMD)
                    v128_t w0 = wasm_v128_load(wrow[b].qs);
                    v128_t w1 = wasm_v128_load(wrow[b].qs + 16);
                    v128_t w0l = wasm_i16x8_extend_low_i8x16(w0);
                    v128_t w0h = wasm_i16x8_extend_high_i8x16(w0);
                    v128_t w1l = wasm_i16x8_extend_low_i8x16(w1);
                    v128_t w1h = wasm_i16x8_extend_high_i8x16(w1);
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, xb->qs);
                    }
#elif defined(SPARKY_USE_NEON)
                    int8x16_t w0 = vld1q_s8(wrow[b].qs);
                    int8x16_t w1 = vld1q_s8(wrow[b].qs + 16);
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)neon_dot_i8x32(w0, w1, xb->qs);
                    }
#elif defined(SPARKY_USE_AVX2)
                    __m256i wv = _mm256_loadu_si256((const __m256i *)wrow[b].qs);
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)avx2_dot_i8x32(wv, xb->qs);
                    }
#else
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)scalar_dot_i8x32(wrow[b].qs, xb->qs);
                    }
#endif
                }
                for (uint32_t t = 0; t < T; ++t) Y[(size_t)t * y_stride + r] = acc[t];
            }
        }
    } else if (M->quant_mode == SPARKY_QUANT_Q4_0) {
#if defined(SPARKY_USE_WASM_SIMD)
        const v128_t mask0f = wasm_i8x16_splat(0x0F);
        const v128_t bias8  = wasm_i8x16_splat(8);
#elif defined(SPARKY_USE_NEON)
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        const int8x16_t  bias8  = vdupq_n_s8(8);
#elif defined(SPARKY_USE_AVX2)
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i bias8  = _mm_set1_epi8(8);
#endif
        for (uint32_t r = 0; r < M->rows; ++r) {
            const sparky_q4_block_t *wrow = M->q4 + (size_t)r * bpr;
            if (T == 4u) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (size_t b = 0; b < bpr; ++b) {
                    float ws = wrow[b].scale;
#if defined(SPARKY_USE_WASM_SIMD)
                    v128_t raw = wasm_v128_load(wrow[b].qs);
                    v128_t w0  = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), bias8);
                    v128_t w1  = wasm_i8x16_sub(wasm_u8x16_shr(raw, 4), bias8);
                    v128_t w0l = wasm_i16x8_extend_low_i8x16(w0);
                    v128_t w0h = wasm_i16x8_extend_high_i8x16(w0);
                    v128_t w1l = wasm_i16x8_extend_low_i8x16(w1);
                    v128_t w1h = wasm_i16x8_extend_high_i8x16(w1);
                    s0 += (ws * x0[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, x3[b].qs);
#elif defined(SPARKY_USE_NEON)
                    uint8x16_t raw = vld1q_u8(wrow[b].qs);
                    int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), bias8);
                    int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
                    s0 += (ws * x0[b].scale) * (float)neon_dot_i8x32(w0, w1, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)neon_dot_i8x32(w0, w1, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)neon_dot_i8x32(w0, w1, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)neon_dot_i8x32(w0, w1, x3[b].qs);
#elif defined(SPARKY_USE_AVX2)
                    __m128i raw = _mm_loadu_si128((const __m128i *)wrow[b].qs);
                    __m128i w0 = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
                    __m128i w1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
                    __m256i wv = _mm256_set_m128i(w1, w0);
                    s0 += (ws * x0[b].scale) * (float)avx2_dot_i8x32(wv, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)avx2_dot_i8x32(wv, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)avx2_dot_i8x32(wv, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)avx2_dot_i8x32(wv, x3[b].qs);
#else
                    int8_t wtmp[32];
                    for (int j = 0; j < 16; ++j) {
                        uint8_t by = wrow[b].qs[j];
                        wtmp[j]      = (int8_t)((int)(by & 0x0Fu) - 8);
                        wtmp[j + 16] = (int8_t)((int)(by >> 4) - 8);
                    }
                    s0 += (ws * x0[b].scale) * (float)scalar_dot_i8x32(wtmp, x0[b].qs);
                    s1 += (ws * x1[b].scale) * (float)scalar_dot_i8x32(wtmp, x1[b].qs);
                    s2 += (ws * x2[b].scale) * (float)scalar_dot_i8x32(wtmp, x2[b].qs);
                    s3 += (ws * x3[b].scale) * (float)scalar_dot_i8x32(wtmp, x3[b].qs);
#endif
                }
                Y[r] = s0;
                Y[y_stride + r] = s1;
                Y[2u * y_stride + r] = s2;
                Y[3u * y_stride + r] = s3;
            } else {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (size_t b = 0; b < bpr; ++b) {
                    float ws = wrow[b].scale;
#if defined(SPARKY_USE_WASM_SIMD)
                    v128_t raw = wasm_v128_load(wrow[b].qs);
                    v128_t w0  = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), bias8);
                    v128_t w1  = wasm_i8x16_sub(wasm_u8x16_shr(raw, 4), bias8);
                    v128_t w0l = wasm_i16x8_extend_low_i8x16(w0);
                    v128_t w0h = wasm_i16x8_extend_high_i8x16(w0);
                    v128_t w1l = wasm_i16x8_extend_low_i8x16(w1);
                    v128_t w1h = wasm_i16x8_extend_high_i8x16(w1);
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)wasm_dot_i16x8_x4(w0l, w0h, w1l, w1h, xb->qs);
                    }
#elif defined(SPARKY_USE_NEON)
                    uint8x16_t raw = vld1q_u8(wrow[b].qs);
                    int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), bias8);
                    int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)neon_dot_i8x32(w0, w1, xb->qs);
                    }
#elif defined(SPARKY_USE_AVX2)
                    __m128i raw = _mm_loadu_si128((const __m128i *)wrow[b].qs);
                    __m128i w0 = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
                    __m128i w1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
                    __m256i wv = _mm256_set_m128i(w1, w0);
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)avx2_dot_i8x32(wv, xb->qs);
                    }
#else
                    int8_t wtmp[32];
                    for (int j = 0; j < 16; ++j) {
                        uint8_t by = wrow[b].qs[j];
                        wtmp[j]      = (int8_t)((int)(by & 0x0Fu) - 8);
                        wtmp[j + 16] = (int8_t)((int)(by >> 4) - 8);
                    }
                    for (uint32_t t = 0; t < T; ++t) {
                        const sparky_q8_block_t *xb = X_q8 + (size_t)t * x_bpr + b;
                        acc[t] += (ws * xb->scale) * (float)scalar_dot_i8x32(wtmp, xb->qs);
                    }
#endif
                }
                for (uint32_t t = 0; t < T; ++t) Y[(size_t)t * y_stride + r] = acc[t];
            }
        }
    }
}

void sparky_gemm_f32_tile(
    const sparky_mat_t *M,
    const float *X,
    uint32_t x_stride,
    uint32_t T,
    float *Y,
    uint32_t y_stride
) {
    if (T == 0 || M->rows == 0) return;
    uint32_t cols = M->cols;
    for (uint32_t r = 0; r < M->rows; ++r) {
        const float *w = M->f32 + (size_t)r * cols;
        if (T == 4u) {
            const float *a0 = X;
            const float *a1 = X + x_stride;
            const float *a2 = X + 2u * x_stride;
            const float *a3 = X + 3u * x_stride;
#if defined(SPARKY_USE_NEON)
            float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
            float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
            uint32_t i = 0;
            for (; i + 4u <= cols; i += 4u) {
                float32x4_t wv = vld1q_f32(w + i);
                c0 = vfmaq_f32(c0, wv, vld1q_f32(a0 + i));
                c1 = vfmaq_f32(c1, wv, vld1q_f32(a1 + i));
                c2 = vfmaq_f32(c2, wv, vld1q_f32(a2 + i));
                c3 = vfmaq_f32(c3, wv, vld1q_f32(a3 + i));
            }
            float s0 = vaddvq_f32(c0), s1 = vaddvq_f32(c1), s2 = vaddvq_f32(c2), s3 = vaddvq_f32(c3);
            for (; i < cols; ++i) { float wi = w[i]; s0 += wi * a0[i]; s1 += wi * a1[i]; s2 += wi * a2[i]; s3 += wi * a3[i]; }
#elif defined(SPARKY_USE_AVX2)
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            uint32_t i = 0;
            for (; i + 8u <= cols; i += 8u) {
                __m256 wv = _mm256_loadu_ps(w + i);
                c0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a0 + i), c0);
                c1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a1 + i), c1);
                c2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a2 + i), c2);
                c3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a3 + i), c3);
            }
            float s0 = avx2_hsum_f32(c0), s1 = avx2_hsum_f32(c1);
            float s2 = avx2_hsum_f32(c2), s3 = avx2_hsum_f32(c3);
            for (; i < cols; ++i) { float wi = w[i]; s0 += wi * a0[i]; s1 += wi * a1[i]; s2 += wi * a2[i]; s3 += wi * a3[i]; }
#elif defined(SPARKY_USE_WASM_SIMD)
            v128_t c0 = wasm_f32x4_splat(0.0f), c1 = wasm_f32x4_splat(0.0f);
            v128_t c2 = wasm_f32x4_splat(0.0f), c3 = wasm_f32x4_splat(0.0f);
            uint32_t i = 0;
            for (; i + 4u <= cols; i += 4u) {
                v128_t wv = wasm_v128_load(w + i);
                c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(wv, wasm_v128_load(a0 + i)));
                c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(wv, wasm_v128_load(a1 + i)));
                c2 = wasm_f32x4_add(c2, wasm_f32x4_mul(wv, wasm_v128_load(a2 + i)));
                c3 = wasm_f32x4_add(c3, wasm_f32x4_mul(wv, wasm_v128_load(a3 + i)));
            }
            float t0[4], t1[4], t2[4], t3[4];
            wasm_v128_store(t0, c0); wasm_v128_store(t1, c1); wasm_v128_store(t2, c2); wasm_v128_store(t3, c3);
            float s0 = (t0[0]+t0[1])+(t0[2]+t0[3]), s1 = (t1[0]+t1[1])+(t1[2]+t1[3]);
            float s2 = (t2[0]+t2[1])+(t2[2]+t2[3]), s3 = (t3[0]+t3[1])+(t3[2]+t3[3]);
            for (; i < cols; ++i) { float wi = w[i]; s0 += wi * a0[i]; s1 += wi * a1[i]; s2 += wi * a2[i]; s3 += wi * a3[i]; }
#else
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t i = 0; i < cols; ++i) {
                float wi = w[i];
                s0 += wi * a0[i]; s1 += wi * a1[i]; s2 += wi * a2[i]; s3 += wi * a3[i];
            }
#endif
            Y[r] = s0; Y[y_stride + r] = s1; Y[2u * y_stride + r] = s2; Y[3u * y_stride + r] = s3;
        } else {
            for (uint32_t t = 0; t < T; ++t) {
                Y[(size_t)t * y_stride + r] = sparky_dot_f32(w, X + (size_t)t * x_stride, cols);
            }
        }
    }
}

void sparky_matvec(const sparky_mat_t *M, const float *x, float *y) {
    if (M->quant_mode == SPARKY_QUANT_Q8_0) {
        size_t bpr = blocks_for_cols(M->cols);
        for (uint32_t r = 0; r < M->rows; ++r) {
            y[r] = dot_q8_f32(M->q8 + (size_t)r * bpr, x, M->cols);
        }
    } else if (M->quant_mode == SPARKY_QUANT_Q4_0) {
        size_t bpr = blocks_for_cols(M->cols);
        for (uint32_t r = 0; r < M->rows; ++r) {
            y[r] = dot_q4_f32(M->q4 + (size_t)r * bpr, x, M->cols);
        }
    } else {
        for (uint32_t r = 0; r < M->rows; ++r) {
            y[r] = sparky_dot_f32(M->f32 + (size_t)r * M->cols, x, M->cols);
        }
    }
}

void sparky_rmsnorm(const float *x, const float *w, float *out, uint32_t d, float eps) {
    float ss = sparky_dot_f32(x, x, d);
    float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (uint32_t i = 0; i < d; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

void sparky_rmsnorm_unit(const float *x, float *out, uint32_t d, float eps) {
    float ss = sparky_dot_f32(x, x, d);
    float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (uint32_t i = 0; i < d; ++i) {
        out[i] = x[i] * inv;
    }
}

void sparky_layernorm(const float *x, const float *w, const float *b, float *out, uint32_t d, float eps) {
    float mean = 0.0f;
    for (uint32_t i = 0; i < d; ++i) mean += x[i];
    mean /= (float)d;
    float var = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        float diff = x[i] - mean;
        var += diff * diff;
    }
    float inv = 1.0f / sqrtf(var / (float)d + eps);
    for (uint32_t i = 0; i < d; ++i) {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

void sparky_softmax(const float *logits, float *probs, uint32_t n) {
    if (n == 0) return;
    float mx = -1e30f;
    bool any_finite = false;
    for (uint32_t i = 0; i < n; ++i) {
        if (isfinite(logits[i])) {
            if (!any_finite || logits[i] > mx) mx = logits[i];
            any_finite = true;
        }
    }
    if (!any_finite) {
        float u = 1.0f / (float)n;
        for (uint32_t i = 0; i < n; ++i) probs[i] = u;
        return;
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float v = isfinite(logits[i]) ? expf(logits[i] - mx) : 0.0f;
        probs[i] = v;
        sum += v;
    }
    float inv = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : (1.0f / (float)n);
    for (uint32_t i = 0; i < n; ++i) probs[i] *= inv;
}

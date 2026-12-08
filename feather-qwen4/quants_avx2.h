#ifndef QUANTS_AVX2_H
#define QUANTS_AVX2_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gguf_mmap.h"

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) { out = s; }
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline size_t ggml_row_bytes(int type, int64_t ncols) {
    switch (type) {
        case GGML_T_F32:  return (size_t)ncols * 4;
        case GGML_T_F16:  return (size_t)ncols * 2;
        case GGML_T_BF16: return (size_t)ncols * 2;
        case GGML_T_Q4_0: return (size_t)(ncols / 32) * 18;
        case GGML_T_Q5_0: return (size_t)(ncols / 32) * 22;
        case GGML_T_Q8_0: return (size_t)(ncols / 32) * 34;
        case GGML_T_Q4_K: return (size_t)(ncols / 256) * 144;
        case GGML_T_Q6_K: return (size_t)(ncols / 256) * 210;
        default: return 0;
    }
}

#pragma pack(push, 1)
typedef struct { uint16_t d; uint8_t qs[16]; } blk_q4_0;
typedef struct { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; } blk_q5_0;
typedef struct { uint16_t d; int8_t qs[32]; } blk_q8_0;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; } blk_q4_K;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; } blk_q6_K;
#pragma pack(pop)

static inline float hsum_avx2(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

static void dequant_row(const void *src, int type, int64_t n, float *dst) {
    switch (type) {
        case GGML_T_F32:
            memcpy(dst, src, (size_t)n * sizeof(float));
            break;
        case GGML_T_F16: {
            const uint16_t *p = (const uint16_t *)src;
            for (int64_t i = 0; i < n; i++) dst[i] = fp16_to_f32(p[i]);
            break;
        }
        case GGML_T_BF16: {
            const uint16_t *p = (const uint16_t *)src;
            for (int64_t i = 0; i < n; i++) dst[i] = bf16_to_f32(p[i]);
            break;
        }
        case GGML_T_Q4_0: {
            const blk_q4_0 *b = (const blk_q4_0 *)src;
            int64_t nb = n / 32;
            for (int64_t i = 0; i < nb; i++) {
                float d = fp16_to_f32(b[i].d);
                for (int j = 0; j < 16; j++) {
                    int x0 = (b[i].qs[j] & 0x0F) - 8;
                    int x1 = (b[i].qs[j] >> 4) - 8;
                    dst[i * 32 + j]      = (float)x0 * d;
                    dst[i * 32 + j + 16] = (float)x1 * d;
                }
            }
            break;
        }
        case GGML_T_Q5_0: {
            const blk_q5_0 *b = (const blk_q5_0 *)src;
            int64_t nb = n / 32;
            for (int64_t i = 0; i < nb; i++) {
                float d = fp16_to_f32(b[i].d);
                uint32_t qh;
                memcpy(&qh, b[i].qh, 4);
                for (int j = 0; j < 16; j++) {
                    uint8_t xh0 = ((qh >> j) & 1u) << 4;
                    uint8_t xh1 = ((qh >> (j + 12)) & 0x10u);
                    int32_t x0 = (int32_t)((b[i].qs[j] & 0x0F) | xh0) - 16;
                    int32_t x1 = (int32_t)((b[i].qs[j] >> 4) | xh1) - 16;
                    dst[i * 32 + j]      = (float)x0 * d;
                    dst[i * 32 + j + 16] = (float)x1 * d;
                }
            }
            break;
        }
        case GGML_T_Q8_0: {
            const blk_q8_0 *b = (const blk_q8_0 *)src;
            int64_t nb = n / 32;
            for (int64_t i = 0; i < nb; i++) {
                float d = fp16_to_f32(b[i].d);
                for (int j = 0; j < 32; j++) dst[i * 32 + j] = (float)b[i].qs[j] * d;
            }
            break;
        }
        default:
            memset(dst, 0, (size_t)n * sizeof(float));
            break;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static float vec_dot_f32_avx2(const float *w, const float *x, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),     _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum_avx2(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static float vec_dot_bf16_avx2(const uint16_t *w, const float *x, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i b0 = _mm_loadu_si128((const __m128i *)(w + i));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(w + i + 8));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    float sum = hsum_avx2(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) sum += bf16_to_f32(w[i]) * x[i];
    return sum;
}

static float vec_dot_q8_0_avx2(const void *w_ptr, const float *x, int64_t n) {
    const blk_q8_0 *b = (const blk_q8_0 *)w_ptr;
    int64_t nb = n / 32;
    __m256 total = _mm256_setzero_ps();
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_f32(b[i].d);
        __m256 vd = _mm256_set1_ps(d);
        __m256 bacc = _mm256_setzero_ps();
        const int8_t *q = b[i].qs;
        const float *xp = x + i * 32;
        for (int k = 0; k < 32; k += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(q + k));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            bacc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xp + k), bacc);
        }
        total = _mm256_fmadd_ps(vd, bacc, total);
    }
    return hsum_avx2(total);
}

static float vec_dot_q4_K_avx2(const void *w_ptr, const float *x, int64_t n) {
    const blk_q4_K *b = (const blk_q4_K *)w_ptr;
    int64_t nb = n / 256;
    __m256 total = _mm256_setzero_ps();
    const __m256i mask_lo = _mm256_set1_epi32(0x0F);

    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(b[i].d);
        const float min_val = fp16_to_f32(b[i].dmin);
        const uint8_t *q = b[i].qs;
        const float *xp = x + i * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, b[i].scales, &sc0, &m0);
            get_scale_min_k4(is + 1, b[i].scales, &sc1, &m1);
            float d1 = d * sc0, dm1 = min_val * m0;
            float d2 = d * sc1, dm2 = min_val * m1;

            __m256 vd1 = _mm256_set1_ps(d1), vdm1 = _mm256_set1_ps(dm1);
            __m256 vd2 = _mm256_set1_ps(d2), vdm2 = _mm256_set1_ps(dm2);

            for (int l = 0; l < 32; l += 8) {
                __m128i qb = _mm_loadl_epi64((const __m128i *)(q + l));
                __m256i qi = _mm256_cvtepu8_epi32(qb);
                __m256 qlo = _mm256_cvtepi32_ps(_mm256_and_si256(qi, mask_lo));
                __m256 qhi = _mm256_cvtepi32_ps(_mm256_srli_epi32(qi, 4));
                __m256 wlo = _mm256_fmsub_ps(vd1, qlo, vdm1);
                __m256 whi = _mm256_fmsub_ps(vd2, qhi, vdm2);
                total = _mm256_fmadd_ps(wlo, _mm256_loadu_ps(xp + j + l), total);
                total = _mm256_fmadd_ps(whi, _mm256_loadu_ps(xp + j + l + 32), total);
            }
            q += 32;
            is += 2;
        }
    }
    return hsum_avx2(total);
}

static float vec_dot_q6_K_avx2(const void *w_ptr, const float *x, int64_t n) {
    const blk_q6_K *b = (const blk_q6_K *)w_ptr;
    int64_t nb = n / 256;
    __m256 total = _mm256_setzero_ps();
    const __m256i mask_lo4 = _mm256_set1_epi32(0x0F);
    const __m256i mask_2   = _mm256_set1_epi32(0x03);
    const __m256i c32      = _mm256_set1_epi32(32);

    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(b[i].d);
        const uint8_t *ql = b[i].ql;
        const uint8_t *qh = b[i].qh;
        const int8_t  *sc = b[i].scales;
        const float   *xp = x + i * 256;

        for (int n_half = 0; n_half < 256; n_half += 128) {
            for (int l = 0; l < 32; l += 8) {
                int is = l / 16;
                __m256 vd0 = _mm256_set1_ps(d * sc[is + 0]);
                __m256 vd1 = _mm256_set1_ps(d * sc[is + 2]);
                __m256 vd2 = _mm256_set1_ps(d * sc[is + 4]);
                __m256 vd3 = _mm256_set1_ps(d * sc[is + 6]);

                __m256i ql0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l)));
                __m256i ql1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l + 32)));
                __m256i qhi = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qh + l)));

                __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql0, mask_lo4), _mm256_slli_epi32(_mm256_and_si256(qhi, mask_2), 4)), c32);
                __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql1, mask_lo4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qhi, 2), mask_2), 4)), c32);
                __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql0, 4),         _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qhi, 4), mask_2), 4)), c32);
                __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql1, 4),         _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qhi, 6), mask_2), 4)), c32);

                const float *xp0 = xp + n_half + l;
                total = _mm256_fmadd_ps(_mm256_mul_ps(vd0, _mm256_cvtepi32_ps(q1)), _mm256_loadu_ps(xp0 + 0),  total);
                total = _mm256_fmadd_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(q2)), _mm256_loadu_ps(xp0 + 32), total);
                total = _mm256_fmadd_ps(_mm256_mul_ps(vd2, _mm256_cvtepi32_ps(q3)), _mm256_loadu_ps(xp0 + 64), total);
                total = _mm256_fmadd_ps(_mm256_mul_ps(vd3, _mm256_cvtepi32_ps(q4)), _mm256_loadu_ps(xp0 + 96), total);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return hsum_avx2(total);
}

static float vec_dot_q4_0_avx2(const void *w_ptr, const float *x, int64_t n) {
    const blk_q4_0 *b = (const blk_q4_0 *)w_ptr;
    int64_t nb = n / 32;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_f32(b[i].d);
        float bsum = 0.0f;
        const float *xp = x + i * 32;
        for (int j = 0; j < 16; j++) {
            int x0 = (b[i].qs[j] & 0x0F) - 8;
            int x1 = (b[i].qs[j] >> 4) - 8;
            bsum += (float)x0 * xp[j] + (float)x1 * xp[j + 16];
        }
        sum += d * bsum;
    }
    return sum;
}

static inline float vec_dot_row(const void *w_row, int type, const float *x, int64_t k) {
    switch (type) {
        case GGML_T_F32:  return vec_dot_f32_avx2((const float *)w_row, x, k);
        case GGML_T_BF16: return vec_dot_bf16_avx2((const uint16_t *)w_row, x, k);
        case GGML_T_Q8_0: return vec_dot_q8_0_avx2(w_row, x, k);
        case GGML_T_Q4_K: return vec_dot_q4_K_avx2(w_row, x, k);
        case GGML_T_Q6_K: return vec_dot_q6_K_avx2(w_row, x, k);
        case GGML_T_Q4_0: return vec_dot_q4_0_avx2(w_row, x, k);
        default: {
            float sum = 0.0f;
            const uint16_t *p = (const uint16_t *)w_row;
            for (int64_t i = 0; i < k; i++) sum += fp16_to_f32(p[i]) * x[i];
            return sum;
        }
    }
}

static void matmul_q(float *out, const float *x, const void *w_data, int w_type,
                     int S, int K, int N) {
    size_t rbytes = ggml_row_bytes(w_type, K);
    const uint8_t *wp = (const uint8_t *)w_data;
    if (S == 1) {
        int n;
        #pragma omp parallel for schedule(static) if(N >= 64)
        for (n = 0; n < N; n++) {
            out[n] = vec_dot_row(wp + (size_t)n * rbytes, w_type, x, K);
        }
    } else {
        /* Read each weight row once from RAM/NVMe and reuse across all S tokens */
        int n;
        #pragma omp parallel for schedule(static) if(N >= 64)
        for (n = 0; n < N; n++) {
            const void *w_row = wp + (size_t)n * rbytes;
            for (int s = 0; s < S; s++) {
                out[(int64_t)s * N + n] = vec_dot_row(w_row, w_type, x + (int64_t)s * K, K);
            }
        }
    }
}

#endif /* QUANTS_AVX2_H */

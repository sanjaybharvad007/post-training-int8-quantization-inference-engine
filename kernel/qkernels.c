// 3x3 convolution kernels (stride 1, zero padding 1) in 32-bit float and in
// 8-bit integers, each in two versions: plain C, and AVX2 intrinsics.
//
// Layout: activations are [n][h][w][c]; weights are [oc][3][3][ic], so the
// weights of one output channel are one contiguous vector of 9*ic numbers.
// For every output pixel the 3x3xic input patch is copied into a contiguous
// buffer, and each output channel is then one dot product of length 9*ic.
// Float and integer kernels share this structure so that timing them
// against each other compares the arithmetic and nothing else.
#define _POSIX_C_SOURCE 200112L
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define HAVE_AVX2 1
#else
#define HAVE_AVX2 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#include <immintrin.h>
#define HAVE_VNNI 1
#else
#define HAVE_VNNI 0
#endif

// Scratch buffers start on a 64-byte boundary so that a full-width vector
// load never straddles two cache lines.
static void *scratch(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0) return NULL;
    return p;
}

int qk_have_avx2(void) { return HAVE_AVX2; }
int qk_have_vnni(void) { return HAVE_VNNI; }

// ---- dot products ---------------------------------------------------------

static float dot_f32_plain(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static int32_t dot_q_plain(const uint8_t *a, const int8_t *b, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}

#if HAVE_AVX2
static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

// Four independent accumulators: a single one would be limited by the
// latency of the fused multiply-add, not by how many the CPU can start.
static float dot_f32_avx2(const float *a, const float *b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float s = hsum_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(lo);
}

// Widen both operands to 16 bits, then multiply-and-add adjacent pairs into
// 32 bits. Sixteen products per instruction, and exact: a pair is at most
// 2 * 255 * 128, far inside 32 bits. (The 8-bit instruction that does this
// in one step, maddubs, saturates at 16 bits and would be wrong here.)
static int32_t dot_q_avx2(const uint8_t *a, const int8_t *b, int n) {
    __m256i s0 = _mm256_setzero_si256(), s1 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i)));
        __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(a + i + 16)));
        __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i + 16)));
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0, b0));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(a1, b1));
    }
    for (; i + 16 <= n; i += 16) {
        __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i)));
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0, b0));
    }
    int32_t s = hsum_epi32(_mm256_add_epi32(s0, s1));
    for (; i < n; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
#else
#define dot_f32_avx2 dot_f32_plain
#define dot_q_avx2 dot_q_plain
#endif

#if HAVE_VNNI
// 512-bit float: sixteen products per instruction, four accumulators.
static float dot_f32_avx512(const float *a, const float *b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 64 <= n; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    for (; i + 16 <= n; i += 16)
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    if (i < n) {  // the last 1..15 numbers, in one masked instruction
        __mmask16 k = (__mmask16)((1u << (n - i)) - 1);
        s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, a + i), _mm512_maskz_loadu_ps(k, b + i), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

// VNNI: one instruction multiplies 64 unsigned bytes by 64 signed bytes and
// adds each group of four products into a 32-bit lane, without saturating.
static int32_t dot_q_vnni(const uint8_t *a, const int8_t *b, int n) {
    __m512i s0 = _mm512_setzero_si512(), s1 = s0;
    int i = 0;
    for (; i + 128 <= n; i += 128) {
        s0 = _mm512_dpbusd_epi32(s0, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
        s1 = _mm512_dpbusd_epi32(s1, _mm512_loadu_si512(a + i + 64), _mm512_loadu_si512(b + i + 64));
    }
    for (; i + 64 <= n; i += 64)
        s0 = _mm512_dpbusd_epi32(s0, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
    if (i < n) {  // the last 1..63 bytes, in one masked instruction
        __mmask64 k = (((uint64_t)1) << (n - i)) - 1;
        s1 = _mm512_dpbusd_epi32(s1, _mm512_maskz_loadu_epi8(k, a + i), _mm512_maskz_loadu_epi8(k, b + i));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(s0, s1));
}
#else
#define dot_f32_avx512 dot_f32_avx2
#define dot_q_vnni dot_q_avx2
#endif

// ---- convolutions ---------------------------------------------------------

// mode 0: plain C dot product (the compiler is free to vectorize it).
// mode 1: AVX2 intrinsics. mode 2: AVX-512, with VNNI for integers.
// A mode the build does not support falls back to the one below it.
void conv3x3_f32(const float *x, int n, int h, int w, int ic, const float *wt,
                 const float *bias, int oc, int relu, float *y, int mode) {
    int plen = 9 * ic;
    float *patch = (float *)scratch(sizeof(float) * plen);
    for (int b = 0; b < n; b++)
        for (int i = 0; i < h; i++)
            for (int j = 0; j < w; j++) {
                for (int di = -1; di <= 1; di++)
                    for (int dj = -1; dj <= 1; dj++) {
                        float *dst = patch + ((di + 1) * 3 + (dj + 1)) * ic;
                        int ii = i + di, jj = j + dj;
                        if (ii < 0 || ii >= h || jj < 0 || jj >= w)
                            memset(dst, 0, sizeof(float) * ic);
                        else
                            memcpy(dst, x + (((size_t)b * h + ii) * w + jj) * ic, sizeof(float) * ic);
                    }
                float *out = y + (((size_t)b * h + i) * w + j) * oc;
                for (int o = 0; o < oc; o++) {
                    const float *wv = wt + (size_t)o * plen;
                    float s = mode == 2 ? dot_f32_avx512(patch, wv, plen)
                            : mode == 1 ? dot_f32_avx2(patch, wv, plen) : dot_f32_plain(patch, wv, plen);
                    s += bias[o];
                    out[o] = (relu && s < 0.0f) ? 0.0f : s;
                }
            }
    free(patch);
}

// Integer convolution. acc = sum(x*w) + bias in 32 bits, then
// y = clamp((acc * mult + 2^(shift-1)) >> shift, 0, qmax) in 64 bits.
// The clamp at zero is the ReLU.
void conv3x3_q(const uint8_t *x, int n, int h, int w, int ic, const int8_t *wt,
               const int32_t *bias, const int32_t *mult, const int32_t *shift,
               int oc, int qmax, uint8_t *y, int mode) {
    int plen = 9 * ic;
    uint8_t *patch = (uint8_t *)scratch(plen);
    int32_t *acc = (int32_t *)scratch(sizeof(int32_t) * oc);
    for (int b = 0; b < n; b++)
        for (int i = 0; i < h; i++)
            for (int j = 0; j < w; j++) {
                for (int di = -1; di <= 1; di++)
                    for (int dj = -1; dj <= 1; dj++) {
                        uint8_t *dst = patch + ((di + 1) * 3 + (dj + 1)) * ic;
                        int ii = i + di, jj = j + dj;
                        if (ii < 0 || ii >= h || jj < 0 || jj >= w)
                            memset(dst, 0, ic);
                        else
                            memcpy(dst, x + (((size_t)b * h + ii) * w + jj) * ic, ic);
                    }
                uint8_t *out = y + (((size_t)b * h + i) * w + j) * oc;
                for (int o = 0; o < oc; o++) {
                    const int8_t *wv = wt + (size_t)o * plen;
                    acc[o] = mode == 2 ? dot_q_vnni(patch, wv, plen)
                           : mode == 1 ? dot_q_avx2(patch, wv, plen) : dot_q_plain(patch, wv, plen);
                }
                // Rescale all channels in a second loop the compiler can vectorize.
                for (int o = 0; o < oc; o++) {
                    int64_t v = ((int64_t)(acc[o] + bias[o]) * mult[o] + ((int64_t)1 << (shift[o] - 1))) >> shift[o];
                    out[o] = (uint8_t)(v < 0 ? 0 : (v > qmax ? qmax : v));
                }
            }
    free(acc);
    free(patch);
}

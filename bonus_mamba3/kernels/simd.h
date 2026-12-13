// Minimal SIMD layer: one kernel source, instantiated for the scalar type and the native vector type.
// Native = AVX-512F (16 lanes) > AVX2+FMA (8) > NEON (4) > scalar (1), chosen at compile time.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

typedef uint16_t bf16_t;

static inline float bf16_to_f32(bf16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline bf16_t f32_to_bf16(float f) {  // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (bf16_t) (u >> 16);
}

struct ScalarV {
    static constexpr int W = 1;
    static constexpr const char * name = "scalar";
    float v;
    static ScalarV load(const float * p) { return {*p}; }
    static ScalarV load_bf16(const bf16_t * p) { return {bf16_to_f32(*p)}; }
    static ScalarV set1(float x) { return {x}; }
    static ScalarV zero() { return {0.0f}; }
    void store(float * p) const { *p = v; }
    friend ScalarV operator+(ScalarV a, ScalarV b) { return {a.v + b.v}; }
    friend ScalarV operator*(ScalarV a, ScalarV b) { return {a.v * b.v}; }
    static ScalarV fma(ScalarV a, ScalarV b, ScalarV c) { return {a.v * b.v + c.v}; }  // a*b + c
    float hsum() const { return v; }
    static ScalarV exp(ScalarV a) { return {std::exp(a.v)}; }
    static ScalarV div(ScalarV a, ScalarV b) { return {a.v / b.v}; }
};

// Vector exp(x), Cephes-style: x = n*ln2 + r with |r| <= ln2/2, degree-5 polynomial in r, times 2^n.
// About 1-2 ulp in [-87, 88]; used only for the SiLU gate (test_step checks the whole step against float64).
static constexpr float EXP_HI = 88.3762626647949f, EXP_LO = -87.3365447505531f, LOG2E = 1.44269504088896341f;
static constexpr float EXP_C1 = 0.693359375f, EXP_C2 = -2.12194440e-4f;
static constexpr float EXP_P0 = 1.9875691500E-4f, EXP_P1 = 1.3981999507E-3f, EXP_P2 = 8.3334519073E-3f,
                       EXP_P3 = 4.1665795894E-2f, EXP_P4 = 1.6666665459E-1f, EXP_P5 = 5.0000001201E-1f;

#if defined(__AVX512F__)
struct NativeV {
    static constexpr int W = 16;
    static constexpr const char * name = "avx512";
    __m512 v;
    static NativeV load(const float * p) { return {_mm512_loadu_ps(p)}; }
    static NativeV load_bf16(const bf16_t * p) {
        __m512i x = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) p));
        return {_mm512_castsi512_ps(_mm512_slli_epi32(x, 16))};
    }
    static NativeV set1(float x) { return {_mm512_set1_ps(x)}; }
    static NativeV zero() { return {_mm512_setzero_ps()}; }
    void store(float * p) const { _mm512_storeu_ps(p, v); }
    friend NativeV operator+(NativeV a, NativeV b) { return {_mm512_add_ps(a.v, b.v)}; }
    friend NativeV operator*(NativeV a, NativeV b) { return {_mm512_mul_ps(a.v, b.v)}; }
    static NativeV fma(NativeV a, NativeV b, NativeV c) { return {_mm512_fmadd_ps(a.v, b.v, c.v)}; }
    float hsum() const { return _mm512_reduce_add_ps(v); }
    static NativeV div(NativeV a, NativeV b) { return {_mm512_div_ps(a.v, b.v)}; }
    static NativeV exp(NativeV a) {
        __m512 x = _mm512_max_ps(_mm512_min_ps(a.v, _mm512_set1_ps(EXP_HI)), _mm512_set1_ps(EXP_LO));
        __m512 fx = _mm512_roundscale_ps(_mm512_fmadd_ps(x, _mm512_set1_ps(LOG2E), _mm512_set1_ps(0.5f)),
                                         _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(EXP_C1), x);
        x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(EXP_C2), x);
        __m512 y = _mm512_set1_ps(EXP_P0);
        y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(EXP_P1));
        y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(EXP_P2));
        y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(EXP_P3));
        y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(EXP_P4));
        y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(EXP_P5));
        y = _mm512_fmadd_ps(y, _mm512_mul_ps(x, x), _mm512_add_ps(x, _mm512_set1_ps(1.0f)));
        __m512i n = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvttps_epi32(fx), _mm512_set1_epi32(127)), 23);
        return {_mm512_mul_ps(y, _mm512_castsi512_ps(n))};
    }
};
#elif defined(__AVX2__) && defined(__FMA__)
struct NativeV {
    static constexpr int W = 8;
    static constexpr const char * name = "avx2";
    __m256 v;
    static NativeV load(const float * p) { return {_mm256_loadu_ps(p)}; }
    static NativeV load_bf16(const bf16_t * p) {
        __m256i x = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) p));
        return {_mm256_castsi256_ps(_mm256_slli_epi32(x, 16))};
    }
    static NativeV set1(float x) { return {_mm256_set1_ps(x)}; }
    static NativeV zero() { return {_mm256_setzero_ps()}; }
    void store(float * p) const { _mm256_storeu_ps(p, v); }
    friend NativeV operator+(NativeV a, NativeV b) { return {_mm256_add_ps(a.v, b.v)}; }
    friend NativeV operator*(NativeV a, NativeV b) { return {_mm256_mul_ps(a.v, b.v)}; }
    static NativeV fma(NativeV a, NativeV b, NativeV c) { return {_mm256_fmadd_ps(a.v, b.v, c.v)}; }
    float hsum() const {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        lo = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(lo);
        __m128 s = _mm_add_ps(lo, sh);
        sh = _mm_movehl_ps(sh, s);
        s = _mm_add_ss(s, sh);
        return _mm_cvtss_f32(s);
    }
    static NativeV div(NativeV a, NativeV b) { return {_mm256_div_ps(a.v, b.v)}; }
    static NativeV exp(NativeV a) {
        __m256 x = _mm256_max_ps(_mm256_min_ps(a.v, _mm256_set1_ps(EXP_HI)), _mm256_set1_ps(EXP_LO));
        __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(LOG2E), _mm256_set1_ps(0.5f)));
        x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(EXP_C1), x);
        x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(EXP_C2), x);
        __m256 y = _mm256_set1_ps(EXP_P0);
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(EXP_P1));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(EXP_P2));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(EXP_P3));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(EXP_P4));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(EXP_P5));
        y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
        __m256i n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
        return {_mm256_mul_ps(y, _mm256_castsi256_ps(n))};
    }
};
#elif defined(__ARM_NEON)
struct NativeV {
    static constexpr int W = 4;
    static constexpr const char * name = "neon";
    float32x4_t v;
    static NativeV load(const float * p) { return {vld1q_f32(p)}; }
    static NativeV load_bf16(const bf16_t * p) {
        return {vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16))};
    }
    static NativeV set1(float x) { return {vdupq_n_f32(x)}; }
    static NativeV zero() { return {vdupq_n_f32(0.0f)}; }
    void store(float * p) const { vst1q_f32(p, v); }
    friend NativeV operator+(NativeV a, NativeV b) { return {vaddq_f32(a.v, b.v)}; }
    friend NativeV operator*(NativeV a, NativeV b) { return {vmulq_f32(a.v, b.v)}; }
    static NativeV fma(NativeV a, NativeV b, NativeV c) { return {vfmaq_f32(c.v, a.v, b.v)}; }
    float hsum() const { return vaddvq_f32(v); }
    static NativeV div(NativeV a, NativeV b) { return {vdivq_f32(a.v, b.v)}; }
    static NativeV exp(NativeV a) {   // lane by lane (NEON is not the target here)
        float t[4];
        vst1q_f32(t, a.v);
        for (float & q : t) q = std::exp(q);
        return {vld1q_f32(t)};
    }
};
#else
typedef ScalarV NativeV;   // no SIMD ISA detected at compile time
#endif

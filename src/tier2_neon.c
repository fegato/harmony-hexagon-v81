/* SPDX-License-Identifier: Apache-2.0 */
/*
 * tier2_neon.c - In-place Oryon CPU 6T ARM64 NEON Tier-2 MoE engine
 *                (Plan v2 Path 3, verified by hw-gate #62 / locked by #64).
 *
 * Eliminates Tier-2->Tier-1 3x DRAM copy amplification when serving the ~3.6-5.0 GiB
 * warm host-RAM expert pool (4KB posix_memalign, outside SM8850's 3.50 GiB DSP VA):
 *   - Reads Tier-2 expert ONCE directly from warm host RAM (1x DRAM traffic)
 *   - Writes only 8 KiB/token weighted FP32 partial sum to cpu_y_out (vs 1.6 MiB!)
 *   - Pins <= 6 persistent worker threads to Oryon cores [2..7] (2P+4p) via
 *     sched_setaffinity — NEVER 8T spin (hw-gate #62: 31.8 vs 67.37 GB/s solo /
 *     56.83 GB/s ABBA sustained at 6T, 72.98 GB/s w/ CENG_bus MAX!)
 *   - Adaptive dispatch matching #62 silicon optimum:
 *       * N <= 6 experts (K=1 decode): row-parallel across all 6 workers
 *       * N >  6 experts (K=8 DFlash2 / prefill): atomic work-steal whole experts
 *   - ZERO scalar fallback on ALL 5 native Harmony Q4_LAYOUT_HVX_TILE32 formats
 *     (Q8_G64, W6_G64, W4_G64, W3_G64, W2_G64): pure in-register NEON bit-unpack
 *     -> vdotq_s32 mid-riser identity 2*dot(q,xq) - c*sum(xq) (ZERO stack spills,
 *     ZERO inner-loop bias subtract, exact non-FTZ FP16 scales + scale_exp_bias,
 *     NEON FWHT-32/64/128, prfm pldl1strm prefetch).
 *   - ZERO scalar fallback & ZERO activation quantization loss (cos=1.000000000!)
 *     on ALL 10 legacy GGML_RAW / HVX_PLANAR qtypes covering 100% of qwen4_iq3xxs.q4rm
 *     (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, Q4_K, Q6_K, Q8_0, IQ4_NL):
 *     direct in-register NEON sign/nibble/LUT unpack + FP32 FMA (no 8 KiB row_tmp
 *     write/reload bounce!), sharing unpacked weights across all M batch tokens.
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "q4_prewake.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__ANDROID__)
#include <dlfcn.h>
#include <sys/syscall.h>
typedef struct APerformanceHintManager APerformanceHintManager;
typedef struct APerformanceHintSession APerformanceHintSession;
typedef APerformanceHintManager *(*q4_adpf_get_mgr_fn)(void);
typedef APerformanceHintSession *(*q4_adpf_create_fn)(APerformanceHintManager *, const int32_t *, size_t, int64_t);
typedef void (*q4_adpf_close_fn)(APerformanceHintSession *);
#endif

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#define Q4_T2_ARM64_NEON 1
#if defined(__ARM_FEATURE_DOTPROD)
#define Q4_T2_ARM64_DOTPROD 1
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define Q4_T2_ARM64_I8MM       1
#define Q4_T2_HAVE_I8MM_KERNELS 1
#define Q4_T2_I8MM_FUNC_ATTR
#define Q4_T2_I8MM_INLINE_ATTR
#elif defined(Q4_ANDROID_APK_DLOPEN) && defined(__ARM_FEATURE_DOTPROD)
/* Play-Store universal ARMv8.2 build: isolate vmmlaq_s32/SMMLA inside
 * target("+i8mm"), noinline functions gated by runtime q4_arm64_has_i8mm(). */
#define Q4_T2_ARM64_I8MM_RT     1
#define Q4_T2_HAVE_I8MM_KERNELS 1
#define Q4_T2_I8MM_FUNC_ATTR    __attribute__((target("+i8mm"), noinline))
#define Q4_T2_I8MM_INLINE_ATTR  __attribute__((target("+i8mm")))
#endif
#endif

#if defined(Q4_HAVE_DEQUANT_REF) || defined(Q4_USE_DSP_HOST_REF)
#include "q4_iq_tables.h"
extern int q4_dequant_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                              int8_t scale_exp_bias, const uint8_t *base,
                              const uint32_t *plane_off, uint32_t row_idx,
                              uint32_t n_cols, float *out_f32);
#define Q4_T2_HAS_EXT_DEQUANT 1
#endif

#define Q4_T2_MAX_THREADS  6u   /* Locked #62/#64: cores [2..7] (2P+4p), NEVER 8T spin! */
#define Q4_T2_MAX_BATCH_K  32u
#define Q4_T2_DIM          Q4_HIDDEN_SIZE  /* 2048 */
#define Q4_T2_MAX_INTER    1024u           /* Qwen4 expert_inter = 512 */
#define Q4_T2_SPIN_ITERS   2048u

static inline void t2_prefetch_strm(const void *p) {
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
    __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(p));
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
#else
    (void)p;
#endif
}

static inline uint16_t t2_rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t t2_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Exact non-FTZ IEEE-754 binary16 -> binary32 (preserves subnormals!) */
static inline float t2_f16_to_f32(uint16_t h) {
#if defined(Q4_T2_ARM64_NEON) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 fh;
    memcpy(&fh, &h, 2);
    return (float)fh;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp5 = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    if (exp5 == 0x1Fu) {
        uint32_t u = sign | 0x7F800000u | (man << 13);
        float f; memcpy(&f, &u, 4); return f;
    }
    if (exp5 == 0u) {
        if (man == 0u) { float f; memcpy(&f, &sign, 4); return f; }
        uint32_t su = 0x33800000u; /* 2^-24 exact */
        float sf; memcpy(&sf, &su, 4);
        float mag = (float)man * sf;
        return sign ? -mag : mag;
    }
    uint32_t u = sign | ((exp5 + 112u) << 23) | (man << 13);
    float f; memcpy(&f, &u, 4); return f;
#endif
}

#if defined(Q4_T2_ARM64_NEON)
static inline float32x4_t t2_ld_f16x4_f32(const uint8_t *p) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    uint16_t tmp[4];
    memcpy(tmp, p, 8);
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tmp)));
#else
    float tmp[4] = {
        t2_f16_to_f32(t2_rd_u16(p + 0)),
        t2_f16_to_f32(t2_rd_u16(p + 2)),
        t2_f16_to_f32(t2_rd_u16(p + 4)),
        t2_f16_to_f32(t2_rd_u16(p + 6))
    };
    return vld1q_f32(tmp);
#endif
}
#endif

static inline float t2_exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f; memcpy(&f, &u, 4); return f;
}

static inline float t2_silu(float x) {
    if (x >= 0.0f) return x / (1.0f + expf(-x));
    float e = expf(x);
    return x * (e / (1.0f + e));
}

/* Vectorized 4-wide NEON SwiGLU: g[i] = silu(g[i]) * u[i] using Chebyshev-minimax
 * deg-5 exp2(-|x|) + 2-step vrecpeq/vrecpsq NR reciprocal (0 libm expf(), NaN-free). */
static inline void t2_swiglu_inplace(float *g, const float *u, uint32_t n) {
    uint32_t i = 0u;
#if defined(Q4_T2_ARM64_NEON)
    const float32x4_t vmlog2e = vdupq_n_f32(-1.4426950408889634f);
    const float32x4_t vm126   = vdupq_n_f32(-126.0f);
    const float32x4_t vc5     = vdupq_n_f32(1.8775767e-3f);
    const float32x4_t vc4     = vdupq_n_f32(8.9893397e-3f);
    const float32x4_t vc3     = vdupq_n_f32(5.5826318e-2f);
    const float32x4_t vc2     = vdupq_n_f32(2.4015361e-1f);
    const float32x4_t vc1     = vdupq_n_f32(6.9315308e-1f);
    const float32x4_t vone    = vdupq_n_f32(1.0f);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t x  = vld1q_f32(g + i);
        float32x4_t y  = vld1q_f32(u + i);
        uint32x4_t neg = vcltzq_f32(x);
        float32x4_t z  = vmulq_f32(vabsq_f32(x), vmlog2e);
        uint32x4_t ok  = vcgtq_f32(z, vm126);
        z              = vmaxq_f32(z, vm126);
        int32x4_t ni   = vcvtnq_s32_f32(z);
        float32x4_t f  = vsubq_f32(z, vcvtq_f32_s32(ni));
        float32x4_t p  = vfmaq_f32(vc4, vc5, f);
        p              = vfmaq_f32(vc3, p,   f);
        p              = vfmaq_f32(vc2, p,   f);
        p              = vfmaq_f32(vc1, p,   f);
        p              = vfmaq_f32(vone, p,  f);
        float32x4_t e  = vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(ni, 23)));
        e              = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e), ok));
        float32x4_t d  = vaddq_f32(vone, e);
        float32x4_t r  = vrecpeq_f32(d);
        r              = vmulq_f32(r, vrecpsq_f32(d, r));
        r              = vmulq_f32(r, vrecpsq_f32(d, r));
        float32x4_t sg = vbslq_f32(neg, vmulq_f32(e, r), r);
        vst1q_f32(g + i, vmulq_f32(vmulq_f32(x, y), sg));
    }
#endif
    for (; i < n; i++) g[i] = t2_silu(g[i]) * u[i];
}

static inline void t2_axpy_f32(float *dst, const float *src, float wt, uint32_t n) {
    uint32_t i = 0u;
#if defined(Q4_T2_ARM64_NEON)
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0, vfmaq_n_f32(vld1q_f32(dst + i +  0), vld1q_f32(src + i +  0), wt));
        vst1q_f32(dst + i +  4, vfmaq_n_f32(vld1q_f32(dst + i +  4), vld1q_f32(src + i +  4), wt));
        vst1q_f32(dst + i +  8, vfmaq_n_f32(vld1q_f32(dst + i +  8), vld1q_f32(src + i +  8), wt));
        vst1q_f32(dst + i + 12, vfmaq_n_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12), wt));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vfmaq_n_f32(vld1q_f32(dst + i), vld1q_f32(src + i), wt));
    }
#endif
    for (; i < n; i++) dst[i] += wt * src[i];
}

static inline size_t t2_tile32_bytes(uint16_t qt, uint32_t K) {
    switch (qt) {
        case Q4_QT_HVX_Q8_G64: return (K % 256u) ? 0u : (size_t)33u * K;
        case Q4_QT_HVX_W6_G64: return (K % 512u) ? 0u : (size_t)25u * K;
        case Q4_QT_HVX_W4_G64: return (K % 256u) ? 0u : (size_t)17u * K;
        case Q4_QT_HVX_W3_G64: return (K % 512u) ? 0u : (size_t)13u * K;
        case Q4_QT_HVX_W2_G64: return (K % 512u) ? 0u : (size_t)9u  * K;
        default:               return 0u;
    }
}

static inline bool t2_is_fast_tile32(uint16_t qt, uint8_t layout, uint32_t K) {
    /* Also allow TILE32 scalar G64 (e.g. 64 outlier Q8_G64 down_proj) inside mixed TRELLIS32 experts (#219) */
    return (layout == Q4_LAYOUT_HVX_TILE32 || layout == Q4_LAYOUT_HVX_TRELLIS32) &&
           (t2_tile32_bytes(qt, K) != 0u);
}

static inline uint32_t t2_fnti8_k(uint16_t qt) {
    return (qt >= Q4_QT_HVX_FNTI8_4_512 && qt <= Q4_QT_HVX_FNTI8_8_512)
         ? (uint32_t)(qt - Q4_QT_HVX_FNTI8_4_512 + 4u) : 0u;
}

static inline size_t t2_trellis32_tile_bytes(uint32_t k) {
    return (k >= 4u && k <= 8u) ? (size_t)(64u + 1024u * k) : 0u;
}

static inline bool t2_is_fast_trellis32(uint16_t qt, uint8_t layout, uint32_t K) {
    return (layout == Q4_LAYOUT_HVX_TRELLIS32) && (t2_fnti8_k(qt) != 0u) && ((K % 512u) == 0u);
}

static inline bool t2_is_native_mat(uint16_t qt, uint8_t layout, uint32_t K) {
    return t2_is_fast_tile32(qt, layout, K) || t2_is_fast_trellis32(qt, layout, K);
}

static inline bool t2_is_fast_legacy(uint16_t qt, uint8_t layout, uint32_t K) {
#if defined(Q4_T2_HAS_EXT_DEQUANT)
    if (layout != Q4_LAYOUT_GGML_RAW && layout != Q4_LAYOUT_HVX_PLANAR) return false;
    switch (qt) {
        case Q4_QT_IQ3_S:
        case Q4_QT_IQ3_XXS:
        case Q4_QT_IQ2_S:
        case Q4_QT_IQ2_XS:
        case Q4_QT_IQ2_XXS:
        case Q4_QT_IQ1_M:
        case Q4_QT_Q4_K:
        case Q4_QT_Q6_K:
            return (K % 256u) == 0u;
        case Q4_QT_Q8_0:
        case Q4_QT_IQ4_NL:
            return (K % 32u) == 0u;
        default:
            return false;
    }
#else
    (void)qt; (void)layout; (void)K;
    return false;
#endif
}

bool q4_tier2_supports_expert(const q4_expert_desc_t *ed, uint32_t inter_dim) {
    if (!ed || inter_dim == 0u || inter_dim > Q4_T2_MAX_INTER) return false;
    if (t2_is_native_mat(ed->gate_qtype, ed->layout_mode, Q4_T2_DIM) &&
        t2_is_native_mat(ed->up_qtype,   ed->layout_mode, Q4_T2_DIM) &&
        t2_is_native_mat(ed->down_qtype, ed->layout_mode, inter_dim)) {
        return true;
    }
#if defined(Q4_T2_HAS_EXT_DEQUANT)
    return true;
#else
    return false;
#endif
}

/* ---- Exact FWHT-32/64/128 matching dsp/q4_dequant_ref.c (NEON accelerated!) ---- */
static inline float t2_rudin_shapiro_sign(uint32_t i) {
    uint32_t x = i & (i >> 1);
    return (__builtin_parity(x) != 0) ? -1.0f : 1.0f;
}

static inline uint64_t t2_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void t2_fwht_apply(float *x, uint32_t n_elems, uint32_t block_size,
                          uint32_t eflags, uint32_t fwht_seed) {
    if (block_size != 32u && block_size != 64u && block_size != 128u) return;
    float signs[128];
    int use_signs = 0;
    if (eflags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) {
        for (uint32_t i = 0; i < block_size; i++) signs[i] = t2_rudin_shapiro_sign(i);
        use_signs = 1;
    } else if ((eflags & Q4_EFLAG_FWHT_SIGNS) && fwht_seed == Q4_FWHT_SEED_CANONICAL) {
        for (uint32_t i = 0; i < block_size; i++) {
            uint64_t mask = (i < 64u) ? Q4_FWHT_SIGN_LO : Q4_FWHT_SIGN_HI;
            signs[i] = ((mask >> (i & 63u)) & 1ULL) ? -1.0f : 1.0f;
        }
        use_signs = 1;
    } else if ((eflags & Q4_EFLAG_FWHT_SIGNS) && fwht_seed != 0u) {
        uint64_t st = (uint64_t)fwht_seed;
        for (uint32_t i = 0; i < block_size; i++) {
            signs[i] = (t2_splitmix64(&st) & 1ULL) ? -1.0f : 1.0f;
        }
        use_signs = 1;
    }
    const float inv_sq = (block_size == 64u)  ? 0.125f :
                         (block_size == 128u) ? 0.08838834764831845f :
                                                0.1767766952966369f;
#if defined(Q4_T2_ARM64_NEON)
    const float32x4_t vinv = vdupq_n_f32(inv_sq);
#endif
    for (uint32_t off = 0; off + block_size <= n_elems; off += block_size) {
        float *b = x + off;
        if (use_signs) {
#if defined(Q4_T2_ARM64_NEON)
            for (uint32_t i = 0; i < block_size; i += 4u) {
                vst1q_f32(b + i, vmulq_f32(vld1q_f32(b + i), vld1q_f32(signs + i)));
            }
#else
            for (uint32_t i = 0; i < block_size; i++) b[i] *= signs[i];
#endif
        }
        /* Stages h=1 and h=2 (4-element local radix-4 butterfly, 4x NEON vld4q/vst4q) */
#if defined(Q4_T2_ARM64_NEON)
        for (uint32_t i = 0; i < block_size; i += 16u) {
            float32x4x4_t q = vld4q_f32(b + i);
            float32x4_t u0 = vaddq_f32(q.val[0], q.val[1]);
            float32x4_t u1 = vsubq_f32(q.val[0], q.val[1]);
            float32x4_t u2 = vaddq_f32(q.val[2], q.val[3]);
            float32x4_t u3 = vsubq_f32(q.val[2], q.val[3]);
            q.val[0] = vaddq_f32(u0, u2);
            q.val[1] = vaddq_f32(u1, u3);
            q.val[2] = vsubq_f32(u0, u2);
            q.val[3] = vsubq_f32(u1, u3);
            vst4q_f32(b + i, q);
        }
#else
        for (uint32_t i = 0; i < block_size; i += 4u) {
            float a0 = b[i + 0], a1 = b[i + 1], a2 = b[i + 2], a3 = b[i + 3];
            float u0 = a0 + a1, u1 = a0 - a1;
            float u2 = a2 + a3, u3 = a2 - a3;
            b[i + 0] = u0 + u2; b[i + 1] = u1 + u3;
            b[i + 2] = u0 - u2; b[i + 3] = u1 - u3;
        }
#endif
        /* Stages h >= 4 vectorized with NEON float32x4_t */
        for (uint32_t h = 4u; h < block_size; h <<= 1) {
            for (uint32_t i = 0; i < block_size; i += (h << 1)) {
#if defined(Q4_T2_ARM64_NEON)
                for (uint32_t j = 0; j < h; j += 4u) {
                    float32x4_t vu = vld1q_f32(b + i + j);
                    float32x4_t vv = vld1q_f32(b + i + j + h);
                    vst1q_f32(b + i + j,     vaddq_f32(vu, vv));
                    vst1q_f32(b + i + j + h, vsubq_f32(vu, vv));
                }
#else
                for (uint32_t j = 0; j < h; j++) {
                    float u = b[i + j], v = b[i + j + h];
                    b[i + j] = u + v; b[i + j + h] = u - v;
                }
#endif
            }
        }
#if defined(Q4_T2_ARM64_NEON)
        for (uint32_t i = 0; i < block_size; i += 4u) {
            vst1q_f32(b + i, vmulq_f32(vld1q_f32(b + i), vinv));
        }
#else
        for (uint32_t i = 0; i < block_size; i++) b[i] *= inv_sq;
#endif
    }
}

/* Quantize activation x[K] -> Q8_G64 (int8 q[K], float d[K/64] * inv_sh, int32 sum_q[K/64]) */
static void t2_quant_q8_g64(const float *x, uint32_t K, float inv_sh,
                            int8_t *q_out, float *d_out, int32_t *sum_out) {
    const uint32_t ng = K >> 6;
    for (uint32_t g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 64u;
        float amax = 0.0f;
#if defined(Q4_T2_ARM64_NEON)
        float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
        for (uint32_t i = 0; i < 64u; i += 8u) {
            vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xg + i)));
            vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xg + i + 4u)));
        }
        amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#else
        for (uint32_t i = 0; i < 64u; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
#endif
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        d_out[g] = d * inv_sh;
        int8_t *qg = q_out + (size_t)g * 64u;
        int32_t s = 0;
#if defined(Q4_T2_ARM64_NEON)
        float32x4_t vinv = vdupq_n_f32(inv);
        int32x4_t vmin_q = vdupq_n_s32(-127);
        int32x4_t vmax_q = vdupq_n_s32(127);
        int16x8_t vsum16 = vdupq_n_s16(0);
        for (uint32_t i = 0; i < 64u; i += 16u) {
            /* Match DSP q4_quantize_q8_g64_ref: round-half-away-from-zero clamped to [-127, 127] (#204) */
            int32x4_t i0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 0u),  vinv)), vmin_q), vmax_q);
            int32x4_t i1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 4u),  vinv)), vmin_q), vmax_q);
            int32x4_t i2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 8u),  vinv)), vmin_q), vmax_q);
            int32x4_t i3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 12u), vinv)), vmin_q), vmax_q);
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t b  = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
            vst1q_s8(qg + i, b);
            vsum16 = vpadalq_s8(vsum16, b);
        }
        s = (int32_t)vaddvq_s16(vsum16);
#else
        for (uint32_t i = 0; i < 64u; i++) {
            float v = xg[i] * inv;
            if (!isfinite(v)) v = 0.0f;
            if (v >  127.0f) v =  127.0f;
            if (v < -127.0f) v = -127.0f;
            int32_t qi = (int32_t)((v >= 0.0f) ? (v + 0.5f) : (v - 0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qg[i] = (int8_t)qi;
            s += qi;
        }
#endif
        sum_out[g] = s;
    }
}

#if defined(Q4_T2_ARM64_DOTPROD)
static inline int32x4_t t2_dot64_reg(int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3,
                                     const int8_t *xm) {
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, w0, vld1q_s8(xm +  0));
    acc = vdotq_s32(acc, w1, vld1q_s8(xm + 16));
    acc = vdotq_s32(acc, w2, vld1q_s8(xm + 32));
    acc = vdotq_s32(acc, w3, vld1q_s8(xm + 48));
    return acc;
}
#else
static inline int32_t t2_dot64_s8(const int8_t *a, const int8_t *b) {
    int32_t s = 0;
    for (uint32_t i = 0; i < 64u; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
#endif

/* =========================================================================
 * Native Q4_LAYOUT_HVX_TRELLIS32 FNT-i8 (fnt-hvx-i8-v1, 4-mpy s8, #219)
 * 0-ULP bit-exact vs hw_quant/v3/fnt_ref.h across k in {4,5,6,7,8}.
 * ARM64 Oryon v3: vmulq_u16/vmlaq_u16 + vrhaddq_s8 + ldnp + vdotq_s32
 * (+ vmmlaq_s32 i8mm for M >= 2 batch decode/verify when compiled w/ +i8mm).
 * ========================================================================= */
#if !defined(Q4_T2_ARM64_NEON)
static inline int8_t t2_vavgrnd_s8(int8_t a, int8_t b) {
    return (int8_t)(((int32_t)a + (int32_t)b + 1) >> 1);
}

static inline void t2_fnti8_pair_scalar(uint16_t w, int8_t *o0, int8_t *o1) {
    uint16_t x0 = (uint16_t)(w ^ (w >> 8));
    uint16_t a  = (uint16_t)(x0 * 0x9E37u + 0x7F4Au);
    uint16_t ax = (uint16_t)(a ^ (a >> 8));
    uint16_t b  = (uint16_t)(ax * 0xC2B5u + 0x517Du);
    uint16_t bx = (uint16_t)(b ^ (b >> 8));
    uint16_t c  = (uint16_t)(bx * 0x85EBu + 0x27D5u);
    uint16_t cx = (uint16_t)(c ^ (c >> 8));
    uint16_t d  = (uint16_t)(cx * 0xB4C9u + 0x369Bu);
    int8_t s1_0 = t2_vavgrnd_s8((int8_t)(a & 0xFFu), (int8_t)(b & 0xFFu));
    int8_t s1_1 = t2_vavgrnd_s8((int8_t)(a >> 8),    (int8_t)(b >> 8));
    int8_t s2_0 = t2_vavgrnd_s8((int8_t)(c & 0xFFu), (int8_t)(d & 0xFFu));
    int8_t s2_1 = t2_vavgrnd_s8((int8_t)(c >> 8),    (int8_t)(d >> 8));
    *o0 = t2_vavgrnd_s8(s1_0, s2_0);
    *o1 = t2_vavgrnd_s8(s1_1, s2_1);
}
#endif

#if defined(Q4_T2_ARM64_NEON)
/* 4-way ILP clean-room fnt-hvx-i8-v1 hash: 4x vmlaq_u16 + 3x vrhaddq_s8 -> 16 s8 weights/reg (#235) */
static inline int8x16_t t2_fnti8_hash8_neon(uint16x8_t w,
                                            uint16x8_t m0, uint16x8_t c0,
                                            uint16x8_t m1, uint16x8_t c1,
                                            uint16x8_t m2, uint16x8_t c2,
                                            uint16x8_t m3, uint16x8_t c3) {
    uint16x8_t x0 = veorq_u16(w, vshrq_n_u16(w, 8));
    uint16x8_t a  = vmlaq_u16(c0, x0, m0);
    uint16x8_t ax = veorq_u16(a, vshrq_n_u16(a, 8));
    uint16x8_t b  = vmlaq_u16(c1, ax, m1);
    uint16x8_t bx = veorq_u16(b, vshrq_n_u16(b, 8));
    uint16x8_t c  = vmlaq_u16(c2, bx, m2);
    uint16x8_t cx = veorq_u16(c, vshrq_n_u16(c, 8));
    uint16x8_t d  = vmlaq_u16(c3, cx, m3);
    int8x16_t s1  = vrhaddq_s8(vreinterpretq_s8_u16(a), vreinterpretq_s8_u16(b));
    int8x16_t s2  = vrhaddq_s8(vreinterpretq_s8_u16(c), vreinterpretq_s8_u16(d));
    return vrhaddq_s8(s1, s2);
}

/* Vectorized 16-row (32-lane) symbol unpack + SLI window advance (0 stack bounce, 0 loops, #235).
 * Reads 16B lo4 + (K-4) x 4B hi_bits in single coalesced vector/u32 loads; expands bits via vqtbl1q+vtstq. */
#define T2_FNTI8_ADVANCE16_NEON(K_VAL, LP_PTR, HI_PTR, P_IDX, RB_OFF, W0, W1, W2, W3) do { \
    uint8x16_t _raw  = vld1q_u8((LP_PTR) + (size_t)(P_IDX) * 32u + (RB_OFF)); \
    uint8x16_t _lon  = vandq_u8(_raw, _m0f); \
    uint8x16_t _hin  = vshrq_n_u8(_raw, 4); \
    uint8x16_t _syma = vzip1q_u8(_lon, _hin); \
    uint8x16_t _symb = vzip2q_u8(_lon, _hin); \
    if ((K_VAL) > 4u) { \
        uint32_t _hb; memcpy(&_hb, (HI_PTR) + (size_t)(P_IDX) * 8u + ((RB_OFF) >> 2), 4u); \
        uint8x16_t _hv = vreinterpretq_u8_u32(vdupq_n_u32(_hb)); \
        _syma = vorrq_u8(_syma, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxa), _bmsk), vdupq_n_u8(0x10u))); \
        _symb = vorrq_u8(_symb, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxb), _bmsk), vdupq_n_u8(0x10u))); \
    } \
    if ((K_VAL) > 5u) { \
        uint32_t _hb; memcpy(&_hb, (HI_PTR) + (size_t)(64u + (P_IDX)) * 8u + ((RB_OFF) >> 2), 4u); \
        uint8x16_t _hv = vreinterpretq_u8_u32(vdupq_n_u32(_hb)); \
        _syma = vorrq_u8(_syma, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxa), _bmsk), vdupq_n_u8(0x20u))); \
        _symb = vorrq_u8(_symb, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxb), _bmsk), vdupq_n_u8(0x20u))); \
    } \
    if ((K_VAL) > 6u) { \
        uint32_t _hb; memcpy(&_hb, (HI_PTR) + (size_t)(128u + (P_IDX)) * 8u + ((RB_OFF) >> 2), 4u); \
        uint8x16_t _hv = vreinterpretq_u8_u32(vdupq_n_u32(_hb)); \
        _syma = vorrq_u8(_syma, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxa), _bmsk), vdupq_n_u8(0x40u))); \
        _symb = vorrq_u8(_symb, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxb), _bmsk), vdupq_n_u8(0x40u))); \
    } \
    if ((K_VAL) > 7u) { \
        uint32_t _hb; memcpy(&_hb, (HI_PTR) + (size_t)(192u + (P_IDX)) * 8u + ((RB_OFF) >> 2), 4u); \
        uint8x16_t _hv = vreinterpretq_u8_u32(vdupq_n_u32(_hb)); \
        _syma = vorrq_u8(_syma, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxa), _bmsk), vdupq_n_u8(0x80u))); \
        _symb = vorrq_u8(_symb, vandq_u8(vtstq_u8(vqtbl1q_u8(_hv, _idxb), _bmsk), vdupq_n_u8(0x80u))); \
    } \
    (W0) = vsliq_n_u16(vmovl_u8(vget_low_u8(_syma)), (W0), (K_VAL)); \
    (W1) = vsliq_n_u16(vmovl_high_u8(_syma),         (W1), (K_VAL)); \
    (W2) = vsliq_n_u16(vmovl_u8(vget_low_u8(_symb)), (W2), (K_VAL)); \
    (W3) = vsliq_n_u16(vmovl_high_u8(_symb),         (W3), (K_VAL)); \
} while (0)

#if defined(Q4_T2_HAVE_I8MM_KERNELS)
/* ARMv8.4 i8mm (SMMLA): 2-row x 2-token x 64-col dot product using 8x vmmlaq_s32
 * (32 INT8 MACs/inst = 2x vdotq_s32) with dual accumulators (breaks 3-cyc SMMLA chain).
 * Weights are pre-packed into 8x (2x8) tiles wp[0..7] outside the token loop so weight
 * packing amortizes across all M tokens with <= 24 live NEON regs (zero stack spill!). */
static inline void t2_i8mm_pack64_2row(int8x16_t w0_0, int8x16_t w0_1, int8x16_t w0_2, int8x16_t w0_3,
                                       int8x16_t w1_0, int8x16_t w1_1, int8x16_t w1_2, int8x16_t w1_3,
                                       int8x16_t wp[8]) {
    wp[0] = vcombine_s8(vget_low_s8(w0_0),  vget_low_s8(w1_0));
    wp[1] = vcombine_s8(vget_high_s8(w0_0), vget_high_s8(w1_0));
    wp[2] = vcombine_s8(vget_low_s8(w0_1),  vget_low_s8(w1_1));
    wp[3] = vcombine_s8(vget_high_s8(w0_1), vget_high_s8(w1_1));
    wp[4] = vcombine_s8(vget_low_s8(w0_2),  vget_low_s8(w1_2));
    wp[5] = vcombine_s8(vget_high_s8(w0_2), vget_high_s8(w1_2));
    wp[6] = vcombine_s8(vget_low_s8(w0_3),  vget_low_s8(w1_3));
    wp[7] = vcombine_s8(vget_high_s8(w0_3), vget_high_s8(w1_3));
}

static inline Q4_T2_I8MM_INLINE_ATTR int32x4_t t2_i8mm_dot64_packed(const int8x16_t wp[8],
                                                                    const int8_t *x0, const int8_t *x1) {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    int8x16_t a0 = vld1q_s8(x0 +  0), b0 = vld1q_s8(x1 +  0);
    int8x16_t a1 = vld1q_s8(x0 + 16), b1 = vld1q_s8(x1 + 16);
    int8x16_t a2 = vld1q_s8(x0 + 32), b2 = vld1q_s8(x1 + 32);
    int8x16_t a3 = vld1q_s8(x0 + 48), b3 = vld1q_s8(x1 + 48);
    acc0 = vmmlaq_s32(acc0, wp[0], vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0)));
    acc1 = vmmlaq_s32(acc1, wp[1], vcombine_s8(vget_high_s8(a0), vget_high_s8(b0)));
    acc0 = vmmlaq_s32(acc0, wp[2], vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1)));
    acc1 = vmmlaq_s32(acc1, wp[3], vcombine_s8(vget_high_s8(a1), vget_high_s8(b1)));
    acc0 = vmmlaq_s32(acc0, wp[4], vcombine_s8(vget_low_s8(a2),  vget_low_s8(b2)));
    acc1 = vmmlaq_s32(acc1, wp[5], vcombine_s8(vget_high_s8(a2), vget_high_s8(b2)));
    acc0 = vmmlaq_s32(acc0, wp[6], vcombine_s8(vget_low_s8(a3),  vget_low_s8(b3)));
    acc1 = vmmlaq_s32(acc1, wp[7], vcombine_s8(vget_high_s8(a3), vget_high_s8(b3)));
    return vaddq_s32(acc0, acc1); /* {dot(r0,x0), dot(r0,x1), dot(r1,x0), dot(r1,x1)} */
}

static inline Q4_T2_I8MM_INLINE_ATTR void t2_i8mm_accum_midriser_g64(
        const int8x16_t wp[8],
        const int8_t *xq, const float *xd, const int32_t *xsum,
        uint32_t K, uint32_t ng, uint32_t col, uint32_t g,
        float sw0, float sw1, int32_t mr_c,
        uint32_t M, uint32_t n_pairs, float32x4_t *facc) {
    const int32x4_t vc = vdupq_n_s32(mr_c);
    for (uint32_t mp = 0u; mp < n_pairs; mp++) {
        const uint32_t ma = mp << 1;
        const uint32_t mb = (ma + 1u < M) ? (ma + 1u) : ma;
        int32x4_t dv = t2_i8mm_dot64_packed(
            wp,
            xq + (size_t)ma * K + col,
            xq + (size_t)mb * K + col);
        const int32_t xsa = xsum[(size_t)ma * ng + g];
        const int32_t xsb = xsum[(size_t)mb * ng + g];
        int32_t xsv[4] = { xsa, xsb, xsa, xsb };
        int32x4_t mr = vsubq_s32(vshlq_n_s32(dv, 1), vmulq_s32(vld1q_s32(xsv), vc));
        const float dma = xd[(size_t)ma * ng + g];
        const float dmb = xd[(size_t)mb * ng + g];
        float scv[4] = { sw0 * dma, sw0 * dmb, sw1 * dma, sw1 * dmb };
        facc[mp] = vfmaq_f32(facc[mp], vcvtq_f32_s32(mr), vld1q_f32(scv));
    }
}

static inline void t2_i8mm_store_2row(const float32x4_t *facc, uint32_t M, uint32_t n_pairs,
                                      uint32_t row, float *out, uint32_t out_stride) {
    for (uint32_t mp = 0u; mp < n_pairs; mp++) {
        const uint32_t ma = mp << 1;
        const uint32_t mb = ma + 1u;
        float ro[4];
        vst1q_f32(ro, facc[mp]);
        out[(size_t)ma * out_stride + row     ] = ro[0];
        out[(size_t)ma * out_stride + row + 1u] = ro[2];
        if (mb < M) {
            out[(size_t)mb * out_stride + row     ] = ro[1];
            out[(size_t)mb * out_stride + row + 1u] = ro[3];
        }
    }
}

#define T2_FNTI8_BATCH_BODY_I8MM(K_VAL) do { \
    /* ARMv8.4 i8mm SMMLA 2-row x 2-token batch path (M >= 2, Oryon v3): \
     * Unroll p += 4 (8 consecutive bytes per half s0/s1), pack (2x8) weight tiles via \
     * vtrn1q_u32 / vtrn2q_u32, and load activation pairs directly via vld1_s8! */ \
    const uint32_t n_pairs = (M + 1u) >> 1; \
    float32x4_t fm[(Q4_T2_MAX_BATCH_K + 1u) >> 1][8]; \
    for (uint32_t mp = 0u; mp < n_pairs; mp++) \
        for (uint32_t j = 0u; j < 8u; j++) fm[mp][j] = vdupq_n_f32(0.0f); \
    for (uint32_t seg = 0u; seg < 2u; seg++) { \
        int32x4_t as0[(Q4_T2_MAX_BATCH_K + 1u) >> 1][8]; \
        int32x4_t as1[(Q4_T2_MAX_BATCH_K + 1u) >> 1][8]; \
        for (uint32_t mp = 0u; mp < n_pairs; mp++) \
            for (uint32_t j = 0u; j < 8u; j++) { \
                as0[mp][j] = vdupq_n_s32(0); \
                as1[mp][j] = vdupq_n_s32(0); \
            } \
        const uint32_t p_end = (seg + 1u) * 32u; \
        for (uint32_t p = seg * 32u; p < p_end; p += 4u) { \
            T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p, rb, w0, w1, w2, w3); \
            uint16x8_t qa0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qa1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qa2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qa3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
            T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p + 1u, rb, w0, w1, w2, w3); \
            uint16x8_t qb0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qb1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qb2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qb3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint32x4_t u0 = vreinterpretq_u32_u16(vzip1q_u16(qa0, qb0)); \
            uint32x4_t u1 = vreinterpretq_u32_u16(vzip2q_u16(qa0, qb0)); \
            uint32x4_t u2 = vreinterpretq_u32_u16(vzip1q_u16(qa1, qb1)); \
            uint32x4_t u3 = vreinterpretq_u32_u16(vzip2q_u16(qa1, qb1)); \
            uint32x4_t u4 = vreinterpretq_u32_u16(vzip1q_u16(qa2, qb2)); \
            uint32x4_t u5 = vreinterpretq_u32_u16(vzip2q_u16(qa2, qb2)); \
            uint32x4_t u6 = vreinterpretq_u32_u16(vzip1q_u16(qa3, qb3)); \
            uint32x4_t u7 = vreinterpretq_u32_u16(vzip2q_u16(qa3, qb3)); \
            T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p + 2u, rb, w0, w1, w2, w3); \
            uint16x8_t qc0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qc1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qc2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qc3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
            T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p + 3u, rb, w0, w1, w2, w3); \
            uint16x8_t qd0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qd1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qd2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qd3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint32x4_t v0 = vreinterpretq_u32_u16(vzip1q_u16(qc0, qd0)); \
            uint32x4_t v1 = vreinterpretq_u32_u16(vzip2q_u16(qc0, qd0)); \
            uint32x4_t v2 = vreinterpretq_u32_u16(vzip1q_u16(qc1, qd1)); \
            uint32x4_t v3 = vreinterpretq_u32_u16(vzip2q_u16(qc1, qd1)); \
            uint32x4_t v4 = vreinterpretq_u32_u16(vzip1q_u16(qc2, qd2)); \
            uint32x4_t v5 = vreinterpretq_u32_u16(vzip2q_u16(qc2, qd2)); \
            uint32x4_t v6 = vreinterpretq_u32_u16(vzip1q_u16(qc3, qd3)); \
            uint32x4_t v7 = vreinterpretq_u32_u16(vzip2q_u16(qc3, qd3)); \
            int8x16_t ws0_0 = vreinterpretq_s8_u32(vtrn1q_u32(u0, v0)), ws1_0 = vreinterpretq_s8_u32(vtrn2q_u32(u0, v0)); \
            int8x16_t ws0_1 = vreinterpretq_s8_u32(vtrn1q_u32(u1, v1)), ws1_1 = vreinterpretq_s8_u32(vtrn2q_u32(u1, v1)); \
            int8x16_t ws0_2 = vreinterpretq_s8_u32(vtrn1q_u32(u2, v2)), ws1_2 = vreinterpretq_s8_u32(vtrn2q_u32(u2, v2)); \
            int8x16_t ws0_3 = vreinterpretq_s8_u32(vtrn1q_u32(u3, v3)), ws1_3 = vreinterpretq_s8_u32(vtrn2q_u32(u3, v3)); \
            int8x16_t ws0_4 = vreinterpretq_s8_u32(vtrn1q_u32(u4, v4)), ws1_4 = vreinterpretq_s8_u32(vtrn2q_u32(u4, v4)); \
            int8x16_t ws0_5 = vreinterpretq_s8_u32(vtrn1q_u32(u5, v5)), ws1_5 = vreinterpretq_s8_u32(vtrn2q_u32(u5, v5)); \
            int8x16_t ws0_6 = vreinterpretq_s8_u32(vtrn1q_u32(u6, v6)), ws1_6 = vreinterpretq_s8_u32(vtrn2q_u32(u6, v6)); \
            int8x16_t ws0_7 = vreinterpretq_s8_u32(vtrn1q_u32(u7, v7)), ws1_7 = vreinterpretq_s8_u32(vtrn2q_u32(u7, v7)); \
            for (uint32_t mp = 0u; mp < n_pairs; mp++) { \
                const uint32_t ma = mp << 1; \
                const uint32_t mb = (ma + 1u < M) ? (ma + 1u) : ma; \
                const int8_t *xma = xq + (size_t)ma * K + col_s0 + 2u * p; \
                const int8_t *xmb = xq + (size_t)mb * K + col_s0 + 2u * p; \
                int8x16_t xs0 = vcombine_s8(vld1_s8(xma),        vld1_s8(xmb)); \
                int8x16_t xs1 = vcombine_s8(vld1_s8(xma + 128u), vld1_s8(xmb + 128u)); \
                as0[mp][0] = vmmlaq_s32(as0[mp][0], ws0_0, xs0); as1[mp][0] = vmmlaq_s32(as1[mp][0], ws1_0, xs1); \
                as0[mp][1] = vmmlaq_s32(as0[mp][1], ws0_1, xs0); as1[mp][1] = vmmlaq_s32(as1[mp][1], ws1_1, xs1); \
                as0[mp][2] = vmmlaq_s32(as0[mp][2], ws0_2, xs0); as1[mp][2] = vmmlaq_s32(as1[mp][2], ws1_2, xs1); \
                as0[mp][3] = vmmlaq_s32(as0[mp][3], ws0_3, xs0); as1[mp][3] = vmmlaq_s32(as1[mp][3], ws1_3, xs1); \
                as0[mp][4] = vmmlaq_s32(as0[mp][4], ws0_4, xs0); as1[mp][4] = vmmlaq_s32(as1[mp][4], ws1_4, xs1); \
                as0[mp][5] = vmmlaq_s32(as0[mp][5], ws0_5, xs0); as1[mp][5] = vmmlaq_s32(as1[mp][5], ws1_5, xs1); \
                as0[mp][6] = vmmlaq_s32(as0[mp][6], ws0_6, xs0); as1[mp][6] = vmmlaq_s32(as1[mp][6], ws1_6, xs1); \
                as0[mp][7] = vmmlaq_s32(as0[mp][7], ws0_7, xs0); as1[mp][7] = vmmlaq_s32(as1[mp][7], ws1_7, xs1); \
            } \
        } \
        for (uint32_t mp = 0u; mp < n_pairs; mp++) { \
            const uint32_t ma = mp << 1; \
            const uint32_t mb = (ma + 1u < M) ? (ma + 1u) : ma; \
            const float *dma = xd + (size_t)ma * ng64; \
            const float *dmb = xd + (size_t)mb * ng64; \
            float ds0_arr[4] = { dma[g_base + seg], dmb[g_base + seg], dma[g_base + seg], dmb[g_base + seg] }; \
            float ds1_arr[4] = { dma[g_base + 2u + seg], dmb[g_base + 2u + seg], dma[g_base + 2u + seg], dmb[g_base + 2u + seg] }; \
            float32x4_t vd0 = vld1q_f32(ds0_arr), vd1 = vld1q_f32(ds1_arr); \
            for (uint32_t j = 0u; j < 8u; j++) { \
                fm[mp][j] = vfmaq_f32(fm[mp][j], vcvtq_f32_s32(as0[mp][j]), vd0); \
                fm[mp][j] = vfmaq_f32(fm[mp][j], vcvtq_f32_s32(as1[mp][j]), vd1); \
            } \
        } \
    } \
    for (uint32_t mp = 0u; mp < n_pairs; mp++) { \
        const uint32_t ma = mp << 1; \
        const uint32_t mb = ma + 1u; \
        for (uint32_t j = 0u; j < 8u; j++) { \
            float r0s = sw16[2u * j], r1s = sw16[2u * j + 1u]; \
            float sarr[4] = { r0s, r0s, r1s, r1s }; \
            float ro[4]; \
            vst1q_f32(ro, vmulq_f32(fm[mp][j], vld1q_f32(sarr))); \
            acc32[rb + 2u * j     ][ma] += ro[0]; \
            acc32[rb + 2u * j + 1u][ma] += ro[2]; \
            if (mb < M) { \
                acc32[rb + 2u * j     ][mb] += ro[1]; \
                acc32[rb + 2u * j + 1u][mb] += ro[3]; \
            } \
        } \
    } \
} while (0)
#endif

#if !defined(Q4_T2_ARM64_I8MM)
#define T2_FNTI8_BATCH_BODY_SDOT(K_VAL) do { \
    /* Multi-token batch (M>=2): share decoded in-register weights across all M tokens! */ \
    float32x4_t fm[Q4_T2_MAX_BATCH_K][8]; \
    for (uint32_t m = 0u; m < M; m++) \
        for (uint32_t j = 0u; j < 8u; j++) fm[m][j] = vdupq_n_f32(0.0f); \
    for (uint32_t seg = 0u; seg < 2u; seg++) { \
        int32x4_t am[Q4_T2_MAX_BATCH_K][8]; \
        for (uint32_t m = 0u; m < M; m++) \
            for (uint32_t j = 0u; j < 8u; j++) am[m][j] = vdupq_n_s32(0); \
        const uint32_t p_end = (seg + 1u) * 32u; \
        for (uint32_t p = seg * 32u; p < p_end; p += 2u) { \
            T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p, rb, w0, w1, w2, w3); \
            uint16x8_t qa0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qa1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qa2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qa3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
            T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p + 1u, rb, w0, w1, w2, w3); \
            uint16x8_t qb0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qb1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qb2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
            uint16x8_t qb3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
            int8x16_t q0 = vreinterpretq_s8_u16(vzip1q_u16(qa0, qb0)); \
            int8x16_t q1 = vreinterpretq_s8_u16(vzip2q_u16(qa0, qb0)); \
            int8x16_t q2 = vreinterpretq_s8_u16(vzip1q_u16(qa1, qb1)); \
            int8x16_t q3 = vreinterpretq_s8_u16(vzip2q_u16(qa1, qb1)); \
            int8x16_t q4 = vreinterpretq_s8_u16(vzip1q_u16(qa2, qb2)); \
            int8x16_t q5 = vreinterpretq_s8_u16(vzip2q_u16(qa2, qb2)); \
            int8x16_t q6 = vreinterpretq_s8_u16(vzip1q_u16(qa3, qb3)); \
            int8x16_t q7 = vreinterpretq_s8_u16(vzip2q_u16(qa3, qb3)); \
            for (uint32_t m = 0u; m < M; m++) { \
                const int8_t *xm = xq + (size_t)m * K + col_s0 + 2u * p; \
                uint32_t xw0, xw1; memcpy(&xw0, xm, 4u); memcpy(&xw1, xm + 128u, 4u); \
                int8x16_t vx = vreinterpretq_s8_u64(vdupq_n_u64((uint64_t)xw0 | ((uint64_t)xw1 << 32))); \
                am[m][0] = vdotq_s32(am[m][0], q0, vx); \
                am[m][1] = vdotq_s32(am[m][1], q1, vx); \
                am[m][2] = vdotq_s32(am[m][2], q2, vx); \
                am[m][3] = vdotq_s32(am[m][3], q3, vx); \
                am[m][4] = vdotq_s32(am[m][4], q4, vx); \
                am[m][5] = vdotq_s32(am[m][5], q5, vx); \
                am[m][6] = vdotq_s32(am[m][6], q6, vx); \
                am[m][7] = vdotq_s32(am[m][7], q7, vx); \
            } \
        } \
        for (uint32_t m = 0u; m < M; m++) { \
            const float *dm = xd + (size_t)m * ng64; \
            float ds0 = dm[g_base + seg], ds1 = dm[g_base + 2u + seg]; \
            float darr[4] = { ds0, ds1, ds0, ds1 }; \
            float32x4_t vd = vld1q_f32(darr); \
            for (uint32_t j = 0u; j < 8u; j++) fm[m][j] = vfmaq_f32(fm[m][j], vcvtq_f32_s32(am[m][j]), vd); \
        } \
    } \
    float32x4_t vs0 = vld1q_f32(sw16 +  0), vs1 = vld1q_f32(sw16 +  4); \
    float32x4_t vs2 = vld1q_f32(sw16 +  8), vs3 = vld1q_f32(sw16 + 12); \
    for (uint32_t m = 0u; m < M; m++) { \
        float ro[16]; \
        vst1q_f32(ro +  0, vmulq_f32(vpaddq_f32(fm[m][0], fm[m][1]), vs0)); \
        vst1q_f32(ro +  4, vmulq_f32(vpaddq_f32(fm[m][2], fm[m][3]), vs1)); \
        vst1q_f32(ro +  8, vmulq_f32(vpaddq_f32(fm[m][4], fm[m][5]), vs2)); \
        vst1q_f32(ro + 12, vmulq_f32(vpaddq_f32(fm[m][6], fm[m][7]), vs3)); \
        for (uint32_t i = 0u; i < 16u; i++) acc32[rb + i][m] += ro[i]; \
    } \
} while (0)
#endif

#if defined(Q4_T2_HAVE_I8MM_KERNELS)
#define T2_FNTI8_DEFINE_BATCH_I8MM_K(K_VAL) \
static Q4_T2_I8MM_FUNC_ATTR void t2_fnti8_batch_i8mm_k##K_VAL( \
        const uint8_t *hp, uint32_t rb, \
        const int8_t *xq, const float *xd, \
        uint32_t K, uint32_t ng64, \
        uint32_t col_s0, uint32_t g_base, \
        uint32_t M, const float sw16[16], \
        float acc32[32][Q4_T2_MAX_BATCH_K]) { \
    static const uint8_t k_idxa[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1}; \
    static const uint8_t k_idxb[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3}; \
    static const uint8_t k_bmsk[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128}; \
    const uint8x16_t _m0f  = vdupq_n_u8(0x0Fu); \
    const uint8x16_t _idxa = vld1q_u8(k_idxa); \
    const uint8x16_t _idxb = vld1q_u8(k_idxb); \
    const uint8x16_t _bmsk = vld1q_u8(k_bmsk); \
    (void)_idxa; (void)_idxb; (void)_bmsk; \
    const uint16x8_t m0 = vdupq_n_u16(0x9E37u), c0 = vdupq_n_u16(0x7F4Au); \
    const uint16x8_t m1 = vdupq_n_u16(0xC2B5u), c1 = vdupq_n_u16(0x517Du); \
    const uint16x8_t m2 = vdupq_n_u16(0x85EBu), c2 = vdupq_n_u16(0x27D5u); \
    const uint16x8_t m3 = vdupq_n_u16(0xB4C9u), c3 = vdupq_n_u16(0x369Bu); \
    const uint8_t *lo4 = hp; \
    const uint8_t *hi  = hp + 2048u; \
    const uint32_t pre = (16u + (K_VAL) - 1u) / (K_VAL); \
    uint16x8_t w0 = vdupq_n_u16(0u), w1 = vdupq_n_u16(0u); \
    uint16x8_t w2 = vdupq_n_u16(0u), w3 = vdupq_n_u16(0u); \
    for (uint32_t p = 64u - pre; p < 64u; p++) { \
        T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p, rb, w0, w1, w2, w3); \
    } \
    T2_FNTI8_BATCH_BODY_I8MM(K_VAL); \
}
#else
#define T2_FNTI8_DEFINE_BATCH_I8MM_K(K_VAL)
#endif

#if defined(Q4_T2_ARM64_I8MM)
#define T2_FNTI8_MAYBE_I8MM_DISPATCH(K_VAL) do { \
    if (M >= 2u) { \
        t2_fnti8_batch_i8mm_k##K_VAL(hp, rb, xq, xd, K, ng64, col_s0, g_base, M, sw16, acc32); \
        return; \
    } \
} while (0)
#define T2_FNTI8_BATCH_SDOT_FALLBACK(K_VAL) do { } while (0)
#elif defined(Q4_T2_ARM64_I8MM_RT)
#define T2_FNTI8_MAYBE_I8MM_DISPATCH(K_VAL) do { \
    if (M >= 2u && q4_arm64_has_i8mm()) { \
        t2_fnti8_batch_i8mm_k##K_VAL(hp, rb, xq, xd, K, ng64, col_s0, g_base, M, sw16, acc32); \
        return; \
    } \
} while (0)
#define T2_FNTI8_BATCH_SDOT_FALLBACK(K_VAL) T2_FNTI8_BATCH_BODY_SDOT(K_VAL)
#else
#define T2_FNTI8_MAYBE_I8MM_DISPATCH(K_VAL) do { } while (0)
#define T2_FNTI8_BATCH_SDOT_FALLBACK(K_VAL) T2_FNTI8_BATCH_BODY_SDOT(K_VAL)
#endif

#define T2_FNTI8_DEFINE_NEON_K(K_VAL) \
T2_FNTI8_DEFINE_BATCH_I8MM_K(K_VAL) \
static void t2_fnti8_half_gemm_neon_k##K_VAL(const uint8_t *hp, uint32_t rb, \
                                             const int8_t *xq, const float *xd, \
                                             uint32_t K, uint32_t ng64, \
                                             uint32_t col_s0, uint32_t g_base, \
                                             uint32_t M, const float sw16[16], \
                                             float acc32[32][Q4_T2_MAX_BATCH_K]) { \
    T2_FNTI8_MAYBE_I8MM_DISPATCH(K_VAL); \
    static const uint8_t k_idxa[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1}; \
    static const uint8_t k_idxb[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3}; \
    static const uint8_t k_bmsk[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128}; \
    const uint8x16_t _m0f  = vdupq_n_u8(0x0Fu); \
    const uint8x16_t _idxa = vld1q_u8(k_idxa); \
    const uint8x16_t _idxb = vld1q_u8(k_idxb); \
    const uint8x16_t _bmsk = vld1q_u8(k_bmsk); \
    (void)_idxa; (void)_idxb; (void)_bmsk; \
    const uint16x8_t m0 = vdupq_n_u16(0x9E37u), c0 = vdupq_n_u16(0x7F4Au); \
    const uint16x8_t m1 = vdupq_n_u16(0xC2B5u), c1 = vdupq_n_u16(0x517Du); \
    const uint16x8_t m2 = vdupq_n_u16(0x85EBu), c2 = vdupq_n_u16(0x27D5u); \
    const uint16x8_t m3 = vdupq_n_u16(0xB4C9u), c3 = vdupq_n_u16(0x369Bu); \
    const uint8_t *lo4 = hp; \
    const uint8_t *hi  = hp + 2048u; \
    const uint32_t pre = (16u + (K_VAL) - 1u) / (K_VAL); \
    uint16x8_t w0 = vdupq_n_u16(0u), w1 = vdupq_n_u16(0u); \
    uint16x8_t w2 = vdupq_n_u16(0u), w3 = vdupq_n_u16(0u); \
    for (uint32_t p = 64u - pre; p < 64u; p++) { \
        T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p, rb, w0, w1, w2, w3); \
    } \
    if (M == 1u) { \
        /* Hot K=1 decode: 100% in-register fused unpack -> vzip -> vdotq_s32 (0 stack/L1 bounce!) */ \
        const int8_t *xs0 = xq + col_s0; \
        const int8_t *xs1 = xs0 + 128u; \
        float32x4_t f0 = vdupq_n_f32(0.0f), f1 = vdupq_n_f32(0.0f); \
        float32x4_t f2 = vdupq_n_f32(0.0f), f3 = vdupq_n_f32(0.0f); \
        float32x4_t f4 = vdupq_n_f32(0.0f), f5 = vdupq_n_f32(0.0f); \
        float32x4_t f6 = vdupq_n_f32(0.0f), f7 = vdupq_n_f32(0.0f); \
        for (uint32_t seg = 0u; seg < 2u; seg++) { \
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0); \
            int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0); \
            int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0); \
            int32x4_t a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0); \
            const uint32_t p_end = (seg + 1u) * 32u; \
            for (uint32_t p = seg * 32u; p < p_end; p += 2u) { \
                if ((p & 6u) == 0u && p + 16u < 64u) t2_prefetch_strm(lo4 + (size_t)(p + 16u) * 32u); \
                T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p, rb, w0, w1, w2, w3); \
                uint16x8_t qa0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
                uint16x8_t qa1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
                uint16x8_t qa2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
                uint16x8_t qa3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
                T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p + 1u, rb, w0, w1, w2, w3); \
                uint16x8_t qb0 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3)); \
                uint16x8_t qb1 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3)); \
                uint16x8_t qb2 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3)); \
                uint16x8_t qb3 = vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3)); \
                uint32_t xw0, xw1; \
                memcpy(&xw0, xs0 + 2u * p, 4u); \
                memcpy(&xw1, xs1 + 2u * p, 4u); \
                uint64_t xpair = (uint64_t)xw0 | ((uint64_t)xw1 << 32); \
                int8x16_t vx = vreinterpretq_s8_u64(vdupq_n_u64(xpair)); \
                a0 = vdotq_s32(a0, vreinterpretq_s8_u16(vzip1q_u16(qa0, qb0)), vx); \
                a1 = vdotq_s32(a1, vreinterpretq_s8_u16(vzip2q_u16(qa0, qb0)), vx); \
                a2 = vdotq_s32(a2, vreinterpretq_s8_u16(vzip1q_u16(qa1, qb1)), vx); \
                a3 = vdotq_s32(a3, vreinterpretq_s8_u16(vzip2q_u16(qa1, qb1)), vx); \
                a4 = vdotq_s32(a4, vreinterpretq_s8_u16(vzip1q_u16(qa2, qb2)), vx); \
                a5 = vdotq_s32(a5, vreinterpretq_s8_u16(vzip2q_u16(qa2, qb2)), vx); \
                a6 = vdotq_s32(a6, vreinterpretq_s8_u16(vzip1q_u16(qa3, qb3)), vx); \
                a7 = vdotq_s32(a7, vreinterpretq_s8_u16(vzip2q_u16(qa3, qb3)), vx); \
            } \
            float ds0 = xd[g_base + seg], ds1 = xd[g_base + 2u + seg]; \
            float darr[4] = { ds0, ds1, ds0, ds1 }; \
            float32x4_t vd = vld1q_f32(darr); \
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(a0), vd); \
            f1 = vfmaq_f32(f1, vcvtq_f32_s32(a1), vd); \
            f2 = vfmaq_f32(f2, vcvtq_f32_s32(a2), vd); \
            f3 = vfmaq_f32(f3, vcvtq_f32_s32(a3), vd); \
            f4 = vfmaq_f32(f4, vcvtq_f32_s32(a4), vd); \
            f5 = vfmaq_f32(f5, vcvtq_f32_s32(a5), vd); \
            f6 = vfmaq_f32(f6, vcvtq_f32_s32(a6), vd); \
            f7 = vfmaq_f32(f7, vcvtq_f32_s32(a7), vd); \
        } \
        float32x4_t r0 = vmulq_f32(vpaddq_f32(f0, f1), vld1q_f32(sw16 +  0)); \
        float32x4_t r1 = vmulq_f32(vpaddq_f32(f2, f3), vld1q_f32(sw16 +  4)); \
        float32x4_t r2 = vmulq_f32(vpaddq_f32(f4, f5), vld1q_f32(sw16 +  8)); \
        float32x4_t r3 = vmulq_f32(vpaddq_f32(f6, f7), vld1q_f32(sw16 + 12)); \
        float ro[16]; \
        vst1q_f32(ro +  0, r0); vst1q_f32(ro +  4, r1); \
        vst1q_f32(ro +  8, r2); vst1q_f32(ro + 12, r3); \
        for (uint32_t i = 0u; i < 16u; i++) acc32[rb + i][0] += ro[i]; \
    } else { \
        T2_FNTI8_BATCH_SDOT_FALLBACK(K_VAL); \
    } \
} \
static void t2_fnti8_unpack16_neon_k##K_VAL(const uint8_t *hp, uint32_t rb, \
                                            int8_t *dst_base, uint32_t h_off) { \
    static const uint8_t k_idxa[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1}; \
    static const uint8_t k_idxb[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3}; \
    static const uint8_t k_bmsk[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128}; \
    const uint8x16_t _m0f  = vdupq_n_u8(0x0Fu); \
    const uint8x16_t _idxa = vld1q_u8(k_idxa); \
    const uint8x16_t _idxb = vld1q_u8(k_idxb); \
    const uint8x16_t _bmsk = vld1q_u8(k_bmsk); \
    (void)_idxa; (void)_idxb; (void)_bmsk; \
    const uint16x8_t m0 = vdupq_n_u16(0x9E37u), c0 = vdupq_n_u16(0x7F4Au); \
    const uint16x8_t m1 = vdupq_n_u16(0xC2B5u), c1 = vdupq_n_u16(0x517Du); \
    const uint16x8_t m2 = vdupq_n_u16(0x85EBu), c2 = vdupq_n_u16(0x27D5u); \
    const uint16x8_t m3 = vdupq_n_u16(0xB4C9u), c3 = vdupq_n_u16(0x369Bu); \
    const uint8_t *lo4 = hp; \
    const uint8_t *hi  = hp + 2048u; \
    const uint32_t pre = (16u + (K_VAL) - 1u) / (K_VAL); \
    uint16x8_t w0 = vdupq_n_u16(0u), w1 = vdupq_n_u16(0u); \
    uint16x8_t w2 = vdupq_n_u16(0u), w3 = vdupq_n_u16(0u); \
    for (uint32_t p = 64u - pre; p < 64u; p++) { \
        T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p, rb, w0, w1, w2, w3); \
    } \
    for (uint32_t p = 0u; p < 64u; p++) { \
        T2_FNTI8_ADVANCE16_NEON(K_VAL, lo4, hi, p, rb, w0, w1, w2, w3); \
        uint16_t pairs[32]; \
        vst1q_u16(pairs +  0, vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w0, m0,c0,m1,c1,m2,c2,m3,c3))); \
        vst1q_u16(pairs +  8, vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w1, m0,c0,m1,c1,m2,c2,m3,c3))); \
        vst1q_u16(pairs + 16, vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w2, m0,c0,m1,c1,m2,c2,m3,c3))); \
        vst1q_u16(pairs + 24, vreinterpretq_u16_s8(t2_fnti8_hash8_neon(w3, m0,c0,m1,c1,m2,c2,m3,c3))); \
        for (uint32_t dr = 0u; dr < 16u; dr++) { \
            int8_t *row_d = dst_base + (size_t)(rb + dr) * 512u + h_off; \
            memcpy(row_d + 2u * p,        &pairs[2u * dr + 0u], 2u); \
            memcpy(row_d + 128u + 2u * p, &pairs[2u * dr + 1u], 2u); \
        } \
    } \
}

T2_FNTI8_DEFINE_NEON_K(4)
T2_FNTI8_DEFINE_NEON_K(5)
T2_FNTI8_DEFINE_NEON_K(6)
T2_FNTI8_DEFINE_NEON_K(7)
T2_FNTI8_DEFINE_NEON_K(8)
#else
#define T2_FNTI8_DEFINE_SCALAR_K(K_VAL) \
static void t2_fnti8_half_gemm_scalar_k##K_VAL(const uint8_t *hp, uint32_t lr0, uint32_t lr1, \
                                               const int8_t *xq, const float *xd, \
                                               uint32_t K, uint32_t ng64, \
                                               uint32_t col_s0, uint32_t g_base, \
                                               uint32_t M, const float sw[32], \
                                               float acc32[32][Q4_T2_MAX_BATCH_K]) { \
    const uint8_t *lo4 = hp; \
    const uint8_t *hi  = hp + 2048u; \
    const uint32_t pre = (16u + (K_VAL) - 1u) / (K_VAL); \
    uint16_t w[64] = {0}; \
    for (uint32_t p = 64u - pre; p < 64u; p++) { \
        const uint8_t *lp = lo4 + p * 32u; \
        uint64_t hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0; \
        if ((K_VAL) > 4u) memcpy(&hb0, hi + (size_t)p * 8u, 8u); \
        if ((K_VAL) > 5u) memcpy(&hb1, hi + (size_t)(64u + p) * 8u, 8u); \
        if ((K_VAL) > 6u) memcpy(&hb2, hi + (size_t)(128u + p) * 8u, 8u); \
        if ((K_VAL) > 7u) memcpy(&hb3, hi + (size_t)(192u + p) * 8u, 8u); \
        for (uint32_t r = lr0; r < lr1; r++) { \
            uint32_t l0 = r * 2u, l1 = l0 + 1u; \
            uint8_t lb = lp[r]; \
            uint16_t s0 = (uint16_t)(lb & 0xFu), s1 = (uint16_t)(lb >> 4); \
            if ((K_VAL) > 4u) { s0 |= (uint16_t)(((hb0 >> l0) & 1ULL) << 4); s1 |= (uint16_t)(((hb0 >> l1) & 1ULL) << 4); } \
            if ((K_VAL) > 5u) { s0 |= (uint16_t)(((hb1 >> l0) & 1ULL) << 5); s1 |= (uint16_t)(((hb1 >> l1) & 1ULL) << 5); } \
            if ((K_VAL) > 6u) { s0 |= (uint16_t)(((hb2 >> l0) & 1ULL) << 6); s1 |= (uint16_t)(((hb2 >> l1) & 1ULL) << 6); } \
            if ((K_VAL) > 7u) { s0 |= (uint16_t)(((hb3 >> l0) & 1ULL) << 7); s1 |= (uint16_t)(((hb3 >> l1) & 1ULL) << 7); } \
            w[l0] = (uint16_t)((uint16_t)(w[l0] << (K_VAL)) | s0); \
            w[l1] = (uint16_t)((uint16_t)(w[l1] << (K_VAL)) | s1); \
        } \
    } \
    for (uint32_t seg = 0u; seg < 2u; seg++) { \
        int32_t d0[32][Q4_T2_MAX_BATCH_K], d1[32][Q4_T2_MAX_BATCH_K]; \
        for (uint32_t r = lr0; r < lr1; r++) \
            for (uint32_t m = 0u; m < M; m++) { d0[r][m] = 0; d1[r][m] = 0; } \
        for (uint32_t p = seg * 32u; p < (seg + 1u) * 32u; p++) { \
            const uint8_t *lp = lo4 + p * 32u; \
            uint64_t hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0; \
            if ((K_VAL) > 4u) memcpy(&hb0, hi + (size_t)p * 8u, 8u); \
            if ((K_VAL) > 5u) memcpy(&hb1, hi + (size_t)(64u + p) * 8u, 8u); \
            if ((K_VAL) > 6u) memcpy(&hb2, hi + (size_t)(128u + p) * 8u, 8u); \
            if ((K_VAL) > 7u) memcpy(&hb3, hi + (size_t)(192u + p) * 8u, 8u); \
            for (uint32_t r = lr0; r < lr1; r++) { \
                uint32_t l0 = r * 2u, l1 = l0 + 1u; \
                uint8_t lb = lp[r]; \
                uint16_t s0 = (uint16_t)(lb & 0xFu), s1 = (uint16_t)(lb >> 4); \
                if ((K_VAL) > 4u) { s0 |= (uint16_t)(((hb0 >> l0) & 1ULL) << 4); s1 |= (uint16_t)(((hb0 >> l1) & 1ULL) << 4); } \
                if ((K_VAL) > 5u) { s0 |= (uint16_t)(((hb1 >> l0) & 1ULL) << 5); s1 |= (uint16_t)(((hb1 >> l1) & 1ULL) << 5); } \
                if ((K_VAL) > 6u) { s0 |= (uint16_t)(((hb2 >> l0) & 1ULL) << 6); s1 |= (uint16_t)(((hb2 >> l1) & 1ULL) << 6); } \
                if ((K_VAL) > 7u) { s0 |= (uint16_t)(((hb3 >> l0) & 1ULL) << 7); s1 |= (uint16_t)(((hb3 >> l1) & 1ULL) << 7); } \
                w[l0] = (uint16_t)((uint16_t)(w[l0] << (K_VAL)) | s0); \
                w[l1] = (uint16_t)((uint16_t)(w[l1] << (K_VAL)) | s1); \
                int8_t a0, a1, b0, b1; \
                t2_fnti8_pair_scalar(w[l0], &a0, &a1); \
                t2_fnti8_pair_scalar(w[l1], &b0, &b1); \
                for (uint32_t m = 0u; m < M; m++) { \
                    const int8_t *xm = xq + (size_t)m * K + col_s0 + 2u * p; \
                    d0[r][m] += (int32_t)a0 * (int32_t)xm[0]   + (int32_t)a1 * (int32_t)xm[1]; \
                    d1[r][m] += (int32_t)b0 * (int32_t)xm[128] + (int32_t)b1 * (int32_t)xm[129]; \
                } \
            } \
        } \
        for (uint32_t r = lr0; r < lr1; r++) { \
            float sr = sw[r]; \
            for (uint32_t m = 0u; m < M; m++) { \
                const float *dm = xd + (size_t)m * ng64; \
                acc32[r][m] += ((float)d0[r][m] * dm[g_base + seg] + (float)d1[r][m] * dm[g_base + 2u + seg]) * sr; \
            } \
        } \
    } \
}
T2_FNTI8_DEFINE_SCALAR_K(4)
T2_FNTI8_DEFINE_SCALAR_K(5)
T2_FNTI8_DEFINE_SCALAR_K(6)
T2_FNTI8_DEFINE_SCALAR_K(7)
T2_FNTI8_DEFINE_SCALAR_K(8)
#endif

int q4_tier2_fnti8_unpack_tile32_s8(uint32_t k, const uint8_t *tile, int8_t *out_32x512) {
    if (k < 4u || k > 8u || !tile || !out_32x512) return -1;
    const size_t half_b = (size_t)512u * k;
    for (uint32_t h = 0u; h < 2u; h++) {
        const uint8_t *hp = tile + h * half_b;
#if defined(Q4_T2_ARM64_NEON)
        for (uint32_t rb = 0u; rb < 32u; rb += 16u) {
            switch (k) {
                case 4u: t2_fnti8_unpack16_neon_k4(hp, rb, out_32x512, h * 256u); break;
                case 5u: t2_fnti8_unpack16_neon_k5(hp, rb, out_32x512, h * 256u); break;
                case 6u: t2_fnti8_unpack16_neon_k6(hp, rb, out_32x512, h * 256u); break;
                case 7u: t2_fnti8_unpack16_neon_k7(hp, rb, out_32x512, h * 256u); break;
                case 8u: t2_fnti8_unpack16_neon_k8(hp, rb, out_32x512, h * 256u); break;
                default: return -1;
            }
        }
#else
        const uint8_t *lo4 = hp, *hi = hp + 2048u;
        const uint32_t pre = (16u + k - 1u) / k;
        uint16_t w[64] = {0};
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            uint32_t t0 = (pass == 0u) ? (64u - pre) : 0u;
            for (uint32_t p = t0; p < 64u; p++) {
                const uint8_t *lp = lo4 + p * 32u;
                for (uint32_t lane = 0u; lane < 64u; lane++) {
                    uint16_t sym = (uint16_t)((lp[lane >> 1] >> ((lane & 1u) * 4u)) & 0xFu);
                    for (uint32_t b = 0u; b < k - 4u; b++) {
                        uint8_t hb = hi[(size_t)(b * 64u + p) * 8u + (lane >> 3)];
                        sym |= (uint16_t)(((hb >> (lane & 7u)) & 1u) << (4u + b));
                    }
                    w[lane] = (uint16_t)((uint16_t)(w[lane] << k) | sym);
                    if (pass == 1u) {
                        int8_t o0, o1;
                        t2_fnti8_pair_scalar(w[lane], &o0, &o1);
                        int8_t *dst = out_32x512 + (size_t)(lane >> 1) * 512u
                                    + (size_t)(h * 2u + (lane & 1u)) * 128u + 2u * p;
                        dst[0] = o0; dst[1] = o1;
                    }
                }
            }
        }
#endif
    }
    return 0;
}

static void t2_trellis32_gemm_rows(uint16_t qt, const uint8_t *base, uint32_t K,
                                   const int8_t *xq, const float *xd,
                                   uint32_t M, uint32_t r0, uint32_t r1,
                                   float *out, uint32_t out_stride) {
    if (r0 >= r1) return;
    const uint32_t k      = t2_fnti8_k(qt);
    const size_t   half_b = (size_t)512u * k;
    const size_t   t512_b = t2_trellis32_tile_bytes(k);
    const uint32_t ncb    = K >> 9;
    const uint32_t ng64   = K >> 6;
    const uint32_t rt0    = r0 >> 5;
    const uint32_t rt1    = (r1 - 1u) >> 5;

    for (uint32_t rt = rt0; rt <= rt1; rt++) {
        const uint32_t lr0 = (rt * 32u < r0) ? (r0 & 31u) : 0u;
        const uint32_t lr1 = ((rt + 1u) * 32u > r1) ? (((r1 - 1u) & 31u) + 1u) : 32u;
        float acc[32][Q4_T2_MAX_BATCH_K];
        for (uint32_t r = 0u; r < 32u; r++) {
            for (uint32_t m = 0u; m < M; m++) acc[r][m] = 0.0f;
        }
        for (uint32_t cb = 0u; cb < ncb; cb++) {
            const uint8_t *tile = base + ((size_t)rt * ncb + cb) * t512_b;
            if (cb + 1u < ncb || rt + 1u <= rt1) t2_prefetch_strm(tile + t512_b);

            const uint8_t *sc_ptr = tile + 2u * half_b;
            float sw[32];
#if defined(Q4_T2_ARM64_NEON)
            for (uint32_t r = 0u; r < 32u; r += 4u) vst1q_f32(sw + r, t2_ld_f16x4_f32(sc_ptr + 2u * r));
#else
            for (uint32_t r = lr0; r < lr1; r++) sw[r] = t2_f16_to_f32(t2_rd_u16(sc_ptr + 2u * r));
#endif
            for (uint32_t h = 0u; h < 2u; h++) {
                const uint8_t *hp = tile + h * half_b;
                const uint32_t col_s0 = (cb << 9) + h * 256u;
                const uint32_t g_base = (cb << 3) + h * 4u;
#if defined(Q4_T2_ARM64_NEON)
                for (uint32_t rb = (lr0 & ~15u); rb < lr1; rb += 16u) {
                    switch (k) {
                        case 4u: t2_fnti8_half_gemm_neon_k4(hp, rb, xq, xd, K, ng64, col_s0, g_base, M, sw + rb, acc); break;
                        case 5u: t2_fnti8_half_gemm_neon_k5(hp, rb, xq, xd, K, ng64, col_s0, g_base, M, sw + rb, acc); break;
                        case 6u: t2_fnti8_half_gemm_neon_k6(hp, rb, xq, xd, K, ng64, col_s0, g_base, M, sw + rb, acc); break;
                        case 7u: t2_fnti8_half_gemm_neon_k7(hp, rb, xq, xd, K, ng64, col_s0, g_base, M, sw + rb, acc); break;
                        case 8u: t2_fnti8_half_gemm_neon_k8(hp, rb, xq, xd, K, ng64, col_s0, g_base, M, sw + rb, acc); break;
                        default: break;
                    }
                }
#else
                switch (k) {
                    case 4u: t2_fnti8_half_gemm_scalar_k4(hp, lr0, lr1, xq, xd, K, ng64, col_s0, g_base, M, sw, acc); break;
                    case 5u: t2_fnti8_half_gemm_scalar_k5(hp, lr0, lr1, xq, xd, K, ng64, col_s0, g_base, M, sw, acc); break;
                    case 6u: t2_fnti8_half_gemm_scalar_k6(hp, lr0, lr1, xq, xd, K, ng64, col_s0, g_base, M, sw, acc); break;
                    case 7u: t2_fnti8_half_gemm_scalar_k7(hp, lr0, lr1, xq, xd, K, ng64, col_s0, g_base, M, sw, acc); break;
                    case 8u: t2_fnti8_half_gemm_scalar_k8(hp, lr0, lr1, xq, xd, K, ng64, col_s0, g_base, M, sw, acc); break;
                    default: break;
                }
#endif
            }
        }
        for (uint32_t r = lr0; r < lr1; r++) {
            uint32_t grow = rt * 32u + r;
            for (uint32_t m = 0u; m < M; m++) {
                out[(size_t)m * out_stride + grow] = acc[r][m];
            }
        }
    }
}

/* =========================================================================
 * Native Q4_LAYOUT_HVX_TILE32 Matrix-Vector / Small-Batch GEMM
 * ZERO scalar unpack loops, ZERO stack spills, ZERO inner-loop bias sub!
 * Mid-riser exact identity: dot(2*q - c, xq) = 2 * dot(q, xq) - c * sum(xq).
 * All q in [0..63] fit strictly in signed int8 [0..127] for vdotq_s32.
 * ========================================================================= */
#if defined(Q4_T2_HAVE_I8MM_KERNELS)
/* Isolated ARMv8.4 i8mm SMMLA 2-row x 2-token TILE32 dispatcher (W4/Q8/W3/W2/W6).
 * Returns the first unconsumed row (r1 if even span, r1-1 if odd tail). */
static Q4_T2_I8MM_FUNC_ATTR uint32_t t2_tile32_gemm_rows_i8mm(
        uint16_t qt, const uint8_t *base, size_t tbytes, uint32_t K, uint32_t ng,
        const int8_t *xq, const float *xd, const int32_t *xsum,
        uint32_t M, uint32_t r0, uint32_t r1,
        float *out, uint32_t out_stride) {
    uint32_t row = r0;
    const uint32_t n_pairs = (M + 1u) >> 1;

    if (qt == Q4_QT_HVX_W4_G64) {
        const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
        for (; row + 1u < r1; row += 2u) {
            const uint8_t *t0  = base + (size_t)(row >> 5) * tbytes;
            const uint32_t rr0 = row & 31u;
            const uint8_t *qr0 = t0 + (size_t)rr0 * (K >> 1);
            const uint8_t *sr0 = t0 + (size_t)16u * K + (size_t)rr0 * ng * 2u;
            const uint8_t *t1  = base + (size_t)((row + 1u) >> 5) * tbytes;
            const uint32_t rr1 = (row + 1u) & 31u;
            const uint8_t *qr1 = t1 + (size_t)rr1 * (K >> 1);
            const uint8_t *sr1 = t1 + (size_t)16u * K + (size_t)rr1 * ng * 2u;
            if (row + 2u < r1 && rr1 < 31u) t2_prefetch_strm(qr1 + (K >> 1));
            float32x4_t facc[(Q4_T2_MAX_BATCH_K + 1u) >> 1];
            for (uint32_t mp = 0u; mp < n_pairs; mp++) facc[mp] = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < K; c += 256u) {
                const uint8_t *b0 = qr0 + (c >> 1), *b1 = qr1 + (c >> 1);
                const uint32_t g0 = c >> 6;
                if (c + 256u < K) { t2_prefetch_strm(b0 + 256); t2_prefetch_strm(b1 + 256); }
                float sw0[4], sw1[4];
                vst1q_f32(sw0, t2_ld_f16x4_f32(sr0 + 2u * g0));
                vst1q_f32(sw1, t2_ld_f16x4_f32(sr1 + 2u * g0));
                for (uint32_t h = 0u; h < 2u; h++) {
                    const uint32_t boff = h * 64u;
                    uint8x16_t a0 = vld1q_u8(b0 + boff +  0), a1 = vld1q_u8(b0 + boff + 16);
                    uint8x16_t a2 = vld1q_u8(b0 + boff + 32), a3 = vld1q_u8(b0 + boff + 48);
                    uint8x16_t e0 = vld1q_u8(b1 + boff +  0), e1 = vld1q_u8(b1 + boff + 16);
                    uint8x16_t e2 = vld1q_u8(b1 + boff + 32), e3 = vld1q_u8(b1 + boff + 48);
                    int8x16_t wp[8];
                    t2_i8mm_pack64_2row(
                        vreinterpretq_s8_u8(vandq_u8(a0, m0f)), vreinterpretq_s8_u8(vandq_u8(a1, m0f)),
                        vreinterpretq_s8_u8(vandq_u8(a2, m0f)), vreinterpretq_s8_u8(vandq_u8(a3, m0f)),
                        vreinterpretq_s8_u8(vandq_u8(e0, m0f)), vreinterpretq_s8_u8(vandq_u8(e1, m0f)),
                        vreinterpretq_s8_u8(vandq_u8(e2, m0f)), vreinterpretq_s8_u8(vandq_u8(e3, m0f)), wp);
                    t2_i8mm_accum_midriser_g64(wp, xq, xd, xsum, K, ng, c + h * 64u, g0 + h,
                                               sw0[h], sw1[h], 15, M, n_pairs, facc);
                    t2_i8mm_pack64_2row(
                        vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(a2, 4)), vreinterpretq_s8_u8(vshrq_n_u8(a3, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(e0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(e1, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(e2, 4)), vreinterpretq_s8_u8(vshrq_n_u8(e3, 4)), wp);
                    t2_i8mm_accum_midriser_g64(wp, xq, xd, xsum, K, ng, c + (h + 2u) * 64u, g0 + h + 2u,
                                               sw0[h + 2u], sw1[h + 2u], 15, M, n_pairs, facc);
                }
            }
            t2_i8mm_store_2row(facc, M, n_pairs, row, out, out_stride);
        }
        return row;
    }

    if (qt == Q4_QT_HVX_Q8_G64) {
        for (; row + 1u < r1; row += 2u) {
            const uint8_t *t0  = base + (size_t)(row >> 5) * tbytes;
            const uint32_t rr0 = row & 31u;
            const int8_t  *qr0 = (const int8_t *)(t0 + (size_t)rr0 * K);
            const uint8_t *sr0 = t0 + (size_t)32u * K + (size_t)rr0 * ng * 2u;
            const uint8_t *t1  = base + (size_t)((row + 1u) >> 5) * tbytes;
            const uint32_t rr1 = (row + 1u) & 31u;
            const int8_t  *qr1 = (const int8_t *)(t1 + (size_t)rr1 * K);
            const uint8_t *sr1 = t1 + (size_t)32u * K + (size_t)rr1 * ng * 2u;
            if (row + 2u < r1 && rr1 < 31u) t2_prefetch_strm(qr1 + K);
            float32x4_t facc[(Q4_T2_MAX_BATCH_K + 1u) >> 1];
            for (uint32_t mp = 0u; mp < n_pairs; mp++) facc[mp] = vdupq_n_f32(0.0f);
            for (uint32_t g = 0u; g < ng; g++) {
                const int8_t *wg0 = qr0 + (size_t)g * 64u;
                const int8_t *wg1 = qr1 + (size_t)g * 64u;
                if (g + 2u < ng) { t2_prefetch_strm(wg0 + 128); t2_prefetch_strm(wg1 + 128); }
                const float sw0 = t2_f16_to_f32(t2_rd_u16(sr0 + 2u * g));
                const float sw1 = t2_f16_to_f32(t2_rd_u16(sr1 + 2u * g));
                int8x16_t wp[8];
                t2_i8mm_pack64_2row(
                    vld1q_s8(wg0 +  0), vld1q_s8(wg0 + 16), vld1q_s8(wg0 + 32), vld1q_s8(wg0 + 48),
                    vld1q_s8(wg1 +  0), vld1q_s8(wg1 + 16), vld1q_s8(wg1 + 32), vld1q_s8(wg1 + 48), wp);
                for (uint32_t mp = 0u; mp < n_pairs; mp++) {
                    const uint32_t ma = mp << 1;
                    const uint32_t mb = (ma + 1u < M) ? (ma + 1u) : ma;
                    int32x4_t dv = t2_i8mm_dot64_packed(
                        wp,
                        xq + (size_t)ma * K + (size_t)g * 64u,
                        xq + (size_t)mb * K + (size_t)g * 64u);
                    const float dma = xd[(size_t)ma * ng + g];
                    const float dmb = xd[(size_t)mb * ng + g];
                    float scv[4] = { sw0 * dma, sw0 * dmb, sw1 * dma, sw1 * dmb };
                    facc[mp] = vfmaq_f32(facc[mp], vcvtq_f32_s32(dv), vld1q_f32(scv));
                }
            }
            t2_i8mm_store_2row(facc, M, n_pairs, row, out, out_stride);
        }
        return row;
    }

    if (qt == Q4_QT_HVX_W3_G64) {
        const uint8x16_t m03 = vdupq_n_u8(0x03u);
        const uint8x16_t m01 = vdupq_n_u8(0x01u);
        for (; row + 1u < r1; row += 2u) {
            const uint8_t *t0  = base + (size_t)(row >> 5) * tbytes;
            const uint32_t rr0 = row & 31u;
            const uint8_t *lo0 = t0 + (size_t)rr0 * (K >> 2);
            const uint8_t *hi0 = t0 + (size_t)8u * K + (size_t)(rr0 >> 1) * (K >> 2);
            const uint32_t hb0 = (rr0 & 1u) * 4u;
            const uint8_t *sr0 = t0 + (size_t)12u * K + (size_t)rr0 * ng * 2u;
            const uint8_t *t1  = base + (size_t)((row + 1u) >> 5) * tbytes;
            const uint32_t rr1 = (row + 1u) & 31u;
            const uint8_t *lo1 = t1 + (size_t)rr1 * (K >> 2);
            const uint8_t *hi1 = t1 + (size_t)8u * K + (size_t)(rr1 >> 1) * (K >> 2);
            const uint32_t hb1 = (rr1 & 1u) * 4u;
            const uint8_t *sr1 = t1 + (size_t)12u * K + (size_t)rr1 * ng * 2u;
            const int share_hi = (hi0 == hi1);
            if (row + 2u < r1 && rr1 < 31u) t2_prefetch_strm(lo1 + (K >> 2));
            float32x4_t facc[(Q4_T2_MAX_BATCH_K + 1u) >> 1];
            for (uint32_t mp = 0u; mp < n_pairs; mp++) facc[mp] = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < K; c += 512u) {
                const uint8_t *blo0 = lo0 + (c >> 2), *bhi0 = hi0 + (c >> 2);
                const uint8_t *blo1 = lo1 + (c >> 2), *bhi1 = hi1 + (c >> 2);
                if (c + 512u < K) { t2_prefetch_strm(blo0 + 256); t2_prefetch_strm(blo1 + 256); }
                const uint32_t gb = c >> 6;
                for (uint32_t sub = 0u; sub < 2u; sub++) {
                    const uint32_t soff = sub * 64u;
                    uint8x16_t l0[4], l1[4], h0[4], h1[4];
                    for (uint32_t k = 0u; k < 4u; k++) {
                        l0[k] = vld1q_u8(blo0 + soff + k * 16u);
                        l1[k] = vld1q_u8(blo1 + soff + k * 16u);
                        uint8x16_t raw0 = vld1q_u8(bhi0 + soff + k * 16u);
                        uint8x16_t raw1 = share_hi ? raw0 : vld1q_u8(bhi1 + soff + k * 16u);
                        h0[k] = hb0 ? vshrq_n_u8(raw0, 4) : raw0;
                        h1[k] = hb1 ? vshrq_n_u8(raw1, 4) : raw1;
                    }
                    for (uint32_t seg = 0u; seg < 4u; seg++) {
                        int8x16_t w0[4], w1[4], wp[8];
                        for (uint32_t k = 0u; k < 4u; k++) {
                            w0[k] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0[k], m03), vshlq_n_u8(vandq_u8(h0[k], m01), 2)));
                            w1[k] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1[k], m03), vshlq_n_u8(vandq_u8(h1[k], m01), 2)));
                        }
                        t2_i8mm_pack64_2row(w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], wp);
                        uint32_t g = gb + seg * 2u + sub;
                        float s0 = t2_f16_to_f32(t2_rd_u16(sr0 + 2u * g));
                        float s1 = t2_f16_to_f32(t2_rd_u16(sr1 + 2u * g));
                        t2_i8mm_accum_midriser_g64(wp, xq, xd, xsum, K, ng,
                                                   c + seg * 128u + soff, g,
                                                   s0, s1, 7, M, n_pairs, facc);
                        if (seg < 3u) {
                            for (uint32_t k = 0u; k < 4u; k++) {
                                l0[k] = vshrq_n_u8(l0[k], 2); l1[k] = vshrq_n_u8(l1[k], 2);
                                h0[k] = vshrq_n_u8(h0[k], 1); h1[k] = vshrq_n_u8(h1[k], 1);
                            }
                        }
                    }
                }
            }
            t2_i8mm_store_2row(facc, M, n_pairs, row, out, out_stride);
        }
        return row;
    }

    if (qt == Q4_QT_HVX_W2_G64) {
        const uint8x16_t m03 = vdupq_n_u8(0x03u);
        for (; row + 1u < r1; row += 2u) {
            const uint8_t *t0  = base + (size_t)(row >> 5) * tbytes;
            const uint32_t rr0 = row & 31u;
            const uint8_t *qr0 = t0 + (size_t)rr0 * (K >> 2);
            const uint8_t *sr0 = t0 + (size_t)8u * K + (size_t)rr0 * ng * 2u;
            const uint8_t *t1  = base + (size_t)((row + 1u) >> 5) * tbytes;
            const uint32_t rr1 = (row + 1u) & 31u;
            const uint8_t *qr1 = t1 + (size_t)rr1 * (K >> 2);
            const uint8_t *sr1 = t1 + (size_t)8u * K + (size_t)rr1 * ng * 2u;
            if (row + 2u < r1 && rr1 < 31u) t2_prefetch_strm(qr1 + (K >> 2));
            float32x4_t facc[(Q4_T2_MAX_BATCH_K + 1u) >> 1];
            for (uint32_t mp = 0u; mp < n_pairs; mp++) facc[mp] = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < K; c += 512u) {
                const uint8_t *b0 = qr0 + (c >> 2), *b1 = qr1 + (c >> 2);
                if (c + 512u < K) { t2_prefetch_strm(b0 + 256); t2_prefetch_strm(b1 + 256); }
                const uint32_t gb = c >> 6;
                for (uint32_t sub = 0u; sub < 2u; sub++) {
                    const uint32_t soff = sub * 64u;
                    uint8x16_t l0[4], l1[4];
                    for (uint32_t k = 0u; k < 4u; k++) {
                        l0[k] = vld1q_u8(b0 + soff + k * 16u);
                        l1[k] = vld1q_u8(b1 + soff + k * 16u);
                    }
                    for (uint32_t seg = 0u; seg < 4u; seg++) {
                        int8x16_t wp[8];
                        t2_i8mm_pack64_2row(
                            vreinterpretq_s8_u8(vandq_u8(l0[0], m03)), vreinterpretq_s8_u8(vandq_u8(l0[1], m03)),
                            vreinterpretq_s8_u8(vandq_u8(l0[2], m03)), vreinterpretq_s8_u8(vandq_u8(l0[3], m03)),
                            vreinterpretq_s8_u8(vandq_u8(l1[0], m03)), vreinterpretq_s8_u8(vandq_u8(l1[1], m03)),
                            vreinterpretq_s8_u8(vandq_u8(l1[2], m03)), vreinterpretq_s8_u8(vandq_u8(l1[3], m03)), wp);
                        uint32_t g = gb + seg * 2u + sub;
                        float s0 = t2_f16_to_f32(t2_rd_u16(sr0 + 2u * g));
                        float s1 = t2_f16_to_f32(t2_rd_u16(sr1 + 2u * g));
                        t2_i8mm_accum_midriser_g64(wp, xq, xd, xsum, K, ng,
                                                   c + seg * 128u + soff, g,
                                                   s0, s1, 3, M, n_pairs, facc);
                        if (seg < 3u) {
                            for (uint32_t k = 0u; k < 4u; k++) {
                                l0[k] = vshrq_n_u8(l0[k], 2); l1[k] = vshrq_n_u8(l1[k], 2);
                            }
                        }
                    }
                }
            }
            t2_i8mm_store_2row(facc, M, n_pairs, row, out, out_stride);
        }
        return row;
    }

    if (qt == Q4_QT_HVX_W6_G64) {
        const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t m03 = vdupq_n_u8(0x03u);
        for (; row + 1u < r1; row += 2u) {
            const uint8_t *t0  = base + (size_t)(row >> 5) * tbytes;
            const uint32_t rr0 = row & 31u;
            const uint8_t *l40 = t0 + (size_t)rr0 * (K >> 1);
            const uint8_t *h20 = t0 + (size_t)16u * K + (size_t)rr0 * (K >> 2);
            const uint8_t *sr0 = t0 + (size_t)24u * K + (size_t)rr0 * ng * 2u;
            const uint8_t *t1  = base + (size_t)((row + 1u) >> 5) * tbytes;
            const uint32_t rr1 = (row + 1u) & 31u;
            const uint8_t *l41 = t1 + (size_t)rr1 * (K >> 1);
            const uint8_t *h21 = t1 + (size_t)16u * K + (size_t)rr1 * (K >> 2);
            const uint8_t *sr1 = t1 + (size_t)24u * K + (size_t)rr1 * ng * 2u;
            if (row + 2u < r1 && rr1 < 31u) t2_prefetch_strm(l41 + (K >> 1));
            float32x4_t facc[(Q4_T2_MAX_BATCH_K + 1u) >> 1];
            for (uint32_t mp = 0u; mp < n_pairs; mp++) facc[mp] = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < K; c += 512u) {
                const uint8_t *bh0 = h20 + (c >> 2), *bh1 = h21 + (c >> 2);
                if (c + 512u < K) { t2_prefetch_strm(l40 + (c >> 1) + 256); t2_prefetch_strm(l41 + (c >> 1) + 256); }
                const uint32_t gb = c >> 6;
                for (uint32_t sub = 0u; sub < 2u; sub++) {
                    const uint32_t soff = sub * 64u;
                    uint8x16_t hv0[4], hv1[4];
                    for (uint32_t k = 0u; k < 4u; k++) {
                        hv0[k] = vld1q_u8(bh0 + soff + k * 16u);
                        hv1[k] = vld1q_u8(bh1 + soff + k * 16u);
                    }
                    for (uint32_t half = 0u; half < 2u; half++) {
                        const uint8_t *bl0 = l40 + ((c + half * 256u) >> 1) + soff;
                        const uint8_t *bl1 = l41 + ((c + half * 256u) >> 1) + soff;
                        uint8x16_t bv0[4], bv1[4];
                        for (uint32_t k = 0u; k < 4u; k++) {
                            bv0[k] = vld1q_u8(bl0 + k * 16u);
                            bv1[k] = vld1q_u8(bl1 + k * 16u);
                        }
                        for (uint32_t nib = 0u; nib < 2u; nib++) {
                            uint32_t seg = half * 2u + nib;
                            int8x16_t w0[4], w1[4], wp[8];
                            for (uint32_t k = 0u; k < 4u; k++) {
                                uint8x16_t n0 = nib ? vshrq_n_u8(bv0[k], 4) : vandq_u8(bv0[k], m0f);
                                uint8x16_t n1 = nib ? vshrq_n_u8(bv1[k], 4) : vandq_u8(bv1[k], m0f);
                                w0[k] = vreinterpretq_s8_u8(vorrq_u8(n0, vshlq_n_u8(vandq_u8(hv0[k], m03), 4)));
                                w1[k] = vreinterpretq_s8_u8(vorrq_u8(n1, vshlq_n_u8(vandq_u8(hv1[k], m03), 4)));
                            }
                            t2_i8mm_pack64_2row(w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], wp);
                            uint32_t g = gb + seg * 2u + sub;
                            float s0 = t2_f16_to_f32(t2_rd_u16(sr0 + 2u * g));
                            float s1 = t2_f16_to_f32(t2_rd_u16(sr1 + 2u * g));
                            t2_i8mm_accum_midriser_g64(wp, xq, xd, xsum, K, ng,
                                                       c + seg * 128u + soff, g,
                                                       s0, s1, 63, M, n_pairs, facc);
                            if (seg < 3u) {
                                for (uint32_t k = 0u; k < 4u; k++) {
                                    hv0[k] = vshrq_n_u8(hv0[k], 2); hv1[k] = vshrq_n_u8(hv1[k], 2);
                                }
                            }
                        }
                    }
                }
            }
            t2_i8mm_store_2row(facc, M, n_pairs, row, out, out_stride);
        }
        return row;
    }

    return row;
}
#endif

static void t2_tile32_gemm_rows(uint16_t qt, const uint8_t *base, uint32_t K,
                                const int8_t *xq, const float *xd, const int32_t *xsum,
                                uint32_t M, uint32_t r0, uint32_t r1,
                                float *out, uint32_t out_stride) {
    const size_t   tbytes = t2_tile32_bytes(qt, K);
    const uint32_t ng     = K >> 6;
    uint32_t row = r0;
#if defined(Q4_T2_ARM64_I8MM)
    if (M >= 2u && r0 + 1u < r1) {
        row = t2_tile32_gemm_rows_i8mm(qt, base, tbytes, K, ng, xq, xd, xsum, M, r0, r1, out, out_stride);
        if (row >= r1) return;
    }
#elif defined(Q4_T2_ARM64_I8MM_RT)
    if (M >= 2u && r0 + 1u < r1 && q4_arm64_has_i8mm()) {
        row = t2_tile32_gemm_rows_i8mm(qt, base, tbytes, K, ng, xq, xd, xsum, M, r0, r1, out, out_stride);
        if (row >= r1) return;
    }
#endif

    if (qt == Q4_QT_HVX_W4_G64) {
#if defined(Q4_T2_ARM64_DOTPROD)
        const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
#endif
        for (; row < r1; row++) {
            const uint8_t *tile = base + (size_t)(row >> 5) * tbytes;
            const uint32_t r    = row & 31u;
            const uint8_t *qr   = tile + (size_t)r * (K >> 1);
            const uint8_t *sr   = tile + (size_t)16u * K + (size_t)r * ng * 2u;
            if (row + 1u < r1 && r < 31u) t2_prefetch_strm(qr + (K >> 1));
            float acc[Q4_T2_MAX_BATCH_K];
            for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

            for (uint32_t c = 0; c < K; c += 256u) {
                const uint8_t *blk = qr + (c >> 1);
                const uint32_t g0  = c >> 6;
                if (c + 256u < K) t2_prefetch_strm(blk + 256);
#if defined(Q4_T2_ARM64_DOTPROD)
                float32x4_t wsv = t2_ld_f16x4_f32(sr + 2u * g0);
                uint8x16_t a0 = vld1q_u8(blk +  0), a1 = vld1q_u8(blk + 16);
                uint8x16_t a2 = vld1q_u8(blk + 32), a3 = vld1q_u8(blk + 48);
                uint8x16_t b0 = vld1q_u8(blk + 64), b1 = vld1q_u8(blk + 80);
                uint8x16_t b2 = vld1q_u8(blk + 96), b3 = vld1q_u8(blk + 112);

                int8x16_t g0_0 = vreinterpretq_s8_u8(vandq_u8(a0, m0f));
                int8x16_t g0_1 = vreinterpretq_s8_u8(vandq_u8(a1, m0f));
                int8x16_t g0_2 = vreinterpretq_s8_u8(vandq_u8(a2, m0f));
                int8x16_t g0_3 = vreinterpretq_s8_u8(vandq_u8(a3, m0f));
                int8x16_t g1_0 = vreinterpretq_s8_u8(vandq_u8(b0, m0f));
                int8x16_t g1_1 = vreinterpretq_s8_u8(vandq_u8(b1, m0f));
                int8x16_t g1_2 = vreinterpretq_s8_u8(vandq_u8(b2, m0f));
                int8x16_t g1_3 = vreinterpretq_s8_u8(vandq_u8(b3, m0f));
                int8x16_t g2_0 = vreinterpretq_s8_u8(vshrq_n_u8(a0, 4));
                int8x16_t g2_1 = vreinterpretq_s8_u8(vshrq_n_u8(a1, 4));
                int8x16_t g2_2 = vreinterpretq_s8_u8(vshrq_n_u8(a2, 4));
                int8x16_t g2_3 = vreinterpretq_s8_u8(vshrq_n_u8(a3, 4));
                int8x16_t g3_0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
                int8x16_t g3_1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
                int8x16_t g3_2 = vreinterpretq_s8_u8(vshrq_n_u8(b2, 4));
                int8x16_t g3_3 = vreinterpretq_s8_u8(vshrq_n_u8(b3, 4));

                for (uint32_t m = 0; m < M; m++) {
                    const int8_t  *xm = xq   + (size_t)m * K + c;
                    const float   *dm = xd   + (size_t)m * ng + g0;
                    const int32_t *sm = xsum + (size_t)m * ng + g0;
                    int32x4_t d0 = t2_dot64_reg(g0_0, g0_1, g0_2, g0_3, xm +   0);
                    int32x4_t d1 = t2_dot64_reg(g1_0, g1_1, g1_2, g1_3, xm +  64);
                    int32x4_t d2 = t2_dot64_reg(g2_0, g2_1, g2_2, g2_3, xm + 128);
                    int32x4_t d3 = t2_dot64_reg(g3_0, g3_1, g3_2, g3_3, xm + 192);
                    int32x4_t dv = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    int32x4_t mr = vsubq_s32(vshlq_n_s32(dv, 1), vmulq_n_s32(vld1q_s32(sm), 15));
                    float32x4_t sc = vmulq_f32(wsv, vld1q_f32(dm));
                    acc[m] += vaddvq_f32(vmulq_f32(vcvtq_f32_s32(mr), sc));
                }
#else
                float s0 = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 0u)));
                float s1 = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                float s2 = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 2u)));
                float s3 = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 3u)));
                for (uint32_t m = 0; m < M; m++) {
                    const int8_t  *xm = xq   + (size_t)m * K + c;
                    const float   *dm = xd   + (size_t)m * ng + g0;
                    const int32_t *sm = xsum + (size_t)m * ng + g0;
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (uint32_t i = 0; i < 64u; i++) {
                        uint8_t u0 = blk[i], u1 = blk[i + 64u];
                        d0 += (int32_t)(u0 & 0x0Fu) * (int32_t)xm[i];
                        d1 += (int32_t)(u1 & 0x0Fu) * (int32_t)xm[i + 64u];
                        d2 += (int32_t)(u0 >> 4)    * (int32_t)xm[i + 128u];
                        d3 += (int32_t)(u1 >> 4)    * (int32_t)xm[i + 192u];
                    }
                    acc[m] += (float)(2 * d0 - 15 * sm[0]) * (s0 * dm[0])
                            + (float)(2 * d1 - 15 * sm[1]) * (s1 * dm[1])
                            + (float)(2 * d2 - 15 * sm[2]) * (s2 * dm[2])
                            + (float)(2 * d3 - 15 * sm[3]) * (s3 * dm[3]);
                }
#endif
            }
            for (uint32_t m = 0; m < M; m++) out[(size_t)m * out_stride + row] = acc[m];
        }
        return;
    }

    if (qt == Q4_QT_HVX_Q8_G64) {
        for (; row < r1; row++) {
            const uint8_t *tile = base + (size_t)(row >> 5) * tbytes;
            const uint32_t r    = row & 31u;
            const int8_t  *qr   = (const int8_t *)(tile + (size_t)r * K);
            const uint8_t *sr   = tile + (size_t)32u * K + (size_t)r * ng * 2u;
            if (row + 1u < r1 && r < 31u) t2_prefetch_strm(qr + K);
            float acc[Q4_T2_MAX_BATCH_K];
            for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;
#if defined(Q4_T2_ARM64_DOTPROD)
            for (uint32_t g = 0; g < ng; g += 4u) {
                const int8_t *wg = qr + (size_t)g * 64u;
                if (g + 4u < ng) t2_prefetch_strm(wg + 512);
                float32x4_t wsv = t2_ld_f16x4_f32(sr + 2u * g);
                int8x16_t a0 = vld1q_s8(wg +   0), a1 = vld1q_s8(wg +  16);
                int8x16_t a2 = vld1q_s8(wg +  32), a3 = vld1q_s8(wg +  48);
                int8x16_t b0 = vld1q_s8(wg +  64), b1 = vld1q_s8(wg +  80);
                int8x16_t b2 = vld1q_s8(wg +  96), b3 = vld1q_s8(wg + 112);
                int8x16_t c0 = vld1q_s8(wg + 128), c1 = vld1q_s8(wg + 144);
                int8x16_t c2 = vld1q_s8(wg + 160), c3 = vld1q_s8(wg + 176);
                int8x16_t e0 = vld1q_s8(wg + 192), e1 = vld1q_s8(wg + 208);
                int8x16_t e2 = vld1q_s8(wg + 224), e3 = vld1q_s8(wg + 240);
                for (uint32_t m = 0; m < M; m++) {
                    const int8_t *xm = xq + (size_t)m * K + (size_t)g * 64u;
                    const float  *dm = xd + (size_t)m * ng + g;
                    int32x4_t d0 = t2_dot64_reg(a0, a1, a2, a3, xm +   0);
                    int32x4_t d1 = t2_dot64_reg(b0, b1, b2, b3, xm +  64);
                    int32x4_t d2 = t2_dot64_reg(c0, c1, c2, c3, xm + 128);
                    int32x4_t d3 = t2_dot64_reg(e0, e1, e2, e3, xm + 192);
                    int32x4_t dv = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    acc[m] += vaddvq_f32(vmulq_f32(vcvtq_f32_s32(dv), vmulq_f32(wsv, vld1q_f32(dm))));
                }
            }
#else
            for (uint32_t g = 0; g < ng; g++) {
                float sw = t2_f16_to_f32(t2_rd_u16(sr + 2u * g));
                const int8_t *wg = qr + (size_t)g * 64u;
                for (uint32_t m = 0; m < M; m++) {
                    int32_t d = t2_dot64_s8(wg, xq + (size_t)m * K + (size_t)g * 64u);
                    acc[m] += (float)d * (sw * xd[(size_t)m * ng + g]);
                }
            }
#endif
            for (uint32_t m = 0; m < M; m++) out[(size_t)m * out_stride + row] = acc[m];
        }
        return;
    }

    if (qt == Q4_QT_HVX_W3_G64) {
#if defined(Q4_T2_ARM64_DOTPROD)
        const uint8x16_t m03 = vdupq_n_u8(0x03u);
        const uint8x16_t m01 = vdupq_n_u8(0x01u);
#endif
        for (; row < r1; row++) {
            const uint8_t *tile = base + (size_t)(row >> 5) * tbytes;
            const uint32_t r    = row & 31u;
            const uint8_t *lor  = tile + (size_t)r * (K >> 2);
            const uint8_t *hir  = tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2);
            const uint32_t hb   = (r & 1u) * 4u;
            const uint8_t *sr   = tile + (size_t)12u * K + (size_t)r * ng * 2u;
            if (row + 1u < r1 && r < 31u) t2_prefetch_strm(lor + (K >> 2));
            float acc[Q4_T2_MAX_BATCH_K];
            for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

            for (uint32_t c = 0; c < K; c += 512u) {
                const uint8_t *blo = lor + (c >> 2), *bhi = hir + (c >> 2);
                if (c + 512u < K) { t2_prefetch_strm(blo + 256); t2_prefetch_strm(bhi + 256); }
#if defined(Q4_T2_ARM64_DOTPROD)
                uint8x16_t l0 = vld1q_u8(blo +  0), l1 = vld1q_u8(blo + 16);
                uint8x16_t l2 = vld1q_u8(blo + 32), l3 = vld1q_u8(blo + 48);
                uint8x16_t l4 = vld1q_u8(blo + 64), l5 = vld1q_u8(blo + 80);
                uint8x16_t l6 = vld1q_u8(blo + 96), l7 = vld1q_u8(blo + 112);
                uint8x16_t h0 = vld1q_u8(bhi +  0), h1 = vld1q_u8(bhi + 16);
                uint8x16_t h2 = vld1q_u8(bhi + 32), h3 = vld1q_u8(bhi + 48);
                uint8x16_t h4 = vld1q_u8(bhi + 64), h5 = vld1q_u8(bhi + 80);
                uint8x16_t h6 = vld1q_u8(bhi + 96), h7 = vld1q_u8(bhi + 112);
                if (hb) {
                    h0 = vshrq_n_u8(h0, 4); h1 = vshrq_n_u8(h1, 4);
                    h2 = vshrq_n_u8(h2, 4); h3 = vshrq_n_u8(h3, 4);
                    h4 = vshrq_n_u8(h4, 4); h5 = vshrq_n_u8(h5, 4);
                    h6 = vshrq_n_u8(h6, 4); h7 = vshrq_n_u8(h7, 4);
                }
                const uint32_t gb = c >> 6;
                for (uint32_t seg = 0; seg < 4u; seg++) {
                    int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m03), vshlq_n_u8(vandq_u8(h0, m01), 2)));
                    int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m03), vshlq_n_u8(vandq_u8(h1, m01), 2)));
                    int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l2, m03), vshlq_n_u8(vandq_u8(h2, m01), 2)));
                    int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l3, m03), vshlq_n_u8(vandq_u8(h3, m01), 2)));
                    int8x16_t w4 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l4, m03), vshlq_n_u8(vandq_u8(h4, m01), 2)));
                    int8x16_t w5 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l5, m03), vshlq_n_u8(vandq_u8(h5, m01), 2)));
                    int8x16_t w6 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l6, m03), vshlq_n_u8(vandq_u8(h6, m01), 2)));
                    int8x16_t w7 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l7, m03), vshlq_n_u8(vandq_u8(h7, m01), 2)));
                    uint32_t g0 = gb + seg * 2u;
                    float sa = t2_f16_to_f32(t2_rd_u16(sr + 2u * g0));
                    float sb = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                    for (uint32_t m = 0; m < M; m++) {
                        const int8_t *xm = xq + (size_t)m * K + c + seg * 128u;
                        int32_t da = vaddvq_s32(t2_dot64_reg(w0, w1, w2, w3, xm));
                        int32_t db = vaddvq_s32(t2_dot64_reg(w4, w5, w6, w7, xm + 64u));
                        acc[m] += (float)(2 * da - 7 * xsum[(size_t)m * ng + g0])      * (sa * xd[(size_t)m * ng + g0])
                                + (float)(2 * db - 7 * xsum[(size_t)m * ng + g0 + 1u]) * (sb * xd[(size_t)m * ng + g0 + 1u]);
                    }
                    if (seg < 3u) {
                        l0 = vshrq_n_u8(l0, 2); l1 = vshrq_n_u8(l1, 2);
                        l2 = vshrq_n_u8(l2, 2); l3 = vshrq_n_u8(l3, 2);
                        l4 = vshrq_n_u8(l4, 2); l5 = vshrq_n_u8(l5, 2);
                        l6 = vshrq_n_u8(l6, 2); l7 = vshrq_n_u8(l7, 2);
                        h0 = vshrq_n_u8(h0, 1); h1 = vshrq_n_u8(h1, 1);
                        h2 = vshrq_n_u8(h2, 1); h3 = vshrq_n_u8(h3, 1);
                        h4 = vshrq_n_u8(h4, 1); h5 = vshrq_n_u8(h5, 1);
                        h6 = vshrq_n_u8(h6, 1); h7 = vshrq_n_u8(h7, 1);
                    }
                }
#else
                int8_t qa[64], qb[64];
                for (uint32_t seg = 0; seg < 4u; seg++) {
                    uint32_t lsh = seg * 2u, hsh = hb + seg, g0 = (c >> 6) + seg * 2u;
                    float sa = t2_f16_to_f32(t2_rd_u16(sr + 2u * g0));
                    float sb = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                    for (uint32_t i = 0; i < 64u; i++) {
                        qa[i] = (int8_t)(((blo[i]     >> lsh) & 3u) | (((bhi[i]     >> hsh) & 1u) << 2));
                        qb[i] = (int8_t)(((blo[i+64u] >> lsh) & 3u) | (((bhi[i+64u] >> hsh) & 1u) << 2));
                    }
                    for (uint32_t m = 0; m < M; m++) {
                        const int8_t *xm = xq + (size_t)m * K + c + seg * 128u;
                        int32_t da = t2_dot64_s8(qa, xm);
                        int32_t db = t2_dot64_s8(qb, xm + 64u);
                        acc[m] += (float)(2 * da - 7 * xsum[(size_t)m * ng + g0])      * (sa * xd[(size_t)m * ng + g0])
                                + (float)(2 * db - 7 * xsum[(size_t)m * ng + g0 + 1u]) * (sb * xd[(size_t)m * ng + g0 + 1u]);
                    }
                }
#endif
            }
            for (uint32_t m = 0; m < M; m++) out[(size_t)m * out_stride + row] = acc[m];
        }
        return;
    }

    if (qt == Q4_QT_HVX_W2_G64) {
#if defined(Q4_T2_ARM64_DOTPROD)
        const uint8x16_t m03 = vdupq_n_u8(0x03u);
#endif
        for (; row < r1; row++) {
            const uint8_t *tile = base + (size_t)(row >> 5) * tbytes;
            const uint32_t r    = row & 31u;
            const uint8_t *qr   = tile + (size_t)r * (K >> 2);
            const uint8_t *sr   = tile + (size_t)8u * K + (size_t)r * ng * 2u;
            if (row + 1u < r1 && r < 31u) t2_prefetch_strm(qr + (K >> 2));
            float acc[Q4_T2_MAX_BATCH_K];
            for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

            for (uint32_t c = 0; c < K; c += 512u) {
                const uint8_t *blk = qr + (c >> 2);
                if (c + 512u < K) t2_prefetch_strm(blk + 256);
#if defined(Q4_T2_ARM64_DOTPROD)
                uint8x16_t l0 = vld1q_u8(blk +  0), l1 = vld1q_u8(blk + 16);
                uint8x16_t l2 = vld1q_u8(blk + 32), l3 = vld1q_u8(blk + 48);
                uint8x16_t l4 = vld1q_u8(blk + 64), l5 = vld1q_u8(blk + 80);
                uint8x16_t l6 = vld1q_u8(blk + 96), l7 = vld1q_u8(blk + 112);
                const uint32_t gb = c >> 6;
                for (uint32_t seg = 0; seg < 4u; seg++) {
                    int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(l0, m03));
                    int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(l1, m03));
                    int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(l2, m03));
                    int8x16_t w3 = vreinterpretq_s8_u8(vandq_u8(l3, m03));
                    int8x16_t w4 = vreinterpretq_s8_u8(vandq_u8(l4, m03));
                    int8x16_t w5 = vreinterpretq_s8_u8(vandq_u8(l5, m03));
                    int8x16_t w6 = vreinterpretq_s8_u8(vandq_u8(l6, m03));
                    int8x16_t w7 = vreinterpretq_s8_u8(vandq_u8(l7, m03));
                    uint32_t g0 = gb + seg * 2u;
                    float sa = t2_f16_to_f32(t2_rd_u16(sr + 2u * g0));
                    float sb = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                    for (uint32_t m = 0; m < M; m++) {
                        const int8_t *xm = xq + (size_t)m * K + c + seg * 128u;
                        int32_t da = vaddvq_s32(t2_dot64_reg(w0, w1, w2, w3, xm));
                        int32_t db = vaddvq_s32(t2_dot64_reg(w4, w5, w6, w7, xm + 64u));
                        acc[m] += (float)(2 * da - 3 * xsum[(size_t)m * ng + g0])      * (sa * xd[(size_t)m * ng + g0])
                                + (float)(2 * db - 3 * xsum[(size_t)m * ng + g0 + 1u]) * (sb * xd[(size_t)m * ng + g0 + 1u]);
                    }
                    if (seg < 3u) {
                        l0 = vshrq_n_u8(l0, 2); l1 = vshrq_n_u8(l1, 2);
                        l2 = vshrq_n_u8(l2, 2); l3 = vshrq_n_u8(l3, 2);
                        l4 = vshrq_n_u8(l4, 2); l5 = vshrq_n_u8(l5, 2);
                        l6 = vshrq_n_u8(l6, 2); l7 = vshrq_n_u8(l7, 2);
                    }
                }
#else
                int8_t qa[64], qb[64];
                for (uint32_t seg = 0; seg < 4u; seg++) {
                    uint32_t sh = seg * 2u, g0 = (c >> 6) + seg * 2u;
                    float sa = t2_f16_to_f32(t2_rd_u16(sr + 2u * g0));
                    float sb = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                    for (uint32_t i = 0; i < 64u; i++) {
                        qa[i] = (int8_t)((blk[i]       >> sh) & 3u);
                        qb[i] = (int8_t)((blk[i + 64u] >> sh) & 3u);
                    }
                    for (uint32_t m = 0; m < M; m++) {
                        const int8_t *xm = xq + (size_t)m * K + c + seg * 128u;
                        int32_t da = t2_dot64_s8(qa, xm);
                        int32_t db = t2_dot64_s8(qb, xm + 64u);
                        acc[m] += (float)(2 * da - 3 * xsum[(size_t)m * ng + g0])      * (sa * xd[(size_t)m * ng + g0])
                                + (float)(2 * db - 3 * xsum[(size_t)m * ng + g0 + 1u]) * (sb * xd[(size_t)m * ng + g0 + 1u]);
                    }
                }
#endif
            }
            for (uint32_t m = 0; m < M; m++) out[(size_t)m * out_stride + row] = acc[m];
        }
        return;
    }

    if (qt == Q4_QT_HVX_W6_G64) {
#if defined(Q4_T2_ARM64_DOTPROD)
        const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t m03 = vdupq_n_u8(0x03u);
#endif
        for (; row < r1; row++) {
            const uint8_t *tile = base + (size_t)(row >> 5) * tbytes;
            const uint32_t r    = row & 31u;
            const uint8_t *l4   = tile + (size_t)r * (K >> 1);
            const uint8_t *h2   = tile + (size_t)16u * K + (size_t)r * (K >> 2);
            const uint8_t *sr   = tile + (size_t)24u * K + (size_t)r * ng * 2u;
            if (row + 1u < r1 && r < 31u) t2_prefetch_strm(l4 + (K >> 1));
            float acc[Q4_T2_MAX_BATCH_K];
            for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

            for (uint32_t c = 0; c < K; c += 512u) {
                const uint8_t *bh = h2 + (c >> 2);
                if (c + 512u < K) { t2_prefetch_strm(l4 + (c >> 1) + 256); t2_prefetch_strm(bh + 256); }
#if defined(Q4_T2_ARM64_DOTPROD)
                uint8x16_t h0 = vld1q_u8(bh +  0), h1 = vld1q_u8(bh + 16);
                uint8x16_t h2v = vld1q_u8(bh + 32), h3 = vld1q_u8(bh + 48);
                uint8x16_t h4 = vld1q_u8(bh + 64), h5 = vld1q_u8(bh + 80);
                uint8x16_t h6 = vld1q_u8(bh + 96), h7 = vld1q_u8(bh + 112);
                const uint32_t gb = c >> 6;
                for (uint32_t half = 0; half < 2u; half++) {
                    const uint8_t *bl = l4 + ((c + half * 256u) >> 1);
                    uint8x16_t b0 = vld1q_u8(bl +  0), b1 = vld1q_u8(bl + 16);
                    uint8x16_t b2 = vld1q_u8(bl + 32), b3 = vld1q_u8(bl + 48);
                    uint8x16_t b4 = vld1q_u8(bl + 64), b5 = vld1q_u8(bl + 80);
                    uint8x16_t b6 = vld1q_u8(bl + 96), b7 = vld1q_u8(bl + 112);

                    /* Even seg (low nibble of bl) */
                    uint32_t seg0 = half * 2u;
                    int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m0f), vshlq_n_u8(vandq_u8(h0, m03), 4)));
                    int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m0f), vshlq_n_u8(vandq_u8(h1, m03), 4)));
                    int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b2, m0f), vshlq_n_u8(vandq_u8(h2v, m03), 4)));
                    int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b3, m0f), vshlq_n_u8(vandq_u8(h3, m03), 4)));
                    int8x16_t w4 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b4, m0f), vshlq_n_u8(vandq_u8(h4, m03), 4)));
                    int8x16_t w5 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b5, m0f), vshlq_n_u8(vandq_u8(h5, m03), 4)));
                    int8x16_t w6 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b6, m0f), vshlq_n_u8(vandq_u8(h6, m03), 4)));
                    int8x16_t w7 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b7, m0f), vshlq_n_u8(vandq_u8(h7, m03), 4)));
                    uint32_t g0 = gb + seg0 * 2u;
                    float sa = t2_f16_to_f32(t2_rd_u16(sr + 2u * g0));
                    float sb = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                    for (uint32_t m = 0; m < M; m++) {
                        const int8_t *xm = xq + (size_t)m * K + c + seg0 * 128u;
                        int32_t da = vaddvq_s32(t2_dot64_reg(w0, w1, w2, w3, xm));
                        int32_t db = vaddvq_s32(t2_dot64_reg(w4, w5, w6, w7, xm + 64u));
                        acc[m] += (float)(2 * da - 63 * xsum[(size_t)m * ng + g0])      * (sa * xd[(size_t)m * ng + g0])
                                + (float)(2 * db - 63 * xsum[(size_t)m * ng + g0 + 1u]) * (sb * xd[(size_t)m * ng + g0 + 1u]);
                    }
                    h0 = vshrq_n_u8(h0, 2); h1 = vshrq_n_u8(h1, 2);
                    h2v = vshrq_n_u8(h2v, 2); h3 = vshrq_n_u8(h3, 2);
                    h4 = vshrq_n_u8(h4, 2); h5 = vshrq_n_u8(h5, 2);
                    h6 = vshrq_n_u8(h6, 2); h7 = vshrq_n_u8(h7, 2);

                    /* Odd seg (high nibble of bl) */
                    uint32_t seg1 = seg0 + 1u;
                    w0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), vshlq_n_u8(vandq_u8(h0, m03), 4)));
                    w1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), vshlq_n_u8(vandq_u8(h1, m03), 4)));
                    w2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b2, 4), vshlq_n_u8(vandq_u8(h2v, m03), 4)));
                    w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b3, 4), vshlq_n_u8(vandq_u8(h3, m03), 4)));
                    w4 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b4, 4), vshlq_n_u8(vandq_u8(h4, m03), 4)));
                    w5 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b5, 4), vshlq_n_u8(vandq_u8(h5, m03), 4)));
                    w6 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b6, 4), vshlq_n_u8(vandq_u8(h6, m03), 4)));
                    w7 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b7, 4), vshlq_n_u8(vandq_u8(h7, m03), 4)));
                    g0 = gb + seg1 * 2u;
                    sa = t2_f16_to_f32(t2_rd_u16(sr + 2u * g0));
                    sb = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                    for (uint32_t m = 0; m < M; m++) {
                        const int8_t *xm = xq + (size_t)m * K + c + seg1 * 128u;
                        int32_t da = vaddvq_s32(t2_dot64_reg(w0, w1, w2, w3, xm));
                        int32_t db = vaddvq_s32(t2_dot64_reg(w4, w5, w6, w7, xm + 64u));
                        acc[m] += (float)(2 * da - 63 * xsum[(size_t)m * ng + g0])      * (sa * xd[(size_t)m * ng + g0])
                                + (float)(2 * db - 63 * xsum[(size_t)m * ng + g0 + 1u]) * (sb * xd[(size_t)m * ng + g0 + 1u]);
                    }
                    if (half == 0u) {
                        h0 = vshrq_n_u8(h0, 2); h1 = vshrq_n_u8(h1, 2);
                        h2v = vshrq_n_u8(h2v, 2); h3 = vshrq_n_u8(h3, 2);
                        h4 = vshrq_n_u8(h4, 2); h5 = vshrq_n_u8(h5, 2);
                        h6 = vshrq_n_u8(h6, 2); h7 = vshrq_n_u8(h7, 2);
                    }
                }
#else
                int8_t qa[64], qb[64];
                for (uint32_t seg = 0; seg < 4u; seg++) {
                    const uint8_t *bl = l4 + ((c + (seg & 2u) * 128u) >> 1);
                    uint32_t nsh = (seg & 1u) * 4u, hsh = seg * 2u, g0 = (c >> 6) + seg * 2u;
                    float sa = t2_f16_to_f32(t2_rd_u16(sr + 2u * g0));
                    float sb = t2_f16_to_f32(t2_rd_u16(sr + 2u * (g0 + 1u)));
                    for (uint32_t i = 0; i < 64u; i++) {
                        qa[i] = (int8_t)(((bl[i]     >> nsh) & 0x0Fu) | (((bh[i]     >> hsh) & 3u) << 4));
                        qb[i] = (int8_t)(((bl[i+64u] >> nsh) & 0x0Fu) | (((bh[i+64u] >> hsh) & 3u) << 4));
                    }
                    for (uint32_t m = 0; m < M; m++) {
                        const int8_t *xm = xq + (size_t)m * K + c + seg * 128u;
                        int32_t da = t2_dot64_s8(qa, xm);
                        int32_t db = t2_dot64_s8(qb, xm + 64u);
                        acc[m] += (float)(2 * da - 63 * xsum[(size_t)m * ng + g0])      * (sa * xd[(size_t)m * ng + g0])
                                + (float)(2 * db - 63 * xsum[(size_t)m * ng + g0 + 1u]) * (sb * xd[(size_t)m * ng + g0 + 1u]);
                    }
                }
#endif
            }
            for (uint32_t m = 0; m < M; m++) out[(size_t)m * out_stride + row] = acc[m];
        }
    }
}

/* =========================================================================
 * Vectorized Zero-Loss In-Register NEON FP32 Kernels for Legacy GGML Packs
 * Covers 100.0% of real qwen4_iq3xxs.q4rm (IQ3_S, IQ2_S, IQ2_XXS, IQ3_XXS,
 * IQ2_XS, IQ1_M, Q4_K) + Q6_K, Q8_0, IQ4_NL in BOTH GGML_RAW & HVX_PLANAR!
 * Avoids 8 KiB row_tmp write/reload bounce & keeps cos=1.000000000 exact FP32.
 * ========================================================================= */
#if defined(Q4_T2_HAS_EXT_DEQUANT)
static inline void t2_sign16_u64(uint64_t g0, uint8_t sg0, uint64_t g1, uint8_t sg1, int8_t out[16]) {
    uint64_t m0 = (uint64_t)q4_sign4_mask[sg0 & 0xFu] | ((uint64_t)q4_sign4_mask[sg0 >> 4] << 32);
    uint64_t m1 = (uint64_t)q4_sign4_mask[sg1 & 0xFu] | ((uint64_t)q4_sign4_mask[sg1 >> 4] << 32);
#if defined(Q4_T2_ARM64_NEON)
    int8x16_t raw = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g0), vcreate_u64(g1)));
    uint8x16_t mk = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(m0), vcreate_u64(m1)));
    vst1q_s8(out, vbslq_s8(mk, vnegq_s8(raw), raw));
#else
    for (int j = 0; j < 8; j++) {
        int8_t v0 = (int8_t)((g0 >> (8 * j)) & 0xFFu);
        int8_t v1 = (int8_t)((g1 >> (8 * j)) & 0xFFu);
        out[j]     = ((m0 >> (8 * j)) & 1u) ? (int8_t)-v0 : v0;
        out[j + 8] = ((m1 >> (8 * j)) & 1u) ? (int8_t)-v1 : v1;
    }
#endif
}

static inline float t2_dot16_s8_f32(const int8_t w[16], const float *x) {
#if defined(Q4_T2_ARM64_NEON)
    int8x16_t wv  = vld1q_s8(w);
    int16x8_t wlo = vmovl_s8(vget_low_s8(wv));
    int16x8_t whi = vmovl_s8(vget_high_s8(wv));
    float32x4_t a0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wlo))),  vld1q_f32(x +  0));
    float32x4_t a1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wlo))), vld1q_f32(x +  4));
    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(whi))),  vld1q_f32(x +  8));
    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(whi))), vld1q_f32(x + 12));
    return vaddvq_f32(vaddq_f32(a0, a1));
#else
    float s = 0.0f;
    for (int i = 0; i < 16; i++) s += (float)w[i] * x[i];
    return s;
#endif
}

static inline float t2_dot32_s8_f32(const int8_t w[32], const float *x) {
#if defined(Q4_T2_ARM64_NEON)
    int8x16_t w0  = vld1q_s8(w + 0), w1 = vld1q_s8(w + 16);
    int16x8_t l0 = vmovl_s8(vget_low_s8(w0)), h0 = vmovl_s8(vget_high_s8(w0));
    int16x8_t l1 = vmovl_s8(vget_low_s8(w1)), h1 = vmovl_s8(vget_high_s8(w1));
    float32x4_t a0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vld1q_f32(x +  0));
    float32x4_t a1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vld1q_f32(x +  4));
    float32x4_t a2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vld1q_f32(x +  8));
    float32x4_t a3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vld1q_f32(x + 12));
    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vld1q_f32(x + 16));
    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vld1q_f32(x + 20));
    a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vld1q_f32(x + 24));
    a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vld1q_f32(x + 28));
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float s = 0.0f;
    for (int i = 0; i < 32; i++) s += (float)w[i] * x[i];
    return s;
#endif
}

static inline float t2_sum_f32(const float *x, uint32_t n) {
#if defined(Q4_T2_ARM64_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (uint32_t i = 0; i < n; i += 8u) {
        a0 = vaddq_f32(a0, vld1q_f32(x + i));
        a1 = vaddq_f32(a1, vld1q_f32(x + i + 4u));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
#else
    float s = 0.0f;
    for (uint32_t i = 0; i < n; i++) s += x[i];
    return s;
#endif
}

static inline void t2_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63u);
        *m = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

static void t2_legacy_fast_gemm_rows(uint16_t qt, uint8_t layout, int8_t bias,
                                     const uint8_t *base, const uint32_t *poff,
                                     uint32_t K, const float *xf, uint32_t M,
                                     uint32_t r0, uint32_t r1,
                                     float *out, uint32_t out_stride) {
    const bool is_planar = (layout == Q4_LAYOUT_HVX_PLANAR);
    const float bmul     = t2_exp2_neg_bias(bias);
    const uint32_t belem = (qt == Q4_QT_Q8_0 || qt == Q4_QT_IQ4_NL) ? 32u : 256u;
    const uint32_t bbyte = q4_qtype_block_bytes(qt);
    const uint32_t nb    = K / belem;
    int8_t w32[32] __attribute__((aligned(16)));

    for (uint32_t row = r0; row < r1; row++) {
        const size_t b0 = (size_t)row * nb;
        float acc[Q4_T2_MAX_BATCH_K];
        for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

        switch (qt) {
            case Q4_QT_IQ3_S: {
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx    = b0 + ib;
                    const uint8_t *raw   = base + bidx * bbyte;
                    const uint8_t *dp    = is_planar ? (base + poff[0] + bidx * 2u)  : raw;
                    const uint8_t *qs    = is_planar ? (base + poff[1] + bidx * 64u) : (raw + 2u);
                    const uint8_t *signs = is_planar ? (base + poff[2] + bidx * 32u) : (raw + 74u);
                    const uint8_t *qh    = is_planar ? (base + poff[3] + bidx * 8u)  : (raw + 66u);
                    const uint8_t *sc    = is_planar ? (base + poff[4] + bidx * 4u)  : (raw + 106u);
                    if (ib + 1u < nb) t2_prefetch_strm(is_planar ? (qs + 128) : (raw + bbyte));
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
                    const uint32_t kbase = ib * 256u;
                    for (int ib32 = 0; ib32 < 8; ib32++) {
                        uint8_t s4 = (ib32 & 1) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0xFu);
                        float db = d * (float)(1 + 2 * (int)s4);
                        uint32_t h = (uint32_t)qh[ib32];
                        const uint8_t *q = qs + 8 * ib32;
                        const uint8_t *sg = signs + 4 * ib32;
                        uint64_t g0 = (uint64_t)q4_iq3s_grid[q[0] | ((h << 8) & 256u)] |
                                     ((uint64_t)q4_iq3s_grid[q[1] | ((h << 7) & 256u)] << 32);
                        uint64_t g1 = (uint64_t)q4_iq3s_grid[q[2] | ((h << 6) & 256u)] |
                                     ((uint64_t)q4_iq3s_grid[q[3] | ((h << 5) & 256u)] << 32);
                        uint64_t g2 = (uint64_t)q4_iq3s_grid[q[4] | ((h << 4) & 256u)] |
                                     ((uint64_t)q4_iq3s_grid[q[5] | ((h << 3) & 256u)] << 32);
                        uint64_t g3 = (uint64_t)q4_iq3s_grid[q[6] | ((h << 2) & 256u)] |
                                     ((uint64_t)q4_iq3s_grid[q[7] | ((h << 1) & 256u)] << 32);
                        t2_sign16_u64(g0, sg[0], g1, sg[1], w32 + 0);
                        t2_sign16_u64(g2, sg[2], g3, sg[3], w32 + 16);
                        uint32_t ko = kbase + (uint32_t)ib32 * 32u;
                        for (uint32_t m = 0; m < M; m++) {
                            acc[m] += db * t2_dot32_s8_f32(w32, xf + (size_t)m * K + ko);
                        }
                    }
                }
                break;
            }
            case Q4_QT_IQ3_XXS: {
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx  = b0 + ib;
                    const uint8_t *raw = base + bidx * bbyte;
                    const uint8_t *dp  = is_planar ? (base + poff[0] + bidx * 2u)  : raw;
                    const uint8_t *qs  = is_planar ? (base + poff[1] + bidx * 64u) : (raw + 2u);
                    const uint8_t *ss  = is_planar ? (base + poff[2] + bidx * 32u) : (raw + 66u);
                    if (ib + 1u < nb) t2_prefetch_strm(is_planar ? (qs + 128) : (raw + bbyte));
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
                    const uint32_t kbase = ib * 256u;
                    for (int ib32 = 0; ib32 < 8; ib32++) {
                        uint32_t aux = t2_rd_u32(ss + 4 * ib32);
                        float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                        const uint8_t *q = qs + 8 * ib32;
                        uint64_t g0 = (uint64_t)q4_iq3xxs_grid[q[0]] | ((uint64_t)q4_iq3xxs_grid[q[1]] << 32);
                        uint64_t g1 = (uint64_t)q4_iq3xxs_grid[q[2]] | ((uint64_t)q4_iq3xxs_grid[q[3]] << 32);
                        uint64_t g2 = (uint64_t)q4_iq3xxs_grid[q[4]] | ((uint64_t)q4_iq3xxs_grid[q[5]] << 32);
                        uint64_t g3 = (uint64_t)q4_iq3xxs_grid[q[6]] | ((uint64_t)q4_iq3xxs_grid[q[7]] << 32);
                        t2_sign16_u64(g0, q4_ksigns_iq2xs[(aux >>  0) & 127u],
                                      g1, q4_ksigns_iq2xs[(aux >>  7) & 127u], w32 + 0);
                        t2_sign16_u64(g2, q4_ksigns_iq2xs[(aux >> 14) & 127u],
                                      g3, q4_ksigns_iq2xs[(aux >> 21) & 127u], w32 + 16);
                        uint32_t ko = kbase + (uint32_t)ib32 * 32u;
                        for (uint32_t m = 0; m < M; m++) {
                            acc[m] += db * t2_dot32_s8_f32(w32, xf + (size_t)m * K + ko);
                        }
                    }
                }
                break;
            }
            case Q4_QT_IQ2_S: {
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx    = b0 + ib;
                    const uint8_t *raw   = base + bidx * bbyte;
                    const uint8_t *dp    = is_planar ? (base + poff[0] + bidx * 2u)  : raw;
                    const uint8_t *glo   = is_planar ? (base + poff[1] + bidx * 32u) : (raw + 2u);
                    const uint8_t *signs = is_planar ? (base + poff[2] + bidx * 32u) : (raw + 34u);
                    const uint8_t *qh    = is_planar ? (base + poff[3] + bidx * 8u)  : (raw + 66u);
                    const uint8_t *sc    = is_planar ? (base + poff[4] + bidx * 8u)  : (raw + 74u);
                    if (ib + 1u < nb) t2_prefetch_strm(is_planar ? (glo + 64) : (raw + bbyte));
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
                    const uint32_t kbase = ib * 256u;
                    for (int ib32 = 0; ib32 < 8; ib32++) {
                        float db0 = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                        float db1 = d * (0.5f + (float)(sc[ib32] >> 4))   * 0.25f;
                        uint32_t h = (uint32_t)qh[ib32];
                        const uint8_t *gl = glo + 4 * ib32;
                        const uint8_t *sg = signs + 4 * ib32;
                        t2_sign16_u64(q4_iq2s_grid[gl[0] | ((h << 8) & 0x300u)], sg[0],
                                      q4_iq2s_grid[gl[1] | ((h << 6) & 0x300u)], sg[1], w32 + 0);
                        t2_sign16_u64(q4_iq2s_grid[gl[2] | ((h << 4) & 0x300u)], sg[2],
                                      q4_iq2s_grid[gl[3] | ((h << 2) & 0x300u)], sg[3], w32 + 16);
                        uint32_t ko = kbase + (uint32_t)ib32 * 32u;
                        for (uint32_t m = 0; m < M; m++) {
                            const float *xm = xf + (size_t)m * K + ko;
                            acc[m] += db0 * t2_dot16_s8_f32(w32 +  0, xm +  0)
                                    + db1 * t2_dot16_s8_f32(w32 + 16, xm + 16);
                        }
                    }
                }
                break;
            }
            case Q4_QT_IQ2_XS: {
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx  = b0 + ib;
                    const uint8_t *raw = base + bidx * bbyte;
                    const uint8_t *dp  = is_planar ? (base + poff[0] + bidx * 2u)  : raw;
                    const uint8_t *qs  = is_planar ? (base + poff[1] + bidx * 64u) : (raw + 2u);
                    const uint8_t *sc  = is_planar ? (base + poff[2] + bidx * 8u)  : (raw + 66u);
                    if (ib + 1u < nb) t2_prefetch_strm(is_planar ? (qs + 128) : (raw + bbyte));
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
                    const uint32_t kbase = ib * 256u;
                    for (int ib32 = 0; ib32 < 8; ib32++) {
                        float db0 = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                        float db1 = d * (0.5f + (float)(sc[ib32] >> 4))   * 0.25f;
                        const uint8_t *qp = qs + 8 * ib32;
                        uint16_t q0 = t2_rd_u16(qp + 0), q1 = t2_rd_u16(qp + 2);
                        uint16_t q2 = t2_rd_u16(qp + 4), q3 = t2_rd_u16(qp + 6);
                        t2_sign16_u64(q4_iq2xs_grid[q0 & 511u], q4_ksigns_iq2xs[q0 >> 9],
                                      q4_iq2xs_grid[q1 & 511u], q4_ksigns_iq2xs[q1 >> 9], w32 + 0);
                        t2_sign16_u64(q4_iq2xs_grid[q2 & 511u], q4_ksigns_iq2xs[q2 >> 9],
                                      q4_iq2xs_grid[q3 & 511u], q4_ksigns_iq2xs[q3 >> 9], w32 + 16);
                        uint32_t ko = kbase + (uint32_t)ib32 * 32u;
                        for (uint32_t m = 0; m < M; m++) {
                            const float *xm = xf + (size_t)m * K + ko;
                            acc[m] += db0 * t2_dot16_s8_f32(w32 +  0, xm +  0)
                                    + db1 * t2_dot16_s8_f32(w32 + 16, xm + 16);
                        }
                    }
                }
                break;
            }
            case Q4_QT_IQ2_XXS: {
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx  = b0 + ib;
                    const uint8_t *raw = base + bidx * bbyte;
                    const uint8_t *dp  = is_planar ? (base + poff[0] + bidx * 2u) : raw;
                    if (ib + 1u < nb) t2_prefetch_strm(is_planar ? (base + poff[1] + (bidx + 1u) * 32u) : (raw + bbyte));
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
                    const uint32_t kbase = ib * 256u;
                    for (int ib32 = 0; ib32 < 8; ib32++) {
                        uint32_t gw = is_planar ? t2_rd_u32(base + poff[1] + bidx * 32u + 4 * ib32)
                                                : t2_rd_u32(raw + 2u + 8 * ib32);
                        uint32_t sw = is_planar ? t2_rd_u32(base + poff[2] + bidx * 32u + 4 * ib32)
                                                : t2_rd_u32(raw + 2u + 8 * ib32 + 4u);
                        float db = d * (0.5f + (float)(sw >> 28)) * 0.25f;
                        t2_sign16_u64(q4_iq2xxs_grid[(gw >>  0) & 0xFFu], q4_ksigns_iq2xs[(sw >>  0) & 127u],
                                      q4_iq2xxs_grid[(gw >>  8) & 0xFFu], q4_ksigns_iq2xs[(sw >>  7) & 127u], w32 + 0);
                        t2_sign16_u64(q4_iq2xxs_grid[(gw >> 16) & 0xFFu], q4_ksigns_iq2xs[(sw >> 14) & 127u],
                                      q4_iq2xxs_grid[(gw >> 24) & 0xFFu], q4_ksigns_iq2xs[(sw >> 21) & 127u], w32 + 16);
                        uint32_t ko = kbase + (uint32_t)ib32 * 32u;
                        for (uint32_t m = 0; m < M; m++) {
                            acc[m] += db * t2_dot32_s8_f32(w32, xf + (size_t)m * K + ko);
                        }
                    }
                }
                break;
            }
            case Q4_QT_IQ1_M: {
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx  = b0 + ib;
                    const uint8_t *raw = base + bidx * bbyte;
                    const uint8_t *qs  = is_planar ? (base + poff[0] + bidx * 32u) : raw;
                    const uint8_t *qh  = is_planar ? (base + poff[1] + bidx * 16u) : (raw + 32u);
                    const uint8_t *scp = is_planar ? (base + poff[2] + bidx * 8u)  : (raw + 48u);
                    uint16_t sc[4] = { t2_rd_u16(scp), t2_rd_u16(scp+2), t2_rd_u16(scp+4), t2_rd_u16(scp+6) };
                    uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                              ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                    const float d = t2_f16_to_f32(d16) * bmul;
                    const uint32_t kbase = ib * 256u;
                    for (int s = 0; s < 8; s++) {
                        uint16_t sw = sc[s >> 1];
                        int sh = 6 * (s & 1);
                        float dl1 = d * (float)(2 * ((sw >> (sh + 0)) & 7u) + 1u);
                        float dl2 = d * (float)(2 * ((sw >> (sh + 3)) & 7u) + 1u);
                        uint8_t q0 = qh[2 * s + 0], q1 = qh[2 * s + 1];
                        uint64_t g0 = q4_iq1s_grid[qs[4*s+0] | (((uint32_t)q0 << 8) & 0x700u)];
                        uint64_t g1 = q4_iq1s_grid[qs[4*s+1] | (((uint32_t)q0 << 4) & 0x700u)];
                        uint64_t g2 = q4_iq1s_grid[qs[4*s+2] | (((uint32_t)q1 << 8) & 0x700u)];
                        uint64_t g3 = q4_iq1s_grid[qs[4*s+3] | (((uint32_t)q1 << 4) & 0x700u)];
                        memcpy(w32 +  0, &g0, 8); memcpy(w32 +  8, &g1, 8);
                        memcpy(w32 + 16, &g2, 8); memcpy(w32 + 24, &g3, 8);
                        float dlt0 = (q0 & 0x08u) ? -0.125f : 0.125f;
                        float dlt1 = (q0 & 0x80u) ? -0.125f : 0.125f;
                        float dlt2 = (q1 & 0x08u) ? -0.125f : 0.125f;
                        float dlt3 = (q1 & 0x80u) ? -0.125f : 0.125f;
                        uint32_t ko = kbase + (uint32_t)s * 32u;
                        for (uint32_t m = 0; m < M; m++) {
                            const float *xm = xf + (size_t)m * K + ko;
                            float p0 = t2_dot16_s8_f32(w32 +  0, xm +  0)
                                     + dlt0 * t2_sum_f32(xm + 0, 8u) + dlt1 * t2_sum_f32(xm + 8, 8u);
                            float p1 = t2_dot16_s8_f32(w32 + 16, xm + 16)
                                     + dlt2 * t2_sum_f32(xm + 16, 8u) + dlt3 * t2_sum_f32(xm + 24, 8u);
                            acc[m] += dl1 * p0 + dl2 * p1;
                        }
                    }
                }
                break;
            }
            case Q4_QT_Q4_K: {
#if defined(Q4_T2_ARM64_NEON)
                const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
#endif
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx  = b0 + ib;
                    const uint8_t *raw = base + bidx * bbyte;
                    const uint8_t *dm  = is_planar ? (base + poff[0] + bidx * 4u)   : raw;
                    const uint8_t *sc  = is_planar ? (base + poff[1] + bidx * 12u)  : (raw + 4u);
                    const uint8_t *qs  = is_planar ? (base + poff[2] + bidx * 128u) : (raw + 16u);
                    if (ib + 1u < nb) t2_prefetch_strm(is_planar ? (qs + 256) : (raw + bbyte));
                    const float d    = t2_f16_to_f32(t2_rd_u16(dm))     * bmul;
                    const float dmin = t2_f16_to_f32(t2_rd_u16(dm + 2)) * bmul;
                    const uint32_t kbase = ib * 256u;
                    int8_t wlo[32] __attribute__((aligned(16))), whi[32] __attribute__((aligned(16)));
                    for (int g = 0; g < 4; g++) {
                        uint8_t sc0, m0, sc1, m1;
                        t2_get_scale_min_k4(2 * g,     sc, &sc0, &m0);
                        t2_get_scale_min_k4(2 * g + 1, sc, &sc1, &m1);
                        float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                        float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                        const uint8_t *qg = qs + 32 * g;
#if defined(Q4_T2_ARM64_NEON)
                        uint8x16_t b0v = vld1q_u8(qg + 0), b1v = vld1q_u8(qg + 16);
                        vst1q_s8(wlo +  0, vreinterpretq_s8_u8(vandq_u8(b0v, m0f)));
                        vst1q_s8(wlo + 16, vreinterpretq_s8_u8(vandq_u8(b1v, m0f)));
                        vst1q_s8(whi +  0, vreinterpretq_s8_u8(vshrq_n_u8(b0v, 4)));
                        vst1q_s8(whi + 16, vreinterpretq_s8_u8(vshrq_n_u8(b1v, 4)));
#else
                        for (int l = 0; l < 32; l++) {
                            wlo[l] = (int8_t)(qg[l] & 0x0Fu);
                            whi[l] = (int8_t)(qg[l] >> 4);
                        }
#endif
                        uint32_t ko = kbase + (uint32_t)g * 64u;
                        for (uint32_t m = 0; m < M; m++) {
                            const float *xm = xf + (size_t)m * K + ko;
                            acc[m] += d0 * t2_dot32_s8_f32(wlo, xm +  0) - n0 * t2_sum_f32(xm +  0, 32u)
                                    + d1 * t2_dot32_s8_f32(whi, xm + 32) - n1 * t2_sum_f32(xm + 32, 32u);
                        }
                    }
                }
                break;
            }
            case Q4_QT_Q6_K: {
#if defined(Q4_T2_ARM64_NEON)
                const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
                const uint8x16_t m03 = vdupq_n_u8(0x03u);
                const int8x16_t  s32 = vdupq_n_s8(32);
#endif
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx  = b0 + ib;
                    const uint8_t *raw = base + bidx * bbyte;
                    const uint8_t *ql  = is_planar ? (base + poff[2] + bidx * 128u) : raw;
                    const uint8_t *qh  = is_planar ? (base + poff[3] + bidx * 64u)  : (raw + 128u);
                    const int8_t  *sc  = (const int8_t *)(is_planar ? (base + poff[1] + bidx * 16u) : (raw + 192u));
                    const uint8_t *dp  = is_planar ? (base + poff[0] + bidx * 2u)   : (raw + 208u);
                    if (ib + 1u < nb) t2_prefetch_strm(is_planar ? (ql + 256) : (raw + bbyte));
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
                    const uint32_t kbase = ib * 256u;
                    int8_t q0b[32] __attribute__((aligned(16))), q1b[32] __attribute__((aligned(16)));
                    int8_t q2b[32] __attribute__((aligned(16))), q3b[32] __attribute__((aligned(16)));
                    for (int n = 0; n < 2; n++) {
                        const uint8_t *qln = ql + 64 * n;
                        const uint8_t *qhn = qh + 32 * n;
#if defined(Q4_T2_ARM64_NEON)
                        for (int h = 0; h < 2; h++) {
                            uint8x16_t av = vld1q_u8(qln + 16 * h);
                            uint8x16_t cv = vld1q_u8(qln + 32 + 16 * h);
                            uint8x16_t hv = vld1q_u8(qhn + 16 * h);
                            vst1q_s8(q0b + 16*h, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(av, m0f), vshlq_n_u8(vandq_u8(hv, m03), 4))), s32));
                            vst1q_s8(q1b + 16*h, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(cv, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), m03), 4))), s32));
                            vst1q_s8(q2b + 16*h, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(av, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), m03), 4))), s32));
                            vst1q_s8(q3b + 16*h, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(cv, 4), vshlq_n_u8(vshrq_n_u8(hv, 6), 4))), s32));
                        }
#else
                        for (int l = 0; l < 32; l++) {
                            uint8_t hv = qhn[l], av = qln[l], cv = qln[32 + l];
                            q0b[l] = (int8_t)(((av & 15) | (((hv >> 0) & 3) << 4)) - 32);
                            q1b[l] = (int8_t)(((cv & 15) | (((hv >> 2) & 3) << 4)) - 32);
                            q2b[l] = (int8_t)(((av >> 4) | (((hv >> 4) & 3) << 4)) - 32);
                            q3b[l] = (int8_t)(((cv >> 4) | (((hv >> 6) & 3) << 4)) - 32);
                        }
#endif
                        const int8_t *sn = sc + 8 * n;
                        uint32_t ko = kbase + (uint32_t)n * 128u;
                        for (uint32_t m = 0; m < M; m++) {
                            const float *xm = xf + (size_t)m * K + ko;
                            acc[m] += (d * (float)sn[0]) * t2_dot16_s8_f32(q0b +  0, xm +   0)
                                    + (d * (float)sn[1]) * t2_dot16_s8_f32(q0b + 16, xm +  16)
                                    + (d * (float)sn[2]) * t2_dot16_s8_f32(q1b +  0, xm +  32)
                                    + (d * (float)sn[3]) * t2_dot16_s8_f32(q1b + 16, xm +  48)
                                    + (d * (float)sn[4]) * t2_dot16_s8_f32(q2b +  0, xm +  64)
                                    + (d * (float)sn[5]) * t2_dot16_s8_f32(q2b + 16, xm +  80)
                                    + (d * (float)sn[6]) * t2_dot16_s8_f32(q3b +  0, xm +  96)
                                    + (d * (float)sn[7]) * t2_dot16_s8_f32(q3b + 16, xm + 112);
                        }
                    }
                }
                break;
            }
            case Q4_QT_Q8_0: {
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx = b0 + ib;
                    const uint8_t *dp = is_planar ? (base + poff[0] + bidx * 2u)  : (base + bidx * bbyte);
                    const int8_t  *qp = (const int8_t *)(is_planar ? (base + poff[1] + bidx * 32u) : (dp + 2u));
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
                    uint32_t ko = ib * 32u;
                    for (uint32_t m = 0; m < M; m++) {
                        acc[m] += d * t2_dot32_s8_f32(qp, xf + (size_t)m * K + ko);
                    }
                }
                break;
            }
            case Q4_QT_IQ4_NL: {
#if defined(Q4_T2_ARM64_NEON)
                const int8x16_t lut = vld1q_s8(q4_kvalues_iq4nl);
                const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
#endif
                for (uint32_t ib = 0; ib < nb; ib++) {
                    const size_t bidx = b0 + ib;
                    const uint8_t *dp = is_planar ? (base + poff[0] + bidx * 2u)  : (base + bidx * bbyte);
                    const uint8_t *qp = is_planar ? (base + poff[1] + bidx * 16u) : (dp + 2u);
                    const float d = t2_f16_to_f32(t2_rd_u16(dp)) * bmul;
#if defined(Q4_T2_ARM64_NEON)
                    uint8x16_t bv = vld1q_u8(qp);
                    vst1q_s8(w32 +  0, vqtbl1q_s8(lut, vandq_u8(bv, m0f)));
                    vst1q_s8(w32 + 16, vqtbl1q_s8(lut, vshrq_n_u8(bv, 4)));
#else
                    for (int j = 0; j < 16; j++) {
                        w32[j]      = q4_kvalues_iq4nl[qp[j] & 0xFu];
                        w32[j + 16] = q4_kvalues_iq4nl[qp[j] >> 4];
                    }
#endif
                    uint32_t ko = ib * 32u;
                    for (uint32_t m = 0; m < M; m++) {
                        acc[m] += d * t2_dot32_s8_f32(w32, xf + (size_t)m * K + ko);
                    }
                }
                break;
            }
            default:
                break;
        }
        for (uint32_t m = 0; m < M; m++) out[(size_t)m * out_stride + row] = acc[m];
    }
}
#endif /* Q4_T2_HAS_EXT_DEQUANT */

/* Rare scalar fallback (only reached for exotic formats outside TILE32 + 10 legacy types!) */
static void t2_fallback_gemm_rows(uint16_t qt, uint8_t layout, uint32_t eflags,
                                  int8_t bias, const uint8_t *base, const uint32_t *poff,
                                  uint32_t K, const float *xf, uint32_t M,
                                  uint32_t r0, uint32_t r1,
                                  float *out, uint32_t out_stride, float *row_tmp) {
#if defined(Q4_T2_HAS_EXT_DEQUANT)
    uint32_t qmode = eflags & Q4_QMODE_MASK;
    for (uint32_t row = r0; row < r1; row++) {
        if (q4_dequant_row_ref(qt, layout, qmode, bias, base, poff, row, K, row_tmp) != 0) {
            for (uint32_t m = 0; m < M; m++) out[(size_t)m * out_stride + row] = 0.0f;
            continue;
        }
        for (uint32_t m = 0; m < M; m++) {
            const float *xm = xf + (size_t)m * K;
#if defined(Q4_T2_ARM64_NEON)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 16u <= K; k += 16u) {
                a0 = vfmaq_f32(a0, vld1q_f32(row_tmp + k +  0), vld1q_f32(xm + k +  0));
                a1 = vfmaq_f32(a1, vld1q_f32(row_tmp + k +  4), vld1q_f32(xm + k +  4));
                a2 = vfmaq_f32(a2, vld1q_f32(row_tmp + k +  8), vld1q_f32(xm + k +  8));
                a3 = vfmaq_f32(a3, vld1q_f32(row_tmp + k + 12), vld1q_f32(xm + k + 12));
            }
            float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
            for (; k < K; k++) s += row_tmp[k] * xm[k];
            out[(size_t)m * out_stride + row] = s;
#else
            float s = 0.0f;
            for (uint32_t k = 0; k < K; k++) s += row_tmp[k] * xm[k];
            out[(size_t)m * out_stride + row] = s;
#endif
        }
    }
#else
    (void)qt; (void)layout; (void)eflags; (void)bias; (void)base; (void)poff;
    (void)K; (void)xf; (void)row_tmp;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t row = r0; row < r1; row++) out[(size_t)m * out_stride + row] = 0.0f;
    }
#endif
}

/* =========================================================================
 * Persistent 6T Worker Pool Pinned to Oryon Cores [2..7]
 * ========================================================================= */
typedef enum t2_phase {
    T2_PH_NONE       = 0,
    T2_PH_GATE_UP    = 1,
    T2_PH_DOWN_ACC   = 2,
    T2_PH_STEAL_FULL = 3,
    T2_PH_REDUCE     = 4
} t2_phase_t;

typedef struct t2_worker_scratch {
    float   x_rot[Q4_T2_MAX_BATCH_K * Q4_T2_DIM];
    int8_t  x_q[Q4_T2_MAX_BATCH_K * Q4_T2_DIM];
    float   x_d[Q4_T2_MAX_BATCH_K * (Q4_T2_DIM / 64u)];
    int32_t x_sum[Q4_T2_MAX_BATCH_K * (Q4_T2_DIM / 64u)];
    float   g_buf[Q4_T2_MAX_BATCH_K * Q4_T2_MAX_INTER];
    float   u_buf[Q4_T2_MAX_BATCH_K * Q4_T2_MAX_INTER];
    int8_t  h_q[Q4_T2_MAX_BATCH_K * Q4_T2_MAX_INTER];
    float   h_d[Q4_T2_MAX_BATCH_K * (Q4_T2_MAX_INTER / 64u)];
    int32_t h_sum[Q4_T2_MAX_BATCH_K * (Q4_T2_MAX_INTER / 64u)];
    float   y_tmp[Q4_T2_MAX_BATCH_K * Q4_T2_DIM];
    float   y_acc[Q4_T2_MAX_BATCH_K * Q4_T2_DIM];
    float   row_dq[Q4_T2_DIM];
} t2_worker_scratch_t;

struct q4_tier2_engine {
    _Atomic uint32_t     n_threads;
    _Atomic uint32_t     active_threads; /* Dynamic thermal cap in [1..n_threads] */
    uint32_t             cur_nw;         /* Snapshotted active worker count for current batch */
    uint32_t             inter_dim;
    pthread_t            threads[Q4_T2_MAX_THREADS];
    uint32_t             wids[Q4_T2_MAX_THREADS];
    t2_worker_scratch_t *ws[Q4_T2_MAX_THREADS];

    pthread_mutex_t      mu;
    pthread_cond_t       cv_done;
    q4_prewake_t         prewake;        /* #1519: lockless SYS_futex worker pre-wake (0 busy-spin) */
    _Atomic uint64_t     epoch;
    _Atomic uint32_t     done_cnt;
    _Atomic bool         stop;

    /* Shared batch state */
    t2_phase_t           phase;
    const q4_tier2_job_t *jobs;
    uint32_t             n_jobs;
    const float         *x_in;
    const float         *w_in;    /* [n_misses_total, batch_k] */
    uint32_t             batch_k;
    float               *y_out;

    /* Row-parallel active single-expert state */
    const q4_tier2_job_t *cur_job;
    uint8_t              cur_tidx[Q4_T2_MAX_BATCH_K];
    float                cur_tw[Q4_T2_MAX_BATCH_K];
    uint32_t             cur_M;
    uint8_t              cur_kind_g; /* 2=tile32, 1=fast_legacy, 0=scalar_fallback */
    uint8_t              cur_kind_u;
    uint8_t              cur_kind_d;
    float                rp_x_rot[Q4_T2_MAX_BATCH_K * Q4_T2_DIM];
    int8_t               rp_x_q[Q4_T2_MAX_BATCH_K * Q4_T2_DIM];
    float                rp_x_d[Q4_T2_MAX_BATCH_K * (Q4_T2_DIM / 64u)];
    int32_t              rp_x_sum[Q4_T2_MAX_BATCH_K * (Q4_T2_DIM / 64u)];
    float                rp_g[Q4_T2_MAX_BATCH_K * Q4_T2_MAX_INTER];
    float                rp_u[Q4_T2_MAX_BATCH_K * Q4_T2_MAX_INTER];
    int8_t               rp_h_q[Q4_T2_MAX_BATCH_K * Q4_T2_MAX_INTER];
    float                rp_h_d[Q4_T2_MAX_BATCH_K * (Q4_T2_MAX_INTER / 64u)];
    int32_t              rp_h_sum[Q4_T2_MAX_BATCH_K * (Q4_T2_MAX_INTER / 64u)];

    /* Work-steal index */
    _Atomic uint32_t     next_job;

    /* Dispatch audit counters (#103: verify scalar_fallback_calls == 0!) */
    _Atomic uint64_t     stat_fast_tile32;
    _Atomic uint64_t     stat_fast_legacy;
    _Atomic uint64_t     stat_scalar_fallback;
#if defined(__ANDROID__)
    _Atomic int32_t          worker_tids[Q4_T2_MAX_THREADS];
    _Atomic bool             adpf_tried;
    void                    *adpf_dl;
    APerformanceHintSession *adpf_sess;
    q4_adpf_close_fn         adpf_close;
#endif
};

static inline uint8_t t2_classify_mat(uint16_t qt, uint8_t layout, uint32_t K) {
    if (t2_is_fast_trellis32(qt, layout, K)) return 3u;
    if (t2_is_fast_tile32(qt, layout, K))    return 2u;
    if (t2_is_fast_legacy(qt, layout, K))    return 1u;
    return 0u;
}

static inline void t2_record_mat_kind(q4_tier2_engine_t *eng, uint8_t kind) {
    if (kind >= 2u)      atomic_fetch_add_explicit(&eng->stat_fast_tile32, 1u, memory_order_relaxed);
    else if (kind == 1u) atomic_fetch_add_explicit(&eng->stat_fast_legacy, 1u, memory_order_relaxed);
    else                 atomic_fetch_add_explicit(&eng->stat_scalar_fallback, 1u, memory_order_relaxed);
}

static inline void t2_dispatch_mat_rows(uint8_t kind, uint16_t qt, uint8_t layout, uint32_t eflags,
                                        int8_t bias, const uint8_t *base, const uint32_t *poff,
                                        uint32_t K, const float *xf,
                                        const int8_t *xq, const float *xd, const int32_t *xsum,
                                        uint32_t M, uint32_t r0, uint32_t r1,
                                        float *out, uint32_t out_stride, float *row_tmp) {
    if (kind == 3u) {
        t2_trellis32_gemm_rows(qt, base, K, xq, xd, M, r0, r1, out, out_stride);
    } else if (kind == 2u) {
        t2_tile32_gemm_rows(qt, base, K, xq, xd, xsum, M, r0, r1, out, out_stride);
#if defined(Q4_T2_HAS_EXT_DEQUANT)
    } else if (kind == 1u) {
        t2_legacy_fast_gemm_rows(qt, layout, bias, base, poff, K, xf, M, r0, r1, out, out_stride);
#endif
    } else {
        t2_fallback_gemm_rows(qt, layout, eflags, bias, base, poff, K, xf, M, r0, r1, out, out_stride, row_tmp);
    }
}

/* #207/#219: 1.23x prime-weighted 32-row tile-aligned row split for SM8850 Oryon v3
 * 6T pool [2..7] = 4p@3.63GHz (wid 0..3, 18.5w each) + 2P@4.61GHz (wid 4..5, 23.0w each).
 * Eliminates fixed-split tail straggler & prevents duplicate TRELLIS32/TILE32 warmup. */
static inline void t2_prime_row_range(uint32_t total_rows, uint32_t wid, uint32_t nw,
                                      uint32_t *out_r0, uint32_t *out_r1) {
    if (nw == 6u && (total_rows & 31u) == 0u && total_rows >= 192u) {
        const uint32_t nt = total_rows >> 5;
        if (nt == 64u) {
            /* Exact symmetric 1.20x split: [320,320,320,320,384,384] = 2048 rows */
            static const uint32_t c64[7] = { 0u, 10u, 20u, 30u, 40u, 52u, 64u };
            *out_r0 = c64[wid] << 5;
            *out_r1 = c64[wid + 1u] << 5;
            return;
        }
        /* Normalized weights [18.5,18.5,18.5,18.5,23,23] (sum=120 -> 1.243x prime/perf) */
        static const uint32_t cw[7] = { 0u, 185u, 370u, 555u, 740u, 970u, 1200u };
        uint32_t t0 = (nt * cw[wid] + 600u) / 1200u;
        uint32_t t1 = (nt * cw[wid + 1u] + 600u) / 1200u;
        *out_r0 = t0 << 5;
        *out_r1 = t1 << 5;
        return;
    }
    if ((total_rows & 31u) == 0u && (total_rows >> 5) >= nw) {
        const uint32_t nt = total_rows >> 5;
        *out_r0 = ((nt * wid) / nw) << 5;
        *out_r1 = ((nt * (wid + 1u)) / nw) << 5;
        return;
    }
    *out_r0 = (total_rows * wid) / nw;
    *out_r1 = (total_rows * (wid + 1u)) / nw;
}

static void pin_worker_core(uint32_t wid) {
#if defined(__linux__)
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 0) return;
    /* SM8850 Oryon verified #62 optimum: cores [2..7] (2P + 4p), avoiding core 0/1 IRQ noise.
     * #1519: On 4..7-core hosts, strictly avoid cpu0 (IRQ core) via [1..ncpu-1]; fallback <4. */
    int target;
    if (ncpu >= 8)      target = (int)(2u + (wid % 6u));
    else if (ncpu >= 4) target = (int)(1u + (wid % (uint32_t)(ncpu - 1)));
    else                target = (int)(wid % (uint32_t)ncpu);
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(target, &cs);
    (void)sched_setaffinity(0, sizeof(cs), &cs);
#else
    (void)wid;
#endif
}

static uint32_t gather_active_tokens(const q4_tier2_job_t *j, const float *w_in,
                                     uint32_t batch_k, uint8_t *tidx, float *tw) {
    uint32_t M = 0;
    const float *wr = w_in + (size_t)j->mb_entry_idx * batch_k;
    for (uint32_t t = 0; t < batch_k && t < Q4_T2_MAX_BATCH_K; t++) {
        if ((j->token_mask_lo & (1u << t)) != 0u) {
            float wt = wr[t];
            if (wt != 0.0f) { tidx[M] = (uint8_t)t; tw[M] = wt; M++; }
        }
    }
    return M;
}

static void eval_whole_expert_steal(q4_tier2_engine_t *eng, const q4_tier2_job_t *j,
                                    t2_worker_scratch_t *ws) {
    const q4_expert_desc_t *ed = j->desc;
    const uint8_t *eb = j->weights_ptr;
    const uint32_t inter = eng->inter_dim;
    if (!ed || !eb) return;

    uint8_t tidx[Q4_T2_MAX_BATCH_K];
    float   tw[Q4_T2_MAX_BATCH_K];
    uint32_t M = gather_active_tokens(j, eng->w_in, eng->batch_k, tidx, tw);
    if (M == 0u) return;

    const uint8_t kg = t2_classify_mat(ed->gate_qtype, ed->layout_mode, Q4_T2_DIM);
    const uint8_t ku = t2_classify_mat(ed->up_qtype,   ed->layout_mode, Q4_T2_DIM);
    const uint8_t kd = t2_classify_mat(ed->down_qtype, ed->layout_mode, inter);
    t2_record_mat_kind(eng, kg);
    t2_record_mat_kind(eng, ku);
    t2_record_mat_kind(eng, kd);

    const float inv_sh = t2_exp2_neg_bias(ed->scale_exp_bias);
    const uint32_t fwht_gu = (ed->flags & Q4_EFLAG_FWHT_GATE_UP) ? ed->fwht_block_size : 0u;
    const uint32_t fwht_dn = (ed->flags & Q4_EFLAG_FWHT_DOWN)    ? ed->fwht_block_size : 0u;

    for (uint32_t m = 0; m < M; m++) {
        float *xr = ws->x_rot + (size_t)m * Q4_T2_DIM;
        memcpy(xr, eng->x_in + (size_t)tidx[m] * Q4_T2_DIM, Q4_T2_DIM * sizeof(float));
        if (fwht_gu) t2_fwht_apply(xr, Q4_T2_DIM, fwht_gu, ed->flags, ed->fwht_seed);
        if (kg >= 2u || ku >= 2u) {
            t2_quant_q8_g64(xr, Q4_T2_DIM, inv_sh,
                            ws->x_q   + (size_t)m * Q4_T2_DIM,
                            ws->x_d   + (size_t)m * (Q4_T2_DIM / 64u),
                            ws->x_sum + (size_t)m * (Q4_T2_DIM / 64u));
        }
    }

    t2_dispatch_mat_rows(kg, ed->gate_qtype, ed->layout_mode, ed->flags, ed->scale_exp_bias,
                         eb + ed->gate_off, ed->gate_plane_off, Q4_T2_DIM,
                         ws->x_rot, ws->x_q, ws->x_d, ws->x_sum, M, 0u, inter,
                         ws->g_buf, inter, ws->row_dq);
    t2_dispatch_mat_rows(ku, ed->up_qtype, ed->layout_mode, ed->flags, ed->scale_exp_bias,
                         eb + ed->up_off, ed->up_plane_off, Q4_T2_DIM,
                         ws->x_rot, ws->x_q, ws->x_d, ws->x_sum, M, 0u, inter,
                         ws->u_buf, inter, ws->row_dq);

    for (uint32_t m = 0; m < M; m++) {
        float *gm = ws->g_buf + (size_t)m * inter;
        const float *um = ws->u_buf + (size_t)m * inter;
        t2_swiglu_inplace(gm, um, inter);
        if (fwht_dn) t2_fwht_apply(gm, inter, fwht_dn, ed->flags, ed->fwht_seed);
        if (kd >= 2u) {
            t2_quant_q8_g64(gm, inter, inv_sh,
                            ws->h_q   + (size_t)m * inter,
                            ws->h_d   + (size_t)m * (inter / 64u),
                            ws->h_sum + (size_t)m * (inter / 64u));
        }
    }

    t2_dispatch_mat_rows(kd, ed->down_qtype, ed->layout_mode, ed->flags, ed->scale_exp_bias,
                         eb + ed->down_off, ed->down_plane_off, inter,
                         ws->g_buf, ws->h_q, ws->h_d, ws->h_sum, M, 0u, Q4_T2_DIM,
                         ws->y_tmp, Q4_T2_DIM, ws->row_dq);

    for (uint32_t m = 0; m < M; m++) {
        t2_axpy_f32(ws->y_acc + (size_t)tidx[m] * Q4_T2_DIM,
                    ws->y_tmp + (size_t)m * Q4_T2_DIM, tw[m], Q4_T2_DIM);
    }
}

static void run_worker_phase(q4_tier2_engine_t *eng, uint32_t wid) {
    const uint32_t nw = eng->cur_nw ? eng->cur_nw
                                    : atomic_load_explicit(&eng->n_threads, memory_order_acquire);
    if (wid >= nw) return;
    t2_worker_scratch_t *ws = eng->ws[wid];
    switch (eng->phase) {
        case T2_PH_GATE_UP: {
            const q4_expert_desc_t *ed = eng->cur_job->desc;
            const uint8_t *eb = eng->cur_job->weights_ptr;
            const uint32_t inter = eng->inter_dim;
            uint32_t r0 = 0u, r1 = 0u;
            t2_prime_row_range(inter, wid, nw, &r0, &r1);
            if (r0 >= r1) break;
            t2_dispatch_mat_rows(eng->cur_kind_g, ed->gate_qtype, ed->layout_mode, ed->flags,
                                 ed->scale_exp_bias, eb + ed->gate_off, ed->gate_plane_off,
                                 Q4_T2_DIM, eng->rp_x_rot, eng->rp_x_q, eng->rp_x_d, eng->rp_x_sum,
                                 eng->cur_M, r0, r1, eng->rp_g, inter, ws->row_dq);
            t2_dispatch_mat_rows(eng->cur_kind_u, ed->up_qtype, ed->layout_mode, ed->flags,
                                 ed->scale_exp_bias, eb + ed->up_off, ed->up_plane_off,
                                 Q4_T2_DIM, eng->rp_x_rot, eng->rp_x_q, eng->rp_x_d, eng->rp_x_sum,
                                 eng->cur_M, r0, r1, eng->rp_u, inter, ws->row_dq);
            for (uint32_t m = 0; m < eng->cur_M; m++) {
                float *gm = eng->rp_g + (size_t)m * inter;
                const float *um = eng->rp_u + (size_t)m * inter;
                t2_swiglu_inplace(gm + r0, um + r0, r1 - r0);
            }
            break;
        }
        case T2_PH_DOWN_ACC: {
            const q4_expert_desc_t *ed = eng->cur_job->desc;
            const uint8_t *eb = eng->cur_job->weights_ptr;
            const uint32_t inter = eng->inter_dim;
            uint32_t r0 = 0u, r1 = 0u;
            t2_prime_row_range(Q4_T2_DIM, wid, nw, &r0, &r1);
            if (r0 >= r1) break;
            t2_dispatch_mat_rows(eng->cur_kind_d, ed->down_qtype, ed->layout_mode, ed->flags,
                                 ed->scale_exp_bias, eb + ed->down_off, ed->down_plane_off,
                                 inter, eng->rp_g, eng->rp_h_q, eng->rp_h_d, eng->rp_h_sum,
                                 eng->cur_M, r0, r1, ws->y_tmp, Q4_T2_DIM, ws->row_dq);
            /* Disjoint column slice [r0..r1) -> zero contention writing directly into y_out! */
            for (uint32_t m = 0; m < eng->cur_M; m++) {
                t2_axpy_f32(eng->y_out + (size_t)eng->cur_tidx[m] * Q4_T2_DIM + r0,
                            ws->y_tmp + (size_t)m * Q4_T2_DIM + r0,
                            eng->cur_tw[m], r1 - r0);
            }
            break;
        }
        case T2_PH_STEAL_FULL: {
            /* Deterministic static strided assignment -> bit-exact FP32 reduction order (#204) */
            memset(ws->y_acc, 0, (size_t)eng->batch_k * Q4_T2_DIM * sizeof(float));
            for (uint32_t ji = wid; ji < eng->n_jobs; ji += nw) {
                eval_whole_expert_steal(eng, &eng->jobs[ji], ws);
            }
            break;
        }
        case T2_PH_REDUCE: {
            size_t tot = (size_t)eng->batch_k * Q4_T2_DIM;
            size_t i0 = (tot * wid) / nw;
            size_t i1 = (tot * (wid + 1u)) / nw;
            size_t i = i0;
#if defined(Q4_T2_ARM64_NEON)
            for (; i + 4u <= i1; i += 4u) {
                float32x4_t s = vld1q_f32(eng->y_out + i);
                for (uint32_t w = 0; w < nw; w++) s = vaddq_f32(s, vld1q_f32(eng->ws[w]->y_acc + i));
                vst1q_f32(eng->y_out + i, s);
            }
#endif
            for (; i < i1; i++) {
                float s = 0.0f;
                for (uint32_t w = 0; w < nw; w++) s += eng->ws[w]->y_acc[i];
                eng->y_out[i] += s;
            }
            break;
        }
        default: break;
    }
}

typedef struct t2_warg { q4_tier2_engine_t *eng; uint32_t wid; } t2_warg_t;

static void *t2_worker_entry(void *vp) {
    t2_warg_t a = *(const t2_warg_t *)vp;
    free(vp);
    q4_tier2_engine_t *eng = a.eng;
    pin_worker_core(a.wid);
#if defined(__ANDROID__)
    if (a.wid < Q4_T2_MAX_THREADS) {
        atomic_store_explicit(&eng->worker_tids[a.wid], (int32_t)syscall(SYS_gettid), memory_order_release);
    }
#endif

    uint64_t seen = 0ULL;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&eng->epoch, memory_order_acquire);
        uint32_t sp = 0;
        while (cur == seen) {
            if (atomic_load_explicit(&eng->stop, memory_order_acquire)) return NULL;
            if (++sp >= Q4_T2_SPIN_ITERS) {
                /* #1519: Capture futex prewake epoch BEFORE seq_cst epoch/stop recheck (0 lost wakes) */
                uint32_t pw_ep = q4_prewake_epoch(&eng->prewake);
                if (atomic_load_explicit(&eng->epoch, memory_order_seq_cst) == seen &&
                    !atomic_load_explicit(&eng->stop, memory_order_acquire)) {
                    (void)q4_prewake_wait(&eng->prewake, pw_ep, 0u, NULL);
                }
                sp = 0;
            } else {
#if defined(__aarch64__)
                __asm__ volatile("yield" ::: "memory");
#endif
            }
            cur = atomic_load_explicit(&eng->epoch, memory_order_acquire);
        }
        seen = cur;
        run_worker_phase(eng, a.wid);
        uint32_t d = atomic_fetch_add_explicit(&eng->done_cnt, 1u, memory_order_acq_rel) + 1u;
        uint32_t nt = atomic_load_explicit(&eng->n_threads, memory_order_acquire);
        if (nt > 1u && d >= nt - 1u) {
            pthread_mutex_lock(&eng->mu);
            pthread_cond_signal(&eng->cv_done);
            pthread_mutex_unlock(&eng->mu);
        }
    }
}

static void t2_dispatch(q4_tier2_engine_t *eng, t2_phase_t ph) {
    eng->phase = ph;
    uint32_t nt = atomic_load_explicit(&eng->n_threads, memory_order_acquire);
    if (nt <= 1u || eng->cur_nw <= 1u) {
        run_worker_phase(eng, 0u);
        return;
    }
    atomic_store_explicit(&eng->done_cnt, 0u, memory_order_release);
    atomic_fetch_add_explicit(&eng->epoch, 1u, memory_order_seq_cst);
    (void)q4_prewake_signal(&eng->prewake);
    run_worker_phase(eng, 0u);
    uint32_t want = nt - 1u;
    uint32_t sp = 0;
    while (atomic_load_explicit(&eng->done_cnt, memory_order_acquire) < want) {
        if (++sp >= Q4_T2_SPIN_ITERS) {
            pthread_mutex_lock(&eng->mu);
            while (atomic_load_explicit(&eng->done_cnt, memory_order_acquire) < want) {
                pthread_cond_wait(&eng->cv_done, &eng->mu);
            }
            pthread_mutex_unlock(&eng->mu);
            break;
        }
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
    }
}

q4_tier2_engine_t *q4_tier2_create(uint32_t inter_dim, uint32_t n_threads) {
    if (inter_dim == 0u) inter_dim = Q4_EXPERT_INTER;
    /* #129: Enforce 128-element alignment for FWHT-128/64/32, Q8_G64, and 16-wide NEON loops. */
    if (inter_dim > Q4_T2_MAX_INTER || (inter_dim % 128u) != 0u) return NULL;
    if (n_threads == 0u || n_threads > Q4_T2_MAX_THREADS) n_threads = Q4_T2_MAX_THREADS;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0 && (uint32_t)ncpu < n_threads) n_threads = (uint32_t)ncpu;
    if (n_threads < 1u) n_threads = 1u;

    q4_tier2_engine_t *eng = (q4_tier2_engine_t *)calloc(1, sizeof(*eng));
    if (!eng) return NULL;
    atomic_init(&eng->n_threads, 1u);
    atomic_init(&eng->active_threads, 1u);
    eng->cur_nw    = 1u;
    eng->inter_dim = inter_dim;
    pthread_mutex_init(&eng->mu, NULL);
    pthread_cond_init(&eng->cv_done, NULL);
    q4_prewake_init(&eng->prewake);
    atomic_init(&eng->epoch, 0ULL);
    atomic_init(&eng->done_cnt, 0u);
    atomic_init(&eng->stop, false);
    atomic_init(&eng->next_job, 0u);
    atomic_init(&eng->stat_fast_tile32, 0ULL);
    atomic_init(&eng->stat_fast_legacy, 0ULL);
    atomic_init(&eng->stat_scalar_fallback, 0ULL);

    for (uint32_t i = 0; i < n_threads; i++) {
        void *p = NULL;
        if (posix_memalign(&p, 64u, sizeof(t2_worker_scratch_t)) != 0 || !p) {
            atomic_store_explicit(&eng->n_threads, 1u, memory_order_release);
            q4_tier2_destroy(eng);
            return NULL;
        }
        memset(p, 0, sizeof(t2_worker_scratch_t));
        eng->ws[i] = (t2_worker_scratch_t *)p;
    }

    uint32_t created = 1u;
    for (uint32_t i = 1u; i < n_threads; i++) {
        t2_warg_t *wa = (t2_warg_t *)malloc(sizeof(*wa));
        if (!wa) break;
        wa->eng = eng; wa->wid = i;
        if (pthread_create(&eng->threads[i], NULL, t2_worker_entry, wa) != 0) {
            free(wa);
            break;
        }
        created = i + 1u;
    }
    atomic_store_explicit(&eng->n_threads, created, memory_order_release);
    atomic_store_explicit(&eng->active_threads, created, memory_order_release);
    eng->cur_nw = created;
    return eng;
}

void q4_tier2_destroy(q4_tier2_engine_t *eng) {
    if (!eng) return;
    uint32_t nt = atomic_load_explicit(&eng->n_threads, memory_order_acquire);
    atomic_store_explicit(&eng->stop, true, memory_order_seq_cst);
    q4_prewake_shutdown(&eng->prewake);
    for (uint32_t i = 1u; i < nt; i++) {
        if (eng->threads[i]) pthread_join(eng->threads[i], NULL);
    }
    for (uint32_t i = 0; i < Q4_T2_MAX_THREADS; i++) free(eng->ws[i]);
#if defined(__ANDROID__)
    if (eng->adpf_sess && eng->adpf_close) {
        eng->adpf_close(eng->adpf_sess);
        eng->adpf_sess = NULL;
    }
    if (eng->adpf_dl) {
        dlclose(eng->adpf_dl);
        eng->adpf_dl = NULL;
    }
#endif
    q4_prewake_destroy(&eng->prewake);
    pthread_mutex_destroy(&eng->mu);
    pthread_cond_destroy(&eng->cv_done);
    free(eng);
}

void q4_tier2_set_active_threads(q4_tier2_engine_t *eng, uint32_t max_threads) {
    if (!eng) return;
    uint32_t nt = atomic_load_explicit(&eng->n_threads, memory_order_acquire);
    if (max_threads == 0u || max_threads > nt) max_threads = nt;
    atomic_store_explicit(&eng->active_threads, max_threads, memory_order_release);
}

uint32_t q4_tier2_get_active_threads(const q4_tier2_engine_t *eng) {
    if (!eng) return 0u;
    uint32_t nt = atomic_load_explicit(&eng->n_threads, memory_order_acquire);
    uint32_t v = atomic_load_explicit(&eng->active_threads, memory_order_acquire);
    return (v == 0u || v > nt) ? nt : v;
}

void q4_tier2_get_stats(const q4_tier2_engine_t *eng, q4_tier2_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eng) return;
    out->fast_tile32_calls     = atomic_load_explicit(&eng->stat_fast_tile32, memory_order_relaxed);
    out->fast_legacy_calls     = atomic_load_explicit(&eng->stat_fast_legacy, memory_order_relaxed);
    out->scalar_fallback_calls = atomic_load_explicit(&eng->stat_scalar_fallback, memory_order_relaxed);
}

void q4_tier2_reset_stats(q4_tier2_engine_t *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->stat_fast_tile32, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&eng->stat_fast_legacy, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&eng->stat_scalar_fallback, 0ULL, memory_order_relaxed);
}

void q4_tier2_prewake(q4_tier2_engine_t *eng) {
    if (!eng || atomic_load_explicit(&eng->n_threads, memory_order_acquire) <= 1u) return;
    (void)q4_prewake_signal(&eng->prewake);
}

#if defined(__ANDROID__)
/* #281: Runtime dlopen ADPF performance hint session (0 new DT_NEEDED; 10 ms target for 6T Oryon pool) */
static void t2_adpf_maybe_init(q4_tier2_engine_t *eng) {
    if (atomic_load_explicit(&eng->adpf_tried, memory_order_acquire)) return;
    uint32_t nt = atomic_load_explicit(&eng->n_threads, memory_order_acquire);
    int32_t tids[Q4_T2_MAX_THREADS];
    tids[0] = (int32_t)syscall(SYS_gettid);
    for (uint32_t i = 1u; i < nt; i++) {
        int32_t tid = atomic_load_explicit(&eng->worker_tids[i], memory_order_acquire);
        if (tid <= 0) return; /* wait until worker thread publishes its Linux TID */
        tids[i] = tid;
    }
    pthread_mutex_lock(&eng->mu);
    if (!atomic_load_explicit(&eng->adpf_tried, memory_order_relaxed)) {
        void *dl = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (dl) {
            q4_adpf_get_mgr_fn get_mgr = (q4_adpf_get_mgr_fn)(uintptr_t)dlsym(dl, "APerformanceHint_getManager");
            q4_adpf_create_fn  create  = (q4_adpf_create_fn)(uintptr_t)dlsym(dl, "APerformanceHint_createSession");
            q4_adpf_close_fn   close_f = (q4_adpf_close_fn)(uintptr_t)dlsym(dl, "APerformanceHint_closeSession");
            APerformanceHintManager *mgr = (get_mgr && create && close_f) ? get_mgr() : NULL;
            APerformanceHintSession *sess = mgr ? create(mgr, tids, (size_t)nt, 10000000LL) : NULL;
            if (sess) {
                eng->adpf_dl    = dl;
                eng->adpf_sess  = sess;
                eng->adpf_close = close_f;
            } else {
                dlclose(dl);
            }
        }
        atomic_store_explicit(&eng->adpf_tried, true, memory_order_release);
    }
    pthread_mutex_unlock(&eng->mu);
}
#endif

int q4_tier2_eval_batch(q4_tier2_engine_t *eng,
                        const float *x_in,
                        const float *weights_in,
                        uint32_t batch_k,
                        const q4_tier2_job_t *jobs,
                        uint32_t n_jobs,
                        float *y_out) {
    if (!eng || !x_in || !weights_in || !y_out || batch_k == 0u || batch_k > Q4_T2_MAX_BATCH_K) {
        return -1;
    }
    if (!jobs || n_jobs == 0u) return 0;
#if defined(__ANDROID__)
    t2_adpf_maybe_init(eng);
#endif

    memset(y_out, 0, (size_t)batch_k * Q4_T2_DIM * sizeof(float));
    uint32_t nt = atomic_load_explicit(&eng->n_threads, memory_order_acquire);
    uint32_t anw = atomic_load_explicit(&eng->active_threads, memory_order_acquire);
    if (anw == 0u || anw > nt) anw = nt;
    eng->cur_nw  = anw;
    eng->jobs    = jobs;
    eng->n_jobs  = n_jobs;
    eng->x_in    = x_in;
    eng->w_in    = weights_in;
    eng->batch_k = batch_k;
    eng->y_out   = y_out;

    if (n_jobs <= 8u) {
        /* Low-N decode regime (K=1 top_k=8): deterministic ascending row-parallel across all workers (#62/#204) */
        const uint32_t inter = eng->inter_dim;
        for (uint32_t ji = 0; ji < n_jobs; ji++) {
            const q4_tier2_job_t *j = &jobs[ji];
            const q4_expert_desc_t *ed = j->desc;
            if (!ed || !j->weights_ptr) continue;
            uint32_t M = gather_active_tokens(j, weights_in, batch_k, eng->cur_tidx, eng->cur_tw);
            if (M == 0u) continue;
            eng->cur_job    = j;
            eng->cur_M      = M;
            eng->cur_kind_g = t2_classify_mat(ed->gate_qtype, ed->layout_mode, Q4_T2_DIM);
            eng->cur_kind_u = t2_classify_mat(ed->up_qtype,   ed->layout_mode, Q4_T2_DIM);
            eng->cur_kind_d = t2_classify_mat(ed->down_qtype, ed->layout_mode, inter);
            t2_record_mat_kind(eng, eng->cur_kind_g);
            t2_record_mat_kind(eng, eng->cur_kind_u);
            t2_record_mat_kind(eng, eng->cur_kind_d);

            float inv_sh  = t2_exp2_neg_bias(ed->scale_exp_bias);
            uint32_t f_gu = (ed->flags & Q4_EFLAG_FWHT_GATE_UP) ? ed->fwht_block_size : 0u;
            uint32_t f_dn = (ed->flags & Q4_EFLAG_FWHT_DOWN)    ? ed->fwht_block_size : 0u;

            for (uint32_t m = 0; m < M; m++) {
                float *xr = eng->rp_x_rot + (size_t)m * Q4_T2_DIM;
                memcpy(xr, x_in + (size_t)eng->cur_tidx[m] * Q4_T2_DIM, Q4_T2_DIM * sizeof(float));
                if (f_gu) t2_fwht_apply(xr, Q4_T2_DIM, f_gu, ed->flags, ed->fwht_seed);
                if (eng->cur_kind_g >= 2u || eng->cur_kind_u >= 2u) {
                    t2_quant_q8_g64(xr, Q4_T2_DIM, inv_sh,
                                    eng->rp_x_q   + (size_t)m * Q4_T2_DIM,
                                    eng->rp_x_d   + (size_t)m * (Q4_T2_DIM / 64u),
                                    eng->rp_x_sum + (size_t)m * (Q4_T2_DIM / 64u));
                }
            }
            t2_dispatch(eng, T2_PH_GATE_UP);
            for (uint32_t m = 0; m < M; m++) {
                float *gm = eng->rp_g + (size_t)m * inter;
                if (f_dn) t2_fwht_apply(gm, inter, f_dn, ed->flags, ed->fwht_seed);
                if (eng->cur_kind_d >= 2u) {
                    t2_quant_q8_g64(gm, inter, inv_sh,
                                    eng->rp_h_q   + (size_t)m * inter,
                                    eng->rp_h_d   + (size_t)m * (inter / 64u),
                                    eng->rp_h_sum + (size_t)m * (inter / 64u));
                }
            }
            t2_dispatch(eng, T2_PH_DOWN_ACC);
        }
    } else {
        /* Batch verify / prefill regime (N > 6): work-steal whole experts (#62: 27.1 us/exp) */
        atomic_store_explicit(&eng->next_job, 0u, memory_order_release);
        t2_dispatch(eng, T2_PH_STEAL_FULL);
        t2_dispatch(eng, T2_PH_REDUCE);
    }
    return 0;
}

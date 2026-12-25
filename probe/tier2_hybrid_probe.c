/* SPDX-License-Identifier: Apache-2.0 */
/*
 * tier2_hybrid_probe.c — Real-Silicon Tier-2 Warm-RAM Hybrid Offloading A/B Probe
 * Target: Redmagic 11 Pro (NX809J, SM8850 / Hexagon v81 + Adreno 840v2 + Oryon Gen 3)
 *
 * Compares the 4 real ways to execute ~5.0 GiB of Tier-2 warm-RAM MoE experts
 * residing outside Hexagon v81's 3.50 GiB 32-bit DSP VA ceiling:
 *   Path 1: CPU copy Tier-2 -> Tier-1 (memcpy / ARM64 stnp / +dc cvac) + NPU uDMA srcbypass=1 (3x DRAM)
 *   Path 2: Dynamic fastrpc_mmap / fastrpc_munmap zero-copy remap (2/16/64/512 MiB, unloaded & under 3 GiB VA pressure)
 *   Path 3: In-place Oryon Gen 3 CPU NEON sdot (vdotq_s32) W4_G64 SwiGLU expert GEMV (1x DRAM, 4 KB output)
 *   Path 4: In-place Adreno 840v2 OpenCL (CL_MEM_ION_HOST_PTR_QCOM zero-copy) W4_G64 SwiGLU expert GEMV (1x DRAM, 4 KB output)
 * Plus: ABBA-interleaved concurrent Full-SoC NoC contention matrix with NPU uDMA srcbypass=1!
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <arm_neon.h>

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>

#include "remote.h"
#include "rpcmem.h"
#include "npu_probe.h"

/* Qwen4-35B-A3B exact expert geometry (matches include/q4_format.h) */
#define EXP_H          2048u
#define EXP_I          512u
#define EXP_GRP        64u
#define EXP_W_PER_MAT  (EXP_H * EXP_I)                 /* 1,048,576 weights */
#define EXP_G_PER_MAT  (EXP_W_PER_MAT / EXP_GRP)       /* 16,384 groups of 64 */
#define EXP_Q4_BYTES   (EXP_W_PER_MAT / 2u)            /* 524,288 B packed nibbles */
#define EXP_D_BYTES    (EXP_G_PER_MAT * 2u)            /* 32,768 B fp16 scales */
#define EXP_MAT_BYTES  (EXP_Q4_BYTES + EXP_D_BYTES)    /* 557,056 B (544 KiB) */
#define EXP_W4_BYTES   (3u * EXP_MAT_BYTES)            /* 1,671,168 B (1.594 MiB / 1.671 MB) */
#define EXP_W3_BYTES   ((3u * EXP_W_PER_MAT / 64u) * 26u)  /* 1,277,952 B (1.219 MiB) */
#define EXP_IQ3_EXACT  ((3u * EXP_W_PER_MAT / 256u) * 98u) /* 1,204,224 B (1.148 MiB) */
#define EXP_IQ3_NOM    (1236992u)                          /* 1.180 MiB (302 * 4096 B) */

/* Pool count: 152 cold experts = 254,017,536 B (242.25 MiB) >> L2/SLC */
#define POOL_N_EXP     152u
#define POOL_BYTES     (256ull * 1024ull * 1024ull)
/* Disjoint CPU pool: 228 cold experts = 381.0 MB -> 38 disjoint experts (63.5 MB) per thread at 6T! */
#define CPU_POOL_N_EXP 228u
#define CPU_POOL_BYTES (384ull * 1024ull * 1024ull)
#define DSP_BUF_BYTES  (192ull * 1024ull * 1024ull)
#define T1_DST_BYTES   (128ull * 1024ull * 1024ull)
#define T1_RING_BYTES  (8ull * 1024ull * 1024ull)

/* Per-expert byte offsets inside EXP_W4_BYTES (all 4KB-aligned) */
#define OFF_GATE_Q4    0u
#define OFF_GATE_D     (OFF_GATE_Q4 + EXP_Q4_BYTES)
#define OFF_UP_Q4      (EXP_MAT_BYTES)
#define OFF_UP_D       (OFF_UP_Q4 + EXP_Q4_BYTES)
#define OFF_DOWN_Q4    (2u * EXP_MAT_BYTES)
#define OFF_DOWN_D     (OFF_DOWN_Q4 + EXP_Q4_BYTES)

/* Qualcomm DMA-BUF/ION zero-copy OpenCL constants */
#ifndef CL_MEM_EXT_HOST_PTR_QCOM
#define CL_MEM_EXT_HOST_PTR_QCOM (1u << 29)
#endif
#ifndef CL_MEM_HOST_WRITEBACK_QCOM
#define CL_MEM_HOST_WRITEBACK_QCOM 0x40A5
#endif
#ifndef CL_MEM_HOST_UNCACHED_QCOM
#define CL_MEM_HOST_UNCACHED_QCOM 0x40A4
#endif
#ifndef CL_MEM_HOST_IOCOHERENT_QCOM
#define CL_MEM_HOST_IOCOHERENT_QCOM 0x40A9
#endif
#ifndef CL_MEM_ION_HOST_PTR_QCOM
#define CL_MEM_ION_HOST_PTR_QCOM 0x40A8
#endif
#ifndef CL_MEM_DMABUF_HOST_PTR_QCOM
#define CL_MEM_DMABUF_HOST_PTR_QCOM 0x4117
#endif

typedef struct {
    cl_uint allocation_type;
    cl_uint host_cache_policy;
} qcom_ext_host_ptr_t;

typedef struct {
    qcom_ext_host_ptr_t ext_host_ptr;
    int filedesc;
    void *hostptr;
} qcom_fd_host_ptr_t;

typedef int (*fastrpc_mmap_fn)(int domain, int fd, void *addr, int offset, size_t length, int flags);
typedef int (*fastrpc_munmap_fn)(int domain, int fd, void *addr, size_t length);

static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline double now_us(void) {
    return now_s() * 1e6;
}

static long read_meminfo_kb(const char *key) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    size_t klen = strlen(key);
    long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0 && line[klen] == ':') {
            sscanf(line + klen + 1, "%ld", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static double read_batt_temp_c(void) {
    FILE *f = fopen("/sys/class/power_supply/battery/temp", "r");
    if (!f) return -999.0;
    long v = -9990;
    if (fscanf(f, "%ld", &v) != 1) v = -9990;
    fclose(f);
    return (double)v / 10.0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void print_stats_us(const char *tag, double *vals, int n, double *med_out) {
    if (n <= 0) return;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += tmp[i];
    double med = (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    if (med_out) *med_out = med;
    printf("    %-28s: min=%8.1f | med=%8.1f | mean=%8.1f | max=%8.1f us (n=%d)\n",
           tag, tmp[0], med, sum / n, tmp[n - 1], n);
    free(tmp);
}

/* Fill buffer with REAL quantized weight entropy from staged qwen4_iq3xxs.q4rm (no synthetic zeros!) */
static int fill_real_weight_entropy(uint8_t *buf, size_t len, off_t file_off, uint64_t seed) {
    const char *path = "/data/local/tmp/q4/qwen4_iq3xxs.q4rm";
    int fd = open(path, O_RDONLY);
    int used_real = 0;
    if (fd >= 0) {
        size_t done = 0;
        while (done < len) {
            ssize_t r = pread(fd, buf + done, len - done, file_off + (off_t)done);
            if (r <= 0) break;
            done += (size_t)r;
        }
        posix_fadvise(fd, file_off, (off_t)done, POSIX_FADV_DONTNEED);
        close(fd);
        if (done == len) used_real = 1;
    }
    if (!used_real) {
        uint64_t x = seed;
        uint64_t *p = (uint64_t *)buf;
        size_t n = len / 8;
        for (size_t i = 0; i < n; i++) {
            x += 0x9e3779b97f4a7c15ull;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            p[i] = z ^ (z >> 31);
        }
    }
    return used_real;
}

/* Sanitize FP16 group scales in W4_G64 expert pool into finite normal small range (~0.002..0.06) */
static void sanitize_w4_scales(uint8_t *pool, uint32_t n_exp) {
    for (uint32_t e = 0; e < n_exp; e++) {
        uint8_t *base = pool + (size_t)e * EXP_W4_BYTES;
        uint32_t offs[3] = { OFF_GATE_D, OFF_UP_D, OFF_DOWN_D };
        for (int m = 0; m < 3; m++) {
            uint16_t *d = (uint16_t *)(base + offs[m]);
            for (uint32_t g = 0; g < EXP_G_PER_MAT; g++) {
                uint16_t raw = d[g];
                uint16_t exp = (uint16_t)(6u + ((raw >> 10) & 3u)); /* 2^-9 .. 2^-6 (~0.002..0.015) */
                uint16_t mant = raw & 0x03FFu;
                d[g] = (uint16_t)((exp << 10) | mant); /* positive scales */
            }
        }
    }
}

/* Cache clean to Point of Coherency (PoC) on ARM64 */
static inline void arm64_clean_dcache_poc(const void *ptr, size_t len) {
    const uintptr_t step = 64;
    uintptr_t p = (uintptr_t)ptr & ~(step - 1);
    uintptr_t end = (uintptr_t)ptr + len;
    for (; p < end; p += step) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

/* Non-temporal streaming copy using ARM64 ldnp/stnp (avoids write-allocate RFO!) */
static void arm64_copy_stnp(uint8_t * restrict dst, const uint8_t * restrict src, size_t len) {
    size_t n64 = len & ~63ull;
    const uint8_t *s = src;
    uint8_t *d = dst;
    const uint8_t *send = src + n64;
    while (s < send) {
        uint64_t r0, r1, r2, r3, r4, r5, r6, r7;
        __asm__ volatile(
            "ldnp %0, %1, [%8, #0]\n"
            "ldnp %2, %3, [%8, #16]\n"
            "ldnp %4, %5, [%8, #32]\n"
            "ldnp %6, %7, [%8, #48]\n"
            "stnp %0, %1, [%9, #0]\n"
            "stnp %2, %3, [%9, #16]\n"
            "stnp %4, %5, [%9, #32]\n"
            "stnp %6, %7, [%9, #48]\n"
            : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3),
              "=&r"(r4), "=&r"(r5), "=&r"(r6), "=&r"(r7)
            : "r"(s), "r"(d)
            : "memory"
        );
        s += 64;
        d += 64;
    }
    if (len > n64) memcpy(d, s, len - n64);
}

/* NEON streaming read (raw CPU BW baseline) */
static uint64_t cpu_neon_read_stream(const uint8_t *ptr, size_t n_bytes) {
    size_t n_blk = n_bytes >> 7;
    const uint64_t *p = (const uint64_t *)ptr;
    uint64x2_t a0 = vdupq_n_u64(0), a1 = vdupq_n_u64(0);
    uint64x2_t a2 = vdupq_n_u64(0), a3 = vdupq_n_u64(0);
    for (size_t i = 0; i < n_blk; i++) {
        uint64x2_t x0 = vld1q_u64(p + 0);
        uint64x2_t x1 = vld1q_u64(p + 2);
        uint64x2_t x2 = vld1q_u64(p + 4);
        uint64x2_t x3 = vld1q_u64(p + 6);
        uint64x2_t x4 = vld1q_u64(p + 8);
        uint64x2_t x5 = vld1q_u64(p + 10);
        uint64x2_t x6 = vld1q_u64(p + 12);
        uint64x2_t x7 = vld1q_u64(p + 14);
        p += 16;
        a0 = veorq_u64(a0, veorq_u64(x0, x4));
        a1 = veorq_u64(a1, veorq_u64(x1, x5));
        a2 = veorq_u64(a2, veorq_u64(x2, x6));
        a3 = veorq_u64(a3, veorq_u64(x3, x7));
    }
    a0 = veorq_u64(veorq_u64(a0, a1), veorq_u64(a2, a3));
    return vgetq_lane_u64(a0, 0) ^ vgetq_lane_u64(a0, 1);
}

/* =========================================================================
 * W4_G64 Reference + Fast ARM64 NEON sdot (vdotq_s32) SwiGLU Expert Kernels
 * Layout per group of 64 weights (32 B q4 + 2 B fp16 d):
 *   bytes[0..31]: low nibble -> weights[0..31], high nibble -> weights[32..63]
 *   reconstruction (twos_comp): w = ((int)q - 8) * (float)d
 * ========================================================================= */
static void quantize_f32_to_q8_g64(const float *x, int8_t *xq, float *xd, uint32_t K) {
    uint32_t ng = K / 64u;
    for (uint32_t g = 0; g < ng; g++) {
        const float *xg = x + g * 64u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 64u; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
        xd[g] = scale;
        int8_t *qg = xq + g * 64u;
        for (uint32_t i = 0; i < 64u; i++) {
            int v = (int)lrintf(xg[i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qg[i] = (int8_t)v;
        }
    }
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static void w4g64_expert_ref_f32(const uint8_t *exp_ptr, const float *x, __fp16 *y_out) {
    float h[EXP_I];
    const uint8_t *gq = exp_ptr + OFF_GATE_Q4;
    const __fp16  *gd = (const __fp16 *)(exp_ptr + OFF_GATE_D);
    const uint8_t *uq = exp_ptr + OFF_UP_Q4;
    const __fp16  *ud = (const __fp16 *)(exp_ptr + OFF_UP_D);
    const uint32_t ng_h = EXP_H / 64u;
    for (uint32_t r = 0; r < EXP_I; r++) {
        float sg = 0.0f, su = 0.0f;
        for (uint32_t g = 0; g < ng_h; g++) {
            const uint8_t *bg = gq + (r * ng_h + g) * 32u;
            const uint8_t *bu = uq + (r * ng_h + g) * 32u;
            float dg = (float)gd[r * ng_h + g];
            float du = (float)ud[r * ng_h + g];
            const float *xg = x + g * 64u;
            float pg = 0.0f, pu = 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                pg += (float)((int)(bg[i] & 0x0Fu) - 8) * xg[i];
                pg += (float)((int)(bg[i] >> 4)    - 8) * xg[i + 32u];
                pu += (float)((int)(bu[i] & 0x0Fu) - 8) * xg[i];
                pu += (float)((int)(bu[i] >> 4)    - 8) * xg[i + 32u];
            }
            sg += pg * dg;
            su += pu * du;
        }
        h[r] = silu_f32(sg) * su;
    }
    const uint8_t *dq = exp_ptr + OFF_DOWN_Q4;
    const __fp16  *dd = (const __fp16 *)(exp_ptr + OFF_DOWN_D);
    const uint32_t ng_i = EXP_I / 64u;
    for (uint32_t r = 0; r < EXP_H; r++) {
        float sd = 0.0f;
        for (uint32_t g = 0; g < ng_i; g++) {
            const uint8_t *bd = dq + (r * ng_i + g) * 32u;
            float d = (float)dd[r * ng_i + g];
            const float *hg = h + g * 64u;
            float pd = 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                pd += (float)((int)(bd[i] & 0x0Fu) - 8) * hg[i];
                pd += (float)((int)(bd[i] >> 4)    - 8) * hg[i + 32u];
            }
            sd += pd * d;
        }
        y_out[r] = (__fp16)sd;
    }
}

/* Fast 4-row-at-a-time NEON sdot GEMV for W4_G64, M tokens (M in {1,2,4,8}) */
static void w4g64_gemv_rows_sdot_m1(
    const uint8_t * restrict q4,
    const __fp16  * restrict d_w,
    const int8_t  * restrict xq,
    const float   * restrict xd,
    float         * restrict out,
    uint32_t r0, uint32_t r1, uint32_t K
) {
    const uint32_t ng = K / 64u;
    const uint32_t row_qb = ng * 32u;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t  bias8  = vdupq_n_s8(8);
    const int32x4_t  zero32 = vdupq_n_s32(0);

    uint32_t r = r0;
    for (; r + 3u < r1; r += 4u) {
        const uint8_t *p0 = q4 + (size_t)(r + 0) * row_qb;
        const uint8_t *p1 = q4 + (size_t)(r + 1) * row_qb;
        const uint8_t *p2 = q4 + (size_t)(r + 2) * row_qb;
        const uint8_t *p3 = q4 + (size_t)(r + 3) * row_qb;
        const __fp16  *s0 = d_w + (size_t)(r + 0) * ng;
        const __fp16  *s1 = d_w + (size_t)(r + 1) * ng;
        const __fp16  *s2 = d_w + (size_t)(r + 2) * ng;
        const __fp16  *s3 = d_w + (size_t)(r + 3) * ng;
        float32x4_t fsum = vdupq_n_f32(0.0f);

        for (uint32_t g = 0; g < ng; g++) {
            const int8_t *xg = xq + g * 64u;
            int8x16_t x0 = vld1q_s8(xg + 0);
            int8x16_t x1 = vld1q_s8(xg + 16);
            int8x16_t x2 = vld1q_s8(xg + 32);
            int8x16_t x3 = vld1q_s8(xg + 48);

            #define DOT_ROW(p, acc) do { \
                uint8x16_t b0 = vld1q_u8((p) + g * 32u); \
                uint8x16_t b1 = vld1q_u8((p) + g * 32u + 16u); \
                int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b0, mask0f)), bias8); \
                int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b1, mask0f)), bias8); \
                int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), bias8); \
                int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), bias8); \
                int32x4_t t = vdotq_s32(zero32, w0, x0); \
                t = vdotq_s32(t, w1, x1); \
                t = vdotq_s32(t, w2, x2); \
                (acc) = vdotq_s32(t, w3, x3); \
            } while (0)

            int32x4_t a0, a1, a2, a3;
            DOT_ROW(p0, a0);
            DOT_ROW(p1, a1);
            DOT_ROW(p2, a2);
            DOT_ROW(p3, a3);
            #undef DOT_ROW

            int32x4_t p01 = vpaddq_s32(a0, a1);
            int32x4_t p23 = vpaddq_s32(a2, a3);
            int32x4_t dots = vpaddq_s32(p01, p23);

            float dx = xd[g];
            float sc_arr[4] = {
                (float)s0[g] * dx, (float)s1[g] * dx,
                (float)s2[g] * dx, (float)s3[g] * dx
            };
            fsum = vfmaq_f32(fsum, vcvtq_f32_s32(dots), vld1q_f32(sc_arr));
        }
        vst1q_f32(out + r, fsum);
    }
    for (; r < r1; r++) {
        const uint8_t *p = q4 + (size_t)r * row_qb;
        const __fp16  *s = d_w + (size_t)r * ng;
        float acc_f = 0.0f;
        for (uint32_t g = 0; g < ng; g++) {
            const int8_t *xg = xq + g * 64u;
            uint8x16_t b0 = vld1q_u8(p + g * 32u);
            uint8x16_t b1 = vld1q_u8(p + g * 32u + 16u);
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b0, mask0f)), bias8);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b1, mask0f)), bias8);
            int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), bias8);
            int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), bias8);
            int32x4_t t = vdotq_s32(zero32, w0, vld1q_s8(xg + 0));
            t = vdotq_s32(t, w1, vld1q_s8(xg + 16));
            t = vdotq_s32(t, w2, vld1q_s8(xg + 32));
            t = vdotq_s32(t, w3, vld1q_s8(xg + 48));
            acc_f += (float)vaddvq_s32(t) * ((float)s[g] * xd[g]);
        }
        out[r] = acc_f;
    }
}

/* Multi-token M in {2,4,8} GEMM reusing unpacked W4_G64 nibbles across M tokens */
static void w4g64_gemm_rows_sdot_multi(
    const uint8_t * restrict q4,
    const __fp16  * restrict d_w,
    const int8_t  * restrict xq, /* [M][K] */
    const float   * restrict xd, /* [M][K/64] */
    float         * restrict out, /* [M][R_stride] */
    uint32_t R_stride,
    uint32_t r0, uint32_t r1, uint32_t K, uint32_t M
) {
    const uint32_t ng = K / 64u;
    const uint32_t row_qb = ng * 32u;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t  bias8  = vdupq_n_s8(8);
    const int32x4_t  zero32 = vdupq_n_s32(0);

    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *p = q4 + (size_t)r * row_qb;
        const __fp16  *s = d_w + (size_t)r * ng;
        float acc[8] = {0};
        for (uint32_t g = 0; g < ng; g++) {
            uint8x16_t b0 = vld1q_u8(p + g * 32u);
            uint8x16_t b1 = vld1q_u8(p + g * 32u + 16u);
            int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b0, mask0f)), bias8);
            int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b1, mask0f)), bias8);
            int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), bias8);
            int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), bias8);
            float dw = (float)s[g];
            for (uint32_t m = 0; m < M; m++) {
                const int8_t *xg = xq + (size_t)m * K + g * 64u;
                int32x4_t t = vdotq_s32(zero32, w0, vld1q_s8(xg + 0));
                t = vdotq_s32(t, w1, vld1q_s8(xg + 16));
                t = vdotq_s32(t, w2, vld1q_s8(xg + 32));
                t = vdotq_s32(t, w3, vld1q_s8(xg + 48));
                acc[m] += (float)vaddvq_s32(t) * (dw * xd[(size_t)m * ng + g]);
            }
        }
        for (uint32_t m = 0; m < M; m++) {
            out[(size_t)m * R_stride + r] = acc[m];
        }
    }
}

/* Complete single-expert SwiGLU on 1 thread (used by dynamic expert-stealing pool!) */
static void w4g64_expert_sdot_1t(
    const uint8_t *exp_ptr,
    const int8_t *xq_in, const float *xd_in,
    __fp16 *y_out, uint32_t M
) {
    float g_buf[8 * EXP_I], u_buf[8 * EXP_I], h_buf[8 * EXP_I], y_buf[8 * EXP_H];
    int8_t hq[8 * EXP_I];
    float  hd[8 * (EXP_I / 64u)];

    if (M == 1) {
        w4g64_gemv_rows_sdot_m1(exp_ptr + OFF_GATE_Q4, (const __fp16 *)(exp_ptr + OFF_GATE_D),
                                xq_in, xd_in, g_buf, 0, EXP_I, EXP_H);
        w4g64_gemv_rows_sdot_m1(exp_ptr + OFF_UP_Q4, (const __fp16 *)(exp_ptr + OFF_UP_D),
                                xq_in, xd_in, u_buf, 0, EXP_I, EXP_H);
        for (uint32_t i = 0; i < EXP_I; i++) h_buf[i] = silu_f32(g_buf[i]) * u_buf[i];
        quantize_f32_to_q8_g64(h_buf, hq, hd, EXP_I);
        w4g64_gemv_rows_sdot_m1(exp_ptr + OFF_DOWN_Q4, (const __fp16 *)(exp_ptr + OFF_DOWN_D),
                                hq, hd, y_buf, 0, EXP_H, EXP_I);
        for (uint32_t i = 0; i < EXP_H; i++) y_out[i] = (__fp16)y_buf[i];
    } else {
        w4g64_gemm_rows_sdot_multi(exp_ptr + OFF_GATE_Q4, (const __fp16 *)(exp_ptr + OFF_GATE_D),
                                   xq_in, xd_in, g_buf, EXP_I, 0, EXP_I, EXP_H, M);
        w4g64_gemm_rows_sdot_multi(exp_ptr + OFF_UP_Q4, (const __fp16 *)(exp_ptr + OFF_UP_D),
                                   xq_in, xd_in, u_buf, EXP_I, 0, EXP_I, EXP_H, M);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t i = 0; i < EXP_I; i++) {
                h_buf[m * EXP_I + i] = silu_f32(g_buf[m * EXP_I + i]) * u_buf[m * EXP_I + i];
            }
            quantize_f32_to_q8_g64(h_buf + m * EXP_I, hq + m * EXP_I, hd + m * (EXP_I / 64u), EXP_I);
        }
        w4g64_gemm_rows_sdot_multi(exp_ptr + OFF_DOWN_Q4, (const __fp16 *)(exp_ptr + OFF_DOWN_D),
                                   hq, hd, y_buf, EXP_H, 0, EXP_H, EXP_I, M);
        for (uint32_t i = 0; i < M * EXP_H; i++) y_out[i] = (__fp16)y_buf[i];
    }
}

/* =========================================================================
 * Persistent Spin-Barrier CPU Thread Pool (row-parallel for N_exp <= 8,
 * expert-stealing for N_exp > 8, plus copy tasks)
 * ========================================================================= */
enum {
    TASK_NONE = 0,
    TASK_QUIT,
    TASK_COPY_MEMCPY,
    TASK_COPY_STNP,
    TASK_COPY_MEMCPY_CVAC,
    TASK_COPY_STNP_CVAC,
    TASK_GEMV_BATCH_STEAL,
    TASK_GEMV_SINGLE_ROWPAR_GU,
    TASK_GEMV_SINGLE_ROWPAR_DN,
};

typedef struct {
    int nt;
    int cpus[8];
    pthread_t th[8];
    atomic_int gen;
    atomic_int done;
    atomic_int cursor;
    int task;
    /* Copy params */
    const uint8_t *src_pool;
    uint8_t *dst_pool;
    size_t dst_mask_bytes;
    size_t item_bytes;
    uint32_t n_items;
    uint32_t src_start;
    uint32_t src_mod;
    /* GEMV params */
    const uint8_t *exp_pool;
    const int8_t  *xq;
    const float   *xd;
    const int8_t  *hq;
    const float   *hd;
    float         *g_tmp;
    float         *u_tmp;
    float         *y_tmp;
    __fp16        *y_out;
    uint32_t exp_start;
    uint32_t exp_mod;
    uint32_t n_exp;
    uint32_t M;
    uint32_t single_exp_id;
} cpu_pool_t;

typedef struct {
    cpu_pool_t *pool;
    int tid;
} pool_arg_t;

static void *pool_worker(void *arg) {
    pool_arg_t *pa = (pool_arg_t *)arg;
    cpu_pool_t *p = pa->pool;
    int tid = pa->tid;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(p->cpus[tid], &set);
    sched_setaffinity(0, sizeof(set), &set);

    int last_gen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == last_gen) {
            __asm__ volatile("yield" ::: "memory");
        }
        last_gen = g;
        int t = p->task;
        if (t == TASK_QUIT) {
            atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
            break;
        }
        if (t == TASK_COPY_MEMCPY || t == TASK_COPY_STNP ||
            t == TASK_COPY_MEMCPY_CVAC || t == TASK_COPY_STNP_CVAC) {
            /* Stripe 64KB chunks dynamically so even single-expert copy scales across prime+perf! */
            const size_t blk = 65536u;
            size_t blks_per_item = (p->item_bytes + blk - 1) / blk;
            size_t total_blks = (size_t)p->n_items * blks_per_item;
            for (;;) {
                int idx = atomic_fetch_add_explicit(&p->cursor, 1, memory_order_relaxed);
                if ((size_t)idx >= total_blks) break;
                size_t it = (size_t)idx / blks_per_item;
                size_t bi = (size_t)idx % blks_per_item;
                size_t off = bi * blk;
                size_t sz = p->item_bytes - off;
                if (sz > blk) sz = blk;
                size_t s_id = (p->src_start + it) % p->src_mod;
                size_t d_off = ((it * p->item_bytes) % p->dst_mask_bytes) + off;
                if (d_off + sz > p->dst_mask_bytes) d_off = off;
                const uint8_t *sp = p->src_pool + s_id * p->item_bytes + off;
                uint8_t *dp = p->dst_pool + d_off;
                if (t == TASK_COPY_STNP || t == TASK_COPY_STNP_CVAC) {
                    arm64_copy_stnp(dp, sp, sz);
                } else {
                    memcpy(dp, sp, sz);
                }
                if (t == TASK_COPY_MEMCPY_CVAC || t == TASK_COPY_STNP_CVAC) {
                    arm64_clean_dcache_poc(dp, sz);
                }
            }
        } else if (t == TASK_GEMV_BATCH_STEAL) {
            for (;;) {
                int idx = atomic_fetch_add_explicit(&p->cursor, 1, memory_order_relaxed);
                if ((uint32_t)idx >= p->n_exp) break;
                uint32_t eid = (p->exp_start + (uint32_t)idx) % p->exp_mod;
                w4g64_expert_sdot_1t(p->exp_pool + (size_t)eid * EXP_W4_BYTES,
                                     p->xq, p->xd,
                                     p->y_out + (size_t)((uint32_t)idx & 15u) * p->M * EXP_H,
                                     p->M);
            }
        } else if (t == TASK_GEMV_SINGLE_ROWPAR_GU) {
            const uint8_t *ep = p->exp_pool + (size_t)p->single_exp_id * EXP_W4_BYTES;
            for (;;) {
                int blk = atomic_fetch_add_explicit(&p->cursor, 1, memory_order_relaxed);
                uint32_t r0 = (uint32_t)blk * 16u;
                if (r0 >= EXP_I * 2u) break;
                if (r0 < EXP_I) {
                    uint32_t r1 = r0 + 16u;
                    if (p->M == 1)
                        w4g64_gemv_rows_sdot_m1(ep + OFF_GATE_Q4, (const __fp16 *)(ep + OFF_GATE_D),
                                                p->xq, p->xd, p->g_tmp, r0, r1, EXP_H);
                    else
                        w4g64_gemm_rows_sdot_multi(ep + OFF_GATE_Q4, (const __fp16 *)(ep + OFF_GATE_D),
                                                   p->xq, p->xd, p->g_tmp, EXP_I, r0, r1, EXP_H, p->M);
                } else {
                    uint32_t u0 = r0 - EXP_I, u1 = u0 + 16u;
                    if (p->M == 1)
                        w4g64_gemv_rows_sdot_m1(ep + OFF_UP_Q4, (const __fp16 *)(ep + OFF_UP_D),
                                                p->xq, p->xd, p->u_tmp, u0, u1, EXP_H);
                    else
                        w4g64_gemm_rows_sdot_multi(ep + OFF_UP_Q4, (const __fp16 *)(ep + OFF_UP_D),
                                                   p->xq, p->xd, p->u_tmp, EXP_I, u0, u1, EXP_H, p->M);
                }
            }
        } else if (t == TASK_GEMV_SINGLE_ROWPAR_DN) {
            const uint8_t *ep = p->exp_pool + (size_t)p->single_exp_id * EXP_W4_BYTES;
            for (;;) {
                int blk = atomic_fetch_add_explicit(&p->cursor, 1, memory_order_relaxed);
                uint32_t r0 = (uint32_t)blk * 32u;
                if (r0 >= EXP_H) break;
                uint32_t r1 = r0 + 32u;
                if (p->M == 1) {
                    w4g64_gemv_rows_sdot_m1(ep + OFF_DOWN_Q4, (const __fp16 *)(ep + OFF_DOWN_D),
                                            p->hq, p->hd, p->y_tmp, r0, r1, EXP_I);
                    for (uint32_t r = r0; r < r1; r++) p->y_out[r] = (__fp16)p->y_tmp[r];
                } else {
                    w4g64_gemm_rows_sdot_multi(ep + OFF_DOWN_Q4, (const __fp16 *)(ep + OFF_DOWN_D),
                                               p->hq, p->hd, p->y_tmp, EXP_H, r0, r1, EXP_I, p->M);
                    for (uint32_t m = 0; m < p->M; m++)
                        for (uint32_t r = r0; r < r1; r++)
                            p->y_out[m * EXP_H + r] = (__fp16)p->y_tmp[m * EXP_H + r];
                }
            }
        }
        atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
    }
    return NULL;
}

static pool_arg_t g_pargs[8];

static void pool_init(cpu_pool_t *p, int nt, const int *cpus) {
    memset(p, 0, sizeof(*p));
    p->nt = nt;
    for (int i = 0; i < nt; i++) p->cpus[i] = cpus[i];
    atomic_store(&p->gen, 0);
    atomic_store(&p->done, 0);
    for (int i = 0; i < nt; i++) {
        g_pargs[i].pool = p;
        g_pargs[i].tid = i;
        pthread_create(&p->th[i], NULL, pool_worker, &g_pargs[i]);
    }
    usleep(2000);
}

static inline void pool_run(cpu_pool_t *p, int task) {
    p->task = task;
    atomic_store_explicit(&p->cursor, 0, memory_order_relaxed);
    atomic_store_explicit(&p->done, 0, memory_order_release);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < p->nt) {
        __asm__ volatile("yield" ::: "memory");
    }
}

static void pool_destroy(cpu_pool_t *p) {
    pool_run(p, TASK_QUIT);
    for (int i = 0; i < p->nt; i++) pthread_join(p->th[i], NULL);
}

static void pool_run_single_expert_rowpar(cpu_pool_t *p, uint32_t eid, uint32_t M,
                                          const int8_t *xq, const float *xd,
                                          float *g_tmp, float *u_tmp, float *h_tmp,
                                          int8_t *hq, float *hd, float *y_tmp, __fp16 *y_out) {
    p->single_exp_id = eid;
    p->M = M;
    p->xq = xq; p->xd = xd;
    p->g_tmp = g_tmp; p->u_tmp = u_tmp;
    p->hq = hq; p->hd = hd;
    p->y_tmp = y_tmp; p->y_out = y_out;
    pool_run(p, TASK_GEMV_SINGLE_ROWPAR_GU);
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t i = 0; i < EXP_I; i++) {
            h_tmp[m * EXP_I + i] = silu_f32(g_tmp[m * EXP_I + i]) * u_tmp[m * EXP_I + i];
        }
        quantize_f32_to_q8_g64(h_tmp + m * EXP_I, hq + m * EXP_I, hd + m * (EXP_I / 64u), EXP_I);
    }
    pool_run(p, TASK_GEMV_SINGLE_ROWPAR_DN);
}

/* =========================================================================
 * OpenCL Adreno 840v2 W4_G64 SwiGLU Expert Kernels + Zero-Copy DMA-BUF
 * ========================================================================= */
typedef struct {
    void *lib;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *, size_t *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *,
                                void (*)(const char *, const void *, size_t, void *), void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *,
                           void (*)(cl_program, void *), void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*GetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void *, size_t *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                                   const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *,
                                cl_uint, const cl_event *, cl_event *);
    cl_int (*Flush)(cl_command_queue);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);

    cl_platform_id plat;
    cl_device_id dev;
    cl_context ctx;
    cl_command_queue q;
    cl_program prog;
    cl_program prog_dp4a;
    cl_kernel k_noop;
    cl_kernel k_bw;
    cl_kernel k_gu_m1;
    cl_kernel k_dn_m1;
    cl_kernel k_gu_mn;
    cl_kernel k_dn_mn;
    cl_kernel k_gu_col;
    cl_kernel k_dn_col;
    cl_kernel k_gu_dp4a_col;
    cl_kernel k_dn_dp4a_col;
    cl_kernel k_gu_dp4a_row;
    cl_kernel k_dn_dp4a_row;
    cl_kernel k_gu_dp4a_mn;
    cl_kernel k_dn_dp4a_mn;
    cl_mem bw_out;
    int has_i8dot;
    int has_dp4a_kern;
    int use_col_in_conc;
    int gpu_dp4a_mode; /* 0=fp16, 1=dp4a_row, 2=dp4a_col */
    cl_mem xq_mem, xd_mem, hq_mem, hd_mem;
    int ok;
} ocl_t;

/*
 * Fast coalesced Adreno 840v2 W4_G64 OpenCL kernels (1D lws=256):
 * - w4g64_gu_m1: loads x[2048] ONCE into __local half4 lx[512], then loops over 4 tiles of
 *   16 rows (= 64 rows / WG). 16 consecutive lanes read 16 x uint4 = 256 B burst, 4 unrolled
 *   loads per fiber (128 B/fiber = 32 KB/WG per single reduction barrier!), vectorized convert_half4.
 * - w4g64_dn_m1: 32 WGs/exp, loads h[512] ONCE into __local half4 lh[128], 4 tiles of 16 rows.
 * - w4g64_gu_col_ceil / w4g64_dn_col_ceil: GPU-transposed coalesced layout ceiling (1 fiber = 1 full row,
 *   100% coalesced across consecutive rows, ZERO cross-lane reduction barriers!).
 */
static const char *OCL_SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#define EXP_H 2048u\n"
"#define EXP_I 512u\n"
"#define EXP_MAT_B 557056u\n"
"#define EXP_W4_B  1671168u\n"
"#define EXP_Q4_B  524288u\n"
"\n"
"__kernel void noop_kernel(__global uint *out) {\n"
"    if (get_global_id(0) == 0u) out[0] = 1u;\n"
"}\n"
"\n"
"__kernel void read_bw_f4(__global const uint4 * restrict src, __global uint * restrict out, const uint n_vec4) {\n"
"    const uint gid = get_global_id(0);\n"
"    const uint stride = get_global_size(0);\n"
"    uint4 a0 = (uint4)(0), a1 = (uint4)(0), a2 = (uint4)(0), a3 = (uint4)(0);\n"
"    uint i = gid;\n"
"    const uint s4 = stride * 4u;\n"
"    for (; i + stride * 3u < n_vec4; i += s4) {\n"
"        a0 ^= src[i]; a1 ^= src[i + stride]; a2 ^= src[i + stride*2u]; a3 ^= src[i + stride*3u];\n"
"    }\n"
"    for (; i < n_vec4; i += stride) a0 ^= src[i];\n"
"    uint4 a = (a0 ^ a1) ^ (a2 ^ a3);\n"
"    if (gid < 1024u) out[gid] = a.x ^ a.y ^ a.z ^ a.w;\n"
"}\n"
"\n"
"/* Fast FP16 bit-magic nibble unpack: (q4 | 0x4800h) - 8.0h? No, exact fp16 1024+q: as_half((ushort)(0x6400u | q)) - 1032.0h! */\n"
"static inline half dot16_nib_h(uint4 q, __local const half4 *xlo, __local const half4 *xhi) {\n"
"    const uint4 m = (uint4)(0x0F0F0F0Fu);\n"
"    uint4 lo = q & m;\n"
"    uint4 hi = (q >> 4u) & m;\n"
"    const half4 b8 = (half4)(8.0h);\n"
"    half4 acc = (half4)(0.0h);\n"
"    acc = fma(convert_half4(as_uchar4(lo.x)) - b8, xlo[0], acc);\n"
"    acc = fma(convert_half4(as_uchar4(lo.y)) - b8, xlo[1], acc);\n"
"    acc = fma(convert_half4(as_uchar4(lo.z)) - b8, xlo[2], acc);\n"
"    acc = fma(convert_half4(as_uchar4(lo.w)) - b8, xlo[3], acc);\n"
"    acc = fma(convert_half4(as_uchar4(hi.x)) - b8, xhi[0], acc);\n"
"    acc = fma(convert_half4(as_uchar4(hi.y)) - b8, xhi[1], acc);\n"
"    acc = fma(convert_half4(as_uchar4(hi.z)) - b8, xhi[2], acc);\n"
"    acc = fma(convert_half4(as_uchar4(hi.w)) - b8, xhi[3], acc);\n"
"    return (acc.x + acc.y) + (acc.z + acc.w);\n"
"}\n"
"\n"
"/* 1D launch: lws=256 (16 rows * 16 lanes), 8 WGs/expert (64 rows/WG) — only 1 barrier per tile of 32KB! */\n"
"__kernel void w4g64_gu_m1(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const half4 * restrict x_in,\n"
"    __global half        * restrict h_out\n"
") {\n"
"    __local half4 lx[512];\n"
"    __local float sg[16][16];\n"
"    __local float su[16][16];\n"
"    const uint lid = get_local_id(0);\n"
"    lx[lid]       = x_in[lid];\n"
"    lx[lid + 256] = x_in[lid + 256];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    const uint wg = get_group_id(0);\n"
"    const uint ei = wg >> 3u;\n"
"    const uint row_base = (wg & 7u) * 64u;\n"
"    const uint lane = lid & 15u;\n"
"    const uint rsub = lid >> 4u;\n"
"    const ulong ebase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B;\n"
"    __global const uint4 *gq_all = (__global const uint4 *)(pool + ebase);\n"
"    __global const half  *gd_all = (__global const half  *)(pool + ebase + EXP_Q4_B);\n"
"    __global const uint4 *uq_all = (__global const uint4 *)(pool + ebase + EXP_MAT_B);\n"
"    __global const half  *ud_all = (__global const half  *)(pool + ebase + EXP_MAT_B + EXP_Q4_B);\n"
"    const uint g0 = lane >> 1u;\n"
"    const uint xo0 = (g0 * 64u + (lane & 1u) * 16u) >> 2u;\n"
"\n"
"    for (uint t = 0u; t < 4u; t++) {\n"
"        const uint row = row_base + t * 16u + rsub;\n"
"        __global const uint4 *gq = gq_all + row * 64u + lane;\n"
"        __global const half  *gd = gd_all + row * 32u + g0;\n"
"        __global const uint4 *uq = uq_all + row * 64u + lane;\n"
"        __global const half  *ud = ud_all + row * 32u + g0;\n"
"        uint4 gq0 = gq[0], gq1 = gq[16], gq2 = gq[32], gq3 = gq[48];\n"
"        uint4 uq0 = uq[0], uq1 = uq[16], uq2 = uq[32], uq3 = uq[48];\n"
"        half gd0 = gd[0], gd1 = gd[8], gd2 = gd[16], gd3 = gd[24];\n"
"        half ud0 = ud[0], ud1 = ud[8], ud2 = ud[16], ud3 = ud[24];\n"
"        float pg = (float)(dot16_nib_h(gq0, lx+xo0, lx+xo0+8) * gd0)\n"
"                 + (float)(dot16_nib_h(gq1, lx+xo0+128, lx+xo0+136) * gd1)\n"
"                 + (float)(dot16_nib_h(gq2, lx+xo0+256, lx+xo0+264) * gd2)\n"
"                 + (float)(dot16_nib_h(gq3, lx+xo0+384, lx+xo0+392) * gd3);\n"
"        float pu = (float)(dot16_nib_h(uq0, lx+xo0, lx+xo0+8) * ud0)\n"
"                 + (float)(dot16_nib_h(uq1, lx+xo0+128, lx+xo0+136) * ud1)\n"
"                 + (float)(dot16_nib_h(uq2, lx+xo0+256, lx+xo0+264) * ud2)\n"
"                 + (float)(dot16_nib_h(uq3, lx+xo0+384, lx+xo0+392) * ud3);\n"
"        sg[rsub][lane] = pg;\n"
"        su[rsub][lane] = pu;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lane == 0u) {\n"
"            float gv = 0.0f, uv = 0.0f;\n"
"            for (uint j = 0u; j < 16u; j++) { gv += sg[rsub][j]; uv += su[rsub][j]; }\n"
"            h_out[ei * EXP_I + row] = (half)((gv / (1.0f + native_exp(-gv))) * uv);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"}\n"
"\n"
"/* 1D launch: lws=256 (16 rows * 16 lanes), 32 WGs/expert (64 rows/WG) */\n"
"__kernel void w4g64_dn_m1(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const half4 * restrict h_in,\n"
"    __global half        * restrict y_out\n"
") {\n"
"    __local half4 lh[128];\n"
"    __local float sd[16][16];\n"
"    const uint lid = get_local_id(0);\n"
"    const uint wg  = get_group_id(0);\n"
"    const uint ei  = wg >> 5u;\n"
"    if (lid < 128u) lh[lid] = h_in[ei * 128u + lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const uint row_base = (wg & 31u) * 64u;\n"
"    const uint lane = lid & 15u;\n"
"    const uint rsub = lid >> 4u;\n"
"    const ulong dbase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B + 2ul * (ulong)EXP_MAT_B;\n"
"    __global const uint4 *dq_all = (__global const uint4 *)(pool + dbase);\n"
"    __global const half  *dd_all = (__global const half  *)(pool + dbase + EXP_Q4_B);\n"
"    const uint g0 = lane >> 1u;\n"
"    const uint ho0 = (g0 * 64u + (lane & 1u) * 16u) >> 2u;\n"
"\n"
"    for (uint t = 0u; t < 4u; t++) {\n"
"        const uint row = row_base + t * 16u + rsub;\n"
"        uint4 q = dq_all[row * 16u + lane];\n"
"        half d  = dd_all[row * 8u + g0];\n"
"        sd[rsub][lane] = (float)(dot16_nib_h(q, lh + ho0, lh + ho0 + 8) * d);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lane == 0u) {\n"
"            float yv = 0.0f;\n"
"            for (uint j = 0u; j < 16u; j++) yv += sd[rsub][j];\n"
"            y_out[(ei & 15u) * EXP_H + row] = (half)yv;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"}\n"
"\n"
"/* Multi-token M in {2..8} (using GPU-friendly 1-fiber-per-row col-ceil layout OR row layout) */\n"
"__kernel void w4g64_gu_mn(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const half4 * restrict x_in,\n"
"    __global half        * restrict h_out,\n"
"    const uint M\n"
") {\n"
"    __local float sg[16][16];\n"
"    __local float su[16][16];\n"
"    const uint lid = get_local_id(0);\n"
"    const uint wg  = get_group_id(0);\n"
"    const uint ei  = wg >> 3u;\n"
"    const uint row_base = (wg & 7u) * 64u;\n"
"    const uint lane = lid & 15u;\n"
"    const uint rsub = lid >> 4u;\n"
"    const ulong ebase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B;\n"
"    __global const uint4 *gq_all = (__global const uint4 *)(pool + ebase);\n"
"    __global const half  *gd_all = (__global const half  *)(pool + ebase + EXP_Q4_B);\n"
"    __global const uint4 *uq_all = (__global const uint4 *)(pool + ebase + EXP_MAT_B);\n"
"    __global const half  *ud_all = (__global const half  *)(pool + ebase + EXP_MAT_B + EXP_Q4_B);\n"
"    const uint g0 = lane >> 1u;\n"
"    const uint xo0 = (g0 * 64u + (lane & 1u) * 16u) >> 2u;\n"
"    const uint4 msk = (uint4)(0x0F0F0F0Fu);\n"
"    const half4 b8 = (half4)(8.0h);\n"
"    for (uint t = 0u; t < 4u; t++) {\n"
"        const uint row = row_base + t * 16u + rsub;\n"
"        float pg[8], pu[8];\n"
"        for (uint m = 0u; m < M; m++) { pg[m] = 0.0f; pu[m] = 0.0f; }\n"
"        for (uint k = 0u; k < 4u; k++) {\n"
"            uint4 gq = gq_all[row * 64u + k * 16u + lane];\n"
"            uint4 uq = uq_all[row * 64u + k * 16u + lane];\n"
"            half dg = gd_all[row * 32u + k * 8u + g0];\n"
"            half du = ud_all[row * 32u + k * 8u + g0];\n"
"            uint4 glo = gq & msk, ghi = (gq >> 4u) & msk;\n"
"            uint4 ulo = uq & msk, uhi = (uq >> 4u) & msk;\n"
"            half4 gw0=convert_half4(as_uchar4(glo.x))-b8, gw1=convert_half4(as_uchar4(glo.y))-b8;\n"
"            half4 gw2=convert_half4(as_uchar4(glo.z))-b8, gw3=convert_half4(as_uchar4(glo.w))-b8;\n"
"            half4 gw4=convert_half4(as_uchar4(ghi.x))-b8, gw5=convert_half4(as_uchar4(ghi.y))-b8;\n"
"            half4 gw6=convert_half4(as_uchar4(ghi.z))-b8, gw7=convert_half4(as_uchar4(ghi.w))-b8;\n"
"            half4 uw0=convert_half4(as_uchar4(ulo.x))-b8, uw1=convert_half4(as_uchar4(ulo.y))-b8;\n"
"            half4 uw2=convert_half4(as_uchar4(ulo.z))-b8, uw3=convert_half4(as_uchar4(ulo.w))-b8;\n"
"            half4 uw4=convert_half4(as_uchar4(uhi.x))-b8, uw5=convert_half4(as_uchar4(uhi.y))-b8;\n"
"            half4 uw6=convert_half4(as_uchar4(uhi.z))-b8, uw7=convert_half4(as_uchar4(uhi.w))-b8;\n"
"            for (uint m = 0u; m < M; m++) {\n"
"                __global const half4 *xl = x_in + m * 512u + xo0 + k * 128u;\n"
"                half4 x0=xl[0], x1=xl[1], x2=xl[2], x3=xl[3], y0=xl[8], y1=xl[9], y2=xl[10], y3=xl[11];\n"
"                half4 ag = fma(gw0,x0, fma(gw1,x1, fma(gw2,x2, fma(gw3,x3, fma(gw4,y0, fma(gw5,y1, fma(gw6,y2, gw7*y3)))))));\n"
"                half4 au = fma(uw0,x0, fma(uw1,x1, fma(uw2,x2, fma(uw3,x3, fma(uw4,y0, fma(uw5,y1, fma(uw6,y2, uw7*y3)))))));\n"
"                pg[m] += (float)(((ag.x+ag.y)+(ag.z+ag.w)) * dg);\n"
"                pu[m] += (float)(((au.x+au.y)+(au.z+au.w)) * du);\n"
"            }\n"
"        }\n"
"        for (uint m = 0u; m < M; m++) {\n"
"            sg[rsub][lane] = pg[m]; su[rsub][lane] = pu[m];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            if (lane == 0u) {\n"
"                float gv=0.0f, uv=0.0f;\n"
"                for (uint j=0u; j<16u; j++) { gv+=sg[rsub][j]; uv+=su[rsub][j]; }\n"
"                h_out[(ei * M + m) * EXP_I + row] = (half)((gv / (1.0f + native_exp(-gv))) * uv);\n"
"            }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__kernel void w4g64_dn_mn(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const half4 * restrict h_in,\n"
"    __global half        * restrict y_out,\n"
"    const uint M\n"
") {\n"
"    __local float sd[16][16];\n"
"    const uint lid = get_local_id(0);\n"
"    const uint wg  = get_group_id(0);\n"
"    const uint ei  = wg >> 5u;\n"
"    const uint row_base = (wg & 31u) * 64u;\n"
"    const uint lane = lid & 15u;\n"
"    const uint rsub = lid >> 4u;\n"
"    const ulong dbase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B + 2ul * (ulong)EXP_MAT_B;\n"
"    __global const uint4 *dq_all = (__global const uint4 *)(pool + dbase);\n"
"    __global const half  *dd_all = (__global const half  *)(pool + dbase + EXP_Q4_B);\n"
"    const uint g0 = lane >> 1u;\n"
"    const uint ho0 = (g0 * 64u + (lane & 1u) * 16u) >> 2u;\n"
"    const uint4 msk = (uint4)(0x0F0F0F0Fu);\n"
"    const half4 b8 = (half4)(8.0h);\n"
"    for (uint t = 0u; t < 4u; t++) {\n"
"        const uint row = row_base + t * 16u + rsub;\n"
"        uint4 qd = dq_all[row * 16u + lane];\n"
"        half dw = dd_all[row * 8u + g0];\n"
"        uint4 dlo = qd & msk, dhi = (qd >> 4u) & msk;\n"
"        half4 w0=convert_half4(as_uchar4(dlo.x))-b8, w1=convert_half4(as_uchar4(dlo.y))-b8;\n"
"        half4 w2=convert_half4(as_uchar4(dlo.z))-b8, w3=convert_half4(as_uchar4(dlo.w))-b8;\n"
"        half4 w4=convert_half4(as_uchar4(dhi.x))-b8, w5=convert_half4(as_uchar4(dhi.y))-b8;\n"
"        half4 w6=convert_half4(as_uchar4(dhi.z))-b8, w7=convert_half4(as_uchar4(dhi.w))-b8;\n"
"        for (uint m = 0u; m < M; m++) {\n"
"            __global const half4 *hl = h_in + (ei * M + m) * 128u + ho0;\n"
"            half4 ad = fma(w0,hl[0], fma(w1,hl[1], fma(w2,hl[2], fma(w3,hl[3], fma(w4,hl[8], fma(w5,hl[9], fma(w6,hl[10], w7*hl[11])))))));\n"
"            sd[rsub][lane] = (float)(((ad.x+ad.y)+(ad.z+ad.w)) * dw);\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            if (lane == 0u) {\n"
"                float yv=0.0f; for (uint j=0u; j<16u; j++) yv+=sd[rsub][j];\n"
"                y_out[((ei & 15u) * M + m) * EXP_H + row] = (half)yv;\n"
"            }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* GPU-coalesced transposed layout ceiling: 1 fiber = 1 FULL row, ZERO reduction barriers! */\n"
"__kernel void w4g64_gu_col_ceil(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const half4 * restrict x_in,\n"
"    __global half        * restrict h_out\n"
") {\n"
"    __local half4 lx[512];\n"
"    const uint lid = get_local_id(0);\n"
"    lx[lid] = x_in[lid]; lx[lid+256] = x_in[lid+256];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const uint gid = get_global_id(0);\n"
"    const uint row = gid & 511u;\n"
"    const uint ei  = gid >> 9u;\n"
"    const ulong ebase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B;\n"
"    __global const uint4 *gq = (__global const uint4 *)(pool + ebase) + row;\n"
"    __global const half  *gd = (__global const half  *)(pool + ebase + EXP_Q4_B) + row;\n"
"    __global const uint4 *uq = (__global const uint4 *)(pool + ebase + EXP_MAT_B) + row;\n"
"    __global const half  *ud = (__global const half  *)(pool + ebase + EXP_MAT_B + EXP_Q4_B) + row;\n"
"    float sg = 0.0f, su = 0.0f;\n"
"    for (uint g = 0u; g < 32u; g++) {\n"
"        uint4 g0 = gq[(g*2u + 0u) * 512u], g1 = gq[(g*2u + 1u) * 512u];\n"
"        uint4 u0 = uq[(g*2u + 0u) * 512u], u1 = uq[(g*2u + 1u) * 512u];\n"
"        __local const half4 *xl = lx + g * 16u;\n"
"        half dg = gd[g * 512u], du = ud[g * 512u];\n"
"        sg += (float)((dot16_nib_h(g0, xl, xl+8) + dot16_nib_h(g1, xl+4, xl+12)) * dg);\n"
"        su += (float)((dot16_nib_h(u0, xl, xl+8) + dot16_nib_h(u1, xl+4, xl+12)) * du);\n"
"    }\n"
"    h_out[ei * EXP_I + row] = (half)((sg / (1.0f + native_exp(-sg))) * su);\n"
"}\n"
"\n"
"__kernel void w4g64_dn_col_ceil(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const half4 * restrict h_in,\n"
"    __global half        * restrict y_out\n"
") {\n"
"    __local half4 lh[128];\n"
"    const uint lid = get_local_id(0);\n"
"    const uint gid = get_global_id(0);\n"
"    const uint row = gid & 2047u;\n"
"    const uint ei  = gid >> 11u;\n"
"    if (lid < 128u) lh[lid] = h_in[ei * 128u + lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const ulong dbase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B + 2ul * (ulong)EXP_MAT_B;\n"
"    __global const uint4 *dq = (__global const uint4 *)(pool + dbase) + row;\n"
"    __global const half  *dd = (__global const half  *)(pool + dbase + EXP_Q4_B) + row;\n"
"    float sd = 0.0f;\n"
"    for (uint g = 0u; g < 8u; g++) {\n"
"        uint4 d0 = dq[(g*2u + 0u) * 2048u], d1 = dq[(g*2u + 1u) * 2048u];\n"
"        __local const half4 *hl = lh + g * 16u;\n"
"        sd += (float)((dot16_nib_h(d0, hl, hl+8) + dot16_nib_h(d1, hl+4, hl+12)) * dd[g * 2048u]);\n"
"    }\n"
"    y_out[(ei & 15u) * EXP_H + row] = (half)sd;\n"
"}\n";

/* OpenCL 3.0 hardware integer dot product (DP4A: dot_acc_sat(char4, char4, int)) — FULL gate+up+SwiGLU+Q8+down! */
static const char *OCL_DP4A_SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#define EXP_H 2048u\n"
"#define EXP_I 512u\n"
"#define EXP_MAT_B 557056u\n"
"#define EXP_W4_B  1671168u\n"
"#define EXP_Q4_B  524288u\n"
"static inline int dot16_dp4a(uint4 q, __local const char4 *xl, __local const char4 *xh) {\n"
"    const uint4 m = (uint4)(0x0F0F0F0Fu);\n"
"    const char4 b8 = (char4)(8);\n"
"    uint4 lo = q & m, hi = (q >> 4u) & m;\n"
"    int s = 0;\n"
"    s = dot_acc_sat(as_char4(lo.x) - b8, xl[0], s);\n"
"    s = dot_acc_sat(as_char4(lo.y) - b8, xl[1], s);\n"
"    s = dot_acc_sat(as_char4(lo.z) - b8, xl[2], s);\n"
"    s = dot_acc_sat(as_char4(lo.w) - b8, xl[3], s);\n"
"    s = dot_acc_sat(as_char4(hi.x) - b8, xh[0], s);\n"
"    s = dot_acc_sat(as_char4(hi.y) - b8, xh[1], s);\n"
"    s = dot_acc_sat(as_char4(hi.z) - b8, xh[2], s);\n"
"    s = dot_acc_sat(as_char4(hi.w) - b8, xh[3], s);\n"
"    return s;\n"
"}\n"
"/* Column-major GPU-coalesced layout: q4[g*2+half][row] as uint4, d[g][row] as half */\n"
"__kernel void w4g64_gu_dp4a_col(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const char4 * restrict xq_in,\n"
"    __global const float * restrict xd_in,\n"
"    __global char        * restrict hq_out,\n"
"    __global float       * restrict hd_out\n"
") {\n"
"    __local char4 lx[512];\n"
"    __local float ld[32];\n"
"    __local float lhf[256];\n"
"    const uint lid = get_local_id(0);\n"
"    lx[lid] = xq_in[lid]; lx[lid+256] = xq_in[lid+256];\n"
"    if (lid < 32u) ld[lid] = xd_in[lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const uint gid = get_global_id(0);\n"
"    const uint row = gid & 511u;\n"
"    const uint ei  = gid >> 9u;\n"
"    const ulong ebase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B;\n"
"    __global const uint4 *gq = (__global const uint4 *)(pool + ebase) + row;\n"
"    __global const half  *gd = (__global const half  *)(pool + ebase + EXP_Q4_B) + row;\n"
"    __global const uint4 *uq = (__global const uint4 *)(pool + ebase + EXP_MAT_B) + row;\n"
"    __global const half  *ud = (__global const half  *)(pool + ebase + EXP_MAT_B + EXP_Q4_B) + row;\n"
"    float sg = 0.0f, su = 0.0f;\n"
"    for (uint g = 0u; g < 32u; g++) {\n"
"        uint4 g0 = gq[(g*2u + 0u) * 512u], g1 = gq[(g*2u + 1u) * 512u];\n"
"        uint4 u0 = uq[(g*2u + 0u) * 512u], u1 = uq[(g*2u + 1u) * 512u];\n"
"        __local const char4 *xl = lx + g * 16u;\n"
"        float dx = ld[g];\n"
"        sg += (float)(dot16_dp4a(g0, xl, xl+8) + dot16_dp4a(g1, xl+4, xl+12)) * ((float)gd[g * 512u] * dx);\n"
"        su += (float)(dot16_dp4a(u0, xl, xl+8) + dot16_dp4a(u1, xl+4, xl+12)) * ((float)ud[g * 512u] * dx);\n"
"    }\n"
"    float hv = (sg / (1.0f + native_exp(-sg))) * su;\n"
"    lhf[lid] = hv;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const uint grp_loc = lid >> 6u;\n"
"    __local float lsc[4];\n"
"    if ((lid & 63u) == 0u) {\n"
"        float am = 0.0f;\n"
"        for (uint j = 0u; j < 64u; j++) am = fmax(am, fabs(lhf[grp_loc*64u + j]));\n"
"        float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;\n"
"        lsc[grp_loc] = (sc > 0.0f) ? (127.0f / am) : 0.0f;\n"
"        hd_out[ei * 8u + (row >> 6u)] = sc;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    int qv = clamp((int)rint(hv * lsc[grp_loc]), -127, 127);\n"
"    hq_out[ei * EXP_I + row] = (char)qv;\n"
"}\n"
"__kernel void w4g64_dn_dp4a_col(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const char4 * restrict hq_in,\n"
"    __global const float * restrict hd_in,\n"
"    __global half        * restrict y_out\n"
") {\n"
"    __local char4 lh[128];\n"
"    __local float lhd[8];\n"
"    const uint lid = get_local_id(0);\n"
"    const uint gid = get_global_id(0);\n"
"    const uint row = gid & 2047u;\n"
"    const uint ei  = gid >> 11u;\n"
"    if (lid < 128u) lh[lid] = hq_in[ei * 128u + lid];\n"
"    if (lid < 8u)   lhd[lid] = hd_in[ei * 8u + lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const ulong dbase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B + 2ul * (ulong)EXP_MAT_B;\n"
"    __global const uint4 *dq = (__global const uint4 *)(pool + dbase) + row;\n"
"    __global const half  *dd = (__global const half  *)(pool + dbase + EXP_Q4_B) + row;\n"
"    float sd = 0.0f;\n"
"    for (uint g = 0u; g < 8u; g++) {\n"
"        uint4 d0 = dq[(g*2u + 0u) * 2048u], d1 = dq[(g*2u + 1u) * 2048u];\n"
"        __local const char4 *hl = lh + g * 16u;\n"
"        sd += (float)(dot16_dp4a(d0, hl, hl+8) + dot16_dp4a(d1, hl+4, hl+12)) * ((float)dd[g * 2048u] * lhd[g]);\n"
"    }\n"
"    y_out[(ei & 15u) * EXP_H + row] = (half)sd;\n"
"}\n"
"/* Shared row-major layout (EXACT same bytes as NPU/CPU!) with DP4A */\n"
"__kernel void w4g64_gu_dp4a_row(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const char4 * restrict xq_in,\n"
"    __global const float * restrict xd_in,\n"
"    __global char        * restrict hq_out,\n"
"    __global float       * restrict hd_out\n"
") {\n"
"    __local char4 lx[512];\n"
"    __local float ld[32];\n"
"    __local float sg[16][16];\n"
"    __local float su[16][16];\n"
"    __local float lhf[64];\n"
"    const uint lid = get_local_id(0);\n"
"    lx[lid] = xq_in[lid]; lx[lid+256] = xq_in[lid+256];\n"
"    if (lid < 32u) ld[lid] = xd_in[lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const uint wg = get_group_id(0);\n"
"    const uint ei = wg >> 3u;\n"
"    const uint grp_id = wg & 7u;\n"
"    const uint row_base = grp_id * 64u;\n"
"    const uint lane = lid & 15u;\n"
"    const uint rsub = lid >> 4u;\n"
"    const ulong ebase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B;\n"
"    __global const uint4 *gq_all = (__global const uint4 *)(pool + ebase);\n"
"    __global const half  *gd_all = (__global const half  *)(pool + ebase + EXP_Q4_B);\n"
"    __global const uint4 *uq_all = (__global const uint4 *)(pool + ebase + EXP_MAT_B);\n"
"    __global const half  *ud_all = (__global const half  *)(pool + ebase + EXP_MAT_B + EXP_Q4_B);\n"
"    const uint g0 = lane >> 1u;\n"
"    const uint xo0 = (g0 * 64u + (lane & 1u) * 16u) >> 2u;\n"
"    const float d0 = ld[g0], d1 = ld[g0+8], d2 = ld[g0+16], d3 = ld[g0+24];\n"
"    for (uint t = 0u; t < 4u; t++) {\n"
"        const uint row = row_base + t * 16u + rsub;\n"
"        __global const uint4 *gq = gq_all + row * 64u + lane;\n"
"        __global const half  *gd = gd_all + row * 32u + g0;\n"
"        __global const uint4 *uq = uq_all + row * 64u + lane;\n"
"        __global const half  *ud = ud_all + row * 32u + g0;\n"
"        float pg = (float)dot16_dp4a(gq[0],  lx+xo0,     lx+xo0+8)   * ((float)gd[0]  * d0)\n"
"                 + (float)dot16_dp4a(gq[16], lx+xo0+128, lx+xo0+136) * ((float)gd[8]  * d1)\n"
"                 + (float)dot16_dp4a(gq[32], lx+xo0+256, lx+xo0+264) * ((float)gd[16] * d2)\n"
"                 + (float)dot16_dp4a(gq[48], lx+xo0+384, lx+xo0+392) * ((float)gd[24] * d3);\n"
"        float pu = (float)dot16_dp4a(uq[0],  lx+xo0,     lx+xo0+8)   * ((float)ud[0]  * d0)\n"
"                 + (float)dot16_dp4a(uq[16], lx+xo0+128, lx+xo0+136) * ((float)ud[8]  * d1)\n"
"                 + (float)dot16_dp4a(uq[32], lx+xo0+256, lx+xo0+264) * ((float)ud[16] * d2)\n"
"                 + (float)dot16_dp4a(uq[48], lx+xo0+384, lx+xo0+392) * ((float)ud[24] * d3);\n"
"        sg[rsub][lane] = pg; su[rsub][lane] = pu;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lane == 0u) {\n"
"            float gv = 0.0f, uv = 0.0f;\n"
"            for (uint j = 0u; j < 16u; j++) { gv += sg[rsub][j]; uv += su[rsub][j]; }\n"
"            lhf[t * 16u + rsub] = (gv / (1.0f + native_exp(-gv))) * uv;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    __local float linv;\n"
"    if (lid == 0u) {\n"
"        float am = 0.0f;\n"
"        for (uint j = 0u; j < 64u; j++) am = fmax(am, fabs(lhf[j]));\n"
"        float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;\n"
"        linv = (sc > 0.0f) ? (127.0f / am) : 0.0f;\n"
"        hd_out[ei * 8u + grp_id] = sc;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lid < 64u) hq_out[ei * EXP_I + row_base + lid] = (char)clamp((int)rint(lhf[lid] * linv), -127, 127);\n"
"}\n"
"__kernel void w4g64_dn_dp4a_row(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const char4 * restrict hq_in,\n"
"    __global const float * restrict hd_in,\n"
"    __global half        * restrict y_out\n"
") {\n"
"    __local char4 lh[128];\n"
"    __local float lhd[8];\n"
"    __local float sd[16][16];\n"
"    const uint lid = get_local_id(0);\n"
"    const uint wg  = get_group_id(0);\n"
"    const uint ei  = wg >> 5u;\n"
"    if (lid < 128u) lh[lid] = hq_in[ei * 128u + lid];\n"
"    if (lid < 8u)   lhd[lid] = hd_in[ei * 8u + lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const uint row_base = (wg & 31u) * 64u;\n"
"    const uint lane = lid & 15u;\n"
"    const uint rsub = lid >> 4u;\n"
"    const ulong dbase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B + 2ul * (ulong)EXP_MAT_B;\n"
"    __global const uint4 *dq_all = (__global const uint4 *)(pool + dbase);\n"
"    __global const half  *dd_all = (__global const half  *)(pool + dbase + EXP_Q4_B);\n"
"    const uint g0 = lane >> 1u;\n"
"    const uint ho0 = (g0 * 64u + (lane & 1u) * 16u) >> 2u;\n"
"    const float dh = lhd[g0];\n"
"    for (uint t = 0u; t < 4u; t++) {\n"
"        const uint row = row_base + t * 16u + rsub;\n"
"        sd[rsub][lane] = (float)dot16_dp4a(dq_all[row * 16u + lane], lh + ho0, lh + ho0 + 8) * ((float)dd_all[row * 8u + g0] * dh);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lane == 0u) {\n"
"            float yv = 0.0f; for (uint j = 0u; j < 16u; j++) yv += sd[rsub][j];\n"
"            y_out[(ei & 15u) * EXP_H + row] = (half)yv;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"}\n"
"/* Multi-token M in {2,4,8} column-major DP4A: load W4 ONCE, reuse across M tokens */\n"
"__kernel void w4g64_gu_dp4a_col_mn(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const char4 * restrict xq_in,\n"
"    __global const float * restrict xd_in,\n"
"    __global char        * restrict hq_out,\n"
"    __global float       * restrict hd_out,\n"
"    const uint M\n"
") {\n"
"    const uint gid = get_global_id(0);\n"
"    const uint row = gid & 511u;\n"
"    const uint ei  = gid >> 9u;\n"
"    const ulong ebase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B;\n"
"    __global const uint4 *gq = (__global const uint4 *)(pool + ebase) + row;\n"
"    __global const half  *gd = (__global const half  *)(pool + ebase + EXP_Q4_B) + row;\n"
"    __global const uint4 *uq = (__global const uint4 *)(pool + ebase + EXP_MAT_B) + row;\n"
"    __global const half  *ud = (__global const half  *)(pool + ebase + EXP_MAT_B + EXP_Q4_B) + row;\n"
"    float sg[8], su[8];\n"
"    for (uint m = 0u; m < M; m++) { sg[m] = 0.0f; su[m] = 0.0f; }\n"
"    const uint4 msk = (uint4)(0x0F0F0F0Fu);\n"
"    const char4 b8 = (char4)(8);\n"
"    for (uint g = 0u; g < 32u; g++) {\n"
"        uint4 g0 = gq[(g*2u+0u)*512u], g1 = gq[(g*2u+1u)*512u];\n"
"        uint4 u0 = uq[(g*2u+0u)*512u], u1 = uq[(g*2u+1u)*512u];\n"
"        float dg = (float)gd[g*512u], du = (float)ud[g*512u];\n"
"        uint4 g0l=g0&msk, g0h=(g0>>4u)&msk, g1l=g1&msk, g1h=(g1>>4u)&msk;\n"
"        uint4 u0l=u0&msk, u0h=(u0>>4u)&msk, u1l=u1&msk, u1h=(u1>>4u)&msk;\n"
"        for (uint m = 0u; m < M; m++) {\n"
"            __global const char4 *xl = xq_in + m * 512u + g * 16u;\n"
"            int ig = 0, iu = 0;\n"
"            char4 x0=xl[0],x1=xl[1],x2=xl[2],x3=xl[3],x4=xl[4],x5=xl[5],x6=xl[6],x7=xl[7];\n"
"            char4 y0=xl[8],y1=xl[9],y2=xl[10],y3=xl[11],y4=xl[12],y5=xl[13],y6=xl[14],y7=xl[15];\n"
"            ig=dot_acc_sat(as_char4(g0l.x)-b8,x0,ig); iu=dot_acc_sat(as_char4(u0l.x)-b8,x0,iu);\n"
"            ig=dot_acc_sat(as_char4(g0l.y)-b8,x1,ig); iu=dot_acc_sat(as_char4(u0l.y)-b8,x1,iu);\n"
"            ig=dot_acc_sat(as_char4(g0l.z)-b8,x2,ig); iu=dot_acc_sat(as_char4(u0l.z)-b8,x2,iu);\n"
"            ig=dot_acc_sat(as_char4(g0l.w)-b8,x3,ig); iu=dot_acc_sat(as_char4(u0l.w)-b8,x3,iu);\n"
"            ig=dot_acc_sat(as_char4(g1l.x)-b8,x4,ig); iu=dot_acc_sat(as_char4(u1l.x)-b8,x4,iu);\n"
"            ig=dot_acc_sat(as_char4(g1l.y)-b8,x5,ig); iu=dot_acc_sat(as_char4(u1l.y)-b8,x5,iu);\n"
"            ig=dot_acc_sat(as_char4(g1l.z)-b8,x6,ig); iu=dot_acc_sat(as_char4(u1l.z)-b8,x6,iu);\n"
"            ig=dot_acc_sat(as_char4(g1l.w)-b8,x7,ig); iu=dot_acc_sat(as_char4(u1l.w)-b8,x7,iu);\n"
"            ig=dot_acc_sat(as_char4(g0h.x)-b8,y0,ig); iu=dot_acc_sat(as_char4(u0h.x)-b8,y0,iu);\n"
"            ig=dot_acc_sat(as_char4(g0h.y)-b8,y1,ig); iu=dot_acc_sat(as_char4(u0h.y)-b8,y1,iu);\n"
"            ig=dot_acc_sat(as_char4(g0h.z)-b8,y2,ig); iu=dot_acc_sat(as_char4(u0h.z)-b8,y2,iu);\n"
"            ig=dot_acc_sat(as_char4(g0h.w)-b8,y3,ig); iu=dot_acc_sat(as_char4(u0h.w)-b8,y3,iu);\n"
"            ig=dot_acc_sat(as_char4(g1h.x)-b8,y4,ig); iu=dot_acc_sat(as_char4(u1h.x)-b8,y4,iu);\n"
"            ig=dot_acc_sat(as_char4(g1h.y)-b8,y5,ig); iu=dot_acc_sat(as_char4(u1h.y)-b8,y5,iu);\n"
"            ig=dot_acc_sat(as_char4(g1h.z)-b8,y6,ig); iu=dot_acc_sat(as_char4(u1h.z)-b8,y6,iu);\n"
"            ig=dot_acc_sat(as_char4(g1h.w)-b8,y7,ig); iu=dot_acc_sat(as_char4(u1h.w)-b8,y7,iu);\n"
"            float dx = xd_in[m * 32u + g];\n"
"            sg[m] += (float)ig * (dg * dx);\n"
"            su[m] += (float)iu * (du * dx);\n"
"        }\n"
"    }\n"
"    for (uint m = 0u; m < M; m++) {\n"
"        float hv = (sg[m] / (1.0f + native_exp(-sg[m]))) * su[m];\n"
"        hq_out[(ei * M + m) * EXP_I + row] = (char)clamp((int)rint(hv * 64.0f), -127, 127);\n"
"        if ((row & 63u) == 0u) hd_out[(ei * M + m) * 8u + (row >> 6u)] = 1.0f / 64.0f;\n"
"    }\n"
"}\n"
"__kernel void w4g64_dn_dp4a_col_mn(\n"
"    __global const uchar * restrict pool,\n"
"    __global const uint  * restrict exp_ids,\n"
"    __global const char4 * restrict hq_in,\n"
"    __global const float * restrict hd_in,\n"
"    __global half        * restrict y_out,\n"
"    const uint M\n"
") {\n"
"    const uint gid = get_global_id(0);\n"
"    const uint row = gid & 2047u;\n"
"    const uint ei  = gid >> 11u;\n"
"    const ulong dbase = (ulong)exp_ids[ei] * (ulong)EXP_W4_B + 2ul * (ulong)EXP_MAT_B;\n"
"    __global const uint4 *dq = (__global const uint4 *)(pool + dbase) + row;\n"
"    __global const half  *dd = (__global const half  *)(pool + dbase + EXP_Q4_B) + row;\n"
"    float sd[8]; for (uint m=0u; m<M; m++) sd[m] = 0.0f;\n"
"    const uint4 msk = (uint4)(0x0F0F0F0Fu);\n"
"    const char4 b8 = (char4)(8);\n"
"    for (uint g = 0u; g < 8u; g++) {\n"
"        uint4 d0 = dq[(g*2u+0u)*2048u], d1 = dq[(g*2u+1u)*2048u];\n"
"        float dw = (float)dd[g*2048u];\n"
"        uint4 d0l=d0&msk, d0h=(d0>>4u)&msk, d1l=d1&msk, d1h=(d1>>4u)&msk;\n"
"        for (uint m = 0u; m < M; m++) {\n"
"            __global const char4 *hl = hq_in + (ei * M + m) * 128u + g * 16u;\n"
"            int s = 0;\n"
"            s=dot_acc_sat(as_char4(d0l.x)-b8,hl[0],s);  s=dot_acc_sat(as_char4(d0l.y)-b8,hl[1],s);\n"
"            s=dot_acc_sat(as_char4(d0l.z)-b8,hl[2],s);  s=dot_acc_sat(as_char4(d0l.w)-b8,hl[3],s);\n"
"            s=dot_acc_sat(as_char4(d1l.x)-b8,hl[4],s);  s=dot_acc_sat(as_char4(d1l.y)-b8,hl[5],s);\n"
"            s=dot_acc_sat(as_char4(d1l.z)-b8,hl[6],s);  s=dot_acc_sat(as_char4(d1l.w)-b8,hl[7],s);\n"
"            s=dot_acc_sat(as_char4(d0h.x)-b8,hl[8],s);  s=dot_acc_sat(as_char4(d0h.y)-b8,hl[9],s);\n"
"            s=dot_acc_sat(as_char4(d0h.z)-b8,hl[10],s); s=dot_acc_sat(as_char4(d0h.w)-b8,hl[11],s);\n"
"            s=dot_acc_sat(as_char4(d1h.x)-b8,hl[12],s); s=dot_acc_sat(as_char4(d1h.y)-b8,hl[13],s);\n"
"            s=dot_acc_sat(as_char4(d1h.z)-b8,hl[14],s); s=dot_acc_sat(as_char4(d1h.w)-b8,hl[15],s);\n"
"            sd[m] += (float)s * (dw * hd_in[(ei * M + m) * 8u + g]);\n"
"        }\n"
"    }\n"
"    for (uint m = 0u; m < M; m++) y_out[((ei & 15u) * M + m) * EXP_H + row] = (half)sd[m];\n"
"}\n";

static int init_ocl(ocl_t *o) {
    memset(o, 0, sizeof(*o));
    const char *paths[] = { "/vendor/lib64/libOpenCL.so", "/vendor/lib64/libOpenCL_adreno.so", "libOpenCL.so" };
    for (int i = 0; i < 3 && !o->lib; i++) o->lib = dlopen(paths[i], RTLD_NOW);
    if (!o->lib) { printf("  OpenCL dlopen failed: %s\n", dlerror()); return -1; }
    #define LOAD(fn) do { o->fn = dlsym(o->lib, "cl" #fn); if (!o->fn) { printf("  missing cl" #fn "\n"); return -2; } } while (0)
    LOAD(GetPlatformIDs); LOAD(GetDeviceIDs); LOAD(GetDeviceInfo);
    LOAD(CreateContext); LOAD(CreateCommandQueue); LOAD(CreateBuffer);
    LOAD(CreateProgramWithSource); LOAD(BuildProgram); LOAD(GetProgramBuildInfo);
    LOAD(CreateKernel); LOAD(GetKernelWorkGroupInfo); LOAD(SetKernelArg);
    LOAD(EnqueueNDRangeKernel); LOAD(EnqueueReadBuffer); LOAD(Flush); LOAD(Finish);
    LOAD(ReleaseMemObject); LOAD(ReleaseKernel); LOAD(ReleaseProgram);
    LOAD(ReleaseCommandQueue); LOAD(ReleaseContext);
    #undef LOAD

    cl_uint np = 0, nd = 0;
    cl_int err = o->GetPlatformIDs(1, &o->plat, &np);
    if (err != CL_SUCCESS || !np) return -3;
    err = o->GetDeviceIDs(o->plat, CL_DEVICE_TYPE_GPU, 1, &o->dev, &nd);
    if (err != CL_SUCCESS || !nd) return -4;

    char exts[8192] = {0};
    o->GetDeviceInfo(o->dev, CL_DEVICE_EXTENSIONS, sizeof(exts), exts, NULL);
    o->has_i8dot = (strstr(exts, "cl_khr_integer_dot_product") != NULL);

    cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM, (cl_context_properties)o->plat,
#ifdef CL_CONTEXT_PERF_HINT_QCOM
        CL_CONTEXT_PERF_HINT_QCOM, CL_PERF_HINT_HIGH_QCOM,
#endif
        0
    };
    o->ctx = o->CreateContext(props, 1, &o->dev, NULL, NULL, &err);
    if (err != CL_SUCCESS) o->ctx = o->CreateContext(NULL, 1, &o->dev, NULL, NULL, &err);
    if (err != CL_SUCCESS) return -5;
    o->q = o->CreateCommandQueue(o->ctx, o->dev, 0, &err);
    if (err != CL_SUCCESS) return -6;

    size_t slen = strlen(OCL_SRC);
    o->prog = o->CreateProgramWithSource(o->ctx, 1, &OCL_SRC, &slen, &err);
    err = o->BuildProgram(o->prog, 1, &o->dev, "-cl-fast-relaxed-math -cl-mad-enable", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[4096] = {0};
        o->GetProgramBuildInfo(o->prog, o->dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        printf("  OpenCL BuildProgram err=%d:\n%s\n", err, log);
        return -7;
    }
    o->k_noop   = o->CreateKernel(o->prog, "noop_kernel", &err);
    o->k_bw     = o->CreateKernel(o->prog, "read_bw_f4", &err);
    o->k_gu_m1  = o->CreateKernel(o->prog, "w4g64_gu_m1", &err);
    o->k_dn_m1  = o->CreateKernel(o->prog, "w4g64_dn_m1", &err);
    o->k_gu_mn  = o->CreateKernel(o->prog, "w4g64_gu_mn", &err);
    o->k_dn_mn  = o->CreateKernel(o->prog, "w4g64_dn_mn", &err);
    o->k_gu_col = o->CreateKernel(o->prog, "w4g64_gu_col_ceil", &err);
    o->k_dn_col = o->CreateKernel(o->prog, "w4g64_dn_col_ceil", &err);
    if (!o->k_noop || !o->k_bw || !o->k_gu_m1 || !o->k_dn_m1 || !o->k_gu_mn || !o->k_dn_mn || !o->k_gu_col || !o->k_dn_col) {
        printf("  OpenCL CreateKernel failed (err=%d)\n", err);
        return -8;
    }
    if (o->has_i8dot) {
        size_t dlen = strlen(OCL_DP4A_SRC);
        o->prog_dp4a = o->CreateProgramWithSource(o->ctx, 1, &OCL_DP4A_SRC, &dlen, &err);
        cl_int brc = o->BuildProgram(o->prog_dp4a, 1, &o->dev, "-cl-std=CL3.0 -cl-fast-relaxed-math", NULL, NULL);
        if (brc == CL_SUCCESS) {
            o->k_gu_dp4a_col = o->CreateKernel(o->prog_dp4a, "w4g64_gu_dp4a_col", &err);
            o->k_dn_dp4a_col = o->CreateKernel(o->prog_dp4a, "w4g64_dn_dp4a_col", &err);
            o->k_gu_dp4a_row = o->CreateKernel(o->prog_dp4a, "w4g64_gu_dp4a_row", &err);
            o->k_dn_dp4a_row = o->CreateKernel(o->prog_dp4a, "w4g64_dn_dp4a_row", &err);
            o->k_gu_dp4a_mn  = o->CreateKernel(o->prog_dp4a, "w4g64_gu_dp4a_col_mn", &err);
            o->k_dn_dp4a_mn  = o->CreateKernel(o->prog_dp4a, "w4g64_dn_dp4a_col_mn", &err);
            o->has_dp4a_kern = (o->k_gu_dp4a_col && o->k_dn_dp4a_col && o->k_gu_dp4a_row && o->k_dn_dp4a_row);
        } else {
            char dlog[1024] = {0};
            o->GetProgramBuildInfo(o->prog_dp4a, o->dev, CL_PROGRAM_BUILD_LOG, sizeof(dlog), dlog, NULL);
            printf("  [info] DP4A OpenCL build err=%d:\n%.600s\n", brc, dlog);
        }
    }
    o->bw_out = o->CreateBuffer(o->ctx, CL_MEM_READ_WRITE, 1024 * sizeof(cl_uint), NULL, &err);
    o->ok = 1;
    return 0;
}

static cl_mem ocl_import_rpcmem(ocl_t *o, int fd, void *ptr, size_t sz, cl_mem_flags rw, cl_uint policy, const char **desc) {
    struct { cl_uint t; cl_uint p; const char *n; } tries[] = {
        { CL_MEM_ION_HOST_PTR_QCOM,    policy,                      "ION_QCOM(0x40A8)+req" },
        { CL_MEM_ION_HOST_PTR_QCOM,    CL_MEM_HOST_IOCOHERENT_QCOM, "ION_QCOM(0x40A8)+IOCOHERENT" },
        { CL_MEM_ION_HOST_PTR_QCOM,    CL_MEM_HOST_WRITEBACK_QCOM,  "ION_QCOM(0x40A8)+WRITEBACK" },
        { CL_MEM_DMABUF_HOST_PTR_QCOM, CL_MEM_HOST_IOCOHERENT_QCOM, "DMABUF(0x4117)+IOCOHERENT" },
    };
    for (size_t i = 0; i < sizeof(tries)/sizeof(tries[0]); i++) {
        qcom_fd_host_ptr_t hp;
        memset(&hp, 0, sizeof(hp));
        hp.ext_host_ptr.allocation_type = tries[i].t;
        hp.ext_host_ptr.host_cache_policy = tries[i].p;
        hp.filedesc = fd;
        hp.hostptr = ptr;
        cl_int err = 0;
        cl_mem m = o->CreateBuffer(o->ctx, rw | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM, sz, &hp, &err);
        if (err == CL_SUCCESS && m) {
            if (desc) *desc = tries[i].n;
            return m;
        }
    }
    return NULL;
}

static inline void ocl_enqueue_experts(ocl_t *o, cl_mem pool_mem, cl_mem ids_mem, cl_mem x_mem,
                                       cl_mem h_mem, cl_mem y_mem, uint32_t n_exp, uint32_t M) {
    size_t lws = 256;
    size_t g_gu = (size_t)n_exp * 8u * 256u;
    size_t g_dn = (size_t)n_exp * 32u * 256u;
    if (M == 1u) {
        o->SetKernelArg(o->k_gu_m1, 0, sizeof(cl_mem), &pool_mem);
        o->SetKernelArg(o->k_gu_m1, 1, sizeof(cl_mem), &ids_mem);
        o->SetKernelArg(o->k_gu_m1, 2, sizeof(cl_mem), &x_mem);
        o->SetKernelArg(o->k_gu_m1, 3, sizeof(cl_mem), &h_mem);
        o->EnqueueNDRangeKernel(o->q, o->k_gu_m1, 1, NULL, &g_gu, &lws, 0, NULL, NULL);

        o->SetKernelArg(o->k_dn_m1, 0, sizeof(cl_mem), &pool_mem);
        o->SetKernelArg(o->k_dn_m1, 1, sizeof(cl_mem), &ids_mem);
        o->SetKernelArg(o->k_dn_m1, 2, sizeof(cl_mem), &h_mem);
        o->SetKernelArg(o->k_dn_m1, 3, sizeof(cl_mem), &y_mem);
        o->EnqueueNDRangeKernel(o->q, o->k_dn_m1, 1, NULL, &g_dn, &lws, 0, NULL, NULL);
    } else {
        cl_uint cm = M;
        o->SetKernelArg(o->k_gu_mn, 0, sizeof(cl_mem), &pool_mem);
        o->SetKernelArg(o->k_gu_mn, 1, sizeof(cl_mem), &ids_mem);
        o->SetKernelArg(o->k_gu_mn, 2, sizeof(cl_mem), &x_mem);
        o->SetKernelArg(o->k_gu_mn, 3, sizeof(cl_mem), &h_mem);
        o->SetKernelArg(o->k_gu_mn, 4, sizeof(cl_uint), &cm);
        o->EnqueueNDRangeKernel(o->q, o->k_gu_mn, 1, NULL, &g_gu, &lws, 0, NULL, NULL);

        o->SetKernelArg(o->k_dn_mn, 0, sizeof(cl_mem), &pool_mem);
        o->SetKernelArg(o->k_dn_mn, 1, sizeof(cl_mem), &ids_mem);
        o->SetKernelArg(o->k_dn_mn, 2, sizeof(cl_mem), &h_mem);
        o->SetKernelArg(o->k_dn_mn, 3, sizeof(cl_mem), &y_mem);
        o->SetKernelArg(o->k_dn_mn, 4, sizeof(cl_uint), &cm);
        o->EnqueueNDRangeKernel(o->q, o->k_dn_mn, 1, NULL, &g_dn, &lws, 0, NULL, NULL);
    }
}

static inline cl_int ocl_enqueue_dp4a(ocl_t *o, cl_mem pool_mem, cl_mem ids_mem, cl_mem y_mem,
                                      uint32_t n_exp, int is_col, uint32_t M) {
    size_t lws = 256;
    cl_int e1 = CL_SUCCESS, e2 = CL_SUCCESS;
    if (M > 1u && is_col) {
        size_t g_gu = (size_t)n_exp * EXP_I;
        size_t g_dn = (size_t)n_exp * EXP_H;
        cl_uint cm = M;
        o->SetKernelArg(o->k_gu_dp4a_mn, 0, sizeof(cl_mem), &pool_mem);
        o->SetKernelArg(o->k_gu_dp4a_mn, 1, sizeof(cl_mem), &ids_mem);
        o->SetKernelArg(o->k_gu_dp4a_mn, 2, sizeof(cl_mem), &o->xq_mem);
        o->SetKernelArg(o->k_gu_dp4a_mn, 3, sizeof(cl_mem), &o->xd_mem);
        o->SetKernelArg(o->k_gu_dp4a_mn, 4, sizeof(cl_mem), &o->hq_mem);
        o->SetKernelArg(o->k_gu_dp4a_mn, 5, sizeof(cl_mem), &o->hd_mem);
        o->SetKernelArg(o->k_gu_dp4a_mn, 6, sizeof(cl_uint), &cm);
        e1 = o->EnqueueNDRangeKernel(o->q, o->k_gu_dp4a_mn, 1, NULL, &g_gu, &lws, 0, NULL, NULL);

        o->SetKernelArg(o->k_dn_dp4a_mn, 0, sizeof(cl_mem), &pool_mem);
        o->SetKernelArg(o->k_dn_dp4a_mn, 1, sizeof(cl_mem), &ids_mem);
        o->SetKernelArg(o->k_dn_dp4a_mn, 2, sizeof(cl_mem), &o->hq_mem);
        o->SetKernelArg(o->k_dn_dp4a_mn, 3, sizeof(cl_mem), &o->hd_mem);
        o->SetKernelArg(o->k_dn_dp4a_mn, 4, sizeof(cl_mem), &y_mem);
        o->SetKernelArg(o->k_dn_dp4a_mn, 5, sizeof(cl_uint), &cm);
        e2 = o->EnqueueNDRangeKernel(o->q, o->k_dn_dp4a_mn, 1, NULL, &g_dn, &lws, 0, NULL, NULL);
        return (e1 != CL_SUCCESS) ? e1 : e2;
    }
    cl_kernel kgu = is_col ? o->k_gu_dp4a_col : o->k_gu_dp4a_row;
    cl_kernel kdn = is_col ? o->k_dn_dp4a_col : o->k_dn_dp4a_row;
    size_t g_gu = is_col ? ((size_t)n_exp * EXP_I) : ((size_t)n_exp * 8u * 256u);
    size_t g_dn = is_col ? ((size_t)n_exp * EXP_H) : ((size_t)n_exp * 32u * 256u);
    o->SetKernelArg(kgu, 0, sizeof(cl_mem), &pool_mem);
    o->SetKernelArg(kgu, 1, sizeof(cl_mem), &ids_mem);
    o->SetKernelArg(kgu, 2, sizeof(cl_mem), &o->xq_mem);
    o->SetKernelArg(kgu, 3, sizeof(cl_mem), &o->xd_mem);
    o->SetKernelArg(kgu, 4, sizeof(cl_mem), &o->hq_mem);
    o->SetKernelArg(kgu, 5, sizeof(cl_mem), &o->hd_mem);
    e1 = o->EnqueueNDRangeKernel(o->q, kgu, 1, NULL, &g_gu, &lws, 0, NULL, NULL);

    o->SetKernelArg(kdn, 0, sizeof(cl_mem), &pool_mem);
    o->SetKernelArg(kdn, 1, sizeof(cl_mem), &ids_mem);
    o->SetKernelArg(kdn, 2, sizeof(cl_mem), &o->hq_mem);
    o->SetKernelArg(kdn, 3, sizeof(cl_mem), &o->hd_mem);
    o->SetKernelArg(kdn, 4, sizeof(cl_mem), &y_mem);
    e2 = o->EnqueueNDRangeKernel(o->q, kdn, 1, NULL, &g_dn, &lws, 0, NULL, NULL);
    return (e1 != CL_SUCCESS) ? e1 : e2;
}

static void transpose_expert_to_col(const uint8_t *src_row, uint8_t *dst_col) {
    struct { uint32_t off; uint32_t R; uint32_t K; } mats[3] = {
        { OFF_GATE_Q4, EXP_I, EXP_H },
        { OFF_UP_Q4,   EXP_I, EXP_H },
        { OFF_DOWN_Q4, EXP_H, EXP_I },
    };
    for (int m = 0; m < 3; m++) {
        uint32_t R = mats[m].R, ng = mats[m].K / 64u, n16 = ng * 2u;
        const uint8_t *sq = src_row + mats[m].off;
        uint8_t *dq = dst_col + mats[m].off;
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t c = 0; c < n16; c++) {
                memcpy(dq + ((size_t)c * R + r) * 16u, sq + ((size_t)r * n16 + c) * 16u, 16u);
            }
        }
        const uint16_t *sd = (const uint16_t *)(src_row + mats[m].off + EXP_Q4_BYTES);
        uint16_t *dd = (uint16_t *)(dst_col + mats[m].off + EXP_Q4_BYTES);
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t g = 0; g < ng; g++) {
                dd[(size_t)g * R + r] = sd[(size_t)r * ng + g];
            }
        }
    }
}

static inline void ocl_enqueue_experts_col(ocl_t *o, cl_mem pool_mem, cl_mem ids_mem, cl_mem x_mem,
                                           cl_mem h_mem, cl_mem y_mem, uint32_t n_exp) {
    size_t lws = 256;
    size_t g_gu = (size_t)n_exp * EXP_I;
    size_t g_dn = (size_t)n_exp * EXP_H;
    o->SetKernelArg(o->k_gu_col, 0, sizeof(cl_mem), &pool_mem);
    o->SetKernelArg(o->k_gu_col, 1, sizeof(cl_mem), &ids_mem);
    o->SetKernelArg(o->k_gu_col, 2, sizeof(cl_mem), &x_mem);
    o->SetKernelArg(o->k_gu_col, 3, sizeof(cl_mem), &h_mem);
    o->EnqueueNDRangeKernel(o->q, o->k_gu_col, 1, NULL, &g_gu, &lws, 0, NULL, NULL);

    o->SetKernelArg(o->k_dn_col, 0, sizeof(cl_mem), &pool_mem);
    o->SetKernelArg(o->k_dn_col, 1, sizeof(cl_mem), &ids_mem);
    o->SetKernelArg(o->k_dn_col, 2, sizeof(cl_mem), &h_mem);
    o->SetKernelArg(o->k_dn_col, 3, sizeof(cl_mem), &y_mem);
    o->EnqueueNDRangeKernel(o->q, o->k_dn_col, 1, NULL, &g_dn, &lws, 0, NULL, NULL);
}

/* =========================================================================
 * Concurrent Full-SoC uDMA srcbypass=1 Contention Harness
 * ========================================================================= */
enum {
    CPU_MODE_OFF = 0,
    CPU_MODE_READ_BW,
    CPU_MODE_MEMCPY,
    CPU_MODE_STNP,
    CPU_MODE_W4_GEMV,
};
enum {
    GPU_MODE_OFF = 0,
    GPU_MODE_READ_BW,
    GPU_MODE_W4_GEMV,
};

typedef struct {
    atomic_int *ready;
    atomic_int *go;
    atomic_int *stop;
    /* NPU uDMA */
    remote_handle64 h_dsp;
    uint8_t *dsp_buf;
    size_t dsp_sz;
    uint64_t npu_bytes;
    uint64_t npu_dsp_us;
    uint32_t npu_vbad;
    double npu_wall_s;
    /* GPU */
    int gpu_mode;
    ocl_t *ocl;
    cl_mem gpu_pool;
    cl_mem gpu_ids;
    cl_mem gpu_x;
    cl_mem gpu_h;
    cl_mem gpu_y;
    size_t gpu_bw_sz;
    uint64_t gpu_bytes;
    uint64_t gpu_exps;
    double gpu_wall_s;
    /* CPU */
    int cpu_mode;
    int cpu_nt;
    int cpu_cpus[8];
    const uint8_t *cpu_src;
    uint8_t *cpu_dst;
    size_t cpu_src_sz;
    size_t cpu_dst_sz;
    const int8_t *xq;
    const float  *xd;
    __fp16 *cpu_y;
    uint64_t cpu_bytes;
    uint64_t cpu_exps;
    double cpu_wall_s;
} conc_ctx_t;

static void *conc_npu_fn(void *arg) {
    conc_ctx_t *c = (conc_ctx_t *)arg;
    /* Pin FastRPC host caller to core 0 (or 1) so it never competes with 6T [2..7] */
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(0, &set);
    sched_setaffinity(0, sizeof(set), &set);

    const uint32_t chunk = 1024u * 1024u;
    const uint32_t nchk = (uint32_t)(c->dsp_sz / chunk); /* 192 <= 256 */
    const uint32_t iters = 48u; /* ~123 ms/call -> >99% uDMA duty cycle */
    uint64_t us=0, cyc=0; uint32_t st=0, ds=0, vok=0, vbad=0, fg=0, fe=0;
    /* Warmup */
    npu_probe_bench_udma_verified(c->h_dsp, c->dsp_buf, (int)c->dsp_sz, chunk, 4, 21,
                                  &us, &cyc, &st, &ds, &vok, &vbad, &fg, &fe);
    atomic_fetch_add(c->ready, 1);
    while (!atomic_load(c->go)) __asm__ volatile("yield" ::: "memory");

    double t0 = now_s();
    uint64_t tot_b = 0, tot_us = 0;
    uint32_t tot_bad = 0;
    while (!atomic_load(c->stop)) {
        int rc = npu_probe_bench_udma_verified(c->h_dsp, c->dsp_buf, (int)c->dsp_sz, chunk, iters, 21,
                                               &us, &cyc, &st, &ds, &vok, &vbad, &fg, &fe);
        if (rc != 0) { tot_bad += 999999u; break; }
        tot_b += (uint64_t)nchk * chunk * iters;
        tot_us += us;
        tot_bad += vbad;
    }
    c->npu_wall_s = now_s() - t0;
    c->npu_bytes = tot_b;
    c->npu_dsp_us = tot_us;
    c->npu_vbad = tot_bad;
    return NULL;
}

static void *conc_gpu_fn(void *arg) {
    conc_ctx_t *c = (conc_ctx_t *)arg;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(1, &set);
    sched_setaffinity(0, sizeof(set), &set);
    ocl_t *o = c->ocl;
    size_t gws = 131072, lws = 256;
    cl_uint n_vec4 = (cl_uint)(c->gpu_bw_sz / 16u);
    if (c->gpu_mode == GPU_MODE_READ_BW) {
        o->SetKernelArg(o->k_bw, 0, sizeof(cl_mem), &c->gpu_pool);
        o->SetKernelArg(o->k_bw, 1, sizeof(cl_mem), &o->bw_out);
        o->SetKernelArg(o->k_bw, 2, sizeof(cl_uint), &n_vec4);
        o->EnqueueNDRangeKernel(o->q, o->k_bw, 1, NULL, &gws, &lws, 0, NULL, NULL);
        o->Finish(o->q);
    } else {
        if (o->gpu_dp4a_mode > 0)
            ocl_enqueue_dp4a(o, c->gpu_pool, c->gpu_ids, c->gpu_y, POOL_N_EXP, o->gpu_dp4a_mode == 2, 1);
        else if (o->use_col_in_conc)
            ocl_enqueue_experts_col(o, c->gpu_pool, c->gpu_ids, c->gpu_x, c->gpu_h, c->gpu_y, POOL_N_EXP);
        else
            ocl_enqueue_experts(o, c->gpu_pool, c->gpu_ids, c->gpu_x, c->gpu_h, c->gpu_y, POOL_N_EXP, 1);
        o->Finish(o->q);
    }
    atomic_fetch_add(c->ready, 1);
    while (!atomic_load(c->go)) __asm__ volatile("yield" ::: "memory");

    double t0 = now_s();
    uint64_t tot_b = 0, tot_e = 0;
    while (!atomic_load(c->stop)) {
        if (c->gpu_mode == GPU_MODE_READ_BW) {
            for (int k = 0; k < 4; k++)
                o->EnqueueNDRangeKernel(o->q, o->k_bw, 1, NULL, &gws, &lws, 0, NULL, NULL);
            o->Finish(o->q);
            tot_b += (uint64_t)c->gpu_bw_sz * 4ull;
        } else {
            for (int k = 0; k < 2; k++) {
                if (o->gpu_dp4a_mode > 0)
                    ocl_enqueue_dp4a(o, c->gpu_pool, c->gpu_ids, c->gpu_y, POOL_N_EXP, o->gpu_dp4a_mode == 2, 1);
                else if (o->use_col_in_conc)
                    ocl_enqueue_experts_col(o, c->gpu_pool, c->gpu_ids, c->gpu_x, c->gpu_h, c->gpu_y, POOL_N_EXP);
                else
                    ocl_enqueue_experts(o, c->gpu_pool, c->gpu_ids, c->gpu_x, c->gpu_h, c->gpu_y, POOL_N_EXP, 1);
            }
            o->Finish(o->q);
            tot_e += (uint64_t)POOL_N_EXP * 2ull;
            tot_b += (uint64_t)POOL_N_EXP * 2ull * EXP_W4_BYTES;
        }
    }
    c->gpu_wall_s = now_s() - t0;
    c->gpu_bytes = tot_b;
    c->gpu_exps = tot_e;
    return NULL;
}

typedef struct {
    conc_ctx_t *c;
    int tid;
    atomic_int *sub_ready;
    uint64_t bytes;
    uint64_t exps;
    uint64_t csum;
} cpu_sub_t;

static void *conc_cpu_sub(void *arg) {
    cpu_sub_t *s = (cpu_sub_t *)arg;
    conc_ctx_t *c = s->c;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(c->cpu_cpus[s->tid], &set);
    sched_setaffinity(0, sizeof(set), &set);

    atomic_fetch_add(s->sub_ready, 1);
    while (!atomic_load(c->go)) __asm__ volatile("yield" ::: "memory");

    uint64_t tb = 0, te = 0, cs = 0;
    size_t slice_src = (c->cpu_src_sz / (size_t)c->cpu_nt) & ~4095ull;
    size_t slice_dst = (c->cpu_dst_sz / (size_t)c->cpu_nt) & ~4095ull;
    const uint8_t *sp = c->cpu_src + (size_t)s->tid * slice_src;
    uint8_t *dp = c->cpu_dst + (size_t)s->tid * slice_dst;

    /* Disjoint per-thread cold slice (38 experts = 63.5 MB each at 6T -> ZERO inter-thread SLC chasing!) */
    uint32_t exp_per_t = CPU_POOL_N_EXP / (uint32_t)c->cpu_nt;
    uint32_t eid_lo = (uint32_t)s->tid * exp_per_t;
    uint32_t eid_hi = eid_lo + exp_per_t;
    uint32_t eid = eid_lo;
    __fp16 y_loc[EXP_H];

    while (!atomic_load(c->stop)) {
        if (c->cpu_mode == CPU_MODE_READ_BW) {
            cs ^= cpu_neon_read_stream(sp, slice_src);
            tb += slice_src;
        } else if (c->cpu_mode == CPU_MODE_MEMCPY || c->cpu_mode == CPU_MODE_STNP) {
            size_t n_blk = slice_src / EXP_W4_BYTES;
            for (size_t i = 0; i < n_blk && !atomic_load(c->stop); i++) {
                size_t doff = (i * EXP_W4_BYTES) % (slice_dst - EXP_W4_BYTES);
                if (c->cpu_mode == CPU_MODE_STNP)
                    arm64_copy_stnp(dp + doff, sp + i * EXP_W4_BYTES, EXP_W4_BYTES);
                else
                    memcpy(dp + doff, sp + i * EXP_W4_BYTES, EXP_W4_BYTES);
                tb += EXP_W4_BYTES;
                te += 1;
            }
        } else if (c->cpu_mode == CPU_MODE_W4_GEMV) {
            w4g64_expert_sdot_1t(c->cpu_src + (size_t)eid * EXP_W4_BYTES, c->xq, c->xd, y_loc, 1);
            eid++;
            if (eid >= eid_hi) eid = eid_lo;
            tb += EXP_W4_BYTES;
            te += 1;
            cs ^= *(uint16_t *)&y_loc[0];
        }
    }
    s->bytes = tb;
    s->exps = te;
    s->csum = cs;
    return NULL;
}

static void *conc_cpu_fn(void *arg) {
    conc_ctx_t *c = (conc_ctx_t *)arg;
    pthread_t th[8];
    cpu_sub_t sub[8];
    atomic_int sub_ready = 0;
    for (int i = 0; i < c->cpu_nt; i++) {
        memset(&sub[i], 0, sizeof(sub[i]));
        sub[i].c = c; sub[i].tid = i; sub[i].sub_ready = &sub_ready;
        pthread_create(&th[i], NULL, conc_cpu_sub, &sub[i]);
    }
    while (atomic_load(&sub_ready) < c->cpu_nt) sched_yield();
    atomic_fetch_add(c->ready, 1);
    while (!atomic_load(c->go)) __asm__ volatile("yield" ::: "memory");
    double t0 = now_s();
    uint64_t tb = 0, te = 0;
    for (int i = 0; i < c->cpu_nt; i++) {
        pthread_join(th[i], NULL);
        tb += sub[i].bytes;
        te += sub[i].exps;
    }
    c->cpu_wall_s = now_s() - t0;
    c->cpu_bytes = tb;
    c->cpu_exps = te;
    return NULL;
}

typedef struct {
    const char *label;
    int use_npu;
    int gpu_mode;
    int cpu_mode;
    int cpu_nt;
    double npu_inner_gb[2];
    double npu_wall_gb[2];
    double gpu_gb[2];
    double cpu_gb[2];
    double tot_inner_gb[2];
    uint32_t vbad[2];
} combo_spec_t;

static void run_one_combo(combo_spec_t *cs, int pass,
                          remote_handle64 h_dsp, uint8_t *dsp_buf,
                          ocl_t *ocl, cl_mem gpu_pool, cl_mem gpu_ids, cl_mem gpu_x, cl_mem gpu_h, cl_mem gpu_y,
                          const uint8_t *cpu_src, uint8_t *cpu_dst,
                          const int8_t *xq, const float *xd, __fp16 *cpu_y, double dur_s) {
    atomic_int ready = 0, go = 0, stop = 0;
    conc_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ready = &ready; ctx.go = &go; ctx.stop = &stop;
    ctx.h_dsp = h_dsp; ctx.dsp_buf = dsp_buf; ctx.dsp_sz = DSP_BUF_BYTES;
    ctx.gpu_mode = cs->gpu_mode; ctx.ocl = ocl;
    ctx.gpu_pool = gpu_pool; ctx.gpu_ids = gpu_ids; ctx.gpu_x = gpu_x; ctx.gpu_h = gpu_h; ctx.gpu_y = gpu_y;
    ctx.gpu_bw_sz = DSP_BUF_BYTES;
    ctx.cpu_mode = cs->cpu_mode; ctx.cpu_nt = cs->cpu_nt;
    if (cs->cpu_nt == 4) {
        int c4[4] = {4, 5, 6, 7}; memcpy(ctx.cpu_cpus, c4, sizeof(c4));
    } else if (cs->cpu_nt == 6) {
        int c6[6] = {2, 3, 4, 5, 6, 7}; memcpy(ctx.cpu_cpus, c6, sizeof(c6));
    } else {
        int c8[8] = {0, 1, 2, 3, 4, 5, 6, 7}; memcpy(ctx.cpu_cpus, c8, sizeof(c8));
    }
    ctx.cpu_src = cpu_src; ctx.cpu_dst = cpu_dst;
    ctx.cpu_src_sz = CPU_POOL_BYTES; ctx.cpu_dst_sz = T1_DST_BYTES;
    ctx.xq = xq; ctx.xd = xd; ctx.cpu_y = cpu_y;

    pthread_t tn, tg, tc;
    int exp_r = 0;
    if (cs->use_npu) { exp_r++; pthread_create(&tn, NULL, conc_npu_fn, &ctx); }
    if (cs->gpu_mode != GPU_MODE_OFF) { exp_r++; pthread_create(&tg, NULL, conc_gpu_fn, &ctx); }
    if (cs->cpu_mode != CPU_MODE_OFF) { exp_r++; pthread_create(&tc, NULL, conc_cpu_fn, &ctx); }

    while (atomic_load(&ready) < exp_r) sched_yield();
    atomic_store(&go, 1);
    struct timespec sl = { (time_t)dur_s, (long)((dur_s - (time_t)dur_s) * 1e9) };
    nanosleep(&sl, NULL);
    atomic_store(&stop, 1);

    if (cs->use_npu) pthread_join(tn, NULL);
    if (cs->gpu_mode != GPU_MODE_OFF) pthread_join(tg, NULL);
    if (cs->cpu_mode != CPU_MODE_OFF) pthread_join(tc, NULL);

    double ni = (cs->use_npu && ctx.npu_dsp_us > 0) ? ((double)ctx.npu_bytes / (ctx.npu_dsp_us * 1e3)) : 0.0;
    double nw = (cs->use_npu && ctx.npu_wall_s > 0) ? ((double)ctx.npu_bytes / (ctx.npu_wall_s * 1e9)) : 0.0;
    double gg = (cs->gpu_mode != GPU_MODE_OFF && ctx.gpu_wall_s > 0) ? ((double)ctx.gpu_bytes / (ctx.gpu_wall_s * 1e9)) : 0.0;
    double cg = (cs->cpu_mode != CPU_MODE_OFF && ctx.cpu_wall_s > 0) ? ((double)ctx.cpu_bytes / (ctx.cpu_wall_s * 1e9)) : 0.0;
    /* Note: for memcpy/stnp, cg is PAYLOAD GB/s; physical DRAM traffic is 2x cg (or 3x with RFO) */
    cs->npu_inner_gb[pass] = ni;
    cs->npu_wall_gb[pass]  = nw;
    cs->gpu_gb[pass]       = gg;
    cs->cpu_gb[pass]       = cg;
    cs->tot_inner_gb[pass] = ni + gg + cg;
    cs->vbad[pass]         = ctx.npu_vbad;

    printf("  [P%d] %-28s | NPU:%6.2f(w%5.2f) | GPU:%6.2f | CPU:%6.2f | SUM:%6.2f GB/s%s\n",
           pass + 1, cs->label, ni, nw, gg, cg, ni + gg + cg,
           ctx.npu_vbad ? " [BAD_SENTINEL!]" : "");
    fflush(stdout);
}

int main(int argc, char **argv) {
    int skip_early = (argc > 1 && (strcmp(argv[1], "--fast") == 0 || strcmp(argv[1], "--dp4a") == 0));
    int dp4a_only  = (argc > 1 && strcmp(argv[1], "--dp4a") == 0);
    printf("===========================================================================\n");
    printf("  TIER-2 HYBRID OFFLOADING REAL-SILICON A/B PROBE (SM8850 / NX809J)\n");
    printf("===========================================================================\n");
    printf("  Expert sizes: W4_G64 = %u B (%.3f MiB) | W3_G64 = %u B | IQ3_exact = %u B | 1.18MiB_nom = %u B\n",
           EXP_W4_BYTES, EXP_W4_BYTES / 1048576.0, EXP_W3_BYTES, EXP_IQ3_EXACT, EXP_IQ3_NOM);
    double t_start_c = read_batt_temp_c();
    printf("  Pre-flight: MemAvailable = %.2f GiB | Battery temp = %.1f C\n",
           read_meminfo_kb("MemAvailable") / 1048576.0, t_start_c);

    /* Open Hexagon v81 Unsigned PD & lock TURBO clocks */
    struct remote_rpc_control_unsigned_module um = { CDSP_DOMAIN_ID, 1 };
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    remote_handle64 h_dsp = 0;
    int rc = npu_probe_open(npu_probe_URI CDSP_DOMAIN, &h_dsp);
    if (rc != 0) { printf("FATAL: npu_probe_open failed rc=0x%x\n", rc); return 1; }

    uint32_t hw_thr=0, arch_v=0, hvx_u=0, hmx_cnt=0, vtcm_av=0, vtcm_pg=0, vtcm_npg=0, vtcm_lk=0;
    int32_t hmx_rc=0, hmx_lm=0, pwr_rc=0, pwr_l5_rc=0, hmx_pwr_rc=0;
    uint32_t clk=0, clk_l5=0, hmx_clk=0, dma_clk=0, max_clk=0, max_bus=0;
    uint64_t max_bw=0;
    npu_probe_get_info(h_dsp, &hw_thr, &arch_v, &hvx_u, &hmx_cnt, &vtcm_av, &vtcm_pg, &vtcm_npg, &vtcm_lk,
                       &hmx_rc, &hmx_lm, &pwr_rc, &pwr_l5_rc, &hmx_pwr_rc,
                       &clk, &clk_l5, &hmx_clk, &dma_clk, &max_clk, &max_bus, &max_bw);
    printf("  Hexagon v81: arch=0x%x thr=%u hvx=%u vtcm=%u KiB | clk=%u MHz hmx=%u MHz\n",
           arch_v, hw_thr, hvx_u, vtcm_lk >> 10, clk, hmx_clk);

    void *dl_rpc = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_NOLOAD);
    if (!dl_rpc) dl_rpc = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_LAZY);
    fastrpc_mmap_fn p_fmmap = dl_rpc ? (fastrpc_mmap_fn)dlsym(dl_rpc, "fastrpc_mmap") : NULL;
    fastrpc_munmap_fn p_fmunmap = dl_rpc ? (fastrpc_munmap_fn)dlsym(dl_rpc, "fastrpc_munmap") : NULL;

    /* Init Adreno 840v2 OpenCL */
    ocl_t ocl;
    if (init_ocl(&ocl) != 0) { printf("WARNING: OpenCL init failed!\n"); }
    else { printf("  Adreno 840v2 OpenCL ready (cl_khr_integer_dot_product=%d)\n", ocl.has_i8dot); }
    fflush(stdout);

    /* =====================================================================
     * SECTION A: Hardware Coherency Check + 5.0 GiB Adreno Zero-Copy Check
     * ===================================================================== */
    double mmap_2m_med = 0, mmap_16m_med = 0, mmap_64m_med = 0, mmap_512m_med = 0;
    double mmap_2m_pres = 0, mmap_16m_pres = 0, mmap_512m_pres = 0;
    (void)mmap_64m_med;
    if (!skip_early) {
    printf("\n=== [A] CPU<->CDSP COHERENCY & 5.0 GiB ADRENO ZERO-COPY BIND CHECK ===\n");
    if (p_fmmap && p_fmunmap) {
        size_t csz = 2ull * 1024 * 1024;
        uint8_t *cb = (uint8_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, csz);
        int cfd = rpcmem_to_fd(cb);
        *(uint64_t *)cb = 0x1111222233334444ull;
        arm64_clean_dcache_poc(cb, 64);
        int mrc = p_fmmap(CDSP_DOMAIN_ID, cfd, cb, 0, csz, FASTRPC_MAP_FD);
        int32_t drc=0; uint64_t dva=0, dpa=0, vs=0, ve=0; uint32_t psz=0;
        npu_probe_verify_fd_map(h_dsp, cfd, csz, 0, &drc, &dva, &dpa, &vs, &ve, &psz);
        /* Mutate on CPU WITHOUT dc cvac */
        *(volatile uint64_t *)cb = 0x9999888877776666ull;
        __asm__ volatile("dmb ish" ::: "memory");
        uint64_t vs2 = 0;
        npu_probe_verify_fd_map(h_dsp, cfd, csz, 0, &drc, &dva, &dpa, &vs2, &ve, &psz);
        arm64_clean_dcache_poc(cb, 64);
        uint64_t vs3 = 0;
        npu_probe_verify_fd_map(h_dsp, cfd, csz, 0, &drc, &dva, &dpa, &vs3, &ve, &psz);
        printf("  fastrpc_mmap(2MB) rc=0x%x | init=0x%016llx | no-flush=0x%016llx (%s) | post-cvac=0x%016llx\n",
               mrc, (unsigned long long)vs, (unsigned long long)vs2,
               (vs2 == 0x9999888877776666ull) ? "COHERENT" : "STALE (needs dc cvac!)",
               (unsigned long long)vs3);
        p_fmunmap(CDSP_DOMAIN_ID, cfd, cb, csz);
        rpcmem_free(cb);
    }

    if (ocl.ok) {
        /* Try simultaneous binding of 10 x 512 MiB = 5.0 GiB rpcmem fds into Adreno OpenCL */
        const size_t SLAB = 512ull * 1024 * 1024;
        void *ptrs[12] = {0};
        cl_mem mems[12] = {0};
        int n_bound = 0;
        const char *zdesc = "";
        for (int i = 0; i < 10; i++) {
            long av = read_meminfo_kb("MemAvailable");
            if (av > 0 && av < 2000 * 1024) {
                printf("  Adreno 5GiB bind guard stop at %d x 512MiB (MemAvail=%.2f GiB)\n",
                       i, av / 1048576.0);
                break;
            }
            ptrs[i] = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, SLAB);
            if (!ptrs[i]) break;
            /* Touch first & last 4KB page */
            *(uint32_t *)ptrs[i] = 0xABCD0000u | (uint32_t)i;
            *((uint32_t *)((uint8_t *)ptrs[i] + SLAB - 16)) = 0xDCBA0000u | (uint32_t)i;
            int fd = rpcmem_to_fd(ptrs[i]);
            mems[i] = ocl_import_rpcmem(&ocl, fd, ptrs[i], SLAB, CL_MEM_READ_ONLY,
                                        CL_MEM_HOST_IOCOHERENT_QCOM, &zdesc);
            if (!mems[i]) {
                printf("  Adreno zero-copy bind FAILED at slab[%d] (%.1f GiB bound)\n", i, n_bound * 0.5);
                rpcmem_free(ptrs[i]); ptrs[i] = NULL;
                break;
            }
            n_bound++;
        }
        /* Read 16 B from first & last slab via GPU kernel to confirm valid GPU VA mapping */
        int gpu_ok = 0;
        if (n_bound > 0) {
            cl_uint one = 1u; size_t g1 = 1, l1 = 1;
            cl_uint r_first = 0, r_last = 0;
            ocl.SetKernelArg(ocl.k_bw, 0, sizeof(cl_mem), &mems[0]);
            ocl.SetKernelArg(ocl.k_bw, 1, sizeof(cl_mem), &ocl.bw_out);
            ocl.SetKernelArg(ocl.k_bw, 2, sizeof(cl_uint), &one);
            ocl.EnqueueNDRangeKernel(ocl.q, ocl.k_bw, 1, NULL, &g1, &l1, 0, NULL, NULL);
            ocl.EnqueueReadBuffer(ocl.q, ocl.bw_out, CL_TRUE, 0, 4, &r_first, 0, NULL, NULL);

            ocl.SetKernelArg(ocl.k_bw, 0, sizeof(cl_mem), &mems[n_bound - 1]);
            ocl.EnqueueNDRangeKernel(ocl.q, ocl.k_bw, 1, NULL, &g1, &l1, 0, NULL, NULL);
            ocl.EnqueueReadBuffer(ocl.q, ocl.bw_out, CL_TRUE, 0, 4, &r_last, 0, NULL, NULL);
            gpu_ok = (r_first == 0xABCD0000u && r_last == (0xABCD0000u | (uint32_t)(n_bound - 1)));
            printf("  Adreno zero-copy simultaneous bind: %d x 512 MiB = %.1f GiB [%s] | sentinel=%s (0x%x, 0x%x)\n",
                   n_bound, n_bound * 0.5, zdesc, gpu_ok ? "MATCH" : "MISMATCH", r_first, r_last);
        }
        for (int i = 0; i < 10; i++) {
            if (mems[i]) ocl.ReleaseMemObject(mems[i]);
            if (ptrs[i]) rpcmem_free(ptrs[i]);
        }
        printf("  Post-5GiB-check MemAvailable = %.2f GiB\n", read_meminfo_kb("MemAvailable") / 1048576.0);
    }
    fflush(stdout);

    /* =====================================================================
     * SECTION C (run early while memory is fresh): Path 2 — Dynamic fastrpc_mmap/munmap
     * ===================================================================== */
    printf("\n=== [PATH 2] DYNAMIC fastrpc_mmap / fastrpc_munmap LATENCY ===\n");
    if (p_fmmap && p_fmunmap) {
        size_t sizes[4] = { 2ull<<20, 16ull<<20, 64ull<<20, 512ull<<20 };
        int    iters[4] = { 24, 20, 12, 8 };
        for (int pres = 0; pres < 2; pres++) {
            void *pin_p[6] = {0};
            int   pin_fd[6] = {-1,-1,-1,-1,-1,-1};
            int   n_pin = 0;
            if (pres == 1) {
                for (int i = 0; i < 6; i++) {
                    if (read_meminfo_kb("MemAvailable") < 2200 * 1024) break;
                    pin_p[i] = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 512ull<<20);
                    if (!pin_p[i]) break;
                    *(uint64_t *)pin_p[i] = 0x55AA0000ull + i;
                    pin_fd[i] = rpcmem_to_fd(pin_p[i]);
                    if (p_fmmap(CDSP_DOMAIN_ID, pin_fd[i], pin_p[i], 0, 512ull<<20, FASTRPC_MAP_FD) != 0) {
                        rpcmem_free(pin_p[i]); pin_p[i] = NULL; break;
                    }
                    n_pin++;
                }
                printf("  -- UNDER TIER-1 VA PRESSURE (%d x 512 MiB = %.1f GiB pinned, MemAvail=%.2f GiB) --\n",
                       n_pin, n_pin * 0.5, read_meminfo_kb("MemAvailable") / 1048576.0);
            } else {
                printf("  -- UNLOADED (0 GiB pinned, MemAvail=%.2f GiB) --\n",
                       read_meminfo_kb("MemAvailable") / 1048576.0);
            }
            for (int mode = 0; mode < 2; mode++) {
                if (pres == 1 && mode == 1) continue; /* test DELAYED once unloaded to stay fast */
                int flag = (mode == 0) ? FASTRPC_MAP_FD : FASTRPC_MAP_FD_DELAYED;
                const char *mname = (mode == 0) ? "FASTRPC_MAP_FD" : "FASTRPC_MAP_FD_DELAYED";
                printf("  [%s]\n", mname);
                for (int si = 0; si < 4; si++) {
                    if (pres == 1 && si == 2) continue;
                    size_t sz = sizes[si];
                    int nit = iters[si];
                    void *tp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, sz);
                    if (!tp) { printf("    %zu MiB alloc failed\n", sz>>20); continue; }
                    /* Fault pages every 2MB so physical pages are committed (realistic warm RAM!) */
                    for (size_t off = 0; off < sz; off += 4096) ((uint8_t *)tp)[off] = (uint8_t)(off >> 12);
                    *(uint64_t *)tp = 0xCAFE123400000000ull | (uint64_t)si;
                    *(uint64_t *)((uint8_t *)tp + sz - 8) = 0xBEEF567800000000ull | (uint64_t)si;
                    int tfd = rpcmem_to_fd(tp);

                    double tm[32], tg[32], tu[32], tt[32];
                    int ok_n = 0;
                    for (int it = -2; it < nit; it++) {
                        double t0 = now_us();
                        int mrc = p_fmmap(CDSP_DOMAIN_ID, tfd, tp, 0, sz, flag);
                        double t1 = now_us();
                        if (mrc != 0) {
                            printf("    %zu MiB fastrpc_mmap failed rc=0x%x at it=%d\n", sz>>20, mrc, it);
                            break;
                        }
                        int32_t drc=0; uint64_t dva=0, dpa=0, vs=0, ve=0; uint32_t psz=0;
                        npu_probe_verify_fd_map(h_dsp, tfd, sz, (uint32_t)mode, &drc, &dva, &dpa, &vs, &ve, &psz);
                        double t2 = now_us();
                        p_fmunmap(CDSP_DOMAIN_ID, tfd, tp, sz);
                        double t3 = now_us();
                        if (it >= 0) {
                            tm[ok_n] = t1 - t0;
                            tg[ok_n] = t2 - t1;
                            tu[ok_n] = t3 - t2;
                            tt[ok_n] = (t1 - t0) + (t3 - t2);
                            ok_n++;
                        }
                    }
                    if (ok_n > 0) {
                        char lb[64];
                        double med_mm = 0, med_get = 0, med_un = 0, med_tot = 0;
                        snprintf(lb, sizeof(lb), "%3zu MiB mmap", sz>>20);
                        print_stats_us(lb, tm, ok_n, &med_mm);
                        snprintf(lb, sizeof(lb), "%3zu MiB get+rd+put (RPC)", sz>>20);
                        print_stats_us(lb, tg, ok_n, &med_get);
                        snprintf(lb, sizeof(lb), "%3zu MiB munmap", sz>>20);
                        print_stats_us(lb, tu, ok_n, &med_un);
                        snprintf(lb, sizeof(lb), "%3zu MiB mmap+munmap", sz>>20);
                        print_stats_us(lb, tt, ok_n, &med_tot);
                        if (mode == 0 && pres == 0) {
                            if (si == 0) mmap_2m_med = med_tot;
                            if (si == 1) mmap_16m_med = med_tot;
                            if (si == 2) mmap_64m_med = med_tot;
                            if (si == 3) mmap_512m_med = med_tot;
                        } else if (mode == 0 && pres == 1) {
                            if (si == 0) mmap_2m_pres = med_tot;
                            if (si == 1) mmap_16m_pres = med_tot;
                            if (si == 3) mmap_512m_pres = med_tot;
                        }
                    }
                    rpcmem_free(tp);
                }
            }
            for (int i = 0; i < n_pin; i++) {
                p_fmunmap(CDSP_DOMAIN_ID, pin_fd[i], pin_p[i], 512ull<<20);
                rpcmem_free(pin_p[i]);
            }
        }
    }
    } /* end !skip_early (Sections A + Path 2) */
    fflush(stdout);

    /* =====================================================================
     * Allocate Main Cold Buffers (960 MiB total — independent physical pages!)
     * ===================================================================== */
    uint8_t *dsp_buf     = (uint8_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, DSP_BUF_BYTES);
    uint8_t *t2_gpu_pool = (uint8_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, POOL_BYTES);
    uint8_t *t2_cpu_pool = (uint8_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, CPU_POOL_BYTES);
    uint8_t *t1_dst_buf  = (uint8_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, T1_DST_BYTES);
    if (!dsp_buf || !t2_gpu_pool || !t2_cpu_pool || !t1_dst_buf) {
        printf("FATAL: main buffer alloc failed!\n");
        return 2;
    }

    int r1 = fill_real_weight_entropy(t2_gpu_pool, POOL_BYTES, 16ll<<20, 0x123456789abcdef0ull);
    int r2 = fill_real_weight_entropy(t2_cpu_pool, CPU_POOL_BYTES, 300ll<<20, 0xfedcba9876543210ull);
    sanitize_w4_scales(t2_gpu_pool, POOL_N_EXP);
    sanitize_w4_scales(t2_cpu_pool, CPU_POOL_N_EXP);
    /* Touch t1_dst & init dsp_buf sentinels */
    for (size_t off = 0; off < T1_DST_BYTES; off += 4096) t1_dst_buf[off] = (uint8_t)(off >> 12);
    for (size_t off = 0; off < DSP_BUF_BYTES; off += 4096) {
        *(uint32_t *)(dsp_buf + off) = 0x5A000000u | (uint32_t)(off >> 12);
        *(uint32_t *)(dsp_buf + off + 4092) = 0xA5000000u | (uint32_t)(off >> 12);
    }
    printf("\n  Weight pools initialized: gpu_pool=%s cpu_pool=%s (%u cold experts = %.2f MiB each)\n",
           r1 ? "REAL qwen4_iq3xxs.q4rm bytes" : "splitmix64",
           r2 ? "REAL qwen4_iq3xxs.q4rm bytes" : "splitmix64",
           POOL_N_EXP, (POOL_N_EXP * (double)EXP_W4_BYTES) / 1048576.0);
    printf("  MemAvailable after 832 MiB alloc = %.2f GiB\n", read_meminfo_kb("MemAvailable") / 1048576.0);

    /* Create realistic unit-variance activation inputs (M=8 tokens) */
    float   x_f32[8 * EXP_H];
    __fp16  x_f16[8 * EXP_H];
    int8_t  x_q8[8 * EXP_H];
    float   x_d[8 * (EXP_H / 64u)];
    uint64_t xs = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < 8 * EXP_H; i++) {
        xs ^= xs >> 12; xs ^= xs << 25; xs ^= xs >> 27;
        float v = ((float)((int64_t)(xs & 0xFFFFu) - 32768) / 32768.0f) * 0.5f;
        x_f32[i] = v;
        x_f16[i] = (__fp16)v;
    }
    for (uint32_t m = 0; m < 8; m++) {
        quantize_f32_to_q8_g64(x_f32 + m * EXP_H, x_q8 + m * EXP_H, x_d + m * (EXP_H / 64u), EXP_H);
    }

    /* Reference output for expert 0 (t2_gpu_pool) */
    __fp16 y_ref[EXP_H], y_cpu_chk[EXP_H];
    w4g64_expert_ref_f32(t2_gpu_pool, x_f32, y_ref);
    w4g64_expert_sdot_1t(t2_gpu_pool, x_q8, x_d, y_cpu_chk, 1);
    {
        double dot = 0, na = 0, nb = 0, maxe = 0;
        for (uint32_t i = 0; i < EXP_H; i++) {
            double a = (double)y_ref[i], b = (double)y_cpu_chk[i];
            dot += a * b; na += a * a; nb += b * b;
            double e = fabs(a - b); if (e > maxe) maxe = e;
        }
        printf("  CPU NEON sdot correctness vs FP32 ref: cos=%.6f | max_abs_err=%.5f\n",
               dot / (sqrt(na * nb) + 1e-18), maxe);
    }

    /* Solo NPU uDMA baseline verification */
    double solo_udma_gb = 0.0;
    {
        uint64_t us=0, cyc=0; uint32_t st=0, ds=0, vok=0, vbad=0, fg=0, fe=0;
        npu_probe_bench_udma_verified(h_dsp, dsp_buf, (int)DSP_BUF_BYTES, 1024*1024, 2, 21,
                                      &us, &cyc, &st, &ds, &vok, &vbad, &fg, &fe);
        npu_probe_bench_udma_verified(h_dsp, dsp_buf, (int)DSP_BUF_BYTES, 1024*1024, 16, 21,
                                      &us, &cyc, &st, &ds, &vok, &vbad, &fg, &fe);
        double bytes = (double)DSP_BUF_BYTES * 16.0;
        solo_udma_gb = bytes / (us * 1e3);
        printf("  Solo NPU uDMA srcbypass=1 (16x192MiB): %llu us => %.2f GB/s (ok=%u bad=%u) | 1.18MiB=%.1f us | W4=%.1f us\n",
               (unsigned long long)us, solo_udma_gb, vok, vbad,
               (double)EXP_IQ3_NOM / (solo_udma_gb * 1e3),
               (double)EXP_W4_BYTES / (solo_udma_gb * 1e3));
    }
    fflush(stdout);

    /* =====================================================================
     * SECTION B: Path 1 — CPU Copy Tier-2 -> Tier-1 (memcpy / stnp / +cvac)
     * ===================================================================== */
    double best_copy_iq3_us = 1e9, best_copy_w4_us = 1e9;
    double best_copy_iq3_cvac_us = 1e9, best_copy_w4_cvac_us = 1e9;
    if (!skip_early) {
    printf("\n=== [PATH 1] CPU COPY TIER-2 -> TIER-1 (COLD 242 MiB SRC POOL) ===\n");
    {
        int c_cfgs[4][8] = {
            {7,0,0,0,0,0,0,0},
            {4,5,6,7,0,0,0,0},
            {2,3,4,5,6,7,0,0},
            {0,1,2,3,4,5,6,7},
        };
        int nts[4] = {1, 4, 6, 8};
        const char *nt_names[4] = {"1T(P)", "4T(2P+2p)", "6T(2P+4p)", "8T(all)"};
        struct { int task; size_t dst_sz; const char *name; int has_cvac; } modes[] = {
            { TASK_COPY_MEMCPY,      T1_DST_BYTES,  "memcpy   cold->128M", 0 },
            { TASK_COPY_STNP,        T1_DST_BYTES,  "stnp(NT) cold->128M", 0 },
            { TASK_COPY_MEMCPY,      T1_RING_BYTES, "memcpy   cold->8M  ", 0 },
            { TASK_COPY_STNP,        T1_RING_BYTES, "stnp(NT) cold->8M  ", 0 },
            { TASK_COPY_MEMCPY_CVAC, T1_RING_BYTES, "memcpy+cvac  ->8M  ", 1 },
            { TASK_COPY_STNP_CVAC,   T1_RING_BYTES, "stnp+cvac    ->8M  ", 1 },
        };
        for (int ci = 0; ci < 4; ci++) {
            cpu_pool_t pool;
            pool_init(&pool, nts[ci], c_cfgs[ci]);
            pool.src_pool = t2_cpu_pool;
            pool.dst_pool = t1_dst_buf;
            for (size_t mi = 0; mi < sizeof(modes)/sizeof(modes[0]); mi++) {
                if (nts[ci] == 1 && mi >= 2) continue;
                pool.dst_mask_bytes = modes[mi].dst_sz;
                /* Test 1.18 MiB (200 cold experts = 236 MiB) */
                pool.item_bytes = EXP_IQ3_NOM;
                pool.src_mod = (uint32_t)(POOL_BYTES / EXP_IQ3_NOM);
                pool.n_items = pool.src_mod;
                pool.src_start = 0;
                pool_run(&pool, modes[mi].task); /* warmup */
                double t0 = now_s();
                for (int r = 0; r < 2; r++) pool_run(&pool, modes[mi].task);
                double dt = now_s() - t0;
                double tot_b = (double)pool.n_items * EXP_IQ3_NOM * 2.0;
                double pgb = tot_b / (dt * 1e9);
                double us_iq3 = (dt * 1e6) / (pool.n_items * 2.0);
                double us_w4  = (double)EXP_W4_BYTES / (pgb * 1e3);
                printf("  %-9s %-20s | payload=%5.2f GB/s (2x=%5.1f) | 1.18M=%6.1f us | W4=%6.1f us\n",
                       nt_names[ci], modes[mi].name, pgb, pgb * 2.0, us_iq3, us_w4);
                if (!modes[mi].has_cvac && us_iq3 < best_copy_iq3_us) {
                    best_copy_iq3_us = us_iq3; best_copy_w4_us = us_w4;
                }
                if (modes[mi].has_cvac && us_iq3 < best_copy_iq3_cvac_us) {
                    best_copy_iq3_cvac_us = us_iq3; best_copy_w4_cvac_us = us_w4;
                }
            }
            pool_destroy(&pool);
        }
    }
    } /* end !skip_early Path 1 */
    fflush(stdout);

    /* =====================================================================
     * SECTION D: Path 3 — In-Place Oryon CPU NEON sdot W4_G64 GEMV
     * ===================================================================== */
    __fp16 *cpu_y_out = (__fp16 *)aligned_alloc(64, 16 * 8 * EXP_H * sizeof(__fp16));
    float  *g_tmp = (float *)aligned_alloc(64, 8 * EXP_I * sizeof(float));
    float  *u_tmp = (float *)aligned_alloc(64, 8 * EXP_I * sizeof(float));
    float  *h_tmp = (float *)aligned_alloc(64, 8 * EXP_I * sizeof(float));
    float  *y_tmp = (float *)aligned_alloc(64, 8 * EXP_H * sizeof(float));
    int8_t *hq_tmp = (int8_t *)aligned_alloc(64, 8 * EXP_I);
    float  *hd_tmp = (float *)aligned_alloc(64, 8 * (EXP_I / 64u) * sizeof(float));

    double best_cpu_w4_us_m1 = 1e9, best_cpu_w4_gb_m1 = 0.0;
    double cpu_6t_n4_us = 0, cpu_6t_n19_us = 0;
    if (!dp4a_only) {
    printf("\n=== [PATH 3] IN-PLACE ORYON CPU NEON sdot W4_G64 SwiGLU EXPERT ===\n");
    {
        int c_cfgs[4][8] = {
            {7,0,0,0,0,0,0,0},
            {4,5,6,7,0,0,0,0},
            {2,3,4,5,6,7,0,0},
            {0,1,2,3,4,5,6,7},
        };
        int nts[4] = {1, 4, 6, 8};
        const char *nt_names[4] = {"1T(P)", "4T(2P+2p)", "6T(2P+4p)", "8T(all)"};

        for (int ci = 0; ci < 4; ci++) {
            cpu_pool_t pool;
            pool_init(&pool, nts[ci], c_cfgs[ci]);
            pool.exp_pool = t2_cpu_pool;
            pool.xq = x_q8; pool.xd = x_d;
            pool.y_out = cpu_y_out;
            pool.exp_mod = POOL_N_EXP;
            pool.M = 1;

            /* 1. L2-hot compute ceiling (single 1.59 MiB expert repeated) */
            if (nts[ci] == 1 || nts[ci] == 6) {
                pool.exp_mod = 1; pool.n_exp = (nts[ci] == 1) ? 40 : 120; pool.exp_start = 0;
                pool_run(&pool, TASK_GEMV_BATCH_STEAL);
                double t0 = now_s();
                pool_run(&pool, TASK_GEMV_BATCH_STEAL);
                double dt = now_s() - t0;
                double gb = ((double)pool.n_exp * EXP_W4_BYTES) / (dt * 1e9);
                printf("  %-9s L2-HOT compute ceiling (M=1): %6.1f us/exp => %6.2f GB/s\n",
                       nt_names[ci], (dt * 1e6) / pool.n_exp, gb);
                pool.exp_mod = POOL_N_EXP;
            }

            /* 2. Cold streaming 152 experts (242.25 MiB, expert-stealing) */
            pool.n_exp = POOL_N_EXP; pool.exp_start = 0;
            pool_run(&pool, TASK_GEMV_BATCH_STEAL);
            double t0 = now_s();
            for (int r = 0; r < 2; r++) pool_run(&pool, TASK_GEMV_BATCH_STEAL);
            double dt = now_s() - t0;
            double us_e = (dt * 1e6) / (POOL_N_EXP * 2.0);
            double gb = ((double)EXP_W4_BYTES) / (us_e * 1e3);
            printf("  %-9s COLD stream N=152 (M=1)     : %6.1f us/exp => %6.2f GB/s (eq 1.18M=%.1f us)\n",
                   nt_names[ci], us_e, gb, (double)EXP_IQ3_NOM / (gb * 1e3));
            if (us_e < best_cpu_w4_us_m1) { best_cpu_w4_us_m1 = us_e; best_cpu_w4_gb_m1 = gb; }

            /* 3. For 6T, also test realistic per-layer batching N=1, N=4 (K=1), N=19 (K=8) + token reuse M=2,4,8 */
            if (nts[ci] == 6) {
                /* Row-parallel N=1 cold */
                uint32_t cur = 0;
                double t_s = now_s();
                const int R1 = 64;
                for (int i = 0; i < R1; i++) {
                    pool_run_single_expert_rowpar(&pool, cur, 1, x_q8, x_d, g_tmp, u_tmp, h_tmp, hq_tmp, hd_tmp, y_tmp, cpu_y_out);
                    cur = (cur + 1) % POOL_N_EXP;
                }
                double dt1 = now_s() - t_s;
                printf("  6T(2P+4p) COLD row-par N=1  (M=1)     : %6.1f us/exp => %6.2f GB/s\n",
                       (dt1 * 1e6) / R1, ((double)EXP_W4_BYTES * R1) / (dt1 * 1e9));

                /* Per-layer N=4 cold (38 layers * 4 = 152 cold experts) */
                t_s = now_s();
                for (uint32_t l = 0; l < 38; l++) {
                    for (uint32_t j = 0; j < 4; j++) {
                        pool_run_single_expert_rowpar(&pool, l * 4 + j, 1, x_q8, x_d, g_tmp, u_tmp, h_tmp, hq_tmp, hd_tmp, y_tmp, cpu_y_out);
                    }
                }
                double dt4 = now_s() - t_s;
                cpu_6t_n4_us = (dt4 * 1e6) / 152.0;
                printf("  6T(2P+4p) COLD row-par N=4/lyr (M=1)  : %6.1f us/exp => %6.2f GB/s (%.0f us/layer)\n",
                       cpu_6t_n4_us, ((double)EXP_W4_BYTES * 152.0) / (dt4 * 1e9), cpu_6t_n4_us * 4.0);

                /* Per-layer N=19 cold (8 layers * 19 = 152 cold experts, expert-stealing) */
                t_s = now_s();
                for (uint32_t l = 0; l < 8; l++) {
                    pool.exp_start = l * 19; pool.n_exp = 19; pool.M = 1;
                    pool_run(&pool, TASK_GEMV_BATCH_STEAL);
                }
                double dt19 = now_s() - t_s;
                cpu_6t_n19_us = (dt19 * 1e6) / 152.0;
                printf("  6T(2P+4p) COLD steal  N=19/lyr (M=1)  : %6.1f us/exp => %6.2f GB/s (%.0f us/layer)\n",
                       cpu_6t_n19_us, ((double)EXP_W4_BYTES * 152.0) / (dt19 * 1e9), cpu_6t_n19_us * 19.0);

                /* Multi-token reuse M = 2, 4, 8 (cold N=152 experts) */
                uint32_t ms[3] = {2, 4, 8};
                for (int mi = 0; mi < 3; mi++) {
                    pool.exp_start = 0; pool.n_exp = POOL_N_EXP; pool.M = ms[mi];
                    double tm0 = now_s();
                    pool_run(&pool, TASK_GEMV_BATCH_STEAL);
                    double dtm = now_s() - tm0;
                    double ue = (dtm * 1e6) / POOL_N_EXP;
                    printf("  6T(2P+4p) COLD stream N=152 (M=%u)     : %6.1f us/exp => %6.2f GB/s (%.1f us/tok-exp)\n",
                           ms[mi], ue, (double)EXP_W4_BYTES / (ue * 1e3), ue / ms[mi]);
                }
            }
            pool_destroy(&pool);
        }
    }
    } /* end !dp4a_only Path 3 */
    fflush(stdout);

    /* =====================================================================
     * SECTION E: Path 4 — In-Place Adreno 840v2 OpenCL Zero-Copy W4_G64 GEMV
     * ===================================================================== */
    printf("\n=== [PATH 4] IN-PLACE ADRENO 840v2 OPENCL ZERO-COPY W4_G64 SwiGLU ===\n");
    cl_mem gpu_pool_mem = NULL, gpu_ids_mem = NULL, gpu_x_mem = NULL, gpu_h_mem = NULL, gpu_y_mem = NULL;
    uint32_t *ids_host = NULL;
    __fp16   *x_gpu_host = NULL, *y_gpu_host = NULL;
    double gpu_noop_rtt_us = 0, gpu_n1_us = 0, gpu_n4_us = 0, gpu_n19_us = 0, gpu_n152_us = 0, gpu_n152_gb = 0;
    double gpu_raw_bw_gb = 0;

    if (ocl.ok) {
        const char *pdesc = "";
        int gfd = rpcmem_to_fd(t2_gpu_pool);
        gpu_pool_mem = ocl_import_rpcmem(&ocl, gfd, t2_gpu_pool, POOL_BYTES, CL_MEM_READ_ONLY,
                                         CL_MEM_HOST_IOCOHERENT_QCOM, &pdesc);
        /* Zero-copy tiny control & I/O rpcmem buffers */
        ids_host   = (uint32_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 4096);
        x_gpu_host = (__fp16   *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 8 * EXP_H * 2);
        y_gpu_host = (__fp16   *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 16 * 8 * EXP_H * 2);
        memcpy(x_gpu_host, x_f16, sizeof(x_f16));
        for (uint32_t i = 0; i < POOL_N_EXP; i++) ids_host[i] = (i * 37u) % POOL_N_EXP; /* scattered pseudo-random! */

        gpu_ids_mem = ocl_import_rpcmem(&ocl, rpcmem_to_fd(ids_host), ids_host, 4096,
                                        CL_MEM_READ_ONLY, CL_MEM_HOST_IOCOHERENT_QCOM, NULL);
        gpu_x_mem   = ocl_import_rpcmem(&ocl, rpcmem_to_fd(x_gpu_host), x_gpu_host, 8 * EXP_H * 2,
                                        CL_MEM_READ_ONLY, CL_MEM_HOST_IOCOHERENT_QCOM, NULL);
        gpu_y_mem   = ocl_import_rpcmem(&ocl, rpcmem_to_fd(y_gpu_host), y_gpu_host, 16 * 8 * EXP_H * 2,
                                        CL_MEM_READ_WRITE, CL_MEM_HOST_IOCOHERENT_QCOM, NULL);
        cl_int err = 0;
        gpu_h_mem   = ocl.CreateBuffer(ocl.ctx, CL_MEM_READ_WRITE,
                                       POOL_N_EXP * 8u * EXP_I * sizeof(__fp16), NULL, &err);
        printf("  Imported 256 MiB Tier-2 pool zero-copy: %s [%s]\n",
               gpu_pool_mem ? "OK" : "FAIL", pdesc);

        size_t pref_wg = 0;
        ocl.GetKernelWorkGroupInfo(ocl.k_gu_m1, ocl.dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                                   sizeof(pref_wg), &pref_wg, NULL);
        printf("  Preferred WG multiple (subgroup): %zu\n", pref_wg);

        if (gpu_pool_mem && gpu_ids_mem && gpu_x_mem && gpu_y_mem && gpu_h_mem) {
            /* 1. Verify numerical correctness vs FP32 ref on expert 0 */
            ids_host[0] = 0;
            memset(y_gpu_host, 0, EXP_H * 2);
            ocl_enqueue_experts(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, 1, 1);
            ocl.Finish(ocl.q);
            double dot = 0, na = 0, nb = 0, maxe = 0;
            for (uint32_t i = 0; i < EXP_H; i++) {
                double a = (double)y_ref[i], b = (double)y_gpu_host[i];
                dot += a * b; na += a * a; nb += b * b;
                double e = fabs(a - b); if (e > maxe) maxe = e;
            }
            printf("  GPU OpenCL W4_G64 correctness vs FP32 ref (ZC y_out): cos=%.6f | max_abs_err=%.5f\n",
                   dot / (sqrt(na * nb) + 1e-18), maxe);

            /* Restore scattered permutation */
            for (uint32_t i = 0; i < POOL_N_EXP; i++) ids_host[i] = (i * 37u) % POOL_N_EXP;

            /* 2. Pre-warm GPU clock to peak (30 x 192 MiB read_bw) */
            {
                size_t gws = 131072, lws = 256;
                cl_uint nv = (cl_uint)(DSP_BUF_BYTES / 16u);
                ocl.SetKernelArg(ocl.k_bw, 0, sizeof(cl_mem), &gpu_pool_mem);
                ocl.SetKernelArg(ocl.k_bw, 1, sizeof(cl_mem), &ocl.bw_out);
                ocl.SetKernelArg(ocl.k_bw, 2, sizeof(cl_uint), &nv);
                for (int i = 0; i < 10; i++)
                    ocl.EnqueueNDRangeKernel(ocl.q, ocl.k_bw, 1, NULL, &gws, &lws, 0, NULL, NULL);
                ocl.Finish(ocl.q);
                double t0 = now_s();
                for (int i = 0; i < 20; i++)
                    ocl.EnqueueNDRangeKernel(ocl.q, ocl.k_bw, 1, NULL, &gws, &lws, 0, NULL, NULL);
                ocl.Finish(ocl.q);
                double dt = now_s() - t0;
                gpu_raw_bw_gb = ((double)DSP_BUF_BYTES * 20.0) / (dt * 1e9);
                printf("  Pre-warmed GPU raw uint4 read_bw (20x192MiB): %.2f GB/s\n", gpu_raw_bw_gb);
            }

            /* 3. Raw empty-kernel dispatch + clFinish RTT latency */
            {
                size_t g1 = 1, l1 = 1;
                ocl.SetKernelArg(ocl.k_noop, 0, sizeof(cl_mem), &ocl.bw_out);
                for (int i = 0; i < 10; i++) {
                    ocl.EnqueueNDRangeKernel(ocl.q, ocl.k_noop, 1, NULL, &g1, &l1, 0, NULL, NULL);
                    ocl.Finish(ocl.q);
                }
                double rtt[40];
                for (int i = 0; i < 40; i++) {
                    double t0 = now_us();
                    ocl.EnqueueNDRangeKernel(ocl.q, ocl.k_noop, 1, NULL, &g1, &l1, 0, NULL, NULL);
                    ocl.Finish(ocl.q);
                    rtt[i] = now_us() - t0;
                }
                print_stats_us("noop 1-kernel RTT+Finish", rtt, 40, &gpu_noop_rtt_us);

                double t0 = now_us();
                for (int i = 0; i < 100; i++)
                    ocl.EnqueueNDRangeKernel(ocl.q, ocl.k_noop, 1, NULL, &g1, &l1, 0, NULL, NULL);
                ocl.Finish(ocl.q);
                printf("    noop 100-batched amortized  : %.1f us/kernel\n", (now_us() - t0) / 100.0);
            }

            /* 3b. GPU-transposed coalesced layout ceiling (col_ceil) & DP4A (if built) on N=152 cold */
            double gpu_col_gb = 0.0;
            {
                for (uint32_t j = 0; j < POOL_N_EXP; j++) ids_host[j] = (j * 37u) % POOL_N_EXP;
                ocl_enqueue_experts_col(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, POOL_N_EXP);
                ocl.Finish(ocl.q);
                double t0 = now_s();
                for (int r = 0; r < 6; r++)
                    ocl_enqueue_experts_col(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, POOL_N_EXP);
                ocl.Finish(ocl.q);
                double dt = now_s() - t0;
                double ue = (dt * 1e6) / (POOL_N_EXP * 6.0);
                gpu_col_gb = (double)EXP_W4_BYTES / (ue * 1e3);
                printf("  GPU COLD col-ceil N=152 (M=1) : %6.1f us/exp => %5.2f GB/s (GPU-transposed, 0 reduce barriers!)\n",
                       ue, gpu_col_gb);

                /* Also measure col-ceil batch sweep N=1,4,19 sync */
                uint32_t cb[3] = {1, 4, 19};
                for (int ci = 0; ci < 3; ci++) {
                    uint32_t nb = cb[ci];
                    uint32_t reps = (nb == 1) ? 40 : (nb == 4 ? 38 : 16);
                    ocl_enqueue_experts_col(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, nb);
                    ocl.Finish(ocl.q);
                    double tc0 = now_s();
                    for (uint32_t r = 0; r < reps; r++) {
                        for (uint32_t j = 0; j < nb; j++) ids_host[j] = ((r * nb + j) * 37u) % POOL_N_EXP;
                        ocl_enqueue_experts_col(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, nb);
                        ocl.Finish(ocl.q);
                    }
                    double dtc = now_s() - tc0;
                    double ub = (dtc * 1e6) / reps;
                    double uex = ub / nb;
                    printf("    col-ceil sync N=%2u (M=1)    : %7.1f us/batch | %6.1f us/exp => %5.2f GB/s\n",
                           nb, ub, uex, (double)EXP_W4_BYTES / (uex * 1e3));
                }

                if (ocl.has_dp4a_kern) {
                    cl_int e2 = 0;
                    ocl.xq_mem = ocl.CreateBuffer(ocl.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 8 * EXP_H, x_q8, &e2);
                    ocl.xd_mem = ocl.CreateBuffer(ocl.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 8 * (EXP_H/64u)*4, x_d, &e2);
                    ocl.hq_mem = ocl.CreateBuffer(ocl.ctx, CL_MEM_READ_WRITE, POOL_N_EXP * 8u * EXP_I, NULL, &e2);
                    ocl.hd_mem = ocl.CreateBuffer(ocl.ctx, CL_MEM_READ_WRITE, POOL_N_EXP * 8u * 8u * 4u, NULL, &e2);

                    /* 1) Verify DP4A-ROW correctness vs FP32 y_ref on expert 0 */
                    ids_host[0] = 0;
                    memset(y_gpu_host, 0, EXP_H * 2);
                    cl_int er = ocl_enqueue_dp4a(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_y_mem, 1, 0, 1);
                    cl_int ef = ocl.Finish(ocl.q);
                    double dr=0, nar=0, nbr=0, mer=0;
                    for (uint32_t i=0; i<EXP_H; i++) {
                        double a=(double)y_ref[i], b=(double)y_gpu_host[i];
                        dr+=a*b; nar+=a*a; nbr+=b*b; if (fabs(a-b)>mer) mer=fabs(a-b);
                    }
                    printf("  GPU DP4A-ROW check (enq=%d fin=%d): cos=%.6f | max_abs=%.5f\n",
                           er, ef, dr/(sqrt(nar*nbr)+1e-18), mer);

                    /* 2) Verify DP4A-COL correctness vs FP32 y_ref on genuinely transposed expert 0 -> slot 151 */
                    transpose_expert_to_col(t2_gpu_pool, t2_gpu_pool + (size_t)(POOL_N_EXP - 1u) * EXP_W4_BYTES);
                    ids_host[0] = POOL_N_EXP - 1u;
                    memset(y_gpu_host, 0, EXP_H * 2);
                    cl_int ec = ocl_enqueue_dp4a(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_y_mem, 1, 1, 1);
                    cl_int efc = ocl.Finish(ocl.q);
                    double dc=0, nac=0, nbc=0, mec=0;
                    for (uint32_t i=0; i<EXP_H; i++) {
                        double a=(double)y_ref[i], b=(double)y_gpu_host[i];
                        dc+=a*b; nac+=a*a; nbc+=b*b; if (fabs(a-b)>mec) mec=fabs(a-b);
                    }
                    printf("  GPU DP4A-COL check (enq=%d fin=%d): cos=%.6f | max_abs=%.5f\n",
                           ec, efc, dc/(sqrt(nac*nbc)+1e-18), mec);

                    /* 3) Full 3-matrix SwiGLU expert sweeps for BOTH DP4A-ROW (shared) and DP4A-COL (GPU-tiled)! */
                    double best_row_gb = 0, best_col_gb = 0;
                    uint32_t dbs[5] = {1, 4, 8, 19, 152};
                    for (int is_col = 0; is_col <= 1; is_col++) {
                        const char *tag = is_col ? "DP4A-COL" : "DP4A-ROW";
                        for (int bi = 0; bi < 5; bi++) {
                            uint32_t nb = dbs[bi];
                            uint32_t reps = (nb == 1) ? 40 : (nb == 4 ? 38 : (nb == 8 ? 20 : (nb == 19 ? 16 : 8)));
                            for (uint32_t j=0; j<nb; j++) ids_host[j] = (j * 37u) % POOL_N_EXP;
                            ocl_enqueue_dp4a(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_y_mem, nb, is_col, 1);
                            ocl.Finish(ocl.q);
                            double td0 = now_s();
                            for (uint32_t r = 0; r < reps; r++) {
                                for (uint32_t j=0; j<nb; j++) ids_host[j] = ((r*nb + j)*37u) % POOL_N_EXP;
                                ocl_enqueue_dp4a(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_y_mem, nb, is_col, 1);
                                ocl.Finish(ocl.q);
                            }
                            double dtd = now_s() - td0;
                            double ub = (dtd * 1e6) / reps;
                            double ue = ub / nb;
                            double gb = (double)EXP_W4_BYTES / (ue * 1e3);
                            printf("  GPU %s sync N=%3u (M=1): %7.1f us/batch | %6.1f us/exp => %5.2f GB/s (eq 1.18M=%.1f us)\n",
                                   tag, nb, ub, ue, gb, (double)EXP_IQ3_NOM / (gb * 1e3));
                            if (nb == 152) {
                                if (is_col) best_col_gb = gb; else best_row_gb = gb;
                            }
                        }
                    }
                    /* 4) Pipelined M=1,2,4,8 on DP4A-COL (8x152 back-to-back) */
                    for (uint32_t j=0; j<POOL_N_EXP; j++) ids_host[j] = (j * 37u) % POOL_N_EXP;
                    uint32_t dms[4] = {1, 2, 4, 8};
                    for (int mi = 0; mi < 4; mi++) {
                        uint32_t m = dms[mi];
                        ocl_enqueue_dp4a(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_y_mem, POOL_N_EXP, 1, m);
                        ocl.Finish(ocl.q);
                        double td0 = now_s();
                        for (int r = 0; r < 6; r++)
                            ocl_enqueue_dp4a(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_y_mem, POOL_N_EXP, 1, m);
                        ocl.Finish(ocl.q);
                        double dtd = now_s() - td0;
                        double ue = (dtd * 1e6) / (POOL_N_EXP * 6.0);
                        printf("  GPU DP4A-COL pipe N=152 (M=%u): %6.1f us/exp => %5.2f GB/s (%.1f us/tok-exp)\n",
                               m, ue, (double)EXP_W4_BYTES / (ue * 1e3), ue / m);
                    }
                    if (best_col_gb >= best_row_gb && best_col_gb > gpu_col_gb) {
                        ocl.gpu_dp4a_mode = 2;
                        printf("  [conc] Selected VERIFIED DP4A-COL (%.2f GB/s) for Section F!\n", best_col_gb);
                    } else if (best_row_gb > gpu_col_gb) {
                        ocl.gpu_dp4a_mode = 1;
                        printf("  [conc] Selected VERIFIED DP4A-ROW (%.2f GB/s) for Section F!\n", best_row_gb);
                    }
                }
            }

            /* 4. Cold scattered expert sweep: N_exp = 1, 4, 8, 19, 152 (blocking clFinish per batch) */
            if (!dp4a_only) {
            uint32_t batches[5] = { 1, 4, 8, 19, 152 };
            for (int bi = 0; bi < 5; bi++) {
                uint32_t nb = batches[bi];
                uint32_t reps = (nb == 1) ? 40 : (nb == 4 ? 38 : (nb == 8 ? 19 : (nb == 19 ? 16 : 6)));
                /* Warmup */
                ocl_enqueue_experts(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, nb, 1);
                ocl.Finish(ocl.q);

                double t0 = now_s();
                for (uint32_t r = 0; r < reps; r++) {
                    for (uint32_t j = 0; j < nb; j++) ids_host[j] = ((r * nb + j) * 37u) % POOL_N_EXP;
                    ocl_enqueue_experts(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, nb, 1);
                    ocl.Finish(ocl.q);
                }
                double dt = now_s() - t0;
                double us_batch = (dt * 1e6) / reps;
                double us_exp   = us_batch / nb;
                double gb       = (double)EXP_W4_BYTES / (us_exp * 1e3);
                printf("  GPU COLD sync N=%3u (M=1): %8.1f us/batch | %6.1f us/exp => %5.2f GB/s (eq 1.18M=%.1f us)\n",
                       nb, us_batch, us_exp, gb, (double)EXP_IQ3_NOM / (gb * 1e3));
                if (nb == 1) gpu_n1_us = us_exp;
                if (nb == 4) gpu_n4_us = us_exp;
                if (nb == 19) gpu_n19_us = us_exp;
                if (nb == 152) { gpu_n152_us = us_exp; gpu_n152_gb = gb; }
            }
            if (gpu_col_gb > gpu_n152_gb) {
                ocl.use_col_in_conc = 1;
                printf("  [conc] Using faster col-ceil OpenCL W4_G64 kernel (%.2f vs %.2f GB/s) in Section F!\n",
                       gpu_col_gb, gpu_n152_gb);
            }

            /* 5. Multi-token reuse M=2, 4, 8 (cold N=152) */
            for (uint32_t j = 0; j < POOL_N_EXP; j++) ids_host[j] = (j * 37u) % POOL_N_EXP;
            uint32_t ms[3] = { 2, 4, 8 };
            for (int mi = 0; mi < 3; mi++) {
                uint32_t m = ms[mi];
                ocl_enqueue_experts(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, POOL_N_EXP, m);
                ocl.Finish(ocl.q);
                double t0 = now_s();
                for (int r = 0; r < 4; r++) {
                    ocl_enqueue_experts(&ocl, gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem, POOL_N_EXP, m);
                }
                ocl.Finish(ocl.q);
                double dt = now_s() - t0;
                double ue = (dt * 1e6) / (POOL_N_EXP * 4.0);
                printf("  GPU COLD N=152 (M=%u)     : %6.1f us/exp => %5.2f GB/s (%.1f us/tok-exp)\n",
                       m, ue, (double)EXP_W4_BYTES / (ue * 1e3), ue / m);
            }
            } /* end !dp4a_only slow fp16 sweep */
        }
    }
    fflush(stdout);

    /* =====================================================================
     * SECTION F: ABBA-Interleaved Concurrent NPU uDMA srcbypass=1 NoC Matrix
     * ===================================================================== */
    printf("\n=== [F] ABBA-INTERLEAVED CONCURRENT NPU uDMA (srcbypass=1) NoC MATRIX (1.2s window) ===\n");
    printf("  (Note: CPU memcpy/stnp reports PAYLOAD GB/s; physical DRAM traffic is 2x-3x payload!)\n");
    combo_spec_t combos[] = {
        { "Solo NPU uDMA srcbyp=1",    1, GPU_MODE_OFF,     CPU_MODE_OFF,     0 },
        { "Solo CPU 6T NEON read_bw",  0, GPU_MODE_OFF,     CPU_MODE_READ_BW, 6 },
        { "Solo CPU 6T memcpy (payl)", 0, GPU_MODE_OFF,     CPU_MODE_MEMCPY,  6 },
        { "Solo CPU 6T stnp   (payl)", 0, GPU_MODE_OFF,     CPU_MODE_STNP,    6 },
        { "Solo CPU 6T W4_G64 GEMV",   0, GPU_MODE_OFF,     CPU_MODE_W4_GEMV, 6 },
        { "Solo GPU read_bw uint4",    0, GPU_MODE_READ_BW, CPU_MODE_OFF,     0 },
        { "Solo GPU W4_G64 GEMV",      0, GPU_MODE_W4_GEMV, CPU_MODE_OFF,     0 },
        { "uDMA + CPU 6T memcpy",      1, GPU_MODE_OFF,     CPU_MODE_MEMCPY,  6 },
        { "uDMA + CPU 6T stnp",        1, GPU_MODE_OFF,     CPU_MODE_STNP,    6 },
        { "uDMA + CPU 4T stnp",        1, GPU_MODE_OFF,     CPU_MODE_STNP,    4 },
        { "uDMA + CPU 6T read_bw",     1, GPU_MODE_OFF,     CPU_MODE_READ_BW, 6 },
        { "uDMA + CPU 6T W4_G64",      1, GPU_MODE_OFF,     CPU_MODE_W4_GEMV, 6 },
        { "uDMA + CPU 4T W4_G64",      1, GPU_MODE_OFF,     CPU_MODE_W4_GEMV, 4 },
        { "uDMA + GPU read_bw",        1, GPU_MODE_READ_BW, CPU_MODE_OFF,     0 },
        { "uDMA + GPU W4_G64",         1, GPU_MODE_W4_GEMV, CPU_MODE_OFF,     0 },
        { "GPU W4_G64 + CPU 6T W4",    0, GPU_MODE_W4_GEMV, CPU_MODE_W4_GEMV, 6 },
        { "uDMA + GPU W4 + CPU 4T W4", 1, GPU_MODE_W4_GEMV, CPU_MODE_W4_GEMV, 4 },
        { "uDMA + GPU W4 + CPU 6T W4", 1, GPU_MODE_W4_GEMV, CPU_MODE_W4_GEMV, 6 },
    };
    const int n_combos = (int)(sizeof(combos) / sizeof(combos[0]));
    const double dur_s = 1.2;

    /* Pass 1: forward (A->B) */
    printf("  -- Pass 1 (forward) --\n");
    for (int i = 0; i < n_combos; i++) {
        if (combos[i].gpu_mode != GPU_MODE_OFF && !gpu_pool_mem) continue;
        if (dp4a_only && !(i == 0 || i == 4 || i == 5 || i == 6 || i == 11 || i == 13 || i == 14 || i == 15 || i == 16 || i == 17)) continue;
        run_one_combo(&combos[i], 0, h_dsp, dsp_buf, &ocl,
                      gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem,
                      t2_cpu_pool, t1_dst_buf, x_q8, x_d, cpu_y_out, dur_s);
    }
    /* Pass 2: reverse (B->A) for ABBA thermal symmetry */
    printf("  -- Pass 2 (reverse — ABBA symmetry) --\n");
    for (int i = n_combos - 1; i >= 0; i--) {
        if (combos[i].gpu_mode != GPU_MODE_OFF && !gpu_pool_mem) continue;
        if (dp4a_only && !(i == 0 || i == 4 || i == 5 || i == 6 || i == 11 || i == 13 || i == 14 || i == 15 || i == 16 || i == 17)) continue;
        run_one_combo(&combos[i], 1, h_dsp, dsp_buf, &ocl,
                      gpu_pool_mem, gpu_ids_mem, gpu_x_mem, gpu_h_mem, gpu_y_mem,
                      t2_cpu_pool, t1_dst_buf, x_q8, x_d, cpu_y_out, dur_s);
    }

    printf("\n  === ABBA MEAN SUMMARY (Pass1+Pass2 avg, GB/s) ===\n");
    printf("  %-28s | %7s | %7s | %7s | %7s | %8s\n",
           "Combo", "NPU_in", "GPU", "CPU", "SUM_eff", "vbad");
    printf("  ----------------------------------------------------------------------------\n");
    for (int i = 0; i < n_combos; i++) {
        double ni = 0.5 * (combos[i].npu_inner_gb[0] + combos[i].npu_inner_gb[1]);
        double gg = 0.5 * (combos[i].gpu_gb[0] + combos[i].gpu_gb[1]);
        double cg = 0.5 * (combos[i].cpu_gb[0] + combos[i].cpu_gb[1]);
        printf("  %-28s | %7.2f | %7.2f | %7.2f | %7.2f | %8u\n",
               combos[i].label, ni, gg, cg, ni + gg + cg,
               combos[i].vbad[0] + combos[i].vbad[1]);
    }

    /* =====================================================================
     * SECTION G: End-to-End K=1 (144 Tier-2) & K=8 (750 Tier-2) Rollup
     * ===================================================================== */
    double udma_iq3_us = (double)EXP_IQ3_NOM / (solo_udma_gb * 1e3);
    double udma_w4_us  = (double)EXP_W4_BYTES / (solo_udma_gb * 1e3);

    double abba_udma_stnp6_cpu = 0.5 * (combos[8].cpu_gb[0] + combos[8].cpu_gb[1]);
    double abba_udma_stnp6_npu = 0.5 * (combos[8].npu_inner_gb[0] + combos[8].npu_inner_gb[1]);
    double abba_udma_cpu6_cpu  = 0.5 * (combos[11].cpu_gb[0] + combos[11].cpu_gb[1]);
    double abba_udma_cpu6_npu  = 0.5 * (combos[11].npu_inner_gb[0] + combos[11].npu_inner_gb[1]);
    double abba_udma_gpu_gpu   = 0.5 * (combos[14].gpu_gb[0] + combos[14].gpu_gb[1]);
    double abba_udma_gpu_npu   = 0.5 * (combos[14].npu_inner_gb[0] + combos[14].npu_inner_gb[1]);
    double abba_gpu_cpu6_sum   = 0.5 * (combos[15].gpu_gb[0] + combos[15].gpu_gb[1] + combos[15].cpu_gb[0] + combos[15].cpu_gb[1]);
    double abba_trio_t2_sum    = 0.5 * (combos[17].gpu_gb[0] + combos[17].gpu_gb[1] + combos[17].cpu_gb[0] + combos[17].cpu_gb[1]);
    double abba_trio_npu       = 0.5 * (combos[17].npu_inner_gb[0] + combos[17].npu_inner_gb[1]);

    printf("\n=== [G] TIER-2 COST ROLLUP: K=1 (144 exp/tok) & K=8 DFlash2 (750 exp/step) ===\n");
    printf("  Solo baseline W4_G64 (1.671 MB/exp) [and BW-equiv 1.18 MiB IQ3/W3]:\n");
    printf("    Path 1a (serial best copy + uDMA)      : %6.1f us/exp W4 -> K=1: %5.2f ms | K=8: %6.2f ms\n",
           best_copy_w4_us + udma_w4_us, (best_copy_w4_us + udma_w4_us)*0.144, (best_copy_w4_us + udma_w4_us)*0.750);
    printf("    Path 1b (serial copy+cvac + uDMA)      : %6.1f us/exp W4 -> K=1: %5.2f ms | K=8: %6.2f ms\n",
           best_copy_w4_cvac_us + udma_w4_us, (best_copy_w4_cvac_us + udma_w4_us)*0.144, (best_copy_w4_cvac_us + udma_w4_us)*0.750);
    printf("    Path 1c (overlapped stnp6 || uDMA)     : cpu=%.2f GB/s (%.1f us W4) | npu=%.2f GB/s (%.1f us W4)\n",
           abba_udma_stnp6_cpu, EXP_W4_BYTES/(abba_udma_stnp6_cpu*1e3),
           abba_udma_stnp6_npu, EXP_W4_BYTES/(abba_udma_stnp6_npu*1e3));
    printf("    Path 2a (2 MiB mmap+munmap + uDMA)     : %6.1f us/exp (unld %.1f / pres %.1f + %.1f uDMA)\n",
           mmap_2m_pres + udma_w4_us, mmap_2m_med, mmap_2m_pres, udma_w4_us);
    printf("    Path 2b (16 MiB mmap+munmap + uDMA)    : unld %.1f / pres %.1f us/slab | 512M: unld %.1f / pres %.1f us/slab\n",
           mmap_16m_med, mmap_16m_pres, mmap_512m_med, mmap_512m_pres);
    printf("    Path 3a (CPU 6T W4_G64 solo N=152)     : %6.1f us/exp (%.2f GB/s) -> K=1: %5.2f ms | K=8: %6.2f ms\n",
           best_cpu_w4_us_m1, best_cpu_w4_gb_m1, best_cpu_w4_us_m1*0.144, best_cpu_w4_us_m1*0.750);
    printf("    Path 3b (CPU 6T W4_G64 N=4/N=19 lyr)   : K=1: %.1f us/exp (%.2f ms) | K=8: %.1f us/exp (%.2f ms)\n",
           cpu_6t_n4_us, cpu_6t_n4_us*0.144, cpu_6t_n19_us, cpu_6t_n19_us*0.750);
    printf("    Path 3c (CPU 6T W4 || NPU uDMA)        : cpu=%.2f GB/s (%.1f us) | npu=%.2f GB/s (sum=%.2f)\n",
           abba_udma_cpu6_cpu, EXP_W4_BYTES/(abba_udma_cpu6_cpu*1e3),
           abba_udma_cpu6_npu, abba_udma_cpu6_cpu + abba_udma_cpu6_npu);
    printf("    Path 4a (GPU ZC W4_G64 solo N=152)     : %6.1f us/exp (%.2f GB/s) -> K=1: %5.2f ms | K=8: %6.2f ms\n",
           gpu_n152_us, gpu_n152_gb, gpu_n152_us*0.144, gpu_n152_us*0.750);
    printf("    Path 4b (GPU ZC W4_G64 N=1/4/19 sync)  : N=1: %.1f | N=4: %.1f (%.2f ms) | N=19: %.1f (%.2f ms) | noop=%.1f us\n",
           gpu_n1_us, gpu_n4_us, gpu_n4_us*0.144, gpu_n19_us, gpu_n19_us*0.750, gpu_noop_rtt_us);
    printf("    Path 4c (GPU ZC W4 || NPU uDMA)        : gpu=%.2f GB/s (%.1f us) | npu=%.2f GB/s (sum=%.2f)\n",
           abba_udma_gpu_gpu, EXP_W4_BYTES/(abba_udma_gpu_gpu*1e3),
           abba_udma_gpu_npu, abba_udma_gpu_gpu + abba_udma_gpu_npu);
    printf("    Path 3+4 (GPU+CPU6 Tier-2 solo)        : sum=%.2f GB/s => %.1f us/exp W4 | K=1: %.2f ms | K=8: %.2f ms\n",
           abba_gpu_cpu6_sum, EXP_W4_BYTES/(abba_gpu_cpu6_sum*1e3),
           (EXP_W4_BYTES/(abba_gpu_cpu6_sum*1e3))*0.144, (EXP_W4_BYTES/(abba_gpu_cpu6_sum*1e3))*0.750);
    printf("    TRIO (NPU uDMA || GPU W4 || CPU6 W4)   : npu=%.2f | tier2=%.2f | TOTAL=%.2f GB/s\n",
           abba_trio_npu, abba_trio_t2_sum, abba_trio_npu + abba_trio_t2_sum);
    printf("  1.18 MiB IQ3_XXS solo refs: uDMA=%.1f us | best copy=%.1f us | copy+cvac=%.1f us\n",
           udma_iq3_us, best_copy_iq3_us, best_copy_iq3_cvac_us);

    double t_end_c = read_batt_temp_c();
    printf("\n  Post-run: Battery temp = %.1f C (delta %+.1f C) | MemAvailable = %.2f GiB\n",
           t_end_c, t_end_c - t_start_c, read_meminfo_kb("MemAvailable") / 1048576.0);

    /* Cleanup */
    free(cpu_y_out); free(g_tmp); free(u_tmp); free(h_tmp); free(y_tmp); free(hq_tmp); free(hd_tmp);
    if (ocl.ok) {
        if (gpu_pool_mem) ocl.ReleaseMemObject(gpu_pool_mem);
        if (gpu_ids_mem)  ocl.ReleaseMemObject(gpu_ids_mem);
        if (gpu_x_mem)    ocl.ReleaseMemObject(gpu_x_mem);
        if (gpu_h_mem)    ocl.ReleaseMemObject(gpu_h_mem);
        if (gpu_y_mem)    ocl.ReleaseMemObject(gpu_y_mem);
        if (ocl.bw_out)   ocl.ReleaseMemObject(ocl.bw_out);
        ocl.ReleaseKernel(ocl.k_noop); ocl.ReleaseKernel(ocl.k_bw);
        ocl.ReleaseKernel(ocl.k_gu_m1); ocl.ReleaseKernel(ocl.k_dn_m1);
        ocl.ReleaseKernel(ocl.k_gu_mn); ocl.ReleaseKernel(ocl.k_dn_mn);
        ocl.ReleaseProgram(ocl.prog); ocl.ReleaseCommandQueue(ocl.q); ocl.ReleaseContext(ocl.ctx);
        dlclose(ocl.lib);
    }
    if (ids_host) rpcmem_free(ids_host);
    if (x_gpu_host) rpcmem_free(x_gpu_host);
    if (y_gpu_host) rpcmem_free(y_gpu_host);
    rpcmem_free(dsp_buf);
    rpcmem_free(t2_gpu_pool);
    rpcmem_free(t2_cpu_pool);
    rpcmem_free(t1_dst_buf);
    npu_probe_close(h_dsp);
    return 0;
}

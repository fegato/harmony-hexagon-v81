/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * fastrpc_bridge.c - Host <-> Hexagon v81 FastRPC zero-copy bridge + CPU-ref backend
 *
 * Implements verified SM8850 Android 16 Plan v2 architecture (#22-#25, #31, #37):
 *   - Links libcdsprpc.so directly (no -lpthread, no hard-linked rpcmem_init/deinit)
 *   - Enables DSPRPC_CONTROL_UNSIGNED_MODULE on CDSP_DOMAIN_ID
 *   - Opens q4_dsp_URI "&_dom=cdsp"
 *   - 3-Tier Memory Manager respecting SM8850 32-bit DSP VA limit (3.50 GiB exact):
 *       * Tier-1 (mapped via fastrpc_mmap FASTRPC_MAP_FD, <= Q4_SM8850_DSP_VA_LIMIT):
 *           Q4_RGN_IPC_RING (64 KiB uncached), Q4_RGN_METADATA, Q4_RGN_DENSE_TRUNK,
 *           Q4_RGN_LM_HEAD (+ W1_SIGN 1-bit shortlist & rnorm), Q4_RGN_MTP_DENSE,
 *           Q4_RGN_DFLASH2, Q4_RGN_GDN_STATE, Q4_RGN_KV_CACHE (FP16/INT8/K8V4),
 *           Q4_RGN_PLE_STAGING, Q4_RGN_IO_SCRATCH, Q4_RGN_EXP_SLOT_TABLE,
 *           Q4_RGN_TIER1_STAGING (96 MiB unpinnable ping-pong staging ring!),
 *           and Q4_RGN_EXPERT_CACHE (remaining hot DSP VA slabs, 75.36 GB/s uDMA!)
 *       * Tier-2 (4.5-5.5 GiB warm host rpcmem pool, unmapped on DSP): exclusive
 *           SLRU warm experts promoted via multi-thread Oryon memcpy (~55 GB/s!)
 *       * Tier-3 (UFS 4.1 O_DIRECT, 0 MB RAM): 40.96 GB BF16 Engram (8-16T QD16),
 *           970 MiB token_embd.weight, cold routed experts (3,551 MB/s QD8),
 *           plus POSIX_FADV_DONTNEED during streaming dense slab load!
 *   - Live SPSC q4_ipc_ring_t pump concurrently serving q4_miss_mailbox_t
 *     incremental 256-bit host_ready_bitmap while polling cpl_head + abort +
 *     <1s DSP watchdog_max_pcycles!
 *   - Pure-C11 FIPS 180-4 SHA-256 (for --nop-perturb-check & golden parity)
 *   - Full ScaleAuditStats + Q4_LAYOUT_HVX_TILE32 + per-expert qtype introspection
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <sys/auxv.h>
#endif
#if defined(__ANDROID__)
#include <malloc.h>
#endif

#if defined(__linux__) && defined(__has_include)
#  if __has_include(<linux/dma-buf.h>)
#    include <linux/dma-buf.h>
#    define Q4_HAVE_DMABUF_IOCTL 1
#  endif
#endif

#if !defined(Q4_CPU_REF) && defined(__ANDROID__)
#if defined(__has_include)
#  if __has_include("remote.h") && __has_include("rpcmem.h")
#    include "remote.h"
#    include "rpcmem.h"
#    define Q4_HAVE_FASTRPC_HDR 1
#  endif
#  if __has_include("q4_dsp.h")
#    include "q4_dsp.h"
#    define Q4_HAVE_DSP_STUB 1
#  elif __has_include("../dsp/build/q4_dsp.h")
#    include "../dsp/build/q4_dsp.h"
#    define Q4_HAVE_DSP_STUB 1
#  endif
#endif
#endif

#if defined(Q4_USE_DSP_HOST_REF)
#include "q4_dsp_internal.h"
/* Wave-13B (#703/#707): weak-bound C entry points implemented in dsp/q4_engine.c (arm31b).
 * Links cleanly with 0 errors against older libq4_host_ref.a (resolves NULL -> clean
 * Q4_ERR_BAD_OPCODE fallback) and auto-activates live two-pass once arm31b is linked. */
extern int q4_engine_two_pass_pass_a(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) __attribute__((weak));
extern int q4_engine_two_pass_pass_b(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) __attribute__((weak));
extern int q4_engine_two_pass_epilogue(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) __attribute__((weak));
/* Wave-13C (#733): weak-bound layer-major weight-stationary dense pre/post projections (OP=25,26). */
extern int q4_engine_two_pass_dense_pre(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) __attribute__((weak));
extern int q4_engine_two_pass_dense_post(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) __attribute__((weak));
/* Wave-15A-2 (#728/#731): weak-bound fused COMMIT_STATE + DFLASH2_CONTEXT + DFLASH2_DRAFT (OP=19).
 * Resolves NULL on older libq4_host_ref.a (automatic 3-op fallback) and auto-activates once arm32a links. */
extern int q4_engine_spec_commit_and_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) __attribute__((weak));
#endif

/* Safe margin under verified 3.50 GiB simultaneous 32-bit DSP VA limit */
#define Q4_TIER1_VA_BUDGET_MAX  (Q4_SM8850_DSP_VA_LIMIT - (64ULL * 1024ULL * 1024ULL))
#define Q4_TIER1_STAGING_BYTES  (96ULL * 1024ULL * 1024ULL)
#ifndef Q4_LIVE_MAX_BATCH_K
#define Q4_LIVE_MAX_BATCH_K     128u
#endif
#define Q4_MAX_SINGLE_SLAB_B    (512ULL * 1024ULL * 1024ULL)

/* ============================================================================
 * Pure-C11 FIPS 180-4 SHA-256 (zero external deps)
 * ============================================================================ */
static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i*4] << 24) | ((uint32_t)blk[i*4+1] << 16) |
               ((uint32_t)blk[i*4+2] << 8) | (uint32_t)blk[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19)  ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=st[0], b=st[1], c=st[2], d=st[3], e=st[4], f=st[5], g=st[6], h=st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

void q4_sha256_init(q4_sha256_ctx_t *ctx) {
    if (!ctx) return;
    ctx->st[0] = 0x6a09e667u; ctx->st[1] = 0xbb67ae85u;
    ctx->st[2] = 0x3c6ef372u; ctx->st[3] = 0xa54ff53au;
    ctx->st[4] = 0x510e527fu; ctx->st[5] = 0x9b05688cu;
    ctx->st[6] = 0x1f83d9abu; ctx->st[7] = 0x5be0cd19u;
    ctx->total_len = 0ULL;
    ctx->buf_len   = 0u;
}

void q4_sha256_update(q4_sha256_ctx_t *ctx, const void *data, size_t len) {
    if (!ctx || !data || len == 0u) return;
    const uint8_t *p = (const uint8_t *)data;
    ctx->total_len += (uint64_t)len;
    if (ctx->buf_len > 0u) {
        size_t take = 64u - (size_t)ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += (uint32_t)take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            sha256_compress(ctx->st, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (len >= 64u) {
        sha256_compress(ctx->st, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = (uint32_t)len;
    }
}

void q4_sha256_final(const q4_sha256_ctx_t *ctx, uint8_t out_digest[32]) {
    if (!ctx || !out_digest) return;
    uint32_t st[8];
    memcpy(st, ctx->st, sizeof(st));
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    if (ctx->buf_len > 0u) memcpy(tail, ctx->buf, ctx->buf_len);
    tail[ctx->buf_len] = 0x80u;
    size_t tlen = (ctx->buf_len < 56u) ? 64u : 128u;
    uint64_t bits = ctx->total_len * 8ULL;
    for (int i = 0; i < 8; i++) tail[tlen - 1u - (size_t)i] = (uint8_t)(bits >> (8 * i));
    sha256_compress(st, tail);
    if (tlen == 128u) sha256_compress(st, tail + 64);
    for (int i = 0; i < 8; i++) {
        out_digest[i*4+0] = (uint8_t)(st[i] >> 24);
        out_digest[i*4+1] = (uint8_t)(st[i] >> 16);
        out_digest[i*4+2] = (uint8_t)(st[i] >> 8);
        out_digest[i*4+3] = (uint8_t)(st[i]);
    }
}

void q4_sha256(const void *data, size_t len, uint8_t out_digest[32]) {
    q4_sha256_ctx_t ctx;
    q4_sha256_init(&ctx);
    q4_sha256_update(&ctx, data, len);
    q4_sha256_final(&ctx, out_digest);
}

void q4_sha256_hex(const void *data, size_t len, char out_hex[65]) {
    static const char kHex[] = "0123456789abcdef";
    uint8_t d[32];
    q4_sha256(data, len, d);
    for (int i = 0; i < 32; i++) {
        out_hex[i*2+0] = kHex[d[i] >> 4];
        out_hex[i*2+1] = kHex[d[i] & 0xFu];
    }
    out_hex[64] = '\0';
}

/* ---- Clock & enum helpers ---- */
uint64_t q4_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

double q4_now_s(void) { return (double)q4_now_ns() * 1e-9; }

const char *q4_qtype_name(uint16_t qt) {
    switch (qt) {
        case Q4_QT_F32:                return "F32";
        case Q4_QT_F16:                return "F16";
        case Q4_QT_BF16:               return "BF16";
        case Q4_QT_Q4_0:               return "Q4_0";
        case Q4_QT_Q8_0:               return "Q8_0";
        case Q4_QT_Q2_K:               return "Q2_K";
        case Q4_QT_Q3_K:               return "Q3_K";
        case Q4_QT_Q4_K:               return "Q4_K";
        case Q4_QT_Q5_K:               return "Q5_K";
        case Q4_QT_Q6_K:               return "Q6_K";
        case Q4_QT_Q8_K:               return "Q8_K";
        case Q4_QT_IQ1_S:              return "IQ1_S";
        case Q4_QT_IQ1_M:              return "IQ1_M";
        case Q4_QT_IQ2_XXS:            return "IQ2_XXS";
        case Q4_QT_IQ2_XS:             return "IQ2_XS";
        case Q4_QT_IQ2_S:              return "IQ2_S";
        case Q4_QT_IQ3_XXS:            return "IQ3_XXS";
        case Q4_QT_IQ3_S:              return "IQ3_S";
        case Q4_QT_IQ4_NL:             return "IQ4_NL";
        case Q4_QT_IQ4_XS:             return "IQ4_XS";
        case Q4_QT_HVX_Q8_G64:         return "HVX_Q8_G64";
        case Q4_QT_HVX_W6_G64:         return "HVX_W6_G64";
        case Q4_QT_HVX_W4_G64:         return "HVX_W4_G64";
        case Q4_QT_HVX_W3_G64:         return "HVX_W3_G64";
        case Q4_QT_HVX_W2_G64:         return "HVX_W2_G64";
        case Q4_QT_HVX_W4_G32:         return "HVX_W4_G32";
        case Q4_QT_HVX_W4_G128:        return "HVX_W4_G128";
        case Q4_QT_HVX_W2_TERNARY_G64: return "HVX_W2_TERNARY_G64";
        case Q4_QT_HVX_FP8_E4M3:       return "HVX_FP8_E4M3";
        case Q4_QT_HVX_W1_SIGN:        return "HVX_W1_SIGN";
        case Q4_QT_FNT4_512:           return "FNT4_512";
        case Q4_QT_FNT5_512:           return "FNT5_512";
        case Q4_QT_FNT6_512:           return "FNT6_512";
        case Q4_QT_FNT7_512:           return "FNT7_512";
        case Q4_QT_FNT8_512:           return "FNT8_512";
        case Q4_QT_HVX_FNTI8_4_512:    return "HVX_FNTI8_4_512";
        case Q4_QT_HVX_FNTI8_5_512:    return "HVX_FNTI8_5_512";
        case Q4_QT_HVX_FNTI8_6_512:    return "HVX_FNTI8_6_512";
        case Q4_QT_HVX_FNTI8_7_512:    return "HVX_FNTI8_7_512";
        case Q4_QT_HVX_FNTI8_8_512:    return "HVX_FNTI8_8_512";
        case Q4_QT_HVX_FITQ_T2:        return "HVX_FITQ_T2";
        case Q4_QT_HVX_FITQ_T2P5:      return "HVX_FITQ_T2P5";
        case Q4_QT_HVX_FITQ_T3:        return "HVX_FITQ_T3";
        case Q4_QT_HVX_FITQ_T4:        return "HVX_FITQ_T4";
        case Q4_QT_HVX_P12_BF16:       return "HVX_P12_BF16";
        case Q4_QT_ENGRAM_P4K_I8:       return "ENGRAM_P4K_I8";
        case Q4_QT_ENGRAM_P4K_Q4_LLOYD: return "ENGRAM_P4K_Q4_LLOYD";
        case Q4_QT_ENGRAM_P4K_Q4_SYM:   return "ENGRAM_P4K_Q4_SYM";
        default:                       return "UNKNOWN";
    }
}

const char *q4_layout_name(uint8_t layout) {
    switch (layout) {
        case Q4_LAYOUT_GGML_RAW:      return "GGML_RAW";
        case Q4_LAYOUT_HVX_PLANAR:    return "HVX_PLANAR";
        case Q4_LAYOUT_HMX_CROTON:    return "HMX_CROTON";
        case Q4_LAYOUT_ROW_MAJOR:     return "ROW_MAJOR";
        case Q4_LAYOUT_HVX_SWIZZLED:  return "HVX_SWIZZLED";
        case Q4_LAYOUT_HVX_TILE32:    return "HVX_TILE32";
        case Q4_LAYOUT_HVX_TRELLIS32: return "HVX_TRELLIS32";
        case Q4_LAYOUT_HVX_FITQ32:    return "HVX_FITQ32";
        case Q4_LAYOUT_HVX_P12:       return "HVX_P12";
        default:                      return "UNKNOWN";
    }
}

const char *q4_think_to_str(q4_think_effort_t e) {
    switch (e) {
        case Q4_THINK_OFF:   return "off";
        case Q4_THINK_LOW:   return "low";
        case Q4_THINK_XHIGH: return "xhigh";
        case Q4_THINK_HIGH:
        default:             return "high";
    }
}

bool q4_think_from_str(const char *s, q4_think_effort_t *out) {
    if (!s || !out) return false;
    if (strcasecmp(s, "off") == 0 || strcasecmp(s, "none") == 0 || strcmp(s, "0") == 0) {
        *out = Q4_THINK_OFF; return true;
    }
    if (strcasecmp(s, "low") == 0) { *out = Q4_THINK_LOW; return true; }
    if (strcasecmp(s, "high") == 0 || strcasecmp(s, "medium") == 0 || strcasecmp(s, "on") == 0) {
        *out = Q4_THINK_HIGH; return true;
    }
    if (strcasecmp(s, "xhigh") == 0 || strcasecmp(s, "max") == 0) {
        *out = Q4_THINK_XHIGH; return true;
    }
    return false;
}

const char *q4_spec_to_str(q4_spec_mode_t m) {
    switch (m) {
        case Q4_SPEC_OFF:     return "off";
        case Q4_SPEC_MTP:     return "mtp";
        case Q4_SPEC_DFLASH2: return "dflash2";
        case Q4_SPEC_NGRAM:   return "ngram";
        case Q4_SPEC_AUTO:
        default:              return "auto";
    }
}

bool q4_spec_from_str(const char *s, q4_spec_mode_t *out) {
    if (!s || !out) return false;
    if (strcasecmp(s, "off") == 0 || strcasecmp(s, "none") == 0 || strcmp(s, "0") == 0) {
        *out = Q4_SPEC_OFF; return true;
    }
    if (strcasecmp(s, "mtp") == 0) { *out = Q4_SPEC_MTP; return true; }
    if (strcasecmp(s, "dflash2") == 0 || strcasecmp(s, "dflash") == 0) {
        *out = Q4_SPEC_DFLASH2; return true;
    }
    if (strcasecmp(s, "ngram") == 0 || strcasecmp(s, "suffix") == 0) {
        *out = Q4_SPEC_NGRAM; return true;
    }
    if (strcasecmp(s, "auto") == 0) { *out = Q4_SPEC_AUTO; return true; }
    return false;
}

const char *q4_kv_fmt_to_str(uint32_t kv_fmt) {
    switch (kv_fmt) {
        case Q4_KV_FMT_FP16:     return "fp16";
        case Q4_KV_FMT_BF16:     return "bf16";
        case Q4_KV_FMT_K8V4_G64: return "k8v4";
        case Q4_KV_FMT_INT8_SYM:
        default:                 return "int8";
    }
}

bool q4_kv_fmt_from_str(const char *s, uint32_t *out_fmt) {
    if (!s || !out_fmt) return false;
    if (strcasecmp(s, "fp16") == 0 || strcasecmp(s, "f16") == 0) { *out_fmt = Q4_KV_FMT_FP16; return true; }
    if (strcasecmp(s, "int8") == 0 || strcasecmp(s, "q8") == 0)  { *out_fmt = Q4_KV_FMT_INT8_SYM; return true; }
    if (strcasecmp(s, "bf16") == 0)                              { *out_fmt = Q4_KV_FMT_BF16; return true; }
    if (strcasecmp(s, "k8v4") == 0)                              { *out_fmt = Q4_KV_FMT_K8V4_G64; return true; }
    return false;
}

/* ---- /proc & /sys telemetry ---- */
static double read_proc_kb(const char *path, const char *key) {
    FILE *f = fopen(path, "r");
    if (!f) return 0.0;
    char line[256];
    size_t klen = strlen(key);
    double val = 0.0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            const char *p = line + klen;
            while (*p && !isdigit((unsigned char)*p)) p++;
            val = strtod(p, NULL);
            break;
        }
    }
    fclose(f);
    return val;
}

static double read_thermal_c(void) {
    DIR *d = opendir("/sys/class/thermal");
    if (!d) return 0.0;
    double best = 0.0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, "thermal_zone", 12) != 0) continue;
        char tpath[300], vpath[300], tbuf[64] = {0}, vbuf[64] = {0};
        snprintf(tpath, sizeof(tpath), "/sys/class/thermal/%s/type", de->d_name);
        snprintf(vpath, sizeof(vpath), "/sys/class/thermal/%s/temp", de->d_name);
        FILE *ft = fopen(tpath, "r");
        if (!ft) continue;
        if (!fgets(tbuf, sizeof(tbuf), ft)) { fclose(ft); continue; }
        fclose(ft);
        bool prefer = (strstr(tbuf, "nsp") || strstr(tbuf, "cdsp") ||
                       strstr(tbuf, "cpu") || strstr(tbuf, "soc") ||
                       strstr(tbuf, "battery") || strstr(tbuf, "skin"));
        if (!prefer && best > 0.0) continue;
        FILE *fv = fopen(vpath, "r");
        if (!fv) continue;
        if (fgets(vbuf, sizeof(vbuf), fv)) {
            double raw = strtod(vbuf, NULL);
            double c = (raw > 1000.0) ? (raw / 1000.0) : raw;
            if (c > 10.0 && c < 130.0) {
                if (strstr(tbuf, "nsp") || strstr(tbuf, "cdsp")) {
                    fclose(fv); closedir(d); return c;
                }
                if (c > best) best = c;
            }
        }
        fclose(fv);
    }
    closedir(d);
    return best;
}

int q4_parse_meminfo_buf(const char *buf,
                         double *out_mem_total_mb,
                         double *out_mem_avail_mb,
                         double *out_swap_total_mb,
                         double *out_cached_mb) {
    if (out_mem_total_mb)  *out_mem_total_mb  = 0.0;
    if (out_mem_avail_mb)  *out_mem_avail_mb  = 0.0;
    if (out_swap_total_mb) *out_swap_total_mb = 0.0;
    if (out_cached_mb)     *out_cached_mb     = 0.0;
    if (!buf) return -1;

    int matched = 0;
    bool got_mt = false, got_ma = false, got_st = false, got_ca = false;
    const char *p = buf;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p) : strlen(p);
        double *dst = NULL;
        size_t klen = 0u;
        if (!got_mt && llen > 9u && strncmp(p, "MemTotal:", 9u) == 0) {
            dst = out_mem_total_mb; klen = 9u; got_mt = true; matched++;
        } else if (!got_ma && llen > 13u && strncmp(p, "MemAvailable:", 13u) == 0) {
            dst = out_mem_avail_mb; klen = 13u; got_ma = true; matched++;
        } else if (!got_st && llen > 10u && strncmp(p, "SwapTotal:", 10u) == 0) {
            dst = out_swap_total_mb; klen = 10u; got_st = true; matched++;
        } else if (!got_ca && llen > 7u && strncmp(p, "Cached:", 7u) == 0) {
            dst = out_cached_mb; klen = 7u; got_ca = true; matched++;
        }
        if (klen > 0u && dst) {
            const char *q = p + klen;
            const char *end = p + llen;
            while (q < end && !isdigit((unsigned char)*q)) q++;
            if (q < end) {
                *dst = strtod(q, NULL) / 1024.0;
            }
        }
        if (got_mt && got_ma && got_st && got_ca) break;
        if (!nl) break;
        p = nl + 1;
    }
    return matched;
}

void q4_read_sys_info(q4_sys_info_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->vm_rss_mb = read_proc_kb("/proc/self/status", "VmRSS:") / 1024.0;
    FILE *mf = fopen("/proc/meminfo", "r");
    if (mf) {
        char mbuf[8192];
        size_t nr = fread(mbuf, 1u, sizeof(mbuf) - 1u, mf);
        fclose(mf);
        mbuf[nr] = '\0';
        (void)q4_parse_meminfo_buf(mbuf,
                                   &out->mem_total_mb,
                                   &out->mem_avail_mb,
                                   &out->swap_total_mb,
                                   &out->page_cache_mb);
    }
    out->thermal_c = read_thermal_c();
}

bool q4_arm64_has_i8mm(void) {
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#  if defined(__ARM_FEATURE_MATMUL_INT8)
    return true;
#  elif defined(__linux__) || defined(__ANDROID__)
    static _Atomic int s_has_i8mm = -1;
    int v = atomic_load_explicit(&s_has_i8mm, memory_order_relaxed);
    if (v < 0) {
        unsigned long hw2 = getauxval(26 /* AT_HWCAP2 */);
        v = ((hw2 & (1UL << 13 /* HWCAP2_I8MM */)) != 0UL) ? 1 : 0;
        atomic_store_explicit(&s_has_i8mm, v, memory_order_relaxed);
    }
    return v != 0;
#  else
    return false;
#  endif
#else
    return false;
#endif
}

#if !defined(Q4_ANDROID_APK_DLOPEN)
bool q4_fastrpc_dl_available(void) {
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    return true;
#else
    return false;
#endif
}
#endif

size_t q4_page_align_bytes(void) {
    static _Atomic size_t s_align = 0u;
    size_t a = atomic_load_explicit(&s_align, memory_order_relaxed);
    if (a == 0u) {
        long ps = sysconf(_SC_PAGESIZE);
        a = (ps > 4096L && (ps & (ps - 1L)) == 0L) ? (size_t)ps : 4096u;
        atomic_store_explicit(&s_align, a, memory_order_relaxed);
    }
    return a;
}

const char *q4_loop_mode_to_str(q4_loop_mode_t m) {
    switch (m) {
        case Q4_LOOP_AUTO: return "auto";
        case Q4_LOOP_T2:   return "t2";
        case Q4_LOOP_T3:   return "t3";
        case Q4_LOOP_OFF:
        default:           return "off";
    }
}

bool q4_loop_mode_from_str(const char *s, q4_loop_mode_t *out) {
    if (!s || !out) return false;
    if (strcasecmp(s, "off") == 0 || strcasecmp(s, "none") == 0 || strcmp(s, "0") == 0) {
        *out = Q4_LOOP_OFF; return true;
    }
    if (strcasecmp(s, "auto") == 0) { *out = Q4_LOOP_AUTO; return true; }
    if (strcasecmp(s, "t2") == 0 || strcmp(s, "2") == 0) { *out = Q4_LOOP_T2; return true; }
    if (strcasecmp(s, "t3") == 0 || strcmp(s, "3") == 0) { *out = Q4_LOOP_T3; return true; }
    return false;
}

int q4_host_p12_validate_blob(const uint8_t *blob, size_t blob_bytes,
                              uint32_t expected_rows, uint32_t expected_cols) {
    if (!blob || blob_bytes < 512u) return Q4_ERR_BAD_MAGIC;
    q4_p12_mat_hdr_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != Q4_P12_MAT_MAGIC || hdr.version != Q4_P12_VERSION) return Q4_ERR_BAD_MAGIC;
    if ((hdr.flags & Q4_P12_FLAG_ZERO_SM_ON_15) == 0u ||
        (hdr.flags & Q4_P12_FLAG_GUARD_TAIL_128B) == 0u) return Q4_ERR_INVALID_ARG;
    if (hdr.exp_lut[15] != 0u || hdr.lut_hi_16[15] != 0u || hdr.lut_lo_16[15] != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    for (uint32_t c = 0u; c < 15u; c++) {
        if (hdr.lut_hi_16[c] != (uint8_t)(hdr.exp_lut[c] >> 1) ||
            hdr.lut_lo_16[c] != (uint8_t)((hdr.exp_lut[c] & 1u) << 7)) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (hdr.n_rows == 0u || hdr.k_cols == 0u || (hdr.k_cols & 127u) != 0u) return Q4_ERR_INVALID_ARG;
    if ((hdr.flags & Q4_P12_FLAG_EX_SPLIT256) != 0u && (hdr.k_cols & 255u) != 0u) return Q4_ERR_INVALID_ARG;
    if (expected_rows > 0u && hdr.n_rows != expected_rows) return Q4_ERR_INVALID_ARG;
    if (expected_cols > 0u && hdr.k_cols != expected_cols) return Q4_ERR_INVALID_ARG;
    if (hdr.total_bytes < 512u || (size_t)hdr.total_bytes > blob_bytes) return Q4_ERR_INVALID_ARG;

    const uint64_t payload_lim = (uint64_t)hdr.total_bytes - 128ULL;
    const uint64_t sm_bytes = (uint64_t)hdr.n_rows * (uint64_t)hdr.k_cols;
    const uint64_t ex_bytes = (uint64_t)hdr.n_rows * ((uint64_t)hdr.k_cols >> 1);
    const uint64_t rp_bytes = ((uint64_t)hdr.n_rows + 1ULL) * 4ULL;
    const uint64_t ec_bytes = (uint64_t)hdr.nnz_esc * 4ULL;
    const uint64_t ev_bytes = (uint64_t)hdr.nnz_esc * 4ULL;
    const uint32_t offs[5]  = { hdr.sm_off, hdr.ex_off, hdr.rowptr_off, hdr.ecol_off, hdr.ev_off };
    const uint64_t szs[5]   = { sm_bytes, ex_bytes, rp_bytes, ec_bytes, ev_bytes };
    for (int i = 0; i < 5; i++) {
        if (szs[i] == 0ULL && offs[i] == 0u) continue;
        if ((offs[i] & 127u) != 0u || offs[i] < 384u) return Q4_ERR_INVALID_ARG;
        if ((uint64_t)offs[i] > payload_lim || szs[i] > payload_lim - (uint64_t)offs[i]) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    const uint32_t *rp = (const uint32_t *)(blob + hdr.rowptr_off);
    if (rp[0] != 0u || rp[hdr.n_rows] != hdr.nnz_esc) return Q4_ERR_INVALID_ARG;
    for (uint32_t r = 0u; r < hdr.n_rows; r++) {
        if (rp[r] > rp[r + 1u]) return Q4_ERR_INVALID_ARG;
    }
    const uint8_t *tail = blob + payload_lim;
    for (size_t i = 0u; i < 128u; i++) {
        if (tail[i] != 0u) return Q4_ERR_INVALID_ARG;
    }
    return Q4_OK;
}

static inline uint32_t q4_host_fitq_tile_words(uint16_t code_id) {
    switch (code_id) {
        case 0u: return 16u; /* FITQ_CODE_T2   */
        case 1u: return 20u; /* FITQ_CODE_T2P5 */
        case 2u: return 24u; /* FITQ_CODE_T3   */
        case 3u: return 32u; /* FITQ_CODE_T4   */
        default: return 0u;
    }
}

static inline bool q4_host_fitq_srow_all_finite(const uint16_t *srow, uint32_t n_rows) {
    for (uint32_t r = 0u; r < n_rows; r++) {
        if ((srow[r] & 0x7C00u) == 0x7C00u) return false; /* FP16 NaN or Inf */
    }
    return true;
}

int q4_host_fitq_validate_hdr(const q4_fitq_mat_hdr_t *hdr,
                              size_t blob_bytes,
                              uint16_t expected_qtype,
                              uint32_t expected_rows,
                              uint32_t expected_cols) {
    if (!hdr || blob_bytes < sizeof(q4_fitq_mat_hdr_t)) return Q4_ERR_BAD_MAGIC;
    if (hdr->magic != Q4_FITQ_MAT_MAGIC) return Q4_ERR_BAD_MAGIC;
    const uint32_t nw = q4_host_fitq_tile_words(hdr->code_id);
    if (nw == 0u) return Q4_ERR_UNSUPPORTED_QT;
    if (expected_qtype != 0u) {
        if (expected_qtype < Q4_QT_HVX_FITQ_T2 || expected_qtype > Q4_QT_HVX_FITQ_T4 ||
            (uint16_t)(Q4_QT_HVX_FITQ_T2 + hdr->code_id) != expected_qtype) {
            return Q4_ERR_UNSUPPORTED_QT;
        }
    }
    if (hdr->n_rows == 0u || (hdr->n_rows & 511u) != 0u ||
        hdr->n_cols == 0u || (hdr->n_cols & 15u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (expected_rows > 0u && hdr->n_rows != expected_rows) return Q4_ERR_INVALID_ARG;
    if (expected_cols > 0u && hdr->n_cols != expected_cols) return Q4_ERR_INVALID_ARG;
    if (!isfinite(hdr->unit_f32) || hdr->unit_f32 <= 0.0f) return Q4_ERR_INVALID_ARG;
    if (hdr->rot_in > 1u) {
        if ((hdr->rot_in & (hdr->rot_in - 1u)) != 0u ||
            hdr->rot_in > hdr->n_cols || (hdr->n_cols % hdr->rot_in) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (hdr->rot_out > 1u) {
        if ((hdr->rot_out & (hdr->rot_out - 1u)) != 0u ||
            hdr->rot_out > hdr->n_rows || (hdr->n_rows % hdr->rot_out) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    const uint64_t r_bands    = (uint64_t)(hdr->n_rows >> 9);
    const uint64_t n_kt       = (uint64_t)(hdr->n_cols >> 4);
    const uint64_t tile_bytes = r_bands * n_kt * (uint64_t)nw * 128ULL;
    const uint64_t srow_bytes = (uint64_t)hdr->n_rows * 2ULL;
    const uint64_t cap        = (uint64_t)blob_bytes;
    if (hdr->tiles_off < 128u || (hdr->tiles_off & 127u) != 0u ||
        (uint64_t)hdr->tiles_off > cap || tile_bytes > cap - (uint64_t)hdr->tiles_off) {
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->srow_off < 128u || (hdr->srow_off & 127u) != 0u ||
        (uint64_t)hdr->srow_off > cap || srow_bytes > cap - (uint64_t)hdr->srow_off) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((hdr->flags & Q4_FITQ_FLAG_IN_SIGNS) != 0u) {
        const uint64_t in_bytes = (uint64_t)(hdr->n_cols >> 3); /* e.g. 512 B for K=4096 */
        if (hdr->insign_off < 128u || (hdr->insign_off & 127u) != 0u ||
            (uint64_t)hdr->insign_off > cap || in_bytes > cap - (uint64_t)hdr->insign_off) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if ((hdr->flags & Q4_FITQ_FLAG_OUT_SIGNS) != 0u) {
        const uint64_t out_bytes = (uint64_t)(hdr->n_rows >> 3); /* e.g. 1024 B for N=8192 */
        if (hdr->outsign_off < 128u || (hdr->outsign_off & 127u) != 0u ||
            (uint64_t)hdr->outsign_off > cap || out_bytes > cap - (uint64_t)hdr->outsign_off) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    return Q4_OK;
}

int q4_host_fitq_validate_blob(const uint8_t *blob, size_t blob_bytes,
                               uint16_t expected_qtype,
                               uint32_t expected_rows,
                               uint32_t expected_cols) {
    if (!blob || blob_bytes < sizeof(q4_fitq_mat_hdr_t)) return Q4_ERR_BAD_MAGIC;
    q4_fitq_mat_hdr_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    int rc = q4_host_fitq_validate_hdr(&hdr, blob_bytes, expected_qtype,
                                       expected_rows, expected_cols);
    if (rc != Q4_OK) return rc;
    const uint16_t *srow = (const uint16_t *)(blob + hdr.srow_off);
    if (!q4_host_fitq_srow_all_finite(srow, hdr.n_rows)) return Q4_ERR_INVALID_ARG;
    return Q4_OK;
}

int q4_loop_validate_header(const q4_loop_header_t *hdr, uint64_t file_bytes) {
    if (!hdr) return Q4_ERR_INVALID_ARG;
    if (hdr->magic != Q4_MAGIC_LOOP || hdr->version != Q4_LOOP_VERSION) return Q4_ERR_BAD_MAGIC;
    /* Fail-closed zero-LoRA guard (WAVE6_P12_AND_LOOPED_SPEC.md §2.1 & Invariant 4) */
    if (hdr->lora_b_param_count != 0u) return Q4_ERR_INVALID_ARG;
    if (hdr->core_start != 12u || hdr->core_end != 28u) return Q4_ERR_INVALID_ARG;
    if (hdr->hc_count != Q4_HC_STREAMS || hdr->hidden_size != Q4_HIDDEN_SIZE) return Q4_ERR_INVALID_ARG;
    if (hdr->rank == 0u || hdr->rank > Q4_LOOP_MAX_RANK) return Q4_ERR_INVALID_ARG;
    if (hdr->num_passes < 2u || hdr->num_passes > Q4_LOOP_MAX_PASSES) return Q4_ERR_INVALID_ARG;
    if (hdr->n_mixers > Q4_LOOP_MAX_MIXERS) return Q4_ERR_INVALID_ARG;
    for (uint32_t mi = 0u; mi < hdr->n_mixers; mi++) {
        if (hdr->mixer_layers[mi] < (int32_t)hdr->core_start ||
            hdr->mixer_layers[mi] >= (int32_t)hdr->core_end) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (!isfinite(hdr->tau_p1) || !isfinite(hdr->tau_p2) || !isfinite(hdr->loop_cd_omega)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->mat_qtype != 0u && hdr->mat_qtype != Q4_QT_BF16 && hdr->mat_qtype != Q4_QT_HVX_P12_BF16) {
        return Q4_ERR_UNSUPPORTED_QT;
    }
    const uint64_t cd = (uint64_t)hdr->hc_count * (uint64_t)hdr->hidden_size;
    const uint64_t P  = (uint64_t)hdr->num_passes - 1ULL;
    const uint64_t M  = (uint64_t)hdr->n_mixers;
    const uint64_t R  = (uint64_t)hdr->rank;
    const uint64_t vec_count = 2ULL + 2ULL * P + M * (1ULL + 2ULL * P);
    const uint64_t vec_bytes = vec_count * cd * 4ULL;
    uint64_t min_bytes = Q4_LOOP_HDR_BYTES + vec_bytes;
    if (hdr->mat_qtype == 0u || hdr->mat_qtype == Q4_QT_BF16) {
        const uint64_t mat_bytes = (3ULL + 2ULL * M) * R * cd * 2ULL;
        min_bytes += mat_bytes;
    } else {
        /* 2 workspace + 2*M mixer P12B matrices (each >= 512 B) */
        min_bytes += (2ULL + 2ULL * M) * 512ULL;
    }
    if (file_bytes < min_bytes) return Q4_ERR_INVALID_ARG;
    return Q4_OK;
}

void q4_loop_compute_slab_layout(uint64_t q4lp_file_bytes, q4_loop_slab_layout_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->bind_off         = 0ULL;
    out->q4lp_off         = 4096ULL;
    /* Guarantee >= 128 B mapped zeroed guard tail past q4lp_file_bytes (HexPiston TLB invariant) */
    out->q4lp_alloc_bytes = q4_align_up_u64(q4lp_file_bytes + 128ULL, 4096ULL);
    out->snap_s_off       = out->q4lp_off + out->q4lp_alloc_bytes;
    out->snap_conv_off    = out->snap_s_off + Q4_LOOP_CORE_GDN_SNAP_S_BYTES;
    out->total_bytes      = q4_align_up_u64(out->snap_conv_off + Q4_LOOP_CORE_GDN_SNAP_CONV_BYTES, 4096ULL);
}

bool q4_probe_dsp_device_paths(const char *const *paths, size_t n_paths) {
    if (!paths || n_paths == 0u) return false;
    for (size_t i = 0u; i < n_paths; i++) {
        /* Android 16 /dev/fastrpc-cdsp is crw-rw-r-- (0664 system:system); libcdsprpc.so
         * opens it O_RDONLY + ioctl, so R_OK is the exact valid accessibility check. */
        if (paths[i] && paths[i][0] && access(paths[i], R_OK) == 0) {
            return true;
        }
    }
    return false;
}

int q4_probe_device_json(const char *dsp_lib_dir, char *out, size_t cap) {
    if (!out || cap < 64u) return -1;
    q4_sys_info_t si;
    q4_read_sys_info(&si);
    const bool has_cdsprpc = q4_fastrpc_dl_available();
    const bool has_i8mm    = q4_arm64_has_i8mm();
    const size_t page_sz   = q4_page_align_bytes();
    static const char *const kDspDevs[4] = {
        "/dev/fastrpc-cdsp",
        "/dev/adsprpc-smd",
        "/dev/fastrpc-cdsp-secure",
        "/dev/fastrpc-nsp1000"
    };
    const bool dsp_dev     = q4_probe_dsp_device_paths(kDspDevs, 4u);
    bool skel_found = false;
    if (dsp_lib_dir && dsp_lib_dir[0]) {
        char skel_path[512];
        int pn = snprintf(skel_path, sizeof(skel_path), "%s/libq4_dsp_skel.so", dsp_lib_dir);
        if (pn > 0 && (size_t)pn < sizeof(skel_path) && access(skel_path, R_OK) == 0) {
            skel_found = true;
        } else {
            pn = snprintf(skel_path, sizeof(skel_path), "%s/libq4_dsp_skel_v79.so", dsp_lib_dir);
            if (pn > 0 && (size_t)pn < sizeof(skel_path) && access(skel_path, R_OK) == 0) {
                skel_found = true;
            }
        }
    }
    int n = snprintf(out, cap,
                     "{\"has_cdsprpc\":%s,\"has_i8mm\":%s,"
                     "\"mem_total_mb\":%.1f,\"mem_avail_mb\":%.1f,\"swap_total_mb\":%.1f,"
                     "\"page_size\":%zu,"
                     "\"dsp_device_present\":%s,\"dsp_skel_found\":%s}",
                     has_cdsprpc ? "true" : "false",
                     has_i8mm ? "true" : "false",
                     si.mem_total_mb,
                     si.mem_avail_mb,
                     si.swap_total_mb,
                     page_sz,
                     dsp_dev ? "true" : "false",
                     skel_found ? "true" : "false");
    if (n < 0 || (size_t)n >= cap) return -1;
    return n;
}

static inline void q4_arm64_dsb_osh(void) {
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
    __asm__ volatile("dsb osh" ::: "memory");
#endif
}

const char *q4_fastrpc_err_reason(int rc) {
    if (rc == 0) return "OK";
    if (rc == -EACCES || rc == -EPERM) {
        return "EACCES: Permission denied accessing CDSP FastRPC device node (SELinux/OEM policy)";
    }
    if (rc == -ENOENT) {
        return "ENOENT: CDSP FastRPC device node or library not found on this device";
    }
    if (rc == -ENODEV) {
        return "ENODEV: Hexagon CDSP device unavailable on this SoC";
    }
    if (rc == -ENOMEM) {
        return "ENOMEM: Insufficient memory for FastRPC probe allocation";
    }
    if (rc == -ETIMEDOUT) {
        return "ETIMEDOUT: Hexagon CDSP probe timed out";
    }
    uint32_t u = (uint32_t)rc;
    switch (u) {
        case 0x80000414u:
            return "AEE_EUNSUPPORTED: FastRPC operation unsupported on this SoC/firmware";
        case 0x80000415u:
            return "AEE_EPRIVLEVEL: Unsigned PD / CDSP privilege denied by OEM SELinux or firmware";
        case 0x80000481u:
            return "AEE_EUNSIGNEDMOD: Unsigned CDSP module loading blocked by OEM firmware";
        case 0x80000600u:
            return "AEE_ERPC: FastRPC transport failure (CDSP session rejected or crashed)";
        case 0x8000040Du:
            return "AEE_EBADSTATE: FastRPC CDSP session reset or bad state (watchdog/PD crash)";
        case 0x80000406u:
            return "AEE_ENOSUCHMOD: libq4_dsp_skel.so not found or incompatible ELF arch for CDSP";
        case 0x80000402u:
            return "AEE_ENOMEMORY: CDSP FastRPC session out of memory";
        case 0x8000040Cu:
            return "AEE_EBADPARM: Invalid FastRPC parameter";
        case 0x80000413u:
            return "AEE_ENOTALLOWED: FastRPC operation not allowed by OEM policy";
        default:
            return "FastRPC error (see rc_hex for Qualcomm AEEStdErr / errno code)";
    }
}

static bool q4_json_append_raw(char *out, size_t cap, size_t *pos, const char *s) {
    if (!out || !pos || !s) return false;
    size_t slen = strlen(s);
    if (*pos + slen >= cap) return false;
    memcpy(out + *pos, s, slen);
    *pos += slen;
    out[*pos] = '\0';
    return true;
}

static bool q4_json_append_escaped_str(char *out, size_t cap, size_t *pos, const char *s) {
    if (!q4_json_append_raw(out, cap, pos, "\"")) return false;
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            char esc[8];
            const char *rep = NULL;
            switch (*p) {
                case '"':  rep = "\\\""; break;
                case '\\': rep = "\\\\"; break;
                case '\b': rep = "\\b";  break;
                case '\f': rep = "\\f";  break;
                case '\n': rep = "\\n";  break;
                case '\r': rep = "\\r";  break;
                case '\t': rep = "\\t";  break;
                default:
                    if (*p < 0x20u) {
                        snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
                        rep = esc;
                    } else {
                        esc[0] = (char)*p;
                        esc[1] = '\0';
                        rep = esc;
                    }
                    break;
            }
            if (!q4_json_append_raw(out, cap, pos, rep)) return false;
        }
    }
    return q4_json_append_raw(out, cap, pos, "\"");
}

int q4_format_npu_probe_json(const q4_npu_probe_result_t *r, char *out, size_t cap) {
    if (!r || !out || cap < 128u) return -1;
    size_t pos = 0u;
    out[0] = '\0';
    char tmp[384];

    int n0 = snprintf(tmp, sizeof(tmp), "{\"ok\":%s,\"stage\":", r->ok ? "true" : "false");
    if (n0 < 0 || (size_t)n0 >= sizeof(tmp) || !q4_json_append_raw(out, cap, &pos, tmp)) return -1;
    if (!q4_json_append_escaped_str(out, cap, &pos, r->stage[0] ? r->stage : "unknown")) return -1;

    int n1 = snprintf(tmp, sizeof(tmp), ",\"rc\":%d,\"rc_hex\":\"0x%08x\",\"reason\":",
                      r->rc, (unsigned)(uint32_t)r->rc);
    if (n1 < 0 || (size_t)n1 >= sizeof(tmp) || !q4_json_append_raw(out, cap, &pos, tmp)) return -1;
    if (!q4_json_append_escaped_str(out, cap, &pos, r->reason[0] ? r->reason : q4_fastrpc_err_reason(r->rc))) {
        return -1;
    }

    int n2 = snprintf(tmp, sizeof(tmp),
                      ",\"has_cdsprpc\":%s,\"dsp_device_present\":%s,\"dsp_skel_found\":%s,"
                      "\"unsigned_pd_ok\":%s,\"ping_ok\":%s,\"vtcm_mb\":%.2f,\"dma40_ok\":%s,"
                      "\"mem_total_mb\":%.1f,\"mem_avail_mb\":%.1f,\"swap_total_mb\":%.1f",
                      r->has_cdsprpc ? "true" : "false",
                      r->dsp_device_present ? "true" : "false",
                      r->dsp_skel_found ? "true" : "false",
                      r->unsigned_pd_ok ? "true" : "false",
                      r->ping_ok ? "true" : "false",
                      r->vtcm_mb,
                      r->dma40_ok ? "true" : "false",
                      r->mem_total_mb,
                      r->mem_avail_mb,
                      r->swap_total_mb);
    if (n2 < 0 || (size_t)n2 >= sizeof(tmp) || !q4_json_append_raw(out, cap, &pos, tmp)) return -1;
    if (r->arch_ver != 0u) {
        int n3 = snprintf(tmp, sizeof(tmp), ",\"arch_ver\":\"0x%04x\"", r->arch_ver);
        if (n3 < 0 || (size_t)n3 >= sizeof(tmp) || !q4_json_append_raw(out, cap, &pos, tmp)) return -1;
    }
    if (!q4_json_append_raw(out, cap, &pos, "}")) return -1;
    return (int)pos;
}

int q4_probe_npu_fastrpc(const char *dsp_lib_dir, char *out, size_t cap) {
    if (!out || cap < 128u) return -1;

    q4_npu_probe_result_t r;
    memset(&r, 0, sizeof(r));

    /* Step 1: Parse physical RAM + SwapTotal from /proc/meminfo (ignores OEM virtual RAM) */
    q4_sys_info_t si;
    q4_read_sys_info(&si);
    r.mem_total_mb  = si.mem_total_mb;
    r.mem_avail_mb  = si.mem_avail_mb;
    r.swap_total_mb = si.swap_total_mb;

    /* Step 2: Check runtime dlopen("libcdsprpc.so") availability */
    r.has_cdsprpc = q4_fastrpc_dl_available();

    /* Step 3: Probe CDSP FastRPC device nodes (recording EACCES vs ENOENT accurately) */
    static const char *const kDspDevs[4] = {
        "/dev/fastrpc-cdsp",
        "/dev/adsprpc-smd",
        "/dev/fastrpc-cdsp-secure",
        "/dev/fastrpc-nsp1000"
    };
    bool saw_eacces = false;
    int last_dev_errno = ENOENT;
    for (size_t i = 0u; i < 4u; i++) {
        if (access(kDspDevs[i], R_OK) == 0) {
            r.dsp_device_present = true;
            break;
        }
        int e = errno;
        if (e == EACCES || e == EPERM) saw_eacces = true;
        if (e != 0) last_dev_errno = e;
    }

    /* Step 4: Configure ADSP_LIBRARY_PATH/CDSP_LIBRARY_PATH (never LD_LIBRARY_PATH!) & check skel */
    if (dsp_lib_dir && dsp_lib_dir[0]) {
        const char *sys_paths = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp";
        char envbuf[1024];
        snprintf(envbuf, sizeof(envbuf), "%s;%s", dsp_lib_dir, sys_paths);
        (void)setenv("ADSP_LIBRARY_PATH", envbuf, 1);
        (void)setenv("CDSP_LIBRARY_PATH", envbuf, 1);

        char skel_path[512];
        int pn = snprintf(skel_path, sizeof(skel_path), "%s/libq4_dsp_skel.so", dsp_lib_dir);
        if (pn > 0 && (size_t)pn < sizeof(skel_path) && access(skel_path, R_OK) == 0) {
            r.dsp_skel_found = true;
        } else {
            pn = snprintf(skel_path, sizeof(skel_path), "%s/libq4_dsp_skel_v79.so", dsp_lib_dir);
            if (pn > 0 && (size_t)pn < sizeof(skel_path) && access(skel_path, R_OK) == 0) {
                r.dsp_skel_found = true;
            }
        }
    } else if (access("/vendor/dsp/cdsp/libq4_dsp_skel.so", R_OK) == 0 ||
               access("/vendor/dsp/cdsp/libq4_dsp_skel_v79.so", R_OK) == 0) {
        r.dsp_skel_found = true;
    }

    /* Fail closed on first failed prerequisite (in exact steps 2 -> 3 -> 4 order) */
    if (!r.has_cdsprpc) {
        snprintf(r.stage, sizeof(r.stage), "dlopen");
        r.rc = -ENOENT;
        snprintf(r.reason, sizeof(r.reason),
                 "libcdsprpc.so unavailable via dlopen (non-Snapdragon SoC or blocked vendor lib)");
        return q4_format_npu_probe_json(&r, out, cap);
    }
    if (!r.dsp_device_present) {
        snprintf(r.stage, sizeof(r.stage), "dsp_device");
        r.rc = saw_eacces ? -EACCES : -(last_dev_errno ? last_dev_errno : ENOENT);
        snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(r.rc));
        return q4_format_npu_probe_json(&r, out, cap);
    }
    if (!r.dsp_skel_found) {
        snprintf(r.stage, sizeof(r.stage), "dsp_skel");
        r.rc = (int)0x80000406u; /* AEE_ENOSUCHMOD */
        snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(r.rc));
        return q4_format_npu_probe_json(&r, out, cap);
    }

    /* Step 5: Live CDSP Unsigned PD open -> caps -> 64 KiB ring -> Q4_OP_PING -> 64 KiB dma40 -> zero-leak close */
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    {
        remote_handle64 h = (remote_handle64)-1;
        bool dsp_open = false;
        void *rp = NULL;
        int ring_fd = -1;
        bool ring_dsp_mapped = false;
        bool ring_va_mapped = false;
        bool sess_inited = false;
        void *d40_p = NULL;
        int d40_fd = -1;
        bool d40_dsp_mapped = false;
        bool d40_va_mapped = false;

        /* Wave-9 Pillar 2 (#549 P0-1): Probe real CDSP ARCH_VER before opening skel! */
        uint32_t probe_arch = 0u, probe_hvx = 0u;
        {
            fastrpc_capability cap;
            memset(&cap, 0, sizeof(cap));
            cap.domain = CDSP_DOMAIN_ID;
            cap.attribute_ID = ARCH_VER;
            if (remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0 && cap.capability != 0u) {
                probe_arch = cap.capability;
            }
            memset(&cap, 0, sizeof(cap));
            cap.domain = CDSP_DOMAIN_ID;
            cap.attribute_ID = HVX_SUPPORT_128B;
            if (remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0 && cap.capability != 0u) {
                probe_hvx = cap.capability;
            }
        }
        /* #1316: Fail closed on pre-v79 CDSP (e.g. v73 SM8550, v75 SM8650/SM8735) before skel open! */
        if (probe_arch != 0u && !q4_arch_is_supported_npu(probe_arch)) {
            r.arch_ver = q4_arch_canonical_ver(probe_arch, false);
            snprintf(r.stage, sizeof(r.stage), "arch_unsupported");
            r.rc = (int)0x80000414u; /* AEE_EUNSUPPORTED */
            snprintf(r.reason, sizeof(r.reason),
                     "Unsupported Hexagon CDSP arch 0x%04x (requires Hexagon v79 or v81+); falling back to ARM64 CPU",
                     r.arch_ver);
            goto probe_cleanup;
        }
        bool probe_is_v79 = q4_arch_is_v79(probe_arch, probe_hvx);
        r.arch_ver = q4_arch_canonical_ver(probe_arch, probe_is_v79);

        struct remote_rpc_control_unsigned_module um;
        memset(&um, 0, sizeof(um));
        um.domain = CDSP_DOMAIN_ID;
        um.enable = 1;
        int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
        if (rc != 0) {
            snprintf(r.stage, sizeof(r.stage), "unsigned_pd");
            r.rc = rc;
            snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(rc));
            goto probe_cleanup;
        }

        const char *probe_uri = q4_dsp_URI "&_dom=cdsp";
        bool tried_v79_uri = false;
        if (probe_is_v79 && dsp_lib_dir && dsp_lib_dir[0]) {
            char v79_p[512];
            int vn = snprintf(v79_p, sizeof(v79_p), "%s/libq4_dsp_skel_v79.so", dsp_lib_dir);
            if (vn > 0 && (size_t)vn < sizeof(v79_p) && access(v79_p, R_OK) == 0) {
                probe_uri = "file:///libq4_dsp_skel_v79.so?q4_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
                tried_v79_uri = true;
            }
        }
        rc = q4_dsp_open(probe_uri, &h);
        if (rc != 0 && tried_v79_uri) {
            rc = q4_dsp_open(q4_dsp_URI "&_dom=cdsp", &h);
        }
        if (rc != 0) {
            snprintf(r.stage, sizeof(r.stage), "dsp_open");
            r.rc = rc;
            snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(rc));
            goto probe_cleanup;
        }
        dsp_open = true;
        r.unsigned_pd_ok = true;

        uint32_t abi = 0u, hwt = 0u, hvx = 0u, hmx = 0u, vtcm = 0u, clk = 0u;
        int32_t pwr_rc = -1, hmx_rc = -1;
        if (q4_dsp_get_caps(h, &abi, &hwt, &hvx, &hmx, &vtcm, &clk, &pwr_rc, &hmx_rc) == 0) {
            r.vtcm_mb = (double)vtcm / (1024.0 * 1024.0);
            if (!probe_is_v79 && q4_arch_is_v79(probe_arch, hvx ? hvx : probe_hvx)) {
                probe_is_v79 = true;
            }
        }

        rp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 65536u);
        if (!rp) {
            snprintf(r.stage, sizeof(r.stage), "ring_alloc");
            r.rc = -ENOMEM;
            snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(r.rc));
            goto probe_cleanup;
        }
        memset(rp, 0, 65536u);
        q4_ipc_ring_t *ring = (q4_ipc_ring_t *)rp;
        ring_fd = rpcmem_to_fd(rp);
        ring->magic                   = Q4_IPC_MAGIC;
        ring->abi_version             = Q4_IPC_ABI_VERSION;
        ring->ring_bytes              = (uint32_t)sizeof(q4_ipc_ring_t);
        ring->ring_cap                = Q4_IPC_RING_CAP;
        ring->doorbell_mode           = Q4_DOORBELL_ADAPTIVE;
        ring->spin_iters_before_yield = 50000u;
        ring->requested_threads       = 1u;
        ring->watchdog_max_pcycles    = (clk ? (uint64_t)clk : 2112ULL) * 1000000ULL;

        rc = fastrpc_mmap(CDSP_DOMAIN_ID, ring_fd, rp, 0, 65536u, FASTRPC_MAP_FD);
        if (rc != 0) {
            snprintf(r.stage, sizeof(r.stage), "ring_mmap");
            r.rc = rc;
            snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(rc));
            goto probe_cleanup;
        }
        ring_dsp_mapped = true;

        int32_t mrc = -1;
        uint64 r_dva = 0ULL, r_dpa = 0ULL;
        rc = q4_dsp_map_fd_va(h, ring_fd, &mrc, &r_dva, &r_dpa);
        if (rc == 0 && mrc == 0) {
            ring_va_mapped = true;
        }
        if (rc != 0 || mrc != 0 || r_dva == 0ULL) {
            snprintf(r.stage, sizeof(r.stage), "ring_map_va");
            r.rc = (rc != 0) ? rc : ((mrc != 0) ? mrc : -EIO);
            snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(r.rc));
            goto probe_cleanup;
        }

        uint32_t act_w = 0u;
        q4_arm64_dsb_osh();
        rc = q4_dsp_init_session(h, r_dva, 65536u, 1u, 0u, &act_w);
        if (rc != 0) {
            snprintf(r.stage, sizeof(r.stage), "init_session");
            r.rc = rc;
            snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(rc));
            goto probe_cleanup;
        }
        sess_inited = true;

        q4_cmd_t pcmd;
        memset(&pcmd, 0, sizeof(pcmd));
        pcmd.seq    = 1ULL;
        pcmd.opcode = Q4_OP_PING;
        ring->cmds[0] = pcmd;
        q4_arm64_dsb_osh();
        __atomic_store_n(&ring->cmd_head, 1ULL, __ATOMIC_RELEASE);
        q4_arm64_dsb_osh();

        uint64 done = 0ULL, pcyc = 0ULL;
        rc = q4_dsp_run_ring_loop(h, 0u, 1u, &done, &pcyc);
        q4_arm64_dsb_osh();
        uint64_t chead = __atomic_load_n(&ring->cpl_head, __ATOMIC_ACQUIRE);
        if (rc != 0 || chead < 1ULL || ring->cpls[0].status != Q4_OK) {
            snprintf(r.stage, sizeof(r.stage), "ping");
            r.rc = (rc != 0) ? rc : ((chead >= 1ULL) ? ring->cpls[0].status : -EIO);
            snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(r.rc));
            goto probe_cleanup;
        }
        __atomic_store_n(&ring->cpl_tail, 1ULL, __ATOMIC_RELEASE);
        q4_arm64_dsb_osh();
        r.ping_ok = true;

        uint32_t drev = __atomic_load_n(&ring->dsp_arch_rev, __ATOMIC_ACQUIRE);
        if (!probe_is_v79 && q4_arch_is_v79(drev, hvx ? hvx : probe_hvx)) {
            probe_is_v79 = true;
            r.arch_ver   = 0x8079u;
        } else if (probe_arch == 0u && drev != 0u && q4_arch_is_supported_npu(drev)) {
            r.arch_ver = q4_arch_canonical_ver(drev, probe_is_v79);
        }

        /* 64 KiB cached rpcmem + 40-bit extended VA (dma40) verification (skip on SM8750 v79!) */
#ifndef FASTRPC_MAP_FD_EXTENDED
#  define FASTRPC_MAP_FD_EXTENDED 17
#endif
#ifndef FASTRPC_MAP_FD_DELAYED_EXTENDED
#  define FASTRPC_MAP_FD_DELAYED_EXTENDED 18
#endif
#ifdef RPCMEM_FLAG_CACHED
        const uint32_t probe_rpc_flags = RPCMEM_FLAG_CACHED;
#else
        const uint32_t probe_rpc_flags = RPCMEM_DEFAULT_FLAGS;
#endif
        if (!probe_is_v79) {
            d40_p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, probe_rpc_flags, 65536u);
            if (d40_p) {
                d40_fd = rpcmem_to_fd(d40_p);
                if (fastrpc_mmap(CDSP_DOMAIN_ID, d40_fd, d40_p, 0, 65536u,
                                 (enum fastrpc_map_flags)FASTRPC_MAP_FD_EXTENDED) == 0 ||
                    fastrpc_mmap(CDSP_DOMAIN_ID, d40_fd, d40_p, 0, 65536u,
                                 (enum fastrpc_map_flags)FASTRPC_MAP_FD_DELAYED_EXTENDED) == 0) {
                    d40_dsp_mapped = true;
                    int32_t dmrc = -1;
                    uint64 d40_va = 0ULL, d40_pa = 0ULL;
                    if (q4_dsp_map_fd_va(h, d40_fd, &dmrc, &d40_va, &d40_pa) == 0 && dmrc == 0) {
                        d40_va_mapped = true;
                        if (q4_va_is_ext40(d40_va)) {
                            r.dma40_ok = true;
                        }
                    }
                }
            }
        }

        r.ok = true;
        r.rc = 0;
        snprintf(r.stage, sizeof(r.stage), "%s", r.dma40_ok ? "ok" : "ok_no_dma40");
        snprintf(r.reason, sizeof(r.reason), "%s",
                 r.dma40_ok ? "OK"
                 : (probe_is_v79
                    ? "OK (Hexagon v79 SM8750: using hybrid-cpu Tier-2 within 3.5 GiB VA cap)"
                    : "OK (40-bit extended VA unavailable; will use hybrid-cpu Tier-2)"));

probe_cleanup:
        if (sess_inited && dsp_open) {
            (void)q4_dsp_shutdown_session(h);
        }
        if (d40_va_mapped && dsp_open && d40_fd >= 0) {
            int32_t urc = 0;
            (void)q4_dsp_unmap_fd_va(h, d40_fd, &urc);
        }
        if (d40_dsp_mapped && d40_p && d40_fd >= 0) {
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, d40_fd, d40_p, 65536u);
        }
        if (ring_va_mapped && dsp_open && ring_fd >= 0) {
            int32_t urc = 0;
            (void)q4_dsp_unmap_fd_va(h, ring_fd, &urc);
        }
        if (ring_dsp_mapped && rp && ring_fd >= 0) {
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, ring_fd, rp, 65536u);
        }
        if (dsp_open) {
            (void)q4_dsp_close(h);
        }
        if (d40_p) {
            rpcmem_free(d40_p);
        }
        if (rp) {
            rpcmem_free(rp);
        }
    }
#else
    snprintf(r.stage, sizeof(r.stage), "unsupported_build");
    r.rc = (int)0x80000414u; /* AEE_EUNSUPPORTED */
    snprintf(r.reason, sizeof(r.reason), "%s", q4_fastrpc_err_reason(r.rc));
#endif
    return q4_format_npu_probe_json(&r, out, cap);
}

/* ---- Signal handling ---- */
static volatile sig_atomic_t g_sig_stop = 0;

static void q4_sig_handler(int sig) { (void)sig; g_sig_stop = 1; }

void q4_install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = q4_sig_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
}

bool q4_signal_stop_requested(void) { return g_sig_stop != 0; }

void q4_engine_config_default(q4_engine_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ram_budget_mb     = 0;
    cfg->max_context       = Q4_DEFAULT_MAX_CTX; /* supports up to 1,048,576 (1M) */
    cfg->kv_resident_toks  = 16384u;             /* ~125 MiB in K8V4; lazy spill above */
    cfg->kv_format         = Q4_KV_FMT_K8V4_G64; /* 8,160 B/tok, KL=0.000105 (#41) */
    cfg->io_threads        = 8;                  /* UFS 4.1 QD8 = 3,551 MB/s (#25) */
    cfg->engram_threads    = 8;                  /* UFS 4.1 QD8-16 = 424-529 MB/s */
    cfg->lm_head_shortlist = false;              /* Off by default (#117/#124: draft-only opt-in!) */
    cfg->shortlist_k       = Q4_SHORTLIST_K_DEFAULT; /* #246/#250: draft rerank K=512 [256..4096] */
    cfg->gpu_t2_share       = 35u;                /* #196: default 35% GPU share in --tier2-mode trio */
    cfg->prefill_gpu_share  = 0u;                 /* Wave-10 V5: 0=off (1..80 = % K>=16 T2 FITQ peeled to GPU) */
    cfg->engram_cache_mb    = 64u;                /* #281: bounded 64 MiB PLE/Engram LRU cache (0=0-RAM) */
    cfg->prefill_cold_admit  = true;              /* #281: admit unseen K>=32 prefill experts at LRU tail */
    cfg->layer_major_prefill = false;             /* v3.7/arm13: enable via --layer-major 1 (requires arm13+) */
    cfg->layer_slice       = 0u;                 /* 0 = auto (8 layers/cmd for K>=8 on DSP, #134) */
    cfg->prefill_chunk     = 0u;                 /* 0 = auto (32) */
    cfg->fastrpc_qos_mode  = Q4_FASTRPC_QOS_POLL;/* Live SM8850 -40% RTT (93.7->56.0 us, #129!) */
    cfg->fastrpc_qos_us    = Q4_FASTRPC_QOS_DEF_US; /* 1000 us (hard cap <= 5000, NG-HW-16!) */
    cfg->moe_top_k         = 0u;                 /* 0 => model default (8); #379 Pillar 1 */
    cfg->moe_norm_cal      = Q4_MOE_CAL_OFF;
    cfg->moe_norm_cal_explicit  = false;
    cfg->allow_ufs_top_k_expand = false;
    cfg->prefill_mode      = Q4_PREFILL_CHUNKED; /* Wave-13B: opt-in two-pass; 0% change to default */
    cfg->k_super           = 0u;                 /* #900: 0 = auto (2048 on >=13 GiB w/ K2048 cap, else 1024) */
    cfg->gdn_hmx_pp        = true;               /* #900: Engine v1.1.0 GDN HMX PP ON by default (--no-gdn-hmx-pp to disable) */
    cfg->gpu_pass_b        = false;              /* #916: Engine v1.2.0 Pass B NPU||Adreno CoopMat FP16 (opt-in, def OFF) */
    cfg->gpu_pass_b_frac   = Q4_GPU_PASS_B_FRAC_DEFAULT; /* #944: 34% GPU / 66% NPU balanced split */
    cfg->prefetch_d05      = Q4_D05_OFF;         /* #965: Engine v1.3.0 D0.5 adaptive UFS prefetch (def OFF until silicon gate) */
}

int q4_moe_resolve_routing(uint8_t req_top_k, uint8_t req_cal, bool cal_explicit,
                           uint32_t model_k_train,
                           uint8_t *out_r, uint8_t *out_k_train, uint8_t *out_cal) {
    if (req_top_k > Q4_MOE_MAX_TOP_K || req_cal > Q4_MOE_CAL_TOKEN_ALPHA) {
        return Q4_ERR_INVALID_ARG;
    }
    uint32_t kt = (model_k_train >= 1u && model_k_train <= Q4_MOE_MAX_TOP_K)
                ? model_k_train : Q4_TOP_K_EXPERTS;
    uint8_t r = (req_top_k == 0u) ? (uint8_t)kt : req_top_k;
    uint8_t cal;
    if (cal_explicit) {
        cal = req_cal;
    } else if (r != (uint8_t)kt) {
        /* ARM20_BEYOND_DDR_SPEC.md §1.4: auto-enable Watch Your Norms Eq. 4 when r != k_train */
        cal = Q4_MOE_CAL_TOKEN_ALPHA;
    } else {
        cal = Q4_MOE_CAL_OFF;
    }
    if (out_r)       *out_r       = r;
    if (out_k_train) *out_k_train = (uint8_t)kt;
    if (out_cal)     *out_cal     = cal;
    return Q4_OK;
}

bool q4_moe_ufs_guard_allows(uint8_t eff_top_k, uint64_t ram_expert_slots,
                             uint64_t total_model_experts, bool allow_ufs_expand) {
    if (eff_top_k <= (uint8_t)Q4_TOP_K_EXPERTS) return true;
    if (total_model_experts == 0ULL) return true;
    if (ram_expert_slots >= total_model_experts) return true;
    return allow_ufs_expand;
}

uint8_t q4_parse_moe_top_k_env(const char *env_val, double mem_total_mb, bool full_ram_fit) {
    if (!env_val || !env_val[0] || env_val[0] == '-') return 0u;
    char *endp = NULL;
    unsigned long v = strtoul(env_val, &endp, 10);
    if (!endp || *endp != '\0' || v < 1ul || v > (unsigned long)Q4_MOE_MAX_TOP_K) return 0u;
    if (v > (unsigned long)Q4_TOP_K_EXPERTS) {
        /* BS-S4 / NG-ARCH-ROGDN-UMA: refuse r>8 on <16 GB RAM (<14.5 GiB MemTotal) or UFS spill */
        if (mem_total_mb < 14500.0 || !full_ram_fit) return 0u;
    }
    return (uint8_t)v;
}

uint32_t q4_select_auto_layer_slice(uint32_t n_tok, bool is_v79, bool cold_ufs) {
    /* Wave-11A-2: on K>=128 under Hexagon v79 or cold-UFS regimes, slice 5 layers/cmd
     * (8 RPCs/40L, <0.70 s/slice) for 14x headroom under NG-FASTRPC-10S-WDOG.
     * #743: Raise slice=8 threshold from K>=8 to K>=16 so K=6/K=8 adaptive/tree verify
     * executes as 1 single 40-layer FastRPC command (2 RTTs/cycle instead of 5 slices!). */
    if (n_tok >= 128u && (is_v79 || cold_ufs)) return 5u;
    if (n_tok >= 16u) return 8u;
    return 0u;
}

uint64_t q4_compute_safe_ram_budget(uint32_t requested_mb, uint64_t mem_total_b, uint64_t mem_avail_b) {
    const uint64_t MiB = 1024ULL * 1024ULL;
    if (mem_avail_b == 0 && mem_total_b > 0) mem_avail_b = (mem_total_b * 55ULL) / 100ULL;

    if (requested_mb > 0) {
        uint64_t req = (uint64_t)requested_mb * MiB;
        if (mem_avail_b > 512ULL * MiB) {
            uint64_t hard_cap = mem_avail_b - 512ULL * MiB;
            if (req > hard_cap) req = hard_cap;
        }
        return req;
    }

    if (mem_avail_b == 0) return 7500ULL * MiB;
    /* #864 / #841 Lever #1: On 16/24 GB phones (mem_total >= 13 GiB or unspecified) with
     * MemAvailable >= 10,000 MiB, lower auto safety reserve 1,920 -> 1,280 MiB (+640 MiB
     * Tier-2 MoE RAM, verified 1,250+ MiB free / 0 OOM on live SM8850). Keep 12 GB phones
     * and < 10,000 MiB available at the 1,920 MiB (1536 + 384 MiB borrow spare) reserve. */
    const bool is_16g_plus = (mem_total_b == 0ULL || mem_total_b >= 13ULL * 1024ULL * MiB);
    uint64_t headroom = (is_16g_plus && mem_avail_b >= 10000ULL * MiB)
                      ? (1280ULL * MiB)
                      : ((1536ULL * MiB) + Q4_BORROW_SPARE_BYTES);
    if (mem_avail_b <= headroom + 256ULL * MiB) {
        return (mem_avail_b > 256ULL * MiB) ? (mem_avail_b - 256ULL * MiB) : (128ULL * MiB);
    }
    uint64_t auto_b = mem_avail_b - headroom;
    if (mem_total_b > 0 && mem_total_b <= 17ULL * 1024ULL * MiB) {
        uint64_t cap16 = 12800ULL * MiB;
        if (auto_b > cap16) auto_b = cap16;
    }
    return auto_b;
}

#if defined(O_DIRECT)
typedef struct od_slice_job {
    int            fd;
    uint64_t       file_off;
    uint8_t       *dst;
    size_t         aligned_bytes;
    size_t         chunk_bytes;
    _Atomic size_t next_off;
    _Atomic int    err;
} od_slice_job_t;

static int od_pread_exact_chunk(int fd, uint8_t *bounce, size_t take, uint64_t foff) {
    size_t got = 0u;
    while (got < take) {
        ssize_t r = pread(fd, bounce + got, take - got, (off_t)(foff + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
        /* Partial non-4KB read breaks O_DIRECT alignment on retry; let buffered fallback handle */
        if (got < take && (got & 4095u) != 0u) return -1;
    }
    return 0;
}

static void od_slice_run_loop(od_slice_job_t *j, uint8_t *bounce) {
    for (;;) {
        if (atomic_load_explicit(&j->err, memory_order_relaxed)) break;
        size_t off = atomic_fetch_add_explicit(&j->next_off, j->chunk_bytes, memory_order_relaxed);
        if (off >= j->aligned_bytes) break;
        size_t take = j->aligned_bytes - off;
        if (take > j->chunk_bytes) take = j->chunk_bytes;
        if (od_pread_exact_chunk(j->fd, bounce, take, j->file_off + (uint64_t)off) != 0) {
            atomic_store_explicit(&j->err, 1, memory_order_relaxed);
            break;
        }
        memcpy(j->dst + off, bounce, take);
    }
}

static void *od_slice_worker_fn(void *arg) {
    od_slice_job_t *j = (od_slice_job_t *)arg;
    void *mem = NULL;
    if (posix_memalign(&mem, q4_page_align_bytes(), j->chunk_bytes) != 0 || !mem) {
        atomic_store_explicit(&j->err, 1, memory_order_relaxed);
        return NULL;
    }
    od_slice_run_loop(j, (uint8_t *)mem);
    free(mem);
    return NULL;
}
#endif /* O_DIRECT */

/* Streaming file loader w/ 4-thread O_DIRECT 2 MiB heap-bounce fast path (zero page-cache
 * churn & zero Android 16 VM_PFNMAP EFAULT NG-ODIR-DMABUF #91!), automatic buffered pread +
 * POSIX_FADV_DONTNEED fallback on tmpfs/unaligned offsets, and DMA_BUF_IOCTL_SYNC flush. */
int q4_load_file_slice_clean_ex(const char *path, uint64_t file_off,
                                uint8_t *dst, size_t nbytes, int32_t dmabuf_fd,
                                bool *out_odirect) {
    if (out_odirect) *out_odirect = false;
    if (nbytes == 0u) return 0;
    if (!path || !dst) return -1;

    bool loaded = false;
#if defined(O_DIRECT)
    if (nbytes >= 4096u && (file_off & 4095ULL) == 0ULL) {
        int fd_od = open(path, O_RDONLY | O_DIRECT);
        if (fd_od >= 0 && !q4_odirect_verify_fd(path, fd_od)) {
            fprintf(stderr, "[fastrpc_bridge] WARNING: O_DIRECT self-test failed on '%s' "
                    "(FUSE/MediaProvider hazard); falling back to buffered+DONTNEED\n", path);
            close(fd_od);
            fd_od = -1;
        }
        if (fd_od >= 0) {
            const size_t CH = 2u * 1024u * 1024u;
            const size_t aligned_bytes = nbytes & ~((size_t)4095u);
            const size_t take0 = (aligned_bytes < CH) ? aligned_bytes : CH;
            void *b0 = NULL;
            if (posix_memalign(&b0, q4_page_align_bytes(), CH) == 0 && b0) {
                if (od_pread_exact_chunk(fd_od, (uint8_t *)b0, take0, file_off) == 0) {
                    memcpy(dst, b0, take0);
                    bool body_ok = true;
                    if (aligned_bytes > take0) {
                        od_slice_job_t job;
                        job.fd            = fd_od;
                        job.file_off      = file_off;
                        job.dst           = dst;
                        job.aligned_bytes = aligned_bytes;
                        job.chunk_bytes   = CH;
                        atomic_init(&job.next_off, take0);
                        atomic_init(&job.err, 0);

                        /* 4 threads total (3 spawned + caller) for >=16 MiB -> QD=4 UFS 4.1 + 4x fault parallelism */
                        const int n_spawn = (aligned_bytes >= (16u * 1024u * 1024u)) ? 3 : 0;
                        pthread_t th[3];
                        int spawned = 0;
                        for (int ti = 0; ti < n_spawn; ti++) {
                            if (pthread_create(&th[ti], NULL, od_slice_worker_fn, &job) == 0) {
                                spawned++;
                            }
                        }
                        od_slice_run_loop(&job, (uint8_t *)b0);
                        for (int ti = 0; ti < spawned; ti++) {
                            pthread_join(th[ti], NULL);
                        }
                        if (atomic_load_explicit(&job.err, memory_order_relaxed) != 0) {
                            body_ok = false;
                        }
                    }
                    if (body_ok) {
                        if (nbytes > aligned_bytes) {
                            int fd_t = open(path, O_RDONLY);
                            if (fd_t >= 0) {
                                size_t rem = nbytes - aligned_bytes, tdone = 0u;
                                while (tdone < rem) {
                                    ssize_t tr = pread(fd_t, dst + aligned_bytes + tdone, rem - tdone,
                                                       (off_t)(file_off + aligned_bytes + tdone));
                                    if (tr < 0) {
                                        if (errno == EINTR) continue;
                                        body_ok = false; break;
                                    }
                                    if (tr == 0) { body_ok = false; break; }
                                    tdone += (size_t)tr;
                                }
#if defined(POSIX_FADV_DONTNEED)
                                (void)posix_fadvise(fd_t, (off_t)(file_off + aligned_bytes),
                                                    (off_t)rem, POSIX_FADV_DONTNEED);
#endif
                                close(fd_t);
                            } else {
                                body_ok = false;
                            }
                        }
                        if (body_ok) {
                            loaded = true;
                            if (out_odirect) *out_odirect = true;
                        }
                    }
                }
                free(b0);
            }
            close(fd_od);
        }
    }
#endif /* O_DIRECT */

    if (!loaded) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) return -1;
        const size_t CH = 4u * 1024u * 1024u;
        size_t done = 0u;
        while (done < nbytes) {
            size_t take = nbytes - done;
            if (take > CH) take = CH;
            ssize_t r = pread(fd, dst + done, take, (off_t)(file_off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                close(fd); return -1;
            }
            if (r == 0) { close(fd); return -1; }
#if defined(POSIX_FADV_DONTNEED)
            (void)posix_fadvise(fd, (off_t)(file_off + done), r, POSIX_FADV_DONTNEED);
#endif
            done += (size_t)r;
        }
        close(fd);
    }

#ifdef Q4_HAVE_DMABUF_IOCTL
    if (dmabuf_fd >= 0) {
        struct dma_buf_sync s;
        s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        (void)ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &s);
    }
#else
    (void)dmabuf_fd;
#endif
    return 0;
}

static int load_file_slice_clean(const char *path, uint64_t file_off,
                                 uint8_t *dst, size_t nbytes, int32_t dmabuf_fd) {
    return q4_load_file_slice_clean_ex(path, file_off, dst, nbytes, dmabuf_fd, NULL);
}

/* ============================================================================
 * Persistent SPSC IPC Ring Submit + Concurrent Miss-Mailbox / KV Paging Pump
 * Used by BOTH live Hexagon DSP AND in-process unit-test loopback!
 * ============================================================================ */
int q4_ipc_ring_submit_and_pump_kv(q4_ipc_ring_t *ring,
                                   q4_expert_cache_t *ec,
                                   q4_kv_paging_host_ctx_t *kv_mb_ctx,
                                   const q4_cmd_t *cmd,
                                   q4_cpl_t *out_cpl,
                                   _Atomic bool *abort_flag,
                                   const _Atomic bool *loop_exited,
                                   const _Atomic int *loop_rc,
                                   uint64_t timeout_ms) {
    if (!ring || !cmd) return Q4_ERR_INVALID_ARG;
    if (loop_exited && atomic_load_explicit(loop_exited, memory_order_acquire)) {
        int lrc = loop_rc ? atomic_load_explicit(loop_rc, memory_order_acquire) : 0;
        fprintf(stderr, "[q4-npu] DSP ring already exited (op=%u ring_loop_rc=0x%x dsp_state=%u)\n",
                cmd->opcode, (unsigned)lrc,
                __atomic_load_n(&ring->dsp_state, __ATOMIC_ACQUIRE));
        return ((unsigned)lrc == 0x8000040du) ? Q4_ERR_WATCHDOG : Q4_ERR_INTERNAL;
    }
    uint64_t head = __atomic_load_n(&ring->cmd_head, __ATOMIC_RELAXED);
    uint64_t tail = __atomic_load_n(&ring->cmd_tail, __ATOMIC_ACQUIRE);
    uint64_t t0_ns = q4_now_ns();
    uint64_t limit_ns = (timeout_ms ? timeout_ms : 15000ULL) * 1000000ULL;

    /* Wait for free command slot */
    while ((head - tail) >= Q4_IPC_RING_CAP) {
        if (loop_exited && atomic_load_explicit(loop_exited, memory_order_acquire)) {
            int lrc = loop_rc ? atomic_load_explicit(loop_rc, memory_order_acquire) : 0;
            fprintf(stderr, "[q4-npu] DSP ring exited while waiting for slot (op=%u ring_loop_rc=0x%x)\n",
                    cmd->opcode, (unsigned)lrc);
            return ((unsigned)lrc == 0x8000040du) ? Q4_ERR_WATCHDOG : Q4_ERR_INTERNAL;
        }
        if ((abort_flag && atomic_load_explicit(abort_flag, memory_order_acquire)) || g_sig_stop) {
            return Q4_ERR_TIMEOUT;
        }
        if (q4_now_ns() - t0_ns > limit_ns) return Q4_ERR_TIMEOUT;
        sched_yield();
        tail = __atomic_load_n(&ring->cmd_tail, __ATOMIC_ACQUIRE);
    }

    q4_cmd_t slot_cmd = *cmd;
    slot_cmd.seq = head + 1ULL;
    ring->cmds[head & Q4_IPC_RING_MASK] = slot_cmd;
    q4_arm64_dsb_osh();
    __atomic_store_n(&ring->cmd_head, head + 1ULL, __ATOMIC_RELEASE);
    q4_arm64_dsb_osh();

    /* Wait for matching completion while immediately servicing DSP miss_mb (MoE & 1M KV).
     * #1038: Prioritize blocked DSP demand miss_mb & step completion FIRST; run lock-free
     * q4_ecache_d05_poll ONLY during idle DSP compute cycles (0 us added to critical path!). */
    uint32_t spins = 0;
    for (;;) {
        bool did_work = false;
        if (ec || kv_mb_ctx) {
            uint64_t rseq = __atomic_load_n(&ring->miss_mb.dsp_req_seq, __ATOMIC_ACQUIRE);
            uint64_t aseq = __atomic_load_n(&ring->miss_mb.host_ack_seq, __ATOMIC_RELAXED);
            if (rseq != aseq) {
                uint32_t rflags = __atomic_load_n(&ring->miss_mb.req_flags, __ATOMIC_ACQUIRE);
                if (rflags & (Q4_MB_FLAG_KV_EVICT | Q4_MB_FLAG_KV_FETCH)) {
                    (void)q4_kv_serve_mailbox(kv_mb_ctx, &ring->miss_mb);
                } else if (ec) {
                    (void)q4_ecache_serve_mailbox(ec, &ring->miss_mb);
                } else {
                    __atomic_fetch_add(&ring->miss_mb.host_err_count, 1u, __ATOMIC_RELAXED);
                    ring->miss_mb.host_last_errno = ENODEV;
                    q4_arm64_dsb_osh();
                    __atomic_store_n(&ring->miss_mb.host_ack_seq, rseq, __ATOMIC_RELEASE);
                    q4_arm64_dsb_osh();
                }
                did_work = true;
                spins = 0;
            }
        }

        uint64_t ctail = __atomic_load_n(&ring->cpl_tail, __ATOMIC_RELAXED);
        uint64_t chead = __atomic_load_n(&ring->cpl_head, __ATOMIC_ACQUIRE);
        if (chead > ctail) {
            q4_cpl_t c = ring->cpls[ctail & Q4_IPC_RING_MASK];
            __atomic_store_n(&ring->cpl_tail, ctail + 1ULL, __ATOMIC_RELEASE);
            q4_arm64_dsb_osh();
            if (c.seq == slot_cmd.seq) {
                if (ec) {
                    q4_ecache_release_dma40_pins(ec);
                }
                if (out_cpl) *out_cpl = c;
                return c.status;
            }
        }

        if (ec && !did_work) {
            if (q4_ecache_d05_poll(ec)) {
                spins = 0;
            }
        }

        if ((abort_flag && atomic_load_explicit(abort_flag, memory_order_acquire)) || g_sig_stop) {
            __atomic_store_n(&ring->abort_miss_wait, 1u, __ATOMIC_RELEASE);
            q4_arm64_dsb_osh();
            return Q4_ERR_TIMEOUT;
        }
        /* Immediate abort on FastRPC worker PD exit (e.g. AEE_ECONNRESET 0x8000040d) */
        if (loop_exited && atomic_load_explicit(loop_exited, memory_order_acquire)) {
            /* Final check in case completion landed just before worker exited */
            ctail = __atomic_load_n(&ring->cpl_tail, __ATOMIC_RELAXED);
            chead = __atomic_load_n(&ring->cpl_head, __ATOMIC_ACQUIRE);
            while (chead > ctail) {
                q4_cpl_t c = ring->cpls[ctail & Q4_IPC_RING_MASK];
                ctail++;
                __atomic_store_n(&ring->cpl_tail, ctail, __ATOMIC_RELEASE);
                q4_arm64_dsb_osh();
                if (c.seq == slot_cmd.seq) {
                    if (ec) q4_ecache_release_dma40_pins(ec);
                    if (out_cpl) *out_cpl = c;
                    return c.status;
                }
            }
            int lrc = loop_rc ? atomic_load_explicit(loop_rc, memory_order_acquire) : 0;
            fprintf(stderr, "[q4-npu] DSP ring loop exited (op=%u ring_loop_rc=0x%x dsp_state=%u)\n",
                    slot_cmd.opcode, (unsigned)lrc,
                    __atomic_load_n(&ring->dsp_state, __ATOMIC_ACQUIRE));
            return ((unsigned)lrc == 0x8000040du) ? Q4_ERR_WATCHDOG : Q4_ERR_INTERNAL;
        }
        if (loop_rc) {
            int lrc = atomic_load_explicit(loop_rc, memory_order_acquire);
            if (lrc != 0) {
                fprintf(stderr, "[q4-npu] DSP ring loop error (op=%u ring_loop_rc=0x%x dsp_state=%u)\n",
                        slot_cmd.opcode, (unsigned)lrc,
                        __atomic_load_n(&ring->dsp_state, __ATOMIC_ACQUIRE));
                return ((unsigned)lrc == 0x8000040du) ? Q4_ERR_WATCHDOG : Q4_ERR_INTERNAL;
            }
        }
        uint32_t dstate = __atomic_load_n(&ring->dsp_state, __ATOMIC_ACQUIRE);
        if (dstate == Q4_DSP_FAULT) return Q4_ERR_INTERNAL;
        if (q4_now_ns() - t0_ns > limit_ns) {
            __atomic_store_n(&ring->abort_miss_wait, 1u, __ATOMIC_RELEASE);
            q4_arm64_dsb_osh();
            return Q4_ERR_WATCHDOG;
        }

        if (++spins > 2000u) {
            struct timespec ts = { 0, 25000 }; /* 25 us gentle backoff when idle */
            nanosleep(&ts, NULL);
        }
    }
}

int q4_ipc_ring_submit_and_pump_ex(q4_ipc_ring_t *ring,
                                   q4_expert_cache_t *ec,
                                   const q4_cmd_t *cmd,
                                   q4_cpl_t *out_cpl,
                                   _Atomic bool *abort_flag,
                                   const _Atomic bool *loop_exited,
                                   const _Atomic int *loop_rc,
                                   uint64_t timeout_ms) {
    return q4_ipc_ring_submit_and_pump_kv(ring, ec, NULL, cmd, out_cpl,
                                          abort_flag, loop_exited, loop_rc, timeout_ms);
}

int q4_ipc_ring_submit_and_pump(q4_ipc_ring_t *ring,
                                q4_expert_cache_t *ec,
                                const q4_cmd_t *cmd,
                                q4_cpl_t *out_cpl,
                                _Atomic bool *abort_flag,
                                uint64_t timeout_ms) {
    return q4_ipc_ring_submit_and_pump_ex(ring, ec, cmd, out_cpl, abort_flag, NULL, NULL, timeout_ms);
}

static void dmabuf_flush_write_only(int fd) {
#if defined(Q4_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (fd < 0) return;
    struct dma_buf_sync s;
    s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
    (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
#else
    (void)fd;
#endif
}

static void dmabuf_sync_dir(int fd, bool is_write) {
#if defined(Q4_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (fd < 0) return;
    struct dma_buf_sync s;
    uint64_t dir = is_write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ;
    s.flags = DMA_BUF_SYNC_START | dir;
    (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
    s.flags = DMA_BUF_SYNC_END | dir;
    (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
#else
    (void)fd; (void)is_write;
#endif
}

/* ============================================================================
 * BS-A5: Zero-RAM Runtime .q4sc + .q4sc.json Dense Attention Overlay
 *   - Two-pass fail-closed validator: verifies ALL entries before touching any slab!
 *   - Streams pread directly into resident Q4_RGN_DENSE_TRUNK slabs (+0 B RAM!).
 *   - Verifies per-tensor sha256 if present in JSON and emits aggregate sha256[32]
 *     for Q4PC prefix-cache fingerprint isolation (Base vs Swift).
 * ============================================================================ */
typedef struct q4_sc_entry {
    int64_t  tid;
    int64_t  layer;
    int64_t  fmt_id;
    int64_t  offset;
    int64_t  nbytes;
    int64_t  layout_mode;
    int64_t  swizzle_id;
    int64_t  fwht_block;
    int64_t  fwht_seed;
    int64_t  group_size;
    int64_t  scale_exp_bias;
    int64_t  scale_dtype;
    int64_t  n_planes;
    int64_t  flags;
    int64_t  shape[4];
    uint32_t shape_ndims;
    int64_t  sa_nan;
    int64_t  sa_inf;
    char     sha256_hex[65];
    bool     has_tid;
    bool     has_layer;
    bool     has_fmt_id;
    bool     has_offset;
    bool     has_nbytes;
    bool     has_layout_mode;
    bool     has_swizzle_id;
    bool     has_fwht_block;
    bool     has_fwht_seed;
    bool     has_group_size;
    bool     has_scale_exp_bias;
    bool     has_scale_dtype;
    bool     has_n_planes;
    bool     has_flags;
    bool     has_shape;
    bool     has_scale_audit;
    bool     has_sha256;
} q4_sc_entry_t;

static void sc_skip_ws(const char **pp, const char *end) {
    const char *p = *pp;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    *pp = p;
}

static bool sc_parse_str(const char **pp, const char *end, char *out, size_t cap) {
    sc_skip_ws(pp, end);
    const char *p = *pp;
    if (p >= end || *p != '"') return false;
    p++;
    size_t n = 0u;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (p >= end) return false;
            char e = *p++;
            switch (e) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'b':  c = '\b'; break;
                case 'f':  c = '\f'; break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                case 'u':
                    if (end - p < 4) return false;
                    p += 4;
                    c = '?';
                    break;
                default: return false;
            }
        }
        if (out && cap > 0u && n + 1u < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return false;
    p++;
    if (out && cap > 0u) out[n] = '\0';
    *pp = p;
    return true;
}

static bool sc_parse_i64(const char **pp, const char *end, int64_t *out) {
    sc_skip_ws(pp, end);
    const char *p = *pp;
    if (p >= end) return false;
    bool neg = false;
    if (*p == '-') { neg = true; p++; }
    if (p >= end || *p < '0' || *p > '9') return false;
    uint64_t acc = 0ULL;
    while (p < end && *p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(*p - '0');
        if (acc > (UINT64_MAX - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
        p++;
    }
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) return false;
    if (neg) {
        if (acc > (uint64_t)INT64_MAX + 1ULL) return false;
        *out = (acc == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)acc;
    } else {
        if (acc > (uint64_t)INT64_MAX) return false;
        *out = (int64_t)acc;
    }
    *pp = p;
    return true;
}

static bool sc_skip_val(const char **pp, const char *end, int depth) {
    if (depth > 32) return false;
    sc_skip_ws(pp, end);
    const char *p = *pp;
    if (p >= end) return false;
    if (*p == '"') {
        return sc_parse_str(pp, end, NULL, 0u);
    }
    if (*p == '{') {
        p++;
        *pp = p;
        sc_skip_ws(pp, end);
        if (*pp < end && **pp == '}') { (*pp)++; return true; }
        for (;;) {
            if (!sc_parse_str(pp, end, NULL, 0u)) return false;
            sc_skip_ws(pp, end);
            if (*pp >= end || **pp != ':') return false;
            (*pp)++;
            if (!sc_skip_val(pp, end, depth + 1)) return false;
            sc_skip_ws(pp, end);
            if (*pp >= end) return false;
            if (**pp == ',') { (*pp)++; continue; }
            if (**pp == '}') { (*pp)++; return true; }
            return false;
        }
    }
    if (*p == '[') {
        p++;
        *pp = p;
        sc_skip_ws(pp, end);
        if (*pp < end && **pp == ']') { (*pp)++; return true; }
        for (;;) {
            if (!sc_skip_val(pp, end, depth + 1)) return false;
            sc_skip_ws(pp, end);
            if (*pp >= end) return false;
            if (**pp == ',') { (*pp)++; continue; }
            if (**pp == ']') { (*pp)++; return true; }
            return false;
        }
    }
    if ((end - p >= 4) && memcmp(p, "true", 4) == 0)  { *pp = p + 4; return true; }
    if ((end - p >= 5) && memcmp(p, "false", 5) == 0) { *pp = p + 5; return true; }
    if ((end - p >= 4) && memcmp(p, "null", 4) == 0)  { *pp = p + 4; return true; }
    if (*p == '-' || (*p >= '0' && *p <= '9')) {
        if (*p == '-') p++;
        if (p >= end || *p < '0' || *p > '9') return false;
        while (p < end && *p >= '0' && *p <= '9') p++;
        if (p < end && *p == '.') {
            p++;
            if (p >= end || *p < '0' || *p > '9') return false;
            while (p < end && *p >= '0' && *p <= '9') p++;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            p++;
            if (p < end && (*p == '+' || *p == '-')) p++;
            if (p >= end || *p < '0' || *p > '9') return false;
            while (p < end && *p >= '0' && *p <= '9') p++;
        }
        *pp = p;
        return true;
    }
    return false;
}

static bool sc_parse_shape(const char **pp, const char *end, int64_t shape[4], uint32_t *out_nd) {
    sc_skip_ws(pp, end);
    if (*pp >= end || **pp != '[') return false;
    (*pp)++;
    uint32_t nd = 0u;
    sc_skip_ws(pp, end);
    if (*pp < end && **pp == ']') { (*pp)++; *out_nd = 0u; return true; }
    for (;;) {
        int64_t v = 0;
        if (!sc_parse_i64(pp, end, &v) || v <= 0) return false;
        if (nd < 4u) shape[nd] = v;
        nd++;
        sc_skip_ws(pp, end);
        if (*pp >= end) return false;
        if (**pp == ',') { (*pp)++; continue; }
        if (**pp == ']') { (*pp)++; break; }
        return false;
    }
    if (nd == 0u || nd > 4u) return false;
    *out_nd = nd;
    return true;
}

static bool sc_parse_scale_audit(const char **pp, const char *end, int64_t *out_nan, int64_t *out_inf) {
    *out_nan = 0;
    *out_inf = 0;
    sc_skip_ws(pp, end);
    if (*pp >= end || **pp != '{') return false;
    (*pp)++;
    sc_skip_ws(pp, end);
    if (*pp < end && **pp == '}') { (*pp)++; return true; }
    for (;;) {
        char k[64];
        if (!sc_parse_str(pp, end, k, sizeof(k))) return false;
        sc_skip_ws(pp, end);
        if (*pp >= end || **pp != ':') return false;
        (*pp)++;
        if (strcmp(k, "nan") == 0 || strcmp(k, "nan_count") == 0) {
            if (!sc_parse_i64(pp, end, out_nan)) return false;
        } else if (strcmp(k, "inf") == 0 || strcmp(k, "inf_count") == 0) {
            if (!sc_parse_i64(pp, end, out_inf)) return false;
        } else {
            if (!sc_skip_val(pp, end, 1)) return false;
        }
        sc_skip_ws(pp, end);
        if (*pp >= end) return false;
        if (**pp == ',') { (*pp)++; continue; }
        if (**pp == '}') { (*pp)++; return true; }
        return false;
    }
}

static bool sc_parse_entry_obj(const char **pp, const char *end, q4_sc_entry_t *e) {
    memset(e, 0, sizeof(*e));
    sc_skip_ws(pp, end);
    if (*pp >= end || **pp != '{') return false;
    (*pp)++;
    sc_skip_ws(pp, end);
    if (*pp < end && **pp == '}') { (*pp)++; return true; }
    for (;;) {
        char k[64];
        if (!sc_parse_str(pp, end, k, sizeof(k))) return false;
        sc_skip_ws(pp, end);
        if (*pp >= end || **pp != ':') return false;
        (*pp)++;
        if (strcmp(k, "tid") == 0) {
            if (!sc_parse_i64(pp, end, &e->tid)) return false;
            e->has_tid = true;
        } else if (strcmp(k, "layer") == 0) {
            if (!sc_parse_i64(pp, end, &e->layer)) return false;
            e->has_layer = true;
        } else if (strcmp(k, "fmt_id") == 0) {
            if (!sc_parse_i64(pp, end, &e->fmt_id)) return false;
            e->has_fmt_id = true;
        } else if (strcmp(k, "offset") == 0) {
            if (!sc_parse_i64(pp, end, &e->offset)) return false;
            e->has_offset = true;
        } else if (strcmp(k, "nbytes") == 0) {
            if (!sc_parse_i64(pp, end, &e->nbytes)) return false;
            e->has_nbytes = true;
        } else if (strcmp(k, "layout_mode") == 0) {
            if (!sc_parse_i64(pp, end, &e->layout_mode)) return false;
            e->has_layout_mode = true;
        } else if (strcmp(k, "swizzle_id") == 0) {
            if (!sc_parse_i64(pp, end, &e->swizzle_id)) return false;
            e->has_swizzle_id = true;
        } else if (strcmp(k, "fwht_block") == 0 || strcmp(k, "fwht") == 0) {
            int64_t fv = 0;
            if (!sc_parse_i64(pp, end, &fv)) return false;
            if (e->has_fwht_block && e->fwht_block != fv) return false;
            e->fwht_block     = fv;
            e->has_fwht_block = true;
        } else if (strcmp(k, "fwht_seed") == 0) {
            if (!sc_parse_i64(pp, end, &e->fwht_seed)) return false;
            e->has_fwht_seed = true;
        } else if (strcmp(k, "group_size") == 0) {
            if (!sc_parse_i64(pp, end, &e->group_size)) return false;
            e->has_group_size = true;
        } else if (strcmp(k, "scale_exp_bias") == 0) {
            if (!sc_parse_i64(pp, end, &e->scale_exp_bias)) return false;
            e->has_scale_exp_bias = true;
        } else if (strcmp(k, "scale_dtype") == 0) {
            if (!sc_parse_i64(pp, end, &e->scale_dtype)) return false;
            e->has_scale_dtype = true;
        } else if (strcmp(k, "n_planes") == 0) {
            if (!sc_parse_i64(pp, end, &e->n_planes)) return false;
            e->has_n_planes = true;
        } else if (strcmp(k, "flags") == 0) {
            if (!sc_parse_i64(pp, end, &e->flags)) return false;
            e->has_flags = true;
        } else if (strcmp(k, "shape") == 0) {
            if (!sc_parse_shape(pp, end, e->shape, &e->shape_ndims)) return false;
            e->has_shape = true;
        } else if (strcmp(k, "scale_audit") == 0) {
            if (!sc_parse_scale_audit(pp, end, &e->sa_nan, &e->sa_inf)) return false;
            e->has_scale_audit = true;
        } else if (strcmp(k, "sha256") == 0) {
            if (!sc_parse_str(pp, end, e->sha256_hex, sizeof(e->sha256_hex))) return false;
            if (strlen(e->sha256_hex) == 64u) e->has_sha256 = true;
        } else {
            if (!sc_skip_val(pp, end, 1)) return false;
        }
        sc_skip_ws(pp, end);
        if (*pp >= end) return false;
        if (**pp == ',') { (*pp)++; continue; }
        if (**pp == '}') { (*pp)++; return true; }
        return false;
    }
}

static bool sc_parse_manifest(const char *json, size_t len,
                              q4_sc_entry_t **out_entries, uint32_t *out_count) {
    *out_entries = NULL;
    *out_count   = 0u;
    const char *p = json;
    const char *end = json + len;
    sc_skip_ws(&p, end);
    if (p >= end) return false;

    uint32_t cap = 64u, n = 0u;
    q4_sc_entry_t *arr = (q4_sc_entry_t *)calloc(cap, sizeof(*arr));
    if (!arr) return false;

    if (*p == '[') {
        p++;
        sc_skip_ws(&p, end);
        if (p < end && *p == ']') {
            free(arr);
            return false; /* empty overlay manifest refused */
        }
        for (;;) {
            if (n >= cap) {
                if (cap >= 65536u) { free(arr); return false; }
                cap *= 2u;
                q4_sc_entry_t *na = (q4_sc_entry_t *)realloc(arr, cap * sizeof(*arr));
                if (!na) { free(arr); return false; }
                arr = na;
            }
            if (!sc_parse_entry_obj(&p, end, &arr[n])) { free(arr); return false; }
            n++;
            sc_skip_ws(&p, end);
            if (p >= end) { free(arr); return false; }
            if (*p == ',') { p++; continue; }
            if (*p == ']') { p++; break; }
            free(arr);
            return false;
        }
    } else if (*p == '{') {
        if (!sc_parse_entry_obj(&p, end, &arr[0])) { free(arr); return false; }
        n = 1u;
    } else {
        free(arr);
        return false;
    }

    sc_skip_ws(&p, end);
    if (p != end || n == 0u) {
        free(arr);
        return false;
    }
    *out_entries = arr;
    *out_count   = n;
    return true;
}

static int sc_pread_all(int fd, uint64_t off, uint8_t *dst, size_t len) {
    size_t got = 0u;
    while (got < len) {
        ssize_t r = pread(fd, dst + got, len - got, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static void sc_digest_to_hex(const uint8_t d[32], char hex[65]) {
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2 + 0] = kHex[d[i] >> 4];
        hex[i * 2 + 1] = kHex[d[i] & 0xFu];
    }
    hex[64] = '\0';
}

int q4_dense_overlay_apply_slabs(const char *q4sc_path,
                                 const q4_rm_header_t *hdr,
                                 const q4_tensor_desc_t *tensors,
                                 const q4_dense_slab_view_t *slabs,
                                 uint32_t n_slabs,
                                 bool no_dmabuf_sync,
                                 uint8_t out_sha256[32],
                                 uint32_t *out_applied_count,
                                 bool verbose) {
    if (!q4sc_path || !q4sc_path[0] || !hdr || !tensors || hdr->tensor_count == 0ULL) {
        return -1;
    }
    if (out_applied_count) *out_applied_count = 0u;

    size_t plen = strlen(q4sc_path);
    char *json_path = (char *)malloc(plen + 6u);
    if (!json_path) return -1;
    snprintf(json_path, plen + 6u, "%s.json", q4sc_path);

    int jfd = open(json_path, O_RDONLY);
    free(json_path);
    if (jfd < 0) {
        if (verbose) fprintf(stderr, "[q4-npu] dense_overlay: missing sidecar manifest '%s.json'\n", q4sc_path);
        return -2;
    }
    struct stat jst;
    if (fstat(jfd, &jst) != 0 || jst.st_size <= 0 || (uint64_t)jst.st_size > (16ULL << 20)) {
        close(jfd);
        return -2;
    }
    size_t jlen = (size_t)jst.st_size;
    char *jbuf = (char *)malloc(jlen + 1u);
    if (!jbuf) { close(jfd); return -3; }
    if (sc_pread_all(jfd, 0ULL, (uint8_t *)jbuf, jlen) != 0) {
        free(jbuf); close(jfd); return -2;
    }
    jbuf[jlen] = '\0';
    close(jfd);

    q4_sc_entry_t *entries = NULL;
    uint32_t n_entries = 0u;
    bool parsed = sc_parse_manifest(jbuf, jlen, &entries, &n_entries);
    free(jbuf);
    if (!parsed || !entries || n_entries == 0u) {
        if (verbose) fprintf(stderr, "[q4-npu] dense_overlay: invalid JSON manifest '%s.json'\n", q4sc_path);
        return -4;
    }

    int dfd = open(q4sc_path, O_RDONLY);
    if (dfd < 0) {
        free(entries);
        if (verbose) fprintf(stderr, "[q4-npu] dense_overlay: cannot open '%s'\n", q4sc_path);
        return -5;
    }
    struct stat dst;
    if (fstat(dfd, &dst) != 0 || dst.st_size <= 0) {
        close(dfd); free(entries); return -5;
    }
    const uint64_t fsize = (uint64_t)dst.st_size;

    const q4_tensor_desc_t **matched_td = (const q4_tensor_desc_t **)calloc(n_entries, sizeof(*matched_td));
    int32_t *matched_slab = (int32_t *)malloc(n_entries * sizeof(*matched_slab));
    if (!matched_td || !matched_slab) {
        free(matched_td); free(matched_slab); close(dfd); free(entries); return -3;
    }

    const uint64_t dense_lo = hdr->dense_data_off;
    const uint64_t dense_hi = hdr->dense_data_off + hdr->dense_data_bytes;
    const uint32_t mmask = Q4_QMODE_MASK | Q4_TFLAG_FWHT_SIGNS |
                           Q4_TFLAG_TRANSPOSED_KN | Q4_TFLAG_NORM_PLUS_ONE |
                           Q4_TFLAG_FWHT_RUDIN_SHAPIRO;
    const bool apply_live = (slabs != NULL && n_slabs > 0u);

    /* Pass 1: Strict fail-closed validation of EVERY entry BEFORE modifying any slab byte */
    int vrc = 0;
    for (uint32_t i = 0u; i < n_entries; i++) {
        const q4_sc_entry_t *e = &entries[i];
        matched_slab[i] = -1;
        if (!e->has_tid || !e->has_layer || !e->has_fmt_id || !e->has_offset || !e->has_nbytes) {
            vrc = -10; break;
        }
        if (e->tid < 0 || e->tid > (int64_t)Q4_TID_MAX || e->layer < 0 || e->layer > 0xFFFF) {
            vrc = -11; break;
        }
        if (e->tid == 1 || e->tid == 2 || e->tid == 6 || e->tid == 7) {
            vrc = -12; break; /* Strictly dense trunk tensors (never token_embd / lm_head) */
        }
        if (e->offset < 0 || e->nbytes <= 0 ||
            (uint64_t)e->offset > fsize || (uint64_t)e->nbytes > fsize - (uint64_t)e->offset) {
            vrc = -13; break;
        }
        if (e->has_scale_audit && (e->sa_nan != 0 || e->sa_inf != 0)) {
            vrc = -14; break;
        }
        for (uint32_t prev = 0u; prev < i; prev++) {
            if (entries[prev].layer == e->layer && entries[prev].tid == e->tid) {
                vrc = -15; break;
            }
        }
        if (vrc != 0) break;

        const q4_tensor_desc_t *td = NULL;
        for (uint64_t ti = 0ULL; ti < hdr->tensor_count; ti++) {
            const q4_tensor_desc_t *cand = &tensors[ti];
            if (cand->tensor_id == (uint16_t)e->tid && cand->layer_id == (uint16_t)e->layer) {
                td = cand;
                break;
            }
        }
        if (!td || td->byte_size == 0ULL ||
            td->file_offset < dense_lo || td->file_offset + td->byte_size > dense_hi) {
            vrc = -16; break;
        }
        if (td->qtype != (uint16_t)e->fmt_id || td->byte_size != (uint64_t)e->nbytes) {
            vrc = -17; break;
        }
        if (e->has_shape) {
            if (e->shape_ndims == 2u) {
                if ((uint64_t)e->shape[0] != (uint64_t)td->dims[1] ||
                    (uint64_t)e->shape[1] != (uint64_t)td->dims[0]) {
                    vrc = -18; break;
                }
            } else if (e->shape_ndims == 1u) {
                if ((uint64_t)e->shape[0] != (uint64_t)td->dims[0]) {
                    vrc = -18; break;
                }
            } else {
                vrc = -18; break;
            }
        }
        if (e->has_layout_mode && td->layout_mode != (uint8_t)e->layout_mode)       { vrc = -19; break; }
        if (e->has_swizzle_id && td->swizzle_id != (uint8_t)e->swizzle_id)          { vrc = -20; break; }
        if (e->has_fwht_block && td->fwht_block_size != (uint16_t)e->fwht_block)    { vrc = -21; break; }
        if (e->has_group_size && td->group_size != (uint32_t)e->group_size)         { vrc = -22; break; }
        if (e->has_scale_exp_bias && (int)td->scale_exp_bias != (int)e->scale_exp_bias) { vrc = -23; break; }
        if (e->has_scale_dtype && td->scale_dtype != (uint8_t)e->scale_dtype)       { vrc = -24; break; }
        if (e->has_n_planes && td->n_planes != (uint8_t)e->n_planes)                { vrc = -25; break; }
        if (e->has_flags && ((((uint32_t)e->flags) & mmask) != (td->flags & mmask))) { vrc = -26; break; }
        if (e->has_fwht_seed) {
            uint32_t eseed = (uint32_t)e->fwht_seed;
            if ((td->flags & Q4_TFLAG_FWHT_SIGNS) && eseed == 0u) eseed = 0x5134524Du;
            if (eseed != td->fwht_seed) { vrc = -27; break; }
        }
        /* Wave-12: Fail-closed FTQ1 header + s_row_f16 validation BEFORE modifying any slab byte! */
        if (td->layout_mode == Q4_LAYOUT_HVX_FITQ32 ||
            (td->qtype >= Q4_QT_HVX_FITQ_T2 && td->qtype <= Q4_QT_HVX_FITQ_T4)) {
            if (td->layout_mode != Q4_LAYOUT_HVX_FITQ32 || td->n_dims != 2u ||
                (td->file_offset & 127ULL) != 0ULL) {
                vrc = -31; break;
            }
            q4_fitq_mat_hdr_t fh;
            if (sc_pread_all(dfd, (uint64_t)e->offset, (uint8_t *)&fh, sizeof(fh)) != 0 ||
                q4_host_fitq_validate_hdr(&fh, (size_t)e->nbytes, td->qtype,
                                          td->dims[1], td->dims[0]) != Q4_OK) {
                vrc = -31; break;
            }
            uint16_t sr_chunk[1024];
            uint32_t r_done = 0u;
            bool sr_ok = true;
            while (r_done < fh.n_rows) {
                uint32_t take = fh.n_rows - r_done;
                if (take > 1024u) take = 1024u;
                uint64_t soff = (uint64_t)e->offset + (uint64_t)fh.srow_off + (uint64_t)r_done * 2ULL;
                if (sc_pread_all(dfd, soff, (uint8_t *)sr_chunk, (size_t)take * 2u) != 0 ||
                    !q4_host_fitq_srow_all_finite(sr_chunk, take)) {
                    sr_ok = false;
                    break;
                }
                r_done += take;
            }
            if (!sr_ok) { vrc = -32; break; }
        }
        if (apply_live) {
            int32_t found_si = -1;
            for (uint32_t si = 0u; si < n_slabs; si++) {
                if (!slabs[si].host_ptr) continue;
                uint64_t s0 = slabs[si].file_base_off;
                uint64_t s1 = s0 + (uint64_t)slabs[si].size_bytes;
                if (td->file_offset >= s0 && td->file_offset + td->byte_size <= s1) {
                    found_si = (int32_t)si;
                    break;
                }
            }
            if (found_si < 0) { vrc = -28; break; }
            matched_slab[i] = found_si;
        }
        matched_td[i] = td;
    }

    if (vrc != 0) {
        if (verbose) {
            fprintf(stderr, "[q4-npu] dense_overlay: fail-closed validation error %d on '%s'\n",
                    vrc, q4sc_path);
        }
        free(matched_td); free(matched_slab); close(dfd); free(entries);
        return vrc;
    }

    /* Pass 2: Stream pread directly into resident dense slab(s) (+0 B permanent RAM) + SHA-256 */
    uint8_t *scratch = apply_live ? NULL : (uint8_t *)malloc(65536u);
    bool *touched = apply_live ? (bool *)calloc(n_slabs, sizeof(bool)) : NULL;
    if ((!apply_live && !scratch) || (apply_live && !touched)) {
        free(scratch); free(touched);
        free(matched_td); free(matched_slab); close(dfd); free(entries);
        return -3;
    }

    q4_sha256_ctx_t agg_sha;
    q4_sha256_init(&agg_sha);
    uint64_t total_streamed = 0ULL;

    for (uint32_t i = 0u; i < n_entries; i++) {
        const q4_sc_entry_t *e = &entries[i];
        const q4_tensor_desc_t *td = matched_td[i];
        uint8_t tag[16];
        uint32_t t_l = (uint32_t)td->layer_id;
        uint32_t t_i = (uint32_t)td->tensor_id;
        uint64_t t_n = (uint64_t)e->nbytes;
        memcpy(tag + 0, &t_l, 4u);
        memcpy(tag + 4, &t_i, 4u);
        memcpy(tag + 8, &t_n, 8u);
        q4_sha256_update(&agg_sha, tag, sizeof(tag));

        q4_sha256_ctx_t entry_sha;
        if (e->has_sha256) q4_sha256_init(&entry_sha);

        uint8_t *dst_ptr = NULL;
        if (apply_live) {
            int32_t si = matched_slab[i];
            dst_ptr = slabs[si].host_ptr + (size_t)(td->file_offset - slabs[si].file_base_off);
            touched[si] = true;
        }

        uint64_t rem = (uint64_t)e->nbytes;
        uint64_t pos = 0ULL;
        while (rem > 0ULL) {
            size_t chunk = (rem > 65536ULL) ? 65536u : (size_t)rem;
            uint8_t *buf = apply_live ? (dst_ptr + (size_t)pos) : scratch;
            if (sc_pread_all(dfd, (uint64_t)e->offset + pos, buf, chunk) != 0) {
                vrc = -29;
                break;
            }
            q4_sha256_update(&agg_sha, buf, chunk);
            if (e->has_sha256) q4_sha256_update(&entry_sha, buf, chunk);
            pos += (uint64_t)chunk;
            rem -= (uint64_t)chunk;
        }
        if (vrc != 0) break;

        if (e->has_sha256) {
            uint8_t edig[32];
            char ehex[65];
            q4_sha256_final(&entry_sha, edig);
            sc_digest_to_hex(edig, ehex);
            if (strcasecmp(ehex, e->sha256_hex) != 0) {
                vrc = -30;
                break;
            }
        }
        total_streamed += (uint64_t)e->nbytes;
    }

    if (vrc == 0 && apply_live && !no_dmabuf_sync) {
        for (uint32_t si = 0u; si < n_slabs; si++) {
            if (touched[si] && slabs[si].dmabuf_fd >= 0) {
                dmabuf_sync_dir(slabs[si].dmabuf_fd, true);
            }
        }
    }

    if (vrc == 0) {
        if (out_sha256) q4_sha256_final(&agg_sha, out_sha256);
        if (out_applied_count) *out_applied_count = n_entries;
        if (verbose) {
            fprintf(stderr, "[q4-npu] dense_overlay: applied %u tensors (%.2f MiB, +0 B RAM) from '%s'\n",
                    n_entries, (double)total_streamed / 1048576.0, q4sc_path);
        }
    } else if (verbose) {
        fprintf(stderr, "[q4-npu] dense_overlay: stream/hash error %d on '%s'\n", vrc, q4sc_path);
    }

    free(scratch);
    free(touched);
    free(matched_td);
    free(matched_slab);
    close(dfd);
    free(entries);
    return vrc;
}

/* ---- Shared IO_SCRATCH sub-offsets (128B-aligned, shared host <-> DSP) ---- */
typedef struct q4_io_layout {
    size_t tokens_off;      /* uint32_t[Q4_LIVE_MAX_BATCH_K] */
    size_t pos_3d_off;      /* #260: int32_t[Q4_LIVE_MAX_BATCH_K * 3] for MROPE_3D */
    size_t embd_in_off;     /* float[Q4_LIVE_MAX_BATCH_K * 2048] */
    size_t ple_emb_off;     /* float[Q4_LIVE_MAX_BATCH_K * 2048] */
    size_t hidden_out_off;  /* float[Q4_LIVE_MAX_BATCH_K * 2048] */
    size_t top16_ids_off;   /* uint32_t[Q4_MAX_DRAFT_K * 16] */
    size_t top16_vals_off;  /* float[Q4_MAX_DRAFT_K * 16] */
    size_t out_tokens_off;  /* uint32_t[Q4_LIVE_MAX_BATCH_K] */
    size_t logits_out_off;  /* float[Q4_MAX_DRAFT_K * vocab] */
    size_t cpu_x_moe_off;   /* float[32*2048 + 256*32] (Path-3 offload x_in + router weights) */
    size_t cpu_y_out_off;   /* float[32*2048] (Path-3 offload weighted partial sum) */
    size_t residual_io_off; /* float[Q4_LIVE_MAX_BATCH_K * 8192] (v3.7/arm13 layer-major R in/out) */
    size_t dump_off;        /* uint8_t[256 KiB] */
    size_t total_bytes;
} q4_io_layout_t;

__attribute__((unused)) static void compute_io_layout(uint32_t vocab, q4_io_layout_t *lo) {
    memset(lo, 0, sizeof(*lo));
    size_t off = 0;
    lo->tokens_off     = off; off = (size_t)q4_align_up_u64(off + Q4_LIVE_MAX_BATCH_K * sizeof(uint32_t), 128u);
    lo->pos_3d_off     = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_LIVE_MAX_BATCH_K * 3u * sizeof(int32_t), 128u);
    lo->embd_in_off    = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_LIVE_MAX_BATCH_K * Q4_HIDDEN_SIZE * sizeof(float), 128u);
    lo->ple_emb_off    = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_LIVE_MAX_BATCH_K * Q4_PLE_TOTAL_DIM * sizeof(float), 128u);
    lo->hidden_out_off = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_LIVE_MAX_BATCH_K * Q4_HIDDEN_SIZE * sizeof(float), 128u);
    lo->top16_ids_off  = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_MAX_VERIFY_K * 16u * sizeof(uint32_t), 128u);
    lo->top16_vals_off = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_MAX_VERIFY_K * 16u * sizeof(float), 128u);
    lo->out_tokens_off = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_LIVE_MAX_BATCH_K * sizeof(uint32_t), 128u);
    lo->logits_out_off = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_MAX_VERIFY_K * (size_t)vocab * sizeof(float), 128u);
    lo->cpu_x_moe_off  = off; off = (size_t)q4_align_up_u64(off + ((size_t)Q4_LIVE_MAX_BATCH_K * Q4_HIDDEN_SIZE + (size_t)Q4_MAX_MISSES_PER_LAYER * Q4_LIVE_MAX_BATCH_K) * sizeof(float), 128u);
    lo->cpu_y_out_off   = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_LIVE_MAX_BATCH_K * Q4_HIDDEN_SIZE * sizeof(float), 128u);
    lo->residual_io_off = off; off = (size_t)q4_align_up_u64(off + (size_t)Q4_LIVE_MAX_BATCH_K * (size_t)Q4_HC_STREAMS * Q4_HIDDEN_SIZE * sizeof(float), 128u);
    lo->dump_off        = off; off = (size_t)q4_align_up_u64(off + 256u * 1024u, 4096u);
    lo->total_bytes    = off;
}

q4_tier2_mode_t q4_select_default_tier2_mode(bool explicit_mode, q4_tier2_mode_t requested,
                                             bool has_trellis32) {
    if (explicit_mode) return requested;
    /* #241/#245/#294: dma40 is 3.4-4.6x faster than hybrid-cpu/trio on TRELLIS32 FNT-i8
     * and native for FITQ32 v4 packs; keep hybrid-cpu default on TILE32 v1/v2 packs!
     * (dma40 auto-falls back if ext VA unavailable.) */
    return has_trellis32 ? Q4_T2_DMA40 : requested;
}

bool q4_arch_is_supported_npu(uint32_t arch_ver) {
    if (arch_ver == 0u) return true; /* unknown ARCH_VER: defer to HVX/probe fallback */
    if (arch_ver < 100u) {
        /* Plain decimal Hexagon arch revision (e.g. 73, 75, 79, 81, 83, 85) */
        return (arch_ver == 79u || arch_ver >= 81u);
    }
    /* FastRPC BCD/hex ARCH_VER (e.g. 0x73/0x8073, 0x75/0x8075, 0x79/0x8079, 0x81/0x8081, 0x8083, 0x8085) */
    const uint32_t lo = arch_ver & 0xFFu;
    return (lo == 0x79u || lo >= 0x81u);
}

bool q4_arch_is_v79(uint32_t arch_ver, uint32_t hvx_128b_units) {
    if (arch_ver == 0u) return (hvx_128b_units == 6u);
    if (arch_ver < 100u) return (arch_ver == 79u);
    return ((arch_ver & 0xFFu) == 0x79u);
}

uint32_t q4_arch_canonical_ver(uint32_t arch_ver, bool is_v79) {
    if (is_v79) return 0x8079u;
    if (arch_ver == 0u) return 0x8081u;
    if (arch_ver < 100u) {
        const uint32_t bcd = ((arch_ver / 10u) << 4u) | (arch_ver % 10u);
        return 0x8000u | (bcd & 0xFFu);
    }
    return 0x8000u | (arch_ver & 0xFFu);
}

void q4_arch_format_backend(uint32_t arch_ver, bool is_v79, char *out, size_t cap) {
    if (!out || cap == 0u) return;
    const uint32_t cv = q4_arch_canonical_ver(arch_ver, is_v79);
    snprintf(out, cap, "hexagon-v%02x", cv & 0xFFu);
}

q4_tier2_mode_t q4_select_default_tier2_mode_arch(bool explicit_mode, q4_tier2_mode_t requested,
                                                  bool has_trellis32, bool is_v79) {
    if (is_v79) {
        /* #549 P0-1: SM8750 (Hexagon v79) stays inside 32-bit ~3.5 GiB VA cap — NEVER auto-select
         * or attempt dma40 / EXT_VA40 on v79; fall back cleanly to hybrid-cpu (or honor copy/trio). */
        if (explicit_mode && requested != Q4_T2_DMA40) return requested;
        return Q4_T2_HYBRID_CPU;
    }
    return q4_select_default_tier2_mode(explicit_mode, requested, has_trellis32);
}

bool q4_cpl_extract_greedy_inline(const q4_cpl_t *cpl,
                                  uint32_t out_rows,
                                  uint32_t vocab,
                                  int32_t *out_toks) {
    if (!cpl || !out_toks || out_rows == 0u || out_rows > 8u || vocab == 0u) return false;
    if ((cpl->flags & Q4_CPL_FLAG_GREEDY_INLINE) == 0u) return false;
    for (uint32_t r = 0u; r < out_rows; r++) {
        if (cpl->greedy_toks[r] >= vocab) return false;
    }
    for (uint32_t r = 0u; r < out_rows; r++) {
        out_toks[r] = (int32_t)cpl->greedy_toks[r];
    }
    return true;
}

const char *q4_tier2_mode_to_str(q4_tier2_mode_t m) {
    if (m == Q4_T2_COPY)  return "copy";
    if (m == Q4_T2_DMA40) return "dma40";
    if (m == Q4_T2_TRIO)  return "trio";
    return "hybrid-cpu";
}

bool q4_tier2_mode_from_str(const char *s, q4_tier2_mode_t *out) {
    if (!s || !out) return false;
    if (strcmp(s, "hybrid-cpu") == 0 || strcmp(s, "hybrid") == 0 || strcmp(s, "cpu") == 0) {
        *out = Q4_T2_HYBRID_CPU; return true;
    }
    if (strcmp(s, "copy") == 0 || strcmp(s, "udma") == 0) {
        *out = Q4_T2_COPY; return true;
    }
    if (strcmp(s, "dma40") == 0 || strcmp(s, "ext40") == 0 || strcmp(s, "va40") == 0) {
        *out = Q4_T2_DMA40; return true;
    }
    if (strcmp(s, "trio") == 0 || strcmp(s, "triple") == 0 || strcmp(s, "gpu") == 0) {
        *out = Q4_T2_TRIO; return true;
    }
    return false;
}

const char *q4_qos_mode_to_str(uint32_t qos_mode) {
    switch (qos_mode) {
        case Q4_FASTRPC_QOS_DISABLE:  return "disable";
        case Q4_FASTRPC_QOS_PM:       return "pm";
        case Q4_FASTRPC_QOS_ADAPTIVE: return "adaptive";
        case Q4_FASTRPC_QOS_POLL:
        default:                      return "poll";
    }
}

bool q4_qos_mode_from_str(const char *s, uint32_t *out_mode) {
    if (!s || !out_mode) return false;
    if (strcasecmp(s, "disable") == 0 || strcasecmp(s, "off") == 0 || strcmp(s, "0") == 0) {
        *out_mode = Q4_FASTRPC_QOS_DISABLE; return true;
    }
    if (strcasecmp(s, "pm") == 0 || strcmp(s, "1") == 0) {
        *out_mode = Q4_FASTRPC_QOS_PM; return true;
    }
    if (strcasecmp(s, "adaptive") == 0 || strcmp(s, "2") == 0) {
        *out_mode = Q4_FASTRPC_QOS_ADAPTIVE; return true;
    }
    if (strcasecmp(s, "poll") == 0 || strcmp(s, "3") == 0) {
        *out_mode = Q4_FASTRPC_QOS_POLL; return true;
    }
    return false;
}

const char *q4_prefill_mode_to_str(q4_prefill_mode_t m) {
    return (m == Q4_PREFILL_TWO_PASS) ? "two-pass" : "chunked";
}

bool q4_prefill_mode_from_str(const char *s, q4_prefill_mode_t *out) {
    if (!s || !out) return false;
    if (strcasecmp(s, "chunked") == 0 || strcasecmp(s, "default") == 0) {
        *out = Q4_PREFILL_CHUNKED; return true;
    }
    if (strcasecmp(s, "two-pass") == 0 || strcasecmp(s, "two_pass") == 0 || strcasecmp(s, "twopass") == 0) {
        *out = Q4_PREFILL_TWO_PASS; return true;
    }
    return false;
}

bool q4_k_super_is_valid(uint32_t k_super) {
    return (k_super == Q4_TWO_PASS_KSUPER_512 ||
            k_super == Q4_TWO_PASS_KSUPER_1024 ||
            k_super == Q4_TWO_PASS_KSUPER_2048);
}

uint32_t q4_two_pass_resolve_default_k_super(double mem_total_mb) {
    return (mem_total_mb >= Q4_TWO_PASS_AUTO_K2048_MIN_TOTAL_MIB)
         ? Q4_TWO_PASS_KSUPER_2048
         : Q4_TWO_PASS_KSUPER_1024;
}

uint32_t q4_two_pass_resolve_effective_k_super(uint32_t requested_k_super,
                                               uint32_t dsp_caps,
                                               bool require_dsp_cap) {
    uint32_t ks = q4_k_super_is_valid(requested_k_super)
                ? requested_k_super : Q4_TWO_PASS_KSUPER_DEFAULT;
    if (ks == Q4_TWO_PASS_KSUPER_2048 && require_dsp_cap &&
        (dsp_caps & Q4_DSP_CAP_TWO_PASS_K2048) == 0u) {
        return Q4_TWO_PASS_KSUPER_1024;
    }
    return ks;
}

uint32_t q4_two_pass_resolve_auto_k_super(uint32_t requested_k_super,
                                          double   mem_total_mb,
                                          uint32_t dsp_caps,
                                          bool     require_dsp_cap) {
    uint32_t req = q4_k_super_is_valid(requested_k_super)
                 ? requested_k_super
                 : q4_two_pass_resolve_default_k_super(mem_total_mb);
    return q4_two_pass_resolve_effective_k_super(req, dsp_caps, require_dsp_cap);
}

/* ---- #722: Android v0.4.0 zero-JNI-break env-var parsers ---- */
char *q4_parse_state_cache_dir_env(const char *env_val) {
    if (!env_val) return NULL;
    const char *s = env_val;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t len = strlen(s);
    while (len > 0u && (s[len - 1u] == ' ' || s[len - 1u] == '\t' ||
                        s[len - 1u] == '\r' || s[len - 1u] == '\n')) {
        len--;
    }
    if (len == 0u) return NULL;
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    memcpy(out, s, len);
    out[len] = '\0';
    return out;
}

uint32_t q4_parse_state_cache_max_mb_env(const char *env_val, uint32_t default_mb) {
    uint32_t def = default_mb ? default_mb : Q4_STATE_CACHE_DEF_MB;
    if (def < Q4_STATE_CACHE_MIN_MB) def = Q4_STATE_CACHE_MIN_MB;
    if (def > Q4_STATE_CACHE_MAX_MB) def = Q4_STATE_CACHE_MAX_MB;
    if (!env_val) return def;
    const char *s = env_val;
    while (*s == ' ' || *s == '\t') s++;
    if (!*s || *s == '-') return def;
    char *endp = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &endp, 10);
    if (!endp || endp == s) return def;
    while (*endp == ' ' || *endp == '\t') endp++;
    if (*endp != '\0') return def;
    if (errno == ERANGE || v > (unsigned long)Q4_STATE_CACHE_MAX_MB) {
        return Q4_STATE_CACHE_MAX_MB;
    }
    if (v < (unsigned long)Q4_STATE_CACHE_MIN_MB) {
        return Q4_STATE_CACHE_MIN_MB;
    }
    return (uint32_t)v;
}

q4_prefill_mode_t q4_parse_prefill_mode_env(const char *env_val) {
    if (!env_val) return Q4_PREFILL_CHUNKED;
    const char *s = env_val;
    while (*s == ' ' || *s == '\t') s++;
    size_t len = strlen(s);
    while (len > 0u && (s[len - 1u] == ' ' || s[len - 1u] == '\t' ||
                        s[len - 1u] == '\r' || s[len - 1u] == '\n')) {
        len--;
    }
    if (len == 0u || len >= 32u) return Q4_PREFILL_CHUNKED;
    char buf[32];
    memcpy(buf, s, len);
    buf[len] = '\0';
    q4_prefill_mode_t mode = Q4_PREFILL_CHUNKED;
    if (q4_prefill_mode_from_str(buf, &mode)) return mode;
    return Q4_PREFILL_CHUNKED;
}

uint32_t q4_parse_k_super_env(const char *env_val, uint32_t default_k_super) {
    uint32_t def = (default_k_super == 0u || q4_k_super_is_valid(default_k_super))
                 ? default_k_super : Q4_TWO_PASS_KSUPER_DEFAULT;
    if (!env_val) return def;
    const char *s = env_val;
    while (*s == ' ' || *s == '\t') s++;
    if (!*s || *s == '-') return def;
    char *endp = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &endp, 10);
    if (errno == ERANGE || !endp || endp == s) return def;
    while (*endp == ' ' || *endp == '\t') endp++;
    if (*endp != '\0') return def;
    return q4_k_super_is_valid((uint32_t)v) ? (uint32_t)v : def;
}

void q4_resolve_jni_prefill_env(const char *mode_env,
                                const char *k_super_env,
                                const char *gpu_share_env,
                                uint32_t default_gpu_share,
                                q4_prefill_mode_t *out_mode,
                                uint32_t *out_k_super,
                                uint32_t *out_gpu_share) {
    q4_prefill_mode_t mode = q4_parse_prefill_mode_env(mode_env);
    uint32_t ks            = q4_parse_k_super_env(k_super_env, 0u); /* #900: 0 = auto (2048 >=13GiB / 1024 12GB) */
    uint32_t gshare        = (mode == Q4_PREFILL_TWO_PASS)
                           ? 0u
                           : q4_parse_prefill_gpu_share_env(gpu_share_env, default_gpu_share);
    if (out_mode)      *out_mode      = mode;
    if (out_k_super)   *out_k_super   = ks;
    if (out_gpu_share) *out_gpu_share = gshare;
}

/* ============================================================================
 * Wave-13B (v0.8.0): Host Layer-Major Two-Pass K_super=512/1024 Core Primitives
 * ============================================================================ */
int q4_two_pass_compute_layout(uint32_t k_super, uint32_t top_k, q4_two_pass_layout_t *out) {
    if (!out || !q4_k_super_is_valid(k_super)) return -1;
    uint32_t tk = (top_k == 0u) ? Q4_TOP_K_EXPERTS : top_k;
    if (tk < 1u || tk > Q4_MOE_MAX_TOP_K) return -1;

    memset(out, 0, sizeof(*out));
    out->k_super            = k_super;
    out->top_k              = tk;
    out->r_row_floats       = (uint32_t)(Q4_HC_STREAMS * Q4_HIDDEN_SIZE); /* 8192 */
    out->r_row_stride_bytes = out->r_row_floats * (uint32_t)sizeof(float); /* 32,768 B */

    uint64_t off = 0ULL;
    out->r_all_off            = (size_t)off;
    out->r_all_bytes          = (size_t)k_super * (size_t)out->r_row_stride_bytes;
    off                       = q4_align_up_u64(off + (uint64_t)out->r_all_bytes, 128ULL);

    out->x_moe_off            = (size_t)off;
    out->x_moe_bytes          = (size_t)k_super * (size_t)Q4_HIDDEN_SIZE * sizeof(float);
    off                       = q4_align_up_u64(off + (uint64_t)out->x_moe_bytes, 128ULL);

    /* Wave-13C Section 2.3: dense_io_main ([k_super, 10304]) placed IMMEDIATELY contiguous
     * with y_routed ([k_super, 2048]) so combined dense_io spans [k_super, 12352] FP32
     * (24.125 / 48.250 MiB) with 0 B gap & 0 phase overlap (A1..A2 vs B..E)! */
    out->dense_io_off         = (size_t)off;
    out->o_gated_off          = (size_t)off; /* In-place o_gated[k_super, 4096] at dense_io base */
    out->dense_io_main_bytes  = (size_t)k_super * (size_t)Q4_TWO_PASS_DENSE_MAIN_FLOATS * sizeof(float);
    off                      += (uint64_t)out->dense_io_main_bytes; /* Exact 4096 B multiple! */

    out->y_routed_off         = (size_t)off;
    out->y_routed_bytes       = (size_t)k_super * (size_t)Q4_HIDDEN_SIZE * sizeof(float);
    out->dense_io_total_bytes = out->dense_io_main_bytes + out->y_routed_bytes;
    off                       = q4_align_up_u64(off + (uint64_t)out->y_routed_bytes, 128ULL);

    out->h_post_attn_off      = (size_t)off;
    out->h_post_attn_bytes    = (size_t)k_super * (size_t)Q4_HC_STREAMS * sizeof(float);
    off                       = q4_align_up_u64(off + (uint64_t)out->h_post_attn_bytes, 128ULL);

    out->router_idx_off       = (size_t)off;
    out->router_idx_bytes     = (size_t)k_super * (size_t)tk * sizeof(uint16_t);
    off                       = q4_align_up_u64(off + (uint64_t)out->router_idx_bytes, 128ULL);

    out->router_w_off         = (size_t)off;
    out->router_w_bytes       = (size_t)k_super * (size_t)tk * sizeof(float);
    off                       = q4_align_up_u64(off + (uint64_t)out->router_w_bytes, 128ULL);

    out->h_post_mlp_off       = (size_t)off;
    out->h_post_mlp_bytes     = (size_t)k_super * (size_t)Q4_HC_STREAMS * sizeof(float);
    off                       = q4_align_up_u64(off + (uint64_t)out->h_post_mlp_bytes, 128ULL);

    out->csr_offsets_off      = (size_t)off;
    out->csr_offsets_bytes    = (size_t)(Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t);
    off                       = q4_align_up_u64(off + (uint64_t)out->csr_offsets_bytes, 128ULL);

    out->csr_tok_idx_off      = (size_t)off;
    out->csr_tok_idx_bytes    = (size_t)k_super * (size_t)tk * sizeof(uint16_t);
    off                       = q4_align_up_u64(off + (uint64_t)out->csr_tok_idx_bytes, 128ULL);

    out->csr_weights_off      = (size_t)off;
    out->csr_weights_bytes    = (size_t)k_super * (size_t)tk * sizeof(float);
    off                       = q4_align_up_u64(off + (uint64_t)out->csr_weights_bytes, 4096ULL);

    if (off > Q4_TWO_PASS_MAX_BUF_BYTES) return -1;
    out->total_bytes = (size_t)off;

    /* #811/#864: Dedicated <=512 KiB fast-sync control slab holding ONLY host-touched router_idx/w + CSR */
    uint64_t coff = 0ULL;
    out->ctrl_router_idx_off  = (size_t)coff;
    coff                      = q4_align_up_u64(coff + (uint64_t)out->router_idx_bytes, 128ULL);
    out->ctrl_router_w_off    = (size_t)coff;
    coff                      = q4_align_up_u64(coff + (uint64_t)out->router_w_bytes, 128ULL);
    out->ctrl_csr_offsets_off = (size_t)coff;
    coff                      = q4_align_up_u64(coff + (uint64_t)out->csr_offsets_bytes, 128ULL);
    out->ctrl_csr_tok_idx_off = (size_t)coff;
    coff                      = q4_align_up_u64(coff + (uint64_t)out->csr_tok_idx_bytes, 128ULL);
    out->ctrl_csr_weights_off = (size_t)coff;
    coff                      = q4_align_up_u64(coff + (uint64_t)out->csr_weights_bytes, 4096ULL);
    if (coff > Q4_TWO_PASS_CTRL_MAX_BYTES) return -1;
    out->ctrl_total_bytes     = (size_t)coff;
    return 0;
}

static inline bool tp_has_ctrl_va(const q4_two_pass_arena_t *arena) {
    return arena && arena->ctrl_base_ptr != NULL && arena->ctrl_dsp_vaddr != 0ULL;
}

static void two_pass_arena_bind_ptrs(q4_two_pass_arena_t *arena) {
    if (!arena || !arena->base_ptr) return;
    arena->r_all         = (float    *)(arena->base_ptr + arena->layout.r_all_off);
    arena->x_moe         = (float    *)(arena->base_ptr + arena->layout.x_moe_off);
    arena->dense_io      = (float    *)(arena->base_ptr + arena->layout.dense_io_off);
    arena->y_routed      = (float    *)(arena->base_ptr + arena->layout.y_routed_off);
    arena->h_post_attn   = (float    *)(arena->base_ptr + arena->layout.h_post_attn_off);
    arena->h_post_mlp    = (float    *)(arena->base_ptr + arena->layout.h_post_mlp_off);
    if (tp_has_ctrl_va(arena)) {
        arena->router_idx  = (uint16_t *)(arena->ctrl_base_ptr + arena->layout.ctrl_router_idx_off);
        arena->router_w    = (float    *)(arena->ctrl_base_ptr + arena->layout.ctrl_router_w_off);
        arena->csr_offsets = (uint32_t *)(arena->ctrl_base_ptr + arena->layout.ctrl_csr_offsets_off);
        arena->csr_tok_idx = (uint16_t *)(arena->ctrl_base_ptr + arena->layout.ctrl_csr_tok_idx_off);
        arena->csr_weights = (float    *)(arena->ctrl_base_ptr + arena->layout.ctrl_csr_weights_off);
    } else {
        arena->router_idx  = (uint16_t *)(arena->base_ptr + arena->layout.router_idx_off);
        arena->router_w    = (float    *)(arena->base_ptr + arena->layout.router_w_off);
        arena->csr_offsets = (uint32_t *)(arena->base_ptr + arena->layout.csr_offsets_off);
        arena->csr_tok_idx = (uint16_t *)(arena->base_ptr + arena->layout.csr_tok_idx_off);
        arena->csr_weights = (float    *)(arena->base_ptr + arena->layout.csr_weights_off);
    }
    arena->csr_cap_pairs = arena->layout.k_super * arena->layout.top_k;
}

int q4_two_pass_arena_attach_ctrl(q4_two_pass_arena_t *arena, uint8_t *ctrl_ptr,
                                  uint64_t ctrl_dsp_vaddr, int32_t ctrl_fd, bool is_rpcmem) {
    if (!arena || !arena->base_ptr || !ctrl_ptr || ctrl_dsp_vaddr == 0ULL) return -1;
    if (arena->layout.ctrl_total_bytes == 0u ||
        arena->layout.ctrl_total_bytes > (size_t)Q4_TWO_PASS_CTRL_MAX_BYTES) return -1;
    arena->ctrl_base_ptr  = ctrl_ptr;
    arena->ctrl_dsp_vaddr = ctrl_dsp_vaddr;
    arena->ctrl_dmabuf_fd = ctrl_fd;
    arena->ctrl_is_rpcmem = is_rpcmem;
    two_pass_arena_bind_ptrs(arena);
    return 0;
}

int q4_two_pass_arena_init_ctrl_host(q4_two_pass_arena_t *arena) {
    if (!arena || !arena->base_ptr || arena->ctrl_base_ptr != NULL) return -1;
    if (arena->layout.ctrl_total_bytes == 0u ||
        arena->layout.ctrl_total_bytes > (size_t)Q4_TWO_PASS_CTRL_MAX_BYTES) return -1;
    void *cp = NULL;
    if (posix_memalign(&cp, 4096u, arena->layout.ctrl_total_bytes) != 0 || !cp) return -1;
    memset(cp, 0, arena->layout.ctrl_total_bytes);
    return q4_two_pass_arena_attach_ctrl(arena, (uint8_t *)cp, (uint64_t)(uintptr_t)cp, -1, false);
}

int q4_two_pass_arena_init_host(q4_two_pass_arena_t *arena, uint32_t k_super, uint32_t top_k) {
    if (!arena) return -1;
    memset(arena, 0, sizeof(*arena));
    arena->dmabuf_fd      = -1;
    arena->ctrl_dmabuf_fd = -1;
    if (q4_two_pass_compute_layout(k_super, top_k, &arena->layout) != 0) return -1;

    void *p = NULL;
    if (posix_memalign(&p, 4096u, arena->layout.total_bytes) != 0 || !p) {
        memset(arena, 0, sizeof(*arena));
        arena->dmabuf_fd      = -1;
        arena->ctrl_dmabuf_fd = -1;
        return -1;
    }
    memset(p, 0, arena->layout.total_bytes);

    arena->base_ptr  = (uint8_t *)p;
    arena->dsp_vaddr = (uint64_t)(uintptr_t)p;
    two_pass_arena_bind_ptrs(arena);
    return 0;
}

void q4_two_pass_arena_free_host(q4_two_pass_arena_t *arena) {
    if (!arena) return;
    free(arena->ctrl_base_ptr);
    free(arena->base_ptr);
    memset(arena, 0, sizeof(*arena));
    arena->dmabuf_fd      = -1;
    arena->ctrl_dmabuf_fd = -1;
}

uint32_t q4_two_pass_plan_super_chunks(uint32_t total_tok, uint32_t k_super,
                                       uint32_t *out_super_lens, uint32_t max_supers) {
    if (total_tok == 0u || !q4_k_super_is_valid(k_super)) return 0u;
    uint32_t n = 0u, rem = total_tok;
    while (rem > 0u) {
        uint32_t take = (rem > k_super) ? k_super : rem;
        if (out_super_lens && n < max_supers) {
            out_super_lens[n] = take;
        }
        rem -= take;
        n++;
    }
    return n;
}

uint32_t q4_two_pass_plan_sub_chunks(uint32_t super_tok, uint32_t sub_chunk_max,
                                     uint32_t *out_sub_lens, uint32_t max_subs) {
    if (super_tok == 0u) return 0u;
    uint32_t step = (sub_chunk_max == 0u || sub_chunk_max > Q4_TWO_PASS_SUB_CHUNK_MAX)
                  ? Q4_TWO_PASS_SUB_CHUNK_MAX : sub_chunk_max;
    uint32_t n = 0u, rem = super_tok;
    while (rem > 0u) {
        uint32_t take = (rem > step) ? step : rem;
        if (out_sub_lens && n < max_subs) {
            out_sub_lens[n] = take;
        }
        rem -= take;
        n++;
    }
    return n;
}

int q4_two_pass_build_csr(const uint16_t *router_idx, const float *router_w,
                          uint32_t k_tok, uint32_t top_k, uint32_t n_experts,
                          uint16_t *csr_tok_buf, float *csr_w_buf,
                          q4_two_pass_csr_t *out) {
    if (!router_idx || !router_w || !csr_tok_buf || !csr_w_buf || !out) return -1;
    if (k_tok == 0u || k_tok > 65535u || top_k == 0u || top_k > Q4_MOE_MAX_TOP_K) return -1;
    if (n_experts == 0u || n_experts > Q4_NUM_EXPERTS) return -1;

    memset(out, 0, sizeof(*out));
    out->k_tok     = k_tok;
    out->top_k     = top_k;
    out->n_experts = n_experts;
    out->tok_idx   = csr_tok_buf;
    out->weights   = csr_w_buf;

    uint32_t counts[Q4_NUM_EXPERTS];
    memset(counts, 0, sizeof(counts));
    const uint32_t total_pairs = k_tok * top_k;
    for (uint32_t p = 0u; p < total_pairs; p++) {
        uint16_t e = router_idx[p];
        if ((uint32_t)e >= n_experts) return -1;
        counts[e]++;
    }

    uint32_t cursor[Q4_NUM_EXPERTS];
    uint32_t run = 0u;
    uint32_t n_active = 0u, n_hmx = 0u, hmx_pairs = 0u;
    for (uint32_t e = 0u; e < n_experts; e++) {
        out->off[e] = run;
        cursor[e]   = run;
        uint32_t c  = counts[e];
        if (c > 0u) {
            n_active++;
            if (c >= Q4_TWO_PASS_HMX_MIN_M) {
                n_hmx++;
                hmx_pairs += c;
            }
        }
        run += c;
    }
    out->off[n_experts] = run;
    for (uint32_t e = n_experts + 1u; e <= Q4_NUM_EXPERTS; e++) {
        out->off[e] = run;
    }

    /* Scatter in ascending token order -> deterministic ascending (expert_id, tok_idx) */
    for (uint32_t t = 0u; t < k_tok; t++) {
        const uint32_t base = t * top_k;
        for (uint32_t r = 0u; r < top_k; r++) {
            uint16_t e   = router_idx[base + r];
            uint32_t dst = cursor[e]++;
            csr_tok_buf[dst] = (uint16_t)t;
            csr_w_buf[dst]   = router_w[base + r];
        }
    }

    out->n_active_experts = n_active;
    out->n_hmx_experts    = n_hmx;
    out->total_pairs      = total_pairs;
    out->hmx_pairs        = hmx_pairs;
    out->avg_m_per_expert = (n_active > 0u) ? ((double)total_pairs / (double)n_active) : 0.0;
    return 0;
}

int q4_two_pass_build_csr_single_tok(const uint16_t *router_idx, const float *router_w,
                                     uint32_t k_tok, uint32_t target_tok,
                                     uint32_t top_k, uint32_t n_experts,
                                     uint16_t *csr_tok_buf, float *csr_w_buf,
                                     q4_two_pass_csr_t *out) {
    if (!router_idx || !router_w || !csr_tok_buf || !csr_w_buf || !out) return -1;
    if (k_tok == 0u || k_tok > 65535u || target_tok >= k_tok) return -1;
    if (top_k == 0u || top_k > Q4_MOE_MAX_TOP_K) return -1;
    if (n_experts == 0u || n_experts > Q4_NUM_EXPERTS) return -1;

    memset(out, 0, sizeof(*out));
    out->k_tok     = k_tok;
    out->top_k     = top_k;
    out->n_experts = n_experts;
    out->tok_idx   = csr_tok_buf;
    out->weights   = csr_w_buf;

    uint32_t counts[Q4_NUM_EXPERTS];
    memset(counts, 0, sizeof(counts));
    const uint32_t base = target_tok * top_k;
    for (uint32_t r = 0u; r < top_k; r++) {
        uint16_t e = router_idx[base + r];
        if ((uint32_t)e >= n_experts) return -1;
        counts[e]++;
    }

    uint32_t cursor[Q4_NUM_EXPERTS];
    uint32_t run = 0u;
    uint32_t n_active = 0u, n_hmx = 0u, hmx_pairs = 0u;
    for (uint32_t e = 0u; e < n_experts; e++) {
        out->off[e] = run;
        cursor[e]   = run;
        uint32_t c  = counts[e];
        if (c > 0u) {
            n_active++;
            if (c >= Q4_TWO_PASS_HMX_MIN_M) {
                n_hmx++;
                hmx_pairs += c;
            }
        }
        run += c;
    }
    out->off[n_experts] = run;
    for (uint32_t e = n_experts + 1u; e <= Q4_NUM_EXPERTS; e++) {
        out->off[e] = run;
    }

    for (uint32_t r = 0u; r < top_k; r++) {
        uint16_t e   = router_idx[base + r];
        uint32_t dst = cursor[e]++;
        csr_tok_buf[dst] = (uint16_t)target_tok;
        csr_w_buf[dst]   = router_w[base + r];
    }

    out->n_active_experts = n_active;
    out->n_hmx_experts    = n_hmx;
    out->total_pairs      = top_k;
    out->hmx_pairs        = hmx_pairs;
    out->avg_m_per_expert = (n_active > 0u) ? ((double)top_k / (double)n_active) : 0.0;
    return 0;
}

q4_two_pass_l39_skip_mode_t q4_two_pass_resolve_l39_skip(uint32_t layer_id,
                                                         uint32_t n_layers,
                                                         bool     is_last_super,
                                                         uint32_t s_tok,
                                                         uint32_t super_pos,
                                                         uint32_t base_flags,
                                                         bool     disable_l39_skip,
                                                         bool     loop_active,
                                                         bool     has_l39_tap,
                                                         bool     save_r_trunk_last,
                                                         uint32_t mtp_start_pos) {
    if (n_layers == 0u || layer_id + 1u != n_layers || s_tok == 0u) {
        return Q4_TWO_PASS_L39_SKIP_OFF;
    }
    if (disable_l39_skip || loop_active || has_l39_tap) {
        return Q4_TWO_PASS_L39_SKIP_OFF;
    }
    if ((base_flags & Q4_STEP_FLAG_ALL_LOGITS) != 0u) {
        return Q4_TWO_PASS_L39_SKIP_OFF;
    }
    if (save_r_trunk_last) {
        /* MTP blk.40 catch-up reads post-L39 R_all[cu_start .. cu_end - 1]. Only allow
         * skipping dead L39 prefix MoE when this super-chunk needs zero prefix R_all rows. */
        const uint32_t cu_start = (mtp_start_pos > super_pos) ? (mtp_start_pos - super_pos) : 0u;
        const uint32_t cu_end   = is_last_super ? (s_tok - 1u) : s_tok;
        if (cu_start < cu_end) {
            return Q4_TWO_PASS_L39_SKIP_OFF;
        }
    }
    if (!is_last_super) {
        return Q4_TWO_PASS_L39_SKIP_ALL;
    }
    return (s_tok > 1u) ? Q4_TWO_PASS_L39_SKIP_LAST_TOK_ONLY : Q4_TWO_PASS_L39_SKIP_OFF;
}

/* ============================================================================
 * Engine v1.2.0 (#916): Pass B NPU || Adreno Vulkan CoopMat FP16 Co-Execution
 * ============================================================================ */
bool q4_parse_gpu_pass_b_env(const char *env_val) {
    if (!env_val || !env_val[0]) return false;
    return (strcmp(env_val, "1") == 0 ||
            strcasecmp(env_val, "true") == 0 ||
            strcasecmp(env_val, "on") == 0 ||
            strcasecmp(env_val, "yes") == 0);
}

bool q4_parse_gpu_pass_b_pingpong_env(const char *env_val) {
    /* v2.0 C6 (#1225/#1227): Ping-Pong Pass A || GPU Pass B defaults ON whenever --gpu-pass-b
     * is enabled; set HARMONY_GPU_PASS_B_PINGPONG=0/off/false/no to A/B against non-pipelined. */
    if (!env_val || !env_val[0]) return true;
    return !(strcmp(env_val, "0") == 0 ||
             strcasecmp(env_val, "false") == 0 ||
             strcasecmp(env_val, "off") == 0 ||
             strcasecmp(env_val, "no") == 0);
}

bool q4_parse_gdn_full_stok_env(const char *env_val) {
    /* v2.0 G2 (#1279/#1288): Full-s_tok causal GDN defaults ON whenever DSP advertises
     * Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK (1u<<18); set Q4_GDN_FULL_STOK=0/off/false/no to A/B. */
    if (!env_val || !env_val[0]) return true;
    return !(strcmp(env_val, "0") == 0 ||
             strcasecmp(env_val, "false") == 0 ||
             strcasecmp(env_val, "off") == 0 ||
             strcasecmp(env_val, "no") == 0);
}

bool q4_parse_qsa_full_stok_env(const char *env_val) {
    /* v2.0 Q1 (#1298/#1300): Full-s_tok causal QSA defaults ON whenever DSP advertises
     * Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK (1u<<19) on 1D text turns; Q4_QSA_FULL_STOK=0 to A/B. */
    if (!env_val || !env_val[0]) return true;
    return !(strcmp(env_val, "0") == 0 ||
             strcasecmp(env_val, "false") == 0 ||
             strcasecmp(env_val, "off") == 0 ||
             strcasecmp(env_val, "no") == 0);
}

bool q4_two_pass_plan_pingpong_halves(uint32_t s_tok, uint32_t k_super,
                                      uint32_t *out_h0, uint32_t *out_h1) {
    if (out_h0) *out_h0 = 0u;
    if (out_h1) *out_h1 = 0u;
    if (!q4_k_super_is_valid(k_super) || s_tok < 512u || s_tok > k_super) return false;
    const uint32_t half_cap = k_super / 2u;
    /* Align h0 to 64 tokens (GDN WY C=64 & HMX tile friendly) while keeping both halves <= k_super/2 */
    uint32_t h0 = (s_tok / 2u) & ~63u;
    if (h0 == 0u) h0 = s_tok / 2u;
    if (h0 > half_cap) h0 = half_cap;
    uint32_t h1 = s_tok - h0;
    if (h1 > half_cap) {
        h0 = s_tok - half_cap;
        h1 = half_cap;
    }
    if (h0 == 0u || h1 == 0u || h0 > half_cap || h1 > half_cap) return false;
    if (out_h0) *out_h0 = h0;
    if (out_h1) *out_h1 = h1;
    return true;
}

size_t q4_two_pass_pingpong_ygpu_rel_off(const q4_two_pass_layout_t *lo,
                                         uint32_t max_half_tok,
                                         bool ygpu_aliases_dense_io) {
    if (!ygpu_aliases_dense_io || !lo || max_half_tok == 0u) return 0u;
    /* When y_gpu aliases arena->dense_io_off:
     *   Pass A of a half <= k_super/2 uses at most [dense_io_off .. +max_half_tok*12352*4)
     *   (<= 48.25 MiB @ k_super=2048). Placing y_gpu at the tail of dense_io_main
     *   ([dense_io_main_bytes - half_ygpu .. dense_io_main_bytes) = [72.50 .. 80.50 MiB))
     *   guarantees >= 6..24 MiB headroom above Pass A and 0 overlap with y_routed! */
    const size_t y_half_b = (size_t)q4_align_up_u64(
        (uint64_t)max_half_tok * (uint64_t)Q4_HIDDEN_SIZE * sizeof(float), 4096ULL);
    const size_t pa_max_b = (size_t)max_half_tok *
                            ((size_t)Q4_TWO_PASS_DENSE_MAIN_FLOATS + (size_t)Q4_HIDDEN_SIZE) *
                            sizeof(float);
    if (lo->dense_io_main_bytes < y_half_b || lo->dense_io_main_bytes - y_half_b < pa_max_b) {
        return 0u;
    }
    return lo->dense_io_main_bytes - y_half_b;
}

uint64_t q4_pc_slot_compute_total_bytes(uint32_t gdn_s_b, uint32_t gdn_conv_b,
                                        uint32_t ple_conv_b, uint32_t qsa_pend_b,
                                        uint32_t df_kv_b, uint32_t df_tags_b) {
    uint64_t total = (uint64_t)sizeof(q4_pc_slot_hdr_t); /* 128 B */
    total += q4_align_up_u64((uint64_t)gdn_s_b,    128ULL);
    total += q4_align_up_u64((uint64_t)gdn_conv_b, 128ULL);
    total += q4_align_up_u64((uint64_t)ple_conv_b, 128ULL);
    total += q4_align_up_u64((uint64_t)qsa_pend_b, 128ULL);
    total += q4_align_up_u64((uint64_t)df_kv_b,    128ULL);
    total += q4_align_up_u64((uint64_t)df_tags_b,  128ULL);
    return q4_align_up_u64(total, 4096ULL);
}

uint32_t q4_parse_gpu_pass_b_frac_env(const char *env_val, uint32_t default_pct) {
    uint32_t def = (default_pct > Q4_GPU_PASS_B_FRAC_MAX) ? Q4_GPU_PASS_B_FRAC_MAX : default_pct;
    if (!env_val || !env_val[0]) return def;
    char *endp = NULL;
    long v = strtol(env_val, &endp, 10);
    if (!endp || endp == env_val || *endp != '\0' || v < 0L) return def;
    if (v > (long)Q4_GPU_PASS_B_FRAC_MAX) return Q4_GPU_PASS_B_FRAC_MAX;
    return (uint32_t)v;
}

uint32_t q4_resolve_gpu_pass_b_frac(uint32_t cfg_frac, bool frac_explicit,
                                    bool pingpong_active, const char *env_frac) {
    if (frac_explicit) {
        return (cfg_frac > Q4_GPU_PASS_B_FRAC_MAX) ? Q4_GPU_PASS_B_FRAC_MAX : cfg_frac;
    }
    const uint32_t base_def = pingpong_active
                            ? Q4_GPU_PASS_B_FRAC_PINGPONG_DEFAULT
                            : Q4_GPU_PASS_B_FRAC_DEFAULT;
    if (env_frac && env_frac[0]) {
        return q4_parse_gpu_pass_b_frac_env(env_frac, base_def);
    }
    return base_def;
}

bool q4_parse_gpu_pass_b_adaptive_env(const char *adapt_env, const char *lock_env) {
    /* #1327: Closed-loop adaptive Pass-B GPU frac defaults ON unless explicitly disabled via
     * HARMONY_GPU_PASS_B_ADAPTIVE=0/off/false/no or HARMONY_GPU_PASS_B_LOCK_FRAC=1/on/true/yes. */
    if (lock_env && lock_env[0]) {
        if (strcmp(lock_env, "1") == 0 ||
            strcasecmp(lock_env, "true") == 0 ||
            strcasecmp(lock_env, "on") == 0 ||
            strcasecmp(lock_env, "yes") == 0) {
            return false;
        }
    }
    if (adapt_env && adapt_env[0]) {
        if (strcmp(adapt_env, "0") == 0 ||
            strcasecmp(adapt_env, "false") == 0 ||
            strcasecmp(adapt_env, "off") == 0 ||
            strcasecmp(adapt_env, "no") == 0) {
            return false;
        }
    }
    return true;
}

void q4_pb_gpu_adapt_init(q4_pb_gpu_adapt_ctrl_t *ctrl,
                          bool enabled,
                          uint32_t cfg_frac,
                          bool frac_explicit,
                          bool is_pingpong) {
    if (!ctrl) return;
    memset(ctrl, 0, sizeof(*ctrl));
    uint32_t seed = 0u;
    uint32_t cap  = Q4_GPU_PASS_B_FRAC_MAX;
    if (enabled) {
        seed = frac_explicit ? cfg_frac : Q4_GPU_PASS_B_ADAPT_INIT_DEFAULT;
        if (seed > Q4_GPU_PASS_B_FRAC_MAX) seed = Q4_GPU_PASS_B_FRAC_MAX;
        cap = is_pingpong ? Q4_GPU_PASS_B_FRAC_PINGPONG_DEFAULT : Q4_GPU_PASS_B_ADAPT_MAX_DEFAULT;
        if (frac_explicit && seed > cap) cap = seed;
        if (cap > Q4_GPU_PASS_B_FRAC_MAX) cap = Q4_GPU_PASS_B_FRAC_MAX;
        if (seed > cap) seed = cap;
    } else {
        seed = frac_explicit ? cfg_frac
             : (is_pingpong ? Q4_GPU_PASS_B_FRAC_PINGPONG_DEFAULT : Q4_GPU_PASS_B_FRAC_DEFAULT);
        if (seed > Q4_GPU_PASS_B_FRAC_MAX) seed = Q4_GPU_PASS_B_FRAC_MAX;
    }
    ctrl->enabled         = enabled;
    ctrl->frac_init       = seed;
    ctrl->frac_cur        = seed;
    ctrl->frac_min_seen   = seed;
    ctrl->frac_max_seen   = seed;
    ctrl->max_frac        = cap;
    ctrl->min_active_frac = Q4_GPU_PASS_B_ADAPT_MIN_ACTIVE;
}

uint32_t q4_pb_gpu_adapt_update(q4_pb_gpu_adapt_ctrl_t *ctrl,
                                double wait_ms,
                                double npu_ovl_ms,
                                double hw_gpu_ms) {
    if (!ctrl) return 0u;
    if (!ctrl->enabled || ctrl->frac_cur == 0u) return ctrl->frac_cur;
    if (!isfinite(wait_ms)    || wait_ms < 0.0)    wait_ms    = 0.0;
    if (!isfinite(npu_ovl_ms) || npu_ovl_ms < 0.0) npu_ovl_ms = 0.0;
    if (!isfinite(hw_gpu_ms)  || hw_gpu_ms < 0.0)  hw_gpu_ms  = 0.0;

    const double eff_gpu_ms = (hw_gpu_ms > 0.05) ? hw_gpu_ms : (npu_ovl_ms + wait_ms);
    uint32_t next_f = ctrl->frac_cur;

    if (wait_ms > 1.0) {
        /* GPU lagged NPU: step frac down aggressively toward hw_gpu_ms <= 0.85 * npu_ovl_ms */
        const double total_gpu_ms = (npu_ovl_ms + wait_ms > eff_gpu_ms)
                                  ? (npu_ovl_ms + wait_ms) : eff_gpu_ms;
        const double denom = (total_gpu_ms > 0.1) ? total_gpu_ms : 0.1;
        double scale = (npu_ovl_ms > 0.05) ? ((0.85 * npu_ovl_ms) / denom) : 0.0;
        if (scale > 0.85) scale = 0.85;
        if (scale < 0.0)  scale = 0.0;
        next_f = (uint32_t)floor((double)ctrl->frac_cur * scale);
        if (next_f >= ctrl->frac_cur) {
            next_f = (ctrl->frac_cur > Q4_GPU_PASS_B_ADAPT_STEP_UP)
                   ? (ctrl->frac_cur - Q4_GPU_PASS_B_ADAPT_STEP_UP) : 0u;
        }
        if (next_f > ctrl->max_frac) next_f = ctrl->max_frac;
        if (next_f < ctrl->min_active_frac) {
            next_f = 0u;
            ctrl->layers_dropped_zero++;
        }
    } else if (wait_ms <= 0.1 && npu_ovl_ms > 0.05 && eff_gpu_ms > 0.0 &&
               eff_gpu_ms < 0.65 * npu_ovl_ms) {
        /* Zero wait and GPU finished well ahead of NPU: gently step upward (+4%/layer) */
        next_f = ctrl->frac_cur + Q4_GPU_PASS_B_ADAPT_STEP_UP;
        if (next_f > ctrl->max_frac) next_f = ctrl->max_frac;
    }

    ctrl->frac_cur = next_f;
    if (next_f < ctrl->frac_min_seen) ctrl->frac_min_seen = next_f;
    if (next_f > ctrl->frac_max_seen) ctrl->frac_max_seen = next_f;
    ctrl->layers_updated++;
    return ctrl->frac_cur;
}

int32_t q4_parse_gpu_pass_b_layer_frac_env(const char *env_val) {
    /* v2.0 M3 (#1298/#1300): Returns -1 when unset/invalid (inherit default frac),
     * else clamped 0..Q4_GPU_PASS_B_FRAC_MAX (0 disables GPU strictly for that layer type). */
    if (!env_val || !env_val[0]) return -1;
    char *endp = NULL;
    long v = strtol(env_val, &endp, 10);
    if (!endp || endp == env_val || *endp != '\0' || v < 0L) return -1;
    if (v > (long)Q4_GPU_PASS_B_FRAC_MAX) return (int32_t)Q4_GPU_PASS_B_FRAC_MAX;
    return (int32_t)v;
}

uint32_t q4_two_pass_resolve_layer_gpu_frac(bool is_qsa_layer,
                                            uint32_t base_frac,
                                            int32_t frac_gdn_override,
                                            int32_t frac_qsa_override) {
    const int32_t ov = is_qsa_layer ? frac_qsa_override : frac_gdn_override;
    uint32_t f = (ov >= 0) ? (uint32_t)ov : base_frac;
    if (f > Q4_GPU_PASS_B_FRAC_MAX) f = Q4_GPU_PASS_B_FRAC_MAX;
    return f;
}

uint32_t q4_mtp_catchup_safe_batch_k(uint32_t wave_cap, uint32_t top_k, uint32_t n_experts) {
    if (top_k == 0u) top_k = Q4_TOP_K_EXPERTS;
    if (n_experts == 0u) n_experts = Q4_NUM_EXPERTS;
    if (wave_cap >= n_experts) return Q4_LIVE_MAX_BATCH_K;
    uint32_t headroom = (wave_cap > 4u) ? (wave_cap - 4u) : wave_cap;
    uint32_t k = headroom / top_k;
    if (k < 1u) k = 1u;
    if (k > 64u) k = 64u;
    return k;
}

bool q4_two_pass_gpu_should_enable(bool cfg_enabled,
                                   uint32_t frac_pct,
                                   uint32_t dsp_caps,
                                   bool vk_coop_ready,
                                   int thermal_status) {
    if (!cfg_enabled || frac_pct == 0u) return false;
    if ((dsp_caps & Q4_DSP_CAP_TWO_PASS_GPU_FUSE) == 0u) return false;
    if (!vk_coop_ready) return false;
    /* Thermal shedding: drop cleanly to Solo-NPU at Android PowerManager MODERATE (>=2) */
    if (thermal_status >= 2) return false;
    return true;
}

bool q4_two_pass_gpu_layer_allowed(bool gpu_pass_b_active,
                                   bool ygpu_aliases_dense_io,
                                   bool super_use_dense,
                                   bool super_need_df2,
                                   uint64_t df2_taps_va,
                                   uint32_t layer_id,
                                   uint32_t df2_min_tap_layer,
                                   q4_two_pass_l39_skip_mode_t l39_mode) {
    if (!gpu_pass_b_active) return false;
    if (l39_mode != Q4_TWO_PASS_L39_SKIP_OFF) return false;
    /* #944: When y_gpu aliases arena.dense_io_off (+0 B extra 32-bit DSP VA / RAM):
     *   - Wave-13C (super_use_dense=true): OP=26 already invalidates o_gated (dense_io_off)
     *     and DFlash2 uses dedicated df2_taps_va -> ALL 40 layers safe!
     *   - Wave-13B (!super_use_dense) without DFlash2 (!super_need_df2) or with dedicated
     *     df2_taps_va != 0: OP=16 never writes dense_io_off -> ALL 40 layers safe!
     *   - Wave-13B (!super_use_dense) WITH DFlash2 aliasing dense_io_off (df2_taps_va == 0):
     *     OP=16/OP=18 write taps into dense_io_off starting at df2_min_tap_layer (19),
     *     so guard layer_id < df2_min_tap_layer to keep DFlash2 taps 100% bit-exact! */
    if (ygpu_aliases_dense_io && !super_use_dense && super_need_df2 && df2_taps_va == 0ULL) {
        if (layer_id >= df2_min_tap_layer) return false;
    }
    return true;
}

typedef struct tp_gpu_cand_s {
    uint16_t expert_id;
    uint32_t m_cnt;
} tp_gpu_cand_t;

static int cmp_tp_gpu_cand_desc(const void *a, const void *b) {
    const tp_gpu_cand_t *pa = (const tp_gpu_cand_t *)a;
    const tp_gpu_cand_t *pb = (const tp_gpu_cand_t *)b;
    if (pa->m_cnt != pb->m_cnt) return (pa->m_cnt > pb->m_cnt) ? -1 : 1;
    if (pa->expert_id != pb->expert_id) return (pa->expert_id < pb->expert_id) ? -1 : 1;
    return 0;
}

int q4_two_pass_partition_csr_npu_gpu(const q4_two_pass_csr_t *full_csr,
                                      const uint16_t *full_tok,
                                      const float *full_w,
                                      const uint8_t *gpu_eligible_mask,
                                      uint32_t n_experts,
                                      uint32_t gpu_frac_pct,
                                      uint32_t min_m_gpu,
                                      q4_two_pass_csr_t *out_npu_csr,
                                      uint16_t *out_npu_tok,
                                      float *out_npu_w,
                                      q4_two_pass_csr_t *out_gpu_csr,
                                      uint16_t *out_gpu_tok,
                                      float *out_gpu_w,
                                      q4_two_pass_gpu_partition_result_t *out_res) {
    if (!full_csr || !full_tok || !full_w ||
        !out_npu_csr || !out_npu_tok || !out_npu_w ||
        !out_gpu_csr || !out_gpu_tok || !out_gpu_w ||
        n_experts == 0u || n_experts > Q4_NUM_EXPERTS) {
        return -1;
    }

    const uint32_t frac = (gpu_frac_pct > Q4_GPU_PASS_B_FRAC_MAX)
                        ? Q4_GPU_PASS_B_FRAC_MAX : gpu_frac_pct;
    const uint32_t eff_min_m = (min_m_gpu == 0u) ? 1u : min_m_gpu;

    uint8_t is_gpu[Q4_NUM_EXPERTS];
    memset(is_gpu, 0, sizeof(is_gpu));

    if (frac > 0u && gpu_eligible_mask && full_csr->total_pairs > 0u) {
        tp_gpu_cand_t cands[Q4_NUM_EXPERTS];
        uint32_t n_cands = 0u;
        for (uint32_t e = 0u; e < n_experts; e++) {
            const uint32_t m = full_csr->off[e + 1u] - full_csr->off[e];
            if (m >= eff_min_m && gpu_eligible_mask[e] != 0u) {
                cands[n_cands].expert_id = (uint16_t)e;
                cands[n_cands].m_cnt     = m;
                n_cands++;
            }
        }
        if (n_cands > 1u) {
            qsort(cands, n_cands, sizeof(tp_gpu_cand_t), cmp_tp_gpu_cand_desc);
        }
        const uint32_t target_pairs =
            (uint32_t)(((uint64_t)full_csr->total_pairs * (uint64_t)frac + 50ULL) / 100ULL);
        const uint32_t hard_cap =
            (uint32_t)(((uint64_t)full_csr->total_pairs * (uint64_t)Q4_GPU_PASS_B_FRAC_MAX + 99ULL) / 100ULL);
        uint32_t picked_pairs = 0u;
        for (uint32_t i = 0u; i < n_cands && picked_pairs < target_pairs; i++) {
            const uint32_t m   = cands[i].m_cnt;
            const uint32_t rem = target_pairs - picked_pairs;
            if (picked_pairs + m <= target_pairs ||
                (rem * 2u >= m && (picked_pairs + m <= hard_cap || picked_pairs == 0u))) {
                is_gpu[cands[i].expert_id] = 1u;
                picked_pairs += m;
            }
        }
    }

    memset(out_npu_csr, 0, sizeof(*out_npu_csr));
    memset(out_gpu_csr, 0, sizeof(*out_gpu_csr));
    out_npu_csr->k_tok     = full_csr->k_tok;
    out_npu_csr->top_k     = full_csr->top_k;
    out_npu_csr->n_experts = n_experts;
    out_npu_csr->tok_idx   = out_npu_tok;
    out_npu_csr->weights   = out_npu_w;

    out_gpu_csr->k_tok     = full_csr->k_tok;
    out_gpu_csr->top_k     = full_csr->top_k;
    out_gpu_csr->n_experts = n_experts;
    out_gpu_csr->tok_idx   = out_gpu_tok;
    out_gpu_csr->weights   = out_gpu_w;

    uint32_t npu_run = 0u, gpu_run = 0u;
    uint32_t npu_act = 0u, gpu_act = 0u;
    uint32_t npu_hmx = 0u, npu_hmx_p = 0u;
    uint32_t gpu_hmx = 0u, gpu_hmx_p = 0u;

    for (uint32_t e = 0u; e < n_experts; e++) {
        out_npu_csr->off[e] = npu_run;
        out_gpu_csr->off[e] = gpu_run;
        const uint32_t s = full_csr->off[e];
        const uint32_t m = full_csr->off[e + 1u] - s;
        if (m == 0u) continue;
        if (is_gpu[e]) {
            memcpy(out_gpu_tok + gpu_run, full_tok + s, (size_t)m * sizeof(uint16_t));
            memcpy(out_gpu_w   + gpu_run, full_w   + s, (size_t)m * sizeof(float));
            gpu_run += m;
            gpu_act++;
            if (m >= Q4_TWO_PASS_HMX_MIN_M) { gpu_hmx++; gpu_hmx_p += m; }
        } else {
            memcpy(out_npu_tok + npu_run, full_tok + s, (size_t)m * sizeof(uint16_t));
            memcpy(out_npu_w   + npu_run, full_w   + s, (size_t)m * sizeof(float));
            npu_run += m;
            npu_act++;
            if (m >= Q4_TWO_PASS_HMX_MIN_M) { npu_hmx++; npu_hmx_p += m; }
        }
    }
    for (uint32_t e = n_experts; e <= Q4_NUM_EXPERTS; e++) {
        out_npu_csr->off[e] = npu_run;
        out_gpu_csr->off[e] = gpu_run;
    }

    out_npu_csr->n_active_experts = npu_act;
    out_npu_csr->n_hmx_experts    = npu_hmx;
    out_npu_csr->total_pairs      = npu_run;
    out_npu_csr->hmx_pairs        = npu_hmx_p;
    out_npu_csr->avg_m_per_expert = (npu_act > 0u) ? ((double)npu_run / (double)npu_act) : 0.0;

    out_gpu_csr->n_active_experts = gpu_act;
    out_gpu_csr->n_hmx_experts    = gpu_hmx;
    out_gpu_csr->total_pairs      = gpu_run;
    out_gpu_csr->hmx_pairs        = gpu_hmx_p;
    out_gpu_csr->avg_m_per_expert = (gpu_act > 0u) ? ((double)gpu_run / (double)gpu_act) : 0.0;

    if (out_res) {
        out_res->npu_experts = npu_act;
        out_res->npu_pairs   = npu_run;
        out_res->gpu_experts = gpu_act;
        out_res->gpu_pairs   = gpu_run;
    }
    return 0;
}

int q4_two_pass_execute_with_ops(q4_two_pass_arena_t *arena,
                                 const q4_two_pass_ops_t *ops,
                                 void *user_ctx,
                                 uint32_t total_tok,
                                 uint32_t n_layers,
                                 uint32_t sub_chunk_max,
                                 float *out_logits,
                                 q4_two_pass_stats_t *io_stats) {
    if (!arena || !arena->base_ptr || !arena->csr_tok_idx || !arena->csr_weights || !ops) return -1;
    if (!ops->embed_init || !ops->pass_a_subchunk || !ops->pass_b_moe || !ops->epilogue_merge) return -1;
    if (total_tok == 0u || n_layers == 0u) return -1;

    const uint32_t k_super = arena->layout.k_super;
    const uint32_t top_k   = arena->layout.top_k;
    const uint32_t r_row   = arena->layout.r_row_floats;
    const uint32_t sub_cap = (sub_chunk_max == 0u || sub_chunk_max > Q4_TWO_PASS_SUB_CHUNK_MAX)
                           ? Q4_TWO_PASS_SUB_CHUNK_MAX : sub_chunk_max;
    if (!q4_k_super_is_valid(k_super) || arena->csr_cap_pairs < k_super * top_k) return -1;

    if (io_stats) {
        io_stats->prefill_mode              = Q4_PREFILL_TWO_PASS;
        io_stats->k_super                   = k_super;
        io_stats->two_pass_dma_buf_mib      = (double)arena->layout.total_bytes / (1024.0 * 1024.0);
        io_stats->two_pass_ctrl_dma_buf_kib = tp_has_ctrl_va(arena)
                                            ? ((double)arena->layout.ctrl_total_bytes / 1024.0) : 0.0;
    }

    uint32_t n_supers = q4_two_pass_plan_super_chunks(total_tok, k_super, NULL, 0u);
    uint32_t tok_off  = 0u;
    for (uint32_t si = 0u; si < n_supers; si++) {
        uint32_t rem   = total_tok - tok_off;
        uint32_t s_tok = (rem > k_super) ? k_super : rem;

        if (ops->embed_init(user_ctx, tok_off, s_tok, arena->r_all) != 0) return -1;

        uint32_t sub_lens[Q4_TWO_PASS_KSUPER_2048 + 2u];
        uint32_t n_subs = q4_two_pass_plan_sub_chunks(s_tok, sub_cap, sub_lens,
                                                      Q4_TWO_PASS_KSUPER_2048 + 2u);
        if (n_subs == 0u || n_subs > Q4_TWO_PASS_KSUPER_2048 + 2u) return -1;

        for (uint32_t l = 0u; l < n_layers; l++) {
            /* Pass A: dense attention + mHC + shared + router in <=128-tok sub-chunks */
            uint32_t sub_off = 0u;
            for (uint32_t ci = 0u; ci < n_subs; ci++) {
                uint32_t sk = sub_lens[ci];
                int arc = ops->pass_a_subchunk(
                    user_ctx, l, tok_off, sub_off, sk,
                    arena->r_all + (size_t)sub_off * r_row,
                    arena->x_moe + (size_t)sub_off * Q4_HIDDEN_SIZE,
                    arena->router_idx + (size_t)sub_off * top_k,
                    arena->router_w + (size_t)sub_off * top_k);
                if (arc != 0) return arc;
                sub_off += sk;
            }

            /* Build deterministic flat uint16_t CSR across the entire super-chunk */
            q4_two_pass_csr_t csr;
            if (q4_two_pass_build_csr(arena->router_idx, arena->router_w,
                                      s_tok, top_k, Q4_NUM_EXPERTS,
                                      arena->csr_tok_idx, arena->csr_weights, &csr) != 0) {
                return -1;
            }
            if (arena->csr_offsets) {
                memcpy(arena->csr_offsets, csr.off, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t));
            }

            /* Pass B: pooled Routed MoE across all s_tok tokens (y_slots=NULL accumulation).
             * On live rpcmem DMA-BUF, DSP PASS_B zeros y_routed internally (#704) -> 0 host memset! */
            if (!arena->is_rpcmem) {
                memset(arena->y_routed, 0, (size_t)s_tok * Q4_HIDDEN_SIZE * sizeof(float));
            }
            int brc = ops->pass_b_moe(user_ctx, l, s_tok, arena->x_moe, &csr, arena->y_routed);
            if (brc != 0) return brc;

            /* Merge y_routed back into 4-stream R_all */
            int erc = ops->epilogue_merge(user_ctx, l, s_tok, arena->r_all, arena->y_routed);
            if (erc != 0) return erc;

            if (io_stats) {
                io_stats->two_pass_csr_layers++;
                io_stats->two_pass_active_experts += csr.n_active_experts;
                io_stats->two_pass_routed_pairs   += csr.total_pairs;
                io_stats->two_pass_hmx_pairs      += csr.hmx_pairs;
                if (io_stats->two_pass_active_experts > 0ULL) {
                    io_stats->moe_avg_m_per_expert =
                        (double)io_stats->two_pass_routed_pairs /
                        (double)io_stats->two_pass_active_experts;
                }
            }
        }

        if (si + 1u == n_supers && ops->final_logits) {
            int lrc = ops->final_logits(user_ctx, tok_off, s_tok, arena->r_all, out_logits);
            if (lrc != 0) return lrc;
        }

        if (io_stats) {
            io_stats->two_pass_super_chunks++;
            io_stats->two_pass_sub_chunks += n_subs;
            io_stats->two_pass_tokens     += s_tok;
        }
        tok_off += s_tok;
    }
    return 0;
}

int q4_two_pass_build_cmd_dense_pre(const q4_two_pass_arena_t *arena,
                                    uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                    uint32_t step_flags, uint64_t df_taps_va,
                                    q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (s_tok == 0u || s_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base = arena->dsp_vaddr;
    const uint64_t dense_base = base + (uint64_t)lo->dense_io_off;
    const uint64_t qkv_bytes  = (uint64_t)s_tok * (uint64_t)Q4_TWO_PASS_DENSE_QKV_FLOATS * sizeof(float);
    out_cmd->opcode     = Q4_OP_TWO_PASS_DENSE_PRE;
    out_cmd->layer_id   = layer_id;
    out_cmd->batch_k    = s_tok;
    out_cmd->pos_start  = pos_start;
    out_cmd->accel_mask = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags      = step_flags;
    if (df_taps_va != 0ULL) {
        out_cmd->aux_vaddr = df_taps_va;
        out_cmd->flags    |= Q4_STEP_FLAG_CAPTURE_TAPS;
    }
    out_cmd->arg[0] = base + (uint64_t)lo->r_all_off;
    out_cmd->arg[1] = base + (uint64_t)lo->x_moe_off;       /* x_attn aliases x_moe */
    out_cmd->arg[2] = base + (uint64_t)lo->h_post_attn_off;
    out_cmd->arg[3] = dense_base;                           /* qkv[s_tok,8192] / q_full[s_tok,8192] */
    out_cmd->arg[4] = dense_base + qkv_bytes;               /* z+ba / k+v+iq+ik spanning y_routed tail */
    return 0;
}

int q4_two_pass_build_cmd_pass_a_dense_ex(const q4_two_pass_arena_t *arena,
                                          uint32_t layer_id, uint32_t s_tok,
                                          uint32_t sub_off, uint32_t sub_k,
                                          bool is_qsa_layer,
                                          uint32_t pos_start, uint32_t step_flags,
                                          uint64_t tokens_va, uint64_t ple_emb_va,
                                          uint64_t pos_3d_va,
                                          bool allow_full_stok_gdn,
                                          q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (s_tok == 0u || s_tok > lo->k_super) return -1;
    const uint32_t max_sub_k = (!is_qsa_layer && allow_full_stok_gdn)
                             ? s_tok : Q4_TWO_PASS_SUB_CHUNK_MAX;
    if (sub_k == 0u || sub_k > max_sub_k || sub_off + sub_k > s_tok) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base       = arena->dsp_vaddr;
    const uint64_t dense_base = base + (uint64_t)lo->dense_io_off;
    const uint64_t aux_base   = dense_base + (uint64_t)s_tok * (uint64_t)Q4_TWO_PASS_DENSE_QKV_FLOATS * sizeof(float);
    const uint64_t aux_stride = (uint64_t)(is_qsa_layer ? Q4_TWO_PASS_DENSE_QSA_AUX_FLOATS
                                                        : Q4_TWO_PASS_DENSE_GDN_AUX_FLOATS) * sizeof(float);
    out_cmd->opcode        = Q4_OP_TWO_PASS_PASS_A;
    out_cmd->layer_id      = layer_id;
    out_cmd->batch_k       = sub_k;
    out_cmd->pos_start     = pos_start;
    out_cmd->accel_mask    = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags         = step_flags | Q4_STEP_FLAG_DENSE_BATCHED;
    out_cmd->tokens_vaddr  = tokens_va;
    out_cmd->ple_emb_vaddr = ple_emb_va;
    if (ple_emb_va != 0ULL) {
        out_cmd->flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
    }
    if (pos_3d_va != 0ULL) {
        out_cmd->mrope_mode   = 1u;
        out_cmd->pos_3d_vaddr = pos_3d_va;
        out_cmd->flags       |= Q4_STEP_FLAG_MROPE_3D;
    }
    out_cmd->arg[0] = base + (uint64_t)lo->r_all_off + (uint64_t)sub_off * lo->r_row_stride_bytes;
    out_cmd->arg[1] = base + (uint64_t)lo->x_moe_off + (uint64_t)sub_off * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[2] = aux_base;
    out_cmd->arg[3] = dense_base + (uint64_t)sub_off * (uint64_t)Q4_TWO_PASS_DENSE_QKV_FLOATS * sizeof(float);
    out_cmd->arg[4] = aux_base   + (uint64_t)sub_off * aux_stride;
    out_cmd->arg[5] = base + (uint64_t)lo->o_gated_off + (uint64_t)sub_off * (uint64_t)Q4_TWO_PASS_DENSE_OGATED_FLOATS * sizeof(float);
    out_cmd->arg[6] = ((uint64_t)s_tok << 32) | (uint64_t)sub_off;
    out_cmd->arg[7] = 0ULL; /* FP32 PLE indicator */
    return 0;
}

int q4_two_pass_build_cmd_pass_a_dense(const q4_two_pass_arena_t *arena,
                                       uint32_t layer_id, uint32_t s_tok,
                                       uint32_t sub_off, uint32_t sub_k,
                                       bool is_qsa_layer,
                                       uint32_t pos_start, uint32_t step_flags,
                                       uint64_t tokens_va, uint64_t ple_emb_va,
                                       uint64_t pos_3d_va,
                                       q4_cmd_t *out_cmd) {
    return q4_two_pass_build_cmd_pass_a_dense_ex(arena, layer_id, s_tok, sub_off, sub_k,
                                                 is_qsa_layer, pos_start, step_flags,
                                                 tokens_va, ple_emb_va, pos_3d_va,
                                                 false, out_cmd);
}

int q4_two_pass_build_cmd_pass_a_dense_full(const q4_two_pass_arena_t *arena,
                                            uint32_t layer_id, uint32_t s_tok,
                                            bool is_qsa_layer,
                                            uint32_t pos_start, uint32_t step_flags,
                                            q4_cmd_t *out_cmd) {
    /* v2.0 G2/Q1 (#1288/#1300): Single full-s_tok OP=16|DENSE_BATCHED cmd (1D text RoPE only:
     * rejects Q4_STEP_FLAG_MROPE_3D because io_scratch.pos_3d_off holds <= 128 tokens!). */
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (s_tok == 0u || s_tok > lo->k_super) return -1;
    if (is_qsa_layer && (step_flags & Q4_STEP_FLAG_MROPE_3D) != 0u) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base       = arena->dsp_vaddr;
    const uint64_t dense_base = base + (uint64_t)lo->dense_io_off;
    const uint64_t aux_base   = dense_base + (uint64_t)s_tok * (uint64_t)Q4_TWO_PASS_DENSE_QKV_FLOATS * sizeof(float);
    out_cmd->opcode     = Q4_OP_TWO_PASS_PASS_A;
    out_cmd->layer_id   = layer_id;
    out_cmd->batch_k    = s_tok;
    out_cmd->pos_start  = pos_start;
    out_cmd->accel_mask = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags      = step_flags | Q4_STEP_FLAG_DENSE_BATCHED;
    out_cmd->arg[0]     = base + (uint64_t)lo->r_all_off;
    out_cmd->arg[1]     = base + (uint64_t)lo->x_moe_off;
    out_cmd->arg[2]     = aux_base;
    out_cmd->arg[3]     = dense_base;
    out_cmd->arg[4]     = aux_base;
    out_cmd->arg[5]     = base + (uint64_t)lo->o_gated_off;
    out_cmd->arg[6]     = ((uint64_t)s_tok << 32) | 0ULL;
    out_cmd->arg[7]     = 0ULL;
    return 0;
}

int q4_two_pass_build_cmd_dense_post(const q4_two_pass_arena_t *arena,
                                     uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                     uint32_t step_flags,
                                     uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                     q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (s_tok == 0u || s_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base  = arena->dsp_vaddr;
    const bool use_ctrl  = tp_has_ctrl_va(arena);
    const uint64_t cbase = use_ctrl ? arena->ctrl_dsp_vaddr : base;
    out_cmd->opcode       = Q4_OP_TWO_PASS_DENSE_POST;
    out_cmd->layer_id     = layer_id;
    out_cmd->batch_k      = s_tok;
    out_cmd->pos_start    = pos_start;
    out_cmd->accel_mask   = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags        = step_flags;
    out_cmd->arg[0]       = base + (uint64_t)lo->r_all_off;
    out_cmd->arg[1]       = base + (uint64_t)lo->o_gated_off;
    out_cmd->arg[2]       = base + (uint64_t)lo->h_post_attn_off;
    out_cmd->arg[3]       = base + (uint64_t)lo->x_moe_off;
    out_cmd->arg[4]       = base + (uint64_t)lo->h_post_mlp_off;
    out_cmd->arg[5]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_router_idx_off : lo->router_idx_off);
    out_cmd->arg[6]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_router_w_off   : lo->router_w_off);
    out_cmd->moe_top_k    = moe_top_k;
    out_cmd->moe_norm_cal = moe_norm_cal;
    out_cmd->moe_k_train  = moe_k_train;
    return 0;
}

int q4_two_pass_build_cmd_pass_a(const q4_two_pass_arena_t *arena,
                                 uint32_t layer_id, uint32_t sub_off, uint32_t sub_k,
                                 uint32_t pos_start, uint32_t step_flags,
                                 uint64_t tokens_va, uint64_t ple_emb_va,
                                 uint64_t pos_3d_va, uint64_t df_taps_va,
                                 uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                 q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (sub_k == 0u || sub_k > Q4_TWO_PASS_SUB_CHUNK_MAX || sub_off + sub_k > lo->k_super) return -1;

    if ((step_flags & Q4_STEP_FLAG_DENSE_BATCHED) != 0u) {
        const bool is_qsa = (q4_layer_is_qsa(Q4_QSA_LAYER_MASK_DEF, layer_id) != 0u);
        int rc = q4_two_pass_build_cmd_pass_a_dense(arena, layer_id, lo->k_super,
                                                    sub_off, sub_k, is_qsa,
                                                    pos_start, step_flags,
                                                    tokens_va, ple_emb_va, pos_3d_va, out_cmd);
        if (rc != 0) return rc;
        if (df_taps_va != 0ULL) {
            out_cmd->aux_vaddr = df_taps_va;
            out_cmd->flags    |= Q4_STEP_FLAG_CAPTURE_TAPS;
        }
        out_cmd->moe_top_k    = moe_top_k;
        out_cmd->moe_norm_cal = moe_norm_cal;
        out_cmd->moe_k_train  = moe_k_train;
        return 0;
    }

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base = arena->dsp_vaddr;
    out_cmd->opcode        = Q4_OP_TWO_PASS_PASS_A;
    out_cmd->layer_id      = layer_id;
    out_cmd->batch_k       = sub_k;
    out_cmd->pos_start     = pos_start;
    out_cmd->accel_mask    = Q4_ACCEL_NPU_DEFAULT; /* Adreno GPU peel strictly off under two-pass */
    out_cmd->flags         = step_flags;
    out_cmd->tokens_vaddr  = tokens_va;
    out_cmd->ple_emb_vaddr = ple_emb_va;
    if (ple_emb_va != 0ULL) {
        out_cmd->flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
    }
    if (pos_3d_va != 0ULL) {
        out_cmd->mrope_mode   = 1u;
        out_cmd->pos_3d_vaddr = pos_3d_va;
        out_cmd->flags       |= Q4_STEP_FLAG_MROPE_3D;
    }
    if (df_taps_va != 0ULL) {
        out_cmd->aux_vaddr = df_taps_va;
        out_cmd->flags    |= Q4_STEP_FLAG_CAPTURE_TAPS;
    }
    const bool use_ctrl  = tp_has_ctrl_va(arena);
    const uint64_t cbase = use_ctrl ? arena->ctrl_dsp_vaddr : base;
    out_cmd->arg[0] = base  + (uint64_t)lo->r_all_off      + (uint64_t)sub_off * lo->r_row_stride_bytes;
    out_cmd->arg[1] = base  + (uint64_t)lo->x_moe_off      + (uint64_t)sub_off * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[2] = cbase + (uint64_t)(use_ctrl ? lo->ctrl_router_idx_off : lo->router_idx_off)
                    + (uint64_t)sub_off * lo->top_k * sizeof(uint16_t);
    out_cmd->arg[3] = cbase + (uint64_t)(use_ctrl ? lo->ctrl_router_w_off   : lo->router_w_off)
                    + (uint64_t)sub_off * lo->top_k * sizeof(float);
    out_cmd->arg[4] = base  + (uint64_t)lo->h_post_mlp_off + (uint64_t)sub_off * Q4_HC_STREAMS * sizeof(float);
    out_cmd->moe_top_k    = moe_top_k;
    out_cmd->moe_norm_cal = moe_norm_cal;
    out_cmd->moe_k_train  = moe_k_train;
    return 0;
}

int q4_two_pass_build_cmd_pass_b(const q4_two_pass_arena_t *arena,
                                 uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                 uint32_t step_flags,
                                 uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                 q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (s_tok == 0u || s_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base  = arena->dsp_vaddr;
    const bool use_ctrl  = tp_has_ctrl_va(arena);
    const uint64_t cbase = use_ctrl ? arena->ctrl_dsp_vaddr : base;
    out_cmd->opcode       = Q4_OP_TWO_PASS_PASS_B;
    out_cmd->layer_id     = layer_id;
    out_cmd->batch_k      = s_tok;
    out_cmd->pos_start    = pos_start;
    out_cmd->accel_mask   = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags        = step_flags;
    out_cmd->arg[0]       = base  + (uint64_t)lo->x_moe_off;
    out_cmd->arg[1]       = base  + (uint64_t)lo->y_routed_off;
    out_cmd->arg[2]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_csr_offsets_off : lo->csr_offsets_off);
    out_cmd->arg[3]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_csr_tok_idx_off : lo->csr_tok_idx_off);
    out_cmd->arg[4]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_csr_weights_off : lo->csr_weights_off);
    out_cmd->moe_top_k    = moe_top_k ? moe_top_k : (uint8_t)lo->top_k;
    out_cmd->moe_norm_cal = moe_norm_cal;
    out_cmd->moe_k_train  = moe_k_train;
    return 0;
}

int q4_two_pass_build_cmd_epilogue(const q4_two_pass_arena_t *arena,
                                   uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                   uint32_t step_flags,
                                   uint64_t hidden_out_va, uint64_t logits_out_va,
                                   uint64_t out_tokens_va,
                                   q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (s_tok == 0u || s_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base = arena->dsp_vaddr;
    out_cmd->opcode           = Q4_OP_TWO_PASS_EPILOGUE;
    out_cmd->layer_id         = layer_id;
    out_cmd->batch_k          = s_tok;
    out_cmd->pos_start        = pos_start;
    out_cmd->accel_mask       = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags            = step_flags;
    out_cmd->hidden_out_vaddr = hidden_out_va;
    out_cmd->logits_out_vaddr = logits_out_va;
    out_cmd->out_tokens_vaddr = out_tokens_va;
    out_cmd->arg[0]           = base + (uint64_t)lo->r_all_off;
    out_cmd->arg[1]           = base + (uint64_t)lo->y_routed_off;
    out_cmd->arg[2]           = base + (uint64_t)lo->h_post_mlp_off;
    return 0;
}

uint32_t q4_two_pass_df_start_pos(uint32_t start_pos, uint32_t total_tok) {
    uint64_t end_pos = (uint64_t)start_pos + (uint64_t)total_tok;
    uint64_t df_s = (end_pos > (uint64_t)Q4_DF_RING_SIZE)
                  ? (end_pos - (uint64_t)Q4_DF_RING_SIZE) : 0ULL;
    if (df_s < (uint64_t)start_pos) df_s = (uint64_t)start_pos;
    return (uint32_t)df_s;
}

bool q4_two_pass_should_use_dense_batched(uint32_t dsp_caps,
                                          bool dense_unsupported,
                                          uint32_t fitq_dense_count) {
    /* #750: Enable Wave-13C OP=25/26 ONLY when native FITQ-t4 dense weights exist (V5-A:
     * fitq_dense_tensor_count > 0 -> 8x-16x WS unpack amortization). On V4 (fitq_dense == 0,
     * W6/Q8/P12 dense without WS slab), Wave-13B (16+17+18) avoids 5.12 GB dense_io DDR spill! */
    return ((dsp_caps & Q4_DSP_CAP_TWO_PASS_DENSE) != 0u) &&
           !dense_unsupported &&
           (fitq_dense_count > 0u);
}

bool q4_two_pass_should_use_gdn_full_stok(uint32_t dsp_caps,
                                          bool dense_unsupported,
                                          uint32_t fitq_dense_count) {
    /* v2.0 G2 (#1279/#1288): Single full-s_tok / full-half OP=16|DENSE_BATCHED GDN dispatch
     * gated strictly on Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK (1u<<18) + Wave-13C active. */
    return q4_two_pass_should_use_dense_batched(dsp_caps, dense_unsupported, fitq_dense_count) &&
           ((dsp_caps & Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK) != 0u);
}

bool q4_two_pass_should_use_qsa_full_stok(uint32_t dsp_caps,
                                          bool dense_unsupported,
                                          uint32_t fitq_dense_count,
                                          bool vis_active) {
    /* v2.0 Q1 (#1298/#1300): Single full-s_tok / full-half OP=16|DENSE_BATCHED QSA dispatch
     * gated strictly on Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK (1u<<19) + Wave-13C + 1D text RoPE
     * (!vis_active, since io_scratch.pos_3d_off holds <= 128 multimodal 3D M-RoPE triples!). */
    return !vis_active &&
           q4_two_pass_should_use_dense_batched(dsp_caps, dense_unsupported, fitq_dense_count) &&
           ((dsp_caps & Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK) != 0u);
}

bool q4_two_pass_pass_a_needs_io_sync(uint32_t layer_id, bool has_ple, bool has_pos3d) {
    /* Verified dsp/q4_dsp_main.c:1431-1448 & dsp/q4_engine.c:4341-4415:
     * Q4_OP_TWO_PASS_PASS_A never reads tokens_vaddr; it reads io_scratch ONLY
     * for Layer 1 PLE (ple_emb_vaddr) or vision M-RoPE (pos_3d_vaddr). */
    return (layer_id == Q4_PLE_LAYER_ID && has_ple) || has_pos3d;
}

static int tp_build_cmd_dense_pre_slice(const q4_two_pass_arena_t *arena,
                                        uint32_t layer_id, uint32_t h_off, uint32_t h_tok,
                                        uint32_t pos_start, uint32_t step_flags,
                                        uint64_t df_taps_va, q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (h_tok == 0u || h_off + h_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base       = arena->dsp_vaddr;
    const uint64_t dense_base = base + (uint64_t)lo->dense_io_off;
    const uint64_t qkv_bytes  = (uint64_t)h_tok * (uint64_t)Q4_TWO_PASS_DENSE_QKV_FLOATS * sizeof(float);
    out_cmd->opcode     = Q4_OP_TWO_PASS_DENSE_PRE;
    out_cmd->layer_id   = layer_id;
    out_cmd->batch_k    = h_tok;
    out_cmd->pos_start  = pos_start;
    out_cmd->accel_mask = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags      = step_flags;
    if (df_taps_va != 0ULL) {
        out_cmd->aux_vaddr = df_taps_va;
        out_cmd->flags    |= Q4_STEP_FLAG_CAPTURE_TAPS;
    }
    out_cmd->arg[0] = base + (uint64_t)lo->r_all_off       + (uint64_t)h_off * lo->r_row_stride_bytes;
    out_cmd->arg[1] = base + (uint64_t)lo->x_moe_off       + (uint64_t)h_off * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[2] = base + (uint64_t)lo->h_post_attn_off + (uint64_t)h_off * Q4_HC_STREAMS * sizeof(float);
    out_cmd->arg[3] = dense_base;
    out_cmd->arg[4] = dense_base + qkv_bytes;
    return 0;
}

static int tp_build_cmd_pass_a_dense_slice(const q4_two_pass_arena_t *arena,
                                           uint32_t layer_id, uint32_t h_off, uint32_t h_tok,
                                           uint32_t sub_in_half, uint32_t sub_k,
                                           bool is_qsa_layer, uint32_t pos_start,
                                           uint32_t step_flags, uint64_t tokens_va,
                                           uint64_t ple_emb_va, uint64_t pos_3d_va,
                                           bool allow_full_stok,
                                           q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (h_tok == 0u || h_off + h_tok > lo->k_super) return -1;
    if (allow_full_stok && is_qsa_layer &&
        (pos_3d_va != 0ULL || (step_flags & Q4_STEP_FLAG_MROPE_3D) != 0u)) {
        return -1;
    }
    const uint32_t max_sub_k = allow_full_stok ? h_tok : Q4_TWO_PASS_SUB_CHUNK_MAX;
    if (sub_k == 0u || sub_k > max_sub_k || sub_in_half + sub_k > h_tok) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base       = arena->dsp_vaddr;
    const uint64_t dense_base = base + (uint64_t)lo->dense_io_off;
    const uint64_t aux_base   = dense_base + (uint64_t)h_tok * (uint64_t)Q4_TWO_PASS_DENSE_QKV_FLOATS * sizeof(float);
    const uint64_t aux_stride = (uint64_t)(is_qsa_layer ? Q4_TWO_PASS_DENSE_QSA_AUX_FLOATS
                                                        : Q4_TWO_PASS_DENSE_GDN_AUX_FLOATS) * sizeof(float);
    const uint32_t abs_sub = h_off + sub_in_half;
    out_cmd->opcode        = Q4_OP_TWO_PASS_PASS_A;
    out_cmd->layer_id      = layer_id;
    out_cmd->batch_k       = sub_k;
    out_cmd->pos_start     = pos_start;
    out_cmd->accel_mask    = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags         = step_flags | Q4_STEP_FLAG_DENSE_BATCHED;
    out_cmd->tokens_vaddr  = tokens_va;
    out_cmd->ple_emb_vaddr = ple_emb_va;
    if (ple_emb_va != 0ULL) out_cmd->flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
    if (pos_3d_va != 0ULL) {
        out_cmd->mrope_mode   = 1u;
        out_cmd->pos_3d_vaddr = pos_3d_va;
        out_cmd->flags       |= Q4_STEP_FLAG_MROPE_3D;
    }
    out_cmd->arg[0] = base + (uint64_t)lo->r_all_off   + (uint64_t)abs_sub * lo->r_row_stride_bytes;
    out_cmd->arg[1] = base + (uint64_t)lo->x_moe_off   + (uint64_t)abs_sub * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[2] = aux_base;
    out_cmd->arg[3] = dense_base + (uint64_t)sub_in_half * (uint64_t)Q4_TWO_PASS_DENSE_QKV_FLOATS * sizeof(float);
    out_cmd->arg[4] = aux_base   + (uint64_t)sub_in_half * aux_stride;
    out_cmd->arg[5] = base + (uint64_t)lo->o_gated_off + (uint64_t)sub_in_half * (uint64_t)Q4_TWO_PASS_DENSE_OGATED_FLOATS * sizeof(float);
    out_cmd->arg[6] = ((uint64_t)h_tok << 32) | (uint64_t)sub_in_half;
    out_cmd->arg[7] = 0ULL;
    return 0;
}

static int tp_build_cmd_dense_post_slice(const q4_two_pass_arena_t *arena,
                                         uint32_t layer_id, uint32_t h_off, uint32_t h_tok,
                                         uint32_t pos_start, uint32_t step_flags,
                                         uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                         q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (h_tok == 0u || h_off + h_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base  = arena->dsp_vaddr;
    const bool use_ctrl  = tp_has_ctrl_va(arena);
    const uint64_t cbase = use_ctrl ? arena->ctrl_dsp_vaddr : base;
    out_cmd->opcode       = Q4_OP_TWO_PASS_DENSE_POST;
    out_cmd->layer_id     = layer_id;
    out_cmd->batch_k      = h_tok;
    out_cmd->pos_start    = pos_start;
    out_cmd->accel_mask   = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags        = step_flags;
    out_cmd->arg[0]       = base  + (uint64_t)lo->r_all_off       + (uint64_t)h_off * lo->r_row_stride_bytes;
    out_cmd->arg[1]       = base  + (uint64_t)lo->o_gated_off;
    out_cmd->arg[2]       = base  + (uint64_t)lo->h_post_attn_off + (uint64_t)h_off * Q4_HC_STREAMS * sizeof(float);
    out_cmd->arg[3]       = base  + (uint64_t)lo->x_moe_off       + (uint64_t)h_off * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[4]       = base  + (uint64_t)lo->h_post_mlp_off  + (uint64_t)h_off * Q4_HC_STREAMS * sizeof(float);
    out_cmd->arg[5]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_router_idx_off : lo->router_idx_off)
                          + (uint64_t)h_off * lo->top_k * sizeof(uint16_t);
    out_cmd->arg[6]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_router_w_off   : lo->router_w_off)
                          + (uint64_t)h_off * lo->top_k * sizeof(float);
    out_cmd->moe_top_k    = moe_top_k;
    out_cmd->moe_norm_cal = moe_norm_cal;
    out_cmd->moe_k_train  = moe_k_train;
    return 0;
}

static int tp_build_cmd_pass_b_slice(const q4_two_pass_arena_t *arena,
                                     uint32_t layer_id, uint32_t h_off, uint32_t h_tok,
                                     uint32_t pos_start, uint32_t step_flags,
                                     uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                     q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (h_tok == 0u || h_off + h_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base  = arena->dsp_vaddr;
    const bool use_ctrl  = tp_has_ctrl_va(arena);
    const uint64_t cbase = use_ctrl ? arena->ctrl_dsp_vaddr : base;
    out_cmd->opcode       = Q4_OP_TWO_PASS_PASS_B;
    out_cmd->layer_id     = layer_id;
    out_cmd->batch_k      = h_tok;
    out_cmd->pos_start    = pos_start;
    out_cmd->accel_mask   = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags        = step_flags;
    out_cmd->arg[0]       = base  + (uint64_t)lo->x_moe_off    + (uint64_t)h_off * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[1]       = base  + (uint64_t)lo->y_routed_off + (uint64_t)h_off * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[2]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_csr_offsets_off : lo->csr_offsets_off);
    out_cmd->arg[3]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_csr_tok_idx_off : lo->csr_tok_idx_off);
    out_cmd->arg[4]       = cbase + (uint64_t)(use_ctrl ? lo->ctrl_csr_weights_off : lo->csr_weights_off);
    out_cmd->moe_top_k    = moe_top_k ? moe_top_k : (uint8_t)lo->top_k;
    out_cmd->moe_norm_cal = moe_norm_cal;
    out_cmd->moe_k_train  = moe_k_train;
    return 0;
}

static int tp_build_cmd_epilogue_slice(const q4_two_pass_arena_t *arena,
                                       uint32_t layer_id, uint32_t h_off, uint32_t h_tok,
                                       uint32_t pos_start, uint32_t step_flags,
                                       uint64_t hidden_out_va, uint64_t logits_out_va,
                                       uint64_t out_tokens_va, q4_cmd_t *out_cmd) {
    if (!arena || !out_cmd || arena->dsp_vaddr == 0ULL) return -1;
    const q4_two_pass_layout_t *lo = &arena->layout;
    if (h_tok == 0u || h_off + h_tok > lo->k_super) return -1;

    memset(out_cmd, 0, sizeof(*out_cmd));
    const uint64_t base = arena->dsp_vaddr;
    out_cmd->opcode           = Q4_OP_TWO_PASS_EPILOGUE;
    out_cmd->layer_id         = layer_id;
    out_cmd->batch_k          = h_tok;
    out_cmd->pos_start        = pos_start;
    out_cmd->accel_mask       = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->flags            = step_flags;
    out_cmd->hidden_out_vaddr = hidden_out_va;
    out_cmd->logits_out_vaddr = logits_out_va;
    out_cmd->out_tokens_vaddr = out_tokens_va;
    out_cmd->arg[0]           = base + (uint64_t)lo->r_all_off      + (uint64_t)h_off * lo->r_row_stride_bytes;
    out_cmd->arg[1]           = base + (uint64_t)lo->y_routed_off   + (uint64_t)h_off * Q4_HIDDEN_SIZE * sizeof(float);
    out_cmd->arg[2]           = base + (uint64_t)lo->h_post_mlp_off + (uint64_t)h_off * Q4_HC_STREAMS * sizeof(float);
    return 0;
}

/* v2.0 C6: Execute Pass A (Wave-13C 25+16+26 or Wave-13B 16) for slice [h_off, h_off + h_tok). */
static int tp_exec_pass_a_slice(q4_two_pass_arena_t *arena,
                                const q4_two_pass_dsp_transport_t *tr,
                                uint32_t tok_off, uint32_t l, bool is_qsa_l,
                                uint32_t h_off, uint32_t h_tok, uint32_t sub_cap,
                                bool super_use_dense, bool *io_dense_unsupported,
                                uint64_t super_df_va, uint32_t df2_local_flag,
                                bool layer_gpu_pb, q4_two_pass_stats_t *io_stats,
                                bool *out_ran_dense, bool *out_bad_opcode) {
    if (out_ran_dense) *out_ran_dense = false;
    const uint32_t top_k = arena->layout.top_k;
    uint32_t h_subs[Q4_TWO_PASS_KSUPER_2048 + 2u];
    const uint32_t n_h_subs = q4_two_pass_plan_sub_chunks(h_tok, sub_cap, h_subs,
                                                          Q4_TWO_PASS_KSUPER_2048 + 2u);
    if (n_h_subs == 0u || n_h_subs > Q4_TWO_PASS_KSUPER_2048 + 2u) return -1;

    const uint64_t slice_df_va = super_df_va
        ? (super_df_va + (uint64_t)h_off * 10240ULL * sizeof(float)) : 0ULL;
    bool ran_dense = false;

    if (super_use_dense && !(*io_dense_unsupported)) {
        q4_cmd_t cpre;
        q4_cpl_t p_cpl;
        memset(&p_cpl, 0, sizeof(p_cpl));
        if (tp_build_cmd_dense_pre_slice(arena, l, h_off, h_tok,
                                         tr->start_pos + tok_off + h_off,
                                         tr->base_flags | df2_local_flag,
                                         slice_df_va, &cpre) != 0) {
            return -1;
        }
        int prc = tr->submit_cmd(tr->ctx, &cpre, &p_cpl);
        if (prc == Q4_ERR_BAD_OPCODE || p_cpl.status == Q4_ERR_BAD_OPCODE) {
            if (l == 0u && h_off == 0u) {
                *io_dense_unsupported = true;
                if (tr->io_dense_unsupported) *tr->io_dense_unsupported = true;
            }
        } else if (prc != Q4_OK || p_cpl.status != Q4_OK) {
            return -1;
        } else {
            if (tr->out_dense_pre_cmds) (*tr->out_dense_pre_cmds)++;
            const bool use_full_half = is_qsa_l
                ? (tr->use_qsa_full_stok && ((tr->base_flags & Q4_STEP_FLAG_MROPE_3D) == 0u))
                : tr->use_gdn_full_stok;
            if (use_full_half) {
                /* v2.0 G2/Q1 (#1288/#1300): Single full-half OP=16|DENSE_BATCHED cmd (8x->1x/half) */
                q4_cmd_t ca;
                q4_cpl_t acpl;
                memset(&acpl, 0, sizeof(acpl));
                if (tp_build_cmd_pass_a_dense_slice(arena, l, h_off, h_tok, 0u, h_tok, is_qsa_l,
                                                    tr->start_pos + tok_off + h_off,
                                                    tr->base_flags, 0ULL, 0ULL, 0ULL,
                                                    true, &ca) != 0) {
                    return -1;
                }
                int arc = tr->submit_cmd(tr->ctx, &ca, &acpl);
                if (arc == Q4_ERR_BAD_OPCODE || acpl.status == Q4_ERR_BAD_OPCODE) {
                    if (out_bad_opcode) *out_bad_opcode = true;
                    return Q4_ERR_BAD_OPCODE;
                }
                if (arc != Q4_OK || acpl.status != Q4_OK) return -1;
                if (io_stats) {
                    if (is_qsa_l) io_stats->two_pass_qsa_full_stok_cmds++;
                    else          io_stats->two_pass_gdn_full_stok_cmds++;
                }
            } else {
                uint32_t sub_in = 0u;
                for (uint32_t ci = 0u; ci < n_h_subs; ci++) {
                    const uint32_t sk = h_subs[ci];
                    uint64_t tok_va = 0ULL, ple_va = 0ULL, p3_va = 0ULL, taps_va = 0ULL;
                    uint32_t flags = tr->base_flags;
                    if (tr->prepare_pass_a_sub) {
                        int prep_rc = tr->prepare_pass_a_sub(tr->ctx, l, tok_off, h_off + sub_in, sk,
                                                             &tok_va, &ple_va, &p3_va, &taps_va, &flags);
                        if (prep_rc != 0) return prep_rc;
                    }
                    q4_cmd_t ca;
                    q4_cpl_t acpl;
                    memset(&acpl, 0, sizeof(acpl));
                    if (tp_build_cmd_pass_a_dense_slice(arena, l, h_off, h_tok, sub_in, sk, is_qsa_l,
                                                        tr->start_pos + tok_off + h_off + sub_in,
                                                        flags, tok_va, ple_va, p3_va,
                                                        false, &ca) != 0) {
                        return -1;
                    }
                    int arc = tr->submit_cmd(tr->ctx, &ca, &acpl);
                    if (arc == Q4_ERR_BAD_OPCODE || acpl.status == Q4_ERR_BAD_OPCODE) {
                        if (out_bad_opcode) *out_bad_opcode = true;
                        return Q4_ERR_BAD_OPCODE;
                    }
                    if (arc != Q4_OK || acpl.status != Q4_OK) return -1;
                    sub_in += sk;
                }
            }
            q4_cmd_t cpost;
            q4_cpl_t post_cpl;
            memset(&post_cpl, 0, sizeof(post_cpl));
            if (tp_build_cmd_dense_post_slice(arena, l, h_off, h_tok,
                                              tr->start_pos + tok_off + h_off,
                                              tr->base_flags,
                                              tr->moe_top_k, tr->moe_norm_cal,
                                              tr->moe_k_train, &cpost) != 0) {
                return -1;
            }
            if (layer_gpu_pb) cpost.accel_mask |= Q4_ACCEL_GPU_PREFILL_MOE;
            int post_rc = tr->submit_cmd(tr->ctx, &cpost, &post_cpl);
            if (post_rc == Q4_ERR_BAD_OPCODE || post_cpl.status == Q4_ERR_BAD_OPCODE) {
                if (out_bad_opcode) *out_bad_opcode = true;
                return Q4_ERR_BAD_OPCODE;
            }
            if (post_rc != Q4_OK || post_cpl.status != Q4_OK) return -1;
            if (tr->out_dense_post_cmds) (*tr->out_dense_post_cmds)++;
            ran_dense = true;
        }
    }

    if (!ran_dense) {
        uint32_t sub_in = 0u;
        for (uint32_t ci = 0u; ci < n_h_subs; ci++) {
            const uint32_t sk = h_subs[ci];
            const uint32_t abs_sub = h_off + sub_in;
            uint64_t tok_va = 0ULL, ple_va = 0ULL, p3_va = 0ULL, taps_va = 0ULL;
            uint32_t flags = tr->base_flags;
            if (tr->prepare_pass_a_sub) {
                int prep_rc = tr->prepare_pass_a_sub(tr->ctx, l, tok_off, abs_sub, sk,
                                                     &tok_va, &ple_va, &p3_va, &taps_va, &flags);
                if (prep_rc != 0) return prep_rc;
            }
            if (taps_va == 0ULL && super_df_va != 0ULL) {
                taps_va = super_df_va + (uint64_t)abs_sub * 10240ULL * sizeof(float);
                flags  |= df2_local_flag;
            }
            q4_cmd_t ca;
            q4_cpl_t acpl;
            memset(&acpl, 0, sizeof(acpl));
            if (q4_two_pass_build_cmd_pass_a(arena, l, abs_sub, sk,
                                             tr->start_pos + tok_off + abs_sub, flags,
                                             tok_va, ple_va, p3_va, taps_va,
                                             tr->moe_top_k, tr->moe_norm_cal,
                                             tr->moe_k_train, &ca) != 0) {
                return -1;
            }
            if (layer_gpu_pb) ca.accel_mask |= Q4_ACCEL_GPU_PREFILL_MOE;
            int arc = tr->submit_cmd(tr->ctx, &ca, &acpl);
            if (arc == Q4_ERR_BAD_OPCODE || acpl.status == Q4_ERR_BAD_OPCODE) {
                if (out_bad_opcode) *out_bad_opcode = true;
                return Q4_ERR_BAD_OPCODE;
            }
            if (arc != Q4_OK || acpl.status != Q4_OK) return -1;
            if (tr->on_pass_a_sub_done && (ci + 1u < n_h_subs || layer_gpu_pb)) {
                if (tr->sync_ctrl) {
                    tr->sync_ctrl(tr->ctx, false);
                    if (io_stats) io_stats->two_pass_ctrl_sync_calls++;
                }
                uint32_t pf_n = tr->on_pass_a_sub_done(
                    tr->ctx, l, abs_sub, sk,
                    arena->router_idx + (size_t)abs_sub * top_k, top_k);
                if (io_stats) io_stats->two_pass_oracle_prefetches += (uint64_t)pf_n;
                if (tr->on_pass_a_flush_hint && n_h_subs >= 4u &&
                    (ci + 3u == n_h_subs || ci + 2u == n_h_subs)) {
                    tr->on_pass_a_flush_hint(tr->ctx, l);
                }
            }
            sub_in += sk;
        }
    }
    if (out_ran_dense) *out_ran_dense = ran_dense;
    return 0;
}

static int tp_extract_greedy_tok(const q4_cpl_t *ecpl, const q4_two_pass_dsp_transport_t *tr) {
    if (!ecpl || !tr || !tr->out_greedy_tok) return -1;
    const uint32_t vocab = tr->vocab_size ? tr->vocab_size : Q4_VOCAB_SIZE;
    if (q4_cpl_extract_greedy_inline(ecpl, 1u, vocab, tr->out_greedy_tok)) {
        if (tr->out_used_greedy_inline) *tr->out_used_greedy_inline = true;
        return 0;
    }
    if (ecpl->n_out >= 1u && ecpl->out_val[3] < vocab) {
        *tr->out_greedy_tok = (int32_t)ecpl->out_val[3];
        return 0;
    }
    if (tr->read_greedy_tok) {
        return tr->read_greedy_tok(tr->ctx, tr->out_greedy_tok);
    }
    return -1;
}

int q4_two_pass_execute_via_cmds(q4_two_pass_arena_t *arena,
                                 const q4_two_pass_dsp_transport_t *tr,
                                 uint32_t total_tok,
                                 uint32_t n_layers,
                                 uint32_t sub_chunk_max,
                                 float *out_logits,
                                 q4_two_pass_stats_t *io_stats,
                                 bool *out_used_fallback) {
    if (out_used_fallback) *out_used_fallback = false;
    if (!arena || !arena->base_ptr || !arena->csr_tok_idx || !arena->csr_weights ||
        !tr || !tr->embed_init || !tr->submit_cmd || total_tok == 0u || n_layers == 0u) {
        return -1;
    }

    const uint32_t arena_ks = arena->layout.k_super;
    const uint32_t k_super  = (tr->max_k_super != 0u && tr->max_k_super < arena_ks)
                            ? tr->max_k_super : arena_ks;
    const uint32_t top_k    = arena->layout.top_k;
    const uint32_t sub_cap  = (sub_chunk_max == 0u || sub_chunk_max > Q4_TWO_PASS_SUB_CHUNK_MAX)
                            ? Q4_TWO_PASS_SUB_CHUNK_MAX : sub_chunk_max;
    if (!q4_k_super_is_valid(arena_ks) || !q4_k_super_is_valid(k_super) ||
        arena->csr_cap_pairs < k_super * top_k) return -1;

    const uint64_t qsa_mask = tr->qsa_layer_mask ? tr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const uint32_t df2_start = (tr->df2_start_pos > tr->start_pos)
                             ? tr->df2_start_pos
                             : q4_two_pass_df_start_pos(tr->start_pos, total_tok);
    bool dense_unsupported = (tr->io_dense_unsupported && *tr->io_dense_unsupported);
    bool bad_opcode_two_pass = false;
    int  rc = 0;

    if (io_stats) {
        io_stats->prefill_mode              = Q4_PREFILL_TWO_PASS;
        io_stats->k_super                   = k_super;
        io_stats->two_pass_dma_buf_mib      = (double)arena->layout.total_bytes / (1024.0 * 1024.0);
        io_stats->two_pass_ctrl_dma_buf_kib = tp_has_ctrl_va(arena)
                                            ? ((double)arena->layout.ctrl_total_bytes / 1024.0) : 0.0;
    }

    const uint32_t n_supers = q4_two_pass_plan_super_chunks(total_tok, k_super, NULL, 0u);
    uint32_t tok_off = 0u;
    for (uint32_t si = 0u; si < n_supers && rc == 0; si++) {
        const uint32_t rem   = total_tok - tok_off;
        const uint32_t s_tok = (rem > k_super) ? k_super : rem;
        const bool is_last_super = (tok_off + s_tok == total_tok);
        const uint32_t super_pos = tr->start_pos + tok_off;
        const bool super_need_df2 = tr->capture_df2_taps &&
                                    ((uint64_t)super_pos + (uint64_t)s_tok > (uint64_t)df2_start);
        const uint64_t super_df_va = super_need_df2
            ? (tr->df2_taps_va ? tr->df2_taps_va
                               : (arena->dsp_vaddr + (uint64_t)arena->layout.dense_io_off))
            : 0ULL;
        const uint32_t df2_local_flag = (super_need_df2 && tr->df2_taps_dsp_local)
                                      ? Q4_STEP_FLAG_TAPS_DSP_LOCAL : 0u;
        /* Wave-13C uses dense_io_main across all 40 layers, so DFlash2 tap capture needs a
         * dedicated df2_taps_va; if df2_taps_va == 0 (tight VA), drop cleanly to Wave-13B
         * on this super-chunk so dense_io_main safely aliases df_taps with 0 B extra RAM! */
        const bool super_use_dense = tr->use_dense_batched && !dense_unsupported &&
                                     (!super_need_df2 || tr->df2_taps_va != 0ULL);

        if (tr->embed_init(tr->ctx, tok_off, s_tok, arena->r_all) != 0) {
            rc = -1;
            break;
        }
        if (tr->sync_arena) {
            tr->sync_arena(tr->ctx, true); /* Flush initial R_all host -> DRAM (1x/super-chunk) */
            if (io_stats) io_stats->two_pass_arena_sync_calls++;
        }

        uint32_t sub_lens[Q4_TWO_PASS_KSUPER_2048 + 2u];
        const uint32_t n_subs = q4_two_pass_plan_sub_chunks(s_tok, sub_cap, sub_lens,
                                                            Q4_TWO_PASS_KSUPER_2048 + 2u);
        if (n_subs == 0u || n_subs > Q4_TWO_PASS_KSUPER_2048 + 2u) {
            rc = -1;
            break;
        }

        uint32_t pp_h0 = 0u, pp_h1 = 0u;
        const bool super_pp_ok = tr->gpu_pass_b_pingpong &&
                                 (tr->gpu_pass_b_launch_slice != NULL) &&
                                 (tr->gpu_pass_b_wait != NULL) &&
                                 q4_two_pass_plan_pingpong_halves(s_tok, k_super, &pp_h0, &pp_h1);
        const uint32_t pp_max_half = (pp_h0 > pp_h1) ? pp_h0 : pp_h1;
        const size_t   pp_ygpu_off = super_pp_ok
            ? q4_two_pass_pingpong_ygpu_rel_off(&arena->layout, pp_max_half,
                                                tr->gpu_ygpu_aliases_dense_io)
            : 0u;
        bool pp_h0_prefetched = false;
        bool pp_h0_ran_dense  = false;

        for (uint32_t l = 0u; l < n_layers && rc == 0; l++) {
            const bool is_qsa_l = (q4_layer_is_qsa(qsa_mask, l) != 0u);
            const q4_two_pass_l39_skip_mode_t l39_mode = q4_two_pass_resolve_l39_skip(
                l, n_layers, is_last_super, s_tok, super_pos,
                tr->base_flags, tr->disable_l39_skip, tr->loop_active,
                tr->has_l39_tap, tr->save_r_trunk_last, tr->mtp_start_pos);
            const uint32_t min_df_l = tr->df2_min_tap_layer ? tr->df2_min_tap_layer : 19u;
            const bool layer_gpu_skip = is_qsa_l ? tr->gpu_pass_b_skip_qsa : tr->gpu_pass_b_skip_gdn;
            const bool layer_gpu_adapt_on = (!tr->gpu_pass_b_is_active || tr->gpu_pass_b_is_active(tr->ctx, l));
            const bool layer_gpu_pb = !layer_gpu_skip &&
                                      layer_gpu_adapt_on &&
                                      (tr->gpu_pass_b_launch && tr->gpu_pass_b_wait) &&
                                      q4_two_pass_gpu_layer_allowed(
                                          tr->gpu_pass_b_active,
                                          tr->gpu_ygpu_aliases_dense_io,
                                          super_use_dense,
                                          super_need_df2,
                                          tr->df2_taps_va,
                                          l,
                                          min_df_l,
                                          l39_mode);

            /* v2.0 C6 (#1225/#1227): 2x1024 Ping-Pong Pass A || GPU Pass B co-execution!
             * Hides GPU Pass B(L, h0) behind NPU Pass B(L, h0) + Pass A(L, h1), and hides
             * GPU Pass B(L, h1) behind NPU Pass B(L, h1) + Pass A(L+1, h0) (+0 B T1 VA, 0 DSP edits!).
             * #1327: If adaptive frac just dropped to 0% after L-1 prefetched h0, drain L cleanly via PP
             * with GPU disabled (no duplicate Pass A(L, h0)), then switch L+1..39 to pure Solo-NPU! */
            if (super_pp_ok && (layer_gpu_pb || pp_h0_prefetched) && l39_mode == Q4_TWO_PASS_L39_SKIP_OFF) {
                bool h0_dense = pp_h0_ran_dense;
                if (!pp_h0_prefetched) {
                    rc = tp_exec_pass_a_slice(arena, tr, tok_off, l, is_qsa_l,
                                              0u, pp_h0, sub_cap, super_use_dense, &dense_unsupported,
                                              super_df_va, df2_local_flag, layer_gpu_pb, io_stats,
                                              &h0_dense, &bad_opcode_two_pass);
                    if (rc != 0) break;
                }
                pp_h0_prefetched = false;
                pp_h0_ran_dense  = false;

                if (tr->sync_ctrl) {
                    tr->sync_ctrl(tr->ctx, false);
                    if (io_stats) io_stats->two_pass_ctrl_sync_calls++;
                } else if (tr->sync_arena) {
                    tr->sync_arena(tr->ctx, false);
                    if (io_stats) io_stats->two_pass_arena_sync_calls++;
                }

                /* ---- Half 0: CSR(h0) -> Launch GPU Pass B(L, h0) -> NPU Pass B(L, h0) + Pass A(L, h1) -> Wait + Epi(h0) ---- */
                uint64_t pp_layer_ovl_ns  = 0ULL;
                uint64_t pp_layer_wait_ns = 0ULL;
                q4_two_pass_csr_t csr0, csr1;
                if (q4_two_pass_build_csr(arena->router_idx, arena->router_w,
                                          pp_h0, top_k, Q4_NUM_EXPERTS,
                                          arena->csr_tok_idx, arena->csr_weights, &csr0) != 0) {
                    rc = -1;
                    break;
                }
                if (arena->csr_offsets) {
                    memcpy(arena->csr_offsets, csr0.off, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t));
                }
                if (tr->before_pass_b) {
                    const uint64_t t_bs0 = (layer_gpu_pb && io_stats) ? q4_now_ns() : 0ULL;
                    tr->before_pass_b(tr->ctx, l);
                    if (layer_gpu_pb && io_stats) {
                        const uint64_t t_bs1 = q4_now_ns();
                        if (t_bs1 >= t_bs0) io_stats->two_pass_gpu_sync_ns += (t_bs1 - t_bs0);
                    }
                }
                bool gpu_l0 = false;
                uint32_t npu_p0 = csr0.total_pairs, gpu_e0 = 0u, gpu_p0 = 0u;
                if (layer_gpu_pb && csr0.total_pairs > 0u) {
                    const uint64_t t_gl0 = io_stats ? q4_now_ns() : 0ULL;
                    int glrc = tr->gpu_pass_b_launch_slice(
                        tr->ctx, l, pp_h0, 0u, pp_ygpu_off,
                        &csr0, arena->csr_tok_idx, arena->csr_weights,
                        arena->csr_offsets, arena->csr_tok_idx, arena->csr_weights,
                        &npu_p0, &gpu_e0, &gpu_p0, &gpu_l0);
                    if (glrc != 0) {
                        gpu_l0 = false; npu_p0 = csr0.total_pairs; gpu_e0 = 0u; gpu_p0 = 0u;
                        if (io_stats) io_stats->two_pass_gpu_fallbacks++;
                    } else if (gpu_l0 && io_stats) {
                        const uint64_t t_gl1 = q4_now_ns();
                        if (t_gl1 >= t_gl0) io_stats->two_pass_gpu_launch_ns += (t_gl1 - t_gl0);
                    }
                }
                const bool need_t0 = gpu_l0 && (io_stats != NULL || tr->gpu_pass_b_feedback != NULL);
                if (!arena->is_rpcmem) {
                    memset(arena->y_routed, 0, (size_t)pp_h0 * Q4_HIDDEN_SIZE * sizeof(float));
                }
                if (npu_p0 > 0u || !gpu_l0) {
                    if (tr->sync_ctrl) {
                        const uint64_t t_sc0 = (gpu_l0 && io_stats) ? q4_now_ns() : 0ULL;
                        tr->sync_ctrl(tr->ctx, true);
                        if (io_stats) {
                            io_stats->two_pass_ctrl_sync_calls++;
                            if (gpu_l0) {
                                const uint64_t t_sc1 = q4_now_ns();
                                if (t_sc1 >= t_sc0) io_stats->two_pass_gpu_sync_ns += (t_sc1 - t_sc0);
                            }
                        }
                    } else if (tr->sync_arena) {
                        tr->sync_arena(tr->ctx, true);
                        if (io_stats) io_stats->two_pass_arena_sync_calls++;
                    }
                    q4_cmd_t cb0;
                    q4_cpl_t bc0;
                    memset(&bc0, 0, sizeof(bc0));
                    if (tp_build_cmd_pass_b_slice(arena, l, 0u, pp_h0,
                                                  tr->start_pos + tok_off, tr->base_flags,
                                                  tr->moe_top_k, tr->moe_norm_cal,
                                                  tr->moe_k_train, &cb0) != 0) {
                        if (gpu_l0) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h0, &d); }
                        rc = -1;
                        break;
                    }
                    const uint64_t t_ov0 = need_t0 ? q4_now_ns() : 0ULL;
                    int brc = tr->submit_cmd(tr->ctx, &cb0, &bc0);
                    if (need_t0) {
                        const uint64_t t_ov1 = q4_now_ns();
                        if (t_ov1 >= t_ov0) {
                            pp_layer_ovl_ns += (t_ov1 - t_ov0);
                            if (io_stats) io_stats->two_pass_gpu_npu_ovl_ns += (t_ov1 - t_ov0);
                        }
                    }
                    if (brc == Q4_ERR_BAD_OPCODE || bc0.status == Q4_ERR_BAD_OPCODE) {
                        if (gpu_l0) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h0, &d); }
                        bad_opcode_two_pass = true;
                        rc = Q4_ERR_BAD_OPCODE;
                        break;
                    }
                    if (brc != Q4_OK || bc0.status != Q4_OK) {
                        if (gpu_l0) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h0, &d); }
                        rc = -1;
                        break;
                    }
                }
                /* Overlap Pass A(L, h1) on NPU while GPU Pass B(L, h0) finishes on Adreno! */
                bool h1_dense = false;
                {
                    const uint64_t t_ov0 = need_t0 ? q4_now_ns() : 0ULL;
                    int parc = tp_exec_pass_a_slice(arena, tr, tok_off, l, is_qsa_l,
                                                    pp_h0, pp_h1, sub_cap, super_use_dense,
                                                    &dense_unsupported, super_df_va, df2_local_flag,
                                                    layer_gpu_pb, io_stats, &h1_dense, &bad_opcode_two_pass);
                    if (need_t0) {
                        const uint64_t t_ov1 = q4_now_ns();
                        if (t_ov1 >= t_ov0) {
                            pp_layer_ovl_ns += (t_ov1 - t_ov0);
                            if (io_stats) io_stats->two_pass_gpu_npu_ovl_ns += (t_ov1 - t_ov0);
                        }
                    }
                    if (parc != 0) {
                        if (gpu_l0) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h0, &d); }
                        rc = parc;
                        break;
                    }
                }
                uint64_t y_gpu_va0 = 0ULL;
                if (gpu_l0) {
                    const uint64_t t_gw0 = need_t0 ? q4_now_ns() : 0ULL;
                    if (tr->gpu_pass_b_wait(tr->ctx, l, pp_h0, &y_gpu_va0) != 0 || y_gpu_va0 == 0ULL) {
                        if (io_stats) io_stats->two_pass_gpu_fallbacks++;
                        rc = -1;
                        break;
                    }
                    if (need_t0) {
                        const uint64_t t_gw1 = q4_now_ns();
                        if (t_gw1 >= t_gw0) {
                            pp_layer_wait_ns += (t_gw1 - t_gw0);
                            if (io_stats) io_stats->two_pass_gpu_wait_ns += (t_gw1 - t_gw0);
                        }
                    }
                }
                {
                    q4_cmd_t ce0;
                    q4_cpl_t ec0;
                    memset(&ec0, 0, sizeof(ec0));
                    if (tp_build_cmd_epilogue_slice(arena, l, 0u, pp_h0,
                                                    tr->start_pos + tok_off, tr->base_flags,
                                                    0ULL, 0ULL, 0ULL, &ce0) != 0) {
                        rc = -1;
                        break;
                    }
                    if (y_gpu_va0 != 0ULL) {
                        ce0.arg[3]      = y_gpu_va0;
                        ce0.accel_mask |= Q4_ACCEL_GPU_PREFILL_MOE;
                        if (npu_p0 == 0u) ce0.arg[1] = 0ULL;
                    }
                    if (super_df_va != 0ULL) {
                        ce0.aux_vaddr = super_df_va;
                        ce0.flags    |= Q4_STEP_FLAG_CAPTURE_TAPS | df2_local_flag;
                    }
                    int erc = tr->submit_cmd(tr->ctx, &ce0, &ec0);
                    if (erc == Q4_ERR_BAD_OPCODE || ec0.status == Q4_ERR_BAD_OPCODE) {
                        bad_opcode_two_pass = true;
                        rc = Q4_ERR_BAD_OPCODE;
                        break;
                    }
                    if (erc != Q4_OK || ec0.status != Q4_OK) { rc = -1; break; }
                }

                /* ---- Half 1: CSR(h1) -> Launch GPU Pass B(L, h1) -> NPU Pass B(L, h1) + Pass A(L+1, h0) -> Wait + Epi(h1) ---- */
                if (tr->sync_ctrl) {
                    tr->sync_ctrl(tr->ctx, false);
                    if (io_stats) io_stats->two_pass_ctrl_sync_calls++;
                } else if (tr->sync_arena) {
                    tr->sync_arena(tr->ctx, false);
                    if (io_stats) io_stats->two_pass_arena_sync_calls++;
                }
                if (q4_two_pass_build_csr(arena->router_idx + (size_t)pp_h0 * top_k,
                                          arena->router_w   + (size_t)pp_h0 * top_k,
                                          pp_h1, top_k, Q4_NUM_EXPERTS,
                                          arena->csr_tok_idx, arena->csr_weights, &csr1) != 0) {
                    rc = -1;
                    break;
                }
                if (arena->csr_offsets) {
                    memcpy(arena->csr_offsets, csr1.off, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t));
                }
                if (tr->before_pass_b) {
                    const uint64_t t_bs0 = (layer_gpu_pb && io_stats) ? q4_now_ns() : 0ULL;
                    tr->before_pass_b(tr->ctx, l);
                    if (layer_gpu_pb && io_stats) {
                        const uint64_t t_bs1 = q4_now_ns();
                        if (t_bs1 >= t_bs0) io_stats->two_pass_gpu_sync_ns += (t_bs1 - t_bs0);
                    }
                }
                bool gpu_l1 = false;
                uint32_t npu_p1 = csr1.total_pairs, gpu_e1 = 0u, gpu_p1 = 0u;
                if (layer_gpu_pb && csr1.total_pairs > 0u) {
                    const uint64_t t_gl0 = io_stats ? q4_now_ns() : 0ULL;
                    int glrc = tr->gpu_pass_b_launch_slice(
                        tr->ctx, l, pp_h1, pp_h0, pp_ygpu_off,
                        &csr1, arena->csr_tok_idx, arena->csr_weights,
                        arena->csr_offsets, arena->csr_tok_idx, arena->csr_weights,
                        &npu_p1, &gpu_e1, &gpu_p1, &gpu_l1);
                    if (glrc != 0) {
                        gpu_l1 = false; npu_p1 = csr1.total_pairs; gpu_e1 = 0u; gpu_p1 = 0u;
                        if (io_stats) io_stats->two_pass_gpu_fallbacks++;
                    } else if (gpu_l1 && io_stats) {
                        const uint64_t t_gl1 = q4_now_ns();
                        if (t_gl1 >= t_gl0) io_stats->two_pass_gpu_launch_ns += (t_gl1 - t_gl0);
                    }
                }
                const bool need_t1 = gpu_l1 && (io_stats != NULL || tr->gpu_pass_b_feedback != NULL);
                if (!arena->is_rpcmem) {
                    memset(arena->y_routed + (size_t)pp_h0 * Q4_HIDDEN_SIZE, 0,
                           (size_t)pp_h1 * Q4_HIDDEN_SIZE * sizeof(float));
                }
                if (npu_p1 > 0u || !gpu_l1) {
                    if (tr->sync_ctrl) {
                        const uint64_t t_sc0 = (gpu_l1 && io_stats) ? q4_now_ns() : 0ULL;
                        tr->sync_ctrl(tr->ctx, true);
                        if (io_stats) {
                            io_stats->two_pass_ctrl_sync_calls++;
                            if (gpu_l1) {
                                const uint64_t t_sc1 = q4_now_ns();
                                if (t_sc1 >= t_sc0) io_stats->two_pass_gpu_sync_ns += (t_sc1 - t_sc0);
                            }
                        }
                    } else if (tr->sync_arena) {
                        tr->sync_arena(tr->ctx, true);
                        if (io_stats) io_stats->two_pass_arena_sync_calls++;
                    }
                    q4_cmd_t cb1;
                    q4_cpl_t bc1;
                    memset(&bc1, 0, sizeof(bc1));
                    if (tp_build_cmd_pass_b_slice(arena, l, pp_h0, pp_h1,
                                                  tr->start_pos + tok_off + pp_h0, tr->base_flags,
                                                  tr->moe_top_k, tr->moe_norm_cal,
                                                  tr->moe_k_train, &cb1) != 0) {
                        if (gpu_l1) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h1, &d); }
                        rc = -1;
                        break;
                    }
                    const uint64_t t_ov0 = need_t1 ? q4_now_ns() : 0ULL;
                    int brc = tr->submit_cmd(tr->ctx, &cb1, &bc1);
                    if (need_t1) {
                        const uint64_t t_ov1 = q4_now_ns();
                        if (t_ov1 >= t_ov0) {
                            pp_layer_ovl_ns += (t_ov1 - t_ov0);
                            if (io_stats) io_stats->two_pass_gpu_npu_ovl_ns += (t_ov1 - t_ov0);
                        }
                    }
                    if (brc == Q4_ERR_BAD_OPCODE || bc1.status == Q4_ERR_BAD_OPCODE) {
                        if (gpu_l1) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h1, &d); }
                        bad_opcode_two_pass = true;
                        rc = Q4_ERR_BAD_OPCODE;
                        break;
                    }
                    if (brc != Q4_OK || bc1.status != Q4_OK) {
                        if (gpu_l1) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h1, &d); }
                        rc = -1;
                        break;
                    }
                }
                /* Pipeline Pass A(L+1, h0) on NPU while GPU Pass B(L, h1) finishes on Adreno! */
                if (l + 1u < n_layers) {
                    const uint32_t nl = l + 1u;
                    const q4_two_pass_l39_skip_mode_t nl39 = q4_two_pass_resolve_l39_skip(
                        nl, n_layers, is_last_super, s_tok, super_pos,
                        tr->base_flags, tr->disable_l39_skip, tr->loop_active,
                        tr->has_l39_tap, tr->save_r_trunk_last, tr->mtp_start_pos);
                    const bool next_qsa  = (q4_layer_is_qsa(qsa_mask, nl) != 0u);
                    const bool next_skip = next_qsa ? tr->gpu_pass_b_skip_qsa : tr->gpu_pass_b_skip_gdn;
                    const bool next_adapt_on = (!tr->gpu_pass_b_is_active || tr->gpu_pass_b_is_active(tr->ctx, nl));
                    const bool next_gpu_pb = !next_skip && next_adapt_on && q4_two_pass_gpu_layer_allowed(
                        tr->gpu_pass_b_active, tr->gpu_ygpu_aliases_dense_io,
                        super_use_dense, super_need_df2, tr->df2_taps_va,
                        nl, min_df_l, nl39);
                    if (next_gpu_pb && nl39 == Q4_TWO_PASS_L39_SKIP_OFF) {
                        const uint64_t t_ov0 = need_t1 ? q4_now_ns() : 0ULL;
                        int parc = tp_exec_pass_a_slice(arena, tr, tok_off, nl, next_qsa,
                                                        0u, pp_h0, sub_cap, super_use_dense,
                                                        &dense_unsupported, super_df_va, df2_local_flag,
                                                        true, io_stats, &pp_h0_ran_dense,
                                                        &bad_opcode_two_pass);
                        if (need_t1) {
                            const uint64_t t_ov1 = q4_now_ns();
                            if (t_ov1 >= t_ov0) {
                                pp_layer_ovl_ns += (t_ov1 - t_ov0);
                                if (io_stats) io_stats->two_pass_gpu_npu_ovl_ns += (t_ov1 - t_ov0);
                            }
                        }
                        if (parc != 0) {
                            if (gpu_l1) { uint64_t d = 0ULL; (void)tr->gpu_pass_b_wait(tr->ctx, l, pp_h1, &d); }
                            rc = parc;
                            break;
                        }
                        pp_h0_prefetched = true;
                    }
                }
                uint64_t y_gpu_va1 = 0ULL;
                if (gpu_l1) {
                    const uint64_t t_gw0 = need_t1 ? q4_now_ns() : 0ULL;
                    if (tr->gpu_pass_b_wait(tr->ctx, l, pp_h1, &y_gpu_va1) != 0 || y_gpu_va1 == 0ULL) {
                        if (io_stats) io_stats->two_pass_gpu_fallbacks++;
                        rc = -1;
                        break;
                    }
                    if (need_t1) {
                        const uint64_t t_gw1 = q4_now_ns();
                        if (t_gw1 >= t_gw0) {
                            pp_layer_wait_ns += (t_gw1 - t_gw0);
                            if (io_stats) io_stats->two_pass_gpu_wait_ns += (t_gw1 - t_gw0);
                        }
                    }
                }
                if ((gpu_l0 || gpu_l1) && tr->gpu_pass_b_feedback) {
                    tr->gpu_pass_b_feedback(tr->ctx, l, pp_layer_wait_ns, pp_layer_ovl_ns);
                }
                {
                    const bool is_last_layer = (l + 1u == n_layers);
                    uint32_t eflags = tr->base_flags;
                    uint64_t h_va = 0ULL, l_va = 0ULL, ot_va = 0ULL;
                    bool want_greedy_ep = false;
                    if (is_last_layer && is_last_super) {
                        if (out_logits && tr->logits_out_va != 0ULL) {
                            eflags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
                            h_va    = tr->hidden_out_va;
                            l_va    = tr->logits_out_va;
                            ot_va   = tr->out_tokens_va;
                        } else if (!out_logits && tr->out_greedy_tok != NULL) {
                            eflags        |= Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                            h_va           = 0ULL;
                            l_va           = 0ULL;
                            ot_va          = tr->out_tokens_va;
                            want_greedy_ep = true;
                        }
                        if (tr->save_r_trunk_last) eflags |= Q4_STEP_FLAG_SAVE_R_TRUNK;
                    }
                    q4_cmd_t ce1;
                    q4_cpl_t ec1;
                    memset(&ec1, 0, sizeof(ec1));
                    if (tp_build_cmd_epilogue_slice(arena, l, pp_h0, pp_h1,
                                                    tr->start_pos + tok_off + pp_h0, eflags,
                                                    h_va, l_va, ot_va, &ce1) != 0) {
                        rc = -1;
                        break;
                    }
                    if (y_gpu_va1 != 0ULL) {
                        ce1.arg[3]      = y_gpu_va1;
                        ce1.accel_mask |= Q4_ACCEL_GPU_PREFILL_MOE;
                        if (npu_p1 == 0u) ce1.arg[1] = 0ULL;
                    }
                    if (super_df_va != 0ULL) {
                        ce1.aux_vaddr = super_df_va + (uint64_t)pp_h0 * 10240ULL * sizeof(float);
                        ce1.flags    |= Q4_STEP_FLAG_CAPTURE_TAPS | df2_local_flag;
                    }
                    int erc = tr->submit_cmd(tr->ctx, &ce1, &ec1);
                    if (erc == Q4_ERR_BAD_OPCODE || ec1.status == Q4_ERR_BAD_OPCODE) {
                        bad_opcode_two_pass = true;
                        rc = Q4_ERR_BAD_OPCODE;
                        break;
                    }
                    if (erc != Q4_OK || ec1.status != Q4_OK) { rc = -1; break; }
                    if (want_greedy_ep && tp_extract_greedy_tok(&ec1, tr) != 0) {
                        rc = -1;
                        break;
                    }
                    if (is_last_layer && tr->on_super_done) {
                        int sdc = tr->on_super_done(tr->ctx, tok_off, s_tok, is_last_super, &ec1);
                        if (sdc != 0) { rc = sdc; break; }
                    }
                }

                if (io_stats) {
                    if (h0_dense || h1_dense) io_stats->two_pass_dense_layers++;
                    if (gpu_l0 || gpu_l1) io_stats->two_pass_gpu_layers++;
                    io_stats->two_pass_gpu_pingpong_layers++;
                    io_stats->two_pass_gpu_experts    += (uint64_t)gpu_e0 + (uint64_t)gpu_e1;
                    io_stats->two_pass_gpu_pairs      += (uint64_t)gpu_p0 + (uint64_t)gpu_p1;
                    io_stats->two_pass_csr_layers++;
                    io_stats->two_pass_active_experts += csr0.n_active_experts + csr1.n_active_experts;
                    io_stats->two_pass_routed_pairs   += csr0.total_pairs + csr1.total_pairs;
                    io_stats->two_pass_hmx_pairs      += csr0.hmx_pairs + csr1.hmx_pairs;
                    if (io_stats->two_pass_active_experts > 0ULL) {
                        io_stats->moe_avg_m_per_expert =
                            (double)io_stats->two_pass_routed_pairs /
                            (double)io_stats->two_pass_active_experts;
                    }
                }
                continue;
            }

            bool ran_dense_13c  = false;

            /* Wave-13C 5-phase path: OP=25 (DENSE_PRE) -> OP=16[DENSE_BATCHED] -> OP=26 (DENSE_POST).
             * Automatically falls back to Wave-13B OP=16 if OP=25 returns Q4_ERR_BAD_OPCODE! */
            if (super_use_dense && !dense_unsupported) {
                q4_cmd_t cpre;
                q4_cpl_t p_cpl;
                memset(&p_cpl, 0, sizeof(p_cpl));
                if (q4_two_pass_build_cmd_dense_pre(arena, l, s_tok,
                                                    tr->start_pos + tok_off,
                                                    tr->base_flags | df2_local_flag,
                                                    super_df_va, &cpre) != 0) {
                    rc = -1;
                    break;
                }
                int prc = tr->submit_cmd(tr->ctx, &cpre, &p_cpl);
                if (prc == Q4_ERR_BAD_OPCODE || p_cpl.status == Q4_ERR_BAD_OPCODE) {
                    if (l == 0u) {
                        dense_unsupported = true;
                        if (tr->io_dense_unsupported) *tr->io_dense_unsupported = true;
                    }
                } else if (prc != Q4_OK || p_cpl.status != Q4_OK) {
                    rc = -1;
                    break;
                } else {
                    if (tr->out_dense_pre_cmds) (*tr->out_dense_pre_cmds)++;
                    /* Phase A2: Causal sequence mixer (G2/Q1 full-s_tok when cap bit set, else <=128 sub-chunks) */
                    const bool use_full_layer = is_qsa_l
                        ? (tr->use_qsa_full_stok && ((tr->base_flags & Q4_STEP_FLAG_MROPE_3D) == 0u))
                        : tr->use_gdn_full_stok;
                    if (use_full_layer) {
                        q4_cmd_t ca;
                        q4_cpl_t acpl;
                        memset(&acpl, 0, sizeof(acpl));
                        if (q4_two_pass_build_cmd_pass_a_dense_full(arena, l, s_tok, is_qsa_l,
                                                                    tr->start_pos + tok_off,
                                                                    tr->base_flags, &ca) != 0) {
                            rc = -1;
                            break;
                        }
                        int arc = tr->submit_cmd(tr->ctx, &ca, &acpl);
                        if (arc == Q4_ERR_BAD_OPCODE || acpl.status == Q4_ERR_BAD_OPCODE) {
                            bad_opcode_two_pass = true;
                            rc = Q4_ERR_BAD_OPCODE;
                            break;
                        }
                        if (arc != Q4_OK || acpl.status != Q4_OK) { rc = -1; break; }
                        if (io_stats) {
                            if (is_qsa_l) io_stats->two_pass_qsa_full_stok_cmds++;
                            else          io_stats->two_pass_gdn_full_stok_cmds++;
                        }
                    } else {
                        uint32_t sub_off = 0u;
                        for (uint32_t ci = 0u; ci < n_subs; ci++) {
                            const uint32_t sk = sub_lens[ci];
                            uint64_t tok_va = 0ULL, ple_va = 0ULL, p3_va = 0ULL, taps_va = 0ULL;
                            uint32_t flags  = tr->base_flags;
                            if (tr->prepare_pass_a_sub) {
                                int prep_rc = tr->prepare_pass_a_sub(tr->ctx, l, tok_off, sub_off, sk,
                                                                     &tok_va, &ple_va, &p3_va, &taps_va, &flags);
                                if (prep_rc != 0) { rc = prep_rc; break; }
                            }
                            q4_cmd_t ca;
                            q4_cpl_t acpl;
                            memset(&acpl, 0, sizeof(acpl));
                            if (q4_two_pass_build_cmd_pass_a_dense(arena, l, s_tok, sub_off, sk, is_qsa_l,
                                                                   tr->start_pos + tok_off + sub_off,
                                                                   flags, tok_va, ple_va, p3_va, &ca) != 0) {
                                rc = -1;
                                break;
                            }
                            int arc = tr->submit_cmd(tr->ctx, &ca, &acpl);
                            if (arc == Q4_ERR_BAD_OPCODE || acpl.status == Q4_ERR_BAD_OPCODE) {
                                bad_opcode_two_pass = true;
                                rc = Q4_ERR_BAD_OPCODE;
                                break;
                            }
                            if (arc != Q4_OK || acpl.status != Q4_OK) { rc = -1; break; }
                            sub_off += sk;
                        }
                    }
                    if (rc != 0) break;

                    if (l39_mode != Q4_TWO_PASS_L39_SKIP_ALL) {
                        /* Phase A3: Post-causal weight-stationary dense (o_proj + mHC_mlp + router + shared) */
                        q4_cmd_t cpost;
                        q4_cpl_t post_cpl;
                        memset(&post_cpl, 0, sizeof(post_cpl));
                        if (q4_two_pass_build_cmd_dense_post(arena, l, s_tok,
                                                             tr->start_pos + tok_off,
                                                             tr->base_flags,
                                                             tr->moe_top_k, tr->moe_norm_cal,
                                                             tr->moe_k_train, &cpost) != 0) {
                            rc = -1;
                            break;
                        }
                        if (layer_gpu_pb) {
                            /* #916/#920: Signal DSP OP=26 to clean x_moe to DDR for Adreno Vulkan Pass B */
                            cpost.accel_mask |= Q4_ACCEL_GPU_PREFILL_MOE;
                        }
                        int post_rc = tr->submit_cmd(tr->ctx, &cpost, &post_cpl);
                        if (post_rc == Q4_ERR_BAD_OPCODE || post_cpl.status == Q4_ERR_BAD_OPCODE) {
                            bad_opcode_two_pass = true;
                            rc = Q4_ERR_BAD_OPCODE;
                            break;
                        }
                        if (post_rc != Q4_OK || post_cpl.status != Q4_OK) { rc = -1; break; }
                        if (tr->out_dense_post_cmds) (*tr->out_dense_post_cmds)++;
                        if (io_stats) io_stats->two_pass_dense_layers++;
                        if (tr->sync_ctrl) {
                            tr->sync_ctrl(tr->ctx, false); /* Refresh <=256 KiB router_idx/w on host */
                            if (io_stats) io_stats->two_pass_ctrl_sync_calls++;
                        } else if (tr->sync_arena) {
                            tr->sync_arena(tr->ctx, false);
                            if (io_stats) io_stats->two_pass_arena_sync_calls++;
                        }
                    } else if (io_stats) {
                        io_stats->two_pass_dense_layers++;
                    }
                    ran_dense_13c = true;
                }
            }

            /* Wave-13B fallback Pass A: standard <=128-tok sub-chunk loop */
            if (!ran_dense_13c) {
                uint32_t sub_off = 0u;
                bool synced_last_ctrl = false;
                for (uint32_t ci = 0u; ci < n_subs; ci++) {
                    const uint32_t sk = sub_lens[ci];
                    uint64_t tok_va = 0ULL, ple_va = 0ULL, p3_va = 0ULL, taps_va = 0ULL;
                    uint32_t flags  = tr->base_flags;
                    if (tr->prepare_pass_a_sub) {
                        int prep_rc = tr->prepare_pass_a_sub(tr->ctx, l, tok_off, sub_off, sk,
                                                             &tok_va, &ple_va, &p3_va, &taps_va, &flags);
                        if (prep_rc != 0) { rc = prep_rc; break; }
                    }
                    if (taps_va == 0ULL && super_df_va != 0ULL) {
                        taps_va = super_df_va + (uint64_t)sub_off * 10240ULL * sizeof(float);
                        flags  |= df2_local_flag;
                    }
                    q4_cmd_t ca;
                    q4_cpl_t acpl;
                    memset(&acpl, 0, sizeof(acpl));
                    if (q4_two_pass_build_cmd_pass_a(arena, l, sub_off, sk,
                                                     tr->start_pos + tok_off + sub_off, flags,
                                                     tok_va, ple_va, p3_va, taps_va,
                                                     tr->moe_top_k, tr->moe_norm_cal,
                                                     tr->moe_k_train, &ca) != 0) {
                        rc = -1;
                        break;
                    }
                    if (layer_gpu_pb) {
                        /* #916/#920: Signal DSP OP=16 to clean x_moe sub-chunk to DDR for Adreno Pass B */
                        ca.accel_mask |= Q4_ACCEL_GPU_PREFILL_MOE;
                    }
                    int arc = tr->submit_cmd(tr->ctx, &ca, &acpl);
                    if (arc == Q4_ERR_BAD_OPCODE || acpl.status == Q4_ERR_BAD_OPCODE) {
                        bad_opcode_two_pass = true;
                        rc = Q4_ERR_BAD_OPCODE;
                        break;
                    }
                    if (arc != Q4_OK || acpl.status != Q4_OK) { rc = -1; break; }
                    /* #843: Wave-13B exact-oracle Pass A || UFS prefetch!
                     * #877: Skip prefix L39 oracle prefetches when L39 skip is active.
                     * #950/#953: Under --gpu-pass-b, ALSO prefetch the final sub-chunk (ci == n_subs - 1)
                     * so its cold experts overlap CSR build + Vulkan Pass-B launch (~1 ms head start!)
                     * before OP=17 launches on the shorter 66% NPU hit list! */
                    if (l39_mode == Q4_TWO_PASS_L39_SKIP_OFF &&
                        tr->on_pass_a_sub_done && (ci + 1u < n_subs || layer_gpu_pb)) {
                        if (tr->sync_ctrl) {
                            tr->sync_ctrl(tr->ctx, false);
                            if (io_stats) io_stats->two_pass_ctrl_sync_calls++;
                            if (ci + 1u == n_subs) synced_last_ctrl = true;
                        }
                        uint32_t pf_n = tr->on_pass_a_sub_done(
                            tr->ctx, l, sub_off, sk,
                            arena->router_idx + (size_t)sub_off * top_k, top_k);
                        if (io_stats) io_stats->two_pass_oracle_prefetches += (uint64_t)pf_n;
                        /* #850: Overlap dirty slab DMA_BUF_IOCTL_SYNC on a background worker
                         * during the final 2-3 Pass A sub-chunks (0 ms main-thread stall at OP=17!). */
                        if (tr->on_pass_a_flush_hint && n_subs >= 4u &&
                            (ci + 3u == n_subs || ci + 2u == n_subs)) {
                            tr->on_pass_a_flush_hint(tr->ctx, l);
                        }
                    }
                    sub_off += sk;
                }
                if (rc != 0) break;
                if (l39_mode != Q4_TWO_PASS_L39_SKIP_ALL) {
                    if (tr->sync_ctrl) {
                        if (!synced_last_ctrl) {
                            tr->sync_ctrl(tr->ctx, false); /* Refresh <=256 KiB router_idx/w on host */
                            if (io_stats) io_stats->two_pass_ctrl_sync_calls++;
                        }
                    } else if (tr->sync_arena) {
                        tr->sync_arena(tr->ctx, false);
                        if (io_stats) io_stats->two_pass_arena_sync_calls++;
                    }
                }
            }

            /* #877: 0-ULP dead L39 prefix MoE skip on non-final super-chunks:
             * Pass A already wrote L39 QSA KV cache for all s_tok tokens; skip OP=17 & OP=18! */
            if (l39_mode == Q4_TWO_PASS_L39_SKIP_ALL) {
                if (io_stats) io_stats->two_pass_l39_skipped_supers++;
                if (tr->on_super_done) {
                    q4_cpl_t skip_cpl;
                    memset(&skip_cpl, 0, sizeof(skip_cpl));
                    skip_cpl.status      = Q4_OK;
                    skip_cpl.out_seq_len = tr->start_pos + tok_off + s_tok;
                    int sdc = tr->on_super_done(tr->ctx, tok_off, s_tok, is_last_super, &skip_cpl);
                    if (sdc != 0) { rc = sdc; break; }
                }
                continue;
            }

            /* Build deterministic flat uint16_t CSR across the super-chunk
             * (#877: strictly token s_tok - 1 on final-super L39 -> <=top_k experts!) */
            q4_two_pass_csr_t csr;
            if (l39_mode == Q4_TWO_PASS_L39_SKIP_LAST_TOK_ONLY) {
                if (tr->on_pass_a_sub_done) {
                    uint32_t pf_n = tr->on_pass_a_sub_done(
                        tr->ctx, l, s_tok - 1u, 1u,
                        arena->router_idx + (size_t)(s_tok - 1u) * top_k, top_k);
                    if (io_stats) io_stats->two_pass_oracle_prefetches += (uint64_t)pf_n;
                    if (tr->on_pass_a_flush_hint) {
                        tr->on_pass_a_flush_hint(tr->ctx, l);
                    }
                }
                if (q4_two_pass_build_csr_single_tok(arena->router_idx, arena->router_w,
                                                     s_tok, s_tok - 1u, top_k, Q4_NUM_EXPERTS,
                                                     arena->csr_tok_idx, arena->csr_weights, &csr) != 0) {
                    rc = -1;
                    break;
                }
                if (io_stats) io_stats->two_pass_l39_last_tok_only++;
            } else {
                if (q4_two_pass_build_csr(arena->router_idx, arena->router_w,
                                          s_tok, top_k, Q4_NUM_EXPERTS,
                                          arena->csr_tok_idx, arena->csr_weights, &csr) != 0) {
                    rc = -1;
                    break;
                }
            }
            if (arena->csr_offsets) {
                memcpy(arena->csr_offsets, csr.off, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t));
            }

            /* Flush deferred Pass-A prefetches BEFORE GPU T2 query & OP=17 so all newly staged
             * Tier-2 dma40 slabs are t2_ready==1 & synced to DDR for BOTH NPU and Adreno GPU! */
            if (tr->before_pass_b) {
                const uint64_t t_bs0 = (layer_gpu_pb && io_stats) ? q4_now_ns() : 0ULL;
                tr->before_pass_b(tr->ctx, l); /* #843: 1 batched dmabuf_flush_write/dirty fd before OP=17 */
                if (layer_gpu_pb && io_stats) {
                    const uint64_t t_bs1 = q4_now_ns();
                    if (t_bs1 >= t_bs0) io_stats->two_pass_gpu_sync_ns += (t_bs1 - t_bs0);
                }
            }

            /* Engine v1.2.0 (#916): Optional disjoint NPU || Adreno Vulkan CoopMat FP16 launch.
             * On launch success, arena->csr_* holds npu_csr while Adreno runs gpu_csr concurrently! */
            bool     gpu_launched = false;
            uint32_t npu_pairs    = csr.total_pairs;
            uint32_t gpu_experts  = 0u;
            uint32_t gpu_pairs    = 0u;
            if (layer_gpu_pb && csr.total_pairs > 0u) {
                const uint64_t t_gl0 = io_stats ? q4_now_ns() : 0ULL;
                int glrc = tr->gpu_pass_b_launch(
                    tr->ctx, l, s_tok,
                    &csr, arena->csr_tok_idx, arena->csr_weights,
                    arena->csr_offsets, arena->csr_tok_idx, arena->csr_weights,
                    &npu_pairs, &gpu_experts, &gpu_pairs, &gpu_launched);
                if (glrc != 0) {
                    gpu_launched = false;
                    npu_pairs    = csr.total_pairs;
                    gpu_experts  = 0u;
                    gpu_pairs    = 0u;
                    if (io_stats) io_stats->two_pass_gpu_fallbacks++;
                } else if (gpu_launched && io_stats) {
                    const uint64_t t_gl1 = q4_now_ns();
                    if (t_gl1 >= t_gl0) io_stats->two_pass_gpu_launch_ns += (t_gl1 - t_gl0);
                }
            }

            /* Phase B: Pooled Routed MoE (y_routed was dead dense_io_tail after A2; zeroed here / on DSP!) */
            const bool need_gpu_timing = gpu_launched && (io_stats != NULL || tr->gpu_pass_b_feedback != NULL);
            uint64_t layer_ovl_ns  = 0ULL;
            uint64_t layer_wait_ns = 0ULL;
            if (!arena->is_rpcmem) {
                memset(arena->y_routed, 0, (size_t)s_tok * Q4_HIDDEN_SIZE * sizeof(float));
            }
            if (npu_pairs > 0u || !gpu_launched) {
                if (tr->sync_ctrl) {
                    const uint64_t t_sc0 = (gpu_launched && io_stats) ? q4_now_ns() : 0ULL;
                    tr->sync_ctrl(tr->ctx, true); /* Flush <=256 KiB flat u16 CSR host -> DRAM */
                    if (io_stats) {
                        io_stats->two_pass_ctrl_sync_calls++;
                        if (gpu_launched) {
                            const uint64_t t_sc1 = q4_now_ns();
                            if (t_sc1 >= t_sc0) io_stats->two_pass_gpu_sync_ns += (t_sc1 - t_sc0);
                        }
                    }
                } else if (tr->sync_arena) {
                    const uint64_t t_sa0 = (gpu_launched && io_stats) ? q4_now_ns() : 0ULL;
                    tr->sync_arena(tr->ctx, true);
                    if (io_stats) {
                        io_stats->two_pass_arena_sync_calls++;
                        if (gpu_launched) {
                            const uint64_t t_sa1 = q4_now_ns();
                            if (t_sa1 >= t_sa0) io_stats->two_pass_gpu_sync_ns += (t_sa1 - t_sa0);
                        }
                    }
                }
                q4_cmd_t cb;
                q4_cpl_t bcpl;
                memset(&bcpl, 0, sizeof(bcpl));
                if (q4_two_pass_build_cmd_pass_b(arena, l, s_tok,
                                                 tr->start_pos + tok_off, tr->base_flags,
                                                 tr->moe_top_k, tr->moe_norm_cal,
                                                 tr->moe_k_train, &cb) != 0) {
                    if (gpu_launched) {
                        uint64_t dummy_va = 0ULL;
                        (void)tr->gpu_pass_b_wait(tr->ctx, l, s_tok, &dummy_va);
                    }
                    rc = -1;
                    break;
                }
                const uint64_t t_ovl0 = need_gpu_timing ? q4_now_ns() : 0ULL;
                int brc = tr->submit_cmd(tr->ctx, &cb, &bcpl);
                if (need_gpu_timing) {
                    const uint64_t t_ovl1 = q4_now_ns();
                    if (t_ovl1 >= t_ovl0) {
                        layer_ovl_ns = t_ovl1 - t_ovl0;
                        if (io_stats) io_stats->two_pass_gpu_npu_ovl_ns += layer_ovl_ns;
                    }
                }
                if (brc == Q4_ERR_BAD_OPCODE || bcpl.status == Q4_ERR_BAD_OPCODE) {
                    if (gpu_launched) {
                        uint64_t dummy_va = 0ULL;
                        (void)tr->gpu_pass_b_wait(tr->ctx, l, s_tok, &dummy_va);
                    }
                    bad_opcode_two_pass = true;
                    rc = Q4_ERR_BAD_OPCODE;
                    break;
                }
                if (brc != Q4_OK || bcpl.status != Q4_OK) {
                    if (gpu_launched) {
                        uint64_t dummy_va = 0ULL;
                        (void)tr->gpu_pass_b_wait(tr->ctx, l, s_tok, &dummy_va);
                    }
                    rc = -1;
                    break;
                }
            }

            /* Wait on concurrent Adreno Vulkan Pass B before OP=18 epilogue fuse */
            uint64_t y_gpu_va = 0ULL;
            if (gpu_launched) {
                const uint64_t t_gw0 = need_gpu_timing ? q4_now_ns() : 0ULL;
                if (tr->gpu_pass_b_wait(tr->ctx, l, s_tok, &y_gpu_va) != 0 || y_gpu_va == 0ULL) {
                    if (io_stats) io_stats->two_pass_gpu_fallbacks++;
                    rc = -1;
                    break;
                }
                if (need_gpu_timing) {
                    const uint64_t t_gw1 = q4_now_ns();
                    if (t_gw1 >= t_gw0) {
                        layer_wait_ns = t_gw1 - t_gw0;
                        if (io_stats) io_stats->two_pass_gpu_wait_ns += layer_wait_ns;
                    }
                }
                if (io_stats) {
                    io_stats->two_pass_gpu_layers++;
                    io_stats->two_pass_gpu_experts += (uint64_t)gpu_experts;
                    io_stats->two_pass_gpu_pairs   += (uint64_t)gpu_pairs;
                }
                if (tr->gpu_pass_b_feedback) {
                    tr->gpu_pass_b_feedback(tr->ctx, l, layer_wait_ns, layer_ovl_ns);
                }
            }

            /* Phase E: Epilogue mHC y_routed (+ optional y_gpu) merge (+ L39 final collapse & lm_head on last super) */
            {
                const bool is_last_layer = (l + 1u == n_layers);
                uint32_t eflags = tr->base_flags;
                uint64_t h_va = 0ULL, l_va = 0ULL, ot_va = 0ULL;
                bool want_greedy_ep = false;
                if (is_last_layer && is_last_super) {
                    if (out_logits && tr->logits_out_va != 0ULL) {
                        eflags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
                        h_va    = tr->hidden_out_va;
                        l_va    = tr->logits_out_va;
                        ot_va   = tr->out_tokens_va;
                    } else if (!out_logits && tr->out_greedy_tok != NULL) {
                        /* #1327: Greedy inline argmax fast path (logits_out_vaddr=0 -> SPLIT_W6_hi2 ~10-15ms!) */
                        eflags        |= Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                        h_va           = 0ULL;
                        l_va           = 0ULL;
                        ot_va          = tr->out_tokens_va;
                        want_greedy_ep = true;
                    }
                    if (tr->save_r_trunk_last) {
                        eflags |= Q4_STEP_FLAG_SAVE_R_TRUNK;
                    }
                }
                q4_cmd_t ce;
                q4_cpl_t ecpl;
                memset(&ecpl, 0, sizeof(ecpl));
                if (q4_two_pass_build_cmd_epilogue(arena, l, s_tok,
                                                   tr->start_pos + tok_off, eflags,
                                                   h_va, l_va, ot_va, &ce) != 0) {
                    rc = -1;
                    break;
                }
                if (y_gpu_va != 0ULL) {
                    /* #916/#920: Fused 1-pass HVX epilogue: y_routed + y_gpu (arg[1]=0ULL when GPU-only) */
                    ce.arg[3]      = y_gpu_va;
                    ce.accel_mask |= Q4_ACCEL_GPU_PREFILL_MOE;
                    if (npu_pairs == 0u) {
                        ce.arg[1] = 0ULL;
                    }
                }
                if (super_df_va != 0ULL) {
                    ce.aux_vaddr = super_df_va;
                    ce.flags    |= Q4_STEP_FLAG_CAPTURE_TAPS | df2_local_flag;
                }
                int erc = tr->submit_cmd(tr->ctx, &ce, &ecpl);
                if (erc == Q4_ERR_BAD_OPCODE || ecpl.status == Q4_ERR_BAD_OPCODE) {
                    bad_opcode_two_pass = true;
                    rc = Q4_ERR_BAD_OPCODE;
                    break;
                }
                if (erc != Q4_OK || ecpl.status != Q4_OK) { rc = -1; break; }
                if (want_greedy_ep && tp_extract_greedy_tok(&ecpl, tr) != 0) {
                    rc = -1;
                    break;
                }
                if (is_last_layer && tr->on_super_done) {
                    int sdc = tr->on_super_done(tr->ctx, tok_off, s_tok, is_last_super, &ecpl);
                    if (sdc != 0) { rc = sdc; break; }
                }
            }

            if (io_stats) {
                io_stats->two_pass_csr_layers++;
                io_stats->two_pass_active_experts += csr.n_active_experts;
                io_stats->two_pass_routed_pairs   += csr.total_pairs;
                io_stats->two_pass_hmx_pairs      += csr.hmx_pairs;
                if (io_stats->two_pass_active_experts > 0ULL) {
                    io_stats->moe_avg_m_per_expert =
                        (double)io_stats->two_pass_routed_pairs /
                        (double)io_stats->two_pass_active_experts;
                }
            }
        }
        if (rc != 0) break;

        if (is_last_super && out_logits && tr->read_logits) {
            rc = tr->read_logits(tr->ctx, out_logits);
            if (rc != 0) break;
        }

        if (io_stats) {
            io_stats->two_pass_super_chunks++;
            io_stats->two_pass_sub_chunks += n_subs;
            io_stats->two_pass_tokens     += s_tok;
        }
        tok_off += s_tok;
    }

    if (rc == Q4_ERR_BAD_OPCODE || bad_opcode_two_pass) {
        if (io_stats) {
            io_stats->two_pass_super_chunks   = 0ULL;
            io_stats->two_pass_sub_chunks     = 0ULL;
            io_stats->two_pass_tokens         = 0ULL;
            io_stats->two_pass_csr_layers     = 0ULL;
            io_stats->two_pass_active_experts = 0ULL;
            io_stats->two_pass_routed_pairs   = 0ULL;
            io_stats->two_pass_hmx_pairs      = 0ULL;
            io_stats->two_pass_dense_layers       = 0ULL;
            io_stats->two_pass_gdn_full_stok_cmds = 0ULL;
            io_stats->two_pass_qsa_full_stok_cmds = 0ULL;
            io_stats->two_pass_l39_skipped_supers = 0ULL;
            io_stats->two_pass_l39_last_tok_only  = 0ULL;
            io_stats->moe_avg_m_per_expert        = 0.0;
        }
        if (out_used_fallback) *out_used_fallback = true;
        if (tr->fallback_chunked) {
            return tr->fallback_chunked(tr->ctx, out_logits);
        }
        return Q4_ERR_BAD_OPCODE;
    }
    return rc;
}

static void kv_bpt_for_dsp(uint32_t kv_fmt, uint64_t *k_bpt, uint64_t *v_bpt, uint64_t *s_bpt) {
    /* Matches dsp/qsa_attn.c qsa_kv_store exact byte strides */
    if (kv_fmt == Q4_KV_FMT_K8V4_G64) {
        *k_bpt = 512ULL; *v_bpt = 256ULL; *s_bpt = 32ULL;
    } else if (kv_fmt == Q4_KV_FMT_INT8_SYM) {
        *k_bpt = 512ULL; *v_bpt = 512ULL; *s_bpt = 32ULL;
    } else {
        *k_bpt = 1024ULL; *v_bpt = 1024ULL; *s_bpt = 0ULL;
    }
}

/* ---- Tracked Tier-1 named slab ---- */
typedef struct q4_slab {
    uint8_t *host_ptr;
    uint64_t dsp_va;
    uint64_t file_base_off;
    size_t   size_bytes;
    int32_t  dmabuf_fd;
    uint32_t kind;
    uint32_t flags;
    bool     is_rpcmem;
    bool     dsp_mapped;
    bool     dsp_va_mapped;
} q4_slab_t;

/* #401 Wave-4 §4.2: Double-buffered chunk & ViT-overlapped prompt PLE prefetch slot */
typedef struct q4_ple_prefill_slot {
    float    *buf;          /* [cap_tok * Q4_PLE_TOTAL_DIM], freed on clear/close (0 B decode RAM!) */
    uint32_t  cap_tok;
    uint32_t  start_pos;    /* start index inside hist_tokens */
    uint32_t  n_tok;        /* exact token count prefetched */
    int       job_id;       /* >= 0 while async job in-flight, -1 otherwise */
    bool      valid;        /* true while slot holds active/ready PLE */
    bool      waited;       /* true once q4_engram_wait_ex has completed */
    uint64_t  tok_hash;     /* mix64 prefix hash for 100% safety */
    /* #811: 0-collision prefix match for K<=8 DFlash2/MTP verify prefetch (supports DSpark trimming!) */
    bool      has_small_toks;
    int32_t   small_ctx[2];                /* [t_{start_pos-2}, t_{start_pos-1}] (-1 if OOB) */
    int32_t   small_toks[Q4_MAX_VERIFY_K]; /* exact prefetched token IDs [0..n_tok-1] */
} q4_ple_prefill_slot_t;

static _Atomic uint64_t g_q4_engine_owner_epoch_seq = 0ULL;

struct q4_engine {
    uint64_t            owner_epoch; /* #1090: strictly monotonic non-zero engine identity */
    q4_engine_config_t  cfg;
    q4_hw_info_t        hw;
    bool                use_dsp;
    bool                dsp_ring_active;

    /* Loaded container metadata (.q4rm / .q4d / .q4m) */
    bool                has_rm;
    q4_rm_header_t      rm_hdr;
    q4_tensor_desc_t   *rm_tensors;
    q4_expert_desc_t   *rm_experts;

    bool                has_df;
    q4_dflash2_header_t df_hdr;
    q4_tensor_desc_t   *df_tensors;

    bool                has_mtp_file;
    q4_mtp_header_t     mtp_hdr;

    /* Wave-6: optional Q4LP zero-LoRA loop sidecar */
    bool                has_loop;
    bool                has_loop_mapped;
    q4_loop_header_t    loop_hdr;
    uint64_t            loop_file_bytes;
    q4_loop_mode_t      active_loop_mode;
    uint64_t            turn_loop_passes;
    uint64_t            turn_loop_p1;
    uint64_t            turn_loop_p2;
    uint64_t            turn_loop_tokens;

    q4_tokenizer_t     *tok;
    q4_engram_ctx_t    *engram;
    q4_expert_cache_t  *ecache;
    q4_kv_cache_t      *kv_spill;
    q4_prefix_cache_t  *prefix_cache;
    int32_t             ascii_tok[128]; /* valid printable token IDs for --cpu-ref */

    /* Named Tier-1 resident slabs (mapped into 32-bit DSP VA <= 3.50 GiB) */
    q4_slab_t           slabs[Q4_MAX_MEM_REGIONS];
    uint32_t            n_slabs;
    q4_rpc_chunk_desc_t t1_staging_chunk;
    bool                has_t1_staging;

    /* Tier-1 hot expert cache slabs & Tier-2 warm host RAM slabs */
    q4_rpc_chunk_desc_t t1_chunks[Q4_MAX_MEM_REGIONS];
    uint32_t            n_t1_chunks;
    q4_rpc_chunk_desc_t t2_chunks[Q4_MAX_MEM_REGIONS];
    bool                t2_chunk_is_rpcmem[Q4_MAX_MEM_REGIONS];
    bool                t2_chunk_dsp_mapped[Q4_MAX_MEM_REGIONS];
    bool                t2_chunk_va_mapped[Q4_MAX_MEM_REGIONS];
    uint32_t            n_t2_chunks;
    bool                t2_is_rpcmem;
    bool                prefill_gpu_ready; /* Wave-10 V5: Adreno 840 OpenCL FITQ32 prefill bound */

    /* Uncached 64 KiB persistent IPC ring */
    q4_ipc_ring_t      *ring;
    uint64_t            ring_dsp_va;
    int32_t             ring_fd;
    bool                ring_is_rpcmem;
    bool                ring_dsp_mapped;
    bool                ring_va_mapped;

    /* Shared slot table + IO scratch convenience pointers */
    q4_io_layout_t      io_lo;
    uint8_t            *io_scratch_host;
    uint64_t            io_scratch_dsp;
    int32_t             io_scratch_fd;
    /* Wave-15A-2: 128 KiB fast-sync Q4_RGN_IO_CTRL slab + Q4_OP_PING capability bits */
    q4_io_ctrl_slab_t  *io_ctrl_host;
    uint64_t            io_ctrl_dsp;
    int32_t             io_ctrl_fd;
    int                 io_ctrl_slab_idx;
    bool                io_ctrl_owned_host;
    bool                io_ctrl_mask_valid;
    uint32_t            dsp_caps;
    bool                spec_fused_unsupported;
    bool                mock_fused_spec;
    bool                tree_verify_unsupported;
    bool                mock_tree_verify;
    bool                mock_tree_bimodal;
    uint64_t            cpu_ref_verify_hashes[Q4_MAX_VERIFY_K];
    uint32_t            cpu_ref_verify_k;
    uint64_t            spec_fused_calls;
    uint64_t            spec_fused_zero_draft_calls;
    uint64_t            spec_fused_fallback_calls;
    int                 exp_slot_slab_idx;
    uint32_t            res_ctx_len;
    uint32_t            r_trunk_last_idx;
    uint64_t            t1_used_bytes;
    uint64_t            t1_cap_bytes;
    uint64_t            tot_alloc_bytes;
    bool                has_df_mapped;
    bool                has_mtp_mapped;
    /* Wave-9 Pillar 1: Paged 1M QSA KV slab context + lazy 40-bit EXT_VA40 indexer (v81 only) */
    bool                    kv_paged;
    int                     kv_slab_idx;
    int                     state_slab_idx;
    /* BS-A5: runtime .q4sc dense attention overlay metadata */
    bool                    has_dense_overlay;
    bool                    dense_overlay_failed;
    uint32_t                dense_overlay_count;
    uint8_t                 dense_overlay_sha256[32];
    q4_kv_paging_host_ctx_t kv_mb_ctx;
    uint8_t                *idx_ext40_ptr;
    int32_t                 idx_ext40_fd;
    uint64_t                idx_ext40_va;
    size_t                  idx_ext40_bytes;
    uint64_t                idx_ext40_layer_stride_b;
    uint32_t                idx_ext40_cap_toks;
    bool                    idx_ext40_is_rpcmem;
    bool                    idx_ext40_dsp_mapped;
    bool                    idx_ext40_va_mapped;
    /* #260: transient per-turn multimodal vision state (0 bytes / inactive on text-only turns) */
    bool                vis_active;
    const float *const *vis_emb_rows;
    const int32_t      *vis_pos3d;
    uint32_t            vis_n_prompt;
    int32_t             vis_mrope_delta;

#if defined(Q4_USE_DSP_HOST_REF)
    bool                href_active;
    q4_engine_ctx_t     href_ctx;
    q4_mem_region_t     href_regions[Q4_MAX_MEM_REGIONS];
    q4_state_desc_t     href_state;
    uint8_t            *href_dense;
    uint8_t            *href_lm_head;
    uint8_t            *href_mtp_dense;
    uint8_t            *href_df_xform;
    uint8_t            *href_gdn_state;
    uint8_t            *href_kv_buf;
    uint8_t            *href_ckpt_buf;
    uint8_t            *href_loop_slab;
    size_t              href_ckpt_bytes;
    float               href_r_mtp[8192];
    int                 href_rm_fd;
    int                 href_df_fd;
#endif

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    remote_handle64     dsp_h;
    bool                dsp_open;
    pthread_t           ring_thread;
    bool                ring_thread_running;
    pthread_mutex_t     ring_mu;
    pthread_cond_t      ring_cv;
    bool                ring_sync_init;
    bool                ring_stop_req;
    bool                ring_in_rpc;
    uint32_t            ring_active_waiters;
    uint64_t            ring_reentries;
    uint64_t            ring_cmds_done;
    uint64_t            ring_total_pcycles;
    _Atomic int         ring_loop_rc;
    _Atomic bool        ring_loop_exited;
#endif

    /* Sequence & DeltaNet checkpoint/rollback state */
    uint32_t            kv_pos;
    uint32_t            dflash2_kv_pos;
    uint32_t            ckpt_pos;
    uint64_t            ckpt_state_hash;
    uint64_t            cur_state_hash;
    uint64_t            rollback_count;
    int32_t             last_token;
    /* #1047 Phase A: rolling token history + 3-token Engram n-gram window + cached model fp */
    int32_t             last_ngram[3];
    int32_t            *hist_tokens;
    uint32_t            hist_len;
    uint32_t            hist_cap;
    int32_t             verify_pending_toks[Q4_MAX_VERIFY_K];
    uint32_t            verify_pending_start;
    uint32_t            verify_pending_k;
    uint8_t             model_fp_sha256[32];
    bool                model_fp_valid;
    uint32_t            taps_valid_pos;
    uint64_t            last_dsp_pcycles;
    uint64_t            last_dsp_miss_pcycles;
    q4_prof_t           cum_prof;        /* #136: summed stage breakdown printed under -v */
    uint64_t            cum_prof_steps;
    uint64_t            ple_wait_ns;     /* #150/#154: cumulative wall ns blocked in q4_engram_wait */
    uint64_t            ple_wait_calls;
    /* #401 Wave-4 §4.2: Disjoint-bus 2T Q4E2 Engram overlap state & telemetry */
    q4_ple_prefill_slot_t ple_slots[2];  /* double-buffered eng_buf[2] for multi-chunk prefill */
    q4_ple_prefill_slot_t ple_prompt;    /* full-prompt slot overlapped behind 27L ViT */
    int32_t            *ple_prompt_ids;  /* exact prompt token copy for 0-collision verification */
    uint32_t            ple_next_slot;
    double              ple_k1_ema_us;   /* rolling K=1 Engram work latency EMA (guard >120 us) */
    uint64_t            ple_k1_samples;
    uint64_t            ple_k1_ovl_triggers;
    double              ple_verify_ema_us; /* #811: rolling K=2..8 verify Engram EMA (guard >150 us) */
    uint64_t            ple_verify_samples;
    uint64_t            ple_verify_ovl_triggers;
    float              *ple_small_buf;     /* #811: reusable 64 KiB [K<=8, 2048] PLE buffer (0 malloc/step!) */
    uint64_t            ple_ovl_saved_ns;/* cumulative wall ns hidden via async Q4E2 overlap */
    uint64_t            ple_ovl_hits;
    uint8_t             moe_top_k;       /* #379 Pillar 1: resolved active r (1..16, def 8) */
    uint8_t             moe_k_train;     /* #379 Pillar 1: resolved training k_train (def 8) */
    uint8_t             moe_norm_cal;    /* #379 Pillar 1: Q4_MOE_CAL_OFF | TOKEN_ALPHA */
    /* Wave-13B/13C: Reusable host dma_buf arena & telemetry for two-pass K_super prefill */
    uint32_t            dsp_max_batch_k; /* #832: resolved Q4_OP_INIT max_batch_k (32/64/128) */
    uint32_t            two_pass_effective_k_super; /* #864: DSP-cap-clamped k_super (<= 1024 if !K2048) */
    q4_two_pass_arena_t two_pass_arena;
    q4_two_pass_stats_t two_pass_stats;
    bool                two_pass_dsp_unsupported;
    bool                two_pass_dense_unsupported;
    /* #743: Optional [k_super, 10240] FP32 32-bit DSP VA taps buffer for Two-Pass + DFlash2
     * (20.00 MiB @ 512 / 40.00 MiB @ 1024; strictly 0 B unless --prefill-mode two-pass + DFlash2!) */
    uint8_t            *tp_df_taps_ptr;
    uint64_t            tp_df_taps_va;
    int32_t             tp_df_taps_fd;
    size_t              tp_df_taps_bytes;
    bool                tp_df_taps_is_rpcmem;
    bool                tp_df_taps_dsp_mapped;
    bool                tp_df_taps_va_mapped;
    /* #916/#944: Optional [k_super, 2048] FP32 32-bit DSP VA y_gpu buffer + Vulkan CoopMat Pass B executor
     * (strictly 0 B when --gpu-pass-b OFF; #944 aliases arena.dense_io_off for +0 B T1 VA / RAM!). */
    uint8_t            *tp_ygpu_ptr;
    uint64_t            tp_ygpu_va;
    int32_t             tp_ygpu_fd;
    size_t              tp_ygpu_byte_off;
    size_t              tp_ygpu_bytes;
    bool                tp_ygpu_is_rpcmem;
    bool                tp_ygpu_dsp_mapped;
    bool                tp_ygpu_va_mapped;
    bool                tp_ygpu_aliases_dense_io;
    q4_tier2_gpu_t     *tp_gpu_vk;
    bool                tp_gpu_pass_b_ready;
    bool                gpu_pass_b_frac_locked;
    int32_t             gpu_pass_b_frac_gdn; /* v2.0 M3 (#1300): -1=inherit default, 0..85 override */
    int32_t             gpu_pass_b_frac_qsa; /* v2.0 M3 (#1300): -1=inherit default, 0..85 override */

    /* Engine v1.3.0 (#963/#965): Harmony D0.5 Adaptive UFS 4.1 MoE Prefetch (+0 B when OFF!) */
    q4_d05_predictor_t *d05_pred;
    q4_d05_mailbox_t   *d05_mb;
    bool                d05_active;

    /* v2.0 BS-S1 & M6: Live-session token-tape reuse, DSP Q4PC slot mirror, & Tier-0 proposer */
    bool                     hist_has_visual;
    uint32_t                 mtp_live_pos;
    uint64_t                 live_tape_hits;
    uint64_t                 live_tape_saved_tokens;
    double                   last_step_unique_exp_per_layer;
    bool                     q4pc_slot_unsupported;
    struct {
        bool     valid;
        uint8_t  anchor_kind;
        uint32_t n_tokens;
        uint32_t seq_len;
        uint32_t mtp_seq_len;
        uint32_t df_ctx_len;
        int32_t *tokens;
        uint8_t *host_ptr;
        int32_t  dmabuf_fd;
        bool     is_rpcmem;
        bool     dsp_mapped;
        bool     va_mapped;
        uint64_t dsp_va;
        uint64_t cap_bytes;
    } dsp_ckpt_slots[2];
    q4_spec_tier0_proposer_t tier0_proposer;
    bool                     has_tier0_proposer;

    pthread_mutex_t     stat_mu;
    q4_turn_timings_t   live_timings;
    bool                live_busy;
    _Atomic bool        abort_flag;
    /* Tandem idle DCVS_v3 power-mode state (#72/#83): 1=MAX turbo, 0=idle (~0.22W) */
    _Atomic uint32_t    power_mode;
    _Atomic uint64_t    power_transitions;
    _Atomic uint64_t    last_activity_ns;
    /* Android PowerManager thermal shedding (ONLY >= 2 MODERATE, never LIGHT=1) */
    _Atomic int         thermal_status;
    _Atomic uint32_t    thermal_cpu_cap;
    _Atomic uint64_t    last_thermal_ns;
};

static int load_rm_metadata(q4_engine_t *eng, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(&eng->rm_hdr, sizeof(eng->rm_hdr), 1, f) != 1 ||
        eng->rm_hdr.magic != Q4_MAGIC_RM ||
        eng->rm_hdr.version != Q4_FORMAT_VERSION ||
        eng->rm_hdr.header_bytes != sizeof(q4_rm_header_t)) {
        fclose(f); return -1;
    }
    if (eng->rm_hdr.tensor_count > 0 && eng->rm_hdr.tensor_count <= 65536u) {
        size_t nb = (size_t)eng->rm_hdr.tensor_count * sizeof(q4_tensor_desc_t);
        eng->rm_tensors = (q4_tensor_desc_t *)malloc(nb);
        if (!eng->rm_tensors ||
            fseeko(f, (off_t)eng->rm_hdr.tensor_dir_off, SEEK_SET) != 0 ||
            fread(eng->rm_tensors, 1, nb, f) != nb) {
            free(eng->rm_tensors); eng->rm_tensors = NULL;
            fclose(f); return -1;
        }
    }
    if (eng->rm_hdr.expert_count > 0 && eng->rm_hdr.expert_count <= 65536u) {
        size_t nb = (size_t)eng->rm_hdr.expert_count * sizeof(q4_expert_desc_t);
        eng->rm_experts = (q4_expert_desc_t *)malloc(nb);
        if (!eng->rm_experts ||
            fseeko(f, (off_t)eng->rm_hdr.expert_dir_off, SEEK_SET) != 0 ||
            fread(eng->rm_experts, 1, nb, f) != nb) {
            free(eng->rm_experts); eng->rm_experts = NULL;
            free(eng->rm_tensors); eng->rm_tensors = NULL;
            fclose(f); return -1;
        }
    }
    /* Wave-6 & Wave-12: validate all HVX_P12_BF16 (P12B) and native HVX_FITQ32 (FTQ1) dense tensors */
    uint32_t p12_cnt = 0u;
    uint32_t fitq_dense_cnt = 0u;
    for (uint64_t i = 0; i < eng->rm_hdr.tensor_count; i++) {
        const q4_tensor_desc_t *td = &eng->rm_tensors[i];
        if (td->layout_mode == Q4_LAYOUT_HVX_FITQ32 ||
            (td->qtype >= Q4_QT_HVX_FITQ_T2 && td->qtype <= Q4_QT_HVX_FITQ_T4)) {
            if (td->layout_mode != Q4_LAYOUT_HVX_FITQ32 || td->n_dims != 2u ||
                td->byte_size < sizeof(q4_fitq_mat_hdr_t) || (td->file_offset & 127ULL) != 0ULL) {
                free(eng->rm_experts); eng->rm_experts = NULL;
                free(eng->rm_tensors); eng->rm_tensors = NULL;
                fclose(f); return -1;
            }
            q4_fitq_mat_hdr_t fh;
            if (fseeko(f, (off_t)td->file_offset, SEEK_SET) != 0 ||
                fread(&fh, sizeof(fh), 1, f) != 1 ||
                q4_host_fitq_validate_hdr(&fh, (size_t)td->byte_size, td->qtype,
                                          td->dims[1], td->dims[0]) != Q4_OK) {
                free(eng->rm_experts); eng->rm_experts = NULL;
                free(eng->rm_tensors); eng->rm_tensors = NULL;
                fclose(f); return -1;
            }
            if (fseeko(f, (off_t)(td->file_offset + (uint64_t)fh.srow_off), SEEK_SET) != 0) {
                free(eng->rm_experts); eng->rm_experts = NULL;
                free(eng->rm_tensors); eng->rm_tensors = NULL;
                fclose(f); return -1;
            }
            uint16_t sr_chunk[1024];
            uint32_t r_done = 0u;
            bool sr_ok = true;
            while (r_done < fh.n_rows) {
                uint32_t take = fh.n_rows - r_done;
                if (take > 1024u) take = 1024u;
                if (fread(sr_chunk, sizeof(uint16_t), take, f) != take ||
                    !q4_host_fitq_srow_all_finite(sr_chunk, take)) {
                    sr_ok = false;
                    break;
                }
                r_done += take;
            }
            if (!sr_ok) {
                free(eng->rm_experts); eng->rm_experts = NULL;
                free(eng->rm_tensors); eng->rm_tensors = NULL;
                fclose(f); return -1;
            }
            fitq_dense_cnt++;
            continue;
        }
        if (td->qtype != Q4_QT_HVX_P12_BF16) continue;
        if (td->layout_mode != Q4_LAYOUT_HVX_P12 || td->n_dims != 2u || td->byte_size < 512ULL) {
            free(eng->rm_experts); eng->rm_experts = NULL;
            free(eng->rm_tensors); eng->rm_tensors = NULL;
            fclose(f); return -1;
        }
        q4_p12_mat_hdr_t ph;
        uint8_t tail128[128];
        if (fseeko(f, (off_t)td->file_offset, SEEK_SET) != 0 ||
            fread(&ph, sizeof(ph), 1, f) != 1 ||
            fseeko(f, (off_t)(td->file_offset + td->byte_size - 128ULL), SEEK_SET) != 0 ||
            fread(tail128, 1, sizeof(tail128), f) != sizeof(tail128)) {
            free(eng->rm_experts); eng->rm_experts = NULL;
            free(eng->rm_tensors); eng->rm_tensors = NULL;
            fclose(f); return -1;
        }
        bool p12_ok = (ph.magic == Q4_P12_MAT_MAGIC &&
                       ph.version == Q4_P12_VERSION &&
                       (ph.flags & Q4_P12_FLAG_ZERO_SM_ON_15) != 0u &&
                       (ph.flags & Q4_P12_FLAG_GUARD_TAIL_128B) != 0u &&
                       ph.exp_lut[15] == 0u && ph.lut_hi_16[15] == 0u && ph.lut_lo_16[15] == 0u &&
                       ph.k_cols == (uint32_t)td->dims[0] &&
                       ph.n_rows == (uint32_t)td->dims[1] &&
                       (ph.k_cols & 127u) == 0u &&
                       ((ph.flags & Q4_P12_FLAG_EX_SPLIT256) == 0u || (ph.k_cols & 255u) == 0u) &&
                       (uint64_t)ph.total_bytes == td->byte_size);
        for (uint32_t c = 0u; p12_ok && c < 15u; c++) {
            if (ph.lut_hi_16[c] != (uint8_t)(ph.exp_lut[c] >> 1) ||
                ph.lut_lo_16[c] != (uint8_t)((ph.exp_lut[c] & 1u) << 7)) p12_ok = false;
        }
        if (p12_ok) {
            uint64_t lim = td->byte_size - 128ULL;
            uint64_t sm_b = (uint64_t)ph.n_rows * (uint64_t)ph.k_cols;
            uint64_t ex_b = (uint64_t)ph.n_rows * ((uint64_t)ph.k_cols >> 1);
            uint64_t rp_b = ((uint64_t)ph.n_rows + 1ULL) * 4ULL;
            uint64_t ec_b = (uint64_t)ph.nnz_esc * 4ULL;
            uint32_t offs[5] = { ph.sm_off, ph.ex_off, ph.rowptr_off, ph.ecol_off, ph.ev_off };
            uint64_t szs[5]  = { sm_b, ex_b, rp_b, ec_b, ec_b };
            for (int k = 0; k < 5 && p12_ok; k++) {
                if (szs[k] == 0ULL && offs[k] == 0u) continue;
                if ((offs[k] & 127u) != 0u || offs[k] < 384u ||
                    (uint64_t)offs[k] > lim || szs[k] > lim - (uint64_t)offs[k]) p12_ok = false;
            }
            for (size_t k = 0u; k < 128u && p12_ok; k++) {
                if (tail128[k] != 0u) p12_ok = false;
            }
        }
        if (!p12_ok) {
            free(eng->rm_experts); eng->rm_experts = NULL;
            free(eng->rm_tensors); eng->rm_tensors = NULL;
            fclose(f); return -1;
        }
        p12_cnt++;
    }
    fclose(f);
    eng->has_rm = true;
    eng->hw.has_p12_dense           = (p12_cnt > 0u);
    eng->hw.p12_tensor_count        = p12_cnt;
    eng->hw.has_fitq_dense          = (fitq_dense_cnt > 0u);
    eng->hw.fitq_dense_tensor_count = fitq_dense_cnt;
    return 0;
}

static int load_loop_header(q4_engine_t *eng, const char *path) {
    if (!eng || !path || !path[0]) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || st.st_size < (off_t)Q4_LOOP_HDR_BYTES) {
        fclose(f); return -1;
    }
    q4_loop_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) {
        fclose(f); return -1;
    }
    fclose(f);
    uint64_t fbytes = (uint64_t)st.st_size;
    if (q4_loop_validate_header(&hdr, fbytes) != Q4_OK) {
        return -1;
    }
    eng->loop_hdr        = hdr;
    eng->loop_file_bytes = fbytes;
    eng->has_loop        = true;
    return 0;
}

static int load_dflash2_header(q4_engine_t *eng, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    bool ok = (fread(&eng->df_hdr, sizeof(eng->df_hdr), 1, f) == 1) &&
              (eng->df_hdr.magic == Q4_MAGIC_DFLASH2) &&
              (eng->df_hdr.version == Q4_FORMAT_VERSION) &&
              (eng->df_hdr.header_bytes == sizeof(q4_dflash2_header_t));
    if (ok && eng->df_hdr.tensor_count > 0 && eng->df_hdr.tensor_count <= 4096u) {
        size_t nb = (size_t)eng->df_hdr.tensor_count * sizeof(q4_tensor_desc_t);
        eng->df_tensors = (q4_tensor_desc_t *)malloc(nb);
        if (!eng->df_tensors ||
            fseeko(f, (off_t)eng->df_hdr.tensor_dir_off, SEEK_SET) != 0 ||
            fread(eng->df_tensors, 1, nb, f) != nb) {
            free(eng->df_tensors);
            eng->df_tensors = NULL;
            ok = false;
        }
    }
    fclose(f);
    if (ok) eng->has_df = true;
    return ok ? 0 : -1;
}

/* Compute exact blk.40 MTP DENSE span (excludes the 256 routed Q4_K experts = ~432 MiB!). */
__attribute__((unused)) static bool compute_mtp_dense_span(const q4_engine_t *eng, uint64_t *out_off, uint64_t *out_bytes) {
    if (!eng || !eng->has_rm || !eng->rm_tensors || eng->rm_hdr.mtp_data_bytes == 0ULL) return false;
    uint64_t min_o = UINT64_MAX, max_e = 0ULL;
    for (uint64_t i = 0; i < eng->rm_hdr.tensor_count; i++) {
        const q4_tensor_desc_t *d = &eng->rm_tensors[i];
        if (d->layer_id == Q4_MTP_LAYER_ID || d->region_hint == Q4_MHINT_MTP_DENSE) {
            if (d->file_offset < min_o) min_o = d->file_offset;
            uint64_t end = d->file_offset + d->byte_size;
            if (end > max_e) max_e = end;
        }
    }
    if (min_o == UINT64_MAX || max_e <= min_o) return false;
    uint64_t base = min_o & ~4095ULL;
    *out_off   = base;
    *out_bytes = q4_align_up_u64(max_e - base, 4096ULL);
    return true;
}

/* Compute exact GDN + PLE + r_trunk_save (+ optional DFlash2 KV ring & taps) state bytes. */
__attribute__((unused)) static size_t layout_state_slab(q4_state_desc_t *st, uint64_t base_va, bool with_df) {
    size_t off = 0;
    size_t gdn_s_b    = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * sizeof(float);
    size_t gdn_conv_b = (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
    size_t ple_hist_b = (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
    size_t r_save_b   = (size_t)Q4_LIVE_MAX_BATCH_K * 8192u * sizeof(float);
    if (st) st->gdn_s_vaddr = base_va + off;
    off = (size_t)q4_align_up_u64(off + gdn_s_b, 128u);
    if (st) st->gdn_conv_vaddr = base_va + off;
    off = (size_t)q4_align_up_u64(off + gdn_conv_b, 128u);
    if (st) st->ple_conv_hist_vaddr = base_va + off;
    off = (size_t)q4_align_up_u64(off + ple_hist_b, 128u);
    if (st) st->r_trunk_save_vaddr = base_va + off;
    off = (size_t)q4_align_up_u64(off + r_save_b, 128u);
    if (with_df) {
        size_t df_kv_b   = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t);
        size_t df_taps_b = (size_t)Q4_LIVE_MAX_BATCH_K * Q4_DF_NUM_TAPS * Q4_HIDDEN_SIZE * sizeof(float);
        size_t df_tags_b = (size_t)Q4_DF_RING_SIZE * sizeof(uint64_t);
        if (st) st->df_kv_ring_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + df_kv_b, 128u);
        if (st) st->df_taps_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + df_taps_b, 128u);
        if (st) st->df_ring_tag_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + df_tags_b, 128u);
    }
    return (size_t)q4_align_up_u64(off, 4096u);
}

/* Compute exact flat resident KV slab matching dsp/qsa_attn.c (indexer grows lazily on demand). */
__attribute__((unused)) static size_t layout_kv_slab(q4_state_desc_t *st, uint64_t base_va,
                             uint32_t res_ctx, uint32_t kv_fmt, bool with_mtp) {
    uint64_t kb = 0, vb = 0, sb = 0;
    kv_bpt_for_dsp(kv_fmt, &kb, &vb, &sb);
    size_t off = 0;
    uint64_t qk = (uint64_t)Q4_QSA_LAYERS * res_ctx * kb;
    uint64_t qv = (uint64_t)Q4_QSA_LAYERS * res_ctx * vb;
    uint64_t qs = (uint64_t)Q4_QSA_LAYERS * res_ctx * sb;
    if (st) st->qsa_k_vaddr = base_va + off;
    off = (size_t)q4_align_up_u64(off + qk, 128u);
    if (st) st->qsa_v_vaddr = base_va + off;
    off = (size_t)q4_align_up_u64(off + qv, 128u);
    if (qs > 0) {
        if (st) st->qsa_kv_scale_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + qs, 128u);
    } else if (st) {
        st->qsa_kv_scale_vaddr = 0ULL;
    }
    if (with_mtp) {
        uint64_t mk = (uint64_t)res_ctx * kb;
        uint64_t mv = (uint64_t)res_ctx * vb;
        uint64_t ms = (uint64_t)res_ctx * sb;
        if (st) st->mtp_k_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + mk, 128u);
        if (st) st->mtp_v_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + mv, 128u);
        if (ms > 0) {
            if (st) st->mtp_kv_scale_vaddr = base_va + off;
            off = (size_t)q4_align_up_u64(off + ms, 128u);
        } else if (st) {
            st->mtp_kv_scale_vaddr = 0ULL;
        }
    }
    if (st) {
        st->qsa_k_idx_vaddr   = 0ULL; /* lazy-growing up to 1M/4+1 inside q4_engine.c! */
        st->mtp_k_idx_vaddr   = 0ULL;
        st->qsa_k_idx_pending = 0ULL; /* 0 = untouched flat KV mode (max_context <= 16,384) */
        st->max_ctx_len       = res_ctx;
        st->kv_format         = kv_fmt;
        st->gdn_state_dtype   = 0u;   /* exact FP32 DeltaNet state */
    }
    return (size_t)q4_align_up_u64(off, 4096u);
}

/* Wave-9 Pillar 1: Partition the SAME <=137.50 MiB (K8V4) / <=181.50 MiB (INT8) Q4_RGN_KV_CACHE
 * slab into: (1) Hot Ring (11 x 14,336 tok), (2) Shared Gather Arena (4,096 blocks = 16,384 tok),
 * and (3) 128 B q4_kv_paging_desc_t ("4KVP") pointed to by state.qsa_k_idx_pending (+0 B Tier-1 VA!). */
size_t q4_layout_kv_slab_paged(q4_state_desc_t *st,
                               uint64_t base_va,
                               uint32_t logical_max_ctx,
                               uint32_t ring_cap_toks,
                               uint32_t gather_cap_blocks,
                               uint32_t kv_fmt,
                               bool with_mtp,
                               uint32_t kv_slab_rgn_id,
                               q4_kv_paging_desc_t *out_desc,
                               q4_kv_paging_host_ctx_t *out_host_ctx) {
    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
    q4_kv_format_strides(kv_fmt, &kb, &vb, &sb);

    size_t off = 0u;
    size_t qsa_k_off = 0u, qsa_v_off = 0u, qsa_s_off = 0u;
    size_t mtp_k_off = 0u, mtp_v_off = 0u, mtp_s_off = 0u;

    uint64_t qk = (uint64_t)Q4_QSA_LAYERS * ring_cap_toks * kb;
    uint64_t qv = (uint64_t)Q4_QSA_LAYERS * ring_cap_toks * vb;
    uint64_t qs = (uint64_t)Q4_QSA_LAYERS * ring_cap_toks * sb;
    qsa_k_off = off; off = (size_t)q4_align_up_u64(off + qk, 128u);
    qsa_v_off = off; off = (size_t)q4_align_up_u64(off + qv, 128u);
    if (qs > 0ULL) {
        qsa_s_off = off; off = (size_t)q4_align_up_u64(off + qs, 128u);
    }

    if (with_mtp) {
        uint64_t mk = (uint64_t)ring_cap_toks * kb;
        uint64_t mv = (uint64_t)ring_cap_toks * vb;
        uint64_t ms = (uint64_t)ring_cap_toks * sb;
        mtp_k_off = off; off = (size_t)q4_align_up_u64(off + mk, 128u);
        mtp_v_off = off; off = (size_t)q4_align_up_u64(off + mv, 128u);
        if (ms > 0ULL) {
            mtp_s_off = off; off = (size_t)q4_align_up_u64(off + ms, 128u);
        }
    }

    const uint64_t gather_toks = (uint64_t)gather_cap_blocks * 4ULL;
    size_t gather_k_off = off; off = (size_t)q4_align_up_u64(off + gather_toks * kb, 128u);
    size_t gather_v_off = off; off = (size_t)q4_align_up_u64(off + gather_toks * vb, 128u);
    size_t gather_s_off = 0u;
    if (sb > 0ULL) {
        gather_s_off = off; off = (size_t)q4_align_up_u64(off + gather_toks * sb, 128u);
    }

    size_t desc_off = off;
    off = (size_t)q4_align_up_u64(off + sizeof(q4_kv_paging_desc_t), 4096u);

    if (st) {
        st->qsa_k_vaddr        = base_va + qsa_k_off;
        st->qsa_v_vaddr        = base_va + qsa_v_off;
        st->qsa_kv_scale_vaddr = (qs > 0ULL) ? (base_va + qsa_s_off) : 0ULL;
        if (with_mtp) {
            st->mtp_k_vaddr        = base_va + mtp_k_off;
            st->mtp_v_vaddr        = base_va + mtp_v_off;
            st->mtp_kv_scale_vaddr = (sb > 0ULL) ? (base_va + mtp_s_off) : 0ULL;
        } else {
            st->mtp_k_vaddr        = 0ULL;
            st->mtp_v_vaddr        = 0ULL;
            st->mtp_kv_scale_vaddr = 0ULL;
        }
        st->qsa_k_idx_vaddr   = 0ULL;
        st->mtp_k_idx_vaddr   = 0ULL;
        st->qsa_k_idx_pending = base_va + desc_off; /* DSP detects "4KVP" magic -> paged 1M mode! */
        st->max_ctx_len       = ring_cap_toks;
        st->kv_format         = kv_fmt;
        st->gdn_state_dtype   = 0u;
    }

    if (out_desc) {
        memset(out_desc, 0, sizeof(*out_desc));
        out_desc->magic              = Q4_KV_PAGING_MAGIC;
        out_desc->version            = Q4_KV_PAGING_VER;
        out_desc->logical_max_ctx    = logical_max_ctx;
        out_desc->ring_cap_toks      = ring_cap_toks;
        out_desc->verify_runway_toks = 64u;
        out_desc->gather_cap_blocks  = gather_cap_blocks;
        out_desc->flags              = 0u;
        out_desc->kv_slab_region_id  = kv_slab_rgn_id;
        out_desc->gather_k_vaddr     = base_va + gather_k_off;
        out_desc->gather_v_vaddr     = base_va + gather_v_off;
        out_desc->gather_s_vaddr     = (sb > 0ULL) ? (base_va + gather_s_off) : 0ULL;
        out_desc->idx_ext40_vaddr    = 0ULL; /* lazy-backed on v81 only past 65,536 tokens */
        out_desc->idx_layer_stride_b = 0ULL;
        out_desc->idx_cap_blocks     = 0u;
    }

    if (out_host_ctx) {
        memset(out_host_ctx, 0, sizeof(*out_host_ctx));
        out_host_ctx->kv_slab_fd        = -1;
        out_host_ctx->has_mtp           = with_mtp;
        out_host_ctx->kv_format         = kv_fmt;
        out_host_ctx->ring_cap_toks     = ring_cap_toks;
        out_host_ctx->gather_cap_blocks = gather_cap_blocks;
        out_host_ctx->qsa_k_off         = qsa_k_off;
        out_host_ctx->qsa_v_off         = qsa_v_off;
        out_host_ctx->qsa_s_off         = qsa_s_off;
        out_host_ctx->mtp_k_off         = mtp_k_off;
        out_host_ctx->mtp_v_off         = mtp_v_off;
        out_host_ctx->mtp_s_off         = mtp_s_off;
        out_host_ctx->gather_k_off      = gather_k_off;
        out_host_ctx->gather_v_off      = gather_v_off;
        out_host_ctx->gather_s_off      = gather_s_off;
        out_host_ctx->desc_off          = desc_off;
        out_host_ctx->slab_bytes        = off;
    }

    return off;
}

static int load_mtp_header(q4_engine_t *eng, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    bool ok = (fread(&eng->mtp_hdr, sizeof(eng->mtp_hdr), 1, f) == 1) &&
              (eng->mtp_hdr.magic == Q4_MAGIC_MTP) &&
              (eng->mtp_hdr.version == Q4_FORMAT_VERSION) &&
              (eng->mtp_hdr.header_bytes == sizeof(q4_mtp_header_t));
    fclose(f);
    if (ok) eng->has_mtp_file = true;
    return ok ? 0 : -1;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void cpu_ref_fill_logits(const int32_t ascii_tok[128],
                                uint64_t state_hash, int32_t tok, uint32_t pos,
                                uint32_t vocab, float *out, bool noisy_draft,
                                uint32_t draft_mismatch_mod) {
    for (uint32_t i = 0; i < vocab; i++) out[i] = -6.0f;
    static const char kDemoMsg[] =
        "Hexagon v81 CPU-ref verification reply: ring buffer, O_DIRECT Engram, and SSE streaming active. ";
    const size_t dlen = sizeof(kDemoMsg) - 1;
    unsigned char ch = (unsigned char)kDemoMsg[pos % dlen];
    uint64_t h = mix64(state_hash ^ ((uint64_t)(uint32_t)tok * 0x9E3779B97F4A7C15ULL) ^ pos);
    uint32_t top0 = (ch < 128 && ascii_tok && ascii_tok[ch] >= 0 && (uint32_t)ascii_tok[ch] < vocab)
                    ? (uint32_t)ascii_tok[ch] : (uint32_t)(ch % vocab);
    if (noisy_draft && draft_mismatch_mod > 0 && ((pos % draft_mismatch_mod) == (draft_mismatch_mod - 1))) {
        unsigned char alt_c = (unsigned char)('a' + ((ch + 7u) % 26u));
        if (alt_c == ch) alt_c = 'z';
        top0 = (ascii_tok && ascii_tok[alt_c] >= 0 && (uint32_t)ascii_tok[alt_c] < vocab)
               ? (uint32_t)ascii_tok[alt_c] : ((top0 + 7u) % vocab);
    }
    out[top0] = 8.0f;
    for (uint32_t k = 1; k < 8; k++) {
        unsigned char ac = (unsigned char)(32u + (mix64(h + k * 31ULL) % 94u));
        uint32_t alt = (ascii_tok && ascii_tok[ac] >= 0 && (uint32_t)ascii_tok[ac] < vocab)
                       ? (uint32_t)ascii_tok[ac] : (uint32_t)(ac % vocab);
        if (alt != top0 && alt < vocab) out[alt] = 4.0f - 0.45f * (float)k;
    }
}

static uint64_t estimate_kv_bytes(uint32_t max_ctx, uint32_t resident_toks,
                                  uint32_t kv_fmt, bool with_mtp) {
    uint32_t layers = Q4_QSA_LAYERS + (with_mtp ? 1u : 0u);
    uint32_t res_t = (resident_toks > 0 && resident_toks < max_ctx) ? resident_toks : max_ctx;
    uint64_t per_tok_layer = q4_kv_bytes_per_tok_layer(kv_fmt);
    /* Resident hot KV window + compact INT8 QSA indexer keys (R=4, ~320 MiB at 1M ctx) */
    uint64_t idx_bytes = (uint64_t)layers * ((uint64_t)(max_ctx + 3u) / 4ULL) * (Q4_QSA_IDX_DIM + 2ULL);
    return q4_align_up_u64((uint64_t)layers * (uint64_t)res_t * per_tok_layer + idx_bytes, 4096ULL);
}

#if defined(Q4_USE_DSP_HOST_REF)
static const uint8_t *href_load_expert_cb(void *user, uint32_t layer_id,
                                          uint32_t expert_id,
                                          const q4_expert_desc_t *ed,
                                          uint8_t *scratch_buf,
                                          size_t scratch_cap) {
    (void)layer_id; (void)expert_id;
    q4_engine_t *eng = (q4_engine_t *)user;
    if (!eng || eng->href_rm_fd < 0 || !ed || !scratch_buf || ed->total_bytes > scratch_cap) return NULL;
    size_t want = ed->total_bytes, done = 0;
    while (done < want) {
        ssize_t r = pread(eng->href_rm_fd, scratch_buf + done, want - done,
                          (off_t)(ed->file_offset + done));
        if (r < 0) { if (errno == EINTR) continue; return NULL; }
        if (r == 0) break;
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (done > 0) (void)posix_fadvise(eng->href_rm_fd, (off_t)ed->file_offset, (off_t)done, POSIX_FADV_DONTNEED);
#endif
    return (done == want) ? scratch_buf : NULL;
}

static size_t href_row_bytes_for_qt(uint16_t qt, uint32_t n_cols) {
    switch (qt) {
        case Q4_QT_F32:  return (size_t)n_cols * 4u;
        case Q4_QT_F16:
        case Q4_QT_BF16: return (size_t)n_cols * 2u;
        case Q4_QT_Q8_0: return (size_t)(n_cols / 32u) * 34u;
        case Q4_QT_Q4_0:
        case Q4_QT_IQ4_NL: return (size_t)(n_cols / 32u) * 18u;
        case Q4_QT_HVX_Q8_G64: return (size_t)(n_cols / 64u) * 66u;
        case Q4_QT_HVX_W4_G64: return (size_t)(n_cols / 64u) * 34u;
        case Q4_QT_HVX_FP8_E4M3: return (size_t)n_cols;
        default: return 0u;
    }
}

static int href_load_row_cb(void *user, uint32_t tensor_id,
                            uint32_t row_idx, float *out_f32, uint32_t n_cols) {
    q4_engine_t *eng = (q4_engine_t *)user;
    if (!eng || !out_f32) return Q4_ERR_INVALID_ARG;
    if (tensor_id == Q4_TID_TOKEN_EMBD && eng->engram) {
        int32_t tid = (int32_t)row_idx;
        return (q4_engram_read_token_embd(eng->engram, &tid, 1, out_f32, NULL) == 0)
               ? Q4_OK : Q4_ERR_MISS_IO_FAIL;
    }
    if ((tensor_id == Q4_TID_DF_SEL_PRED_CB || tensor_id == Q4_TID_DF_SEL_SUCC_CB) &&
        eng->has_df && eng->df_tensors && eng->href_df_fd >= 0) {
        const q4_tensor_desc_t *td = NULL;
        for (uint64_t i = 0; i < eng->df_hdr.tensor_count; i++) {
            if (eng->df_tensors[i].tensor_id == tensor_id) { td = &eng->df_tensors[i]; break; }
        }
        if (!td || row_idx >= td->dims[1]) return Q4_ERR_INVALID_ARG;
        if (td->layout_mode == Q4_LAYOUT_GGML_RAW) {
            size_t rb = href_row_bytes_for_qt(td->qtype, n_cols);
            if (rb == 0 || rb > 8192u) return Q4_ERR_UNSUPPORTED_QT;
            uint8_t raw[8192];
            uint64_t foff = td->file_offset + (uint64_t)row_idx * rb;
            ssize_t got = pread(eng->href_df_fd, raw, rb, (off_t)foff);
            if (got != (ssize_t)rb) return Q4_ERR_MISS_IO_FAIL;
            uint32_t zoff[Q4_MAX_PLANES] = {0};
            return q4_dequant_row_ref(td->qtype, td->layout_mode, td->flags & Q4_QMODE_MASK,
                                      td->scale_exp_bias, raw, zoff, 0u, n_cols, out_f32);
        }
        if (td->layout_mode == Q4_LAYOUT_HVX_TILE32 ||
            (td->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_trellis(td->qtype))) {
            /* Read the 32-row HVX_TILE32 or HVX_TRELLIS32 superblock containing row_idx (0-RAM!) */
            size_t tb = (td->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && (n_cols % 512u) == 0u)
                      ? ((size_t)(n_cols / 512u) * 32u * q4_qtype_block_bytes(td->qtype))
                      : q4_tile32_bytes(td->qtype, n_cols);
            if (tb == 0 || tb > 65536u) return Q4_ERR_UNSUPPORTED_QT;
            uint8_t *tbuf = (uint8_t *)malloc(tb);
            if (!tbuf) return Q4_ERR_INTERNAL;
            uint32_t tile_id = row_idx >> 5;
            uint64_t foff = td->file_offset + (uint64_t)tile_id * tb;
            size_t done = 0;
            while (done < tb) {
                ssize_t r = pread(eng->href_df_fd, tbuf + done, tb - done, (off_t)(foff + done));
                if (r < 0) { if (errno == EINTR) continue; break; }
                if (r == 0) break;
                done += (size_t)r;
            }
            uint32_t zoff[Q4_MAX_PLANES] = {0};
            int rc = (done == tb)
                   ? q4_dequant_row_ref(td->qtype, td->layout_mode, td->flags & Q4_QMODE_MASK,
                                        td->scale_exp_bias, tbuf, zoff, row_idx & 31u, n_cols, out_f32)
                   : Q4_ERR_MISS_IO_FAIL;
            free(tbuf);
            return rc;
        }
    }
    return Q4_ERR_NOT_INIT;
}

static uint8_t *href_alloc_zero(size_t bytes) {
    void *p = NULL;
    size_t pa = q4_page_align_bytes();
    size_t sz = (size_t)q4_align_up_u64((uint64_t)(bytes ? bytes : pa), (uint64_t)pa);
    if (posix_memalign(&p, pa, sz) != 0) return NULL;
    memset(p, 0, sz);
    return (uint8_t *)p;
}

static int init_host_ref_session(q4_engine_t *eng) {
    if (!eng || !eng->has_rm || !eng->cfg.model_path) return -1;
    eng->href_rm_fd = open(eng->cfg.model_path, O_RDONLY);
    if (eng->href_rm_fd < 0) return -1;
    if (eng->has_df && eng->cfg.dflash2_path) {
        eng->href_df_fd = open(eng->cfg.dflash2_path, O_RDONLY);
    }

    memset(eng->href_regions, 0, sizeof(eng->href_regions));
    memset(&eng->href_state, 0, sizeof(eng->href_state));
    uint32_t ri = 0;

    if (eng->rm_hdr.dense_data_bytes > 0) {
        size_t dense_alloc = (size_t)q4_align_up_u64(eng->rm_hdr.dense_data_bytes + 128ULL, 4096ULL);
        eng->href_dense = href_alloc_zero(dense_alloc);
        if (!eng->href_dense ||
            load_file_slice_clean(eng->cfg.model_path, eng->rm_hdr.dense_data_off,
                                  eng->href_dense, (size_t)eng->rm_hdr.dense_data_bytes, -1) != 0) {
            return -1;
        }
        q4_mem_region_t *mr = &eng->href_regions[ri];
        mr->region_id = ri++; mr->kind = Q4_RGN_DENSE_TRUNK;
        mr->flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY;
        mr->host_vaddr = mr->dsp_vaddr = (uint64_t)(uintptr_t)eng->href_dense;
        mr->size_bytes = dense_alloc;
        mr->file_base_off = eng->rm_hdr.dense_data_off;
        if (eng->cfg.dense_overlay_path && eng->cfg.dense_overlay_path[0]) {
            q4_dense_slab_view_t dview;
            dview.host_ptr      = eng->href_dense;
            dview.file_base_off = eng->rm_hdr.dense_data_off;
            dview.size_bytes    = (size_t)eng->rm_hdr.dense_data_bytes;
            dview.dmabuf_fd     = -1;
            uint32_t ov_cnt = 0u;
            if (q4_dense_overlay_apply_slabs(eng->cfg.dense_overlay_path,
                                             &eng->rm_hdr, eng->rm_tensors,
                                             &dview, 1u, true,
                                             eng->dense_overlay_sha256, &ov_cnt,
                                             eng->cfg.verbose) != 0) {
                eng->dense_overlay_failed = true;
                return -1;
            }
            eng->has_dense_overlay   = true;
            eng->dense_overlay_count = ov_cnt;
        }
    }
    if (eng->rm_hdr.lm_head_data_bytes > 0) {
        eng->href_lm_head = href_alloc_zero((size_t)eng->rm_hdr.lm_head_data_bytes);
        if (!eng->href_lm_head ||
            load_file_slice_clean(eng->cfg.model_path, eng->rm_hdr.lm_head_data_off,
                                  eng->href_lm_head, (size_t)eng->rm_hdr.lm_head_data_bytes, -1) != 0) {
            return -1;
        }
        q4_mem_region_t *mr = &eng->href_regions[ri];
        mr->region_id = ri++; mr->kind = Q4_RGN_LM_HEAD;
        mr->flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY;
        mr->host_vaddr = mr->dsp_vaddr = (uint64_t)(uintptr_t)eng->href_lm_head;
        mr->size_bytes = eng->rm_hdr.lm_head_data_bytes;
        mr->file_base_off = eng->rm_hdr.lm_head_data_off;
    }
    uint64_t mtp_off = 0, mtp_b = 0;
    if (compute_mtp_dense_span(eng, &mtp_off, &mtp_b)) {
        size_t mtp_alloc = (size_t)q4_align_up_u64(mtp_b + 128ULL, 4096ULL);
        eng->href_mtp_dense = href_alloc_zero(mtp_alloc);
        if (eng->href_mtp_dense &&
            load_file_slice_clean(eng->cfg.model_path, mtp_off, eng->href_mtp_dense, (size_t)mtp_b, -1) == 0) {
            q4_mem_region_t *mr = &eng->href_regions[ri];
            mr->region_id = ri++; mr->kind = Q4_RGN_MTP_DENSE;
            mr->flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY;
            mr->host_vaddr = mr->dsp_vaddr = (uint64_t)(uintptr_t)eng->href_mtp_dense;
            mr->size_bytes = mtp_alloc;
            mr->file_base_off = mtp_off;
            eng->has_mtp_mapped = true;
        }
    }
    if (eng->has_df && eng->df_tensors && eng->df_hdr.transformer_data_bytes > 0) {
        eng->href_df_xform = href_alloc_zero((size_t)eng->df_hdr.transformer_data_bytes);
        if (eng->href_df_xform &&
            load_file_slice_clean(eng->cfg.dflash2_path, eng->df_hdr.transformer_data_off,
                                  eng->href_df_xform, (size_t)eng->df_hdr.transformer_data_bytes, -1) == 0) {
            q4_mem_region_t *mr = &eng->href_regions[ri];
            mr->region_id = ri++; mr->kind = Q4_RGN_DFLASH2;
            mr->flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY;
            mr->host_vaddr = mr->dsp_vaddr = (uint64_t)(uintptr_t)eng->href_df_xform;
            mr->size_bytes = eng->df_hdr.transformer_data_bytes;
            mr->file_base_off = eng->df_hdr.transformer_data_off;
            eng->has_df_mapped = true;
        }
    }

    size_t st_b = layout_state_slab(NULL, 0ULL, eng->has_df_mapped);
    eng->href_gdn_state = href_alloc_zero(st_b);
    if (!eng->href_gdn_state) return -1;
    layout_state_slab(&eng->href_state, (uint64_t)(uintptr_t)eng->href_gdn_state, eng->has_df_mapped);

    uint32_t res_ctx = (eng->cfg.max_context < eng->cfg.kv_resident_toks)
                     ? eng->cfg.max_context : eng->cfg.kv_resident_toks;
    if (res_ctx < 64u) res_ctx = 64u;
    res_ctx = (res_ctx + 63u) & ~63u;
    size_t kv_b = layout_kv_slab(NULL, 0ULL, res_ctx, eng->cfg.kv_format, eng->has_mtp_mapped);
    eng->href_kv_buf = href_alloc_zero(kv_b);
    if (!eng->href_kv_buf) return -1;
    layout_kv_slab(&eng->href_state, (uint64_t)(uintptr_t)eng->href_kv_buf,
                   res_ctx, eng->cfg.kv_format, eng->has_mtp_mapped);
    eng->res_ctx_len = res_ctx;

    eng->href_state.rm_header_vaddr  = (uint64_t)(uintptr_t)&eng->rm_hdr;
    eng->href_state.tensor_dir_vaddr = (uint64_t)(uintptr_t)eng->rm_tensors;
    eng->href_state.expert_dir_vaddr = (uint64_t)(uintptr_t)eng->rm_experts;
    if (eng->has_df_mapped) {
        eng->href_state.df_header_vaddr     = (uint64_t)(uintptr_t)&eng->df_hdr;
        eng->href_state.df_tensor_dir_vaddr = (uint64_t)(uintptr_t)eng->df_tensors;
    }
    if (eng->has_loop && eng->cfg.loop_path && ri < Q4_MAX_MEM_REGIONS) {
        q4_loop_slab_layout_t llo;
        q4_loop_compute_slab_layout(eng->loop_file_bytes, &llo);
        eng->href_loop_slab = href_alloc_zero((size_t)llo.total_bytes);
        if (eng->href_loop_slab &&
            load_file_slice_clean(eng->cfg.loop_path, 0ULL,
                                  eng->href_loop_slab + llo.q4lp_off,
                                  (size_t)eng->loop_file_bytes, -1) == 0) {
            uint64_t base_va = (uint64_t)(uintptr_t)eng->href_loop_slab;
            q4_loop_bind_desc_t bd;
            memset(&bd, 0, sizeof(bd));
            bd.magic                    = Q4_LOOP_BIND_MAGIC;
            bd.version                  = 1u;
            bd.q4lp_dsp_vaddr           = base_va + llo.q4lp_off;
            bd.q4lp_bytes               = eng->loop_file_bytes;
            bd.core_gdn_snap_s_vaddr    = base_va + llo.snap_s_off;
            bd.core_gdn_snap_conv_vaddr = base_va + llo.snap_conv_off;
            bd.tau_p1_override          = eng->cfg.loop_tau1;
            bd.tau_p2_override          = eng->cfg.loop_tau2;
            bd.omega_override           = -1.0f;
            memcpy(eng->href_loop_slab + llo.bind_off, &bd, sizeof(bd));
            q4_mem_region_t *mr = &eng->href_regions[ri];
            mr->region_id     = ri++;
            mr->kind          = Q4_RGN_LOOP_SIDECAR;
            mr->flags         = Q4_RGN_FLAG_VALID;
            mr->host_vaddr    = base_va;
            mr->dsp_vaddr     = base_va;
            mr->size_bytes    = llo.total_bytes;
            mr->file_base_off = 0ULL;
            q4_host_state_set_loop_bind_vaddr(&eng->href_state, base_va + llo.bind_off);
            eng->has_loop_mapped = true;
            eng->hw.loop_bytes   = llo.total_bytes;
        }
    }

    int rc = q4_engine_init(&eng->href_ctx, NULL, eng->href_regions, &eng->href_state,
                            NULL, Q4_LIVE_MAX_BATCH_K);
    if (rc != Q4_OK) return -1;
    eng->href_ctx.host_exp_fn   = href_load_expert_cb;
    eng->href_ctx.host_exp_user = eng;
    eng->href_ctx.host_row_fn   = href_load_row_cb;
    eng->href_ctx.host_row_user = eng;
    (void)q4_engine_reset_state(&eng->href_ctx);

    eng->href_active     = true;
    if (q4_engine_spec_commit_and_draft != NULL) {
        eng->dsp_caps |= Q4_DSP_CAP_SPEC_COMMIT_DRAFT;
    }
    if (q4_engine_two_pass_dense_pre != NULL && q4_engine_two_pass_dense_post != NULL) {
        eng->dsp_caps |= Q4_DSP_CAP_TWO_PASS_DENSE;
    }
    eng->hw.has_mtp      = eng->has_mtp_mapped;
    eng->hw.has_dflash2  = eng->has_df_mapped;
    eng->hw.state_bytes  = st_b;
    eng->hw.kv_bytes     = kv_b;
    snprintf(eng->hw.backend, sizeof(eng->hw.backend), "dsp-host-ref");
    return 0;
}
#endif

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
/* NG-FASTRPC-10S-WDOG (#104/#105): SM8850 CDSP kills any single FastRPC call at
 * exact 10.0s (AEE_ECONNRESET 0x8000040d). Park in cond_wait while idle (0 wasted
 * RPCs in --serve!) and re-enter cooperative 4.0s DSP ring slices on demand. */
static void *dsp_ring_worker_fn(void *arg) {
    q4_engine_t *eng = (q4_engine_t *)arg;
    pthread_mutex_lock(&eng->ring_mu);
    for (;;) {
        while (!eng->ring_stop_req) {
            uint64_t ch = __atomic_load_n(&eng->ring->cmd_head, __ATOMIC_ACQUIRE);
            uint64_t ct = __atomic_load_n(&eng->ring->cmd_tail, __ATOMIC_ACQUIRE);
            if (ch != ct || eng->ring_active_waiters > 0u) break;
            pthread_cond_wait(&eng->ring_cv, &eng->ring_mu);
        }
        if (eng->ring_stop_req) break;
        eng->ring_in_rpc = true;
        pthread_mutex_unlock(&eng->ring_mu);

        uint64 done = 0, pc = 0;
        int lrc = q4_dsp_run_ring_loop(eng->dsp_h, 0u, 0u, &done, &pc);
        eng->ring_cmds_done     += done;
        eng->ring_total_pcycles += pc;
        eng->ring_reentries++;

        pthread_mutex_lock(&eng->ring_mu);
        eng->ring_in_rpc = false;
        if (lrc != 0) {
            pthread_mutex_unlock(&eng->ring_mu);
            atomic_store_explicit(&eng->ring_loop_rc, lrc, memory_order_release);
            atomic_store_explicit(&eng->ring_loop_exited, true, memory_order_release);
            return NULL;
        }
        if (__atomic_load_n(&eng->ring->shutdown_req, __ATOMIC_ACQUIRE)) break;
        if (__atomic_load_n(&eng->ring->dsp_state, __ATOMIC_ACQUIRE) == Q4_DSP_FAULT) {
            pthread_mutex_unlock(&eng->ring_mu);
            atomic_store_explicit(&eng->ring_loop_rc, Q4_ERR_INTERNAL, memory_order_release);
            atomic_store_explicit(&eng->ring_loop_exited, true, memory_order_release);
            return NULL;
        }
    }
    pthread_mutex_unlock(&eng->ring_mu);
    atomic_store_explicit(&eng->ring_loop_rc, 0, memory_order_release);
    atomic_store_explicit(&eng->ring_loop_exited, true, memory_order_release);
    return NULL;
}

static int eng_ring_submit(q4_engine_t *eng, const q4_cmd_t *cmd,
                           q4_cpl_t *out_cpl, uint64_t timeout_ms) {
    if (!eng || !eng->ring || !cmd) return Q4_ERR_INVALID_ARG;
    if (atomic_load_explicit(&eng->ring_loop_exited, memory_order_acquire)) {
        int lrc = atomic_load_explicit(&eng->ring_loop_rc, memory_order_acquire);
        fprintf(stderr, "[q4-npu] DSP ring already exited (op=%u ring_loop_rc=0x%x)\n",
                cmd->opcode, (unsigned)lrc);
        return ((unsigned)lrc == 0x8000040du) ? Q4_ERR_WATCHDOG : Q4_ERR_INTERNAL;
    }
    pthread_mutex_lock(&eng->ring_mu);
    eng->ring_active_waiters++;
    if (!eng->ring_in_rpc) pthread_cond_signal(&eng->ring_cv);
    pthread_mutex_unlock(&eng->ring_mu);

    int rc = q4_ipc_ring_submit_and_pump_kv(
        eng->ring, eng->ecache, eng->kv_paged ? &eng->kv_mb_ctx : NULL,
        cmd, out_cpl, &eng->abort_flag,
        &eng->ring_loop_exited, &eng->ring_loop_rc, timeout_ms);

    pthread_mutex_lock(&eng->ring_mu);
    if (eng->ring_active_waiters > 0u) eng->ring_active_waiters--;
    pthread_mutex_unlock(&eng->ring_mu);
    return rc;
}

static void log_ring_diag(const q4_engine_t *eng, const char *op, int prc, int cpl_st) {
    if (!eng || !eng->ring) return;
    const q4_ipc_ring_t *r = eng->ring;
    fprintf(stderr,
            "[q4-npu] %s failed: prc=%d cpl_st=%d dsp_state=%u last_err=%d "
            "cmd=%llu/%llu cpl=%llu/%llu hb=%llu ring_loop_rc=0x%x exited=%d reentries=%llu\n",
            op, prc, cpl_st,
            __atomic_load_n(&r->dsp_state, __ATOMIC_ACQUIRE),
            __atomic_load_n(&r->last_error, __ATOMIC_ACQUIRE),
            (unsigned long long)__atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE),
            (unsigned long long)__atomic_load_n(&r->cmd_tail, __ATOMIC_ACQUIRE),
            (unsigned long long)__atomic_load_n(&r->cpl_head, __ATOMIC_ACQUIRE),
            (unsigned long long)__atomic_load_n(&r->cpl_tail, __ATOMIC_ACQUIRE),
            (unsigned long long)__atomic_load_n(&r->heartbeat_pcycles, __ATOMIC_ACQUIRE),
            (unsigned)atomic_load_explicit(&eng->ring_loop_rc, memory_order_acquire),
            atomic_load_explicit(&eng->ring_loop_exited, memory_order_acquire) ? 1 : 0,
            (unsigned long long)eng->ring_reentries);
}

static int alloc_t1_slab(q4_engine_t *eng, uint32_t kind, size_t size_b,
                         uint64_t file_base_off, uint32_t rpc_flags, uint32_t rgn_flags,
                         uint64_t *io_t1_used, uint64_t t1_cap, uint64_t *io_tot) {
    if (eng->n_slabs >= Q4_MAX_MEM_REGIONS) return -1;
    size_b = (size_t)q4_align_up_u64((uint64_t)(size_b ? size_b : 4096u), 4096ULL);
    if (*io_t1_used + size_b > t1_cap) {
        if (eng->cfg.verbose) {
            fprintf(stderr,
                    "[q4-npu] alloc_t1_slab(kind=%u, sz=%.1f MiB): budget exceeded "
                    "(t1_used=%.1f + %.1f > t1_cap=%.1f MiB)\n",
                    kind, (double)size_b / 1048576.0,
                    (double)(*io_t1_used) / 1048576.0, (double)size_b / 1048576.0,
                    (double)t1_cap / 1048576.0);
        }
        return -1;
    }
    void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, rpc_flags, size_b);
    if (!p) {
        if (eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] alloc_t1_slab(kind=%u, sz=%.1f MiB): rpcmem_alloc2 returned NULL\n",
                    kind, (double)size_b / 1048576.0);
        }
        return -1;
    }
    int fd = rpcmem_to_fd(p);
    int fmrc = fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, size_b, FASTRPC_MAP_FD);
    if (fmrc != 0) {
        if (eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] alloc_t1_slab(kind=%u, sz=%.1f MiB, fd=%d): fastrpc_mmap rc=0x%x\n",
                    kind, (double)size_b / 1048576.0, fd, (unsigned)fmrc);
        }
        rpcmem_free(p);
        return -1;
    }
    int32_t mrc = -1;
    uint64 dva = 0, dpa = 0;
    int map_rpc = q4_dsp_map_fd_va(eng->dsp_h, fd, &mrc, &dva, &dpa);
    if (map_rpc != 0 || mrc != 0 || dva == 0ULL) {
        if (eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] map_fd_va(kind=%u, sz=%.1f MiB, fd=%d) failed rpc=0x%x mrc=%d dva=0x%llx\n",
                    kind, (double)size_b / 1048576.0, fd, (unsigned)map_rpc, mrc, (unsigned long long)dva);
        }
        int umrc = fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, size_b);
        if (umrc != 0) {
            fprintf(stderr, "[q4-npu] WARN: rollback fastrpc_munmap(kind=%u, fd=%d) rc=0x%x\n",
                    kind, fd, (unsigned)umrc);
        }
        rpcmem_free(p);
        return -1;
    }
    uint32_t idx = eng->n_slabs++;
    q4_slab_t *sl = &eng->slabs[idx];
    sl->host_ptr      = (uint8_t *)p;
    sl->dsp_va        = dva;
    sl->file_base_off = file_base_off;
    sl->size_bytes    = size_b;
    sl->dmabuf_fd     = fd;
    sl->kind          = kind;
    sl->flags         = rgn_flags | Q4_RGN_FLAG_VALID;
    sl->is_rpcmem     = true;
    sl->dsp_mapped    = true;
    sl->dsp_va_mapped = true;

    if (eng->ring && idx < Q4_MAX_MEM_REGIONS) {
        q4_mem_region_t *mr = &eng->ring->regions[idx];
        mr->host_vaddr    = (uint64_t)(uintptr_t)p;
        mr->dsp_vaddr     = dva;
        mr->size_bytes    = size_b;
        mr->file_base_off = file_base_off;
        mr->dmabuf_fd     = fd;
        mr->region_id     = idx;
        mr->kind          = kind;
        mr->flags         = sl->flags;
        eng->ring->n_regions = eng->n_slabs;
    }
    (void)q4_dsp_register_slab(eng->dsp_h, idx, dva, size_b, sl->flags);
    *io_t1_used += size_b;
    *io_tot     += size_b;
    return (int)idx;
}

typedef struct seg_span { uint64_t off; uint64_t end; } seg_span_t;
static int cmp_seg_span(const void *a, const void *b) {
    const seg_span_t *x = (const seg_span_t *)a, *y = (const seg_span_t *)b;
    return (x->off < y->off) ? -1 : (x->off > y->off ? 1 : 0);
}

/* Load a weight segment into Tier-1 DSP VA; automatically splits >512 MiB segments
 * along exact tensor boundaries if single fastrpc_mmap is rejected by SMMU! */
static int load_segment_into_t1(q4_engine_t *eng, const char *path, uint32_t kind,
                                uint64_t seg_off, uint64_t seg_bytes,
                                const q4_tensor_desc_t *tdir, uint64_t tcnt,
                                uint64_t *io_t1_used, uint64_t t1_cap, uint64_t *io_tot) {
    if (seg_bytes == 0ULL) return 0;
    const bool need_guard = (kind == Q4_RGN_DENSE_TRUNK || kind == Q4_RGN_MTP_DENSE);
    uint64_t alloc_bytes = need_guard ? q4_align_up_u64(seg_bytes + 128ULL, 4096ULL)
                                      : q4_align_up_u64(seg_bytes, 4096ULL);
    int si = alloc_t1_slab(eng, kind, (size_t)alloc_bytes, seg_off,
                           RPCMEM_DEFAULT_FLAGS, Q4_RGN_FLAG_READONLY,
                           io_t1_used, t1_cap, io_tot);
    if (si >= 0) {
        if (eng->slabs[si].size_bytes > (size_t)seg_bytes) {
            memset(eng->slabs[si].host_ptr + seg_bytes, 0,
                   eng->slabs[si].size_bytes - (size_t)seg_bytes);
        }
        return load_file_slice_clean(path, seg_off, eng->slabs[si].host_ptr,
                                     (size_t)seg_bytes, eng->slabs[si].dmabuf_fd);
    }
    if (!tdir || tcnt == 0ULL || seg_bytes <= Q4_MAX_SINGLE_SLAB_B) return -1;

    /* Split on sorted tensor boundaries inside [seg_off, seg_off + seg_bytes] */
    seg_span_t *sp = (seg_span_t *)malloc((size_t)tcnt * sizeof(seg_span_t));
    if (!sp) return -1;
    size_t ns = 0;
    uint64_t seg_end = seg_off + seg_bytes;
    for (uint64_t i = 0; i < tcnt; i++) {
        uint64_t o = tdir[i].file_offset;
        uint64_t e = o + tdir[i].byte_size;
        if (tdir[i].byte_size > 0 && o >= seg_off && e <= seg_end) {
            sp[ns].off = o; sp[ns].end = e; ns++;
        }
    }
    if (ns == 0) { free(sp); return -1; }
    qsort(sp, ns, sizeof(seg_span_t), cmp_seg_span);

    size_t cur = 0;
    while (cur < ns) {
        uint64_t b0 = sp[cur].off & ~4095ULL;
        uint64_t be = sp[cur].end;
        cur++;
        while (cur < ns) {
            uint64_t cand = (sp[cur].end > be) ? sp[cur].end : be;
            uint64_t cand_alloc = need_guard ? q4_align_up_u64((cand - b0) + 128ULL, 4096ULL)
                                             : q4_align_up_u64(cand - b0, 4096ULL);
            if (cand_alloc > Q4_MAX_SINGLE_SLAB_B) break;
            be = cand;
            cur++;
        }
        uint64_t span = be - b0;
        uint64_t csz = need_guard ? q4_align_up_u64(span + 128ULL, 4096ULL)
                                  : q4_align_up_u64(span, 4096ULL);
        int sub = alloc_t1_slab(eng, kind, (size_t)csz, b0,
                                RPCMEM_DEFAULT_FLAGS, Q4_RGN_FLAG_READONLY,
                                io_t1_used, t1_cap, io_tot);
        if (sub < 0) { free(sp); return -1; }
        if (eng->slabs[sub].size_bytes > (size_t)span) {
            memset(eng->slabs[sub].host_ptr + span, 0,
                   eng->slabs[sub].size_bytes - (size_t)span);
        }
        if (load_file_slice_clean(path, b0, eng->slabs[sub].host_ptr,
                                  (size_t)span, eng->slabs[sub].dmabuf_fd) != 0) {
            free(sp); return -1;
        }
    }
    free(sp);
    return 0;
}

static bool path_has_v79_skel(const char *path_list) {
    if (!path_list || !path_list[0]) return false;
    const char *p = path_list;
    while (*p) {
        const char *sep = p;
        while (*sep && *sep != ';' && *sep != ':') sep++;
        size_t len = (size_t)(sep - p);
        if (len > 0u && len < 460u) {
            char cand[512];
            int n = snprintf(cand, sizeof(cand), "%.*s/libq4_dsp_skel_v79.so", (int)len, p);
            if (n > 0 && (size_t)n < sizeof(cand) && access(cand, R_OK) == 0) {
                return true;
            }
        }
        p = (*sep) ? (sep + 1) : sep;
    }
    return false;
}

static const char *select_dsp_open_uri(bool is_v79, bool *out_used_v79_uri) {
    if (out_used_v79_uri) *out_used_v79_uri = false;
    if (is_v79) {
        if (path_has_v79_skel(getenv("ADSP_LIBRARY_PATH")) ||
            path_has_v79_skel(getenv("CDSP_LIBRARY_PATH")) ||
            access("./libq4_dsp_skel_v79.so", R_OK) == 0 ||
            access("/vendor/dsp/cdsp/libq4_dsp_skel_v79.so", R_OK) == 0) {
            if (out_used_v79_uri) *out_used_v79_uri = true;
            return "file:///libq4_dsp_skel_v79.so?q4_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        }
    }
    return q4_dsp_URI "&_dom=cdsp";
}

/* Wave-9 Pillar 1 (§1.5): Lazy 40-bit extended VA QSA indexer backing on Hexagon v81
 * when max_context > 65,536 and seq grows past 65,536 tokens (0 B startup RAM; skipped on v79!). */
static int ensure_kv_idx_ext40(q4_engine_t *eng, uint32_t target_end_pos) {
    if (!eng || !eng->dsp_ring_active || !eng->kv_paged || eng->kv_slab_idx < 0) return 0;
    if (eng->cfg.max_context <= 65536u || target_end_pos <= 65536u) return 0;
    if (q4_arch_is_v79(eng->hw.arch_ver, eng->hw.hvx_128b_units)) return 0;
    if (target_end_pos <= eng->idx_ext40_cap_toks) return 0;

    uint32_t need_toks = q4_align_up_u32(target_end_pos, 65536u);
    if (need_toks > eng->cfg.max_context) {
        need_toks = q4_align_up_u32(eng->cfg.max_context, 4u);
    }
    if (need_toks <= eng->idx_ext40_cap_toks) return 0;

#ifndef FASTRPC_MAP_FD_EXTENDED
#  define FASTRPC_MAP_FD_EXTENDED 17
#endif
#ifndef FASTRPC_MAP_FD_DELAYED_EXTENDED
#  define FASTRPC_MAP_FD_DELAYED_EXTENDED 18
#endif
#ifdef RPCMEM_FLAG_CACHED
    const uint32_t idx_rpc_flags = RPCMEM_FLAG_CACHED;
#else
    const uint32_t idx_rpc_flags = RPCMEM_DEFAULT_FLAGS;
#endif

    const uint32_t n_layers = Q4_QSA_LAYERS + (eng->has_mtp_mapped ? 1u : 0u);
    const uint32_t new_cap_blocks = (need_toks + 3u) / 4u;
    const uint64_t new_stride = q4_align_up_u64((uint64_t)new_cap_blocks * (uint64_t)Q4_QSA_IDX_DIM * 2ULL, 128ULL);
    const size_t   new_bytes  = (size_t)q4_align_up_u64((uint64_t)n_layers * new_stride, 4096ULL);

    void *np = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, idx_rpc_flags, new_bytes);
    if (!np) return -1;
    int nfd = rpcmem_to_fd(np);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, nfd, np, 0, new_bytes,
                     (enum fastrpc_map_flags)FASTRPC_MAP_FD_EXTENDED) != 0 &&
        fastrpc_mmap(CDSP_DOMAIN_ID, nfd, np, 0, new_bytes,
                     (enum fastrpc_map_flags)FASTRPC_MAP_FD_DELAYED_EXTENDED) != 0) {
        rpcmem_free(np);
        return -1;
    }
    int32_t dmrc = -1;
    uint64 nva = 0ULL, npa = 0ULL;
    if (q4_dsp_map_fd_va(eng->dsp_h, nfd, &dmrc, &nva, &npa) != 0 || dmrc != 0 || !q4_va_is_ext40(nva)) {
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, nfd, np, new_bytes);
        rpcmem_free(np);
        return -1;
    }
    memset(np, 0, new_bytes);

    /* Preserve any previously written 40-bit indexer blocks across 64K growth steps */
    uint8_t *old_ptr    = eng->idx_ext40_ptr;
    int32_t  old_fd     = eng->idx_ext40_fd;
    size_t   old_bytes  = eng->idx_ext40_bytes;
    uint64_t old_stride = eng->idx_ext40_layer_stride_b;
    bool     old_dsp_m  = eng->idx_ext40_dsp_mapped;
    bool     old_va_m   = eng->idx_ext40_va_mapped;
    if (old_ptr && old_stride > 0ULL) {
        if (!eng->cfg.no_dmabuf_sync && old_fd >= 0) dmabuf_sync_dir(old_fd, false);
        const size_t copy_b = (old_stride < new_stride) ? (size_t)old_stride : (size_t)new_stride;
        for (uint32_t l = 0u; l < n_layers; l++) {
            memcpy((uint8_t *)np + (size_t)l * (size_t)new_stride,
                   old_ptr + (size_t)l * (size_t)old_stride,
                   copy_b);
        }
    }
    if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(nfd, true);

    eng->idx_ext40_ptr            = (uint8_t *)np;
    eng->idx_ext40_fd             = nfd;
    eng->idx_ext40_va             = nva;
    eng->idx_ext40_bytes          = new_bytes;
    eng->idx_ext40_layer_stride_b = new_stride;
    eng->idx_ext40_cap_toks       = need_toks;
    eng->idx_ext40_is_rpcmem      = true;
    eng->idx_ext40_dsp_mapped     = true;
    eng->idx_ext40_va_mapped      = true;

    /* Publish new 40-bit indexer backing in q4_kv_paging_desc_t & sync to DSP */
    q4_slab_t *kv_sl = &eng->slabs[eng->kv_slab_idx];
    if (kv_sl->host_ptr && eng->kv_mb_ctx.desc_off + sizeof(q4_kv_paging_desc_t) <= kv_sl->size_bytes) {
        q4_kv_paging_desc_t desc;
        memcpy(&desc, kv_sl->host_ptr + eng->kv_mb_ctx.desc_off, sizeof(desc));
        desc.idx_ext40_vaddr    = nva;
        desc.idx_layer_stride_b = new_stride;
        desc.idx_cap_blocks     = new_cap_blocks;
        desc.flags             |= Q4_KVP_FLAG_EXT40_IDX;
        memcpy(kv_sl->host_ptr + eng->kv_mb_ctx.desc_off, &desc, sizeof(desc));
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(kv_sl->dmabuf_fd, true);
    }

    if (old_ptr) {
        if (old_va_m && old_fd >= 0) {
            int32_t urc = 0;
            (void)q4_dsp_unmap_fd_va(eng->dsp_h, old_fd, &urc);
        }
        if (old_dsp_m && old_fd >= 0) {
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, old_fd, old_ptr, old_bytes);
        }
        rpcmem_free(old_ptr);
    }
    if (eng->cfg.verbose) {
        fprintf(stderr, "[q4-npu] kv_idx_ext40: grown to %u toks (%u blocks, %.1f MiB, dva=0x%llx)\n",
                need_toks, new_cap_blocks, (double)new_bytes / 1048576.0, (unsigned long long)nva);
    }
    return 0;
}

static int init_hexagon_v81_session(q4_engine_t *eng, uint64_t total_budget_b) {
#if defined(Q4_ANDROID_APK_DLOPEN)
    if (!q4_fastrpc_dl_available()) {
        if (eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] libcdsprpc.so unavailable via dlopen; falling back to ARM64 CPU\n");
        }
        return -1;
    }
#endif
    /* Wave-9 Pillar 2 (#549 P0-1): Probe real CDSP ARCH_VER / HVX / EXTENDED_MAP BEFORE open! */
    uint32_t probed_arch = 0u, probed_hvx = 0u;
    int probed_ext_map = -1;
    {
        fastrpc_capability cap;
        memset(&cap, 0, sizeof(cap));
        cap.domain = CDSP_DOMAIN_ID;
        cap.attribute_ID = ARCH_VER;
        if (remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0 && cap.capability != 0u) {
            probed_arch = cap.capability;
        }
        memset(&cap, 0, sizeof(cap));
        cap.domain = CDSP_DOMAIN_ID;
        cap.attribute_ID = HVX_SUPPORT_128B;
        if (remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0 && cap.capability != 0u) {
            probed_hvx = cap.capability;
        }
        memset(&cap, 0, sizeof(cap));
        cap.domain = CDSP_DOMAIN_ID;
        cap.attribute_ID = EXTENDED_MAP_SUPPORT;
        if (remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0) {
            probed_ext_map = (int)cap.capability;
        }
    }
    /* #1316: Fail closed on pre-v79 CDSP (e.g. v73 SM8550, v75 SM8650/SM8735) before skel open! */
    if (probed_arch != 0u && !q4_arch_is_supported_npu(probed_arch)) {
        fprintf(stderr,
                "[q4-npu] Unsupported Hexagon CDSP arch 0x%04x (requires Hexagon v79 or v81+); "
                "failing closed to ARM64 CPU\n",
                q4_arch_canonical_ver(probed_arch, false));
        return -1;
    }
    bool is_v79 = q4_arch_is_v79(probed_arch, probed_hvx);

    /* Verified Android 16 recipe (hw-gate #25): no rpcmem_init/deinit, &_dom=cdsp */
    struct remote_rpc_control_unsigned_module um;
    memset(&um, 0, sizeof(um));
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    if (rc != 0) {
        if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] UNSIGNED_MODULE rc=0x%x\n", rc);
        return -1;
    }
    eng->hw.unsigned_pd = true;

    bool used_v79_uri = false;
    const char *uri = select_dsp_open_uri(is_v79, &used_v79_uri);
    rc = q4_dsp_open(uri, &eng->dsp_h);
    if (rc != 0 && used_v79_uri) {
        if (eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] libq4_dsp_skel_v79.so open rc=0x%x; retrying default libq4_dsp_skel.so\n",
                    (unsigned)rc);
        }
        rc = q4_dsp_open(q4_dsp_URI "&_dom=cdsp", &eng->dsp_h);
    }
    if (rc != 0) {
        if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] q4_dsp_open rc=0x%x\n", rc);
        return -1;
    }
    eng->dsp_open = true;

    uint32_t abi=0, hwt=0, hvx=0, hmx=0, vtcm=0, clk=0;
    int32_t pwr_rc=-1, hmx_rc=-1;
    if (q4_dsp_get_caps(eng->dsp_h, &abi, &hwt, &hvx, &hmx, &vtcm, &clk, &pwr_rc, &hmx_rc) == 0) {
        if (!is_v79 && q4_arch_is_v79(probed_arch, hvx ? hvx : probed_hvx)) {
            is_v79 = true;
        }
        eng->hw.arch_ver       = q4_arch_canonical_ver(probed_arch, is_v79);
        eng->hw.hw_threads     = hwt;
        eng->hw.hvx_128b_units = hvx;
        eng->hw.hmx_units      = hmx;
        eng->hw.vtcm_bytes     = vtcm;
        eng->hw.clk_mhz        = clk;
        eng->hw.hmx_enabled    = (hmx_rc == 0);
    } else {
        eng->hw.arch_ver       = q4_arch_canonical_ver(probed_arch, is_v79);
    }

    /* #549 P0-1: NEVER attempt dma40 / EXT_VA40 on SM8750 Hexagon v79 (or when EXTENDED_MAP=0) */
    if ((is_v79 || probed_ext_map == 0) && eng->cfg.tier2_mode == Q4_T2_DMA40) {
        eng->cfg.tier2_mode = Q4_T2_HYBRID_CPU;
        if (eng->cfg.verbose) {
            fprintf(stderr,
                    "[q4-npu] %s: disabling dma40 EXT_VA40, using hybrid-cpu Tier-2 (3.5 GiB VA cap)\n",
                    is_v79 ? "Hexagon v79 (SM8750) detected" : "EXTENDED_MAP_SUPPORT=0");
        }
    }

    /* FastRPC low-latency QoS (#129/#134): RPC_POLL_QOS(1000 us) cuts RTT 93.7->56.0 us (-40%).
     * Hard-clamped <= Q4_FASTRPC_QOS_MAX_US (5000 us); NEVER pass 10000 us (NG-HW-16 -> rc=0xe!). */
    uint32_t active_qos_mode = eng->cfg.fastrpc_qos_mode;
    if (active_qos_mode > Q4_FASTRPC_QOS_POLL) active_qos_mode = Q4_FASTRPC_QOS_POLL;
    uint32_t active_qos_us = eng->cfg.fastrpc_qos_us;
    if (active_qos_mode == Q4_FASTRPC_QOS_DISABLE) {
        active_qos_us = 0u;
    } else {
        if (active_qos_us == 0u) active_qos_us = Q4_FASTRPC_QOS_DEF_US;
        if (active_qos_us > Q4_FASTRPC_QOS_MAX_US) active_qos_us = Q4_FASTRPC_QOS_MAX_US;
    }
#ifdef DSPRPC_CONTROL_LATENCY
    if (active_qos_mode != Q4_FASTRPC_QOS_DISABLE) {
        struct remote_rpc_control_latency lc;
        memset(&lc, 0, sizeof(lc));
        lc.enable  = active_qos_mode;
        lc.latency = active_qos_us;
        int qrc = remote_handle64_control(eng->dsp_h, DSPRPC_CONTROL_LATENCY, &lc, sizeof(lc));
        if (qrc != 0) qrc = remote_handle_control(DSPRPC_CONTROL_LATENCY, &lc, sizeof(lc));
        if (qrc != 0) {
            if (eng->cfg.verbose) {
                fprintf(stderr, "[q4-npu] WARN: DSPRPC_CONTROL_LATENCY(mode=%s us=%u) rc=0x%x\n",
                        q4_qos_mode_to_str(active_qos_mode), active_qos_us, (unsigned)qrc);
            }
            active_qos_mode = Q4_FASTRPC_QOS_DISABLE;
            active_qos_us   = 0u;
        } else if (eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] FastRPC QoS: mode=%s latency=%u us\n",
                    q4_qos_mode_to_str(active_qos_mode), active_qos_us);
        }
    }
#endif

    /* 1. Uncached 64 KiB persistent IPC ring + HAP_mmap_get 32-bit DSP VA */
    void *rp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 65536u);
    if (!rp) return -1;
    memset(rp, 0, 65536u);
    eng->ring = (q4_ipc_ring_t *)rp;
    eng->ring_fd = rpcmem_to_fd(rp);
    eng->ring_is_rpcmem = true;
    eng->ring->magic                   = Q4_IPC_MAGIC;
    eng->ring->abi_version             = Q4_IPC_ABI_VERSION;
    eng->ring->ring_bytes              = (uint32_t)sizeof(q4_ipc_ring_t);
    eng->ring->ring_cap                = Q4_IPC_RING_CAP;
    eng->ring->doorbell_mode           = Q4_DOORBELL_ADAPTIVE;
    eng->ring->spin_iters_before_yield = 50000u;
    eng->ring->requested_threads       = eng->hw.hvx_128b_units ? eng->hw.hvx_128b_units : 8u;
    /* #211 §8(a) / #219: 4000 ms MOE_WAIT pcycle watchdog (leaves 6s margin under 10s FastRPC PD cap) */
    eng->ring->watchdog_max_pcycles    = (eng->hw.clk_mhz ? (uint64_t)eng->hw.clk_mhz : 2112ULL) * 4000000ULL;
    eng->ring->fastrpc_qos_mode        = active_qos_mode;
    eng->ring->fastrpc_qos_us          = active_qos_us;

    rc = fastrpc_mmap(CDSP_DOMAIN_ID, eng->ring_fd, rp, 0, 65536u, FASTRPC_MAP_FD);
    if (rc != 0) {
        if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] fastrpc_mmap(ring) rc=0x%x\n", rc);
        return -1;
    }
    eng->ring_dsp_mapped = true;

    int32_t mrc = -1; uint64 r_dva = 0, r_dpa = 0;
    rc = q4_dsp_map_fd_va(eng->dsp_h, eng->ring_fd, &mrc, &r_dva, &r_dpa);
    if (rc != 0 || mrc != 0 || r_dva == 0ULL) {
        if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] map_fd_va(ring) rc=0x%x mrc=%d\n", rc, mrc);
        return -1;
    }
    eng->ring_dsp_va   = r_dva;
    eng->ring_va_mapped = true;

    uint64_t t1_cap = (total_budget_b < Q4_TIER1_VA_BUDGET_MAX) ? total_budget_b : Q4_TIER1_VA_BUDGET_MAX;
    uint64_t t1_used = 65536u, tot_alloc = 65536u;

    /* 2. Resident model slabs inside Tier-1 3.50 GiB DSP VA */
    if (eng->has_rm) {
        /* 2a. METADATA slab: .q4rm hdr + tensor_dir + expert_dir (+ .q4d hdr + tensor_dir) */
        size_t td_b  = (size_t)eng->rm_hdr.tensor_count * sizeof(q4_tensor_desc_t);
        size_t ed_b  = (size_t)eng->rm_hdr.expert_count * sizeof(q4_expert_desc_t);
        size_t dft_b = (eng->has_df && eng->df_tensors)
                     ? (size_t)eng->df_hdr.tensor_count * sizeof(q4_tensor_desc_t) : 0u;
        size_t off_td  = 4096u;
        size_t off_ed  = (size_t)q4_align_up_u64(off_td + td_b, 128u);
        size_t off_dfh = (size_t)q4_align_up_u64(off_ed + ed_b, 128u);
        size_t off_dft = (size_t)q4_align_up_u64(off_dfh + (dft_b ? sizeof(q4_dflash2_header_t) : 0u), 128u);
        size_t meta_b  = (size_t)q4_align_up_u64(off_dft + dft_b, 4096u);
        int sm = alloc_t1_slab(eng, Q4_RGN_METADATA, meta_b, 0ULL,
                               RPCMEM_DEFAULT_FLAGS, Q4_RGN_FLAG_READONLY, &t1_used, t1_cap, &tot_alloc);
        if (sm < 0) return -1;
        uint8_t *mh = eng->slabs[sm].host_ptr;
        uint64_t md = eng->slabs[sm].dsp_va;
        memset(mh, 0, meta_b);
        memcpy(mh, &eng->rm_hdr, sizeof(eng->rm_hdr));
        if (td_b) memcpy(mh + off_td, eng->rm_tensors, td_b);
        if (ed_b) memcpy(mh + off_ed, eng->rm_experts, ed_b);
        eng->ring->state.rm_header_vaddr  = md;
        eng->ring->state.tensor_dir_vaddr = td_b ? (md + off_td) : 0ULL;
        eng->ring->state.expert_dir_vaddr = ed_b ? (md + off_ed) : 0ULL;
        if (dft_b) {
            memcpy(mh + off_dfh, &eng->df_hdr, sizeof(eng->df_hdr));
            memcpy(mh + off_dft, eng->df_tensors, dft_b);
        }
        dmabuf_sync_dir(eng->slabs[sm].dmabuf_fd, true);

        /* 2b. DENSE_TRUNK (1,427.6 MiB -> auto-splits <=512 MiB if needed) */
        if (load_segment_into_t1(eng, eng->cfg.model_path, Q4_RGN_DENSE_TRUNK,
                                 eng->rm_hdr.dense_data_off, eng->rm_hdr.dense_data_bytes,
                                 eng->rm_tensors, eng->rm_hdr.tensor_count,
                                 &t1_used, t1_cap, &tot_alloc) != 0) {
            if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] failed mapping DENSE_TRUNK into Tier-1 VA\n");
            return -1;
        }
        /* BS-A5: optional fail-closed .q4sc runtime dense attention overlay (+0 B RAM!) */
        if (eng->cfg.dense_overlay_path && eng->cfg.dense_overlay_path[0]) {
            q4_dense_slab_view_t dviews[Q4_MAX_MEM_REGIONS];
            uint32_t n_dv = 0u;
            for (uint32_t si = 0u; si < eng->n_slabs && n_dv < Q4_MAX_MEM_REGIONS; si++) {
                if (eng->slabs[si].kind == Q4_RGN_DENSE_TRUNK && eng->slabs[si].host_ptr) {
                    dviews[n_dv].host_ptr      = eng->slabs[si].host_ptr;
                    dviews[n_dv].file_base_off = eng->slabs[si].file_base_off;
                    dviews[n_dv].size_bytes    = eng->slabs[si].size_bytes;
                    dviews[n_dv].dmabuf_fd     = eng->slabs[si].dmabuf_fd;
                    n_dv++;
                }
            }
            uint32_t ov_cnt = 0u;
            if (q4_dense_overlay_apply_slabs(eng->cfg.dense_overlay_path,
                                             &eng->rm_hdr, eng->rm_tensors,
                                             dviews, n_dv, eng->cfg.no_dmabuf_sync,
                                             eng->dense_overlay_sha256, &ov_cnt,
                                             eng->cfg.verbose) != 0) {
                eng->dense_overlay_failed = true;
                return -1;
            }
            eng->has_dense_overlay   = true;
            eng->dense_overlay_count = ov_cnt;
        }

        /* 2c. LM_HEAD (397.9 MiB + optional W1_SIGN/rnorm) */
        if (load_segment_into_t1(eng, eng->cfg.model_path, Q4_RGN_LM_HEAD,
                                 eng->rm_hdr.lm_head_data_off, eng->rm_hdr.lm_head_data_bytes,
                                 eng->rm_tensors, eng->rm_hdr.tensor_count,
                                 &t1_used, t1_cap, &tot_alloc) != 0) {
            if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] failed mapping LM_HEAD into Tier-1 VA\n");
            return -1;
        }

        /* 2d. MTP blk.40 DENSE ONLY (~32.24 MiB — excludes 432 MiB routed experts!) */
        uint64_t mtp_off = 0, mtp_b = 0;
        if (compute_mtp_dense_span(eng, &mtp_off, &mtp_b)) {
            if (load_segment_into_t1(eng, eng->cfg.model_path, Q4_RGN_MTP_DENSE,
                                     mtp_off, mtp_b, eng->rm_tensors, eng->rm_hdr.tensor_count,
                                     &t1_used, t1_cap, &tot_alloc) == 0) {
                eng->has_mtp_mapped = true;
            }
        }
        eng->hw.has_mtp = eng->has_mtp_mapped;

        /* 2e. Optional DFlash2 (.q4d transformer + pred/succ codebooks if room inside Tier-1 VA) */
        if (dft_b && eng->cfg.dflash2_path) {
            uint64_t df_off = eng->df_hdr.transformer_data_off;
            uint64_t df_end = df_off + eng->df_hdr.transformer_data_bytes;
            if (eng->df_hdr.codebook_pred_bytes > 0) {
                uint64_t pe = eng->df_hdr.codebook_pred_off + eng->df_hdr.codebook_pred_bytes;
                if (pe > df_end) df_end = pe;
            }
            if (eng->df_hdr.codebook_succ_bytes > 0) {
                uint64_t se = eng->df_hdr.codebook_succ_off + eng->df_hdr.codebook_succ_bytes;
                if (se > df_end) df_end = se;
            }
            uint64_t df_span = q4_align_up_u64(df_end - df_off, 4096ULL);
            /* Keep >= 512 MiB headroom for state + KV + IO + staging + hot experts */
            if (t1_used + df_span + (512ULL << 20) <= t1_cap &&
                load_segment_into_t1(eng, eng->cfg.dflash2_path, Q4_RGN_DFLASH2,
                                     df_off, df_span, eng->df_tensors, eng->df_hdr.tensor_count,
                                     &t1_used, t1_cap, &tot_alloc) == 0) {
                eng->ring->state.df_header_vaddr     = md + off_dfh;
                eng->ring->state.df_tensor_dir_vaddr = md + off_dft;
                eng->has_df_mapped = true;
            }
        }
        eng->hw.has_dflash2 = eng->has_df_mapped;

        /* 2f. GDN + PLE + r_trunk_save (+ DFlash2 KV ring & taps) state slab */
        size_t st_b = layout_state_slab(NULL, 0ULL, eng->has_df_mapped);
        int ss = alloc_t1_slab(eng, Q4_RGN_GDN_STATE, st_b, 0ULL,
                               RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
        if (ss < 0) return -1;
        eng->state_slab_idx = ss;
        memset(eng->slabs[ss].host_ptr, 0, st_b);
        layout_state_slab(&eng->ring->state, eng->slabs[ss].dsp_va, eng->has_df_mapped);
        dmabuf_sync_dir(eng->slabs[ss].dmabuf_fd, true);
        eng->hw.state_bytes = st_b;

        /* 2g. Resident KV slab:
         *   - max_context <= 16,384: 100% untouched flat KV slab (qsa_k_idx_pending = 0ULL).
         *   - max_context > 16,384 (32K..1M): Wave-9 Pillar 1 paged partition inside the EXACT SAME
         *     <=137.50 MiB (K8V4) / <=181.50 MiB (INT8) slab (Hot Ring + Shared Gather Arena + 4KVP desc). */
        int skv = -1; size_t kv_b = 0;
        if (eng->cfg.max_context > 16384u) {
            uint32_t ring_toks   = 14336u;
            uint32_t gather_blks = 4096u;
            while (ring_toks >= 1024u) {
                kv_b = q4_layout_kv_slab_paged(NULL, 0ULL, eng->cfg.max_context,
                                               ring_toks, gather_blks,
                                               eng->cfg.kv_format, eng->has_mtp_mapped,
                                               0u, NULL, NULL);
                if (t1_used + kv_b + Q4_TIER1_STAGING_BYTES + (24ULL << 20) <= t1_cap) {
                    skv = alloc_t1_slab(eng, Q4_RGN_KV_CACHE, kv_b, 0ULL,
                                        RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
                    if (skv >= 0) break;
                }
                ring_toks = (ring_toks >> 1) & ~63u;
                if (gather_blks > 512u) gather_blks >>= 1;
            }
            if (skv < 0) return -1;
            memset(eng->slabs[skv].host_ptr, 0, kv_b);
            q4_kv_paging_desc_t pdesc;
            (void)q4_layout_kv_slab_paged(&eng->ring->state, eng->slabs[skv].dsp_va,
                                          eng->cfg.max_context, ring_toks, gather_blks,
                                          eng->cfg.kv_format, eng->has_mtp_mapped,
                                          (uint32_t)skv, &pdesc, &eng->kv_mb_ctx);
            memcpy(eng->slabs[skv].host_ptr + eng->kv_mb_ctx.desc_off, &pdesc, sizeof(pdesc));
            eng->kv_mb_ctx.kv             = eng->kv_spill;
            eng->kv_mb_ctx.kv_slab_host   = eng->slabs[skv].host_ptr;
            eng->kv_mb_ctx.kv_slab_fd     = eng->slabs[skv].dmabuf_fd;
            eng->kv_mb_ctx.no_dmabuf_sync = eng->cfg.no_dmabuf_sync;
            eng->kv_mb_ctx.sync_cb        = dmabuf_sync_dir;
            eng->kv_paged                 = true;
            eng->kv_slab_idx              = skv;
            dmabuf_sync_dir(eng->slabs[skv].dmabuf_fd, true);
            eng->res_ctx_len = ring_toks;
            eng->hw.kv_bytes = kv_b;
            if (eng->cfg.verbose) {
                fprintf(stderr,
                        "[q4-npu] kv_paged_1m: logical_max_ctx=%u ring=%u toks gather=%u blks "
                        "slab=%.2f MiB (0 B extra Tier-1 VA)\n",
                        eng->cfg.max_context, ring_toks, gather_blks, (double)kv_b / 1048576.0);
            }
        } else {
            uint32_t res_ctx = (eng->cfg.max_context < eng->cfg.kv_resident_toks)
                             ? eng->cfg.max_context : eng->cfg.kv_resident_toks;
            if (res_ctx < 64u) res_ctx = 64u;
            res_ctx = (res_ctx + 63u) & ~63u;
            while (res_ctx >= 256u) {
                kv_b = layout_kv_slab(NULL, 0ULL, res_ctx, eng->cfg.kv_format, eng->has_mtp_mapped);
                if (t1_used + kv_b + Q4_TIER1_STAGING_BYTES + (24ULL << 20) <= t1_cap) {
                    skv = alloc_t1_slab(eng, Q4_RGN_KV_CACHE, kv_b, 0ULL,
                                        RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
                    if (skv >= 0) break;
                }
                res_ctx >>= 1;
            }
            if (skv < 0) return -1;
            memset(eng->slabs[skv].host_ptr, 0, kv_b);
            layout_kv_slab(&eng->ring->state, eng->slabs[skv].dsp_va,
                           res_ctx, eng->cfg.kv_format, eng->has_mtp_mapped);
            eng->kv_paged    = false;
            eng->kv_slab_idx = skv;
            dmabuf_sync_dir(eng->slabs[skv].dmabuf_fd, true);
            eng->res_ctx_len = res_ctx;
            eng->hw.kv_bytes = kv_b;
        }

        /* 2h. Shared IO_SCRATCH slab (tokens, embd_in, ple_emb, logits[8*V], dump) */
        compute_io_layout(eng->hw.vocab_size, &eng->io_lo);
        int sio = alloc_t1_slab(eng, Q4_RGN_IO_SCRATCH, eng->io_lo.total_bytes, 0ULL,
                                RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
        if (sio < 0) return -1;
        memset(eng->slabs[sio].host_ptr, 0, eng->io_lo.total_bytes);
        eng->io_scratch_host = eng->slabs[sio].host_ptr;
        eng->io_scratch_dsp  = eng->slabs[sio].dsp_va;
        eng->io_scratch_fd   = eng->slabs[sio].dmabuf_fd;
        eng->ring->state.ple_emb_in_vaddr      = eng->io_scratch_dsp + eng->io_lo.ple_emb_off;
        /* Pre-register Path-3 (#62/#64/#68) hybrid CPU Tier-2 offload buffers in miss_mb */
        eng->ring->miss_mb.cpu_x_moe_dsp_vaddr = eng->io_scratch_dsp + eng->io_lo.cpu_x_moe_off;
        eng->ring->miss_mb.cpu_y_out_dsp_vaddr = eng->io_scratch_dsp + eng->io_lo.cpu_y_out_off;
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);

        /* 2h2. Wave-15A-2: 128 KiB fast-sync Q4_RGN_IO_CTRL slab (0.125 MiB Tier-1 VA) */
        int sioc = alloc_t1_slab(eng, Q4_RGN_IO_CTRL, Q4_IO_CTRL_TOTAL_BYTES, 0ULL,
                                 RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
        if (sioc >= 0) {
            memset(eng->slabs[sioc].host_ptr, 0, Q4_IO_CTRL_TOTAL_BYTES);
            eng->io_ctrl_host     = (q4_io_ctrl_slab_t *)eng->slabs[sioc].host_ptr;
            eng->io_ctrl_dsp      = eng->slabs[sioc].dsp_va;
            eng->io_ctrl_fd       = eng->slabs[sioc].dmabuf_fd;
            eng->io_ctrl_slab_idx = sioc;
            eng->io_ctrl_host->hdr.magic   = Q4_IO_CTRL_MAGIC;
            eng->io_ctrl_host->hdr.version = Q4_IO_CTRL_VER;
            if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_ctrl_fd, true);
        }

        /* 2i. Dedicated unpinnable 96 MiB Tier-1 ping-pong staging ring (Q4_RGN_TIER1_STAGING) */
        int stg = alloc_t1_slab(eng, Q4_RGN_TIER1_STAGING, (size_t)Q4_TIER1_STAGING_BYTES, 0ULL,
                                RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
        if (stg >= 0) {
            eng->t1_staging_chunk.host_ptr   = eng->slabs[stg].host_ptr;
            eng->t1_staging_chunk.dsp_addr   = eng->slabs[stg].dsp_va;
            eng->t1_staging_chunk.dmabuf_fd  = eng->slabs[stg].dmabuf_fd;
            eng->t1_staging_chunk.region_id  = (uint32_t)stg;
            eng->t1_staging_chunk.size_bytes = eng->slabs[stg].size_bytes;
            eng->has_t1_staging = true;
            eng->hw.staging_bytes = eng->slabs[stg].size_bytes;
        }

        /* 2j. Optional Wave-6 Q4LP Loop Sidecar + 25.125 MiB FP32 Core GDN snapshot (0 B if --loop unset!) */
        if (eng->has_loop && eng->cfg.loop_path) {
            q4_loop_slab_layout_t llo;
            q4_loop_compute_slab_layout(eng->loop_file_bytes, &llo);
            int slp = alloc_t1_slab(eng, Q4_RGN_LOOP_SIDECAR, (size_t)llo.total_bytes, 0ULL,
                                    RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
            if (slp < 0) {
                if (eng->cfg.verbose) {
                    fprintf(stderr, "[q4-npu] failed mapping Q4_RGN_LOOP_SIDECAR (%.2f MiB)\n",
                            (double)llo.total_bytes / 1048576.0);
                }
                return -1;
            }
            uint8_t *lh = eng->slabs[slp].host_ptr;
            uint64_t ld = eng->slabs[slp].dsp_va;
            memset(lh, 0, (size_t)llo.q4lp_off);
            if (llo.q4lp_alloc_bytes > eng->loop_file_bytes) {
                memset(lh + llo.q4lp_off + eng->loop_file_bytes, 0,
                       (size_t)(llo.q4lp_alloc_bytes - eng->loop_file_bytes));
            }
            memset(lh + llo.snap_s_off, 0, (size_t)(llo.total_bytes - llo.snap_s_off));
            if (load_file_slice_clean(eng->cfg.loop_path, 0ULL,
                                      lh + llo.q4lp_off, (size_t)eng->loop_file_bytes, -1) != 0) {
                return -1;
            }
            q4_loop_bind_desc_t bd;
            memset(&bd, 0, sizeof(bd));
            bd.magic                    = Q4_LOOP_BIND_MAGIC;
            bd.version                  = 1u;
            bd.q4lp_dsp_vaddr           = ld + llo.q4lp_off;
            bd.q4lp_bytes               = eng->loop_file_bytes;
            bd.core_gdn_snap_s_vaddr    = ld + llo.snap_s_off;
            bd.core_gdn_snap_conv_vaddr = ld + llo.snap_conv_off;
            bd.tau_p1_override          = eng->cfg.loop_tau1;
            bd.tau_p2_override          = eng->cfg.loop_tau2;
            bd.omega_override           = -1.0f;
            memcpy(lh + llo.bind_off, &bd, sizeof(bd));
            dmabuf_sync_dir(eng->slabs[slp].dmabuf_fd, true);
            q4_host_state_set_loop_bind_vaddr(&eng->ring->state, ld + llo.bind_off);
            eng->has_loop_mapped = true;
            eng->hw.loop_bytes   = llo.total_bytes;
        }

        /* 2k. Optional Wave-13B (v0.8.0) Two-Pass K_super=512/1024 32-bit DSP VA DMA-BUF arena.
         *     Strictly <= 24.06 MiB @ 512 / <= 48.11 MiB @ 1024; 0 B when --prefill-mode chunked!
         *     Mapped via FASTRPC_MAP_FD (32-bit directly-dereferenceable DSP VA on BOTH v81 & v79!). */
        if (eng->cfg.prefill_mode == Q4_PREFILL_TWO_PASS) {
            uint32_t ks = q4_k_super_is_valid(eng->cfg.k_super)
                        ? eng->cfg.k_super : Q4_TWO_PASS_KSUPER_DEFAULT;
            uint32_t tk = (eng->cfg.moe_top_k >= 1u && eng->cfg.moe_top_k <= Q4_MOE_MAX_TOP_K)
                        ? (uint32_t)eng->cfg.moe_top_k
                        : ((eng->has_rm && eng->rm_hdr.n_experts_used)
                           ? eng->rm_hdr.n_experts_used : Q4_TOP_K_EXPERTS);
            q4_two_pass_layout_t lo;
            bool lo_ok = (q4_two_pass_compute_layout(ks, tk, &lo) == 0 &&
                          t1_used + lo.total_bytes + (4ULL << 20) <= t1_cap);
            if (!lo_ok && ks == Q4_TWO_PASS_KSUPER_2048) {
                ks = Q4_TWO_PASS_KSUPER_1024;
                lo_ok = (q4_two_pass_compute_layout(ks, tk, &lo) == 0 &&
                         t1_used + lo.total_bytes + (4ULL << 20) <= t1_cap);
            }
            if (lo_ok) {
                void *tp_p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, lo.total_bytes);
                if (tp_p) {
                    int tp_fd = rpcmem_to_fd(tp_p);
                    int32_t dmrc = -1;
                    uint64 tva = 0ULL, tpa = 0ULL;
                    if (tp_fd >= 0 &&
                        fastrpc_mmap(CDSP_DOMAIN_ID, tp_fd, tp_p, 0, lo.total_bytes, FASTRPC_MAP_FD) == 0) {
                        if (q4_dsp_map_fd_va(eng->dsp_h, tp_fd, &dmrc, &tva, &tpa) == 0 &&
                            dmrc == 0 && tva != 0ULL && tva <= 0xFFFFFFFFULL) {
                            memset(tp_p, 0, lo.total_bytes);
                            dmabuf_sync_dir(tp_fd, true);
                            eng->two_pass_arena.layout     = lo;
                            eng->two_pass_arena.base_ptr   = (uint8_t *)tp_p;
                            eng->two_pass_arena.dsp_vaddr  = tva;
                            eng->two_pass_arena.dmabuf_fd  = tp_fd;
                            eng->two_pass_arena.is_rpcmem  = true;
                            eng->two_pass_arena.dsp_mapped = true;
                            eng->two_pass_arena.va_mapped  = true;
                            two_pass_arena_bind_ptrs(&eng->two_pass_arena);
                            t1_used   += lo.total_bytes;
                            tot_alloc += lo.total_bytes;
                            /* #811: Dedicated <=256 KiB fast-sync control DMA-BUF (router_idx/w + CSR)
                             * eliminates 80x/super-chunk full 44.2/88.4 MiB DMA_BUF_IOCTL_SYNC! */
                            if (lo.ctrl_total_bytes > 0u &&
                                t1_used + lo.ctrl_total_bytes + (4ULL << 20) <= t1_cap) {
                                void *cp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                                         lo.ctrl_total_bytes);
                                if (cp) {
                                    int cfd = rpcmem_to_fd(cp);
                                    int32_t cdmrc = -1;
                                    uint64 cva = 0ULL, cpa = 0ULL;
                                    if (cfd >= 0 &&
                                        fastrpc_mmap(CDSP_DOMAIN_ID, cfd, cp, 0, lo.ctrl_total_bytes,
                                                     FASTRPC_MAP_FD) == 0) {
                                        if (q4_dsp_map_fd_va(eng->dsp_h, cfd, &cdmrc, &cva, &cpa) == 0 &&
                                            cdmrc == 0 && cva != 0ULL && cva <= 0xFFFFFFFFULL) {
                                            memset(cp, 0, lo.ctrl_total_bytes);
                                            dmabuf_sync_dir(cfd, true);
                                            if (q4_two_pass_arena_attach_ctrl(&eng->two_pass_arena,
                                                                              (uint8_t *)cp, cva, cfd,
                                                                              true) == 0) {
                                                eng->two_pass_arena.ctrl_dsp_mapped = true;
                                                eng->two_pass_arena.ctrl_va_mapped  = true;
                                                t1_used   += lo.ctrl_total_bytes;
                                                tot_alloc += lo.ctrl_total_bytes;
                                            } else {
                                                int32_t urc = 0;
                                                (void)q4_dsp_unmap_fd_va(eng->dsp_h, cfd, &urc);
                                                (void)fastrpc_munmap(CDSP_DOMAIN_ID, cfd, cp, lo.ctrl_total_bytes);
                                                rpcmem_free(cp);
                                            }
                                        } else {
                                            (void)fastrpc_munmap(CDSP_DOMAIN_ID, cfd, cp, lo.ctrl_total_bytes);
                                            rpcmem_free(cp);
                                        }
                                    } else {
                                        rpcmem_free(cp);
                                    }
                                }
                            }
                        } else {
                            (void)fastrpc_munmap(CDSP_DOMAIN_ID, tp_fd, tp_p, lo.total_bytes);
                            rpcmem_free(tp_p);
                        }
                    } else {
                        rpcmem_free(tp_p);
                    }
                }
            }
            /* #743/#750: Optional [k_super, 10240] FP32 32-bit DSP VA buffer for Wave-13C + DFlash2
             * taps (20.00 MiB @ 512 / 40.00 MiB @ 1024; 0 B on chunked, absent DFlash2, or V4
             * fitq_dense==0 where Wave-13B safely aliases dense_io_main with 0 B extra Tier-1 VA!). */
            if (eng->two_pass_arena.va_mapped && eng->has_df_mapped &&
                eng->hw.fitq_dense_tensor_count > 0u) {
                const size_t df_tb = (size_t)ks * 10240u * sizeof(float);
                if (t1_used + df_tb + (4ULL << 20) <= t1_cap) {
                    void *df_p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, df_tb);
                    if (df_p) {
                        int df_fd = rpcmem_to_fd(df_p);
                        int32_t dmrc = -1;
                        uint64 dva = 0ULL, dpa = 0ULL;
                        if (df_fd >= 0 &&
                            fastrpc_mmap(CDSP_DOMAIN_ID, df_fd, df_p, 0, df_tb, FASTRPC_MAP_FD) == 0) {
                            if (q4_dsp_map_fd_va(eng->dsp_h, df_fd, &dmrc, &dva, &dpa) == 0 &&
                                dmrc == 0 && dva != 0ULL && dva <= 0xFFFFFFFFULL) {
                                memset(df_p, 0, df_tb);
                                dmabuf_sync_dir(df_fd, true);
                                eng->tp_df_taps_ptr        = (uint8_t *)df_p;
                                eng->tp_df_taps_va         = dva;
                                eng->tp_df_taps_fd         = df_fd;
                                eng->tp_df_taps_bytes      = df_tb;
                                eng->tp_df_taps_is_rpcmem  = true;
                                eng->tp_df_taps_dsp_mapped = true;
                                eng->tp_df_taps_va_mapped  = true;
                                t1_used   += df_tb;
                                tot_alloc += df_tb;
                            } else {
                                (void)fastrpc_munmap(CDSP_DOMAIN_ID, df_fd, df_p, df_tb);
                                rpcmem_free(df_p);
                            }
                        } else {
                            rpcmem_free(df_p);
                        }
                    }
                }
            }
        }
    }

    /* 3. Fill remaining Tier-1 3.50 GiB DSP VA with hot expert cache slabs
     *    (leave 4 MiB for slot table; #402 attached Vision reuses t1_staging_chunk for 32-bit vis_io
     *    and maps .q4v in 40-bit extended VA, needing 0 extra 32-bit VA and only 1 spare region slot!) */
    const uint64_t sizes[3] = { 256ULL << 20, 128ULL << 20, 64ULL << 20 };
    const uint64_t reserve_tail = 4ULL << 20;
    const uint32_t t1_rgn_limit = Q4_MAX_MEM_REGIONS - 2u;
    for (int sz_i = 0; sz_i < 3; sz_i++) {
        uint64_t csz = sizes[sz_i];
        while (t1_used + csz + reserve_tail <= t1_cap &&
               eng->n_slabs < t1_rgn_limit &&
               eng->n_t1_chunks < Q4_MAX_MEM_REGIONS) {
            int si = alloc_t1_slab(eng, Q4_RGN_EXPERT_CACHE, (size_t)csz, 0ULL,
                                   RPCMEM_DEFAULT_FLAGS, 0u, &t1_used, t1_cap, &tot_alloc);
            if (si < 0) break;
            q4_rpc_chunk_desc_t *c1 = &eng->t1_chunks[eng->n_t1_chunks++];
            c1->host_ptr   = eng->slabs[si].host_ptr;
            c1->dsp_addr   = eng->slabs[si].dsp_va;
            c1->dmabuf_fd  = eng->slabs[si].dmabuf_fd;
            c1->region_id  = (uint32_t)si;
            c1->size_bytes = csz;
            eng->hw.t1_ecache_bytes += csz;
        }
    }

    /* 3b. #944: Set up Pass B [k_super, 2048] FP32 y_gpu AFTER T1 slabs so T1_exp NEVER loses a
     *     64 MiB slab! On Wave-13C (fitq_dense > 0) or when DFlash2 isn't mapped, alias directly onto
     *     two_pass_arena.layout.dense_io_off (+0 B 32-bit VA, +0 B RAM, 40/40 layers safe!). On
     *     Wave-13B + DFlash2, use leftover post-T1 <64 MiB slack if available, else alias dense_io_off
     *     (guarded to layers < df2_min_tap_layer). Strictly 0 B when --gpu-pass-b is OFF! */
    const uint32_t init_gpu_frac_max =
        (eng->gpu_pass_b_frac_gdn >= 0 || eng->gpu_pass_b_frac_qsa >= 0)
        ? ((q4_two_pass_resolve_layer_gpu_frac(false, eng->cfg.gpu_pass_b_frac,
                                               eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa) >
            q4_two_pass_resolve_layer_gpu_frac(true, eng->cfg.gpu_pass_b_frac,
                                               eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa))
           ? q4_two_pass_resolve_layer_gpu_frac(false, eng->cfg.gpu_pass_b_frac,
                                                eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa)
           : q4_two_pass_resolve_layer_gpu_frac(true, eng->cfg.gpu_pass_b_frac,
                                                eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa))
        : eng->cfg.gpu_pass_b_frac;
    if (eng->two_pass_arena.va_mapped &&
        eng->cfg.gpu_pass_b && init_gpu_frac_max > 0u) {
        const uint32_t yg_ks = eng->two_pass_arena.layout.k_super;
        const size_t   yg_tb = (size_t)yg_ks * Q4_HIDDEN_SIZE * sizeof(float);
        const bool want_dedicated = (eng->has_df_mapped && eng->hw.fitq_dense_tensor_count == 0u);
        if (want_dedicated && t1_used + yg_tb + reserve_tail <= t1_cap) {
            void *yg_p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, yg_tb);
            if (yg_p) {
                int yg_fd = rpcmem_to_fd(yg_p);
                int32_t ymrc = -1;
                uint64 yva = 0ULL, ypa = 0ULL;
                if (yg_fd >= 0 &&
                    fastrpc_mmap(CDSP_DOMAIN_ID, yg_fd, yg_p, 0, yg_tb, FASTRPC_MAP_FD) == 0) {
                    if (q4_dsp_map_fd_va(eng->dsp_h, yg_fd, &ymrc, &yva, &ypa) == 0 &&
                        ymrc == 0 && yva != 0ULL && yva <= 0xFFFFFFFFULL) {
                        memset(yg_p, 0, yg_tb);
                        dmabuf_sync_dir(yg_fd, true);
                        eng->tp_ygpu_ptr              = (uint8_t *)yg_p;
                        eng->tp_ygpu_va               = yva;
                        eng->tp_ygpu_fd               = yg_fd;
                        eng->tp_ygpu_byte_off         = 0u;
                        eng->tp_ygpu_bytes            = yg_tb;
                        eng->tp_ygpu_is_rpcmem        = true;
                        eng->tp_ygpu_dsp_mapped       = true;
                        eng->tp_ygpu_va_mapped        = true;
                        eng->tp_ygpu_aliases_dense_io = false;
                        t1_used   += yg_tb;
                        tot_alloc += yg_tb;
                    } else {
                        (void)fastrpc_munmap(CDSP_DOMAIN_ID, yg_fd, yg_p, yg_tb);
                        rpcmem_free(yg_p);
                    }
                } else {
                    rpcmem_free(yg_p);
                }
            }
        }
        if (!eng->tp_ygpu_va_mapped &&
            eng->two_pass_arena.base_ptr != NULL &&
            eng->two_pass_arena.dmabuf_fd >= 0 &&
            eng->two_pass_arena.dsp_vaddr != 0ULL &&
            yg_tb <= eng->two_pass_arena.layout.dense_io_main_bytes) {
            const size_t doff = eng->two_pass_arena.layout.dense_io_off;
            eng->tp_ygpu_ptr              = eng->two_pass_arena.base_ptr + doff;
            eng->tp_ygpu_va               = eng->two_pass_arena.dsp_vaddr + (uint64_t)doff;
            eng->tp_ygpu_fd               = eng->two_pass_arena.dmabuf_fd;
            eng->tp_ygpu_byte_off         = doff;
            eng->tp_ygpu_bytes            = yg_tb;
            eng->tp_ygpu_is_rpcmem        = false;
            eng->tp_ygpu_dsp_mapped       = false;
            eng->tp_ygpu_va_mapped        = true;
            eng->tp_ygpu_aliases_dense_io = true;
        }
    }

    /* 4. Allocate Tier-2 warm RAM pool:
     *   - Q4_T2_DMA40 (#129/#134): cached rpcmem_alloc2 + fastrpc_mmap(FASTRPC_MAP_FD_EXTENDED=17,
     *     fallback DELAYED_EXTENDED=18; NEVER fastrpc_mem_request which is NULL on device!) ->
     *     40-bit extended CDSP VA (62.5-71.4 GB/s direct uDMA desc_type=10!). Cold O_DIRECT writes
     *     reuse #94 per-worker bounce + DMA_BUF_IOCTL_SYNC. Auto-falls back to hybrid-cpu on fail.
     *   - Q4_T2_HYBRID_CPU / Q4_T2_COPY: 2 MiB-aligned posix_memalign + MADV_HUGEPAGE (#115/#134),
     *     eliminating Android 16 VM_PFNMAP EFAULT (NG-ODIR-DMABUF #91) & maximizing TLB reach. */
#ifndef FASTRPC_MAP_FD_EXTENDED
#  define FASTRPC_MAP_FD_EXTENDED 17
#endif
#ifndef FASTRPC_MAP_FD_DELAYED_EXTENDED
#  define FASTRPC_MAP_FD_DELAYED_EXTENDED 18
#endif
#ifdef RPCMEM_FLAG_CACHED
    const uint32_t q4_t2_rpc_flags = RPCMEM_FLAG_CACHED;
#else
    const uint32_t q4_t2_rpc_flags = RPCMEM_DEFAULT_FLAGS;
#endif
    uint32_t t2_heap_cnt = 0u, t2_dma40_cnt = 0u, t2_ion_cnt = 0u;
    if (eng->cfg.tier2_mode == Q4_T2_TRIO) {
        /* #196: allocate cached rpcmem DMA-BUF slabs (unmapped from DSP VA, up to 5.0 GiB
         * verified SM8850 limit) for Adreno 840v2 CL_MEM_ION_HOST_PTR_QCOM zero-copy! */
        const uint64_t trio_sizes[4] = { 512ULL << 20, 256ULL << 20, 128ULL << 20, 64ULL << 20 };
        const uint64_t trio_ion_cap  = 5120ULL << 20;
        uint64_t trio_used = 0ULL;
        for (int sz_i = 0; sz_i < 4; sz_i++) {
            uint64_t csz = trio_sizes[sz_i];
            while (tot_alloc + csz <= total_budget_b &&
                   trio_used + csz <= trio_ion_cap &&
                   eng->n_t2_chunks < 12u && eng->n_t2_chunks < Q4_MAX_MEM_REGIONS) {
                void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, q4_t2_rpc_flags, (size_t)csz);
                if (!p) break;
                int fd = rpcmem_to_fd(p);
                uint32_t idx = eng->n_t2_chunks++;
                q4_rpc_chunk_desc_t *c2 = &eng->t2_chunks[idx];
                c2->host_ptr   = (uint8_t *)p;
                c2->dsp_addr   = 0ULL;
                c2->dmabuf_fd  = fd;
                c2->region_id  = 100u + idx;
                c2->size_bytes = (size_t)csz;
                eng->t2_chunk_is_rpcmem[idx]  = true;
                eng->t2_chunk_dsp_mapped[idx] = false;
                eng->t2_chunk_va_mapped[idx]  = false;
                eng->hw.t2_ecache_bytes += csz;
                tot_alloc += csz;
                trio_used += csz;
                t2_ion_cnt++;
            }
        }
        if (t2_ion_cnt == 0u && eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] WARN: trio ION rpcmem alloc returned 0 slabs; using heap fallback\n");
        }
    }
    if (eng->cfg.tier2_mode == Q4_T2_DMA40) {
        const uint64_t ext_sizes[4] = { 512ULL << 20, 256ULL << 20, 128ULL << 20, 64ULL << 20 };
        bool wb_ring_bound = false;
        uint64_t wb_seq = 0ULL;
        bool try_wb_delayed = eng->cfg.dma40_wb;
        for (int sz_i = 0; sz_i < 4; sz_i++) {
            uint64_t csz = ext_sizes[sz_i];
            while (tot_alloc + csz <= total_budget_b && eng->n_t2_chunks < Q4_MAX_MEM_REGIONS) {
                void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, q4_t2_rpc_flags, (size_t)csz);
                if (!p) break;
                int fd = rpcmem_to_fd(p);
                int mflags = try_wb_delayed ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_EXTENDED;
                int alt_mflags = try_wb_delayed ? FASTRPC_MAP_FD_EXTENDED : FASTRPC_MAP_FD_DELAYED_EXTENDED;
                if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, (size_t)csz, mflags) != 0) {
                    mflags = alt_mflags;
                    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, (size_t)csz, mflags) != 0) {
                        rpcmem_free(p);
                        break;
                    }
                }
                int32_t dmrc = -1;
                uint64 dva = 0ULL, dpa = 0ULL;
                bool mapped_ok = (q4_dsp_map_fd_va(eng->dsp_h, fd, &dmrc, &dva, &dpa) == 0 &&
                                  dmrc == 0 && q4_va_is_ext40(dva));
                /* #401 GATE-UMA-0 (--dma40-wb): if DELAYED_EXTENDED=18 needs explicit size_bytes
                 * (g.getfd.len == 0 in HAP_GET_FD_INFO), resolve via Q4_OP_REGISTER_MEM which invokes
                 * q4_ext_map_fd_va(s, fd, csz) -> HAP_MEM_MAP(WB|R, EXTENDED_MAP)! */
                if (!mapped_ok && mflags == FASTRPC_MAP_FD_DELAYED_EXTENDED &&
                    eng->ring && eng->n_slabs < Q4_MAX_MEM_REGIONS - 2u) {
                    if (!wb_ring_bound) {
                        uint32_t act_w = 0u;
                        q4_arm64_dsb_osh();
                        if (q4_dsp_init_session(eng->dsp_h, eng->ring_dsp_va, 65536u, 1u,
                                                q4_engine_resolve_session_flags(eng), &act_w) == 0) {
                            wb_ring_bound = true;
                        }
                    }
                    if (wb_ring_bound) {
                        uint32_t rslot = eng->n_slabs;
                        q4_mem_region_t *mr = &eng->ring->regions[rslot];
                        memset(mr, 0, sizeof(*mr));
                        mr->host_vaddr = (uint64_t)(uintptr_t)p;
                        mr->dsp_vaddr  = 0ULL;
                        mr->size_bytes = csz;
                        mr->dmabuf_fd  = fd;
                        mr->region_id  = rslot;
                        mr->kind       = Q4_RGN_EXPERT_CACHE;
                        mr->flags      = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
                        if (eng->ring->n_regions <= rslot) eng->ring->n_regions = rslot + 1u;
                        q4_arm64_dsb_osh();

                        q4_ipc_ring_t *rr = eng->ring;
                        uint64_t head = __atomic_load_n(&rr->cmd_head, __ATOMIC_ACQUIRE);
                        uint32_t cidx = (uint32_t)(head & Q4_IPC_RING_MASK);
                        q4_cmd_t rcmd; memset(&rcmd, 0, sizeof(rcmd));
                        rcmd.seq       = ++wb_seq;
                        rcmd.opcode    = Q4_OP_REGISTER_MEM;
                        rcmd.region_id = rslot;
                        rr->cmds[cidx] = rcmd;
                        q4_arm64_dsb_osh();
                        __atomic_store_n(&rr->cmd_head, head + 1ULL, __ATOMIC_RELEASE);
                        q4_arm64_dsb_osh();

                        uint64 done = 0ULL, pcyc = 0ULL;
                        (void)q4_dsp_run_ring_loop(eng->dsp_h, 0u, 1u, &done, &pcyc);
                        q4_arm64_dsb_osh();
                        uint64_t cpl_h = __atomic_load_n(&rr->cpl_head, __ATOMIC_ACQUIRE);
                        uint64_t cpl_t = __atomic_load_n(&rr->cpl_tail, __ATOMIC_ACQUIRE);
                        if (cpl_h > cpl_t) {
                            q4_cpl_t rcpl = rr->cpls[(uint32_t)(cpl_t & Q4_IPC_RING_MASK)];
                            __atomic_store_n(&rr->cpl_tail, cpl_t + 1ULL, __ATOMIC_RELEASE);
                            q4_arm64_dsb_osh();
                            if (rcpl.status == Q4_OK && q4_va_is_ext40(rcpl.out_val[0])) {
                                dva       = rcpl.out_val[0];
                                dpa       = rcpl.out_val[1];
                                dmrc      = 0;
                                mapped_ok = true;
                            }
                        }
                    }
                }
                if (!mapped_ok && try_wb_delayed && t2_dma40_cnt == 0u &&
                    mflags == FASTRPC_MAP_FD_DELAYED_EXTENDED) {
                    /* Safe fallback to EXTENDED=17 if DELAYED_EXTENDED=18 fails on slab 0 */
                    if (eng->cfg.verbose) {
                        fprintf(stderr, "[q4-npu] WARN: --dma40-wb DELAYED_EXTENDED=18 failed (mrc=%d); falling back to EXTENDED=17\n",
                                dmrc);
                    }
                    (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, (size_t)csz);
                    try_wb_delayed = false;
                    mflags = FASTRPC_MAP_FD_EXTENDED;
                    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, (size_t)csz, mflags) == 0 &&
                        q4_dsp_map_fd_va(eng->dsp_h, fd, &dmrc, &dva, &dpa) == 0 &&
                        dmrc == 0 && q4_va_is_ext40(dva)) {
                        mapped_ok = true;
                    }
                }
                if (!mapped_ok) {
                    if (eng->cfg.verbose) {
                        fprintf(stderr, "[q4-npu] dma40 map_fd_va(sz=%.0f MiB, flag=%d) mrc=%d dva=0x%llx\n",
                                (double)csz / 1048576.0, mflags, dmrc, (unsigned long long)dva);
                    }
                    (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, (size_t)csz);
                    rpcmem_free(p);
                    if (t2_dma40_cnt == 0u) goto dma40_fallback;
                    break;
                }
                if (eng->cfg.verbose && eng->cfg.dma40_wb) {
                    fprintf(stderr, "[q4-npu] dma40_wb: slab=%u sz=%.0f MiB mflags=%d dva=0x%llx\n",
                            t2_dma40_cnt, (double)csz / 1048576.0, mflags, (unsigned long long)dva);
                }
                uint32_t idx = eng->n_t2_chunks++;
                uint32_t rgn_id = 100u + idx;
                /* Leave 1 slab slot for EXP_SLOT_TABLE + 1 slot for transient Q4_RGN_VISION_WEIGHTS */
                if (eng->ring && eng->n_slabs < Q4_MAX_MEM_REGIONS - 2u) {
                    uint32_t rslot = eng->n_slabs++;
                    q4_mem_region_t *mr = &eng->ring->regions[rslot];
                    memset(mr, 0, sizeof(*mr));
                    mr->host_vaddr = (uint64_t)(uintptr_t)p;
                    mr->dsp_vaddr  = dva;
                    mr->size_bytes = csz;
                    mr->dmabuf_fd  = fd;
                    mr->region_id  = rslot;
                    mr->kind       = Q4_RGN_EXPERT_CACHE;
                    mr->flags      = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;
                    eng->ring->n_regions = eng->n_slabs;
                    (void)q4_dsp_register_slab(eng->dsp_h, rslot, dva, csz, mr->flags);
                    rgn_id = rslot;
                }
                q4_rpc_chunk_desc_t *c2 = &eng->t2_chunks[idx];
                c2->host_ptr   = (uint8_t *)p;
                c2->dsp_addr   = dva;
                c2->dmabuf_fd  = fd;
                c2->region_id  = rgn_id;
                c2->size_bytes = (size_t)csz;
                eng->t2_chunk_is_rpcmem[idx]  = true;
                eng->t2_chunk_dsp_mapped[idx] = true;
                eng->t2_chunk_va_mapped[idx]  = true;
                eng->hw.t2_ecache_bytes += csz;
                tot_alloc += csz;
                t2_dma40_cnt++;
            }
        }
dma40_fallback:
        if (t2_dma40_cnt == 0u) {
            if (eng->cfg.verbose) {
                fprintf(stderr, "[q4-npu] WARN: dma40 40-bit VA unavailable; falling back to hybrid-cpu\n");
            }
            eng->cfg.tier2_mode = Q4_T2_HYBRID_CPU;
        } else {
            eng->hw.extended_map = true;
        }
    }
    if (t2_dma40_cnt == 0u && t2_ion_cnt == 0u) {
        const uint64_t t2_sizes[3] = { 256ULL << 20, 128ULL << 20, 64ULL << 20 };
        for (int sz_i = 0; sz_i < 3; sz_i++) {
            uint64_t csz = t2_sizes[sz_i];
            while (tot_alloc + csz <= total_budget_b && eng->n_t2_chunks < Q4_MAX_MEM_REGIONS) {
                void *p = NULL;
                if (posix_memalign(&p, 2u * 1024u * 1024u, (size_t)csz) != 0 || !p) {
                    if (posix_memalign(&p, q4_page_align_bytes(), (size_t)csz) != 0 || !p) break;
                }
#ifdef MADV_HUGEPAGE
                (void)madvise(p, (size_t)csz, MADV_HUGEPAGE);
#endif
                t2_heap_cnt++;
                uint32_t idx = eng->n_t2_chunks++;
                q4_rpc_chunk_desc_t *c2 = &eng->t2_chunks[idx];
                c2->host_ptr   = (uint8_t *)p;
                c2->dsp_addr   = 0;
                c2->dmabuf_fd  = -1;
                c2->region_id  = 100u + idx;
                c2->size_bytes = (size_t)csz;
                eng->t2_chunk_is_rpcmem[idx]  = false;
                eng->t2_chunk_dsp_mapped[idx] = false;
                eng->t2_chunk_va_mapped[idx]  = false;
                eng->hw.t2_ecache_bytes += csz;
                tot_alloc += csz;
            }
        }
    }
    if (eng->cfg.verbose) {
        fprintf(stderr, "[q4-npu] budget=%.1f MiB: T1=%.1f MiB (cap=%.1f), T2=%.1f MiB (heap=%u, dma40=%u, ion_gpu=%u)\n",
                (double)total_budget_b / 1048576.0, (double)t1_used / 1048576.0,
                (double)t1_cap / 1048576.0, (double)eng->hw.t2_ecache_bytes / 1048576.0,
                t2_heap_cnt, t2_dma40_cnt, t2_ion_cnt);
    }
    eng->t2_is_rpcmem          = (t2_dma40_cnt > 0u || t2_ion_cnt > 0u);
    eng->t1_used_bytes         = t1_used;
    eng->t1_cap_bytes          = t1_cap;
    eng->tot_alloc_bytes       = tot_alloc;
    eng->hw.ecache_bytes       = eng->hw.t1_ecache_bytes + eng->hw.staging_bytes + eng->hw.t2_ecache_bytes;
    eng->hw.rpcmem_total_bytes = tot_alloc;
    {
        uint64_t db_t1 = eng->ring_is_rpcmem ? 65536ULL : 0ULL;
        uint64_t db_t2 = 0ULL;
        for (uint32_t i = 0; i < eng->n_slabs; i++) {
            if (eng->slabs[i].is_rpcmem) db_t1 += eng->slabs[i].size_bytes;
        }
        if (eng->two_pass_arena.is_rpcmem && eng->two_pass_arena.base_ptr) {
            db_t1 += eng->two_pass_arena.layout.total_bytes;
        }
        if (eng->two_pass_arena.ctrl_is_rpcmem && eng->two_pass_arena.ctrl_base_ptr) {
            db_t1 += eng->two_pass_arena.layout.ctrl_total_bytes;
        }
        if (eng->tp_df_taps_is_rpcmem && eng->tp_df_taps_ptr) {
            db_t1 += eng->tp_df_taps_bytes;
        }
        if (eng->tp_ygpu_is_rpcmem && eng->tp_ygpu_ptr) {
            db_t1 += eng->tp_ygpu_bytes;
        }
        for (uint32_t i = 0; i < eng->n_t2_chunks; i++) {
            if (eng->t2_chunk_is_rpcmem[i]) db_t2 += eng->t2_chunks[i].size_bytes;
        }
        eng->hw.dma_buf_t1_bytes    = db_t1;
        eng->hw.dma_buf_t2_bytes    = db_t2;
        eng->hw.dma_buf_total_bytes = db_t1 + db_t2;
    }
    eng->hw.dsp_va_limit_mb    = (uint32_t)(Q4_SM8850_DSP_VA_LIMIT >> 20);

    q4_arch_format_backend(eng->hw.arch_ver, is_v79, eng->hw.backend, sizeof(eng->hw.backend));
    eng->use_dsp = true;
    return 0;
}

static int finalize_hexagon_v81_ring(q4_engine_t *eng) {
    if (!eng || !eng->use_dsp || !eng->ring || !eng->ring_va_mapped) return -1;

    /* 5. Allocate UN-CACHED coherent Q4_RGN_EXP_SLOT_TABLE after ecache is built!
     *    #417: Size for T1 + T2 dma40 shared slots so DSP accesses 40-bit T2 experts directly! */
    if (eng->ecache && eng->has_rm) {
        uint32_t n_exp_tot = (uint32_t)eng->rm_hdr.expert_count;
        uint32_t max_slots = q4_ecache_shared_slot_count(eng->ecache);
        size_t off_lkp = (size_t)q4_align_up_u64(sizeof(q4_exp_cache_hdr_t), 128u);
        size_t off_slt = (size_t)q4_align_up_u64(off_lkp + (size_t)n_exp_tot * sizeof(uint32_t), 128u);
        const bool want_d05_mb = (eng->cfg.prefetch_d05 != Q4_D05_OFF) && (eng->d05_pred != NULL);
        size_t off_d05 = (size_t)q4_align_up_u64(off_slt + (size_t)max_slots * sizeof(q4_exp_slot_t), 4096u);
        size_t tbl_b   = want_d05_mb ? (off_d05 + Q4_D05_MB_SIZE) : off_d05;
        int st = alloc_t1_slab(eng, Q4_RGN_EXP_SLOT_TABLE, tbl_b, 0ULL,
                               RPCMEM_FLAG_UNCACHED, 0u,
                               &eng->t1_used_bytes, eng->t1_cap_bytes, &eng->tot_alloc_bytes);
        if (st < 0) return -1;
        eng->exp_slot_slab_idx = st;
        uint8_t *th = eng->slabs[st].host_ptr;
        q4_ecache_bind_shared_table(eng->ecache,
                                    (q4_exp_cache_hdr_t *)th,
                                    (uint32_t *)(th + off_lkp),
                                    (q4_exp_slot_t *)(th + off_slt));
        if (want_d05_mb) {
            q4_exp_cache_hdr_t *chdr = (q4_exp_cache_hdr_t *)th;
            q4_d05_mailbox_t *d05_mb = (q4_d05_mailbox_t *)(th + off_d05);
            memset(d05_mb, 0, sizeof(*d05_mb));
            q4_d05_hdr_ext_t ext;
            ext.magic      = Q4_D05_MB_MAGIC;
            ext.version    = Q4_D05_MB_VERSION;
            ext.d05_mb_off = (uint64_t)off_d05;
            memcpy(chdr->reserved, &ext, sizeof(ext));
            q4_arm64_dsb_osh();
            eng->d05_mb = d05_mb;
            q4_ecache_d05_bind_mailbox(eng->ecache, d05_mb, eng->d05_pred);
        }
        eng->ring->state.exp_cache_hdr_vaddr = eng->slabs[st].dsp_va;
        eng->hw.rpcmem_total_bytes = eng->tot_alloc_bytes;
        if (eng->slabs[st].is_rpcmem) {
            eng->hw.dma_buf_t1_bytes    += eng->slabs[st].size_bytes;
            eng->hw.dma_buf_total_bytes  = eng->hw.dma_buf_t1_bytes + eng->hw.dma_buf_t2_bytes;
        }
    }

    /* 6. Initialize persistent DSP session & spawn q4_dsp_run_ring_loop pthread */
    uint32_t act_w = 0;
    int rc = q4_dsp_init_session(eng->dsp_h, eng->ring_dsp_va, 65536u,
                                 eng->ring->requested_threads,
                                 q4_engine_resolve_session_flags(eng), &act_w);
    if (rc != 0) {
        if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] q4_dsp_init_session rc=0x%x\n", rc);
        return -1;
    }
    pthread_mutex_init(&eng->ring_mu, NULL);
    pthread_cond_init(&eng->ring_cv, NULL);
    eng->ring_sync_init      = true;
    eng->ring_stop_req       = false;
    eng->ring_in_rpc         = false;
    eng->ring_active_waiters = 0u;
    eng->ring_reentries      = 0ULL;
    eng->ring_cmds_done      = 0ULL;
    eng->ring_total_pcycles  = 0ULL;
    atomic_init(&eng->ring_loop_rc, 0);
    atomic_init(&eng->ring_loop_exited, false);
    q4_arm64_dsb_osh();
    if (pthread_create(&eng->ring_thread, NULL, dsp_ring_worker_fn, eng) != 0) return -1;
    eng->ring_thread_running = true;

    q4_cmd_t cmd; q4_cpl_t cpl;
    memset(&cmd, 0, sizeof(cmd)); memset(&cpl, 0, sizeof(cpl));
    cmd.opcode = Q4_OP_PING;
    int prc = eng_ring_submit(eng, &cmd, &cpl, 5000u);
    if (prc != Q4_OK) {
        if (eng->cfg.verbose) log_ring_diag(eng, "Q4_OP_PING", prc, cpl.status);
        return -1;
    }
    if (cpl.out_val[0] > 0) eng->hw.clk_mhz = (uint32_t)cpl.out_val[0];
    /* Wave-15A-2: non-destructive Q4_OP_PING capability bits (0 on legacy skels, 0 extra RTTs) */
    eng->dsp_caps = cpl.flags;
    eng->d05_active = (eng->cfg.prefetch_d05 != Q4_D05_OFF) &&
                      (eng->d05_mb != NULL) && (eng->d05_pred != NULL) &&
                      (eng->ecache != NULL) && (q4_ecache_d05_staging_count(eng->ecache) > 0u) &&
                      ((eng->dsp_caps & Q4_DSP_CAP_PREFETCH_D05) != 0u);
    if (!eng->d05_active && eng->d05_pred) {
        if (eng->ecache) q4_ecache_d05_bind_mailbox(eng->ecache, NULL, NULL);
        q4_d05_predictor_destroy(eng->d05_pred);
        eng->d05_pred = NULL;
    }
    if (eng->cfg.verbose && eng->dsp_caps != 0u) {
        fprintf(stderr,
                "[q4-npu] dsp_caps=0x%08x (spec_commit_draft=%s two_pass_dense=%s tree_verify_k8=%s two_pass_k2048=%s gpu_fuse=%s prefetch_d05=%s)\n",
                eng->dsp_caps,
                (eng->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT) ? "yes" : "no",
                (eng->dsp_caps & Q4_DSP_CAP_TWO_PASS_DENSE)    ? "yes" : "no",
                (eng->dsp_caps & Q4_DSP_CAP_TREE_VERIFY_K8)    ? "yes" : "no",
                (eng->dsp_caps & Q4_DSP_CAP_TWO_PASS_K2048)    ? "yes" : "no",
                (eng->dsp_caps & Q4_DSP_CAP_TWO_PASS_GPU_FUSE) ? "yes" : "no",
                (eng->dsp_caps & Q4_DSP_CAP_PREFETCH_D05)      ? "yes" : "no");
    }
    if (eng->cfg.verbose && eng->cfg.prefetch_d05 != Q4_D05_OFF) {
        fprintf(stderr,
                "[q4-npu] d05_pf: mode=%s active=%s stg_slots=%u dsp_cap=%s\n",
                q4_prefetch_d05_mode_name(eng->cfg.prefetch_d05),
                eng->d05_active ? "yes" : "no",
                eng->ecache ? q4_ecache_d05_staging_count(eng->ecache) : 0u,
                (eng->dsp_caps & Q4_DSP_CAP_PREFETCH_D05) ? "yes" : "no");
    }
    {
        uint32_t dsp_rev = __atomic_load_n(&eng->ring->dsp_arch_rev, __ATOMIC_ACQUIRE);
        if (q4_arch_is_v79(dsp_rev, eng->hw.hvx_128b_units) && eng->hw.arch_ver != 0x8079u) {
            eng->hw.arch_ver = 0x8079u;
            q4_arch_format_backend(eng->hw.arch_ver, true, eng->hw.backend, sizeof(eng->hw.backend));
        } else if (dsp_rev != 0u && q4_arch_is_supported_npu(dsp_rev)) {
            uint32_t c_rev = q4_arch_canonical_ver(dsp_rev, false);
            /* Preserve real probed v83/v85 silicon arch_ver if forward-compat v81 skel reports 0x8081 */
            if (c_rev > eng->hw.arch_ver) {
                eng->hw.arch_ver = c_rev;
                q4_arch_format_backend(eng->hw.arch_ver, false, eng->hw.backend, sizeof(eng->hw.backend));
            }
        }
    }

    if (eng->has_rm) {
        memset(&cmd, 0, sizeof(cmd)); memset(&cpl, 0, sizeof(cpl));
        cmd.opcode  = Q4_OP_INIT;
        /* #832: Resolved tiered CDSP scratch sizing (32 chunked def, >=64 two-pass def, 128 when chunk>64). */
        eng->dsp_max_batch_k = q4_engine_resolve_dsp_max_batch_k(eng->cfg.prefill_mode, eng->cfg.prefill_chunk);
        cmd.batch_k          = eng->dsp_max_batch_k;
        int irc = eng_ring_submit(eng, &cmd, &cpl, 15000u);
        if (irc != Q4_OK) {
            if (eng->cfg.verbose) log_ring_diag(eng, "Q4_OP_INIT", irc, cpl.status);
            return -1;
        }
        eng->dsp_ring_active = true;
    }
    return 0;
}

/* #1114: Shared DSP ring/session stop & complete DMA-BUF unmap/free teardown helpers.
 * Used BOTH by q4_engine_close_with_proof() AND on mid-init failure inside q4_engine_open()
 * so failed DSP open NEVER leaks partial T1/T2 rpcmem slabs or FastRPC mappings! */
static void stop_dsp_ring_and_session(q4_engine_t *eng) {
    if (!eng) return;
    if (eng->ring) {
        __atomic_store_n(&eng->ring->abort_miss_wait, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&eng->ring->shutdown_req, 1u, __ATOMIC_RELEASE);
        q4_arm64_dsb_osh();
    }
    if (eng->ring_thread_running) {
        pthread_mutex_lock(&eng->ring_mu);
        eng->ring_stop_req = true;
        pthread_cond_broadcast(&eng->ring_cv);
        pthread_mutex_unlock(&eng->ring_mu);
        (void)q4_dsp_stop_ring(eng->dsp_h);
        pthread_join(eng->ring_thread, NULL);
        eng->ring_thread_running = false;
        if (eng->cfg.verbose && eng->ring_reentries > 0) {
            fprintf(stderr, "[q4-npu] fastrpc_ring: cmds=%llu reentries=%llu loop_rc=0x%x\n",
                    (unsigned long long)eng->ring_cmds_done,
                    (unsigned long long)eng->ring_reentries,
                    (unsigned)atomic_load_explicit(&eng->ring_loop_rc, memory_order_acquire));
        }
    }
    if (eng->ring_sync_init) {
        pthread_cond_destroy(&eng->ring_cv);
        pthread_mutex_destroy(&eng->ring_mu);
        eng->ring_sync_init = false;
    }
    if (eng->dsp_open) {
        int ssrc = q4_dsp_shutdown_session(eng->dsp_h);
        if (ssrc != 0) {
            fprintf(stderr, "[q4-npu] WARN: q4_dsp_shutdown_session rc=0x%x\n", (unsigned)ssrc);
        }
    }
    eng->dsp_ring_active = false;
}

static void dsp_unmap_one_fd(q4_engine_t *eng, const char *label, int fd,
                             void *host_ptr, size_t size_bytes,
                             bool *io_va_mapped, bool *io_dsp_mapped,
                             uint32_t *io_va_cnt, uint32_t *io_mm_cnt, uint32_t *io_errs) {
    if (io_va_mapped && *io_va_mapped) {
        if (eng->dsp_open && fd >= 0) {
            int32_t urc = 0;
            int rpc_rc = q4_dsp_unmap_fd_va(eng->dsp_h, fd, &urc);
            if (rpc_rc != 0 || urc != 0) {
                if (io_errs) (*io_errs)++;
                fprintf(stderr,
                        "[q4-npu] WARN: q4_dsp_unmap_fd_va(%s fd=%d sz=%.1f MiB) rpc=0x%x urc=%d\n",
                        label, fd, (double)size_bytes / 1048576.0, (unsigned)rpc_rc, urc);
            } else if (io_va_cnt) {
                (*io_va_cnt)++;
            }
        }
        *io_va_mapped = false;
    }
    if (io_dsp_mapped && *io_dsp_mapped) {
        if (host_ptr && fd >= 0) {
            int fmrc = fastrpc_munmap(CDSP_DOMAIN_ID, fd, host_ptr, size_bytes);
            if (fmrc != 0) {
                if (io_errs) (*io_errs)++;
                fprintf(stderr,
                        "[q4-npu] WARN: fastrpc_munmap(%s fd=%d sz=%.1f MiB) rc=0x%x\n",
                        label, fd, (double)size_bytes / 1048576.0, (unsigned)fmrc);
            } else if (io_mm_cnt) {
                (*io_mm_cnt)++;
            }
        }
        *io_dsp_mapped = false;
    }
}

static void unmap_and_free_dsp_slabs(q4_engine_t *eng,
                                     bool *out_clean_close,
                                     uint32_t *out_unmap_errs) {
    if (!eng) return;
    uint32_t va_cnt = 0u, mm_cnt = 0u, free_rpc_cnt = 0u, errs = 0u;

    /* 1. Unmap EVERY mapped DSP VA + SMMU mapping BEFORE q4_dsp_close() and rpcmem_free()! */
    for (uint32_t i = 0; i < eng->n_slabs; i++) {
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "t1_slab[%u:k%u]", i, eng->slabs[i].kind);
        dsp_unmap_one_fd(eng, lbl, eng->slabs[i].dmabuf_fd,
                         eng->slabs[i].host_ptr, eng->slabs[i].size_bytes,
                         &eng->slabs[i].dsp_va_mapped, &eng->slabs[i].dsp_mapped,
                         &va_cnt, &mm_cnt, &errs);
    }
    for (uint32_t i = 0; i < eng->n_t2_chunks; i++) {
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "t2_chunk[%u]", i);
        dsp_unmap_one_fd(eng, lbl, eng->t2_chunks[i].dmabuf_fd,
                         eng->t2_chunks[i].host_ptr, eng->t2_chunks[i].size_bytes,
                         &eng->t2_chunk_va_mapped[i], &eng->t2_chunk_dsp_mapped[i],
                         &va_cnt, &mm_cnt, &errs);
    }
    if (eng->idx_ext40_ptr) {
        dsp_unmap_one_fd(eng, "idx_ext40", eng->idx_ext40_fd,
                         eng->idx_ext40_ptr, eng->idx_ext40_bytes,
                         &eng->idx_ext40_va_mapped, &eng->idx_ext40_dsp_mapped,
                         &va_cnt, &mm_cnt, &errs);
    }
    if (eng->two_pass_arena.ctrl_base_ptr) {
        dsp_unmap_one_fd(eng, "two_pass_ctrl", eng->two_pass_arena.ctrl_dmabuf_fd,
                         eng->two_pass_arena.ctrl_base_ptr, eng->two_pass_arena.layout.ctrl_total_bytes,
                         &eng->two_pass_arena.ctrl_va_mapped, &eng->two_pass_arena.ctrl_dsp_mapped,
                         &va_cnt, &mm_cnt, &errs);
    }
    if (eng->two_pass_arena.base_ptr) {
        dsp_unmap_one_fd(eng, "two_pass_data", eng->two_pass_arena.dmabuf_fd,
                         eng->two_pass_arena.base_ptr, eng->two_pass_arena.layout.total_bytes,
                         &eng->two_pass_arena.va_mapped, &eng->two_pass_arena.dsp_mapped,
                         &va_cnt, &mm_cnt, &errs);
    }
    if (eng->tp_df_taps_ptr) {
        dsp_unmap_one_fd(eng, "tp_df_taps", eng->tp_df_taps_fd,
                         eng->tp_df_taps_ptr, eng->tp_df_taps_bytes,
                         &eng->tp_df_taps_va_mapped, &eng->tp_df_taps_dsp_mapped,
                         &va_cnt, &mm_cnt, &errs);
    }
    if (eng->tp_ygpu_ptr) {
        if (!eng->tp_ygpu_aliases_dense_io) {
            dsp_unmap_one_fd(eng, "tp_ygpu", eng->tp_ygpu_fd,
                             eng->tp_ygpu_ptr, eng->tp_ygpu_bytes,
                             &eng->tp_ygpu_va_mapped, &eng->tp_ygpu_dsp_mapped,
                             &va_cnt, &mm_cnt, &errs);
        } else {
            eng->tp_ygpu_va_mapped  = false;
            eng->tp_ygpu_dsp_mapped = false;
        }
    }
    for (int si = 0; si < 2; si++) {
        if (eng->dsp_ckpt_slots[si].host_ptr) {
            dsp_unmap_one_fd(eng, "q4pc_slot", eng->dsp_ckpt_slots[si].dmabuf_fd,
                             eng->dsp_ckpt_slots[si].host_ptr,
                             (size_t)eng->dsp_ckpt_slots[si].cap_bytes,
                             &eng->dsp_ckpt_slots[si].va_mapped,
                             &eng->dsp_ckpt_slots[si].dsp_mapped,
                             &va_cnt, &mm_cnt, &errs);
        }
    }
    if (eng->ring) {
        dsp_unmap_one_fd(eng, "ipc_ring", eng->ring_fd,
                         eng->ring, 65536u,
                         &eng->ring_va_mapped, &eng->ring_dsp_mapped,
                         &va_cnt, &mm_cnt, &errs);
    }

    /* 2. Close DSP session handle (releases VTCM + HMX + DCVS power votes) */
    bool dsp_clean_close = true;
    if (eng->dsp_open) {
        int crc = q4_dsp_close(eng->dsp_h);
        if (crc != 0) {
            dsp_clean_close = false;
            errs++;
            fprintf(stderr, "[q4-npu] WARN: q4_dsp_close rc=0x%x\n", (unsigned)crc);
        }
        eng->dsp_open = false;
        eng->dsp_h    = 0;
    }

    /* 3. Free ALL rpcmem DMA-BUF (and heap fallback) slabs now that SMMU + GPU refs are 0! */
    if (eng->ring) {
        if (eng->ring_is_rpcmem) { rpcmem_free(eng->ring); free_rpc_cnt++; }
        else free(eng->ring);
        eng->ring           = NULL;
        eng->ring_fd        = -1;
        eng->ring_dsp_va    = 0ULL;
        eng->ring_is_rpcmem = false;
    }
    for (uint32_t i = 0; i < eng->n_slabs; i++) {
        if (eng->slabs[i].host_ptr) {
            if (eng->slabs[i].is_rpcmem) { rpcmem_free(eng->slabs[i].host_ptr); free_rpc_cnt++; }
            else free(eng->slabs[i].host_ptr);
        }
        memset(&eng->slabs[i], 0, sizeof(eng->slabs[i]));
        eng->slabs[i].dmabuf_fd = -1;
    }
    eng->n_slabs = 0u;
    for (uint32_t i = 0; i < eng->n_t2_chunks; i++) {
        if (eng->t2_chunks[i].host_ptr) {
            if (eng->t2_chunk_is_rpcmem[i]) { rpcmem_free(eng->t2_chunks[i].host_ptr); free_rpc_cnt++; }
            else free(eng->t2_chunks[i].host_ptr);
        }
        memset(&eng->t2_chunks[i], 0, sizeof(eng->t2_chunks[i]));
        eng->t2_chunks[i].dmabuf_fd   = -1;
        eng->t2_chunk_is_rpcmem[i]    = false;
        eng->t2_chunk_dsp_mapped[i]   = false;
        eng->t2_chunk_va_mapped[i]    = false;
    }
    eng->n_t2_chunks = 0u;
    eng->n_t1_chunks = 0u;
    memset(eng->t1_chunks, 0, sizeof(eng->t1_chunks));
    memset(&eng->t1_staging_chunk, 0, sizeof(eng->t1_staging_chunk));
    eng->has_t1_staging = false;
    eng->t2_is_rpcmem   = false;

    if (eng->idx_ext40_ptr) {
        if (eng->idx_ext40_is_rpcmem) { rpcmem_free(eng->idx_ext40_ptr); free_rpc_cnt++; }
        else free(eng->idx_ext40_ptr);
        eng->idx_ext40_ptr            = NULL;
        eng->idx_ext40_fd             = -1;
        eng->idx_ext40_va             = 0ULL;
        eng->idx_ext40_bytes          = 0u;
        eng->idx_ext40_layer_stride_b = 0ULL;
        eng->idx_ext40_cap_toks       = 0u;
        eng->idx_ext40_is_rpcmem      = false;
    }
    if (eng->two_pass_arena.base_ptr || eng->two_pass_arena.ctrl_base_ptr) {
        if (eng->two_pass_arena.ctrl_base_ptr) {
            if (eng->two_pass_arena.ctrl_is_rpcmem) { rpcmem_free(eng->two_pass_arena.ctrl_base_ptr); free_rpc_cnt++; }
            else free(eng->two_pass_arena.ctrl_base_ptr);
        }
        if (eng->two_pass_arena.base_ptr) {
            if (eng->two_pass_arena.is_rpcmem) { rpcmem_free(eng->two_pass_arena.base_ptr); free_rpc_cnt++; }
            else free(eng->two_pass_arena.base_ptr);
        }
        memset(&eng->two_pass_arena, 0, sizeof(eng->two_pass_arena));
        eng->two_pass_arena.dmabuf_fd      = -1;
        eng->two_pass_arena.ctrl_dmabuf_fd = -1;
    }
    if (eng->tp_df_taps_ptr) {
        if (eng->tp_df_taps_is_rpcmem) { rpcmem_free(eng->tp_df_taps_ptr); free_rpc_cnt++; }
        else free(eng->tp_df_taps_ptr);
        eng->tp_df_taps_ptr        = NULL;
        eng->tp_df_taps_va         = 0ULL;
        eng->tp_df_taps_fd         = -1;
        eng->tp_df_taps_bytes      = 0u;
        eng->tp_df_taps_is_rpcmem  = false;
        eng->tp_df_taps_dsp_mapped = false;
        eng->tp_df_taps_va_mapped  = false;
    }
    if (eng->tp_ygpu_ptr) {
        if (!eng->tp_ygpu_aliases_dense_io) {
            if (eng->tp_ygpu_is_rpcmem) { rpcmem_free(eng->tp_ygpu_ptr); free_rpc_cnt++; }
            else free(eng->tp_ygpu_ptr);
        }
        eng->tp_ygpu_ptr              = NULL;
        eng->tp_ygpu_va               = 0ULL;
        eng->tp_ygpu_fd               = -1;
        eng->tp_ygpu_byte_off         = 0u;
        eng->tp_ygpu_bytes            = 0u;
        eng->tp_ygpu_is_rpcmem        = false;
        eng->tp_ygpu_dsp_mapped       = false;
        eng->tp_ygpu_va_mapped        = false;
        eng->tp_ygpu_aliases_dense_io = false;
    }
    for (int si = 0; si < 2; si++) {
        if (eng->dsp_ckpt_slots[si].host_ptr) {
            if (eng->dsp_ckpt_slots[si].is_rpcmem) { rpcmem_free(eng->dsp_ckpt_slots[si].host_ptr); free_rpc_cnt++; }
            else free(eng->dsp_ckpt_slots[si].host_ptr);
            eng->dsp_ckpt_slots[si].host_ptr   = NULL;
            eng->dsp_ckpt_slots[si].dmabuf_fd  = -1;
            eng->dsp_ckpt_slots[si].dsp_va     = 0ULL;
            eng->dsp_ckpt_slots[si].cap_bytes  = 0ULL;
            eng->dsp_ckpt_slots[si].is_rpcmem  = false;
            eng->dsp_ckpt_slots[si].dsp_mapped = false;
            eng->dsp_ckpt_slots[si].va_mapped  = false;
            eng->dsp_ckpt_slots[si].valid      = false;
        }
    }

    eng->io_scratch_host      = NULL;
    eng->io_scratch_dsp       = 0ULL;
    eng->io_scratch_fd        = -1;
    if (!eng->io_ctrl_owned_host) {
        eng->io_ctrl_host     = NULL;
        eng->io_ctrl_dsp      = 0ULL;
        eng->io_ctrl_fd       = -1;
    }
    eng->io_ctrl_slab_idx     = -1;
    eng->exp_slot_slab_idx    = -1;
    eng->kv_slab_idx          = -1;
    eng->state_slab_idx       = -1;
    eng->kv_paged             = false;
    eng->has_mtp_mapped       = false;
    eng->has_df_mapped        = false;
    eng->has_loop_mapped      = false;
    eng->use_dsp              = false;
    eng->dsp_ring_active      = false;
    eng->t1_used_bytes        = 0ULL;
    eng->t1_cap_bytes         = 0ULL;
    eng->tot_alloc_bytes      = 0ULL;
    eng->hw.dma_buf_t1_bytes    = 0ULL;
    eng->hw.dma_buf_t2_bytes    = 0ULL;
    eng->hw.dma_buf_total_bytes = 0ULL;
    eng->hw.t1_ecache_bytes     = 0ULL;
    eng->hw.t2_ecache_bytes     = 0ULL;
    eng->hw.staging_bytes       = 0ULL;
    eng->hw.ecache_bytes        = 0ULL;
    eng->hw.rpcmem_total_bytes  = 0ULL;

    if (eng->cfg.verbose || errs > 0u) {
        fprintf(stderr,
                "[q4-npu] dsp_teardown: unmap_va=%u munmap=%u rpcmem_free=%u errs=%u dsp_close_ok=%s\n",
                va_cnt, mm_cnt, free_rpc_cnt, errs, dsp_clean_close ? "yes" : "no");
    }
    if (out_clean_close) *out_clean_close = dsp_clean_close;
    if (out_unmap_errs)  *out_unmap_errs  = errs;
}
#else
static int eng_ring_submit(q4_engine_t *eng, const q4_cmd_t *cmd,
                           q4_cpl_t *out_cpl, uint64_t timeout_ms) {
    if (!eng || !eng->ring || !cmd) return Q4_ERR_INVALID_ARG;
    return q4_ipc_ring_submit_and_pump_kv(eng->ring, eng->ecache,
                                          eng->kv_paged ? &eng->kv_mb_ctx : NULL,
                                          cmd, out_cpl,
                                          &eng->abort_flag, NULL, NULL, timeout_ms);
}
#endif

static void build_engine_model_fp_sha256(const q4_engine_t *eng, uint8_t out_fp_sha[32]) {
    uint8_t fp_in[256];
    memset(fp_in, 0, sizeof(fp_in));
    uint64_t f_tc = eng->has_rm ? eng->rm_hdr.tensor_count : 0ULL;
    uint64_t f_ec = eng->has_rm ? eng->rm_hdr.expert_count : 0ULL;
    uint64_t f_db = eng->has_rm ? eng->rm_hdr.dense_data_bytes : 0ULL;
    uint32_t f_kv = eng->cfg.kv_format;
    uint32_t f_mt = eng->hw.has_mtp ? 1u : 0u;
    uint32_t f_df = eng->hw.has_dflash2 ? 1u : 0u;
    uint32_t f_vb = eng->hw.vocab_size;
    memcpy(fp_in + 0,  eng->hw.quant_profile, 64);
    memcpy(fp_in + 64, &f_tc, 8);
    memcpy(fp_in + 72, &f_ec, 8);
    memcpy(fp_in + 80, &f_db, 8);
    memcpy(fp_in + 88, &f_kv, 4);
    memcpy(fp_in + 92, &f_mt, 4);
    memcpy(fp_in + 96, &f_df, 4);
    memcpy(fp_in + 100, &f_vb, 4);
    if (eng->has_rm) memcpy(fp_in + 112, eng->rm_hdr.source_sha256, 32);
    if (eng->has_dense_overlay) {
        q4_prefix_mix_dense_overlay_fp(fp_in, eng->dense_overlay_sha256);
    }
    q4_prefix_apply_moe_fp(fp_in, eng->moe_top_k, eng->moe_k_train, eng->moe_norm_cal, out_fp_sha);
}

void q4_purge_allocator_memory(void) {
#if defined(__ANDROID__) && defined(M_PURGE_ALL)
    (void)mallopt(M_PURGE_ALL, 0);
#elif defined(__ANDROID__) && defined(M_PURGE)
    (void)mallopt(M_PURGE, 0);
#endif
}

void q4_engine_get_model_fp_sha256(const q4_engine_t *eng, uint8_t out_fp_sha[32]) {
    if (!out_fp_sha) return;
    if (!eng) {
        memset(out_fp_sha, 0, 32u);
        return;
    }
    if (eng->model_fp_valid) {
        memcpy(out_fp_sha, eng->model_fp_sha256, 32u);
    } else {
        build_engine_model_fp_sha256(eng, out_fp_sha);
    }
}

void q4_engine_get_last_ngram(const q4_engine_t *eng, int32_t out_ngram[3], uint32_t *out_hist_len) {
    if (out_ngram) {
        if (eng) {
            out_ngram[0] = eng->last_ngram[0];
            out_ngram[1] = eng->last_ngram[1];
            out_ngram[2] = eng->last_ngram[2];
        } else {
            out_ngram[0] = out_ngram[1] = out_ngram[2] = -1;
        }
    }
    if (out_hist_len) *out_hist_len = eng ? eng->hist_len : 0u;
}

static void eng_hist_refresh_ngram(q4_engine_t *eng) {
    if (!eng) return;
    eng->last_ngram[0] = (eng->hist_tokens && eng->hist_len >= 3u) ? eng->hist_tokens[eng->hist_len - 3u] : -1;
    eng->last_ngram[1] = (eng->hist_tokens && eng->hist_len >= 2u) ? eng->hist_tokens[eng->hist_len - 2u] : -1;
    eng->last_ngram[2] = (eng->hist_tokens && eng->hist_len >= 1u) ? eng->hist_tokens[eng->hist_len - 1u] : -1;
}

static void eng_hist_truncate(q4_engine_t *eng, uint32_t new_len) {
    if (!eng) return;
    if (new_len < eng->hist_len) {
        eng->hist_len = new_len;
        eng_hist_refresh_ngram(eng);
    }
    eng->verify_pending_k = 0u;
}

static void eng_hist_record(q4_engine_t *eng,
                            uint32_t start_pos,
                            const int32_t *tokens,
                            uint32_t n_tok,
                            const int32_t *caller_hist,
                            size_t caller_hist_len) {
    if (!eng || !tokens || n_tok == 0u) return;
    const uint64_t end64 = (uint64_t)start_pos + (uint64_t)n_tok;
    if (end64 > 2097152ULL) return;
    const uint32_t end_pos = (uint32_t)end64;

    if (end_pos > eng->hist_cap) {
        uint32_t ncap = eng->hist_cap ? eng->hist_cap : 1024u;
        while (ncap < end_pos) {
            if (ncap >= 1048576u) { ncap = end_pos; break; }
            ncap *= 2u;
        }
        int32_t *nb = (int32_t *)realloc(eng->hist_tokens, (size_t)ncap * sizeof(int32_t));
        if (!nb) {
            /* Even under OOM, maintain exact 3-token rolling window */
            for (uint32_t i = 0u; i < n_tok; i++) {
                eng->last_ngram[0] = eng->last_ngram[1];
                eng->last_ngram[1] = eng->last_ngram[2];
                eng->last_ngram[2] = tokens[i];
            }
            return;
        }
        if (ncap > eng->hist_cap) {
            memset(nb + eng->hist_cap, 0, (size_t)(ncap - eng->hist_cap) * sizeof(int32_t));
        }
        eng->hist_tokens = nb;
        eng->hist_cap    = ncap;
    }

    /* Backfill prefix if caller jumped past current hist_len using caller_hist */
    if (start_pos > eng->hist_len) {
        if (caller_hist && caller_hist_len >= (size_t)start_pos) {
            memcpy(eng->hist_tokens + eng->hist_len,
                   caller_hist + eng->hist_len,
                   (size_t)(start_pos - eng->hist_len) * sizeof(int32_t));
        } else {
            memset(eng->hist_tokens + eng->hist_len, 0,
                   (size_t)(start_pos - eng->hist_len) * sizeof(int32_t));
        }
    }
    memcpy(eng->hist_tokens + start_pos, tokens, (size_t)n_tok * sizeof(int32_t));
    eng->hist_len = end_pos;
    eng_hist_refresh_ngram(eng);
}

static void eng_hist_stash_verify(q4_engine_t *eng,
                                  uint32_t start_pos,
                                  const int32_t *tokens,
                                  uint32_t n_tok) {
    if (!eng || !tokens || n_tok == 0u) return;
    uint32_t k = (n_tok <= Q4_MAX_VERIFY_K) ? n_tok : Q4_MAX_VERIFY_K;
    memcpy(eng->verify_pending_toks, tokens, (size_t)k * sizeof(int32_t));
    eng->verify_pending_start = start_pos;
    eng->verify_pending_k     = k;
}

static void eng_hist_commit_verify(q4_engine_t *eng,
                                   const uint8_t *win_path,
                                   uint32_t n_keep) {
    if (!eng || n_keep == 0u || eng->verify_pending_k == 0u) return;
    int32_t committed[Q4_MAX_VERIFY_K];
    uint32_t cnt = 0u;
    if (win_path) {
        for (uint32_t i = 0u; i < n_keep && cnt < Q4_MAX_VERIFY_K; i++) {
            uint8_t idx = win_path[i];
            if (idx < eng->verify_pending_k) committed[cnt++] = eng->verify_pending_toks[idx];
        }
    } else {
        uint32_t lim = (n_keep < eng->verify_pending_k) ? n_keep : eng->verify_pending_k;
        for (uint32_t i = 0u; i < lim && cnt < Q4_MAX_VERIFY_K; i++) {
            committed[cnt++] = eng->verify_pending_toks[i];
        }
    }
    if (cnt > 0u) {
        eng_hist_record(eng, eng->verify_pending_start, committed, cnt, NULL, 0u);
    }
    eng->verify_pending_k = 0u;
}

static void init_engine_prefix_cache(q4_engine_t *eng, const q4_engine_config_t *local) {
    if (!eng || !local) return;
    const bool use_v2 = (local->state_cache_dir && local->state_cache_dir[0]);
    const bool use_v1 = (!use_v2 && local->prefix_cache_dir && local->prefix_cache_dir[0]);
    if (!use_v2 && !use_v1) return;

    uint8_t fp_sha[32];
    build_engine_model_fp_sha256(eng, fp_sha);
    if (use_v2) {
        uint32_t pc_max = local->prefix_cache_max_entries ? local->prefix_cache_max_entries : 64u;
        uint32_t max_mb = local->state_cache_max_mb ? local->state_cache_max_mb : Q4_STATE_CACHE_DEF_MB;
        eng->prefix_cache = q4_prefix_cache_open_v2(local->state_cache_dir, fp_sha, pc_max, max_mb,
                                                    eng->moe_top_k, eng->moe_k_train, eng->moe_norm_cal);
        if (eng->prefix_cache && local->prefix_cache_ram_slots > 0u) {
            q4_prefix_cache_set_ram_slots(eng->prefix_cache, local->prefix_cache_ram_slots);
        }
        if (!eng->prefix_cache && local->verbose) {
            fprintf(stderr, "[q4-npu] WARN: failed to open state cache v2 dir '%s'\n",
                    local->state_cache_dir);
        }
    } else {
        uint32_t pc_max = local->prefix_cache_max_entries ? local->prefix_cache_max_entries : 32u;
        eng->prefix_cache = q4_prefix_cache_open_ex(local->prefix_cache_dir, fp_sha, pc_max,
                                                    eng->moe_top_k, eng->moe_k_train, eng->moe_norm_cal);
        if (eng->prefix_cache && local->prefix_cache_ram_slots > 0u) {
            q4_prefix_cache_set_ram_slots(eng->prefix_cache, local->prefix_cache_ram_slots);
        }
        if (!eng->prefix_cache && local->verbose) {
            fprintf(stderr, "[q4-npu] WARN: failed to open prefix cache dir '%s'\n",
                    local->prefix_cache_dir);
        }
    }
}

q4_engine_t *q4_engine_open(const q4_engine_config_t *cfg) {
    q4_engine_config_t local;
    if (cfg) local = *cfg;
    else q4_engine_config_default(&local);

    if (!local.gdn_hmx_pp_explicit) {
        const char *env_pp = getenv("Q4_GDN_HMX_PP");
        if (env_pp && env_pp[0]) {
            local.gdn_hmx_pp = q4_parse_gdn_hmx_pp_env(env_pp);
        }
    }
    if (!local.gpu_pass_b_explicit) {
        const char *env_gpb = getenv("Q4_GPU_PASS_B");
        if (env_gpb && env_gpb[0]) {
            local.gpu_pass_b = q4_parse_gpu_pass_b_env(env_gpb);
        }
    }
    bool gpu_frac_locked = local.gpu_pass_b_frac_explicit;
    {
        const bool pp_active = q4_parse_gpu_pass_b_pingpong_env(getenv("HARMONY_GPU_PASS_B_PINGPONG"));
        const char *env_frac = getenv("Q4_GPU_PASS_B_FRAC");
        if (!env_frac || !env_frac[0]) env_frac = getenv("HARMONY_GPU_PASS_B_FRAC");
        if (!local.gpu_pass_b_frac_explicit && env_frac && env_frac[0]) {
            char *endp = NULL;
            long ev = strtol(env_frac, &endp, 10);
            if (endp && endp != env_frac && *endp == '\0' && ev >= 0L) {
                gpu_frac_locked = true;
            }
        }
        local.gpu_pass_b_frac = q4_resolve_gpu_pass_b_frac(
            local.gpu_pass_b_frac, local.gpu_pass_b_frac_explicit, pp_active, env_frac);
    }
    if (local.gpu_pass_b_frac > Q4_GPU_PASS_B_FRAC_MAX) {
        local.gpu_pass_b_frac = Q4_GPU_PASS_B_FRAC_MAX;
    }
    if (!local.prefetch_d05_explicit) {
        const char *env_d05 = getenv("Q4_PREFETCH_D05");
        if (env_d05 && env_d05[0]) {
            local.prefetch_d05 = q4_parse_prefetch_d05_mode(env_d05, local.prefetch_d05);
        }
    }

    if (local.shortlist_k == 0u)                 local.shortlist_k = Q4_SHORTLIST_K_DEFAULT;
    else if (local.shortlist_k < Q4_SHORTLIST_K_MIN) local.shortlist_k = Q4_SHORTLIST_K_MIN;
    else if (local.shortlist_k > Q4_SHORTLIST_K_MAX) local.shortlist_k = Q4_SHORTLIST_K_MAX;

    q4_engine_t *eng = (q4_engine_t *)calloc(1, sizeof(*eng));
    if (!eng) return NULL;
    eng->owner_epoch = atomic_fetch_add_explicit(&g_q4_engine_owner_epoch_seq, 1ULL, memory_order_acq_rel) + 1ULL;
    eng->cfg = local;
    eng->gpu_pass_b_frac_locked = gpu_frac_locked;
    eng->gpu_pass_b_frac_gdn    = q4_parse_gpu_pass_b_layer_frac_env(getenv("Q4_GPU_PASS_B_FRAC_GDN"));
    eng->gpu_pass_b_frac_qsa    = q4_parse_gpu_pass_b_layer_frac_env(getenv("Q4_GPU_PASS_B_FRAC_QSA"));
    eng->dsp_max_batch_k = q4_engine_resolve_dsp_max_batch_k(local.prefill_mode, local.prefill_chunk);
    eng->ring_fd = -1;
    eng->tp_df_taps_fd = -1;
    eng->tp_ygpu_fd = -1;
    eng->dsp_ckpt_slots[0].dmabuf_fd = -1;
    eng->dsp_ckpt_slots[1].dmabuf_fd = -1;
    pthread_mutex_init(&eng->stat_mu, NULL);
    atomic_init(&eng->abort_flag, false);
    atomic_init(&eng->power_mode, 1u);
    atomic_init(&eng->power_transitions, 0ULL);
    atomic_init(&eng->last_activity_ns, q4_now_ns());
    atomic_init(&eng->thermal_status, 0);
    atomic_init(&eng->thermal_cpu_cap, 6u);
    atomic_init(&eng->last_thermal_ns, 0ULL);

    q4_sys_info_t sys;
    q4_read_sys_info(&sys);
    if (!q4_k_super_is_valid(eng->cfg.k_super)) {
        eng->cfg.k_super = q4_two_pass_resolve_default_k_super(sys.mem_total_mb);
        local.k_super    = eng->cfg.k_super;
    }
    uint64_t budget_b = q4_compute_safe_ram_budget(
        local.ram_budget_mb,
        (uint64_t)(sys.mem_total_mb * 1024.0 * 1024.0),
        (uint64_t)(sys.mem_avail_mb * 1024.0 * 1024.0));

    if (local.model_path && local.model_path[0]) {
        if (load_rm_metadata(eng, local.model_path) != 0) {
            fprintf(stderr, "[q4-npu] ERROR: invalid or unreadable .q4rm '%s'\n", local.model_path);
            q4_engine_close(eng);
            return NULL;
        }
    }
    if (local.dflash2_path && local.dflash2_path[0]) {
        if (load_dflash2_header(eng, local.dflash2_path) != 0 && local.verbose) {
            fprintf(stderr, "[q4-npu] WARN: invalid .q4d '%s'\n", local.dflash2_path);
        }
    }
    if (local.mtp_path && local.mtp_path[0]) {
        if (load_mtp_header(eng, local.mtp_path) != 0 && local.verbose) {
            fprintf(stderr, "[q4-npu] WARN: invalid .q4m '%s'\n", local.mtp_path);
        }
    }
    if (local.loop_path && local.loop_path[0]) {
        if (load_loop_header(eng, local.loop_path) != 0) {
            fprintf(stderr,
                    "[q4-npu] ERROR: invalid or rejected Q4LP sidecar '%s' "
                    "(verify Q4LP v1 header, core=[12..28), and lora_b_param_count == 0)\n",
                    local.loop_path);
            q4_engine_close(eng);
            return NULL;
        }
        eng->active_loop_mode = local.loop_mode_explicit ? local.loop_mode : Q4_LOOP_AUTO;
        eng->hw.has_loop      = true;
        eng->hw.loop_bytes    = eng->loop_file_bytes;
    } else {
        if (local.loop_mode_explicit && local.loop_mode != Q4_LOOP_OFF) {
            fprintf(stderr, "[q4-npu] ERROR: --loop-mode %s requires --loop <path.q4lp>\n",
                    q4_loop_mode_to_str(local.loop_mode));
            q4_engine_close(eng);
            return NULL;
        }
        eng->active_loop_mode = Q4_LOOP_OFF;
    }

    if (local.tokenizer_path && local.tokenizer_path[0]) {
        eng->tok = q4_tok_load(local.tokenizer_path);
        if (!eng->tok) {
            fprintf(stderr, "[q4-npu] ERROR: failed to load canonical Q4TK tokenizer '%s'\n",
                    local.tokenizer_path);
            q4_engine_close(eng);
            return NULL;
        }
    } else {
        uint32_t vs = eng->has_rm ? eng->rm_hdr.vocab_size : Q4_VOCAB_SIZE;
        eng->tok = q4_tok_create_dummy(vs);
    }

    if (local.engram_path && local.engram_path[0]) {
        eng->engram = q4_engram_open(local.engram_path, local.engram_threads);
        if (!eng->engram) {
            fprintf(stderr, "[q4-npu] WARN: failed to open Q4EN/Q4E2 Engram '%s'\n", local.engram_path);
        } else if (local.engram_cache_mb > 0) {
            if (q4_engram_set_cache_mb(eng->engram, local.engram_cache_mb) != 0 && local.verbose) {
                fprintf(stderr, "[q4-npu] WARN: failed to allocate %u MiB Engram LRU cache\n",
                        local.engram_cache_mb);
            }
        }
    }
    if (eng->has_rm && (eng->rm_hdr.flags & Q4_MODEL_FLAG_HAS_TOKEN_EMBD) &&
        eng->rm_hdr.embd_data_off != 0) {
        if (!eng->engram) eng->engram = q4_engram_open(NULL, local.engram_threads);
        if (eng->engram) {
            const q4_tensor_desc_t *embd_td = NULL;
            for (uint64_t i = 0; i < eng->rm_hdr.tensor_count; i++) {
                if (eng->rm_tensors[i].tensor_id == Q4_TID_TOKEN_EMBD) {
                    embd_td = &eng->rm_tensors[i];
                    break;
                }
            }
            (void)q4_engram_attach_token_embd_desc(eng->engram, local.model_path, embd_td,
                                                   eng->rm_hdr.embd_data_off,
                                                   eng->rm_hdr.vocab_size,
                                                   eng->rm_hdr.hidden_size);
        }
    }

    snprintf(eng->hw.backend, sizeof(eng->hw.backend), "cpu-ref");
    eng->hw.has_rm_file         = eng->has_rm;
    eng->hw.vocab_size          = q4_tok_vocab_size(eng->tok);
    eng->hw.n_embd              = eng->has_rm ? eng->rm_hdr.hidden_size    : Q4_HIDDEN_SIZE;
    eng->hw.n_layers            = eng->has_rm ? eng->rm_hdr.n_layers       : Q4_TRUNK_LAYERS;
    eng->hw.n_experts           = eng->has_rm ? eng->rm_hdr.n_experts      : Q4_NUM_EXPERTS;
    eng->hw.n_expert_used       = eng->has_rm ? eng->rm_hdr.n_experts_used : Q4_TOP_K_EXPERTS;
    eng->hw.max_expert_bytes    = eng->has_rm ? eng->rm_hdr.max_expert_bytes : 0u;
    eng->hw.default_layout_mode = eng->has_rm ? (uint8_t)eng->rm_hdr.default_layout_mode : 0u;
    eng->hw.dense_bytes         = eng->has_rm ? eng->rm_hdr.dense_data_bytes : 0ULL;
    eng->hw.lm_head_bytes       = eng->has_rm ? eng->rm_hdr.lm_head_data_bytes : 0ULL;
    eng->hw.has_engram          = (eng->engram != NULL && q4_engram_header(eng->engram) != NULL);
    eng->hw.has_mtp             = eng->has_rm ? ((eng->rm_hdr.flags & Q4_MODEL_FLAG_HAS_MTP) != 0 || eng->has_mtp_file) : true;
    eng->hw.has_dflash2         = eng->has_df || (!eng->has_rm && !local.dflash2_path);
    /* Populate valid single-char ASCII token IDs for clean UTF-8 --cpu-ref streaming */
    for (int ch = 0; ch < 128; ch++) {
        eng->ascii_tok[ch] = ch;
        if (ch >= 32 && ch < 127 && eng->tok) {
            char cs = (char)ch;
            int32_t tid = -1;
            if (q4_tok_encode(eng->tok, &cs, 1, false, &tid, 1) == 1 && tid >= 0) {
                eng->ascii_tok[ch] = tid;
            }
        }
    }

    if (eng->has_rm) {
        snprintf(eng->hw.quant_profile, sizeof(eng->hw.quant_profile), "%s", eng->rm_hdr.quant_profile);
        eng->hw.rm_scale_audit = eng->rm_hdr.scale_audit;
        for (uint64_t i = 0; i < eng->rm_hdr.tensor_count; i++) {
            uint16_t tid = eng->rm_tensors[i].tensor_id;
            if (tid == Q4_TID_LM_HEAD_1BIT)  eng->hw.has_1bit_lm_head  = true;
            if (tid == Q4_TID_LM_HEAD_RNORM) eng->hw.has_lm_head_rnorm = true;
            if (tid == Q4_TID_KV_V_CENTER)   eng->hw.has_kv_v_center   = true;
        }
    }
    if (eng->has_df) eng->hw.df_scale_audit = eng->df_hdr.scale_audit;

    if (local.kv_resident_toks == 0) local.kv_resident_toks = 16384u;
    if (local.max_context == 0) local.max_context = Q4_DEFAULT_MAX_CTX;
    if (local.max_context > Q4_MAX_CONTEXT_TOKS) local.max_context = Q4_MAX_CONTEXT_TOKS;
    /* Intelligence-first auto KV (#42/#57): use K8V4_G64 when calibrated 20 KiB kv_v_center
     * is present, else INT8_SYM (cos=0.9999967 vs 0.9940281 uncentered K8V4)! */
    if (!local.kv_format_explicit && eng->has_rm) {
        local.kv_format = eng->hw.has_kv_v_center ? Q4_KV_FMT_K8V4_G64 : Q4_KV_FMT_INT8_SYM;
    }
    /* #245/#294: auto-select --tier2-mode dma40 on TRELLIS32 FNT-i8 / FITQ32 packs unless explicit */
    if (!local.tier2_mode_explicit && eng->has_rm) {
        bool has_fitq32 = (eng->rm_hdr.default_layout_mode == Q4_LAYOUT_HVX_FITQ32 ||
                           eng->hw.has_fitq_dense);
        bool has_trellis32 = (eng->rm_hdr.default_layout_mode == Q4_LAYOUT_HVX_TRELLIS32 ||
                              has_fitq32);
        if ((!has_trellis32 || !has_fitq32) && eng->rm_experts) {
            for (uint64_t i = 0; i < eng->rm_hdr.expert_count; i++) {
                uint8_t lm = eng->rm_experts[i].layout_mode;
                if (lm == Q4_LAYOUT_HVX_FITQ32) {
                    has_trellis32 = true;
                    has_fitq32 = true;
                    break;
                }
                if (lm == Q4_LAYOUT_HVX_TRELLIS32) {
                    has_trellis32 = true;
                }
            }
        }
        q4_tier2_mode_t sel = q4_select_default_tier2_mode(false, local.tier2_mode, has_trellis32);
        if (sel != local.tier2_mode && local.verbose) {
            fprintf(stderr, "[q4-npu] %s pack detected: auto-selecting --tier2-mode %s\n",
                    has_fitq32 ? "FITQ32 v4" : "TRELLIS32 FNT-i8",
                    q4_tier2_mode_to_str(sel));
        }
        local.tier2_mode = sel;
    }
    eng->cfg = local;

    eng->hw.kv_format           = local.kv_format;
    eng->hw.kv_bytes            = estimate_kv_bytes(local.max_context, local.kv_resident_toks,
                                                    local.kv_format, eng->hw.has_mtp);
    /* Lazy paged KV cache (0 RAM / 0 disk allocated until seq_len grows; supports 1M ctx!) */
    eng->kv_spill = q4_kv_create(Q4_QSA_LAYERS + (eng->hw.has_mtp ? 1u : 0u),
                                 local.max_context, local.kv_resident_toks,
                                 local.kv_format, local.kv_spill_file);
    eng->hw.state_bytes         = 64ULL * 1024ULL * 1024ULL;
    eng->hw.vtcm_bytes          = 8u * 1024u * 1024u;
    eng->hw.dsp_va_limit_mb     = (uint32_t)(Q4_SM8850_DSP_VA_LIMIT >> 20);

    eng->io_scratch_fd     = -1;
    eng->io_ctrl_fd        = -1;
    eng->io_ctrl_slab_idx  = -1;
    eng->exp_slot_slab_idx = -1;
    eng->kv_slab_idx       = -1;
    eng->state_slab_idx    = -1;
    eng->idx_ext40_fd              = -1;
    eng->two_pass_arena.dmabuf_fd      = -1;
    eng->two_pass_arena.ctrl_dmabuf_fd = -1;
    eng->tp_df_taps_fd                 = -1;
#if defined(Q4_USE_DSP_HOST_REF)
    eng->href_rm_fd = -1;
    eng->href_df_fd = -1;
#endif

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (!local.cpu_ref_mode) {
        if (local.verbose) {
            fprintf(stderr,
                    "[q4-npu] mem_open: MemTotal=%.1f MB MemAvail=%.1f MB -> budget=%.1f MiB\n",
                    sys.mem_total_mb, sys.mem_avail_mb, (double)budget_b / 1048576.0);
        }
        if (init_hexagon_v81_session(eng, budget_b) != 0) {
            /* #1114: Immediately release any partially-allocated T1/T2 DMA-BUF slabs & DSP handle
             * (e.g. 1.43 GiB DENSE_TRUNK mapped before LM_HEAD failed) before falling back! */
            stop_dsp_ring_and_session(eng);
            unmap_and_free_dsp_slabs(eng, NULL, NULL);
            q4_purge_allocator_memory();
            snprintf(eng->hw.backend, sizeof(eng->hw.backend), "cpu-ref");
            if (local.verbose) {
                fprintf(stderr, "[q4-npu] WARN: falling back to cpu-ref backend (partial DSP slabs released)\n");
            }
        }
    }
#elif defined(Q4_USE_DSP_HOST_REF)
    (void)budget_b;
    if (eng->has_rm) {
        if (init_host_ref_session(eng) != 0 && local.verbose) {
            fprintf(stderr, "[q4-npu] WARN: dsp-host-ref init failed, falling back to mock cpu-ref\n");
        }
    }
#else
    (void)budget_b;
    (void)load_file_slice_clean;
#endif

    /* Wave-15A-2: 4 KiB-aligned 128 KiB host Q4_RGN_IO_CTRL fallback (host-ref / cpu-ref / tight VA)
     * plus ONE-TIME DFlash2 mask_token_id embedding upload into io_ctrl->mask_embd_bf16[2048]! */
    if (!eng->io_ctrl_host) {
        void *ioc_p = NULL;
        if (posix_memalign(&ioc_p, 4096u, Q4_IO_CTRL_TOTAL_BYTES) == 0 && ioc_p) {
            memset(ioc_p, 0, Q4_IO_CTRL_TOTAL_BYTES);
            eng->io_ctrl_host              = (q4_io_ctrl_slab_t *)ioc_p;
            eng->io_ctrl_dsp               = (uint64_t)(uintptr_t)ioc_p;
            eng->io_ctrl_fd                = -1;
            eng->io_ctrl_owned_host        = true;
            eng->io_ctrl_host->hdr.magic   = Q4_IO_CTRL_MAGIC;
            eng->io_ctrl_host->hdr.version = Q4_IO_CTRL_VER;
        }
    }
    if (eng->io_ctrl_host && eng->has_df && eng->engram) {
        int32_t mask_id = eng->df_hdr.mask_token_id
                        ? (int32_t)eng->df_hdr.mask_token_id
                        : (int32_t)Q4_TOK_DFLASH_MASK;
        if (q4_engram_read_token_embd_bf16(eng->engram, &mask_id, 1u,
                                           eng->io_ctrl_host->mask_embd_bf16) == 0) {
            eng->io_ctrl_host->hdr.magic         = Q4_IO_CTRL_MAGIC;
            eng->io_ctrl_host->hdr.version       = Q4_IO_CTRL_VER;
            eng->io_ctrl_host->hdr.flags        |= Q4_IO_CTRL_FLAG_MASK_VALID;
            eng->io_ctrl_host->hdr.mask_token_id = (uint32_t)mask_id;
            eng->io_ctrl_mask_valid              = true;
            if (!eng->cfg.no_dmabuf_sync && eng->io_ctrl_fd >= 0) {
                dmabuf_sync_dir(eng->io_ctrl_fd, true);
            }
        }
    }

    /* BS-A5: Strict fail-closed enforcement for --dense-overlay across all backends (DSP/host-ref/cpu-ref) */
    if (local.dense_overlay_path && local.dense_overlay_path[0]) {
        if (eng->dense_overlay_failed) {
            fprintf(stderr, "[q4-npu] ERROR: --dense-overlay '%s' failed validation/load (refusing un-overlaid fallback)\n",
                    local.dense_overlay_path);
            q4_engine_close(eng);
            return NULL;
        }
        if (!eng->has_dense_overlay) {
            uint32_t ov_cnt = 0u;
            if (!eng->has_rm || !eng->rm_tensors ||
                q4_dense_overlay_apply_slabs(local.dense_overlay_path,
                                             &eng->rm_hdr, eng->rm_tensors,
                                             NULL, 0u, true,
                                             eng->dense_overlay_sha256, &ov_cnt,
                                             local.verbose) != 0) {
                fprintf(stderr, "[q4-npu] ERROR: --dense-overlay '%s' validation failed\n",
                        local.dense_overlay_path);
                q4_engine_close(eng);
                return NULL;
            }
            eng->has_dense_overlay   = true;
            eng->dense_overlay_count = ov_cnt;
        }
    }

    if (eng->has_rm && eng->rm_experts && (eng->n_t1_chunks > 0 || eng->has_t1_staging)) {
        uint32_t total_exp = (uint32_t)eng->rm_hdr.expert_count;
        uint32_t n_exp_layers = total_exp / eng->hw.n_experts;
        q4_expert_loc_t *locs = (q4_expert_loc_t *)malloc(total_exp * sizeof(q4_expert_loc_t));
        if (locs) {
            for (uint32_t i = 0; i < total_exp; i++) {
                locs[i].file_offset  = eng->rm_experts[i].file_offset;
                locs[i].byte_size    = eng->rm_experts[i].payload_bytes;
                locs[i].aligned_size = eng->rm_experts[i].total_bytes;
            }
            const q4_rpc_chunk_desc_t *init_ch = (eng->n_t1_chunks > 0) ? eng->t1_chunks : &eng->t1_staging_chunk;
            uint32_t init_n = (eng->n_t1_chunks > 0) ? eng->n_t1_chunks : 1u;
            eng->ecache = q4_ecache_create(local.model_path, n_exp_layers, eng->hw.n_experts,
                                           locs, 0, init_ch, init_n, local.io_threads, NULL);
            free(locs);
            if (eng->ecache && eng->n_t1_chunks > 0 && eng->has_t1_staging) {
                (void)q4_ecache_attach_staging_ring(eng->ecache, &eng->t1_staging_chunk);
            }
            if (eng->ecache && eng->n_t2_chunks > 0) {
                /* Seed key_freq before slicing Tier-2 chunks for Zipf-demand-aware class budgeting (v3.6). */
                if (local.expert_profile_in && local.expert_profile_in[0]) {
                    (void)q4_ecache_load_profile(eng->ecache, local.expert_profile_in, false, 0.70);
                }
                /* #963/#965: When --prefetch-d05 != off on dma40, tail-carve exact 6-slot staging
                 * (<= 9.375 MiB, 0 B T1 VA, 0 extra fastrpc_mmap, equal-RAM Rule #2 accounting,
                 * 100% compatible with Adreno Vulkan BDA on eng->t2_chunks!). Strictly +0 B when OFF! */
                q4_rpc_chunk_desc_t t2_attach[Q4_MAX_MEM_REGIONS];
                memcpy(t2_attach, eng->t2_chunks, (size_t)eng->n_t2_chunks * sizeof(q4_rpc_chunk_desc_t));
                q4_rpc_chunk_desc_t d05_stg_desc;
                bool carved_d05_stg = false;
                if (eng->cfg.prefetch_d05 != Q4_D05_OFF && eng->cfg.tier2_mode == Q4_T2_DMA40) {
                    uint32_t max_exp_al = 4096u;
                    for (uint32_t ei = 0u; ei < total_exp; ei++) {
                        if (eng->rm_experts[ei].total_bytes > max_exp_al) {
                            max_exp_al = eng->rm_experts[ei].total_bytes;
                        }
                    }
                    const size_t stg_stride = (size_t)q4_align_up_u64(max_exp_al, 4096u);
                    const size_t stg_bytes  = (size_t)Q4_D05_STAGING_SLOTS * stg_stride;
                    q4_rpc_chunk_desc_t *clast = &t2_attach[eng->n_t2_chunks - 1u];
                    if (q4_va_is_ext40(clast->dsp_addr) && clast->size_bytes >= stg_bytes + (4u << 20)) {
                        const size_t keep_b = (clast->size_bytes - stg_bytes) & ~((size_t)4095u);
                        d05_stg_desc            = *clast;
                        d05_stg_desc.host_ptr   = clast->host_ptr + keep_b;
                        d05_stg_desc.dsp_addr   = clast->dsp_addr + (uint64_t)keep_b;
                        d05_stg_desc.size_bytes = clast->size_bytes - keep_b;
                        clast->size_bytes       = keep_b;
                        carved_d05_stg          = true;
                    }
                }
                (void)q4_ecache_attach_tier2(eng->ecache, t2_attach, eng->n_t2_chunks);
                if (carved_d05_stg && q4_ecache_attach_d05_staging(eng->ecache, &d05_stg_desc) > 0u) {
                    eng->d05_pred = q4_d05_predictor_create(eng->hw.n_layers);
                }
            }
            if (eng->ecache) {
                q4_ecache_set_tier2_mode(eng->ecache, eng->cfg.tier2_mode);
                q4_ecache_set_dmabuf_sync(eng->ecache, !local.no_dmabuf_sync);
                q4_ecache_set_prefill_cold_admit(eng->ecache, local.prefill_cold_admit);
                if (local.prefetch_experts > 0) {
                    q4_ecache_set_prefetch(eng->ecache, local.prefetch_experts);
                }
                if (eng->io_scratch_host && eng->rm_experts &&
                    (eng->cfg.tier2_mode == Q4_T2_HYBRID_CPU || eng->cfg.tier2_mode == Q4_T2_TRIO)) {
                    (void)q4_ecache_bind_offload(
                        eng->ecache, eng->rm_experts,
                        eng->rm_hdr.expert_inter_size ? eng->rm_hdr.expert_inter_size : Q4_EXPERT_INTER,
                        (const float *)(eng->io_scratch_host + eng->io_lo.cpu_x_moe_off),
                        (float *)(eng->io_scratch_host + eng->io_lo.cpu_y_out_off),
                        eng->io_scratch_fd);
                    if (eng->cfg.tier2_mode == Q4_T2_TRIO) {
                        if (eng->n_t2_chunks == 0u ||
                            q4_ecache_bind_gpu_offload(eng->ecache, eng->t2_chunks, eng->n_t2_chunks,
                                                       eng->cfg.gpu_t2_share, local.verbose) != 0) {
                            if (local.verbose) {
                                fprintf(stderr, "[q4-npu] WARN: trio OpenCL unavailable; falling back to hybrid-cpu\n");
                            }
                            eng->cfg.tier2_mode = Q4_T2_HYBRID_CPU;
                            q4_ecache_set_tier2_mode(eng->ecache, Q4_T2_HYBRID_CPU);
                        }
                    }
                } else if (eng->cfg.prefill_gpu_share > 0u &&
                           eng->cfg.prefill_mode != Q4_PREFILL_TWO_PASS &&
                           eng->cfg.tier2_mode == Q4_T2_DMA40 &&
                           eng->io_scratch_host && eng->rm_experts && eng->n_t2_chunks > 0u) {
                    uint32_t pshare = eng->cfg.prefill_gpu_share;
                    if (pshare > 80u) pshare = 80u;
                    uint32_t inter = eng->rm_hdr.expert_inter_size
                                   ? eng->rm_hdr.expert_inter_size : Q4_EXPERT_INTER;
                    if (q4_ecache_bind_prefill_gpu(
                            eng->ecache, eng->rm_experts, inter,
                            (const float *)(eng->io_scratch_host + eng->io_lo.cpu_x_moe_off),
                            (float *)(eng->io_scratch_host + eng->io_lo.cpu_y_out_off),
                            eng->io_scratch_fd, eng->t2_chunks, eng->n_t2_chunks,
                            pshare, local.verbose) == 0) {
                        eng->prefill_gpu_ready = true;
                        if (local.verbose) {
                            q4_expert_cache_stats_t gcs;
                            q4_ecache_get_stats(eng->ecache, &gcs);
                            fprintf(stderr,
                                    "[q4-npu] Wave-11A prefill GPU enabled: share=%u%% backend=%s (hpm=%s, dma40 T2 FITQ32 -> Adreno)\n",
                                    pshare,
                                    gcs.t2_gpu_backend[0] ? gcs.t2_gpu_backend : "opencl-3.0",
                                    gcs.t2_gpu_hpm_active ? "on" : "off");
                        }
                    } else if (local.verbose) {
                        fprintf(stderr,
                                "[q4-npu] WARN: --prefill-gpu-share %u requested but Vulkan/OpenCL unavailable; running solo NPU\n",
                                pshare);
                    }
                }
            }
            if (eng->ecache && local.expert_profile_in && local.expert_profile_in[0]) {
                int loaded = q4_ecache_load_profile_ex(eng->ecache, local.expert_profile_in,
                                                       true, 0.70, local.fast_resume_async_t2);
                if (local.verbose) {
                    fprintf(stderr, "[q4-npu] preloaded %d warm experts (%s) from '%s'\n",
                            loaded,
                            local.fast_resume_async_t2 ? "T1 sync + T2 async" : "T1+T2",
                            local.expert_profile_in);
                }
            }
            /* #417: Auto-preload & pin 100% of experts across T1+T2 dma40 when full-fit
             * (e.g. V4_fitq_10g -> 100.0% warm from token 0, arm21a all_slots_pinned fast-path!) */
            if (eng->ecache && q4_ecache_can_fit_all(eng->ecache)) {
                int full_loaded = q4_ecache_preload_all_if_fits_ex(eng->ecache,
                                                                   local.fast_resume_async_t2);
                if (local.verbose && full_loaded >= 0) {
                    q4_expert_cache_stats_t fcs;
                    q4_ecache_get_stats(eng->ecache, &fcs);
                    fprintf(stderr,
                            "[q4-npu] 100%%-RAM full-fit preload (%s): loaded=%d pinned=%u/%u "
                            "(T1=%u/%u T2=%u/%u sh_slots=%u)\n",
                            local.fast_resume_async_t2 ? "T1 sync + T2 async" : "sync",
                            full_loaded, fcs.pinned_slots,
                            fcs.num_layers * fcs.experts_per_layer,
                            fcs.used_slots, fcs.total_slots,
                            fcs.t2_used_slots, fcs.t2_total_slots,
                            q4_ecache_shared_slot_count(eng->ecache));
                }
            }
        }
    }

    /* #379 Pillar 1: Resolve MoE top-k & Watch Your Norms Eq. 4 calibration + UFS-offload guard */
    {
        uint32_t model_kt = (eng->has_rm && eng->rm_hdr.n_experts_used)
                          ? eng->rm_hdr.n_experts_used : Q4_TOP_K_EXPERTS;
        if (q4_moe_resolve_routing(local.moe_top_k, local.moe_norm_cal, local.moe_norm_cal_explicit,
                                   model_kt, &eng->moe_top_k, &eng->moe_k_train, &eng->moe_norm_cal) != Q4_OK) {
            fprintf(stderr, "[q4-npu] ERROR: invalid MoE routing config (moe_top_k=%u, moe_norm_cal=%u)\n",
                    (unsigned)local.moe_top_k, (unsigned)local.moe_norm_cal);
            q4_engine_close(eng);
            return NULL;
        }
        eng->hw.moe_top_k    = eng->moe_top_k;
        eng->hw.moe_norm_cal = eng->moe_norm_cal;
        if (local.moe_top_k != 0u && eng->moe_top_k != eng->moe_k_train && !local.moe_norm_cal_explicit) {
            fprintf(stderr,
                    "[q4-npu] info: --moe-top-k %u != %u auto-enabled --moe-norm-cal token-alpha "
                    "(Watch Your Norms Eq. 4; pass --moe-norm-cal off to disable)\n",
                    (unsigned)eng->moe_top_k, (unsigned)eng->moe_k_train);
        }
        if (eng->has_rm && eng->ecache && eng->moe_top_k > (uint8_t)Q4_TOP_K_EXPERTS) {
            q4_expert_cache_stats_t ecs;
            q4_ecache_get_stats(eng->ecache, &ecs);
            uint64_t ram_slots = (uint64_t)ecs.total_slots + (uint64_t)ecs.t2_total_slots;
            uint64_t total_exp = (uint64_t)eng->rm_hdr.expert_count;
            if (!q4_moe_ufs_guard_allows(eng->moe_top_k, ram_slots, total_exp, local.allow_ufs_top_k_expand)) {
                fprintf(stderr,
                        "[q4-npu] ERROR: --moe-top-k %u (>8) refused on UFS-offloaded model "
                        "(RAM slots %llu < %llu total experts): r>8 amplifies cold UFS miss traffic; "
                        "use a 100%%-RAM-resident pack (e.g. FITQ v4) or pass --allow-ufs-top-k-expand\n",
                        (unsigned)eng->moe_top_k, (unsigned long long)ram_slots,
                        (unsigned long long)total_exp);
                q4_engine_close(eng);
                return NULL;
            }
            if (ram_slots < total_exp) {
                fprintf(stderr,
                        "[q4-npu] WARN: --moe-top-k %u (>8) allowed via --allow-ufs-top-k-expand "
                        "on UFS-offloaded model (RAM slots %llu/%llu); expect elevated UFS traffic\n",
                        (unsigned)eng->moe_top_k, (unsigned long long)ram_slots,
                        (unsigned long long)total_exp);
            }
        }
        if (local.verbose && eng->moe_top_k != eng->moe_k_train &&
            (eng->hw.has_mtp || eng->hw.has_dflash2)) {
            fprintf(stderr,
                    "[q4-npu] info: --moe-top-k %u with MTP/DFlash2 (drafters trained at k=%u; "
                    "target verification stays exact, acceptance length AL may shift)\n",
                    (unsigned)eng->moe_top_k, (unsigned)eng->moe_k_train);
        }
    }

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (eng->use_dsp && finalize_hexagon_v81_ring(eng) != 0) {
        if (local.verbose) fprintf(stderr, "[q4-npu] WARN: DSP ring init failed; releasing slabs & falling back to cpu-ref\n");
        stop_dsp_ring_and_session(eng);
        if (eng->ecache) {
            q4_ecache_drain_prefetch(eng->ecache);
            q4_ecache_d05_cancel_all(eng->ecache);
            q4_ecache_d05_bind_mailbox(eng->ecache, NULL, NULL);
            q4_ecache_destroy(eng->ecache);
            eng->ecache = NULL;
        }
        q4_d05_predictor_destroy(eng->d05_pred);
        eng->d05_pred   = NULL;
        eng->d05_mb     = NULL;
        eng->d05_active = false;
        unmap_and_free_dsp_slabs(eng, NULL, NULL);
        q4_purge_allocator_memory();
        snprintf(eng->hw.backend, sizeof(eng->hw.backend), "cpu-ref");
    }
#endif

    /* Wave-13B (v0.8.0): Reusable two-pass arena (already mapped 32-bit DSP VA in Step 2k on
     * Hexagon v81/v79; allocate 4KB-aligned host arena on host-ref / cpu-ref / tight VA fallback).
     * Strictly 0 B when --prefill-mode chunked (default -> V4 & V5-A 100% unchanged!). */
    eng->two_pass_stats.prefill_mode = eng->cfg.prefill_mode;
    {
        uint32_t req_ks = q4_k_super_is_valid(eng->cfg.k_super)
                        ? eng->cfg.k_super : q4_two_pass_resolve_default_k_super(sys.mem_total_mb);
        uint32_t eff_ks = q4_two_pass_resolve_effective_k_super(req_ks, eng->dsp_caps, eng->dsp_ring_active);
        if (eng->two_pass_arena.base_ptr && eng->two_pass_arena.layout.k_super < eff_ks) {
            eff_ks = eng->two_pass_arena.layout.k_super;
        }
        if (eng->cfg.prefill_mode == Q4_PREFILL_TWO_PASS && req_ks != eff_ks) {
            fprintf(stderr,
                    "[q4-npu] info: k_super=%u requested/auto-selected but DSP lacks Q4_DSP_CAP_TWO_PASS_K2048 "
                    "or arena clamped (dsp_caps=0x%08x); auto-clamping effective k_super -> %u\n",
                    req_ks, eng->dsp_caps, eff_ks);
        }
        eng->two_pass_effective_k_super = eff_ks;
        eng->two_pass_stats.k_super     = eff_ks;
    }
    if (eng->cfg.prefill_mode == Q4_PREFILL_TWO_PASS) {
        uint32_t ks = eng->two_pass_stats.k_super;
        uint32_t tk = eng->moe_top_k ? (uint32_t)eng->moe_top_k : Q4_TOP_K_EXPERTS;
        bool alloc_ok = (eng->two_pass_arena.base_ptr != NULL);
        if (!alloc_ok) {
            alloc_ok = (q4_two_pass_arena_init_host(&eng->two_pass_arena, ks, tk) == 0);
            if (alloc_ok) (void)q4_two_pass_arena_init_ctrl_host(&eng->two_pass_arena);
        }
        if (alloc_ok) {
#if defined(Q4_USE_DSP_HOST_REF)
            if (eng->href_active && eng->has_df_mapped &&
                eng->hw.fitq_dense_tensor_count > 0u && !eng->tp_df_taps_ptr) {
                const size_t df_tb = (size_t)ks * 10240u * sizeof(float);
                void *df_p = NULL;
                if (posix_memalign(&df_p, 4096u, df_tb) == 0 && df_p) {
                    memset(df_p, 0, df_tb);
                    eng->tp_df_taps_ptr   = (uint8_t *)df_p;
                    eng->tp_df_taps_va    = (uint64_t)(uintptr_t)df_p;
                    eng->tp_df_taps_bytes = df_tb;
                }
            }
#endif
            eng->two_pass_stats.two_pass_dma_buf_mib =
                (double)eng->two_pass_arena.layout.total_bytes / (1024.0 * 1024.0);
            if (local.verbose) {
                fprintf(stderr,
                        "[q4-npu] two_pass: k_super=%u top_k=%u arena=%.2f MiB df2_taps=%.2f MiB (rpcmem=%s va32=%s)\n",
                        ks, tk, eng->two_pass_stats.two_pass_dma_buf_mib,
                        (double)eng->tp_df_taps_bytes / (1024.0 * 1024.0),
                        eng->two_pass_arena.is_rpcmem ? "yes" : "no",
                        eng->two_pass_arena.va_mapped ? "yes" : "no");
            }
        } else if (local.verbose) {
            fprintf(stderr,
                    "[q4-npu] WARN: failed allocating two-pass arena (k_super=%u); falling back to chunked\n",
                    ks);
        }

        /* Engine v1.2.0 (#916): Opt-in Pass B NPU || Adreno Vulkan CoopMat FP16/SINT8 co-executor.
         * Strictly 0 Vulkan objects / 0 GPU RAM unless --gpu-pass-b / Q4_GPU_PASS_B=1! */
        const uint32_t eff_gdn_init = q4_two_pass_resolve_layer_gpu_frac(
            false, eng->cfg.gpu_pass_b_frac, eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa);
        const uint32_t eff_qsa_init = q4_two_pass_resolve_layer_gpu_frac(
            true, eng->cfg.gpu_pass_b_frac, eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa);
        const uint32_t eff_max_init = (eff_gdn_init > eff_qsa_init) ? eff_gdn_init : eff_qsa_init;
        if (alloc_ok && eng->cfg.gpu_pass_b && eff_max_init > 0u) {
            const bool cap_ok = eng->dsp_ring_active &&
                                ((eng->dsp_caps & Q4_DSP_CAP_TWO_PASS_GPU_FUSE) != 0u);
            if (cap_ok && eng->tp_ygpu_va_mapped &&
                eng->two_pass_arena.dmabuf_fd >= 0 &&
                eng->cfg.tier2_mode == Q4_T2_DMA40 &&
                eng->n_t2_chunks > 0u) {
                uint32_t inter = eng->rm_hdr.expert_inter_size
                               ? eng->rm_hdr.expert_inter_size : Q4_EXPERT_INTER;
                q4_tier2_gpu_t *gvk = q4_tier2_gpu_create(inter, local.verbose);
                if (gvk && q4_tier2_gpu_supports_coop_pass_b(gvk) &&
                    q4_tier2_gpu_register_chunks(gvk, eng->t2_chunks, eng->n_t2_chunks, local.verbose) > 0u &&
                    q4_tier2_gpu_bind_pass_b_buffers(
                        gvk,
                        eng->two_pass_arena.dmabuf_fd,
                        eng->two_pass_arena.layout.total_bytes,
                        eng->two_pass_arena.layout.x_moe_off,
                        eng->tp_ygpu_fd,
                        eng->tp_ygpu_byte_off,
                        eng->tp_ygpu_bytes,
                        local.verbose) == 0) {
                    eng->tp_gpu_vk           = gvk;
                    eng->tp_gpu_pass_b_ready = true;
                    /* #939 / #578: Avoid kgsl-3d0 dma_resv lock + 512 MiB cache flush on every
                     * Tier-2 miss when Adreno Vulkan has imported the I/O-coherent DMA-BUF slabs! */
                    if (eng->ecache && q4_tier2_gpu_is_iocoherent(gvk)) {
                        q4_ecache_set_gpu_iocoherent(eng->ecache, true);
                    }
                    if (local.verbose) {
                        fprintf(stderr,
                                "[q4-npu] pass_b_gpu: ENABLED (CoopMat frac=%u%% [gdn=%u%% qsa=%u%%] y_gpu=%.2f MiB [%s] va=0x%08llx io_coh=%s)\n",
                                eng->cfg.gpu_pass_b_frac,
                                eff_gdn_init,
                                eff_qsa_init,
                                (double)eng->tp_ygpu_bytes / (1024.0 * 1024.0),
                                eng->tp_ygpu_aliases_dense_io ? "alias-dense_io" : "dedicated",
                                (unsigned long long)eng->tp_ygpu_va,
                                q4_tier2_gpu_is_iocoherent(gvk) ? "yes" : "no");
                    }
                } else {
                    if (gvk) q4_tier2_gpu_destroy(gvk);
                    if (local.verbose) {
                        fprintf(stderr,
                                "[q4-npu] pass_b_gpu: Vulkan CoopMat FP16 or DMA-BUF bind unavailable; running Solo-NPU\n");
                    }
                }
            } else if (local.verbose) {
                fprintf(stderr,
                        "[q4-npu] pass_b_gpu: inactive (cap_gpu_fuse=%d yg_va=%d t2_mode=%s t2_chunks=%u); running Solo-NPU\n",
                        (int)cap_ok, (int)eng->tp_ygpu_va_mapped,
                        q4_tier2_mode_to_str(eng->cfg.tier2_mode), eng->n_t2_chunks);
            }
        }
    }

    eng->last_ngram[0] = eng->last_ngram[1] = eng->last_ngram[2] = -1;
    build_engine_model_fp_sha256(eng, eng->model_fp_sha256);
    eng->model_fp_valid = true;

    init_engine_prefix_cache(eng, &local);

    eng->cur_state_hash  = 0x517cc1b727220a95ULL;
    eng->ckpt_state_hash = eng->cur_state_hash;

    if (local.diag_noplewait) {
        fprintf(stderr, "[q4-npu] WARN: --diag-noplewait active (Engram UFS wait bypassed; diagnostic A/B only)\n");
    }
    if (local.verbose) q4_engine_print_model_info(eng, stderr);
    return eng;
}

static void print_scale_audit(FILE *f, const char *label, const q4_scale_audit_t *sa) {
    if (!sa || (sa->flags & 1u) == 0) {
        fprintf(f, "  %-14s: unaudited (legacy/GGML pack)\n", label);
        return;
    }
    fprintf(f, "  %-14s: nan=%u inf=%u ovf=%u subnorm=%u zero=%u range=[%.3e, %.3e] non_ftz=%s\n",
            label, sa->nan_count, sa->inf_count, sa->overflow_count,
            sa->subnormal_count, sa->zero_count,
            sa->min_abs_nonzero, sa->max_abs_scale,
            (sa->flags & 2u) ? "yes" : "no");
}

void q4_engine_print_model_info(const q4_engine_t *eng, void *file_stream) {
    if (!eng) return;
    FILE *f = file_stream ? (FILE *)file_stream : stdout;
    const q4_hw_info_t *hw = &eng->hw;
    fprintf(f, "[q4-npu] backend=%s profile=%s layout=%s vocab=%u kv=%s vtcm=%.1f MiB dsp_va_cap=%u MiB\n",
            hw->backend,
            hw->quant_profile[0] ? hw->quant_profile : "none",
            q4_layout_name(hw->default_layout_mode),
            hw->vocab_size, q4_kv_fmt_to_str(hw->kv_format),
            (double)hw->vtcm_bytes / (1024.0 * 1024.0), hw->dsp_va_limit_mb);
    fprintf(f, "  tiers         : dense=%.1f MiB lm_head=%.1f MiB kv=%.1f MiB staging=%.1f MiB "
               "T1_exp=%.1f MiB T2_exp=%.1f MiB dma_buf=%.1f MiB (T1=%.1f T2=%.1f) engram=%s\n",
            (double)hw->dense_bytes / 1048576.0,
            (double)hw->lm_head_bytes / 1048576.0,
            (double)hw->kv_bytes / 1048576.0,
            (double)hw->staging_bytes / 1048576.0,
            (double)hw->t1_ecache_bytes / 1048576.0,
            (double)hw->t2_ecache_bytes / 1048576.0,
            (double)hw->dma_buf_total_bytes / 1048576.0,
            (double)hw->dma_buf_t1_bytes / 1048576.0,
            (double)hw->dma_buf_t2_bytes / 1048576.0,
            hw->has_engram ? "0-RAM O_DIRECT" : "none");
    fprintf(f, "  features      : mtp=%s dflash2=%s shortlist_1bit=%s shortlist_k=%u rnorm=%s kv_v_center=%s tier2=%s dma40_wb=%s dmabuf_sync=%s p12_dense=%u fitq_dense=%u gdn_hmx_pp=%s loop=%s\n",
            hw->has_mtp ? "yes" : "no",
            hw->has_dflash2 ? "yes" : "no",
            hw->has_1bit_lm_head ? "yes" : "no",
            eng->cfg.shortlist_k,
            hw->has_lm_head_rnorm ? "yes" : "no",
            hw->has_kv_v_center ? "yes" : "no",
            q4_tier2_mode_to_str(eng->cfg.tier2_mode),
            eng->cfg.dma40_wb ? "on" : "off",
            eng->cfg.no_dmabuf_sync ? "off" : "on",
            hw->p12_tensor_count,
            hw->fitq_dense_tensor_count,
            eng->cfg.gdn_hmx_pp ? "on" : "off",
            hw->has_loop ? q4_loop_mode_to_str(eng->active_loop_mode) : "none");
    if (eng->cfg.engram_cache_mb || eng->cfg.prefetch_experts || eng->cfg.idle_power_ms || eng->prefix_cache || eng->has_dense_overlay) {
        fprintf(f, "  stage3b       : engram_cache_mb=%u prefetch_experts=%u idle_power_ms=%u prefix_cache=%s dense_overlay=%s(%u)\n",
                eng->cfg.engram_cache_mb, eng->cfg.prefetch_experts, eng->cfg.idle_power_ms,
                eng->prefix_cache ? "on" : "off",
                eng->has_dense_overlay ? "on" : "off",
                eng->dense_overlay_count);
    }
    fprintf(f, "  moe_routing   : moe_top_k=%u moe_norm_cal=%s (k_train=%u, allow_ufs_expand=%s)\n",
            (unsigned)eng->moe_top_k,
            (eng->moe_norm_cal == Q4_MOE_CAL_TOKEN_ALPHA) ? "token-alpha" : "off",
            (unsigned)eng->moe_k_train,
            eng->cfg.allow_ufs_top_k_expand ? "yes" : "no");
    if (eng->cfg.prefill_mode == Q4_PREFILL_TWO_PASS) {
        fprintf(f, "  two_pass      : mode=two-pass k_super=%u dma_buf=%.2f MiB df2_taps=%.2f MiB (rpcmem=%s va32=%s)\n",
                eng->two_pass_stats.k_super,
                eng->two_pass_stats.two_pass_dma_buf_mib,
                (double)eng->tp_df_taps_bytes / (1024.0 * 1024.0),
                eng->two_pass_arena.is_rpcmem ? "yes" : "no",
                eng->two_pass_arena.va_mapped ? "yes" : "no");
    }
    if (eng->has_rm) {
        print_scale_audit(f, "rm_scale_audit", &hw->rm_scale_audit);
        if (eng->rm_experts && eng->rm_hdr.expert_count > 0) {
            uint32_t g_cnt[80] = {0}, d_cnt[80] = {0};
            uint32_t min_b = UINT32_MAX, max_b = 0, tile32 = 0, trellis32 = 0, fitq32 = 0, fwht = 0;
            uint64_t sum_b = 0;
            for (uint64_t i = 0; i < eng->rm_hdr.expert_count; i++) {
                const q4_expert_desc_t *ed = &eng->rm_experts[i];
                if (ed->gate_qtype < 80) g_cnt[ed->gate_qtype]++;
                if (ed->down_qtype < 80) d_cnt[ed->down_qtype]++;
                if (ed->total_bytes < min_b) min_b = ed->total_bytes;
                if (ed->total_bytes > max_b) max_b = ed->total_bytes;
                sum_b += ed->total_bytes;
                if (ed->layout_mode == Q4_LAYOUT_HVX_TILE32)    tile32++;
                if (ed->layout_mode == Q4_LAYOUT_HVX_TRELLIS32) trellis32++;
                if (ed->layout_mode == Q4_LAYOUT_HVX_FITQ32)    fitq32++;
                if (ed->fwht_block_size > 0) fwht++;
            }
            fprintf(f, "  experts (%llu): min=%u KiB avg=%.1f KiB max=%u KiB tile32=%u trellis32=%u fitq32=%u fwht=%u\n",
                    (unsigned long long)eng->rm_hdr.expert_count,
                    min_b / 1024u,
                    ((double)sum_b / (double)eng->rm_hdr.expert_count) / 1024.0,
                    max_b / 1024u, tile32, trellis32, fitq32, fwht);
            fprintf(f, "  gate_qtypes   :");
            for (uint16_t q = 0; q < 80; q++) if (g_cnt[q]) fprintf(f, " %s=%u", q4_qtype_name(q), g_cnt[q]);
            fprintf(f, "\n  down_qtypes   :");
            for (uint16_t q = 0; q < 80; q++) if (d_cnt[q]) fprintf(f, " %s=%u", q4_qtype_name(q), d_cnt[q]);
            fputc('\n', f);
        }
    }
    if (eng->has_df) {
        fprintf(f, "  dflash2       : layers=%u tap_style=%u mask=%u taps=[%u,%u,%u,%u,%u] cb_qt=%s\n",
                eng->df_hdr.n_layers, eng->df_hdr.tap_style, eng->df_hdr.mask_token_id,
                eng->df_hdr.target_layer_ids[0], eng->df_hdr.target_layer_ids[1],
                eng->df_hdr.target_layer_ids[2], eng->df_hdr.target_layer_ids[3],
                eng->df_hdr.target_layer_ids[4], q4_qtype_name((uint16_t)eng->df_hdr.codebook_qtype));
        print_scale_audit(f, "df_scale_audit", &hw->df_scale_audit);
    }
}

void q4_engine_set_step_flags(q4_engine_t *eng, bool ref_c_kernels, bool nop_perturb) {
    if (!eng) return;
    eng->cfg.dsp_ref_c_kernels = ref_c_kernels;
    eng->cfg.nop_perturb       = nop_perturb;
}

bool q4_parse_gdn_hmx_pp_env(const char *env_val) {
    if (!env_val || !env_val[0]) return false;
    return (strcmp(env_val, "1") == 0 ||
            strcasecmp(env_val, "true") == 0 ||
            strcasecmp(env_val, "on") == 0 ||
            strcasecmp(env_val, "yes") == 0);
}

bool q4_engine_gdn_hmx_pp_enabled(const q4_engine_t *eng) {
    return eng && eng->cfg.gdn_hmx_pp;
}

uint32_t q4_engine_resolve_session_flags(const q4_engine_t *eng) {
    return (eng && eng->cfg.gdn_hmx_pp) ? Q4_STEP_FLAG_GDN_HMX_PP : 0u;
}

uint32_t q4_engine_resolve_step_flags(const q4_engine_t *eng, uint32_t base_flags) {
    uint32_t f = base_flags;
    if (!eng) return f;
    if (eng->cfg.dsp_ref_c_kernels) f |= Q4_STEP_FLAG_REF_C_KERNELS;
    if (eng->cfg.nop_perturb)       f |= Q4_STEP_FLAG_NOP_PERTURB;
    if (eng->cfg.gdn_hmx_pp)        f |= Q4_STEP_FLAG_GDN_HMX_PP;
    return f;
}

void q4_engine_set_layer_slice(q4_engine_t *eng, uint32_t layer_slice) {
    if (!eng) return;
    eng->cfg.layer_slice = layer_slice;
}

void q4_engine_set_thermal_status(q4_engine_t *eng, int android_thermal_status) {
    if (!eng) return;
    if (android_thermal_status < 0) android_thermal_status = 0;
    int prev = atomic_load_explicit(&eng->thermal_status, memory_order_acquire);
    uint64_t now = q4_now_ns();
    uint64_t prev_ns = atomic_load_explicit(&eng->last_thermal_ns, memory_order_relaxed);
    /* Rate-limit non-urgent unchanged/sub-threshold updates; apply immediately when
     * crossing >= 2 (MODERATE) or recovering back to < 2. */
    if (android_thermal_status == prev) return;
    bool crossing = ((prev >= 2) != (android_thermal_status >= 2)) || (android_thermal_status >= 2);
    if (!crossing && prev_ns != 0ULL && (now - prev_ns) < 500000000ULL) {
        return;
    }
    /* Shed Oryon CPU worker threads ONLY at >= 2 (MODERATE), NEVER on 1 (LIGHT)! */
    uint32_t cap = 6u;
    if (android_thermal_status >= 4)      cap = 1u; /* CRITICAL / EMERGENCY / SHUTDOWN */
    else if (android_thermal_status == 3) cap = 2u; /* SEVERE */
    else if (android_thermal_status == 2) cap = 4u; /* MODERATE */
    atomic_store_explicit(&eng->thermal_status, android_thermal_status, memory_order_release);
    atomic_store_explicit(&eng->thermal_cpu_cap, cap, memory_order_release);
    atomic_store_explicit(&eng->last_thermal_ns, now, memory_order_relaxed);
    if (eng->ecache) {
        q4_ecache_set_tier2_max_threads(eng->ecache, cap);
    }
}

int q4_engine_get_thermal_status(const q4_engine_t *eng) {
    if (!eng) return 0;
    return atomic_load_explicit(&eng->thermal_status, memory_order_acquire);
}

uint32_t q4_engine_get_thermal_cpu_cap(const q4_engine_t *eng) {
    if (!eng) return 6u;
    return atomic_load_explicit(&eng->thermal_cpu_cap, memory_order_acquire);
}

uint32_t q4_engine_resolve_dsp_max_batch_k(q4_prefill_mode_t prefill_mode, uint32_t prefill_chunk) {
    if (prefill_chunk > 64u) return Q4_LIVE_MAX_BATCH_K;
    if (prefill_chunk > Q4_DEFAULT_PREFILL_CHUNK) return 64u;
    if (prefill_mode == Q4_PREFILL_TWO_PASS && prefill_chunk == 0u) return 64u;
    return Q4_DEFAULT_PREFILL_CHUNK;
}

uint32_t q4_engine_resolve_two_pass_sub_cap(uint32_t prefill_chunk, uint32_t dsp_max_batch_k) {
    uint32_t sub_cap = (prefill_chunk == 0u) ? 64u : prefill_chunk;
    if (sub_cap > Q4_TWO_PASS_SUB_CHUNK_MAX) sub_cap = Q4_TWO_PASS_SUB_CHUNK_MAX;
    if (dsp_max_batch_k > 0u && sub_cap > dsp_max_batch_k) sub_cap = dsp_max_batch_k;
    return sub_cap;
}

uint32_t q4_engine_dsp_max_batch_k(const q4_engine_t *eng) {
    if (!eng) return Q4_DEFAULT_PREFILL_CHUNK;
    return eng->dsp_max_batch_k ? eng->dsp_max_batch_k
                                : q4_engine_resolve_dsp_max_batch_k(eng->cfg.prefill_mode, eng->cfg.prefill_chunk);
}

uint32_t q4_engine_prefill_chunk(const q4_engine_t *eng) {
    if (!eng) return Q4_DEFAULT_PREFILL_CHUNK;
    if (eng->cfg.prefill_chunk == 0u) {
        return (eng->cfg.prefill_mode == Q4_PREFILL_TWO_PASS) ? 64u : Q4_DEFAULT_PREFILL_CHUNK;
    }
    return (eng->cfg.prefill_chunk > Q4_LIVE_MAX_BATCH_K) ? Q4_LIVE_MAX_BATCH_K : eng->cfg.prefill_chunk;
}

static void accum_dsp_prof(q4_engine_t *eng, const q4_prof_t *p) {
    if (!eng || !p) return;
    q4_prof_t *c = &eng->cum_prof;
    c->total_pcycles           += p->total_pcycles;
    c->hc_pcycles              += p->hc_pcycles;
    c->gdn_proj_pcycles        += p->gdn_proj_pcycles;
    c->gdn_conv_pcycles        += p->gdn_conv_pcycles;
    c->gdn_rec_pcycles         += p->gdn_rec_pcycles;
    c->gdn_norm_gate_pcycles   += p->gdn_norm_gate_pcycles;
    c->qsa_proj_pcycles        += p->qsa_proj_pcycles;
    c->qsa_idx_pcycles         += p->qsa_idx_pcycles;
    c->qsa_attn_pcycles        += p->qsa_attn_pcycles;
    c->ple_pcycles             += p->ple_pcycles;
    c->moe_router_pcycles      += p->moe_router_pcycles;
    c->moe_shared_pcycles      += p->moe_shared_pcycles;
    c->moe_routed_hit_pcycles  += p->moe_routed_hit_pcycles;
    c->moe_miss_wait_pcycles   += p->moe_miss_wait_pcycles;
    c->moe_routed_miss_pcycles += p->moe_routed_miss_pcycles;
    c->lm_head_pcycles         += p->lm_head_pcycles;
    c->mtp_pcycles             += p->mtp_pcycles;
    c->dflash2_pcycles         += p->dflash2_pcycles;
    c->dma_wait_pcycles        += p->dma_wait_pcycles;
    c->fwht_pcycles            += p->fwht_pcycles;
    c->hmx_pcycles             += p->hmx_pcycles;
    c->ddr_bytes_read          += p->ddr_bytes_read;
    c->ufs_bytes_read          += p->ufs_bytes_read;
    c->exp_hits                += p->exp_hits;
    c->exp_misses              += p->exp_misses;
    c->exp_sme_offloaded       += p->exp_sme_offloaded;
    c->exp_unique_total        += p->exp_unique_total;
    if (p->exp_unique_total > 0u) {
        uint32_t nl = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
        eng->last_step_unique_exp_per_layer = (double)p->exp_unique_total / (double)nl;
    }
    c->scalar_fallbacks        += p->scalar_fallbacks;
    c->tile32_scalar_fallbacks += p->tile32_scalar_fallbacks;
    {
        uint32_t lp = 0u, ep1 = 0u, ep2 = 0u;
        q4_host_prof_get_loop(p, &lp, &ep1, &ep2);
        if (lp > 0u || ep1 > 0u || ep2 > 0u) {
            eng->turn_loop_passes += (uint64_t)lp;
            eng->turn_loop_p1     += (uint64_t)ep1;
            eng->turn_loop_p2     += (uint64_t)ep2;
        }
    }
    eng->cum_prof_steps++;
}

bool q4_engine_has_loop(const q4_engine_t *eng) {
    return eng && eng->has_loop;
}

q4_loop_mode_t q4_engine_get_loop_mode(const q4_engine_t *eng) {
    return (eng && eng->has_loop) ? eng->active_loop_mode : Q4_LOOP_OFF;
}

int q4_engine_set_loop_mode(q4_engine_t *eng, q4_loop_mode_t mode) {
    if (!eng) return -1;
    if (mode != Q4_LOOP_OFF && !eng->has_loop) return -1;
    if (mode < Q4_LOOP_OFF || mode > Q4_LOOP_T3) return -1;
    eng->active_loop_mode = mode;
    return 0;
}

void q4_engine_reset_loop_turn_stats(q4_engine_t *eng) {
    if (!eng) return;
    eng->turn_loop_passes = 0ULL;
    eng->turn_loop_p1     = 0ULL;
    eng->turn_loop_p2     = 0ULL;
    eng->turn_loop_tokens = 0ULL;
}

void q4_engine_get_loop_turn_stats(const q4_engine_t *eng,
                                   uint64_t *out_passes,
                                   uint64_t *out_p1,
                                   uint64_t *out_p2,
                                   uint64_t *out_tokens) {
    if (out_passes) *out_passes = eng ? eng->turn_loop_passes : 0ULL;
    if (out_p1)     *out_p1     = eng ? eng->turn_loop_p1     : 0ULL;
    if (out_p2)     *out_p2     = eng ? eng->turn_loop_p2     : 0ULL;
    if (out_tokens) *out_tokens = eng ? eng->turn_loop_tokens : 0ULL;
}

int q4_engine_bench_kernel(q4_engine_t *eng,
                           uint32_t kernel_id, uint32_t m, uint32_t n, uint32_t k,
                           uint32_t iters, bool use_ref,
                           uint64_t *out_usec, uint64_t *out_pcycles, float *out_csum) {
    if (!eng) return -1;
    if (out_usec) *out_usec = 0;
    if (out_pcycles) *out_pcycles = 0;
    if (out_csum) *out_csum = 0.0f;
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (eng->dsp_ring_active && eng->ring) {
        /* Prefer persistent ring Q4_OP_BENCH_KERNEL while ring loop owns HVX/HMX locks! */
        q4_cmd_t cmd;
        q4_cpl_t cpl;
        memset(&cmd, 0, sizeof(cmd));
        memset(&cpl, 0, sizeof(cpl));
        cmd.opcode      = Q4_OP_BENCH_KERNEL;
        cmd.debug_point = kernel_id;
        cmd.flags       = use_ref ? Q4_STEP_FLAG_REF_C_KERNELS : 0u;
        cmd.arg[1]      = (uint64_t)m;
        cmd.arg[2]      = (uint64_t)n;
        cmd.arg[3]      = (uint64_t)k;
        cmd.arg[4]      = (uint64_t)iters;
        int rc = eng_ring_submit(eng, &cmd, &cpl, 60000u);
        if (out_pcycles) *out_pcycles = cpl.out_val[0];
        if (out_usec)    *out_usec    = cpl.out_val[1];
        if (out_csum) {
            uint32_t cs_u = (uint32_t)cpl.out_val[2];
            float cs = 0.0f;
            memcpy(&cs, &cs_u, sizeof(cs));
            *out_csum = cs;
        }
        return (rc == Q4_OK && cpl.status == Q4_OK) ? 0 : -1;
    }
    if (eng->dsp_open) {
        uint64 us = 0, pc = 0; float cs = 0.0f;
        int rc = q4_dsp_bench_kernel(eng->dsp_h, kernel_id, m, n, k, iters, use_ref ? 1u : 0u,
                                     &us, &pc, &cs);
        if (out_usec) *out_usec = us;
        if (out_pcycles) *out_pcycles = pc;
        if (out_csum) *out_csum = cs;
        return rc;
    }
#endif
    (void)kernel_id; (void)m; (void)n; (void)k; (void)iters; (void)use_ref;
    return -1;
}

uint64_t q4_engine_get_owner_epoch(const q4_engine_t *eng) {
    return eng ? eng->owner_epoch : 0ULL;
}

void q4_engine_close_with_proof(q4_engine_t *eng, q4_release_proof_t *out_proof) {
    if (out_proof) memset(out_proof, 0, sizeof(*out_proof));
    if (!eng) return;
    q4_release_proof_t proof;
    memset(&proof, 0, sizeof(proof));
    proof.owner_epoch = eng->owner_epoch;

    /* #1114: Capture pre-close MemAvailable & expected DMA-BUF footprint BEFORE freeing slabs
     * so we can verify Linux qcom_system_heap deferred_free reclaim settled cleanly! */
    q4_sys_info_t si_pre_close;
    q4_read_sys_info(&si_pre_close);
    const uint64_t expected_dmabuf_bytes = eng->hw.dma_buf_total_bytes +
        (eng->idx_ext40_is_rpcmem ? (uint64_t)eng->idx_ext40_bytes : 0ULL);
    const double expected_dmabuf_mb = (double)expected_dmabuf_bytes / 1048576.0;
    const bool close_verbose = eng->cfg.verbose;

    if (close_verbose) {
        /* #151/#154: log true unified memory (VmRSS + off-RSS DMA-BUF T1+T2 + MemAvailable)
         * BEFORE freeing slabs/rpcmem so live footprint is captured accurately! */
        double db_tot = (double)eng->hw.dma_buf_total_bytes / 1048576.0;
        double db_t1  = (double)eng->hw.dma_buf_t1_bytes / 1048576.0;
        double db_t2  = (double)eng->hw.dma_buf_t2_bytes / 1048576.0;
        fprintf(stderr,
                "[q4-npu] mem_close: VmRSS=%.1f MB dma_buf=%.1f MB (T1=%.1f T2=%.1f) "
                "unified=%.1f MB MemAvail=%.1f MB\n",
                si_pre_close.vm_rss_mb, db_tot, db_t1, db_t2,
                si_pre_close.vm_rss_mb + db_tot, si_pre_close.mem_avail_mb);
        if (eng->ple_wait_calls > 0 || eng->ple_ovl_hits > 0 || eng->cfg.diag_noplewait) {
            fprintf(stderr,
                    "[q4-npu] ple_wait: calls=%llu wait=%.2f ms eng_ovl_saved_ms=%.2f "
                    "(ovl_hits=%llu k1_ovl=%llu k1_ema_us=%.1f ver_ovl=%llu ver_ema_us=%.1f diag_noplewait=%s)\n",
                    (unsigned long long)eng->ple_wait_calls,
                    (double)eng->ple_wait_ns * 1e-6,
                    (double)eng->ple_ovl_saved_ns * 1e-6,
                    (unsigned long long)eng->ple_ovl_hits,
                    (unsigned long long)eng->ple_k1_ovl_triggers,
                    eng->ple_k1_ema_us,
                    (unsigned long long)eng->ple_verify_ovl_triggers,
                    eng->ple_verify_ema_us,
                    eng->cfg.diag_noplewait ? "on" : "off");
        }
        if (eng->engram) {
            q4_engram_stats_t egs;
            q4_engram_get_stats(eng->engram, &egs);
            uint64_t ple_tot = egs.cache_hits + egs.cache_misses;
            double ple_pct = ple_tot ? (100.0 * (double)egs.cache_hits / (double)ple_tot) : 0.0;
            fprintf(stderr,
                    "[q4-npu] ple_cache: ple_cache_hit_pct=%.1f%% (hits=%llu misses=%llu ram=%.1f MB o_direct=%s)\n",
                    ple_pct,
                    (unsigned long long)egs.cache_hits,
                    (unsigned long long)egs.cache_misses,
                    egs.cache_ram_mb,
                    egs.o_direct_active ? "on" : "off");
        }
        if (eng->ecache && (eng->d05_active || eng->cfg.prefetch_d05 != Q4_D05_OFF)) {
            q4_d05_stats_t ds;
            q4_ecache_d05_get_stats(eng->ecache, &ds);
            uint64_t tp_tot = ds.hits_ready + ds.hits_inflight + ds.reclaimed;
            uint64_t fp_tot = ds.cancelled + ds.expired;
            double prec = (tp_tot + fp_tot > 0ULL)
                        ? (100.0 * (double)tp_tot / (double)(tp_tot + fp_tot)) : 0.0;
            fprintf(stderr,
                    "[q4-npu] d05_pf: triggers=%llu auto_skips=%llu short_circuits=%llu "
                    "enqueued=%llu hits_ready=%llu hits_inflight=%llu reclaimed=%llu "
                    "cancelled=%llu expired=%llu prec=%.1f%%\n",
                    (unsigned long long)ds.triggers,
                    (unsigned long long)ds.auto_skips,
                    (unsigned long long)ds.short_circuits,
                    (unsigned long long)ds.enqueued,
                    (unsigned long long)ds.hits_ready,
                    (unsigned long long)ds.hits_inflight,
                    (unsigned long long)ds.reclaimed,
                    (unsigned long long)ds.cancelled,
                    (unsigned long long)ds.expired,
                    prec);
        }
    }
    if (eng->ecache && eng->cfg.expert_profile_out && eng->cfg.expert_profile_out[0]) {
        (void)q4_ecache_save_profile(eng->ecache, eng->cfg.expert_profile_out);
    }
    /* #1047/#1114 Phase A §A.2 Step 3: Strict teardown order:
     *   1. Save expert profile + print live ecache/GPU/DSP telemetry.
     *   2. Drain prefetchers, cancel D0.5, destroy tp_gpu_vk.
     *   3. Stop DSP ring worker & shutdown DSP session (DSP now 100% idle).
     *   4. Destroy ecache (releases ALL Adreno Vulkan/OpenCL imported dma_buf FDs!).
     *   5. Unmap ALL DSP VAs + fastrpc_munmap ALL slabs + q4_dsp_close() + rpcmem_free()!
     *   6. Purge Bionic allocator + wait for Linux qcom_system_heap deferred_free reclaim! */
    if (eng->ecache) {
        q4_expert_cache_stats_t ecs;
        q4_ecache_get_stats(eng->ecache, &ecs);
        if (close_verbose) {
            if (ecs.t2_offload_experts > 0 || ecs.t2_dma40_hits > 0 || ecs.dali_skip_promotions > 0) {
                double bw_gbs = (ecs.t2_offload_ns > 0)
                    ? ((double)ecs.t2_offload_bytes / (double)ecs.t2_offload_ns)
                    : 0.0;
                fprintf(stderr,
                        "[q4-npu] tier2_neon: experts=%llu bytes=%.1f MiB time=%.2f ms (%.1f GB/s) "
                        "fast_tile32=%llu fast_legacy=%llu scalar_fallback=%llu "
                        "dma40_hits=%llu dali_skips=%llu\n",
                        (unsigned long long)ecs.t2_offload_experts,
                        (double)ecs.t2_offload_bytes / 1048576.0,
                        (double)ecs.t2_offload_ns * 1e-6, bw_gbs,
                        (unsigned long long)ecs.t2_fast_tile32_calls,
                        (unsigned long long)ecs.t2_fast_legacy_calls,
                        (unsigned long long)ecs.t2_scalar_fallback_calls,
                        (unsigned long long)ecs.t2_dma40_hits,
                        (unsigned long long)ecs.dali_skip_promotions);
            }
            if (ecs.t2_direct_stages > 0 || ecs.exact_prefetches > 0 || ecs.dmabuf_sync_calls > 0) {
                fprintf(stderr,
                        "[q4-npu] ecache_opt: t2_direct=%llu exact_pf=%llu demotions=%llu "
                        "dmabuf_syncs=%llu tp_io_syncs=%llu\n",
                        (unsigned long long)ecs.t2_direct_stages,
                        (unsigned long long)ecs.exact_prefetches,
                        (unsigned long long)ecs.t2_demotions,
                        (unsigned long long)ecs.dmabuf_sync_calls,
                        (unsigned long long)eng->two_pass_stats.two_pass_io_scratch_sync_calls);
            }
        }
        if (ecs.t2_gpu_calls > 0 ||
            (close_verbose && (ecs.t2_gpu_active || ecs.t2_gpu_fallbacks > 0))) {
            double gbw = (ecs.t2_gpu_ns > 0)
                ? ((double)ecs.t2_gpu_bytes / (double)ecs.t2_gpu_ns)
                : 0.0;
            double avg_xs = (ecs.t2_gpu_calls > 0)
                ? ((double)ecs.t2_gpu_xslots_total / (double)ecs.t2_gpu_calls)
                : 0.0;
            double gu_t2_pct = (ecs.t2_gpu_gu_tasks_total > 0)
                ? (100.0 * (double)ecs.t2_gpu_gu_t2_tasks / (double)ecs.t2_gpu_gu_tasks_total)
                : 0.0;
            uint64_t exp_tot = ecs.t2_gpu_exp_cache_hits + ecs.t2_gpu_exp_cache_misses;
            double exp_hit_pct = (exp_tot > 0)
                ? (100.0 * (double)ecs.t2_gpu_exp_cache_hits / (double)exp_tot)
                : 0.0;
            char hpm_str[24];
            if (ecs.t2_gpu_hpm_active) {
                snprintf(hpm_str, sizeof(hpm_str), "%.2fMiB", (double)ecs.t2_gpu_hpm_bytes / 1048576.0);
            } else {
                snprintf(hpm_str, sizeof(hpm_str), "off");
            }
            fprintf(stderr,
                    "[q4-npu] tier2_gpu: backend=%s hpm=%s calls=%llu experts=%llu MiB=%.1f time_ms=%.2f "
                    "eff_gbps=%.1f zero_copy=%s slab=%s strip=%u perf=%s prio=%s "
                    "fitq_dp4a=%s fitq_sg=%s gu_t2_pct=%.1f%% exp_hit=%.1f%% "
                    "prep_ms=%.1f gpu_ms=%.1f rb_ms=%.1f avg_xs=%.1f "
                    "fallback=%llu rec_replays=%llu\n",
                    ecs.t2_gpu_backend[0] ? ecs.t2_gpu_backend : "opencl-3.0",
                    hpm_str,
                    (unsigned long long)ecs.t2_gpu_calls,
                    (unsigned long long)ecs.t2_gpu_experts,
                    (double)ecs.t2_gpu_bytes / 1048576.0,
                    (double)ecs.t2_gpu_ns * 1e-6, gbw,
                    ecs.t2_gpu_zero_copy ? "yes" : "no",
                    ecs.t2_gpu_slab_policy[0] ? ecs.t2_gpu_slab_policy : "none",
                    ecs.t2_gpu_max_strip ? ecs.t2_gpu_max_strip : 4u,
                    ecs.t2_gpu_perf_hint ? "high" : "def",
                    ecs.t2_gpu_prio_hint ? "high" : "def",
                    ecs.t2_gpu_fitq_dp4a ? "yes" : "no",
                    ecs.t2_gpu_fitq_sg   ? "yes" : "no",
                    gu_t2_pct, exp_hit_pct,
                    (double)ecs.t2_gpu_prep_ns * 1e-6,
                    (double)ecs.t2_gpu_exec_ns * 1e-6,
                    (double)ecs.t2_gpu_rb_ns   * 1e-6,
                    avg_xs,
                    (unsigned long long)ecs.t2_gpu_fallbacks,
                    (unsigned long long)ecs.t2_gpu_rec_replays);
            if (ecs.t2_gpu_prof_enabled && ecs.t2_gpu_calls > 0) {
                uint64_t psum = 0ULL;
                for (uint32_t pk = 0u; pk < Q4_GPU_PROF_STAGES; pk++) {
                    psum += ecs.t2_gpu_prof_ns[pk];
                }
                fprintf(stderr,
                        "[q4-npu] tier2_gpu_prof (ms): wx=%.1f wm=%.1f s0_qx=%.1f "
                        "s1_gu1=%.1f s1_gu2=%.1f s1_gu3=%.1f s1_gu4=%.1f s1_gug=%.1f "
                        "s2_swg=%.1f s3_dn1=%.1f s3_dn2=%.1f s3_dn3=%.1f s3_dn4=%.1f "
                        "s3_dng=%.1f s3_epi=%.1f s4_red=%.1f rb=%.1f "
                        "sum=%.1f gap=%.1f submit_wait=%.1f\n",
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_WX]     * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_WM]     * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S0_QX]  * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S1_GU1] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S1_GU2] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S1_GU3] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S1_GU4] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S1_GUG] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S2_SWG] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S3_DN1] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S3_DN2] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S3_DN3] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S3_DN4] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S3_DNG] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S3_EPI] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_S4_RED] * 1e-6,
                        (double)ecs.t2_gpu_prof_ns[Q4_GPU_PROF_RB]     * 1e-6,
                        (double)psum                                    * 1e-6,
                        (double)ecs.t2_gpu_prof_gap_ns                  * 1e-6,
                        (double)ecs.t2_gpu_prof_submit_ns               * 1e-6);
            }
        }
        q4_ecache_drain_prefetch(eng->ecache);
        q4_ecache_d05_cancel_all(eng->ecache);
        q4_ecache_d05_bind_mailbox(eng->ecache, NULL, NULL);
    }
    if (eng->tp_gpu_vk) {
        if (eng->ecache) q4_ecache_set_gpu_iocoherent(eng->ecache, false);
        q4_tier2_gpu_destroy(eng->tp_gpu_vk);
        eng->tp_gpu_vk           = NULL;
        eng->tp_gpu_pass_b_ready = false;
    }

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    /* Stop DSP ring worker + shutdown session FIRST so DSP never touches shared slot table while ecache tears down */
    stop_dsp_ring_and_session(eng);
#endif

    if (close_verbose && eng->cum_prof_steps > 0 && eng->cum_prof.total_pcycles > 0) {
        const q4_prof_t *cp = &eng->cum_prof;
        double mhz = eng->hw.clk_mhz ? (double)eng->hw.clk_mhz : 2112.0;
        double inv_ms = 1.0 / (mhz * 1000.0); /* pcycles / (MHz * 1e3) = ms */
        double gdn_ms = (double)(cp->gdn_proj_pcycles + cp->gdn_conv_pcycles +
                                 cp->gdn_rec_pcycles + cp->gdn_norm_gate_pcycles) * inv_ms;
        double qsa_ms = (double)(cp->qsa_proj_pcycles + cp->qsa_idx_pcycles +
                                 cp->qsa_attn_pcycles) * inv_ms;
        fprintf(stderr,
                "[q4-npu] dsp_prof (cmds=%llu clk=%.0fMHz): total=%.1fms hc=%.1f gdn=%.1f "
                "qsa=%.1f ple=%.1f router=%.1f shared=%.1f moe_hit=%.1f moe_wait=%.1f "
                "moe_miss=%.1f lm_head=%.1f mtp=%.1f df2=%.1f dma_wait=%.1f fwht=%.1f "
                "hmx=%.1f scalar_fallbacks=%u tile32_scalar_fallbacks=%u\n",
                (unsigned long long)eng->cum_prof_steps, mhz,
                (double)cp->total_pcycles * inv_ms,
                (double)cp->hc_pcycles * inv_ms, gdn_ms, qsa_ms,
                (double)cp->ple_pcycles * inv_ms,
                (double)cp->moe_router_pcycles * inv_ms,
                (double)cp->moe_shared_pcycles * inv_ms,
                (double)cp->moe_routed_hit_pcycles * inv_ms,
                (double)cp->moe_miss_wait_pcycles * inv_ms,
                (double)cp->moe_routed_miss_pcycles * inv_ms,
                (double)cp->lm_head_pcycles * inv_ms,
                (double)cp->mtp_pcycles * inv_ms,
                (double)cp->dflash2_pcycles * inv_ms,
                (double)cp->dma_wait_pcycles * inv_ms,
                (double)cp->fwht_pcycles * inv_ms,
                (double)cp->hmx_pcycles * inv_ms,
                cp->scalar_fallbacks, cp->tile32_scalar_fallbacks);
    }

    q4_engine_ple_prefetch_clear(eng);
    free(eng->ple_small_buf);
    eng->ple_small_buf = NULL;

    /* #1114: Destroy ecache (and its Vulkan/OpenCL imported dma_buf handles) BEFORE
     * unmapping DSP slabs and freeing rpcmem DMA-BUFs! */
    q4_ecache_destroy(eng->ecache);
    eng->ecache = NULL;
    proof.vulkan_destroyed = 1u;
    q4_d05_predictor_destroy(eng->d05_pred);
    eng->d05_pred   = NULL;
    eng->d05_mb     = NULL;
    eng->d05_active = false;

#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) q4_engine_destroy(&eng->href_ctx);
    if (eng->href_rm_fd >= 0) close(eng->href_rm_fd);
    if (eng->href_df_fd >= 0) close(eng->href_df_fd);
    free(eng->href_dense);
    free(eng->href_lm_head);
    free(eng->href_mtp_dense);
    free(eng->href_df_xform);
    free(eng->href_gdn_state);
    free(eng->href_kv_buf);
    free(eng->href_ckpt_buf);
    free(eng->href_loop_slab);
#endif

    q4_prefix_cache_close(eng->prefix_cache);
    q4_kv_destroy(eng->kv_spill);
    q4_engram_close(eng->engram);
    q4_tok_free(eng->tok);

    uint32_t unmap_errs = 0u;
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    bool dsp_clean_close = true;
    unmap_and_free_dsp_slabs(eng, &dsp_clean_close, &unmap_errs);
    if (dsp_clean_close) {
        proof.vtcm_released = 1u;
        proof.hmx_released  = 1u;
    }
#elif !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR)
    proof.vtcm_released = 1u;
    proof.hmx_released  = 1u;
    if (eng->ring && eng->ring_is_rpcmem) rpcmem_free(eng->ring);
    else free(eng->ring);
    for (uint32_t i = 0; i < eng->n_slabs; i++) {
        if (eng->slabs[i].is_rpcmem) rpcmem_free(eng->slabs[i].host_ptr);
        else free(eng->slabs[i].host_ptr);
    }
    for (uint32_t i = 0; i < eng->n_t2_chunks; i++) {
        if (eng->t2_chunk_is_rpcmem[i]) rpcmem_free(eng->t2_chunks[i].host_ptr);
        else free(eng->t2_chunks[i].host_ptr);
    }
    if (eng->idx_ext40_ptr) {
        if (eng->idx_ext40_is_rpcmem) rpcmem_free(eng->idx_ext40_ptr);
        else free(eng->idx_ext40_ptr);
    }
    if (eng->two_pass_arena.base_ptr || eng->two_pass_arena.ctrl_base_ptr) {
        if (eng->two_pass_arena.ctrl_base_ptr) {
            if (eng->two_pass_arena.ctrl_is_rpcmem) rpcmem_free(eng->two_pass_arena.ctrl_base_ptr);
            else free(eng->two_pass_arena.ctrl_base_ptr);
        }
        if (eng->two_pass_arena.base_ptr) {
            if (eng->two_pass_arena.is_rpcmem) rpcmem_free(eng->two_pass_arena.base_ptr);
            else free(eng->two_pass_arena.base_ptr);
        }
    }
    if (eng->tp_df_taps_ptr) {
        if (eng->tp_df_taps_is_rpcmem) rpcmem_free(eng->tp_df_taps_ptr);
        else free(eng->tp_df_taps_ptr);
    }
    if (eng->tp_ygpu_ptr && !eng->tp_ygpu_aliases_dense_io) {
        if (eng->tp_ygpu_is_rpcmem) rpcmem_free(eng->tp_ygpu_ptr);
        else free(eng->tp_ygpu_ptr);
    }
#else
    proof.vtcm_released = 1u;
    proof.hmx_released  = 1u;
    free(eng->ring);
    for (uint32_t i = 0; i < eng->n_slabs; i++) free(eng->slabs[i].host_ptr);
    for (uint32_t i = 0; i < eng->n_t2_chunks; i++) free(eng->t2_chunks[i].host_ptr);
    free(eng->idx_ext40_ptr);
    q4_two_pass_arena_free_host(&eng->two_pass_arena);
    free(eng->tp_df_taps_ptr);
    if (eng->tp_ygpu_ptr && !eng->tp_ygpu_aliases_dense_io) {
        free(eng->tp_ygpu_ptr);
    }
#endif

    if (eng->io_ctrl_owned_host) {
        free(eng->io_ctrl_host);
        eng->io_ctrl_host       = NULL;
        eng->io_ctrl_owned_host = false;
    }

    for (int si = 0; si < 2; si++) {
        free(eng->dsp_ckpt_slots[si].tokens);
        eng->dsp_ckpt_slots[si].tokens = NULL;
        eng->dsp_ckpt_slots[si].valid  = false;
    }
    free(eng->hist_tokens);
    eng->hist_tokens = NULL;
    eng->hist_len    = 0u;
    eng->hist_cap    = 0u;
    free(eng->rm_tensors);
    free(eng->rm_experts);
    free(eng->df_tensors);
    pthread_mutex_destroy(&eng->stat_mu);
    free(eng);
    q4_purge_allocator_memory();

    /* #1114: On Android SM8850 (Linux 6.6 qcom_system_heap), closing 7 GiB of rpcmem DMA-BUF FDs
     * queues page scrubbing onto the kernel's async deferred_free kthread (~300-1200 ms). Wait up
     * to 2500 ms (0 ms when expected_dmabuf_mb < 256 MiB!) until MemAvailable reflects the freed
     * pages so an immediate q4_engine_open() or q4-img launch sees full MemAvailable and never
     * under-budgets Tier-1 VA or loses Tier-2 expert slots! */
    if (expected_dmabuf_mb >= 256.0) {
        const uint64_t t_w0 = q4_now_ns();
        const double target_fast = expected_dmabuf_mb * 0.92;
        const double target_min  = expected_dmabuf_mb * 0.70;
        q4_sys_info_t si_now;
        q4_read_sys_info(&si_now);
        double best_avail = si_now.mem_avail_mb;
        uint32_t stable_ms = 0u;
        for (uint32_t waited_ms = 0u; waited_ms < 2500u; waited_ms += 25u) {
            const double reclaimed = si_now.mem_avail_mb - si_pre_close.mem_avail_mb;
            if (reclaimed >= target_fast) break;
            if (reclaimed >= target_min) {
                if (si_now.mem_avail_mb > best_avail + 32.0) {
                    best_avail = si_now.mem_avail_mb;
                    stable_ms  = 0u;
                } else {
                    stable_ms += 25u;
                    if (stable_ms >= 200u) break;
                }
            } else if (si_now.mem_avail_mb > best_avail) {
                best_avail = si_now.mem_avail_mb;
            }
            struct timespec ts = { 0, 25000000L }; /* 25 ms */
            nanosleep(&ts, NULL);
            q4_read_sys_info(&si_now);
        }
        if (close_verbose || unmap_errs > 0u) {
            const double settle_ms = (double)(q4_now_ns() - t_w0) * 1e-6;
            fprintf(stderr,
                    "[q4-npu] dmabuf_reclaim: expected=%.1f MiB reclaimed=%.1f MiB "
                    "(avail %.1f -> %.1f MiB) settle_ms=%.1f unmap_errs=%u\n",
                    expected_dmabuf_mb, si_now.mem_avail_mb - si_pre_close.mem_avail_mb,
                    si_pre_close.mem_avail_mb, si_now.mem_avail_mb, settle_ms, unmap_errs);
        }
    }

    proof.dmabuf_slabs_freed = 1u;
    if (out_proof) *out_proof = proof;
}

void q4_engine_close(q4_engine_t *eng) {
    q4_engine_close_with_proof(eng, NULL);
}

const q4_hw_info_t *q4_engine_hw_info(const q4_engine_t *eng) { return eng ? &eng->hw : NULL; }
q4_tokenizer_t     *q4_engine_tokenizer(q4_engine_t *eng)     { return eng ? eng->tok : NULL; }
q4_expert_cache_t  *q4_engine_ecache(q4_engine_t *eng)        { return eng ? eng->ecache : NULL; }
q4_engram_ctx_t    *q4_engine_engram(q4_engine_t *eng)        { return eng ? eng->engram : NULL; }
q4_prefix_cache_t  *q4_engine_prefix_cache(q4_engine_t *eng)  { return eng ? eng->prefix_cache : NULL; }

q4_prefix_cache_t  *q4_engine_ensure_ram_prefix_cache(q4_engine_t *eng) {
    if (!eng) return NULL;
    pthread_mutex_lock(&eng->stat_mu);
    if (!eng->prefix_cache) {
        uint8_t fp_sha[32];
        build_engine_model_fp_sha256(eng, fp_sha);
        eng->prefix_cache = q4_prefix_cache_open_ram_only(fp_sha, 2u,
                                                          eng->moe_top_k, eng->moe_k_train,
                                                          eng->moe_norm_cal);
    } else {
        q4_prefix_cache_stats_t pcs;
        q4_prefix_cache_get_stats(eng->prefix_cache, &pcs);
        if (pcs.ram_max_slots == 0u) {
            q4_prefix_cache_set_ram_slots(eng->prefix_cache, 2u);
        }
    }
    q4_prefix_cache_t *ret = eng->prefix_cache;
    pthread_mutex_unlock(&eng->stat_mu);
    return ret;
}

bool                q4_engine_is_verbose(const q4_engine_t *eng) { return eng ? eng->cfg.verbose : false; }

static void log_dsp_cmd_fail(const q4_engine_t *eng, const char *name,
                             const q4_cmd_t *cmd, int rc, const q4_cpl_t *cpl) {
    if (!eng || !eng->cfg.verbose) return;
    if (!eng->ring) {
        fprintf(stderr, "[q4-npu] %s failed: op=%u rc=%d cpl_st=%d hw_err=0x%x (no ring)\n",
                name ? name : "DSP_OP",
                cmd ? cmd->opcode : 0u, rc,
                cpl ? cpl->status : 0,
                cpl ? (unsigned)cpl->hw_err_code : 0u);
        return;
    }
    const q4_ipc_ring_t *r = eng->ring;
    const q4_miss_mailbox_t *mb = &r->miss_mb;
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    unsigned lrc = (unsigned)atomic_load_explicit(&eng->ring_loop_rc, memory_order_acquire);
    int lex = atomic_load_explicit(&eng->ring_loop_exited, memory_order_acquire) ? 1 : 0;
    unsigned long long lre = (unsigned long long)eng->ring_reentries;
#else
    unsigned lrc = 0u;
    int lex = 0;
    unsigned long long lre = 0ULL;
#endif
    fprintf(stderr,
            "[q4-npu] %s failed: op=%u rc=%d cpl_st=%d hw_err=0x%x "
            "dsp_state=%u last_err=%d mb_layer=%u mb_seq=%llu/%llu mb_err=%u mb_errno=%d "
            "ring_loop_rc=0x%x exited=%d reentries=%llu\n",
            name ? name : "DSP_OP",
            cmd ? cmd->opcode : 0u,
            rc,
            cpl ? cpl->status : 0,
            cpl ? (unsigned)cpl->hw_err_code : 0u,
            __atomic_load_n(&r->dsp_state, __ATOMIC_ACQUIRE),
            __atomic_load_n(&r->last_error, __ATOMIC_ACQUIRE),
            mb->layer_id,
            (unsigned long long)__atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE),
            (unsigned long long)__atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE),
            __atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE),
            mb->host_last_errno,
            lrc, lex, lre);
}

int q4_engine_set_power_mode(q4_engine_t *eng, uint32_t mode) {
    if (!eng) return -1;
    uint32_t want = mode ? 1u : 0u;
    uint32_t cur  = atomic_load_explicit(&eng->power_mode, memory_order_acquire);
    if (cur == want) return 0;
    if (eng->dsp_ring_active && eng->ring) {
        q4_cmd_t cmd; q4_cpl_t cpl;
        memset(&cmd, 0, sizeof(cmd)); memset(&cpl, 0, sizeof(cpl));
        cmd.opcode     = Q4_OP_SET_POWER_MODE;
        cmd.power_mode = want;
        int rc = eng_ring_submit(eng, &cmd, &cpl, 5000u);
        if (rc != Q4_OK) {
            log_dsp_cmd_fail(eng, "Q4_OP_SET_POWER_MODE", &cmd, rc, &cpl);
            return -1;
        }
    }
    atomic_store_explicit(&eng->power_mode, want, memory_order_release);
    atomic_fetch_add_explicit(&eng->power_transitions, 1ULL, memory_order_relaxed);
    if (want == 1u) atomic_store_explicit(&eng->last_activity_ns, q4_now_ns(), memory_order_release);
    return 0;
}

uint32_t q4_engine_get_power_mode(const q4_engine_t *eng) {
    return eng ? atomic_load_explicit(&eng->power_mode, memory_order_acquire) : 0u;
}

uint64_t q4_engine_power_transitions(const q4_engine_t *eng) {
    return eng ? atomic_load_explicit(&eng->power_transitions, memory_order_acquire) : 0ULL;
}

void q4_engine_touch_activity(q4_engine_t *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->last_activity_ns, q4_now_ns(), memory_order_release);
    if (atomic_load_explicit(&eng->power_mode, memory_order_acquire) == 0u) {
        (void)q4_engine_set_power_mode(eng, 1u);
    }
}

bool q4_engine_check_idle_power(q4_engine_t *eng, uint32_t idle_ms) {
    if (!eng || idle_ms == 0u) return false;
    if (atomic_load_explicit(&eng->power_mode, memory_order_acquire) == 0u) return false;
    pthread_mutex_lock(&eng->stat_mu);
    bool busy = eng->live_busy;
    pthread_mutex_unlock(&eng->stat_mu);
    if (busy) return false;
    uint64_t now  = q4_now_ns();
    uint64_t last = atomic_load_explicit(&eng->last_activity_ns, memory_order_acquire);
    if (now > last && (now - last) >= (uint64_t)idle_ms * 1000000ULL) {
        return q4_engine_set_power_mode(eng, 0u) == 0;
    }
    return false;
}

uint64_t q4_engine_last_activity_ms(const q4_engine_t *eng) {
    if (!eng) return 0ULL;
    return atomic_load_explicit(&eng->last_activity_ns, memory_order_acquire) / 1000000ULL;
}

uint64_t q4_engine_idle_ms(const q4_engine_t *eng) {
    if (!eng) return 0ULL;
    q4_engine_t *m = (q4_engine_t *)eng;
    pthread_mutex_lock(&m->stat_mu);
    bool busy = m->live_busy;
    pthread_mutex_unlock(&m->stat_mu);
    if (busy) return 0ULL;
    uint64_t now  = q4_now_ns();
    uint64_t last = atomic_load_explicit(&eng->last_activity_ns, memory_order_acquire);
    return (now > last) ? ((now - last) / 1000000ULL) : 0ULL;
}

typedef struct q4_cpu_ref_pc_aux {
    uint64_t cur_state_hash;
    uint64_t ckpt_state_hash;
    uint32_t kv_pos;
    uint32_t dflash2_kv_pos;
    int32_t  last_token;
    uint32_t r_trunk_last_idx;
} q4_cpu_ref_pc_aux_t;

#define Q4_DSP_PC_AUX_MAGIC 0x58414451u /* "QDAX" */
#define Q4_DSP_PC_AUX_VER   1u

typedef struct q4_dsp_pc_aux_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t df_kv_bytes;
    uint32_t df_tags_bytes;
    uint32_t q4ix_bytes;
    uint32_t flags;
    int32_t  last_token;
    uint32_t r_trunk_last_idx;
} q4_dsp_pc_aux_hdr_t;

/* ---- Wave-15B (v1.0.0): Q4IX v2 BF16 QSA index codec (exact IEEE-754 RNE) ---- */
typedef struct q4_q4ix_wire_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t n_slots;
    uint32_t flags;
} q4_q4ix_wire_hdr_t;

typedef struct q4_q4ix_slot_hdr {
    uint32_t ix_len;
    uint32_t n_blks;
    uint32_t pad0;
    uint32_t pad1;
} q4_q4ix_slot_hdr_t;

static inline uint16_t q4ix_fp32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u); /* quiet NaN */
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline float q4ix_bf16_to_fp32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

size_t q4_q4ix_calc_bytes_v2(const uint32_t *slot_ix_lens, uint32_t n_slots, bool has_rmtp) {
    if (n_slots == 0u || n_slots > Q4_Q4IX_MAX_SLOTS) return 0u;
    if (!slot_ix_lens) return 0u;
    uint64_t total = sizeof(q4_q4ix_wire_hdr_t)
                   + (has_rmtp ? ((uint64_t)Q4_Q4IX_RMTP_FLOATS * sizeof(float)) : 0ULL);
    const uint64_t fixed_slot_b = sizeof(q4_q4ix_slot_hdr_t)
                                + (uint64_t)Q4_Q4IX_HEAD_DIM * sizeof(float)
                                + 3ULL * (uint64_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    for (uint32_t s = 0u; s < n_slots; s++) {
        uint64_t n_blks = (uint64_t)(slot_ix_lens[s] >> 2);
        uint64_t pooled_b = n_blks * (uint64_t)Q4_Q4IX_HEAD_DIM * sizeof(uint16_t);
        if (fixed_slot_b + pooled_b > (uint64_t)SIZE_MAX - total) return 0u;
        total += fixed_slot_b + pooled_b;
    }
    return (size_t)total;
}

int q4_q4ix_pack_bf16_v2(const float *rmtp_8192,
                         const q4_q4ix_slot_view_t *slots,
                         uint32_t n_slots,
                         uint8_t *dst,
                         size_t dst_cap,
                         size_t *out_written) {
    if (out_written) *out_written = 0u;
    if (!slots || !dst || n_slots == 0u || n_slots > Q4_Q4IX_MAX_SLOTS) return -1;
    uint32_t lens[Q4_Q4IX_MAX_SLOTS];
    for (uint32_t s = 0u; s < n_slots; s++) {
        lens[s] = slots[s].ix_len;
        if (!slots[s].ix_dead || !slots[s].ix_tail) return -1;
        if ((slots[s].ix_len >> 2) > 0u && !slots[s].ix_pooled) return -1;
    }
    const bool has_rmtp = (rmtp_8192 != NULL);
    const size_t need = q4_q4ix_calc_bytes_v2(lens, n_slots, has_rmtp);
    if (need == 0u || need > dst_cap) return -1;

    q4_q4ix_wire_hdr_t wh;
    wh.magic   = Q4_Q4IX_MAGIC;
    wh.version = Q4_Q4IX_VER_BF16;
    wh.n_slots = n_slots;
    wh.flags   = (has_rmtp ? Q4_Q4IX_FLAG_RMTP : 0u) | Q4_Q4IX_FLAG_BF16;
    size_t pos = 0u;
    memcpy(dst + pos, &wh, sizeof(wh));
    pos += sizeof(wh);

    if (has_rmtp) {
        const size_t rb = (size_t)Q4_Q4IX_RMTP_FLOATS * sizeof(float);
        memcpy(dst + pos, rmtp_8192, rb);
        pos += rb;
    }

    const size_t dead_b = (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    const size_t tail_b = 3u * (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    for (uint32_t s = 0u; s < n_slots; s++) {
        const uint32_t n_blks = slots[s].ix_len >> 2;
        q4_q4ix_slot_hdr_t sh;
        sh.ix_len = slots[s].ix_len;
        sh.n_blks = n_blks;
        sh.pad0   = 0u;
        sh.pad1   = 0u;
        memcpy(dst + pos, &sh, sizeof(sh));         pos += sizeof(sh);
        memcpy(dst + pos, slots[s].ix_dead, dead_b); pos += dead_b;
        memcpy(dst + pos, slots[s].ix_tail, tail_b); pos += tail_b;
        const size_t n_elems = (size_t)n_blks * (size_t)Q4_Q4IX_HEAD_DIM;
        for (size_t i = 0u; i < n_elems; i++) {
            uint16_t bf = q4ix_fp32_to_bf16_rne(slots[s].ix_pooled[i]);
            memcpy(dst + pos, &bf, sizeof(bf));
            pos += sizeof(bf);
        }
    }
    if (pos != need) return -1;
    if (out_written) *out_written = pos;
    return 0;
}

int q4_q4ix_unpack_any(const uint8_t *src,
                       size_t src_bytes,
                       float *out_rmtp_8192,
                       bool *out_has_rmtp,
                       q4_q4ix_slot_out_t *out_slots,
                       uint32_t max_slots,
                       uint32_t *out_n_slots,
                       uint32_t *out_ver) {
    if (out_has_rmtp) *out_has_rmtp = false;
    if (out_n_slots)  *out_n_slots  = 0u;
    if (out_ver)      *out_ver      = 0u;
    if (!src || src_bytes < sizeof(q4_q4ix_wire_hdr_t)) return -1;

    q4_q4ix_wire_hdr_t wh;
    memcpy(&wh, src, sizeof(wh));
    if (wh.magic != Q4_Q4IX_MAGIC) return -1;
    if (wh.version != Q4_Q4IX_VER_F32 && wh.version != Q4_Q4IX_VER_BF16) return -1;
    if (wh.n_slots == 0u || wh.n_slots > Q4_Q4IX_MAX_SLOTS) return -1;
    if (out_slots && wh.n_slots > max_slots) return -1;

    size_t pos = sizeof(wh);
    const bool has_rmtp = (wh.flags & Q4_Q4IX_FLAG_RMTP) != 0u;
    if (has_rmtp) {
        const size_t rb = (size_t)Q4_Q4IX_RMTP_FLOATS * sizeof(float);
        if (src_bytes - pos < rb) return -1;
        if (out_rmtp_8192) memcpy(out_rmtp_8192, src + pos, rb);
        pos += rb;
    }

    const size_t dead_b = (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    const size_t tail_b = 3u * (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    const size_t elem_b = (wh.version == Q4_Q4IX_VER_BF16) ? sizeof(uint16_t) : sizeof(float);
    for (uint32_t s = 0u; s < wh.n_slots; s++) {
        if (src_bytes - pos < sizeof(q4_q4ix_slot_hdr_t) + dead_b + tail_b) return -1;
        q4_q4ix_slot_hdr_t sh;
        memcpy(&sh, src + pos, sizeof(sh));
        pos += sizeof(sh);
        if (sh.n_blks != (sh.ix_len >> 2)) return -1;
        const uint64_t pooled_b64 = (uint64_t)sh.n_blks * (uint64_t)Q4_Q4IX_HEAD_DIM * (uint64_t)elem_b;
        if (pooled_b64 > (uint64_t)(src_bytes - pos - dead_b - tail_b)) return -1;

        if (out_slots) {
            out_slots[s].ix_len = sh.ix_len;
            if (out_slots[s].ix_dead) memcpy(out_slots[s].ix_dead, src + pos, dead_b);
        }
        pos += dead_b;
        if (out_slots && out_slots[s].ix_tail) {
            memcpy(out_slots[s].ix_tail, src + pos, tail_b);
        }
        pos += tail_b;

        if (sh.n_blks > 0u) {
            if (out_slots && out_slots[s].ix_pooled) {
                if (sh.n_blks > out_slots[s].cap_blks) return -1;
                const size_t n_elems = (size_t)sh.n_blks * (size_t)Q4_Q4IX_HEAD_DIM;
                if (wh.version == Q4_Q4IX_VER_BF16) {
                    for (size_t i = 0u; i < n_elems; i++) {
                        uint16_t bf = 0u;
                        memcpy(&bf, src + pos + i * sizeof(uint16_t), sizeof(bf));
                        out_slots[s].ix_pooled[i] = q4ix_bf16_to_fp32(bf);
                    }
                } else {
                    memcpy(out_slots[s].ix_pooled, src + pos, (size_t)pooled_b64);
                }
            }
            pos += (size_t)pooled_b64;
        }
    }
    if (pos != src_bytes) return -1;
    if (out_has_rmtp) *out_has_rmtp = has_rmtp;
    if (out_n_slots)  *out_n_slots  = wh.n_slots;
    if (out_ver)      *out_ver      = wh.version;
    return 0;
}

int q4_q4ix_transcode_v1_to_v2(const uint8_t *src_v1,
                               size_t src_bytes,
                               uint8_t **out_v2,
                               size_t *out_v2_bytes) {
    if (out_v2) *out_v2 = NULL;
    if (out_v2_bytes) *out_v2_bytes = 0u;
    if (!src_v1 || src_bytes < sizeof(q4_q4ix_wire_hdr_t) || !out_v2 || !out_v2_bytes) return -1;

    uint32_t n_slots = 0u, ver = 0u;
    bool has_rmtp = false;
    if (q4_q4ix_unpack_any(src_v1, src_bytes, NULL, &has_rmtp, NULL, 0u, &n_slots, &ver) != 0) {
        return -1;
    }
    if (ver == Q4_Q4IX_VER_BF16) {
        uint8_t *cp = (uint8_t *)malloc(src_bytes);
        if (!cp) return -1;
        memcpy(cp, src_v1, src_bytes);
        *out_v2 = cp;
        *out_v2_bytes = src_bytes;
        return 0;
    }

    /* Validate & measure target v2 size directly from validated v1 stream */
    const size_t dead_b = (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    const size_t tail_b = 3u * (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    const size_t rmtp_b = has_rmtp ? ((size_t)Q4_Q4IX_RMTP_FLOATS * sizeof(float)) : 0u;
    uint32_t lens[Q4_Q4IX_MAX_SLOTS];
    size_t spos = sizeof(q4_q4ix_wire_hdr_t) + rmtp_b;
    for (uint32_t s = 0u; s < n_slots; s++) {
        q4_q4ix_slot_hdr_t sh;
        memcpy(&sh, src_v1 + spos, sizeof(sh));
        lens[s] = sh.ix_len;
        spos += sizeof(sh) + dead_b + tail_b + (size_t)sh.n_blks * (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    }
    const size_t v2_b = q4_q4ix_calc_bytes_v2(lens, n_slots, has_rmtp);
    if (v2_b == 0u) return -1;

    uint8_t *dst = (uint8_t *)malloc(v2_b);
    if (!dst) return -1;

    q4_q4ix_wire_hdr_t wh;
    memcpy(&wh, src_v1, sizeof(wh));
    wh.version = Q4_Q4IX_VER_BF16;
    wh.flags  |= Q4_Q4IX_FLAG_BF16;
    size_t dpos = 0u;
    memcpy(dst + dpos, &wh, sizeof(wh));
    dpos += sizeof(wh);
    spos = sizeof(wh);
    if (rmtp_b > 0u) {
        memcpy(dst + dpos, src_v1 + spos, rmtp_b);
        dpos += rmtp_b;
        spos += rmtp_b;
    }
    for (uint32_t s = 0u; s < n_slots; s++) {
        q4_q4ix_slot_hdr_t sh;
        memcpy(&sh, src_v1 + spos, sizeof(sh));
        memcpy(dst + dpos, &sh, sizeof(sh));
        dpos += sizeof(sh);
        spos += sizeof(sh);
        memcpy(dst + dpos, src_v1 + spos, dead_b + tail_b);
        dpos += dead_b + tail_b;
        spos += dead_b + tail_b;
        const size_t n_elems = (size_t)sh.n_blks * (size_t)Q4_Q4IX_HEAD_DIM;
        for (size_t i = 0u; i < n_elems; i++) {
            float fv = 0.0f;
            memcpy(&fv, src_v1 + spos + i * sizeof(float), sizeof(fv));
            uint16_t bf = q4ix_fp32_to_bf16_rne(fv);
            memcpy(dst + dpos + i * sizeof(uint16_t), &bf, sizeof(bf));
        }
        spos += n_elems * sizeof(float);
        dpos += n_elems * sizeof(uint16_t);
    }
    if (dpos != v2_b) { free(dst); return -1; }
    *out_v2 = dst;
    *out_v2_bytes = v2_b;
    return 0;
}

int q4_q4ix_transcode_v2_to_v1(const uint8_t *src_v2,
                               size_t src_bytes,
                               uint8_t **out_v1,
                               size_t *out_v1_bytes) {
    if (out_v1) *out_v1 = NULL;
    if (out_v1_bytes) *out_v1_bytes = 0u;
    if (!src_v2 || src_bytes < sizeof(q4_q4ix_wire_hdr_t) || !out_v1 || !out_v1_bytes) return -1;

    uint32_t n_slots = 0u, ver = 0u;
    bool has_rmtp = false;
    if (q4_q4ix_unpack_any(src_v2, src_bytes, NULL, &has_rmtp, NULL, 0u, &n_slots, &ver) != 0) {
        return -1;
    }
    if (ver == Q4_Q4IX_VER_F32) {
        uint8_t *cp = (uint8_t *)malloc(src_bytes);
        if (!cp) return -1;
        memcpy(cp, src_v2, src_bytes);
        *out_v1 = cp;
        *out_v1_bytes = src_bytes;
        return 0;
    }

    const size_t dead_b = (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    const size_t tail_b = 3u * (size_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
    const size_t rmtp_b = has_rmtp ? ((size_t)Q4_Q4IX_RMTP_FLOATS * sizeof(float)) : 0u;
    uint64_t total_v1 = sizeof(q4_q4ix_wire_hdr_t) + rmtp_b;
    size_t spos = sizeof(q4_q4ix_wire_hdr_t) + rmtp_b;
    for (uint32_t s = 0u; s < n_slots; s++) {
        q4_q4ix_slot_hdr_t sh;
        memcpy(&sh, src_v2 + spos, sizeof(sh));
        uint64_t p_f32 = (uint64_t)sh.n_blks * (uint64_t)Q4_Q4IX_HEAD_DIM * sizeof(float);
        uint64_t add   = sizeof(sh) + dead_b + tail_b + p_f32;
        if (add > (uint64_t)SIZE_MAX - total_v1) return -1;
        total_v1 += add;
        spos += sizeof(sh) + dead_b + tail_b + (size_t)sh.n_blks * (size_t)Q4_Q4IX_HEAD_DIM * sizeof(uint16_t);
    }

    uint8_t *dst = (uint8_t *)malloc((size_t)total_v1);
    if (!dst) return -1;

    q4_q4ix_wire_hdr_t wh;
    memcpy(&wh, src_v2, sizeof(wh));
    wh.version = Q4_Q4IX_VER_F32;
    wh.flags  &= ~Q4_Q4IX_FLAG_BF16;
    size_t dpos = 0u;
    memcpy(dst + dpos, &wh, sizeof(wh));
    dpos += sizeof(wh);
    spos = sizeof(wh);
    if (rmtp_b > 0u) {
        memcpy(dst + dpos, src_v2 + spos, rmtp_b);
        dpos += rmtp_b;
        spos += rmtp_b;
    }
    for (uint32_t s = 0u; s < n_slots; s++) {
        q4_q4ix_slot_hdr_t sh;
        memcpy(&sh, src_v2 + spos, sizeof(sh));
        memcpy(dst + dpos, &sh, sizeof(sh));
        dpos += sizeof(sh);
        spos += sizeof(sh);
        memcpy(dst + dpos, src_v2 + spos, dead_b + tail_b);
        dpos += dead_b + tail_b;
        spos += dead_b + tail_b;
        const size_t n_elems = (size_t)sh.n_blks * (size_t)Q4_Q4IX_HEAD_DIM;
        for (size_t i = 0u; i < n_elems; i++) {
            uint16_t bf = 0u;
            memcpy(&bf, src_v2 + spos + i * sizeof(uint16_t), sizeof(bf));
            float fv = q4ix_bf16_to_fp32(bf);
            memcpy(dst + dpos + i * sizeof(float), &fv, sizeof(fv));
        }
        spos += n_elems * sizeof(uint16_t);
        dpos += n_elems * sizeof(float);
    }
    if (dpos != (size_t)total_v1) { free(dst); return -1; }
    *out_v1 = dst;
    *out_v1_bytes = (size_t)total_v1;
    return 0;
}

static inline uint32_t kvp_evicted_pages_for_len(uint32_t len, uint32_t rc) {
    if (rc <= 64u || len == 0u) return 0u;
    const uint32_t hot_pages  = (rc - 64u) >> 6;
    const uint32_t need_pages = (len + 63u) >> 6;
    return (need_pages > hot_pages) ? (need_pages - hot_pages) : 0u;
}

static int kvp_export_layer_planar(const q4_dsp_sync_env_t *env,
                                   uint32_t layer_idx,
                                   uint32_t len,
                                   uint32_t rc,
                                   uint64_t kb, uint64_t vb, uint64_t sb,
                                   const uint8_t *ring_k,
                                   const uint8_t *ring_v,
                                   const uint8_t *ring_s,
                                   uint8_t *dst_k,
                                   uint8_t *dst_v,
                                   uint8_t *dst_s) {
    if (len == 0u) return 0;
    uint32_t cold_pages = (env->kv_paged && env->kv_spill)
                        ? kvp_evicted_pages_for_len(len, rc) : 0u;
    uint32_t cold_toks  = cold_pages * 64u;
    if (cold_toks > len) {
        cold_pages = len >> 6;
        cold_toks  = cold_pages * 64u;
    }

    if (cold_pages > 0u) {
        const uint32_t total_blks = cold_pages * 16u; /* 16 x 4-tok blocks per 64-tok page */
        uint32_t bids[256];
        for (uint32_t b0 = 0u; b0 < total_blks; b0 += 256u) {
            uint32_t nb = total_blks - b0;
            if (nb > 256u) nb = 256u;
            for (uint32_t k = 0u; k < nb; k++) bids[k] = b0 + k;
            const size_t tok0 = (size_t)b0 * 4u;
            if (q4_kv_gather_blocks_planar(env->kv_spill, layer_idx, bids, nb,
                                           dst_k + tok0 * (size_t)kb,
                                           dst_v + tok0 * (size_t)vb,
                                           (sb > 0ULL) ? (dst_s + tok0 * (size_t)sb) : NULL) != 0) {
                return -1;
            }
        }
    }

    const uint32_t res_n = len - cold_toks;
    if (res_n > 0u) {
        const uint32_t r0 = env->kv_paged ? (cold_toks % rc) : cold_toks;
        const uint32_t n1 = (r0 + res_n <= rc) ? res_n : (rc - r0);
        const uint32_t n2 = res_n - n1;
        memcpy(dst_k + (size_t)cold_toks * (size_t)kb, ring_k + (size_t)r0 * (size_t)kb, (size_t)n1 * (size_t)kb);
        memcpy(dst_v + (size_t)cold_toks * (size_t)vb, ring_v + (size_t)r0 * (size_t)vb, (size_t)n1 * (size_t)vb);
        if (sb > 0ULL && ring_s && dst_s) {
            memcpy(dst_s + (size_t)cold_toks * (size_t)sb, ring_s + (size_t)r0 * (size_t)sb, (size_t)n1 * (size_t)sb);
        }
        if (n2 > 0u) {
            const size_t dst2 = (size_t)(cold_toks + n1);
            memcpy(dst_k + dst2 * (size_t)kb, ring_k, (size_t)n2 * (size_t)kb);
            memcpy(dst_v + dst2 * (size_t)vb, ring_v, (size_t)n2 * (size_t)vb);
            if (sb > 0ULL && ring_s && dst_s) {
                memcpy(dst_s + dst2 * (size_t)sb, ring_s, (size_t)n2 * (size_t)sb);
            }
        }
    }
    return 0;
}

static int kvp_import_layer_planar(const q4_dsp_sync_env_t *env,
                                   uint32_t layer_idx,
                                   uint32_t len,
                                   uint32_t rc,
                                   uint64_t kb, uint64_t vb, uint64_t sb,
                                   const uint8_t *src_k,
                                   const uint8_t *src_v,
                                   const uint8_t *src_s,
                                   uint8_t *ring_k,
                                   uint8_t *ring_v,
                                   uint8_t *ring_s) {
    if (len == 0u) return 0;
    uint32_t cold_pages = (env->kv_paged && env->kv_spill)
                        ? kvp_evicted_pages_for_len(len, rc) : 0u;
    uint32_t cold_toks  = cold_pages * 64u;
    if (cold_toks > len) {
        cold_pages = len >> 6;
        cold_toks  = cold_pages * 64u;
    }

    for (uint32_t pg = 0u; pg < cold_pages; pg++) {
        const size_t tok0 = (size_t)pg * 64u;
        if (q4_kv_put_page_planar(env->kv_spill, layer_idx, pg,
                                  src_k + tok0 * (size_t)kb,
                                  src_v + tok0 * (size_t)vb,
                                  (sb > 0ULL) ? (src_s + tok0 * (size_t)sb) : NULL,
                                  64u, true) != 0) {
            return -1;
        }
    }

    const uint32_t res_n = len - cold_toks;
    if (res_n > 0u) {
        const uint32_t r0 = env->kv_paged ? (cold_toks % rc) : cold_toks;
        const uint32_t n1 = (r0 + res_n <= rc) ? res_n : (rc - r0);
        const uint32_t n2 = res_n - n1;
        memcpy(ring_k + (size_t)r0 * (size_t)kb, src_k + (size_t)cold_toks * (size_t)kb, (size_t)n1 * (size_t)kb);
        memcpy(ring_v + (size_t)r0 * (size_t)vb, src_v + (size_t)cold_toks * (size_t)vb, (size_t)n1 * (size_t)vb);
        if (sb > 0ULL && ring_s && src_s) {
            memcpy(ring_s + (size_t)r0 * (size_t)sb, src_s + (size_t)cold_toks * (size_t)sb, (size_t)n1 * (size_t)sb);
        }
        if (n2 > 0u) {
            const size_t src2 = (size_t)(cold_toks + n1);
            memcpy(ring_k, src_k + src2 * (size_t)kb, (size_t)n2 * (size_t)kb);
            memcpy(ring_v, src_v + src2 * (size_t)vb, (size_t)n2 * (size_t)vb);
            if (sb > 0ULL && ring_s && src_s) {
                memcpy(ring_s, src_s + src2 * (size_t)sb, (size_t)n2 * (size_t)sb);
            }
        }
    }
    return 0;
}

static uint32_t dsp_sync_max_safe_ctx(const q4_dsp_sync_env_t *env, uint32_t kv_format) {
    const uint32_t rc       = env->res_ctx_len;
    const uint32_t res_safe = env->kv_paged ? ((rc > 64u) ? (rc - 64u) : 0u) : rc;
    uint32_t max_safe       = res_safe;
    if (env->kv_paged && env->kv_spill != NULL) {
        q4_kv_stats_t kvs;
        q4_kv_get_stats(env->kv_spill, &kvs);
        if (kvs.kv_format == kv_format && kvs.max_ctx > max_safe) {
            uint32_t lim = kvs.max_ctx;
            if (env->logical_max_ctx > 0u && env->logical_max_ctx < lim) {
                lim = env->logical_max_ctx;
            }
            if (lim > max_safe) max_safe = lim;
        }
    }
    return max_safe;
}

static uint8_t *dsp_va_to_host_ptr(uint64_t va, uint64_t slab_va,
                                   uint8_t *slab_host, size_t slab_bytes,
                                   size_t need_bytes) {
    if (!slab_host || va < slab_va) return NULL;
    uint64_t off = va - slab_va;
    if (off > (uint64_t)slab_bytes || need_bytes > (size_t)((uint64_t)slab_bytes - off)) {
        return NULL;
    }
    return slab_host + (size_t)off;
}

static int eng_ring_submit_trampoline(void *ctx, const q4_cmd_t *cmd,
                                      q4_cpl_t *out_cpl, uint64_t timeout_ms) {
    return eng_ring_submit((q4_engine_t *)ctx, cmd, out_cpl, timeout_ms);
}

int q4_dsp_sync_export_state(const q4_dsp_sync_env_t *env,
                             q4_prefix_state_t *out_state) {
    if (!env || !out_state || !env->ring || !env->submit_fn ||
        !env->kv_slab_host || !env->state_slab_host || env->res_ctx_len == 0u) {
        return -1;
    }

    q4_cmd_t cmd; q4_cpl_t cpl;
    memset(&cmd, 0, sizeof(cmd));
    memset(&cpl, 0, sizeof(cpl));
    cmd.opcode    = Q4_OP_SYNC_STATE;
    cmd.arg[0]    = 0ULL; /* FLUSH DSP L2 -> DDR + pack Q4IX into aux_vaddr */
    cmd.aux_vaddr = (env->aux_scratch_host && env->aux_scratch_dsp_va && env->aux_scratch_bytes > 0u)
                  ? env->aux_scratch_dsp_va : 0ULL;
    cmd.arg[1]    = (cmd.aux_vaddr != 0ULL) ? (uint64_t)env->aux_scratch_bytes : 0ULL;
    if (env->submit_fn(env->submit_ctx, &cmd, &cpl, 10000u) != Q4_OK || cpl.status != Q4_OK) {
        return -1;
    }

    q4_arm64_dsb_osh();
    q4_state_desc_t st = env->ring->state;
    const uint32_t rc  = env->res_ctx_len;
    const uint32_t max_safe = dsp_sync_max_safe_ctx(env, st.kv_format);
    const uint32_t sl  = st.seq_len;
    const uint32_t msl = env->has_mtp_mapped ? st.mtp_seq_len : 0u;
    if (sl > max_safe || msl > max_safe) {
        return -1; /* Exceeds resident + spilled KV window */
    }

    const uint64_t q4ix_raw_b = cpl.out_val[0];
    if (q4ix_raw_b > (uint64_t)env->aux_scratch_bytes || (q4ix_raw_b > 0ULL && !env->aux_scratch_host)) {
        return -1;
    }
    if (sl > 2048u && q4ix_raw_b == 0ULL) {
        return -1; /* Fail closed: sl > 2048 requires QSA indexer state in Q4IX */
    }

    if (!env->no_dmabuf_sync) {
        dmabuf_sync_dir(env->kv_slab_fd, false);
        dmabuf_sync_dir(env->state_slab_fd, false);
        if (q4ix_raw_b > 0ULL && env->aux_scratch_fd >= 0) {
            dmabuf_sync_dir(env->aux_scratch_fd, false);
        }
    }

    /* Wave-15B: validate Q4IX (v1 FP32 or v2 BF16); transcode structured v1 -> compact v2 BF16 */
    uint8_t *q4ix_v2_owned = NULL;
    const uint8_t *q4ix_store = NULL;
    size_t q4ix_b = 0u;
    if (q4ix_raw_b > 0ULL) {
        if (q4ix_raw_b < sizeof(q4_q4ix_wire_hdr_t)) return -1;
        q4_q4ix_wire_hdr_t wh;
        memcpy(&wh, env->aux_scratch_host, sizeof(wh));
        if (wh.magic != Q4_Q4IX_MAGIC ||
            (wh.version != Q4_Q4IX_VER_F32 && wh.version != Q4_Q4IX_VER_BF16)) {
            return -1;
        }
        if (wh.version == Q4_Q4IX_VER_F32) {
            if (q4_q4ix_transcode_v1_to_v2(env->aux_scratch_host, (size_t)q4ix_raw_b,
                                           &q4ix_v2_owned, &q4ix_b) == 0) {
                q4ix_store = q4ix_v2_owned;
            } else {
                /* Opaque legacy v1 blob: preserve verbatim for backward compatibility */
                q4ix_store = env->aux_scratch_host;
                q4ix_b     = (size_t)q4ix_raw_b;
            }
        } else {
            uint32_t ns = 0u, vr = 0u;
            if (q4_q4ix_unpack_any(env->aux_scratch_host, (size_t)q4ix_raw_b,
                                   NULL, NULL, NULL, 0u, &ns, &vr) != 0) {
                return -1;
            }
            q4ix_store = env->aux_scratch_host;
            q4ix_b     = (size_t)q4ix_raw_b;
        }
    }

    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
    kv_bpt_for_dsp(st.kv_format, &kb, &vb, &sb);
    const size_t el   = (st.gdn_state_dtype == 1u) ? 2u : 4u;
    const size_t gs_b = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
    const size_t gc_b = (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
    const size_t pc_b = (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);

    const uint8_t *gs_h = dsp_va_to_host_ptr(st.gdn_s_vaddr, env->state_slab_dsp_va,
                                             env->state_slab_host, env->state_slab_bytes, gs_b);
    const uint8_t *gc_h = dsp_va_to_host_ptr(st.gdn_conv_vaddr, env->state_slab_dsp_va,
                                             env->state_slab_host, env->state_slab_bytes, gc_b);
    const uint8_t *pc_h = dsp_va_to_host_ptr(st.ple_conv_hist_vaddr, env->state_slab_dsp_va,
                                             env->state_slab_host, env->state_slab_bytes, pc_b);
    if (!gs_h || !gc_h || !pc_h) { free(q4ix_v2_owned); return -1; }

    const uint8_t *qk = NULL, *qv = NULL, *qs = NULL;
    const uint8_t *mk = NULL, *mv = NULL, *ms = NULL;
    if (sl > 0u) {
        qk = dsp_va_to_host_ptr(st.qsa_k_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)Q4_QSA_LAYERS * rc * (size_t)kb);
        qv = dsp_va_to_host_ptr(st.qsa_v_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)Q4_QSA_LAYERS * rc * (size_t)vb);
        if (!qk || !qv) { free(q4ix_v2_owned); return -1; }
        if (sb > 0ULL) {
            qs = dsp_va_to_host_ptr(st.qsa_kv_scale_vaddr, env->kv_slab_dsp_va,
                                    env->kv_slab_host, env->kv_slab_bytes,
                                    (size_t)Q4_QSA_LAYERS * rc * (size_t)sb);
            if (!qs) { free(q4ix_v2_owned); return -1; }
        }
    }
    if (env->has_mtp_mapped && msl > 0u) {
        mk = dsp_va_to_host_ptr(st.mtp_k_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)rc * (size_t)kb);
        mv = dsp_va_to_host_ptr(st.mtp_v_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)rc * (size_t)vb);
        if (!mk || !mv) { free(q4ix_v2_owned); return -1; }
        if (sb > 0ULL) {
            ms = dsp_va_to_host_ptr(st.mtp_kv_scale_vaddr, env->kv_slab_dsp_va,
                                    env->kv_slab_host, env->kv_slab_bytes,
                                    (size_t)rc * (size_t)sb);
            if (!ms) { free(q4ix_v2_owned); return -1; }
        }
    }

    size_t df_kv_b = 0u, df_tags_b = 0u;
    const uint8_t *df_kv_h = NULL, *df_tags_h = NULL;
    if (!env->skip_df_ring && env->has_df_mapped && st.df_kv_ring_vaddr != 0ULL) {
        df_kv_b = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t);
        df_kv_h = dsp_va_to_host_ptr(st.df_kv_ring_vaddr, env->state_slab_dsp_va,
                                     env->state_slab_host, env->state_slab_bytes, df_kv_b);
        if (!df_kv_h) { free(q4ix_v2_owned); return -1; }
        if (st.df_ring_tag_vaddr != 0ULL) {
            df_tags_b = (size_t)Q4_DF_RING_SIZE * sizeof(uint64_t);
            df_tags_h = dsp_va_to_host_ptr(st.df_ring_tag_vaddr, env->state_slab_dsp_va,
                                           env->state_slab_host, env->state_slab_bytes, df_tags_b);
            if (!df_tags_h) { free(q4ix_v2_owned); return -1; }
        }
    }

    const uint64_t kv_tot = (uint64_t)Q4_QSA_LAYERS * sl * (kb + vb + sb)
                          + (env->has_mtp_mapped ? (uint64_t)msl * (kb + vb + sb) : 0ULL);
    if (kv_tot > 0ULL) {
        uint8_t *kbuf = (uint8_t *)malloc((size_t)kv_tot);
        if (!kbuf) { free(q4ix_v2_owned); return -1; }
        size_t p = 0u;
        for (uint32_t l = 0u; l < Q4_QSA_LAYERS; l++) {
            if (sl > 0u) {
                uint8_t *dk = kbuf + p; p += (size_t)sl * (size_t)kb;
                uint8_t *dv = kbuf + p; p += (size_t)sl * (size_t)vb;
                uint8_t *ds = (sb > 0ULL) ? (kbuf + p) : NULL;
                if (sb > 0ULL) p += (size_t)sl * (size_t)sb;
                if (kvp_export_layer_planar(env, l, sl, rc, kb, vb, sb,
                                            qk + (size_t)l * rc * (size_t)kb,
                                            qv + (size_t)l * rc * (size_t)vb,
                                            (sb > 0ULL) ? (qs + (size_t)l * rc * (size_t)sb) : NULL,
                                            dk, dv, ds) != 0) {
                    free(kbuf);
                    free(q4ix_v2_owned);
                    return -1;
                }
            }
        }
        if (env->has_mtp_mapped && msl > 0u) {
            uint8_t *dk = kbuf + p; p += (size_t)msl * (size_t)kb;
            uint8_t *dv = kbuf + p; p += (size_t)msl * (size_t)vb;
            uint8_t *ds = (sb > 0ULL) ? (kbuf + p) : NULL;
            if (sb > 0ULL) p += (size_t)msl * (size_t)sb;
            if (kvp_export_layer_planar(env, Q4_QSA_LAYERS, msl, rc, kb, vb, sb,
                                        mk, mv, (sb > 0ULL) ? ms : NULL,
                                        dk, dv, ds) != 0) {
                free(kbuf);
                free(q4ix_v2_owned);
                return -1;
            }
        }
        out_state->kv_data  = kbuf;
        out_state->kv_bytes = kv_tot;
    }

    out_state->gdn_s_data    = (uint8_t *)malloc(gs_b);
    out_state->gdn_conv_data = (uint8_t *)malloc(gc_b);
    out_state->ple_conv_data = (uint8_t *)malloc(pc_b);
    const size_t aux_b = sizeof(q4_dsp_pc_aux_hdr_t) + df_kv_b + df_tags_b + q4ix_b;
    out_state->aux_data = (uint8_t *)malloc(aux_b);
    if (!out_state->gdn_s_data || !out_state->gdn_conv_data ||
        !out_state->ple_conv_data || !out_state->aux_data) {
        free(q4ix_v2_owned);
        q4_prefix_state_free(out_state);
        return -1;
    }

    memcpy(out_state->gdn_s_data,    gs_h, gs_b);
    memcpy(out_state->gdn_conv_data, gc_h, gc_b);
    memcpy(out_state->ple_conv_data, pc_h, pc_b);
    out_state->gdn_s_bytes    = gs_b;
    out_state->gdn_conv_bytes = gc_b;
    out_state->ple_conv_bytes = pc_b;

    q4_dsp_pc_aux_hdr_t ah;
    memset(&ah, 0, sizeof(ah));
    ah.magic            = Q4_DSP_PC_AUX_MAGIC;
    ah.version          = Q4_DSP_PC_AUX_VER;
    ah.df_kv_bytes      = (uint32_t)df_kv_b;
    ah.df_tags_bytes    = (uint32_t)df_tags_b;
    ah.q4ix_bytes       = (uint32_t)q4ix_b;
    ah.flags            = env->kv_paged ? 1u : 0u;
    ah.last_token       = env->last_token;
    ah.r_trunk_last_idx = env->r_trunk_last_idx;

    size_t ap = 0u;
    memcpy(out_state->aux_data + ap, &ah, sizeof(ah)); ap += sizeof(ah);
    if (df_kv_b > 0u)   { memcpy(out_state->aux_data + ap, df_kv_h, df_kv_b); ap += df_kv_b; }
    if (df_tags_b > 0u) { memcpy(out_state->aux_data + ap, df_tags_h, df_tags_b); ap += df_tags_b; }
    if (q4ix_b > 0u)    { memcpy(out_state->aux_data + ap, q4ix_store, q4ix_b); ap += q4ix_b; }
    free(q4ix_v2_owned);
    out_state->aux_bytes       = (uint64_t)ap;
    out_state->seq_len         = sl;
    out_state->mtp_seq_len     = msl;
    out_state->df_ctx_len      = df_kv_b ? st.df_ctx_len : 0u;
    out_state->df_epoch        = df_kv_b ? st.df_epoch : 0u;
    out_state->kv_format       = st.kv_format;
    out_state->gdn_state_dtype = st.gdn_state_dtype;
    return 0;
}

int q4_dsp_sync_import_state(q4_dsp_sync_env_t *env,
                             const q4_prefix_state_t *state,
                             int32_t *out_last_token,
                             uint32_t *out_r_trunk_last_idx) {
    if (!env || !state || !env->ring || !env->submit_fn ||
        !env->kv_slab_host || !env->state_slab_host || env->res_ctx_len == 0u) {
        return -1;
    }

    q4_state_desc_t st = env->ring->state;
    const uint32_t rc  = env->res_ctx_len;
    const uint32_t max_safe = dsp_sync_max_safe_ctx(env, st.kv_format);
    const uint32_t sl  = state->seq_len;
    const uint32_t msl = env->has_mtp_mapped ? state->mtp_seq_len : 0u;
    if (state->kv_format != st.kv_format ||
        state->gdn_state_dtype != st.gdn_state_dtype ||
        sl > max_safe || msl > max_safe) {
        return -1;
    }

    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
    kv_bpt_for_dsp(st.kv_format, &kb, &vb, &sb);
    const uint64_t kv_tot = (uint64_t)Q4_QSA_LAYERS * sl * (kb + vb + sb)
                          + (env->has_mtp_mapped ? (uint64_t)msl * (kb + vb + sb) : 0ULL);
    const size_t el   = (st.gdn_state_dtype == 1u) ? 2u : 4u;
    const size_t gs_b = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
    const size_t gc_b = (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
    const size_t pc_b = (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);

    if (state->kv_bytes != kv_tot ||
        (kv_tot > 0ULL && !state->kv_data) ||
        state->gdn_s_bytes != gs_b || !state->gdn_s_data ||
        state->gdn_conv_bytes != gc_b || !state->gdn_conv_data ||
        state->ple_conv_bytes != pc_b || !state->ple_conv_data) {
        return -1;
    }

    if (!state->aux_data || state->aux_bytes < sizeof(q4_dsp_pc_aux_hdr_t)) {
        return -1;
    }
    q4_dsp_pc_aux_hdr_t ah;
    memcpy(&ah, state->aux_data, sizeof(ah));
    if (ah.magic != Q4_DSP_PC_AUX_MAGIC || ah.version != Q4_DSP_PC_AUX_VER) {
        return -1;
    }
    const uint64_t expect_aux = (uint64_t)sizeof(ah) + (uint64_t)ah.df_kv_bytes
                              + (uint64_t)ah.df_tags_bytes + (uint64_t)ah.q4ix_bytes;
    if (expect_aux != state->aux_bytes) {
        return -1;
    }
    if (sl > 2048u && ah.q4ix_bytes == 0u) {
        return -1; /* Refusing sl > 2048 import without Q4IX QSA indexer state */
    }

    const uint8_t *q4ix_src = NULL;
    uint32_t q4ix_ver = 0u;
    if (ah.q4ix_bytes > 0u) {
        if (ah.q4ix_bytes < sizeof(q4_q4ix_wire_hdr_t) || ah.q4ix_bytes > env->aux_scratch_bytes ||
            !env->aux_scratch_host || env->aux_scratch_dsp_va == 0ULL) {
            return -1;
        }
        q4ix_src = state->aux_data + sizeof(ah) + ah.df_kv_bytes + ah.df_tags_bytes;
        q4_q4ix_wire_hdr_t wh;
        memcpy(&wh, q4ix_src, sizeof(wh));
        if (wh.magic != Q4_Q4IX_MAGIC ||
            (wh.version != Q4_Q4IX_VER_F32 && wh.version != Q4_Q4IX_VER_BF16)) {
            return -1;
        }
        q4ix_ver = wh.version;
        if (q4ix_ver == Q4_Q4IX_VER_BF16) {
            uint32_t ix_ns = 0u, vr = 0u;
            if (q4_q4ix_unpack_any(q4ix_src, (size_t)ah.q4ix_bytes,
                                   NULL, NULL, NULL, 0u, &ix_ns, &vr) != 0) {
                return -1;
            }
        }
    }

    const size_t exp_df_kv_b   = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t);
    const size_t exp_df_tags_b = (size_t)Q4_DF_RING_SIZE * sizeof(uint64_t);
    if (env->has_df_mapped) {
        if (ah.df_kv_bytes != 0u && ah.df_kv_bytes != (uint32_t)exp_df_kv_b) return -1;
        if (ah.df_tags_bytes != 0u && ah.df_tags_bytes != (uint32_t)exp_df_tags_b) return -1;
        if (state->df_ctx_len > 0u && ah.df_kv_bytes == 0u) return -1;
    }

    /* Validate all destination pointers BEFORE modifying any slab byte */
    uint8_t *gs_h = dsp_va_to_host_ptr(st.gdn_s_vaddr, env->state_slab_dsp_va,
                                       env->state_slab_host, env->state_slab_bytes, gs_b);
    uint8_t *gc_h = dsp_va_to_host_ptr(st.gdn_conv_vaddr, env->state_slab_dsp_va,
                                       env->state_slab_host, env->state_slab_bytes, gc_b);
    uint8_t *pc_h = dsp_va_to_host_ptr(st.ple_conv_hist_vaddr, env->state_slab_dsp_va,
                                       env->state_slab_host, env->state_slab_bytes, pc_b);
    if (!gs_h || !gc_h || !pc_h) return -1;

    uint8_t *qk = NULL, *qv = NULL, *qs = NULL;
    uint8_t *mk = NULL, *mv = NULL, *ms = NULL;
    if (sl > 0u) {
        qk = dsp_va_to_host_ptr(st.qsa_k_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)Q4_QSA_LAYERS * rc * (size_t)kb);
        qv = dsp_va_to_host_ptr(st.qsa_v_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)Q4_QSA_LAYERS * rc * (size_t)vb);
        if (!qk || !qv) return -1;
        if (sb > 0ULL) {
            qs = dsp_va_to_host_ptr(st.qsa_kv_scale_vaddr, env->kv_slab_dsp_va,
                                    env->kv_slab_host, env->kv_slab_bytes,
                                    (size_t)Q4_QSA_LAYERS * rc * (size_t)sb);
            if (!qs) return -1;
        }
    }
    if (env->has_mtp_mapped && msl > 0u) {
        mk = dsp_va_to_host_ptr(st.mtp_k_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)rc * (size_t)kb);
        mv = dsp_va_to_host_ptr(st.mtp_v_vaddr, env->kv_slab_dsp_va,
                                env->kv_slab_host, env->kv_slab_bytes,
                                (size_t)rc * (size_t)vb);
        if (!mk || !mv) return -1;
        if (sb > 0ULL) {
            ms = dsp_va_to_host_ptr(st.mtp_kv_scale_vaddr, env->kv_slab_dsp_va,
                                    env->kv_slab_host, env->kv_slab_bytes,
                                    (size_t)rc * (size_t)sb);
            if (!ms) return -1;
        }
    }

    uint8_t *df_kv_h = NULL, *df_tags_h = NULL;
    if (env->has_df_mapped && st.df_kv_ring_vaddr != 0ULL) {
        df_kv_h = dsp_va_to_host_ptr(st.df_kv_ring_vaddr, env->state_slab_dsp_va,
                                     env->state_slab_host, env->state_slab_bytes, exp_df_kv_b);
        if (!df_kv_h) return -1;
        if (st.df_ring_tag_vaddr != 0ULL) {
            df_tags_h = dsp_va_to_host_ptr(st.df_ring_tag_vaddr, env->state_slab_dsp_va,
                                           env->state_slab_host, env->state_slab_bytes, exp_df_tags_b);
            if (!df_tags_h) return -1;
        }
    }

    /* Copy validated buffers into DMA-BUF slabs (and 4KVP cold spill pages if sl > rc - 64) */
    if (env->kv_spill) q4_kv_reset(env->kv_spill);
    if (kv_tot > 0ULL) {
        size_t p = 0u;
        for (uint32_t l = 0u; l < Q4_QSA_LAYERS; l++) {
            if (sl > 0u) {
                const uint8_t *sk = state->kv_data + p; p += (size_t)sl * (size_t)kb;
                const uint8_t *sv = state->kv_data + p; p += (size_t)sl * (size_t)vb;
                const uint8_t *ss = (sb > 0ULL) ? (state->kv_data + p) : NULL;
                if (sb > 0ULL) p += (size_t)sl * (size_t)sb;
                if (kvp_import_layer_planar(env, l, sl, rc, kb, vb, sb,
                                            sk, sv, ss,
                                            qk + (size_t)l * rc * (size_t)kb,
                                            qv + (size_t)l * rc * (size_t)vb,
                                            (sb > 0ULL) ? (qs + (size_t)l * rc * (size_t)sb) : NULL) != 0) {
                    if (env->kv_spill) q4_kv_reset(env->kv_spill);
                    return -1;
                }
            }
        }
        if (env->has_mtp_mapped && msl > 0u) {
            const uint8_t *sk = state->kv_data + p; p += (size_t)msl * (size_t)kb;
            const uint8_t *sv = state->kv_data + p; p += (size_t)msl * (size_t)vb;
            const uint8_t *ss = (sb > 0ULL) ? (state->kv_data + p) : NULL;
            if (sb > 0ULL) p += (size_t)msl * (size_t)sb;
            if (kvp_import_layer_planar(env, Q4_QSA_LAYERS, msl, rc, kb, vb, sb,
                                        sk, sv, ss,
                                        mk, mv, (sb > 0ULL) ? ms : NULL) != 0) {
                if (env->kv_spill) q4_kv_reset(env->kv_spill);
                return -1;
            }
        }
    }
    memcpy(gs_h, state->gdn_s_data, gs_b);
    memcpy(gc_h, state->gdn_conv_data, gc_b);
    memcpy(pc_h, state->ple_conv_data, pc_b);

    uint32_t restore_df_ctx = 0u, restore_df_ep = 0u;
    if (env->has_df_mapped && df_kv_h) {
        if (ah.df_kv_bytes == (uint32_t)exp_df_kv_b) {
            memcpy(df_kv_h, state->aux_data + sizeof(ah), exp_df_kv_b);
            restore_df_ctx = state->df_ctx_len;
            restore_df_ep  = state->df_epoch;
            if (df_tags_h) {
                if (ah.df_tags_bytes == (uint32_t)exp_df_tags_b) {
                    memcpy(df_tags_h, state->aux_data + sizeof(ah) + exp_df_kv_b, exp_df_tags_b);
                } else {
                    memset(df_tags_h, 0, exp_df_tags_b);
                    if (restore_df_ctx > 0u) {
                        if (restore_df_ep == 0u) restore_df_ep = 1u;
                        uint64_t *tags = (uint64_t *)(void *)df_tags_h;
                        const uint64_t ep_hi = (uint64_t)restore_df_ep << 32;
                        const uint32_t win0  = (restore_df_ctx > Q4_DF_RING_SIZE)
                                             ? (restore_df_ctx - Q4_DF_RING_SIZE) : 0u;
                        for (uint32_t pos = win0; pos < restore_df_ctx; pos++) {
                            tags[pos % Q4_DF_RING_SIZE] = ep_hi | (uint64_t)pos;
                        }
                    }
                }
            }
        } else {
            memset(df_kv_h, 0, exp_df_kv_b);
            if (df_tags_h) memset(df_tags_h, 0, exp_df_tags_b);
        }
    }

    if (ah.q4ix_bytes > 0u) {
        memcpy(env->aux_scratch_host, q4ix_src, (size_t)ah.q4ix_bytes);
    }

    if (!env->no_dmabuf_sync) {
        if (kv_tot > 0ULL) dmabuf_flush_write_only(env->kv_slab_fd);
        dmabuf_flush_write_only(env->state_slab_fd);
        if (ah.q4ix_bytes > 0u && env->aux_scratch_fd >= 0) {
            dmabuf_flush_write_only(env->aux_scratch_fd);
        }
    }

    env->ring->state.seq_len          = sl;
    env->ring->state.mtp_seq_len      = msl;
    env->ring->state.df_ctx_len       = restore_df_ctx;
    env->ring->state.df_epoch         = restore_df_ep;
    env->ring->state.pending_verify_k = 0u;
    q4_arm64_dsb_osh();

    q4_cmd_t cmd; q4_cpl_t cpl;
    memset(&cmd, 0, sizeof(cmd));
    memset(&cpl, 0, sizeof(cpl));
    cmd.opcode    = Q4_OP_SYNC_STATE;
    cmd.arg[0]    = 1ULL; /* INVALIDATE DSP L2 + restore counters + unpack Q4IX */
    cmd.aux_vaddr = (ah.q4ix_bytes > 0u) ? env->aux_scratch_dsp_va : 0ULL;
    cmd.arg[1]    = (uint64_t)ah.q4ix_bytes;
    int sub_rc = env->submit_fn(env->submit_ctx, &cmd, &cpl, 10000u);
    /* Wave-15B backward compatibility: if a legacy v1-only DSP skel rejects Q4IX v2 BF16,
     * transparently transcode v2 -> v1 FP32 into aux_scratch and retry once! */
    if ((sub_rc != Q4_OK || cpl.status != Q4_OK) &&
        ah.q4ix_bytes > 0u && q4ix_ver == Q4_Q4IX_VER_BF16) {
        uint8_t *v1_buf = NULL;
        size_t   v1_len = 0u;
        if (q4_q4ix_transcode_v2_to_v1(q4ix_src, (size_t)ah.q4ix_bytes, &v1_buf, &v1_len) == 0 &&
            v1_len <= env->aux_scratch_bytes) {
            memcpy(env->aux_scratch_host, v1_buf, v1_len);
            if (!env->no_dmabuf_sync && env->aux_scratch_fd >= 0) {
                dmabuf_flush_write_only(env->aux_scratch_fd);
            }
            q4_arm64_dsb_osh();
            memset(&cpl, 0, sizeof(cpl));
            cmd.arg[1] = (uint64_t)v1_len;
            sub_rc = env->submit_fn(env->submit_ctx, &cmd, &cpl, 10000u);
        }
        free(v1_buf);
    }
    if (sub_rc != Q4_OK || cpl.status != Q4_OK) {
        /* Fail closed: reset DSP state so caller never observes half-restored state */
        if (env->kv_spill) q4_kv_reset(env->kv_spill);
        q4_cmd_t rcmd; q4_cpl_t rcpl;
        memset(&rcmd, 0, sizeof(rcmd));
        memset(&rcpl, 0, sizeof(rcpl));
        rcmd.opcode = Q4_OP_RESET_STATE;
        (void)env->submit_fn(env->submit_ctx, &rcmd, &rcpl, 5000u);
        return -1;
    }

    if (out_last_token)       *out_last_token       = ah.last_token;
    if (out_r_trunk_last_idx) *out_r_trunk_last_idx = ah.r_trunk_last_idx;
    return 0;
}

static int engine_export_state_impl(q4_engine_t *eng,
                                    const int32_t *hist_tokens,
                                    uint32_t hist_len,
                                    bool skip_df_ring,
                                    q4_prefix_state_t *out_state) {
    if (!eng || !out_state) return -1;
    memset(out_state, 0, sizeof(*out_state));
    if (hist_tokens && hist_len > 0u) {
        out_state->ngram_window[0] = (hist_len >= 3u) ? hist_tokens[hist_len - 3u] : -1;
        out_state->ngram_window[1] = (hist_len >= 2u) ? hist_tokens[hist_len - 2u] : -1;
        out_state->ngram_window[2] = hist_tokens[hist_len - 1u];
    } else {
        out_state->ngram_window[0] = eng->last_ngram[0];
        out_state->ngram_window[1] = eng->last_ngram[1];
        out_state->ngram_window[2] = eng->last_ngram[2];
    }
    out_state->kv_format       = eng->cfg.kv_format;
    out_state->gdn_state_dtype = 0u;
    out_state->seq_len         = eng->kv_pos;
    out_state->df_ctx_len      = skip_df_ring ? 0u : eng->dflash2_kv_pos;
    out_state->moe_top_k       = eng->moe_top_k;
    out_state->moe_k_train     = eng->moe_k_train;
    out_state->moe_norm_cal    = eng->moe_norm_cal;

    if (eng->dsp_ring_active) {
        if (!eng->ring || eng->kv_slab_idx < 0 || eng->state_slab_idx < 0 ||
            (uint32_t)eng->kv_slab_idx >= eng->n_slabs ||
            (uint32_t)eng->state_slab_idx >= eng->n_slabs) {
            return -1;
        }
        q4_dsp_sync_env_t senv;
        memset(&senv, 0, sizeof(senv));
        senv.ring               = eng->ring;
        senv.submit_fn          = eng_ring_submit_trampoline;
        senv.submit_ctx         = eng;
        senv.kv_slab_host       = eng->slabs[eng->kv_slab_idx].host_ptr;
        senv.kv_slab_dsp_va     = eng->slabs[eng->kv_slab_idx].dsp_va;
        senv.kv_slab_bytes      = eng->slabs[eng->kv_slab_idx].size_bytes;
        senv.kv_slab_fd         = eng->slabs[eng->kv_slab_idx].dmabuf_fd;
        senv.state_slab_host    = eng->slabs[eng->state_slab_idx].host_ptr;
        senv.state_slab_dsp_va  = eng->slabs[eng->state_slab_idx].dsp_va;
        senv.state_slab_bytes   = eng->slabs[eng->state_slab_idx].size_bytes;
        senv.state_slab_fd      = eng->slabs[eng->state_slab_idx].dmabuf_fd;
        senv.aux_scratch_host   = eng->io_scratch_host;
        senv.aux_scratch_dsp_va = eng->io_scratch_dsp;
        senv.aux_scratch_bytes  = eng->io_lo.total_bytes;
        senv.aux_scratch_fd     = eng->io_scratch_fd;
        senv.res_ctx_len        = eng->res_ctx_len;
        senv.kv_paged           = eng->kv_paged;
        senv.has_mtp_mapped     = eng->has_mtp_mapped;
        senv.has_df_mapped      = eng->has_df_mapped;
        senv.no_dmabuf_sync     = eng->cfg.no_dmabuf_sync;
        senv.last_token         = eng->last_token;
        senv.r_trunk_last_idx   = eng->r_trunk_last_idx;
        senv.kv_spill           = eng->kv_spill;
        senv.logical_max_ctx    = eng->cfg.max_context;
        senv.skip_df_ring       = skip_df_ring;
        return q4_dsp_sync_export_state(&senv, out_state);
    }

#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        const q4_state_desc_t *st = &eng->href_state;
        uint32_t sl  = st->seq_len;
        uint32_t msl = st->mtp_seq_len;
        uint32_t rc  = eng->res_ctx_len;
        if (sl > rc || msl > rc) return -1;
        out_state->seq_len         = sl;
        out_state->mtp_seq_len     = msl;
        out_state->df_ctx_len      = skip_df_ring ? 0u : st->df_ctx_len;
        out_state->df_epoch        = skip_df_ring ? 0u : st->df_epoch;
        out_state->kv_format       = st->kv_format;
        out_state->gdn_state_dtype = st->gdn_state_dtype;

        uint64_t kb = 0, vb = 0, sb = 0;
        kv_bpt_for_dsp(st->kv_format, &kb, &vb, &sb);
        uint64_t kv_tot = (uint64_t)Q4_QSA_LAYERS * sl * (kb + vb + sb)
                        + (eng->has_mtp_mapped ? (uint64_t)msl * (kb + vb + sb) : 0ULL);
        if (kv_tot > 0) {
            uint8_t *buf = (uint8_t *)malloc((size_t)kv_tot);
            if (!buf) return -1;
            size_t p = 0;
            const uint8_t *qk = (const uint8_t *)(uintptr_t)st->qsa_k_vaddr;
            const uint8_t *qv = (const uint8_t *)(uintptr_t)st->qsa_v_vaddr;
            const uint8_t *qs = (const uint8_t *)(uintptr_t)st->qsa_kv_scale_vaddr;
            for (uint32_t l = 0; l < Q4_QSA_LAYERS; l++) {
                memcpy(buf + p, qk + (size_t)l * rc * kb, (size_t)sl * kb); p += (size_t)sl * kb;
                memcpy(buf + p, qv + (size_t)l * rc * vb, (size_t)sl * vb); p += (size_t)sl * vb;
                if (sb && qs) {
                    memcpy(buf + p, qs + (size_t)l * rc * sb, (size_t)sl * sb); p += (size_t)sl * sb;
                }
            }
            if (eng->has_mtp_mapped && msl > 0) {
                const uint8_t *mk = (const uint8_t *)(uintptr_t)st->mtp_k_vaddr;
                const uint8_t *mv = (const uint8_t *)(uintptr_t)st->mtp_v_vaddr;
                const uint8_t *ms = (const uint8_t *)(uintptr_t)st->mtp_kv_scale_vaddr;
                memcpy(buf + p, mk, (size_t)msl * kb); p += (size_t)msl * kb;
                memcpy(buf + p, mv, (size_t)msl * vb); p += (size_t)msl * vb;
                if (sb && ms) {
                    memcpy(buf + p, ms, (size_t)msl * sb); p += (size_t)msl * sb;
                }
            }
            out_state->kv_data  = buf;
            out_state->kv_bytes = kv_tot;
        }

        size_t el = (st->gdn_state_dtype == 1u) ? 2u : 4u;
        size_t gs_b = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
        size_t gc_b = (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
        size_t pc_b = (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
        out_state->gdn_s_data    = (uint8_t *)malloc(gs_b);
        out_state->gdn_conv_data = (uint8_t *)malloc(gc_b);
        out_state->ple_conv_data = (uint8_t *)malloc(pc_b);
        if (!out_state->gdn_s_data || !out_state->gdn_conv_data || !out_state->ple_conv_data) {
            q4_prefix_state_free(out_state);
            return -1;
        }
        memcpy(out_state->gdn_s_data,    (const void *)(uintptr_t)st->gdn_s_vaddr, gs_b);
        memcpy(out_state->gdn_conv_data, (const void *)(uintptr_t)st->gdn_conv_vaddr, gc_b);
        memcpy(out_state->ple_conv_data, (const void *)(uintptr_t)st->ple_conv_hist_vaddr, pc_b);
        out_state->gdn_s_bytes    = gs_b;
        out_state->gdn_conv_bytes = gc_b;
        out_state->ple_conv_bytes = pc_b;

        size_t df_kv_b = (!skip_df_ring && eng->has_df_mapped)
            ? ((size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t))
            : 0u;
        size_t df_tags_b = (df_kv_b && eng->href_ctx.df_ring_tags)
            ? ((size_t)Q4_DF_RING_SIZE * sizeof(uint64_t))
            : 0u;
        size_t aux_b = sizeof(q4_cpu_ref_pc_aux_t) + sizeof(eng->href_r_mtp) + df_kv_b + df_tags_b;
        out_state->aux_data = (uint8_t *)malloc(aux_b);
        if (!out_state->aux_data) { q4_prefix_state_free(out_state); return -1; }
        q4_cpu_ref_pc_aux_t meta = {
            eng->cur_state_hash, eng->ckpt_state_hash, eng->kv_pos,
            skip_df_ring ? 0u : eng->dflash2_kv_pos, eng->last_token, eng->r_trunk_last_idx
        };
        memcpy(out_state->aux_data, &meta, sizeof(meta));
        memcpy(out_state->aux_data + sizeof(meta), eng->href_r_mtp, sizeof(eng->href_r_mtp));
        if (df_kv_b && st->df_kv_ring_vaddr) {
            memcpy(out_state->aux_data + sizeof(meta) + sizeof(eng->href_r_mtp),
                   (const void *)(uintptr_t)st->df_kv_ring_vaddr, df_kv_b);
        }
        if (df_tags_b && eng->href_ctx.df_ring_tags) {
            memcpy(out_state->aux_data + sizeof(meta) + sizeof(eng->href_r_mtp) + df_kv_b,
                   eng->href_ctx.df_ring_tags, df_tags_b);
        }
        out_state->aux_bytes = aux_b;
        return 0;
    }
#endif

    /* cpu-ref backend snapshot */
    q4_cpu_ref_pc_aux_t meta = {
        eng->cur_state_hash, eng->ckpt_state_hash, eng->kv_pos,
        skip_df_ring ? 0u : eng->dflash2_kv_pos, eng->last_token, eng->r_trunk_last_idx
    };
    out_state->aux_data = (uint8_t *)malloc(sizeof(meta));
    if (!out_state->aux_data) return -1;
    memcpy(out_state->aux_data, &meta, sizeof(meta));
    out_state->aux_bytes = sizeof(meta);
    return 0;
}

int q4_engine_export_state(q4_engine_t *eng,
                           const int32_t *hist_tokens,
                           uint32_t hist_len,
                           q4_prefix_state_t *out_state) {
    return engine_export_state_impl(eng, hist_tokens, hist_len, false, out_state);
}

int q4_engine_import_state(q4_engine_t *eng, const q4_prefix_state_t *state) {
    if (!eng || !state) return -1;
    if (eng->dsp_ring_active) {
        if (!eng->ring || eng->kv_slab_idx < 0 || eng->state_slab_idx < 0 ||
            (uint32_t)eng->kv_slab_idx >= eng->n_slabs ||
            (uint32_t)eng->state_slab_idx >= eng->n_slabs) {
            return -1;
        }
        q4_dsp_sync_env_t senv;
        memset(&senv, 0, sizeof(senv));
        senv.ring               = eng->ring;
        senv.submit_fn          = eng_ring_submit_trampoline;
        senv.submit_ctx         = eng;
        senv.kv_slab_host       = eng->slabs[eng->kv_slab_idx].host_ptr;
        senv.kv_slab_dsp_va     = eng->slabs[eng->kv_slab_idx].dsp_va;
        senv.kv_slab_bytes      = eng->slabs[eng->kv_slab_idx].size_bytes;
        senv.kv_slab_fd         = eng->slabs[eng->kv_slab_idx].dmabuf_fd;
        senv.state_slab_host    = eng->slabs[eng->state_slab_idx].host_ptr;
        senv.state_slab_dsp_va  = eng->slabs[eng->state_slab_idx].dsp_va;
        senv.state_slab_bytes   = eng->slabs[eng->state_slab_idx].size_bytes;
        senv.state_slab_fd      = eng->slabs[eng->state_slab_idx].dmabuf_fd;
        senv.aux_scratch_host   = eng->io_scratch_host;
        senv.aux_scratch_dsp_va = eng->io_scratch_dsp;
        senv.aux_scratch_bytes  = eng->io_lo.total_bytes;
        senv.aux_scratch_fd     = eng->io_scratch_fd;
        senv.res_ctx_len        = eng->res_ctx_len;
        senv.kv_paged           = eng->kv_paged;
        senv.has_mtp_mapped     = eng->has_mtp_mapped;
        senv.has_df_mapped      = eng->has_df_mapped;
        senv.no_dmabuf_sync     = eng->cfg.no_dmabuf_sync;
        senv.kv_spill           = eng->kv_spill;
        senv.logical_max_ctx    = eng->cfg.max_context;
        int32_t  last_tok = eng->last_token;
        uint32_t r_idx    = eng->r_trunk_last_idx;
        if (q4_dsp_sync_import_state(&senv, state, &last_tok, &r_idx) != 0) {
            return -1;
        }
        eng->kv_pos           = state->seq_len;
        eng->dflash2_kv_pos   = eng->ring->state.df_ctx_len;
        eng->mtp_live_pos     = state->mtp_seq_len;
        eng->hist_has_visual  = false;
        eng->last_token       = last_tok;
        eng->r_trunk_last_idx = r_idx;
        memcpy(eng->last_ngram, state->ngram_window, sizeof(eng->last_ngram));
        eng->verify_pending_k = 0u;
        return 0;
    }
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        q4_state_desc_t *st = &eng->href_state;
        uint32_t sl  = state->seq_len;
        uint32_t msl = state->mtp_seq_len;
        uint32_t rc  = eng->res_ctx_len;
        if (state->kv_format != st->kv_format ||
            state->gdn_state_dtype != st->gdn_state_dtype ||
            sl > rc || msl > rc) {
            return -1;
        }
        uint64_t kb = 0, vb = 0, sb = 0;
        kv_bpt_for_dsp(st->kv_format, &kb, &vb, &sb);
        uint64_t kv_tot = (uint64_t)Q4_QSA_LAYERS * sl * (kb + vb + sb)
                        + (eng->has_mtp_mapped ? (uint64_t)msl * (kb + vb + sb) : 0ULL);
        size_t el = (st->gdn_state_dtype == 1u) ? 2u : 4u;
        size_t gs_b = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
        size_t gc_b = (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
        size_t pc_b = (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
        if (state->kv_bytes != kv_tot || state->gdn_s_bytes != gs_b ||
            state->gdn_conv_bytes != gc_b || state->ple_conv_bytes != pc_b) {
            return -1;
        }
        (void)q4_engine_reset_state(&eng->href_ctx);
        if (kv_tot > 0 && state->kv_data) {
            size_t p = 0;
            uint8_t *qk = (uint8_t *)(uintptr_t)st->qsa_k_vaddr;
            uint8_t *qv = (uint8_t *)(uintptr_t)st->qsa_v_vaddr;
            uint8_t *qs = (uint8_t *)(uintptr_t)st->qsa_kv_scale_vaddr;
            for (uint32_t l = 0; l < Q4_QSA_LAYERS; l++) {
                memcpy(qk + (size_t)l * rc * kb, state->kv_data + p, (size_t)sl * kb); p += (size_t)sl * kb;
                memcpy(qv + (size_t)l * rc * vb, state->kv_data + p, (size_t)sl * vb); p += (size_t)sl * vb;
                if (sb && qs) {
                    memcpy(qs + (size_t)l * rc * sb, state->kv_data + p, (size_t)sl * sb); p += (size_t)sl * sb;
                }
            }
            if (eng->has_mtp_mapped && msl > 0) {
                uint8_t *mk = (uint8_t *)(uintptr_t)st->mtp_k_vaddr;
                uint8_t *mv = (uint8_t *)(uintptr_t)st->mtp_v_vaddr;
                uint8_t *ms = (uint8_t *)(uintptr_t)st->mtp_kv_scale_vaddr;
                memcpy(mk, state->kv_data + p, (size_t)msl * kb); p += (size_t)msl * kb;
                memcpy(mv, state->kv_data + p, (size_t)msl * vb); p += (size_t)msl * vb;
                if (sb && ms) {
                    memcpy(ms, state->kv_data + p, (size_t)msl * sb); p += (size_t)msl * sb;
                }
            }
        }
        memcpy((void *)(uintptr_t)st->gdn_s_vaddr,         state->gdn_s_data, gs_b);
        memcpy((void *)(uintptr_t)st->gdn_conv_vaddr,      state->gdn_conv_data, gc_b);
        memcpy((void *)(uintptr_t)st->ple_conv_hist_vaddr, state->ple_conv_data, pc_b);
        st->seq_len     = sl;
        st->mtp_seq_len = msl;
        st->df_ctx_len  = state->df_ctx_len;
        st->df_epoch    = state->df_epoch;
        if (state->aux_data && state->aux_bytes >= sizeof(q4_cpu_ref_pc_aux_t)) {
            q4_cpu_ref_pc_aux_t meta;
            memcpy(&meta, state->aux_data, sizeof(meta));
            eng->cur_state_hash   = meta.cur_state_hash;
            eng->ckpt_state_hash  = meta.ckpt_state_hash;
            eng->kv_pos           = sl;
            eng->mtp_live_pos     = msl;
            eng->dflash2_kv_pos   = state->df_ctx_len;
            eng->hist_has_visual  = false;
            eng->last_token       = meta.last_token;
            eng->r_trunk_last_idx = meta.r_trunk_last_idx;
            if (state->aux_bytes >= sizeof(meta) + sizeof(eng->href_r_mtp)) {
                memcpy(eng->href_r_mtp, state->aux_data + sizeof(meta), sizeof(eng->href_r_mtp));
            }
            size_t df_kv_b = eng->has_df_mapped
                ? ((size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t))
                : 0u;
            size_t df_tags_b = df_kv_b ? ((size_t)Q4_DF_RING_SIZE * sizeof(uint64_t)) : 0u;
            if (df_kv_b && st->df_kv_ring_vaddr &&
                state->aux_bytes >= sizeof(meta) + sizeof(eng->href_r_mtp) + df_kv_b) {
                memcpy((void *)(uintptr_t)st->df_kv_ring_vaddr,
                       state->aux_data + sizeof(meta) + sizeof(eng->href_r_mtp), df_kv_b);
                if (eng->href_ctx.df_ring_tags) {
                    if (state->aux_bytes >= sizeof(meta) + sizeof(eng->href_r_mtp) + df_kv_b + df_tags_b) {
                        /* #337/#351: restore exact DFlash2 epoch/position ring validity tags */
                        memcpy(eng->href_ctx.df_ring_tags,
                               state->aux_data + sizeof(meta) + sizeof(eng->href_r_mtp) + df_kv_b,
                               df_tags_b);
                    } else if (st->df_ctx_len > 0u) {
                        /* Backwards-compatible fallback for older .q4pc files lacking df_ring_tags */
                        if (st->df_epoch == 0u) st->df_epoch = 1u;
                        const uint64_t ep_hi = (uint64_t)st->df_epoch << 32;
                        const uint32_t win_start = (st->df_ctx_len > Q4_DF_RING_SIZE)
                                                 ? (st->df_ctx_len - Q4_DF_RING_SIZE) : 0u;
                        for (uint32_t p = win_start; p < st->df_ctx_len; p++) {
                            eng->href_ctx.df_ring_tags[p % Q4_DF_RING_SIZE] = ep_hi | (uint64_t)p;
                        }
                    }
                }
            }
        } else {
            eng->kv_pos = sl;
            eng->mtp_live_pos = msl;
            eng->dflash2_kv_pos = state->df_ctx_len;
            eng->hist_has_visual = false;
        }
        memcpy(eng->last_ngram, state->ngram_window, sizeof(eng->last_ngram));
        eng->verify_pending_k = 0u;
        return 0;
    }
#endif

    /* #1114: Fail closed on cross-backend import (e.g. hexagon-v81 DSP snapshot imported into cpu-ref)
     * so cpu-ref NEVER misinterprets a q4_dsp_pc_aux_hdr_t ('DAUX') as q4_cpu_ref_pc_aux_t! */
    if (!state->aux_data || state->aux_bytes != sizeof(q4_cpu_ref_pc_aux_t) ||
        state->kv_bytes > 0ULL || state->gdn_s_bytes > 0ULL ||
        state->gdn_conv_bytes > 0ULL || state->ple_conv_bytes > 0ULL) {
        fprintf(stderr,
                "[q4-npu] ERROR: cpu-ref cannot import non-cpu-ref snapshot "
                "(seq=%u kv=%llu gdn_s=%llu aux=%llu expected_aux=%zu)\n",
                state->seq_len,
                (unsigned long long)state->kv_bytes,
                (unsigned long long)state->gdn_s_bytes,
                (unsigned long long)state->aux_bytes,
                sizeof(q4_cpu_ref_pc_aux_t));
        return -1;
    }
    {
        uint32_t maybe_magic = 0u;
        memcpy(&maybe_magic, state->aux_data, sizeof(maybe_magic));
        if (maybe_magic == Q4_DSP_PC_AUX_MAGIC) {
            fprintf(stderr, "[q4-npu] ERROR: cpu-ref rejected DSP DAUX snapshot (seq=%u)\n",
                    state->seq_len);
            return -1;
        }
    }
    q4_cpu_ref_pc_aux_t meta;
    memcpy(&meta, state->aux_data, sizeof(meta));
    eng->cur_state_hash   = meta.cur_state_hash;
    eng->ckpt_state_hash  = meta.ckpt_state_hash;
    eng->kv_pos           = meta.kv_pos;
    eng->dflash2_kv_pos   = meta.dflash2_kv_pos;
    eng->mtp_live_pos     = state->mtp_seq_len;
    eng->hist_has_visual  = false;
    eng->last_token       = meta.last_token;
    eng->r_trunk_last_idx = meta.r_trunk_last_idx;
    memcpy(eng->last_ngram, state->ngram_window, sizeof(eng->last_ngram));
    eng->verify_pending_k = 0u;
    return 0;
}

int q4_engine_export_live_state_file(q4_engine_t *eng,
                                     const char *state_path,
                                     q4_suspend_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!eng || !state_path || !state_path[0]) return -1;

    const uint64_t t0 = q4_now_ns();
    q4_sys_info_t si_before;
    q4_read_sys_info(&si_before);

    q4_prefix_state_t snap;
    memset(&snap, 0, sizeof(snap));
    /* #1023 §A.2 Step 2: skip 10 MiB DFlash2 ring (df_ctx_len=0 rebuilds < 1 ms) */
    if (engine_export_state_impl(eng, eng->hist_tokens, eng->hist_len, true, &snap) != 0) {
        q4_prefix_state_free(&snap);
        return -1;
    }

    uint8_t fp_sha[32];
    q4_engine_get_model_fp_sha256(eng, fp_sha);

    uint64_t file_bytes = 0ULL;
    const uint32_t saved_seq = snap.seq_len;
    int wrc = q4_state_file_write_atomic_ex(state_path, fp_sha,
                                            eng->hist_tokens, eng->hist_len,
                                            &snap, &file_bytes);
    /* Immediately free whole-state snapshot so 0 B stays pinned in RAM! */
    q4_prefix_state_free(&snap);
    if (wrc != 0) return -1;

    q4_sys_info_t si_after;
    q4_read_sys_info(&si_after);
    if (out_stats) {
        out_stats->state_bytes_written       = file_bytes;
        out_stats->suspend_ms                = (q4_now_ns() - t0) / 1000000ULL;
        out_stats->saved_seq_len             = saved_seq;
        out_stats->mem_avail_before_mb       = si_before.mem_avail_mb;
        out_stats->mem_avail_after_mb        = si_after.mem_avail_mb;
        out_stats->release_proof.owner_epoch = eng->owner_epoch;
    }
    return 0;
}

int q4_engine_import_live_state_file(q4_engine_t *eng, const char *state_path) {
    if (!eng || !state_path || !state_path[0]) return -1;

    uint8_t fp_sha[32];
    q4_engine_get_model_fp_sha256(eng, fp_sha);

    q4_prefix_state_t snap;
    memset(&snap, 0, sizeof(snap));
    int32_t *toks = NULL;
    uint32_t n_toks = 0u;
    int rrc = q4_state_file_read_verified(state_path, fp_sha, &snap, &toks, &n_toks);
    if (rrc != 0) {
        fprintf(stderr,
                "[q4-npu] ERROR: import_live_state_file('%s'): q4_state_file_read_verified failed rc=%d (backend=%s)\n",
                state_path, rrc, eng->hw.backend);
        free(toks);
        q4_prefix_state_free(&snap);
        return -1;
    }

    int irc = q4_engine_import_state(eng, &snap);
    if (irc == 0) {
        for (int si = 0; si < 2; si++) {
        free(eng->dsp_ckpt_slots[si].tokens);
        eng->dsp_ckpt_slots[si].tokens = NULL;
        eng->dsp_ckpt_slots[si].valid  = false;
    }
    free(eng->hist_tokens);
        eng->hist_tokens      = toks;
        eng->hist_len         = n_toks;
        eng->hist_cap         = n_toks;
        eng->verify_pending_k = 0u;
        memcpy(eng->last_ngram, snap.ngram_window, sizeof(eng->last_ngram));
        if (n_toks > 0u) eng_hist_refresh_ngram(eng);
        toks = NULL;
        (void)unlink(state_path);
    } else {
        fprintf(stderr,
                "[q4-npu] ERROR: import_live_state_file('%s'): q4_engine_import_state failed rc=%d "
                "(backend=%s seq=%u n_toks=%u kv_bytes=%llu gdn_s_bytes=%llu aux_bytes=%llu)\n",
                state_path, irc, eng->hw.backend, snap.seq_len, n_toks,
                (unsigned long long)snap.kv_bytes,
                (unsigned long long)snap.gdn_s_bytes,
                (unsigned long long)snap.aux_bytes);
    }
    free(toks);
    q4_prefix_state_free(&snap);
    return (irc == 0) ? 0 : -1;
}

void q4_engine_set_vision_ctx(q4_engine_t *eng,
                              const float *const *emb_rows,
                              const int32_t *pos_3d,
                              uint32_t n_prompt,
                              int32_t mrope_delta) {
    if (!eng) return;
    eng->vis_emb_rows    = emb_rows;
    eng->vis_pos3d       = pos_3d;
    eng->vis_n_prompt    = n_prompt;
    eng->vis_mrope_delta = mrope_delta;
    eng->vis_active      = (emb_rows != NULL || pos_3d != NULL || mrope_delta != 0);
    if (eng->vis_active) eng->hist_has_visual = true;
}

void q4_engine_clear_vision_ctx(q4_engine_t *eng) {
    if (!eng) return;
    eng->vis_active      = false;
    eng->vis_emb_rows    = NULL;
    eng->vis_pos3d       = NULL;
    eng->vis_n_prompt    = 0u;
    eng->vis_mrope_delta = 0;
}

const char *q4_engine_vision_path(const q4_engine_t *eng) {
    return (eng && eng->cfg.vision_path && eng->cfg.vision_path[0]) ? eng->cfg.vision_path : NULL;
}

void q4_engine_vision_opts(const q4_engine_t *eng, q4_vis_encode_opts_t *out) {
    q4_vis_encode_opts_default(out);
    if (!eng || !out) return;
    out->backend             = eng->cfg.vision_backend;
    out->override_min_pixels = eng->cfg.vision_override_min_pixels;
    if (eng->cfg.vision_override_min_pixels) out->min_pixels = eng->cfg.vision_min_pixels;
    if (eng->cfg.vision_max_pixels > 0u)     out->max_pixels = eng->cfg.vision_max_pixels;
    out->dsp_ref_c           = eng->cfg.dsp_ref_c_kernels;
    out->cpu_ref_mode        = eng->cfg.cpu_ref_mode;
    out->verbose             = eng->cfg.verbose;
}

/* ============================================================================
 * Wave-3 Step 4 (Pillar 5 B4): Hexagon v81 Mode D 27L ViT NPU Dispatch
 *   - Q4_OP_VISION_VIT_ENCODE = 24, Q4_RGN_VISION_WEIGHTS = 15
 *   - Strict 0 B text-only / post-encode RAM invariant (lazy map -> encode -> unmap!)
 *   - Clean fallback to Oryon i8mm CPU on unsupported opcode/qtype/HMX-lock/OOM.
 * ========================================================================== */

bool q4_vis_should_try_npu(q4_vis_backend_t backend, bool dsp_available,
                           uint32_t q4v_default_dtype) {
    if (!dsp_available) return false;
    if (backend == Q4_VIS_BACKEND_NPU) return true;
    if (backend == Q4_VIS_BACKEND_AUTO) return (q4v_default_dtype == Q4_VDT_Q8_0);
    return false;
}

bool q4_vis_status_allows_cpu_fallback(int32_t dsp_status) {
    switch (dsp_status) {
        case Q4_ERR_BAD_OPCODE:
        case Q4_ERR_UNSUPPORTED_QT:
        case Q4_ERR_HMX_LOCK:
        case Q4_ERR_OOM_VTCM:
        case Q4_ERR_NOT_INIT:
            return true;
        default:
            return false;
    }
}

int q4_vis_build_npu_cmd(uint64_t seq, uint32_t n_patches, uint32_t pw, uint32_t ph,
                         uint32_t enc_flags, uint64_t file_bytes,
                         uint64_t patches_dsp_va, uint64_t out_emb_dsp_va,
                         uint64_t weights_dsp_va, uint32_t weights_region_id,
                         bool ref_c_kernels, q4_cmd_t *out_cmd) {
    if (!out_cmd || n_patches == 0u || pw < 2u || ph < 2u ||
        (pw & 1u) != 0u || (ph & 1u) != 0u ||
        patches_dsp_va == 0ULL || out_emb_dsp_va == 0ULL ||
        weights_dsp_va == 0ULL || weights_region_id >= Q4_MAX_MEM_REGIONS) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint64_t n_sp = (uint64_t)pw * (uint64_t)ph;
    if (n_sp == 0ULL) return Q4_ERR_INVALID_ARG;
    if (enc_flags & Q4_VIS_ENC_FLAG_VIDEO) {
        if (((uint64_t)n_patches % n_sp) != 0ULL) return Q4_ERR_INVALID_ARG;
    } else {
        if ((uint64_t)n_patches != n_sp) return Q4_ERR_INVALID_ARG;
    }
    memset(out_cmd, 0, sizeof(*out_cmd));
    out_cmd->seq              = seq;
    out_cmd->opcode           = Q4_OP_VISION_VIT_ENCODE;
    out_cmd->flags            = Q4_STEP_FLAG_USE_HMX |
                                (ref_c_kernels ? Q4_STEP_FLAG_REF_C_KERNELS : 0u);
    out_cmd->region_id        = weights_region_id;
    out_cmd->embd_in_vaddr    = patches_dsp_va;
    out_cmd->hidden_out_vaddr = out_emb_dsp_va;
    out_cmd->aux_vaddr        = weights_dsp_va;
    out_cmd->arg[0]           = (uint64_t)n_patches;
    out_cmd->arg[1]           = (uint64_t)pw;
    out_cmd->arg[2]           = (uint64_t)ph;
    out_cmd->arg[3]           = (uint64_t)enc_flags;
    out_cmd->arg[4]           = file_bytes;
    return Q4_OK;
}

int q4_vis_encode_rgb_with_transport(const char *q4v_path,
                                     const uint8_t *rgb, uint32_t w, uint32_t h,
                                     const q4_vis_encode_opts_t *opts,
                                     const q4_vis_npu_transport_t *transport,
                                     q4_vis_emb_t *out) {
    if (!q4v_path || !rgb || !out) return -1;
    memset(out, 0, sizeof(*out));

    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    const uint64_t t0_ns = q4_now_ns();
    const bool tr_valid = (transport != NULL &&
                           transport->map_vision != NULL &&
                           transport->submit_vit != NULL &&
                           transport->unmap_vision != NULL);

    /* Lightweight 4 KiB header peek for AUTO dispatch avoids double full-file validation! */
    uint32_t peek_dtype = Q4_VDT_Q8_0;
    if (!o.cpu_ref_mode && tr_valid && o.backend == Q4_VIS_BACKEND_AUTO) {
        int pfd = open(q4v_path, O_RDONLY);
        if (pfd < 0) return -1;
        q4_vis_header_t phdr;
        ssize_t pr = pread(pfd, &phdr, sizeof(phdr), 0);
        close(pfd);
        if (pr != (ssize_t)sizeof(phdr) || phdr.magic != Q4_VIS_MAGIC) return -1;
        peek_dtype = phdr.default_dtype;
    }

    const bool try_npu = !o.cpu_ref_mode &&
                         q4_vis_should_try_npu(o.backend, tr_valid, peek_dtype);
    if (!try_npu) {
        if (o.backend == Q4_VIS_BACKEND_NPU && (o.verbose || !o.cpu_ref_mode)) {
            fprintf(stderr, "[q4-npu] vision: NPU backend unavailable; falling back to Oryon cpu\n");
        }
        q4_vis_encode_opts_t fb = o;
        if (fb.backend == Q4_VIS_BACKEND_NPU) fb.backend = Q4_VIS_BACKEND_CPU;
        return q4_vis_encode_rgb(q4v_path, rgb, w, h, &fb, out);
    }

    q4_vis_patches_t vp;
    if (q4_vis_prepare_still_patches(q4v_path, rgb, w, h, &o, &vp) != 0) {
        return -1;
    }
    const size_t patches_bytes = (size_t)vp.n_patches * (size_t)vp.patch_dim * sizeof(float);
    const size_t out_emb_bytes = (size_t)vp.n_tokens * (size_t)vp.hdr.out_hidden_size * sizeof(float);
    float *y_out = (float *)malloc(out_emb_bytes);
    if (!y_out) {
        q4_vis_patches_free(&vp);
        return -1;
    }
    const uint64_t t_prep1 = q4_now_ns();

    uint32_t w_rgn = 0u;
    uint64_t w_va = 0ULL, p_va = 0ULL, e_va = 0ULL;
    q4_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    const uint64_t t_map0 = t_prep1;
    int32_t eff_st = (int32_t)transport->map_vision(transport->ctx, q4v_path, vp.hdr.file_bytes,
                                                    vp.patches, patches_bytes, out_emb_bytes,
                                                    &w_rgn, &w_va, &p_va, &e_va);
    const uint64_t t_map1 = q4_now_ns();

    uint64_t t_sub0 = t_map1, t_sub1 = t_map1;
    if (eff_st == Q4_OK) {
        const uint32_t enc_flags = o.merger_gelu_tanh ? Q4_VIS_ENC_FLAG_GELU_TANH
                                                      : Q4_VIS_ENC_FLAG_STILL;
        q4_cmd_t cmd;
        eff_st = (int32_t)q4_vis_build_npu_cmd(1ULL, vp.n_patches, vp.pw, vp.ph, enc_flags,
                                               vp.hdr.file_bytes, p_va, e_va, w_va, w_rgn,
                                               o.dsp_ref_c, &cmd);
        if (eff_st == Q4_OK) {
            t_sub0 = q4_now_ns();
            int src = transport->submit_vit(transport->ctx, &cmd, y_out, out_emb_bytes, &cpl);
            t_sub1 = q4_now_ns();
            eff_st = (src != Q4_OK) ? (int32_t)src : cpl.status;
            if (eff_st == Q4_OK && cpl.n_out != 0u && cpl.n_out != vp.n_tokens) {
                eff_st = Q4_ERR_INTERNAL;
            }
        }
    }

    /* STRICT 0 B RESIDUAL VISION RAM INVARIANT: ALWAYS unregister + unmap + free BEFORE exit/fallback! */
    const uint64_t t_unmap0 = q4_now_ns();
    transport->unmap_vision(transport->ctx);
    const uint64_t t_unmap1 = q4_now_ns();
    free(vp.patches);
    vp.patches = NULL;

    if (eff_st == Q4_OK) {
        const double total_ms  = (double)(q4_now_ns() - t0_ns) * 1e-6;
        const double prep_ms   = (double)(t_prep1 - t0_ns) * 1e-6;
        const double map_ms    = (double)(t_map1 - t_map0) * 1e-6;
        const double submit_ms = (double)(t_sub1 - t_sub0) * 1e-6;
        const double dsp_ms    = (double)cpl.dsp_time_us * 1e-3;
        const double unmap_ms  = (double)(t_unmap1 - t_unmap0) * 1e-6;
        out->data      = y_out;
        out->n_tokens  = vp.n_tokens;
        out->grid_t    = 1u;
        out->grid_y    = vp.ny;
        out->grid_x    = vp.nx;
        out->out_dim   = vp.hdr.out_hidden_size;
        out->src_w     = w;
        out->src_h     = h;
        out->resized_w = vp.resized_w;
        out->resized_h = vp.resized_h;
        out->encode_ms = total_ms;
        snprintf(out->backend_used, sizeof(out->backend_used), "%s",
                 o.dsp_ref_c ? "npu-refc" : "npu-hmx");
        if (o.verbose) {
            fprintf(stderr,
                    "[q4-npu] vision: %ux%u -> %ux%u (grid %ux%u, %u toks, %uD) "
                    "backend=%s total=%.1f ms (prep=%.1f map=%.1f submit=%.1f dsp=%.1f unmap=%.1f ms)\n",
                    w, h, vp.resized_w, vp.resized_h, vp.ny, vp.nx,
                    vp.n_tokens, vp.hdr.out_hidden_size, out->backend_used,
                    total_ms, prep_ms, map_ms, submit_ms, dsp_ms, unmap_ms);
            if (cpl.out_val[1] != 0ULL) {
                const uint32_t lin_us  = (uint32_t)(cpl.out_val[1] >> 32);
                const uint32_t attn_us = (uint32_t)(cpl.out_val[1] & 0xFFFFFFFFULL);
                const uint32_t pipe_us = (uint32_t)(cpl.out_val[2] >> 32);
                const uint32_t act_us  = (uint32_t)(cpl.out_val[2] & 0xFFFFFFFFULL);
                const uint32_t lgr_us  = (uint32_t)(cpl.out_val[3] >> 32);
                const uint32_t pp_us   = (uint32_t)(cpl.out_val[3] & 0xFFFFFFFFULL);
                fprintf(stderr,
                        "[q4-npu] vision_dsp: [lin=%.1f ms, attn=%.1f ms, act=%.1f ms, "
                        "pipe=%.1f ms, lgr=%.1f ms, pp=%.1f ms]\n",
                        (double)lin_us * 1e-3, (double)attn_us * 1e-3,
                        (double)act_us * 1e-3, (double)pipe_us * 1e-3,
                        (double)lgr_us * 1e-3, (double)pp_us * 1e-3);
            }
        }
        return 0;
    }

    free(y_out);
    if (q4_vis_status_allows_cpu_fallback(eff_st)) {
        if (o.verbose || o.backend == Q4_VIS_BACKEND_NPU) {
            fprintf(stderr,
                    "[q4-npu] vision: NPU Q4_OP_VISION_VIT_ENCODE status=%d; "
                    "falling back cleanly to Oryon cpu\n",
                    (int)eff_st);
        }
        q4_vis_encode_opts_t fb = o;
        fb.backend = Q4_VIS_BACKEND_CPU;
        return q4_vis_encode_rgb(q4v_path, rgb, w, h, &fb, out);
    }
    fprintf(stderr, "[q4-npu] ERROR: NPU Q4_OP_VISION_VIT_ENCODE failed (status=%d)\n", (int)eff_st);
    return -1;
}

int q4_vis_encode_video_frames_with_transport(const char *q4v_path,
                                              const q4_vis_image_t *frames,
                                              uint32_t n_frames,
                                              const q4_vis_encode_opts_t *opts,
                                              const q4_vis_npu_transport_t *transport,
                                              q4_vis_emb_t *out) {
    if (!q4v_path || !frames || n_frames == 0u || !out) return -1;
    memset(out, 0, sizeof(*out));

    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    const uint64_t t0_ns = q4_now_ns();
    const bool tr_valid = (transport != NULL &&
                           transport->map_vision != NULL &&
                           transport->submit_vit != NULL &&
                           transport->unmap_vision != NULL);

    uint32_t peek_dtype = Q4_VDT_Q8_0;
    if (!o.cpu_ref_mode && tr_valid && o.backend == Q4_VIS_BACKEND_AUTO) {
        int pfd = open(q4v_path, O_RDONLY);
        if (pfd < 0) return -1;
        q4_vis_header_t phdr;
        ssize_t pr = pread(pfd, &phdr, sizeof(phdr), 0);
        close(pfd);
        if (pr != (ssize_t)sizeof(phdr) || phdr.magic != Q4_VIS_MAGIC) return -1;
        peek_dtype = phdr.default_dtype;
    }

    const bool try_npu = !o.cpu_ref_mode &&
                         q4_vis_should_try_npu(o.backend, tr_valid, peek_dtype);
    if (!try_npu) {
        if (o.backend == Q4_VIS_BACKEND_NPU && (o.verbose || !o.cpu_ref_mode)) {
            fprintf(stderr, "[q4-npu] video: NPU backend unavailable; falling back to Oryon cpu\n");
        }
        q4_vis_encode_opts_t fb = o;
        if (fb.backend == Q4_VIS_BACKEND_NPU) fb.backend = Q4_VIS_BACKEND_CPU;
        return q4_vis_encode_video_frames(q4v_path, frames, n_frames, &fb, out);
    }

    q4_vis_patches_t vp;
    if (q4_vis_prepare_video_patches(q4v_path, frames, n_frames, &o, &vp) != 0) {
        return -1;
    }

    const uint32_t N_sp = vp.pw * vp.ph;
    const uint32_t M_sp = vp.nx * vp.ny;
    const uint32_t nt   = vp.grid_t ? vp.grid_t : 1u;
    uint32_t nt_chunk = (N_sp > 0u) ? (4096u / N_sp) : 1u;
    if (nt_chunk == 0u) nt_chunk = 1u;
    if (o.video_max_chunk_nt > 0u && o.video_max_chunk_nt < nt_chunk) {
        nt_chunk = o.video_max_chunk_nt;
    }
    if (nt_chunk > nt) nt_chunk = nt;
    const uint32_t n_chunks = (nt + nt_chunk - 1u) / nt_chunk;

    const size_t total_emb_bytes = (size_t)vp.n_tokens * (size_t)vp.hdr.out_hidden_size * sizeof(float);
    float *y_out = (float *)malloc(total_emb_bytes);
    if (!y_out) {
        q4_vis_patches_free(&vp);
        return -1;
    }

    const size_t max_chunk_patches_bytes = (size_t)nt_chunk * (size_t)N_sp * (size_t)vp.patch_dim * sizeof(float);
    const size_t max_chunk_emb_bytes     = (size_t)nt_chunk * (size_t)M_sp * (size_t)vp.hdr.out_hidden_size * sizeof(float);
    const uint64_t t_prep1 = q4_now_ns();
    const uint32_t enc_flags = Q4_VIS_ENC_FLAG_VIDEO |
                               (o.merger_gelu_tanh ? Q4_VIS_ENC_FLAG_GELU_TANH : 0u);

    uint64_t total_dsp_us = 0ULL;
    int32_t eff_st = Q4_OK;

    if (n_chunks == 1u || transport->load_patches != NULL) {
        /* Single-map multi-chunk NPU execution: map .q4v ONCE, stream chunks via <=32 MiB vis_io! */
        uint32_t w_rgn = 0u;
        uint64_t w_va = 0ULL, p_va = 0ULL, e_va = 0ULL;
        const float *init_patches = (n_chunks == 1u && transport->load_patches == NULL) ? vp.patches : NULL;
        eff_st = (int32_t)transport->map_vision(transport->ctx, q4v_path, vp.hdr.file_bytes,
                                                init_patches, max_chunk_patches_bytes,
                                                max_chunk_emb_bytes,
                                                &w_rgn, &w_va, &p_va, &e_va);
        for (uint32_t c = 0u; c < n_chunks && eff_st == Q4_OK; c++) {
            const uint32_t ti0 = c * nt_chunk;
            const uint32_t tc  = (ti0 + nt_chunk <= nt) ? nt_chunk : (nt - ti0);
            const uint32_t nc_patches = tc * N_sp;
            const uint32_t nc_tokens  = tc * M_sp;
            const size_t c_pbytes = (size_t)nc_patches * (size_t)vp.patch_dim * sizeof(float);
            const size_t c_ebytes = (size_t)nc_tokens * (size_t)vp.hdr.out_hidden_size * sizeof(float);
            const float *src_p = vp.patches + (size_t)ti0 * (size_t)N_sp * (size_t)vp.patch_dim;
            float *dst_e = y_out + (size_t)ti0 * (size_t)M_sp * (size_t)vp.hdr.out_hidden_size;

            if (transport->load_patches != NULL) {
                eff_st = (int32_t)transport->load_patches(transport->ctx, src_p, c_pbytes);
            }
            if (eff_st == Q4_OK) {
                q4_cmd_t cmd;
                eff_st = (int32_t)q4_vis_build_npu_cmd((uint64_t)(c + 1u), nc_patches,
                                                       vp.pw, vp.ph, enc_flags,
                                                       vp.hdr.file_bytes, p_va, e_va,
                                                       w_va, w_rgn, o.dsp_ref_c, &cmd);
                if (eff_st == Q4_OK) {
                    q4_cpl_t cpl;
                    memset(&cpl, 0, sizeof(cpl));
                    int src = transport->submit_vit(transport->ctx, &cmd, dst_e, c_ebytes, &cpl);
                    eff_st = (src != Q4_OK) ? (int32_t)src : cpl.status;
                    if (eff_st == Q4_OK && cpl.n_out != 0u && cpl.n_out != nc_tokens) {
                        eff_st = Q4_ERR_INTERNAL;
                    }
                    total_dsp_us += cpl.dsp_time_us;
                }
            }
        }
        /* STRICT 0 B RESIDUAL VISION RAM INVARIANT */
        transport->unmap_vision(transport->ctx);
    } else {
        /* Fallback for legacy 4-callback transports without load_patches */
        for (uint32_t c = 0u; c < n_chunks && eff_st == Q4_OK; c++) {
            const uint32_t ti0 = c * nt_chunk;
            const uint32_t tc  = (ti0 + nt_chunk <= nt) ? nt_chunk : (nt - ti0);
            const uint32_t nc_patches = tc * N_sp;
            const uint32_t nc_tokens  = tc * M_sp;
            const size_t c_pbytes = (size_t)nc_patches * (size_t)vp.patch_dim * sizeof(float);
            const size_t c_ebytes = (size_t)nc_tokens * (size_t)vp.hdr.out_hidden_size * sizeof(float);
            const float *src_p = vp.patches + (size_t)ti0 * (size_t)N_sp * (size_t)vp.patch_dim;
            float *dst_e = y_out + (size_t)ti0 * (size_t)M_sp * (size_t)vp.hdr.out_hidden_size;

            uint32_t w_rgn = 0u;
            uint64_t w_va = 0ULL, p_va = 0ULL, e_va = 0ULL;
            eff_st = (int32_t)transport->map_vision(transport->ctx, q4v_path, vp.hdr.file_bytes,
                                                    src_p, c_pbytes, c_ebytes,
                                                    &w_rgn, &w_va, &p_va, &e_va);
            if (eff_st == Q4_OK) {
                q4_cmd_t cmd;
                eff_st = (int32_t)q4_vis_build_npu_cmd((uint64_t)(c + 1u), nc_patches,
                                                       vp.pw, vp.ph, enc_flags,
                                                       vp.hdr.file_bytes, p_va, e_va,
                                                       w_va, w_rgn, o.dsp_ref_c, &cmd);
                if (eff_st == Q4_OK) {
                    q4_cpl_t cpl;
                    memset(&cpl, 0, sizeof(cpl));
                    int src = transport->submit_vit(transport->ctx, &cmd, dst_e, c_ebytes, &cpl);
                    eff_st = (src != Q4_OK) ? (int32_t)src : cpl.status;
                    if (eff_st == Q4_OK && cpl.n_out != 0u && cpl.n_out != nc_tokens) {
                        eff_st = Q4_ERR_INTERNAL;
                    }
                    total_dsp_us += cpl.dsp_time_us;
                }
            }
            transport->unmap_vision(transport->ctx);
        }
    }

    free(vp.patches);
    vp.patches = NULL;

    if (eff_st == Q4_OK) {
        const double total_ms = (double)(q4_now_ns() - t0_ns) * 1e-6;
        const double prep_ms  = (double)(t_prep1 - t0_ns) * 1e-6;
        out->data      = y_out;
        out->n_tokens  = vp.n_tokens;
        out->grid_t    = nt;
        out->grid_y    = vp.ny;
        out->grid_x    = vp.nx;
        out->out_dim   = vp.hdr.out_hidden_size;
        out->src_w     = vp.src_w;
        out->src_h     = vp.src_h;
        out->resized_w = vp.resized_w;
        out->resized_h = vp.resized_h;
        out->encode_ms = total_ms;
        snprintf(out->backend_used, sizeof(out->backend_used), "%s",
                 o.dsp_ref_c ? "npu-refc" : "npu-hmx");
        if (o.verbose) {
            fprintf(stderr,
                    "[q4-npu] video: %u frames (%ux%u -> %ux%u, grid %ux%ux%u, %u toks, %u chunks) "
                    "backend=%s total=%.1f ms (prep=%.1f dsp=%.1f ms)\n",
                    n_frames, vp.src_w, vp.src_h, vp.resized_w, vp.resized_h,
                    nt, vp.ny, vp.nx, vp.n_tokens, n_chunks,
                    out->backend_used, total_ms, prep_ms, (double)total_dsp_us * 1e-3);
        }
        return 0;
    }

    free(y_out);
    if (q4_vis_status_allows_cpu_fallback(eff_st)) {
        if (o.verbose || o.backend == Q4_VIS_BACKEND_NPU) {
            fprintf(stderr,
                    "[q4-npu] video: NPU Q4_OP_VISION_VIT_ENCODE status=%d; "
                    "falling back cleanly to Oryon cpu\n",
                    (int)eff_st);
        }
        q4_vis_encode_opts_t fb = o;
        fb.backend = Q4_VIS_BACKEND_CPU;
        return q4_vis_encode_video_frames(q4v_path, frames, n_frames, &fb, out);
    }
    fprintf(stderr, "[q4-npu] ERROR: NPU video Q4_OP_VISION_VIT_ENCODE failed (status=%d)\n", (int)eff_st);
    return -1;
}

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
#ifndef FASTRPC_MAP_FD_EXTENDED
#  define FASTRPC_MAP_FD_EXTENDED 17
#endif
#ifndef FASTRPC_MAP_FD_DELAYED_EXTENDED
#  define FASTRPC_MAP_FD_DELAYED_EXTENDED 18
#endif

typedef struct and_vis_npu_ctx {
    q4_engine_t    *eng;          /* NULL in standalone --vision-dump-emb mode */
    bool            verbose;
    bool            no_dmabuf_sync;

    /* Minimal standalone DSP session (ONLY when eng == NULL) */
    remote_handle64 dsp_h;
    bool            dsp_open;
    bool            sess_init;
    q4_ipc_ring_t  *ring;
    int32_t         ring_fd;
    uint64_t        ring_dva;
    bool            ring_mapped;
    bool            ring_va_mapped;

    /* Transient Q4_RGN_VISION_WEIGHTS (.q4v) DMA-BUF */
    uint8_t        *w_ptr;
    size_t          w_sz;
    int32_t         w_fd;
    uint64_t        w_dva;
    bool            w_mapped;
    bool            w_va_mapped;
    bool            w_ext40;
    bool            w_reg;
    uint32_t        w_rgn;

    /* Transient 32-bit vis_io (patches + out_emb) DMA-BUF */
    uint8_t        *io_ptr;
    size_t          io_sz;
    size_t          out_off;
    int32_t         io_fd;
    uint64_t        io_dva;
    bool            io_borrowed;  /* #402: reuses eng->t1_staging_chunk / io_scratch (0 extra 32b VA!) */
    bool            io_mapped;
    bool            io_va_mapped;
    bool            io_reg;
    uint32_t        io_rgn;

    uint32_t        saved_n_regions;
    bool            n_regions_modified;
    uint64_t        standalone_seq;
} and_vis_npu_ctx_t;

static int and_vis_submit_cmd(and_vis_npu_ctx_t *c, const q4_cmd_t *cmd,
                              q4_cpl_t *cpl, uint64_t timeout_ms) {
    if (c->eng != NULL) {
        return eng_ring_submit(c->eng, cmd, cpl, timeout_ms);
    }
    if (!c->dsp_open || !c->ring || !c->sess_init) {
        if (cpl) { memset(cpl, 0, sizeof(*cpl)); cpl->status = Q4_ERR_NOT_INIT; }
        return Q4_ERR_NOT_INIT;
    }
    /* Execute 1 command synchronously via q4_dsp_run_ring_loop(..., max_cmds=1) so
     * cpl->status (e.g. Q4_ERR_BAD_OPCODE / HMX_LOCK / UNSUPPORTED_QT) is ALWAYS
     * delivered verbatim in DMA-BUF memory even on non-zero DSP command status
     * (unlike q4_dsp_submit_sync where FastRPC may skip rout copy on AEE_EFAILED). */
    q4_ipc_ring_t *r = c->ring;
    uint64_t head = __atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE);
    uint32_t cidx = (uint32_t)(head & Q4_IPC_RING_MASK);
    q4_cmd_t local_cmd = *cmd;
    local_cmd.seq = ++c->standalone_seq;
    r->cmds[cidx] = local_cmd;
    q4_arm64_dsb_osh();
    __atomic_store_n(&r->cmd_head, head + 1ULL, __ATOMIC_RELEASE);
    q4_arm64_dsb_osh();

    uint64 done = 0ULL, pcyc = 0ULL;
    int rpc_rc = q4_dsp_run_ring_loop(c->dsp_h, 0u, 1u, &done, &pcyc);
    q4_arm64_dsb_osh();
    uint64_t cpl_h = __atomic_load_n(&r->cpl_head, __ATOMIC_ACQUIRE);
    uint64_t cpl_t = __atomic_load_n(&r->cpl_tail, __ATOMIC_ACQUIRE);
    if (cpl_h > cpl_t) {
        q4_cpl_t got = r->cpls[(uint32_t)(cpl_t & Q4_IPC_RING_MASK)];
        __atomic_store_n(&r->cpl_tail, cpl_t + 1ULL, __ATOMIC_RELEASE);
        q4_arm64_dsb_osh();
        if (cpl) *cpl = got;
        return got.status;
    }
    if (cpl) {
        memset(cpl, 0, sizeof(*cpl));
        cpl->seq    = local_cmd.seq;
        cpl->opcode = local_cmd.opcode;
        cpl->status = (rpc_rc != 0) ? Q4_ERR_INTERNAL : Q4_ERR_TIMEOUT;
    }
    return (rpc_rc != 0) ? Q4_ERR_INTERNAL : Q4_ERR_TIMEOUT;
}

static void and_vis_unmap_cb(void *vctx) {
    and_vis_npu_ctx_t *c = (and_vis_npu_ctx_t *)vctx;
    if (!c) return;
    const bool is_standalone = (c->eng == NULL);
    remote_handle64 h = is_standalone ? c->dsp_h    : c->eng->dsp_h;
    bool h_ok         = is_standalone ? c->dsp_open : c->eng->dsp_open;
    q4_ipc_ring_t *r  = is_standalone ? c->ring     : c->eng->ring;

    double shutdown_ms = 0.0, unreg_ms = 0.0;
    double unmap_io_ms = 0.0, unmap_w_ms = 0.0, unmap_ring_ms = 0.0, close_ms = 0.0;
    int sd_rc = 0, cl_rc = 0;
    int io_va_rc = 0, io_mun_rc = 0, w_va_rc = 0, w_mun_rc = 0, r_va_rc = 0, r_mun_rc = 0;
    int32_t io_va_urc = 0, w_va_urc = 0, r_va_urc = 0;

    if (is_standalone) {
        /* #389: Match battle-tested q4_engine_close ordering for standalone --vision-dump-emb:
         * 1. q4_dsp_shutdown_session FIRST (stops worker pool + HMX queue & wipes s->regions,
         *    avoiding 2 redundant Q4_OP_REGISTER_MEM clear ring-loops);
         * 2. unmap_fd_va + fastrpc_munmap + rpcmem_free for io, w, and ring;
         * 3. q4_dsp_close last! */
        if (c->sess_init && c->dsp_open) {
            const uint64_t ts0 = q4_now_ns();
            if (c->ring) {
                __atomic_store_n(&c->ring->shutdown_req, 1u, __ATOMIC_RELEASE);
                q4_arm64_dsb_osh();
            }
            sd_rc = q4_dsp_shutdown_session(c->dsp_h);
            c->sess_init = false;
            shutdown_ms = (double)(q4_now_ns() - ts0) * 1e-6;
        }
        c->w_reg = false;
        c->io_reg = false;
        c->n_regions_modified = false;
    } else {
        /* Live attached LLM session: unregister transient vision regions while keeping engine alive */
        const uint64_t tu0 = q4_now_ns();
        if (c->w_reg && h_ok) {
            if (r && c->w_rgn < Q4_MAX_MEM_REGIONS) {
                memset(&r->regions[c->w_rgn], 0, sizeof(r->regions[c->w_rgn]));
                r->regions[c->w_rgn].dmabuf_fd = -1;
                q4_arm64_dsb_osh();
                q4_cmd_t rc_cmd; q4_cpl_t rc_cpl;
                memset(&rc_cmd, 0, sizeof(rc_cmd)); memset(&rc_cpl, 0, sizeof(rc_cpl));
                rc_cmd.opcode    = Q4_OP_REGISTER_MEM;
                rc_cmd.region_id = c->w_rgn;
                (void)and_vis_submit_cmd(c, &rc_cmd, &rc_cpl, 2000u);
            }
            (void)q4_dsp_unregister_slab(h, c->w_rgn);
            c->w_reg = false;
        }
        if (c->io_reg && h_ok) {
            if (r && c->io_rgn < Q4_MAX_MEM_REGIONS) {
                memset(&r->regions[c->io_rgn], 0, sizeof(r->regions[c->io_rgn]));
                r->regions[c->io_rgn].dmabuf_fd = -1;
                q4_arm64_dsb_osh();
                q4_cmd_t rc_cmd; q4_cpl_t rc_cpl;
                memset(&rc_cmd, 0, sizeof(rc_cmd)); memset(&rc_cpl, 0, sizeof(rc_cpl));
                rc_cmd.opcode    = Q4_OP_REGISTER_MEM;
                rc_cmd.region_id = c->io_rgn;
                (void)and_vis_submit_cmd(c, &rc_cmd, &rc_cpl, 2000u);
            }
            (void)q4_dsp_unregister_slab(h, c->io_rgn);
            c->io_reg = false;
        }
        if (c->n_regions_modified && r) {
            r->n_regions = c->saved_n_regions;
            q4_arm64_dsb_osh();
            c->n_regions_modified = false;
        }
        unreg_ms = (double)(q4_now_ns() - tu0) * 1e-6;
    }

    {
        const uint64_t tio0 = q4_now_ns();
        if (c->io_borrowed) {
            c->io_ptr      = NULL;
            c->io_fd       = -1;
            c->io_sz       = 0u;
            c->io_dva      = 0ULL;
            c->io_borrowed = false;
        } else {
            if (c->io_va_mapped && h_ok && c->io_fd >= 0) {
                io_va_rc = q4_dsp_unmap_fd_va(h, c->io_fd, &io_va_urc);
                c->io_va_mapped = false;
            }
            if (c->io_mapped && c->io_ptr && c->io_fd >= 0) {
                io_mun_rc = fastrpc_munmap(CDSP_DOMAIN_ID, c->io_fd, c->io_ptr, c->io_sz);
                c->io_mapped = false;
            }
            if (c->io_ptr) { rpcmem_free(c->io_ptr); c->io_ptr = NULL; }
            c->io_fd = -1; c->io_sz = 0u; c->io_dva = 0ULL;
        }
        unmap_io_ms = (double)(q4_now_ns() - tio0) * 1e-6;
    }

    {
        const uint64_t tw0 = q4_now_ns();
        if (c->w_va_mapped && h_ok && c->w_fd >= 0) {
            w_va_rc = q4_dsp_unmap_fd_va(h, c->w_fd, &w_va_urc);
            c->w_va_mapped = false;
        }
        if (c->w_mapped && c->w_ptr && c->w_fd >= 0) {
            w_mun_rc = fastrpc_munmap(CDSP_DOMAIN_ID, c->w_fd, c->w_ptr, c->w_sz);
            c->w_mapped = false;
        }
        if (c->w_ptr) { rpcmem_free(c->w_ptr); c->w_ptr = NULL; }
        c->w_fd = -1; c->w_sz = 0u; c->w_dva = 0ULL;
        unmap_w_ms = (double)(q4_now_ns() - tw0) * 1e-6;
    }

    if (is_standalone) {
        {
            const uint64_t tr0 = q4_now_ns();
            if (c->ring_va_mapped && c->dsp_open && c->ring_fd >= 0) {
                r_va_rc = q4_dsp_unmap_fd_va(c->dsp_h, c->ring_fd, &r_va_urc);
                c->ring_va_mapped = false;
            }
            if (c->ring_mapped && c->ring && c->ring_fd >= 0) {
                r_mun_rc = fastrpc_munmap(CDSP_DOMAIN_ID, c->ring_fd, c->ring, 65536u);
                c->ring_mapped = false;
            }
            if (c->ring) { rpcmem_free(c->ring); c->ring = NULL; }
            c->ring_fd = -1; c->ring_dva = 0ULL;
            unmap_ring_ms = (double)(q4_now_ns() - tr0) * 1e-6;
        }
        if (c->dsp_open) {
            const uint64_t tc0 = q4_now_ns();
            cl_rc = q4_dsp_close(c->dsp_h);
            c->dsp_open = false;
            close_ms = (double)(q4_now_ns() - tc0) * 1e-6;
        }
    }

    const bool slow_teardown = (shutdown_ms > 100.0 || unreg_ms > 100.0 ||
                                unmap_io_ms > 100.0 || unmap_w_ms > 100.0 ||
                                unmap_ring_ms > 100.0 || close_ms > 100.0);
    if (c->verbose || slow_teardown) {
        fprintf(stderr,
                "[q4-npu] vision_unmap(%s): shutdown=%.1f ms(rc=0x%x) unreg=%.1f ms "
                "unmap_io=%.1f ms(va=0x%x/%d mun=0x%x) unmap_w=%.1f ms(va=0x%x/%d mun=0x%x) "
                "unmap_ring=%.1f ms(va=0x%x/%d mun=0x%x) close=%.1f ms(rc=0x%x)\n",
                is_standalone ? "standalone" : "attached",
                shutdown_ms, (unsigned)sd_rc, unreg_ms,
                unmap_io_ms, (unsigned)io_va_rc, (int)io_va_urc, (unsigned)io_mun_rc,
                unmap_w_ms, (unsigned)w_va_rc, (int)w_va_urc, (unsigned)w_mun_rc,
                unmap_ring_ms, (unsigned)r_va_rc, (int)r_va_urc, (unsigned)r_mun_rc,
                close_ms, (unsigned)cl_rc);
    }
}

static int and_vis_open_standalone(and_vis_npu_ctx_t *c) {
#if defined(Q4_ANDROID_APK_DLOPEN)
    if (!q4_fastrpc_dl_available()) return Q4_ERR_NOT_INIT;
#endif
    struct remote_rpc_control_unsigned_module um;
    memset(&um, 0, sizeof(um));
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));

    const char *uri = q4_dsp_URI "&_dom=cdsp";
    if (q4_dsp_open(uri, &c->dsp_h) != 0) return Q4_ERR_NOT_INIT;
    c->dsp_open = true;

    uint32_t abi = 0, hwt = 0, hvx = 0, hmx = 0, vtcm = 0, clk = 0;
    int32_t pwr_rc = -1, hmx_rc = -1;
    (void)q4_dsp_get_caps(c->dsp_h, &abi, &hwt, &hvx, &hmx, &vtcm, &clk, &pwr_rc, &hmx_rc);

    void *rp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 65536u);
    if (!rp) return Q4_ERR_OOM_VTCM;
    memset(rp, 0, 65536u);
    c->ring    = (q4_ipc_ring_t *)rp;
    c->ring_fd = rpcmem_to_fd(rp);
    c->ring->magic             = Q4_IPC_MAGIC;
    c->ring->abi_version       = Q4_IPC_ABI_VERSION;
    c->ring->ring_bytes        = (uint32_t)sizeof(q4_ipc_ring_t);
    c->ring->ring_cap                = Q4_IPC_RING_CAP;
    c->ring->doorbell_mode           = Q4_DOORBELL_ADAPTIVE;
    c->ring->spin_iters_before_yield = 50000u;
    c->ring->requested_threads       = hvx ? hvx : 8u;

    if (fastrpc_mmap(CDSP_DOMAIN_ID, c->ring_fd, rp, 0, 65536u, FASTRPC_MAP_FD) != 0) {
        return Q4_ERR_NOT_INIT;
    }
    c->ring_mapped = true;

    int32_t mrc = -1; uint64 r_dva = 0ULL, r_dpa = 0ULL;
    if (q4_dsp_map_fd_va(c->dsp_h, c->ring_fd, &mrc, &r_dva, &r_dpa) != 0 || mrc != 0 || r_dva == 0ULL) {
        return Q4_ERR_NOT_INIT;
    }
    c->ring_dva       = r_dva;
    c->ring_va_mapped = true;
    q4_arm64_dsb_osh();

    uint32_t act_w = 0u;
    if (q4_dsp_init_session(c->dsp_h, c->ring_dva, 65536u, c->ring->requested_threads, 0u, &act_w) != 0) {
        return Q4_ERR_NOT_INIT;
    }
    c->sess_init = true;
    return Q4_OK;
}

static int and_vis_map_cb(void *vctx, const char *q4v_path, uint64_t file_bytes,
                          const float *patches, size_t patches_bytes,
                          size_t out_emb_bytes,
                          uint32_t *out_rgn_id, uint64_t *out_weights_va,
                          uint64_t *out_patches_va, uint64_t *out_emb_va) {
    and_vis_npu_ctx_t *c = (and_vis_npu_ctx_t *)vctx;
    if (!c || !q4v_path || file_bytes == 0ULL || patches_bytes == 0u) return Q4_ERR_INVALID_ARG;

    const uint64_t t_open0 = q4_now_ns();
    c->out_off = (size_t)q4_align_up_u64((uint64_t)patches_bytes, 128ULL);
    c->io_sz   = (size_t)q4_align_up_u64((uint64_t)c->out_off + (uint64_t)out_emb_bytes, 4096ULL);
    const char *io_src_tag = "rpcmem";
    if (c->eng != NULL) {
        if (!c->eng->dsp_ring_active || !c->eng->dsp_open || !c->eng->ring) return Q4_ERR_NOT_INIT;
        if (atomic_load_explicit(&c->eng->power_mode, memory_order_acquire) == 0u) {
            (void)q4_engine_set_power_mode(c->eng, 1u);
        }
        /* #402: Reuse eng's ALREADY-mapped 32-bit T1 staging slab (96 MiB, idle before prefill!)
         * or io_scratch so attached multimodal ViT uses 0 extra 32-bit VA and only 1 region slot! */
        if (c->eng->has_t1_staging && c->eng->t1_staging_chunk.host_ptr &&
            c->eng->t1_staging_chunk.dsp_addr != 0ULL &&
            !q4_va_is_ext40(c->eng->t1_staging_chunk.dsp_addr) &&
            c->io_sz <= c->eng->t1_staging_chunk.size_bytes) {
            c->io_ptr      = c->eng->t1_staging_chunk.host_ptr;
            c->io_dva      = c->eng->t1_staging_chunk.dsp_addr;
            c->io_fd       = c->eng->t1_staging_chunk.dmabuf_fd;
            c->io_borrowed = true;
            io_src_tag     = "t1_staging";
        } else if (c->eng->io_scratch_host && c->eng->io_scratch_dsp != 0ULL &&
                   !q4_va_is_ext40(c->eng->io_scratch_dsp) &&
                   c->io_sz <= c->eng->io_lo.total_bytes) {
            c->io_ptr      = c->eng->io_scratch_host;
            c->io_dva      = c->eng->io_scratch_dsp;
            c->io_fd       = c->eng->io_scratch_fd;
            c->io_borrowed = true;
            io_src_tag     = "io_scratch";
        }
        const uint32_t need_rgns = c->io_borrowed ? 1u : 2u;
        if (c->eng->n_slabs + need_rgns > Q4_MAX_MEM_REGIONS) return Q4_ERR_OOM_VTCM;
        c->w_rgn  = c->eng->n_slabs;
        c->io_rgn = c->io_borrowed ? c->w_rgn : (c->eng->n_slabs + 1u);
    } else {
        int orc = and_vis_open_standalone(c);
        if (orc != Q4_OK) return orc;
        c->w_rgn  = 0u;
        c->io_rgn = 1u;
    }
    const uint64_t t_open1 = q4_now_ns();

    remote_handle64 h = c->eng ? c->eng->dsp_h : c->dsp_h;
    q4_ipc_ring_t  *r = c->eng ? c->eng->ring  : c->ring;
    c->saved_n_regions = r->n_regions;

#ifdef RPCMEM_FLAG_CACHED
    const uint32_t vis_rpc_flags = RPCMEM_FLAG_CACHED;
#else
    const uint32_t vis_rpc_flags = RPCMEM_DEFAULT_FLAGS;
#endif

    /* 1. Lazily allocate & load transient .q4v weights (Q4_RGN_VISION_WEIGHTS = 15)
     *    #411: Align 40-bit extended SMMU slab to 16 MiB (464 MiB exact for 458.1 MiB .q4v,
     *    matching dma40_qos_probe's verified 16 MiB floor) & zero-fill tail cleanly! */
    const uint64_t t_alloc0 = t_open1;
    c->w_sz = (size_t)q4_align_up_u64(file_bytes, 16ULL << 20);
    void *wp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, vis_rpc_flags, c->w_sz);
    if (!wp) return Q4_ERR_OOM_VTCM;
    c->w_ptr = (uint8_t *)wp;
    c->w_fd  = rpcmem_to_fd(wp);
    if (c->w_fd < 0) return Q4_ERR_OOM_VTCM;
    const uint64_t t_alloc1 = q4_now_ns();

    bool w_odirect = false;
    if (q4_load_file_slice_clean_ex(q4v_path, 0ULL, c->w_ptr, (size_t)file_bytes,
                                    c->no_dmabuf_sync ? -1 : c->w_fd, &w_odirect) != 0) {
        return Q4_ERR_MISS_IO_FAIL;
    }
    if (c->w_sz > (size_t)file_bytes) {
        if (!c->no_dmabuf_sync) dmabuf_sync_dir(c->w_fd, false);
        memset(c->w_ptr + (size_t)file_bytes, 0, c->w_sz - (size_t)file_bytes);
        if (!c->no_dmabuf_sync) dmabuf_sync_dir(c->w_fd, true);
    }
    const uint64_t t_read1 = q4_now_ns();

    /* Standalone uses fast 32-bit FASTRPC_MAP_FD first; attached LLM goes straight to 40-bit
     * extended VA (0 B 32-bit VA pressure when T1 is full!) honoring --dma40-wb when set. */
    const bool try_va32_first = (c->eng == NULL);
    if (try_va32_first &&
        fastrpc_mmap(CDSP_DOMAIN_ID, c->w_fd, c->w_ptr, 0, c->w_sz, FASTRPC_MAP_FD) == 0) {
        int32_t mrc = -1; uint64 dva = 0ULL, dpa = 0ULL;
        if (q4_dsp_map_fd_va(h, c->w_fd, &mrc, &dva, &dpa) == 0 && mrc == 0 && dva != 0ULL) {
            c->w_mapped    = true;
            c->w_va_mapped = true;
            c->w_dva       = dva;
            c->w_ext40     = (q4_va_is_ext40(dva) != 0u);
        } else {
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, c->w_fd, c->w_ptr, c->w_sz);
        }
    }
    if (!c->w_va_mapped) {
        const bool pref_delayed = (c->eng != NULL && c->eng->cfg.dma40_wb);
        const int mflags1 = pref_delayed ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_EXTENDED;
        const int mflags2 = pref_delayed ? FASTRPC_MAP_FD_EXTENDED : FASTRPC_MAP_FD_DELAYED_EXTENDED;
        const int fmrc1 = fastrpc_mmap(CDSP_DOMAIN_ID, c->w_fd, c->w_ptr, 0, c->w_sz, mflags1);
        if (fmrc1 != 0) {
            const int fmrc2 = fastrpc_mmap(CDSP_DOMAIN_ID, c->w_fd, c->w_ptr, 0, c->w_sz, mflags2);
            if (fmrc2 != 0) {
                if (c->verbose) {
                    fprintf(stderr,
                            "[q4-npu] vision_map: 40-bit fastrpc_mmap failed "
                            "(sz=%zu fd=%d fmrc1=0x%x[fl=%d] fmrc2=0x%x[fl=%d])\n",
                            c->w_sz, c->w_fd, (unsigned)fmrc1, mflags1, (unsigned)fmrc2, mflags2);
                }
                return Q4_ERR_OOM_VTCM;
            }
        }
        c->w_mapped = true;
        int32_t mrc = -1; uint64 dva = 0ULL, dpa = 0ULL;
        if (q4_dsp_map_fd_va(h, c->w_fd, &mrc, &dva, &dpa) == 0 && mrc == 0 && dva != 0ULL) {
            c->w_va_mapped = true;
            c->w_dva       = dva;
            c->w_ext40     = (q4_va_is_ext40(dva) != 0u);
        } else {
            /* Allow Q4_OP_REGISTER_MEM to map DELAYED_EXTENDED with explicit size_bytes */
            c->w_ext40 = true;
            c->w_dva   = 0ULL;
        }
    }

    const uint32_t w_flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY |
                             (c->w_ext40 ? Q4_RGN_FLAG_EXT_VA40 : 0u);
    q4_mem_region_t *wmr = &r->regions[c->w_rgn];
    memset(wmr, 0, sizeof(*wmr));
    wmr->host_vaddr = (uint64_t)(uintptr_t)c->w_ptr;
    wmr->dsp_vaddr  = c->w_dva;
    wmr->size_bytes = (uint64_t)c->w_sz;
    wmr->dmabuf_fd  = c->w_fd;
    wmr->region_id  = c->w_rgn;
    wmr->kind       = Q4_RGN_VISION_WEIGHTS;
    wmr->flags      = w_flags;
    const uint32_t max_rgn = c->io_borrowed ? c->w_rgn : c->io_rgn;
    if (r->n_regions <= max_rgn) {
        r->n_regions = max_rgn + 1u;
        c->n_regions_modified = true;
    }
    q4_arm64_dsb_osh();

    q4_cmd_t rcmd; q4_cpl_t rcpl;
    memset(&rcmd, 0, sizeof(rcmd)); memset(&rcpl, 0, sizeof(rcpl));
    rcmd.opcode    = Q4_OP_REGISTER_MEM;
    rcmd.region_id = c->w_rgn;
    int reg_st = and_vis_submit_cmd(c, &rcmd, &rcpl, 5000u);
    if (reg_st != Q4_OK) return reg_st;
    if (c->w_dva == 0ULL && rcpl.out_val[0] != 0ULL) {
        c->w_dva       = rcpl.out_val[0];
        c->w_va_mapped = true;
        c->w_ext40     = (q4_va_is_ext40(c->w_dva) != 0u);
    }
    if (c->w_dva == 0ULL) return Q4_ERR_DMA_FAULT;
    (void)q4_dsp_register_slab(h, c->w_rgn, c->w_dva, (uint64_t)c->w_sz, w_flags);
    c->w_reg = true;
    const uint64_t t_wmmap1 = q4_now_ns();

    /* 2. Transient 32-bit vis_io holding patches [N, K_patch] + out_emb [M, 2048] */
    if (c->io_borrowed) {
        if (patches) memcpy(c->io_ptr, patches, patches_bytes);
        memset(c->io_ptr + c->out_off, 0, out_emb_bytes);
        if (!c->no_dmabuf_sync) dmabuf_sync_dir(c->io_fd, true);
    } else {
        void *iop = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, c->io_sz);
        if (!iop) return Q4_ERR_OOM_VTCM;
        c->io_ptr = (uint8_t *)iop;
        c->io_fd  = rpcmem_to_fd(iop);
        if (c->io_fd < 0) return Q4_ERR_OOM_VTCM;
        if (patches) memcpy(c->io_ptr, patches, patches_bytes);
        memset(c->io_ptr + c->out_off, 0, out_emb_bytes);
        if (!c->no_dmabuf_sync) dmabuf_sync_dir(c->io_fd, true);

        if (fastrpc_mmap(CDSP_DOMAIN_ID, c->io_fd, c->io_ptr, 0, c->io_sz, FASTRPC_MAP_FD) != 0) {
            return Q4_ERR_OOM_VTCM;
        }
        c->io_mapped = true;
        int32_t imrc = -1; uint64 idva = 0ULL, idpa = 0ULL;
        if (q4_dsp_map_fd_va(h, c->io_fd, &imrc, &idva, &idpa) != 0 ||
            imrc != 0 || idva == 0ULL || q4_va_is_ext40(idva)) {
            return Q4_ERR_OOM_VTCM;
        }
        c->io_dva       = idva;
        c->io_va_mapped = true;

        q4_mem_region_t *imr = &r->regions[c->io_rgn];
        memset(imr, 0, sizeof(*imr));
        imr->host_vaddr = (uint64_t)(uintptr_t)c->io_ptr;
        imr->dsp_vaddr  = c->io_dva;
        imr->size_bytes = (uint64_t)c->io_sz;
        imr->dmabuf_fd  = c->io_fd;
        imr->region_id  = c->io_rgn;
        imr->kind       = Q4_RGN_IO_SCRATCH;
        imr->flags      = Q4_RGN_FLAG_VALID;
        q4_arm64_dsb_osh();

        memset(&rcmd, 0, sizeof(rcmd)); memset(&rcpl, 0, sizeof(rcpl));
        rcmd.opcode    = Q4_OP_REGISTER_MEM;
        rcmd.region_id = c->io_rgn;
        reg_st = and_vis_submit_cmd(c, &rcmd, &rcpl, 5000u);
        if (reg_st != Q4_OK) return reg_st;
        (void)q4_dsp_register_slab(h, c->io_rgn, c->io_dva, (uint64_t)c->io_sz, Q4_RGN_FLAG_VALID);
        c->io_reg = true;
    }
    const uint64_t t_io1 = q4_now_ns();

    if (c->verbose) {
        fprintf(stderr,
                "[q4-npu] vision_map: rgn=%u %.1f MiB va40=%s o_direct=%s + vis_io %.1f MiB(%s) "
                "(open=%.1f alloc=%.1f read=%.1f mmap=%.1f io=%.1f ms)\n",
                c->w_rgn, (double)c->w_sz / 1048576.0, c->w_ext40 ? "yes" : "no",
                w_odirect ? "on" : "off", (double)c->io_sz / 1048576.0, io_src_tag,
                (double)(t_open1 - t_open0) * 1e-6,
                (double)(t_alloc1 - t_alloc0) * 1e-6,
                (double)(t_read1 - t_alloc1) * 1e-6,
                (double)(t_wmmap1 - t_read1) * 1e-6,
                (double)(t_io1 - t_wmmap1) * 1e-6);
    }
    *out_rgn_id     = c->w_rgn;
    *out_weights_va = c->w_dva;
    *out_patches_va = c->io_dva;
    *out_emb_va     = c->io_dva + (uint64_t)c->out_off;
    return Q4_OK;
}

static int and_vis_load_patches_cb(void *vctx, const float *patches, size_t patches_bytes) {
    and_vis_npu_ctx_t *c = (and_vis_npu_ctx_t *)vctx;
    if (!c || !c->io_ptr || !patches || patches_bytes == 0u || patches_bytes > c->out_off) {
        return Q4_ERR_INVALID_ARG;
    }
    memcpy(c->io_ptr, patches, patches_bytes);
    if (!c->no_dmabuf_sync) dmabuf_sync_dir(c->io_fd, true);
    return Q4_OK;
}

static int and_vis_submit_cb(void *vctx, const q4_cmd_t *cmd, float *out_emb,
                             size_t out_emb_bytes, q4_cpl_t *out_cpl) {
    and_vis_npu_ctx_t *c = (and_vis_npu_ctx_t *)vctx;
    int st = and_vis_submit_cmd(c, cmd, out_cpl, 15000u);
    if (st == Q4_OK && out_cpl->status == Q4_OK) {
        if (!c->no_dmabuf_sync) dmabuf_sync_dir(c->io_fd, false);
        memcpy(out_emb, c->io_ptr + c->out_off, out_emb_bytes);
    }
    return st;
}
#endif /* Android live FastRPC */

#if defined(Q4_USE_DSP_HOST_REF)
extern int q4_vision_vit_encode_ref(const void *q4v_base, size_t q4v_bytes,
                                    const float *patches_in, uint32_t n_patches,
                                    uint32_t pw, uint32_t ph,
                                    uint32_t enc_flags, uint32_t step_flags,
                                    float *emb_out, uint32_t *out_n_tokens)
    __attribute__((weak));

typedef struct href_vis_npu_ctx {
    uint8_t     *w_base;
    size_t       w_bytes;
    const float *patches;
} href_vis_npu_ctx_t;

static int href_vis_map_cb(void *vctx, const char *q4v_path, uint64_t file_bytes,
                           const float *patches, size_t patches_bytes,
                           size_t out_emb_bytes,
                           uint32_t *out_rgn_id, uint64_t *out_weights_va,
                           uint64_t *out_patches_va, uint64_t *out_emb_va) {
    (void)patches_bytes; (void)out_emb_bytes;
    href_vis_npu_ctx_t *c = (href_vis_npu_ctx_t *)vctx;
    if (!q4_vision_vit_encode_ref) return Q4_ERR_BAD_OPCODE;
    int fd = open(q4v_path, O_RDONLY);
    if (fd < 0) return Q4_ERR_MISS_IO_FAIL;
    void *mp = mmap(NULL, (size_t)file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) return Q4_ERR_OOM_VTCM;
    c->w_base       = (uint8_t *)mp;
    c->w_bytes      = (size_t)file_bytes;
    c->patches      = patches;
    *out_rgn_id     = 0u;
    *out_weights_va = (uint64_t)(uintptr_t)c->w_base;
    *out_patches_va = (uint64_t)(uintptr_t)patches;
    *out_emb_va     = 0x1000ULL;
    return Q4_OK;
}

static int href_vis_submit_cb(void *vctx, const q4_cmd_t *cmd, float *out_emb,
                              size_t out_emb_bytes, q4_cpl_t *out_cpl) {
    (void)out_emb_bytes;
    href_vis_npu_ctx_t *c = (href_vis_npu_ctx_t *)vctx;
    memset(out_cpl, 0, sizeof(*out_cpl));
    if (!q4_vision_vit_encode_ref) {
        out_cpl->status = Q4_ERR_BAD_OPCODE;
        return Q4_ERR_BAD_OPCODE;
    }
    uint32_t out_m = 0u;
    const uint64_t t0 = q4_now_ns();
    int rc = q4_vision_vit_encode_ref(c->w_base, c->w_bytes, c->patches,
                                      (uint32_t)cmd->arg[0], (uint32_t)cmd->arg[1],
                                      (uint32_t)cmd->arg[2], (uint32_t)cmd->arg[3],
                                      cmd->flags, out_emb, &out_m);
    out_cpl->status      = rc;
    out_cpl->n_out       = out_m;
    out_cpl->dsp_time_us = (q4_now_ns() - t0) / 1000ULL;
    return rc;
}

static int href_vis_load_patches_cb(void *vctx, const float *patches, size_t patches_bytes) {
    (void)patches_bytes;
    href_vis_npu_ctx_t *c = (href_vis_npu_ctx_t *)vctx;
    if (!c || !patches) return Q4_ERR_INVALID_ARG;
    c->patches = patches;
    return Q4_OK;
}

static void href_vis_unmap_cb(void *vctx) {
    href_vis_npu_ctx_t *c = (href_vis_npu_ctx_t *)vctx;
    if (c && c->w_base) {
#if defined(MADV_DONTNEED)
        (void)madvise(c->w_base, c->w_bytes, MADV_DONTNEED);
#endif
        munmap(c->w_base, c->w_bytes);
        c->w_base  = NULL;
        c->w_bytes = 0u;
    }
}
#endif /* Q4_USE_DSP_HOST_REF */

int q4_engine_encode_vision_rgb(q4_engine_t *eng, const char *q4v_path,
                                const uint8_t *rgb, uint32_t w, uint32_t h,
                                const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out) {
    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else if (eng) q4_engine_vision_opts(eng, &o);
    else q4_vis_encode_opts_default(&o);

    if (eng && eng->cfg.cpu_ref_mode) o.cpu_ref_mode = true;

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (!o.cpu_ref_mode && (eng == NULL || eng->dsp_ring_active)) {
        and_vis_npu_ctx_t actx;
        memset(&actx, 0, sizeof(actx));
        actx.eng            = eng;
        actx.verbose        = o.verbose;
        actx.no_dmabuf_sync = eng ? eng->cfg.no_dmabuf_sync : false;
        actx.ring_fd = actx.w_fd = actx.io_fd = -1;
        q4_vis_npu_transport_t tr = { &actx, and_vis_map_cb, and_vis_submit_cb, and_vis_unmap_cb, and_vis_load_patches_cb };
        return q4_vis_encode_rgb_with_transport(q4v_path, rgb, w, h, &o, &tr, out);
    }
#elif defined(Q4_USE_DSP_HOST_REF)
    if (!o.cpu_ref_mode && q4_vision_vit_encode_ref != NULL) {
        href_vis_npu_ctx_t hctx;
        memset(&hctx, 0, sizeof(hctx));
        q4_vis_npu_transport_t tr = { &hctx, href_vis_map_cb, href_vis_submit_cb, href_vis_unmap_cb, href_vis_load_patches_cb };
        return q4_vis_encode_rgb_with_transport(q4v_path, rgb, w, h, &o, &tr, out);
    }
#else
    (void)eng;
#endif
    return q4_vis_encode_rgb_with_transport(q4v_path, rgb, w, h, &o, NULL, out);
}

int q4_engine_encode_video_frames(q4_engine_t *eng, const char *q4v_path,
                                  const q4_vis_image_t *frames, uint32_t n_frames,
                                  const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out) {
    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else if (eng) q4_engine_vision_opts(eng, &o);
    else q4_vis_encode_opts_default(&o);

    if (eng && eng->cfg.cpu_ref_mode) o.cpu_ref_mode = true;

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (!o.cpu_ref_mode && (eng == NULL || eng->dsp_ring_active)) {
        and_vis_npu_ctx_t actx;
        memset(&actx, 0, sizeof(actx));
        actx.eng            = eng;
        actx.verbose        = o.verbose;
        actx.no_dmabuf_sync = eng ? eng->cfg.no_dmabuf_sync : false;
        actx.ring_fd = actx.w_fd = actx.io_fd = -1;
        q4_vis_npu_transport_t tr = { &actx, and_vis_map_cb, and_vis_submit_cb, and_vis_unmap_cb, and_vis_load_patches_cb };
        return q4_vis_encode_video_frames_with_transport(q4v_path, frames, n_frames, &o, &tr, out);
    }
#elif defined(Q4_USE_DSP_HOST_REF)
    if (!o.cpu_ref_mode && q4_vision_vit_encode_ref != NULL) {
        href_vis_npu_ctx_t hctx;
        memset(&hctx, 0, sizeof(hctx));
        q4_vis_npu_transport_t tr = { &hctx, href_vis_map_cb, href_vis_submit_cb, href_vis_unmap_cb, href_vis_load_patches_cb };
        return q4_vis_encode_video_frames_with_transport(q4v_path, frames, n_frames, &o, &tr, out);
    }
#else
    (void)eng;
#endif
    return q4_vis_encode_video_frames_with_transport(q4v_path, frames, n_frames, &o, NULL, out);
}

int q4_engine_encode_vision_file(q4_engine_t *eng, const char *q4v_path,
                                 const char *img_path,
                                 const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out) {
    q4_vis_image_t img;
    if (q4_vis_decode_file(img_path, &img) != 0) return -1;
    int rc = q4_engine_encode_vision_rgb(eng, q4v_path, img.rgb, img.w, img.h, opts, out);
    q4_vis_image_free(&img);
    return rc;
}

/* ---- #401 Wave-4 §4.2 & #811: Disjoint-Bus 2T Q4E2 Engram Overlap Helpers ---- */
bool q4_ple_k1_should_overlap(double rolling_ple_wait_us) {
    return rolling_ple_wait_us > 120.0;
}

bool q4_ple_verify_should_overlap(double rolling_ple_wait_us) {
    return rolling_ple_wait_us > 150.0;
}

int q4_vis_predict_image_tokens(const char *q4v_path, uint32_t img_w, uint32_t img_h,
                                const q4_vis_encode_opts_t *opts, uint32_t *out_n_tokens) {
    if (!q4v_path || !out_n_tokens || img_w == 0u || img_h == 0u) return -1;
    int fd = open(q4v_path, O_RDONLY);
    if (fd < 0) return -1;
    q4_vis_header_t hdr;
    ssize_t r = pread(fd, &hdr, sizeof(hdr), 0);
    close(fd);
    if (r != (ssize_t)sizeof(hdr) || hdr.magic != Q4_VIS_MAGIC ||
        hdr.patch_size == 0u || hdr.spatial_merge_size != 2u) {
        return -1;
    }
    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    const uint32_t P     = hdr.patch_size;
    const uint32_t align = P * hdr.spatial_merge_size;
    uint32_t min_px = o.override_min_pixels ? o.min_pixels : hdr.img_min_pixels;
    uint32_t max_px = o.max_pixels ? o.max_pixels : Q4_VIS_MOBILE_MAX_PIXELS;
    if (hdr.img_max_pixels > 0u && max_px > hdr.img_max_pixels) max_px = hdr.img_max_pixels;

    uint32_t rw = 0u, rh = 0u;
    if (q4_vis_smart_resize(img_w, img_h, align, min_px, max_px, &rw, &rh) != 0) return -1;
    const uint32_t nx = (rw / P) / 2u;
    const uint32_t ny = (rh / P) / 2u;
    if (nx == 0u || ny == 0u) return -1;
    *out_n_tokens = nx * ny;
    return 0;
}

int q4_vis_predict_video_tokens(const char *q4v_path, uint32_t n_frames,
                                uint32_t img_w, uint32_t img_h,
                                const q4_vis_encode_opts_t *opts,
                                uint32_t *out_nt, uint32_t *out_ny, uint32_t *out_nx) {
    if (!q4v_path || n_frames == 0u || img_w == 0u || img_h == 0u ||
        !out_nt || !out_ny || !out_nx) {
        return -1;
    }
    int fd = open(q4v_path, O_RDONLY);
    if (fd < 0) return -1;
    q4_vis_header_t hdr;
    ssize_t r = pread(fd, &hdr, sizeof(hdr), 0);
    close(fd);
    if (r != (ssize_t)sizeof(hdr) || hdr.magic != Q4_VIS_MAGIC ||
        hdr.patch_size == 0u || hdr.spatial_merge_size != 2u ||
        (hdr.flags & Q4_VFLAG_STILL_PRE_SUMMED) != 0u || hdr.temporal_patch_size != 2u) {
        return -1;
    }
    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    const uint32_t P     = hdr.patch_size;
    const uint32_t align = P * hdr.spatial_merge_size;
    uint64_t min_px = o.override_min_pixels
                    ? (uint64_t)o.min_pixels
                    : (uint64_t)(hdr.vid_min_pixels ? hdr.vid_min_pixels : Q4_VIS_VID_MIN_PIXELS);
    uint64_t max_px = o.vid_max_pixels
                    ? ((o.vid_max_pixels > 469762048ULL) ? 469762048ULL : o.vid_max_pixels)
                    : (uint64_t)Q4_VIS_MOBILE_VID_MAX_PIXELS;
    if (o.vid_max_pixels == 0ULL && hdr.vid_max_pixels > 0u && max_px > (uint64_t)hdr.vid_max_pixels) {
        max_px = (uint64_t)hdr.vid_max_pixels;
    }

    uint32_t rw = 0u, rh = 0u;
    if (q4_vis_smart_resize_video(n_frames, img_w, img_h, align, 2u, min_px, max_px, &rw, &rh) != 0) {
        return -1;
    }
    const uint32_t t_pad = (n_frames & 1u) ? (n_frames + 1u) : n_frames;
    const uint32_t nt = t_pad / 2u;
    const uint32_t nx = (rw / P) / 2u;
    const uint32_t ny = (rh / P) / 2u;
    if (nt == 0u || nx == 0u || ny == 0u) return -1;
    *out_nt = nt;
    *out_ny = ny;
    *out_nx = nx;
    return 0;
}

static uint64_t ple_hash_prefix(const int32_t *tokens, size_t n) {
    uint64_t h = 0xCBF29CE484222325ULL ^ (uint64_t)n;
    for (size_t i = 0; i < n; i++) {
        h = mix64(h ^ ((uint64_t)(uint32_t)tokens[i] + 0x9E3779B97F4A7C15ULL * (i + 1ULL)));
    }
    return h;
}

static void ple_slot_drain(q4_engine_t *eng, q4_ple_prefill_slot_t *s, bool free_buf) {
    if (!s) return;
    if (eng && eng->engram && s->valid && !s->waited && s->job_id >= 0) {
        (void)q4_engram_wait(eng->engram, s->job_id);
    }
    s->job_id    = -1;
    s->valid     = false;
    s->waited    = false;
    s->start_pos      = 0u;
    s->n_tok          = 0u;
    s->tok_hash       = 0ULL;
    s->has_small_toks = false;
    if (free_buf) {
        free(s->buf);
        s->buf     = NULL;
        s->cap_tok = 0u;
    }
}

void q4_engine_ple_prefetch_clear(q4_engine_t *eng) {
    if (!eng) return;
    ple_slot_drain(eng, &eng->ple_prompt, true);
    free(eng->ple_prompt_ids);
    eng->ple_prompt_ids = NULL;
    for (int i = 0; i < 2; i++) {
        ple_slot_drain(eng, &eng->ple_slots[i], true);
    }
    eng->ple_next_slot = 0u;
}

int q4_engine_prefetch_prompt_ple(q4_engine_t *eng, const int32_t *prompt_ids,
                                  uint32_t n_prompt, uint32_t max_workers) {
    if (!eng || !prompt_ids || n_prompt == 0u) return -1;
    if (eng->cfg.diag_noplewait || !eng->engram || !q4_engram_header(eng->engram)) return 0;

    ple_slot_drain(eng, &eng->ple_prompt, true);
    free(eng->ple_prompt_ids);
    eng->ple_prompt_ids = NULL;

    int32_t *ids_cp = (int32_t *)malloc((size_t)n_prompt * sizeof(int32_t));
    float   *pbuf   = (float *)malloc((size_t)n_prompt * Q4_PLE_TOTAL_DIM * sizeof(float));
    if (!ids_cp || !pbuf) {
        free(ids_cp); free(pbuf);
        return -1;
    }
    memcpy(ids_cp, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
    const uint32_t nw = max_workers ? max_workers : 2u;
    int jid = q4_engram_prefetch_async_ex(eng->engram, ids_cp, (size_t)n_prompt,
                                          0u, (size_t)n_prompt, pbuf, NULL, nw);
    if (jid < 0) {
        free(ids_cp); free(pbuf);
        return -1;
    }
    eng->ple_prompt_ids        = ids_cp;
    eng->ple_prompt.buf        = pbuf;
    eng->ple_prompt.cap_tok    = n_prompt;
    eng->ple_prompt.start_pos  = 0u;
    eng->ple_prompt.n_tok      = n_prompt;
    eng->ple_prompt.job_id     = jid;
    eng->ple_prompt.valid      = true;
    eng->ple_prompt.waited     = false;
    eng->ple_prompt.tok_hash   = ple_hash_prefix(ids_cp, (size_t)n_prompt);
    return 0;
}

int q4_engine_prefetch_ple_chunk(q4_engine_t *eng, const int32_t *hist_tokens,
                                 size_t hist_len, uint32_t start_pos,
                                 uint32_t n_tok, uint32_t max_workers) {
    if (!eng || !hist_tokens || n_tok == 0u || hist_len < (size_t)(start_pos + n_tok)) return -1;
    if (eng->cfg.diag_noplewait || !eng->engram || !q4_engram_header(eng->engram)) return 0;

    /* Skip if full-prompt ViT prefetch already covers [start_pos, start_pos + n_tok) */
    if (eng->ple_prompt.valid && eng->ple_prompt_ids &&
        start_pos + n_tok <= eng->ple_prompt.n_tok &&
        memcmp(eng->ple_prompt_ids, hist_tokens, (size_t)(start_pos + n_tok) * sizeof(int32_t)) == 0) {
        return 0;
    }
    const uint64_t h = ple_hash_prefix(hist_tokens, (size_t)(start_pos + n_tok));
    const bool store_small = (n_tok <= Q4_MAX_VERIFY_K);
    const int32_t sctx0 = (start_pos >= 2u) ? hist_tokens[start_pos - 2u] : -1;
    const int32_t sctx1 = (start_pos >= 1u) ? hist_tokens[start_pos - 1u] : -1;
    for (int i = 0; i < 2; i++) {
        q4_ple_prefill_slot_t *s = &eng->ple_slots[i];
        if (!s->valid || s->start_pos != start_pos) continue;
        if (store_small && s->has_small_toks && n_tok <= s->n_tok &&
            s->small_ctx[0] == sctx0 && s->small_ctx[1] == sctx1 &&
            memcmp(s->small_toks, hist_tokens + start_pos, (size_t)n_tok * sizeof(int32_t)) == 0) {
            return 0; /* exact small prefix already queued/ready */
        }
        if (s->n_tok == n_tok && s->tok_hash == h) {
            return 0; /* already queued/ready */
        }
    }

    int pick = -1;
    for (int k = 0; k < 2; k++) {
        int idx = (int)((eng->ple_next_slot + (uint32_t)k) & 1u);
        if (!eng->ple_slots[idx].valid) { pick = idx; break; }
    }
    if (pick < 0) {
        pick = (int)(eng->ple_next_slot & 1u);
        ple_slot_drain(eng, &eng->ple_slots[pick], false);
    }
    eng->ple_next_slot = (uint32_t)((pick + 1) & 1);
    q4_ple_prefill_slot_t *s = &eng->ple_slots[pick];
    if (s->cap_tok < n_tok || !s->buf) {
        float *nb = (float *)realloc(s->buf, (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
        if (!nb) return -1;
        s->buf     = nb;
        s->cap_tok = n_tok;
    }
    const uint32_t nw = max_workers ? max_workers : 2u;
    int jid = q4_engram_prefetch_async_ex(eng->engram, hist_tokens, hist_len,
                                          (size_t)start_pos, (size_t)n_tok,
                                          s->buf, NULL, nw);
    if (jid < 0) return -1;
    s->start_pos      = start_pos;
    s->n_tok          = n_tok;
    s->job_id         = jid;
    s->valid          = true;
    s->waited         = false;
    s->tok_hash       = h;
    s->has_small_toks = store_small;
    if (store_small) {
        s->small_ctx[0] = sctx0;
        s->small_ctx[1] = sctx1;
        memcpy(s->small_toks, hist_tokens + start_pos, (size_t)n_tok * sizeof(int32_t));
    }
    return 0;
}

double q4_engine_ple_ovl_saved_ms(const q4_engine_t *eng) {
    return eng ? ((double)eng->ple_ovl_saved_ns * 1e-6) : 0.0;
}

uint64_t q4_engine_ple_ovl_hits(const q4_engine_t *eng) {
    return eng ? eng->ple_ovl_hits : 0ULL;
}

/* Consume a matching pre-fetched PLE buffer (full-prompt ViT slot or double-buffered chunk slot).
 * Returns borrowed float* (do NOT free) and sets *out_slot_kind (1=prompt, 2=chunk0, 3=chunk1).
 * #811: When out_pending_job != NULL and a chunk slot's UFS job is still in-flight, hands off
 * ownership of job_id so caller can overlap remaining UFS latency behind token_embd & Layer 0! */
static float *ple_try_consume_prefetched(q4_engine_t *eng, uint32_t start_pos, uint32_t n_tok,
                                         const int32_t *hist_tokens, size_t hist_len,
                                         const int32_t *small_override_toks,
                                         int *out_slot_kind, int *out_pending_job) {
    if (out_slot_kind) *out_slot_kind = 0;
    if (out_pending_job) *out_pending_job = -1;
    if (!eng || !hist_tokens || n_tok == 0u) return NULL;

    /* 1. Check full-prompt multimodal ViT-overlapped slot */
    if (!small_override_toks && hist_len == (size_t)(start_pos + n_tok) &&
        eng->ple_prompt.valid && eng->ple_prompt.buf && eng->ple_prompt_ids &&
        start_pos + n_tok <= eng->ple_prompt.n_tok &&
        memcmp(eng->ple_prompt_ids, hist_tokens, hist_len * sizeof(int32_t)) == 0) {
        if (!eng->ple_prompt.waited && eng->ple_prompt.job_id >= 0) {
            uint64_t work_ns = 0ULL, wait_ns = 0ULL;
            (void)q4_engram_wait_ex(eng->engram, eng->ple_prompt.job_id, &work_ns, &wait_ns);
            eng->ple_wait_ns += wait_ns;
            eng->ple_wait_calls++;
            if (work_ns > wait_ns) eng->ple_ovl_saved_ns += (work_ns - wait_ns);
            eng->ple_prompt.job_id = -1;
            eng->ple_prompt.waited = true;
        }
        eng->ple_ovl_hits++;
        if (out_slot_kind) *out_slot_kind = 1;
        return eng->ple_prompt.buf + (size_t)start_pos * Q4_PLE_TOTAL_DIM;
    }

    /* 2. Check double-buffered chunk slots ple_slots[0..1] */
    if (eng->ple_slots[0].valid || eng->ple_slots[1].valid) {
        const bool can_small = (n_tok <= Q4_MAX_VERIFY_K) &&
                               (small_override_toks ? (hist_len >= (size_t)start_pos)
                                                    : (hist_len >= (size_t)(start_pos + n_tok)));
        const int32_t sctx0 = (can_small && start_pos >= 2u) ? hist_tokens[start_pos - 2u] : -1;
        const int32_t sctx1 = (can_small && start_pos >= 1u) ? hist_tokens[start_pos - 1u] : -1;
        const int32_t *stoks = small_override_toks ? small_override_toks : (hist_tokens + start_pos);
        const bool can_hash = (!small_override_toks && hist_len == (size_t)(start_pos + n_tok));
        const uint64_t h = can_hash ? ple_hash_prefix(hist_tokens, hist_len) : 0ULL;
        for (int i = 0; i < 2; i++) {
            q4_ple_prefill_slot_t *s = &eng->ple_slots[i];
            if (!s->valid || !s->buf || s->start_pos != start_pos) continue;
            bool match = false;
            if (can_small && s->has_small_toks && n_tok <= s->n_tok &&
                s->small_ctx[0] == sctx0 && s->small_ctx[1] == sctx1 &&
                memcmp(s->small_toks, stoks, (size_t)n_tok * sizeof(int32_t)) == 0) {
                match = true;
            } else if (can_hash && s->n_tok == n_tok && s->tok_hash == h) {
                match = true;
            }
            if (!match) continue;
            if (!s->waited && s->job_id >= 0) {
                if (out_pending_job && !q4_engram_job_is_ready(eng->engram, s->job_id)) {
                    *out_pending_job = s->job_id;
                    s->job_id = -1;
                    s->waited = true;
                } else {
                    uint64_t work_ns = 0ULL, wait_ns = 0ULL;
                    (void)q4_engram_wait_ex(eng->engram, s->job_id, &work_ns, &wait_ns);
                    eng->ple_wait_ns += wait_ns;
                    eng->ple_wait_calls++;
                    if (work_ns > wait_ns) eng->ple_ovl_saved_ns += (work_ns - wait_ns);
                    if (n_tok >= 2u && n_tok <= Q4_MAX_VERIFY_K) {
                        const double s_us = (double)work_ns * 1e-3;
                        eng->ple_verify_ema_us = (eng->ple_verify_samples == 0u)
                                               ? s_us : (0.75 * eng->ple_verify_ema_us + 0.25 * s_us);
                        eng->ple_verify_samples++;
                    }
                    s->job_id = -1;
                    s->waited = true;
                }
            }
            eng->ple_ovl_hits++;
            if (out_slot_kind) *out_slot_kind = 2 + i;
            return s->buf;
        }
    }
    return NULL;
}

static void ple_finish_consumed_slot(q4_engine_t *eng, int slot_kind, uint32_t end_pos) {
    if (!eng || slot_kind == 0) return;
    if (slot_kind == 1) {
        if (end_pos >= eng->ple_prompt.n_tok) {
            ple_slot_drain(eng, &eng->ple_prompt, true);
            free(eng->ple_prompt_ids);
            eng->ple_prompt_ids = NULL;
        }
    } else if (slot_kind == 2 || slot_kind == 3) {
        ple_slot_drain(eng, &eng->ple_slots[slot_kind - 2], false);
    }
}

int q4_engine_reset_kv(q4_engine_t *eng) {
    if (!eng) return -1;
    if (eng->dsp_ring_active && eng->ring) {
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode = Q4_OP_RESET_STATE;
        (void)eng_ring_submit(eng, &cmd, NULL, 5000u);
    }
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) (void)q4_engine_reset_state(&eng->href_ctx);
#endif
    if (eng->kv_spill) q4_kv_reset(eng->kv_spill);
    if (eng->d05_pred) q4_d05_predictor_reset(eng->d05_pred);
    if (eng->ecache)   q4_ecache_d05_cancel_all(eng->ecache);
    if (eng->d05_mb) {
        __atomic_store_n(&eng->d05_mb->host_ring_full_mask, 0ULL, __ATOMIC_RELEASE);
        q4_arm64_dsb_osh();
    }
    /* Drain transient chunk/decode PLE prefetch slots while preserving full-prompt ViT prefetch! */
    for (int i = 0; i < 2; i++) {
        ple_slot_drain(eng, &eng->ple_slots[i], false);
    }
    eng->ple_next_slot = 0u;
    eng->kv_pos = eng->dflash2_kv_pos = eng->ckpt_pos = eng->r_trunk_last_idx = 0;
    eng->mtp_live_pos    = 0u;
    eng->hist_has_visual = false;
    eng->last_step_unique_exp_per_layer = 0.0;
    for (int si = 0; si < 2; si++) eng->dsp_ckpt_slots[si].valid = false;
    eng->cur_state_hash  = 0x517cc1b727220a95ULL;
    eng->ckpt_state_hash = eng->cur_state_hash;
    eng->last_token      = 0;
    eng->hist_len        = 0u;
    eng->verify_pending_k = 0u;
    eng->last_ngram[0] = eng->last_ngram[1] = eng->last_ngram[2] = -1;
    return 0;
}

uint32_t q4_engine_kv_pos(const q4_engine_t *eng) { return eng ? eng->kv_pos : 0; }
uint32_t q4_engine_max_context(const q4_engine_t *eng) { return eng ? eng->cfg.max_context : Q4_DEFAULT_MAX_CTX; }

void q4_engine_sync_live_hist(q4_engine_t *eng, const int32_t *tokens, uint32_t n_tokens) {
    if (!eng) return;
    if (!tokens || n_tokens == 0u) {
        eng->hist_len = 0u;
        eng_hist_refresh_ngram(eng);
        return;
    }
    eng->hist_len = 0u;
    eng_hist_record(eng, 0u, tokens, n_tokens, tokens, (size_t)n_tokens);
    eng->hist_has_visual  = q4_prefix_tokens_have_visual_pad(tokens, n_tokens);
    eng->verify_pending_k = 0u;
}

uint32_t q4_engine_try_reuse_live_prefix(q4_engine_t *eng,
                                         const int32_t *prompt_ids,
                                         uint32_t n_prompt,
                                         uint32_t max_match_len,
                                         bool need_df2,
                                         bool need_mtp,
                                         uint32_t mtp_start) {
    if (!eng || !prompt_ids || n_prompt == 0u) return 0u;
    uint32_t cap_len = (max_match_len > 0u && max_match_len < n_prompt) ? max_match_len : n_prompt;
    if (cap_len == 0u) return 0u;
    /* Strict safety invariants: never reuse if visual history, uncommitted verify shadow,
     * mismatched kv_pos/hist_len, or visual pads in prompt! */
    if (eng->hist_has_visual || eng->vis_active) return 0u;
    if (eng->verify_pending_k != 0u) return 0u;
    if (eng->kv_pos == 0u || eng->hist_len != eng->kv_pos || !eng->hist_tokens) return 0u;
    if (eng->kv_pos > cap_len) return 0u;
    if (q4_prefix_tokens_have_visual_pad(prompt_ids, n_prompt)) return 0u;

    /* DFlash2 & MTP consistency guards so live reuse never leaves spec rings desynced */
    if (need_df2 && eng->has_df_mapped && eng->dflash2_kv_pos != eng->kv_pos) return 0u;
    if (need_mtp && eng->has_mtp_mapped && mtp_start < eng->kv_pos && eng->mtp_live_pos < eng->kv_pos) {
        return 0u;
    }
    /* Exact byte-for-byte committed token-tape verification (0 hash collision risk!) */
    if (memcmp(eng->hist_tokens, prompt_ids, (size_t)eng->kv_pos * sizeof(int32_t)) != 0) {
        return 0u;
    }
    /* Drain transient PLE prefetch slots cleanly without touching live GDN/QSA state */
    for (int i = 0; i < 2; i++) {
        ple_slot_drain(eng, &eng->ple_slots[i], false);
    }
    eng->ple_next_slot = 0u;
    eng->live_tape_hits++;
    eng->live_tape_saved_tokens += (uint64_t)eng->kv_pos;
    return eng->kv_pos;
}

uint64_t q4_engine_live_tape_hits(const q4_engine_t *eng) {
    return eng ? eng->live_tape_hits : 0ULL;
}

uint64_t q4_engine_live_tape_saved_tokens(const q4_engine_t *eng) {
    return eng ? eng->live_tape_saved_tokens : 0ULL;
}

bool q4_engine_supports_q4pc_slot(const q4_engine_t *eng) {
    if (!eng || eng->q4pc_slot_unsupported) return false;
    return eng->dsp_ring_active && ((eng->dsp_caps & Q4_DSP_CAP_Q4PC_SLOT) != 0u);
}

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
/* Lazy 40-bit EXT_VA40 allocation for BS-S1 v2 DSP-local Q4PC slots (+0 B Tier-1 32-bit VA;
 * guarded by >=14.5 GB total RAM & >=640 MB MemAvailable so 12 GB phones never OOM). */
static int ensure_q4pc_slot_ext40(q4_engine_t *eng, uint32_t slot_id) {
    if (!eng || slot_id >= 2u || !eng->dsp_ring_active || !eng->ring) return -1;
    if (eng->dsp_ckpt_slots[slot_id].dsp_va != 0ULL && eng->dsp_ckpt_slots[slot_id].cap_bytes > 0ULL) {
        return 0;
    }
    if (q4_arch_is_v79(eng->hw.arch_ver, eng->hw.hvx_128b_units)) return -1;
    q4_sys_info_t si;
    q4_read_sys_info(&si);
    if (si.mem_total_mb < Q4_PREFIX_RAM_MIN_TOTAL_MB || si.mem_avail_mb < Q4_PREFIX_RAM_MIN_AVAIL_MB) {
        return -1;
    }
    const q4_state_desc_t *st = &eng->ring->state;
    const uint32_t gdn_eb = (st->gdn_state_dtype == 1u) ? 2u : 4u;
    const uint32_t gdn_s_b = (uint32_t)((uint64_t)Q4_GDN_LAYERS * 32ULL * 128ULL * 128ULL * gdn_eb);
    const uint32_t gdn_conv_b = (uint32_t)((uint64_t)Q4_GDN_LAYERS * (uint64_t)(Q4_GDN_CONV_KERNEL - 1u) * (uint64_t)Q4_GDN_QKV_DIM * sizeof(float));
    const uint32_t ple_conv_b = (uint32_t)((uint64_t)Q4_PLE_CONV_HIST * (uint64_t)Q4_GDN_QKV_DIM * sizeof(float)); /* 294,912 B (#1245) */
    const uint32_t qsa_pend_b = 65536u; /* 11-slot QSA pend + 32 KiB buf_r_mtp (55,552 B + headroom, #1245) */
    const uint32_t df_kv_b = eng->has_df_mapped
        ? (uint32_t)((uint64_t)Q4_DF_LAYERS * 2ULL * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t))
        : 0u;
    const uint32_t df_tags_b = df_kv_b ? (uint32_t)(Q4_DF_RING_SIZE * sizeof(uint64_t)) : 0u;
    const uint64_t cap_b = q4_pc_slot_compute_total_bytes(
        gdn_s_b, gdn_conv_b, ple_conv_b, qsa_pend_b, df_kv_b, df_tags_b);
    if (cap_b == 0ULL || cap_b > (128ULL * 1024ULL * 1024ULL)) return -1;

#ifndef FASTRPC_MAP_FD_EXTENDED
#  define FASTRPC_MAP_FD_EXTENDED 17
#endif
#ifndef FASTRPC_MAP_FD_DELAYED_EXTENDED
#  define FASTRPC_MAP_FD_DELAYED_EXTENDED 18
#endif
#ifdef RPCMEM_FLAG_CACHED
    const uint32_t sflags = RPCMEM_FLAG_CACHED;
#else
    const uint32_t sflags = RPCMEM_DEFAULT_FLAGS;
#endif
    void *sp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, sflags, (size_t)cap_b);
    if (!sp) return -1;
    int sfd = rpcmem_to_fd(sp);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, sfd, sp, 0, (size_t)cap_b,
                     (enum fastrpc_map_flags)FASTRPC_MAP_FD_EXTENDED) != 0 &&
        fastrpc_mmap(CDSP_DOMAIN_ID, sfd, sp, 0, (size_t)cap_b,
                     (enum fastrpc_map_flags)FASTRPC_MAP_FD_DELAYED_EXTENDED) != 0) {
        rpcmem_free(sp);
        return -1;
    }
    int32_t dmrc = -1;
    uint64 sva = 0ULL, spa = 0ULL;
    if (q4_dsp_map_fd_va(eng->dsp_h, sfd, &dmrc, &sva, &spa) != 0 || dmrc != 0 || !q4_va_is_ext40(sva)) {
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, sfd, sp, (size_t)cap_b);
        rpcmem_free(sp);
        return -1;
    }
    eng->dsp_ckpt_slots[slot_id].host_ptr   = (uint8_t *)sp;
    eng->dsp_ckpt_slots[slot_id].dmabuf_fd  = sfd;
    eng->dsp_ckpt_slots[slot_id].is_rpcmem  = true;
    eng->dsp_ckpt_slots[slot_id].dsp_mapped = true;
    eng->dsp_ckpt_slots[slot_id].va_mapped  = true;
    eng->dsp_ckpt_slots[slot_id].dsp_va     = sva;
    eng->dsp_ckpt_slots[slot_id].cap_bytes  = cap_b;
    return 0;
}
#endif

int q4_engine_q4pc_slot_save(q4_engine_t *eng,
                             uint32_t slot_id,
                             const int32_t *tokens,
                             uint32_t n_tokens,
                             uint8_t anchor_kind) {
    if (!eng || slot_id >= 2u || !tokens || n_tokens == 0u) return -1;
    if (!q4_engine_supports_q4pc_slot(eng)) return -1;
    if (eng->hist_has_visual || q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return -1;
    if (eng->kv_pos != n_tokens || eng->kv_pos > eng->res_ctx_len) return -1;
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (eng->dsp_ckpt_slots[slot_id].dsp_va == 0ULL) {
        if (ensure_q4pc_slot_ext40(eng, slot_id) != 0) return -1;
    }
#endif
    if (eng->dsp_ckpt_slots[slot_id].dsp_va == 0ULL || eng->dsp_ckpt_slots[slot_id].cap_bytes == 0ULL) {
        return -1;
    }

    q4_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode    = Q4_OP_Q4PC_SLOT_OP;
    cmd.arg[0]    = (uint64_t)Q4_PC_SLOT_SAVE;
    cmd.arg[1]    = (uint64_t)slot_id;
    cmd.arg[2]    = eng->dsp_ckpt_slots[slot_id].cap_bytes;
    cmd.aux_vaddr = eng->dsp_ckpt_slots[slot_id].dsp_va;
    q4_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    int prc = eng_ring_submit(eng, &cmd, &cpl, 10000u);
    if (prc == Q4_ERR_BAD_OPCODE || cpl.status == Q4_ERR_BAD_OPCODE) {
        eng->q4pc_slot_unsupported = true;
        return -1;
    }
    if (prc != Q4_OK || cpl.status != Q4_OK) return -1;

    int32_t *tc = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!tc) return -1;
    memcpy(tc, tokens, (size_t)n_tokens * sizeof(int32_t));
    free(eng->dsp_ckpt_slots[slot_id].tokens);
    eng->dsp_ckpt_slots[slot_id].tokens      = tc;
    eng->dsp_ckpt_slots[slot_id].n_tokens    = n_tokens;
    eng->dsp_ckpt_slots[slot_id].seq_len     = eng->kv_pos;
    eng->dsp_ckpt_slots[slot_id].mtp_seq_len = eng->mtp_live_pos;
    eng->dsp_ckpt_slots[slot_id].df_ctx_len  = eng->dflash2_kv_pos;
    eng->dsp_ckpt_slots[slot_id].anchor_kind = anchor_kind;
    eng->dsp_ckpt_slots[slot_id].valid       = true;
    return 0;
}

int q4_engine_q4pc_slot_try_restore(q4_engine_t *eng,
                                    const int32_t *prompt_ids,
                                    uint32_t n_prompt,
                                    uint32_t max_match_len,
                                    uint32_t min_match_len,
                                    uint32_t *out_matched_len,
                                    uint8_t *out_anchor_kind) {
    if (out_matched_len) *out_matched_len = 0u;
    if (out_anchor_kind) *out_anchor_kind = 0u;
    if (!eng || !prompt_ids || n_prompt == 0u || !q4_engine_supports_q4pc_slot(eng)) return 0;
    if (eng->hist_has_visual || eng->vis_active || q4_prefix_tokens_have_visual_pad(prompt_ids, n_prompt)) {
        return 0;
    }
    /* Append-only QSA KV ring safety: KV[0..slot_len-1] is intact iff live ring never wrapped
     * AND live hist_tokens[0..slot_len-1] still matches slot->tokens[0..slot_len-1]! */
    if (eng->kv_pos > eng->res_ctx_len || !eng->hist_tokens) return 0;

    uint32_t cap_len = (max_match_len > 0u && max_match_len < n_prompt) ? max_match_len : n_prompt;
    int best_si = -1;
    uint32_t best_len = 0u;
    for (int si = 0; si < 2; si++) {
        if (!eng->dsp_ckpt_slots[si].valid || !eng->dsp_ckpt_slots[si].tokens) continue;
        uint32_t slen = eng->dsp_ckpt_slots[si].n_tokens;
        if (slen == 0u || slen > cap_len || slen <= min_match_len) continue;
        if (slen > eng->hist_len || slen > eng->kv_pos) continue;
        if (memcmp(eng->dsp_ckpt_slots[si].tokens, prompt_ids, (size_t)slen * sizeof(int32_t)) != 0) continue;
        if (memcmp(eng->hist_tokens, eng->dsp_ckpt_slots[si].tokens, (size_t)slen * sizeof(int32_t)) != 0) continue;
        if (slen > best_len) {
            best_len = slen;
            best_si  = si;
        }
    }
    if (best_si < 0) return 0;

    q4_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode    = Q4_OP_Q4PC_SLOT_OP;
    cmd.arg[0]    = (uint64_t)Q4_PC_SLOT_RESTORE;
    cmd.arg[1]    = (uint64_t)best_si;
    cmd.arg[2]    = eng->dsp_ckpt_slots[best_si].cap_bytes;
    cmd.aux_vaddr = eng->dsp_ckpt_slots[best_si].dsp_va;
    q4_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    int prc = eng_ring_submit(eng, &cmd, &cpl, 10000u);
    if (prc == Q4_ERR_BAD_OPCODE || cpl.status == Q4_ERR_BAD_OPCODE) {
        eng->q4pc_slot_unsupported = true;
        return 0;
    }
    if (prc != Q4_OK || cpl.status != Q4_OK) return 0;

    eng->kv_pos           = cpl.out_seq_len ? cpl.out_seq_len : best_len;
    eng->dflash2_kv_pos   = cpl.out_df_ctx_len ? cpl.out_df_ctx_len : eng->dsp_ckpt_slots[best_si].df_ctx_len;
    eng->mtp_live_pos     = eng->dsp_ckpt_slots[best_si].mtp_seq_len;
    eng->verify_pending_k = 0u;
    eng_hist_truncate(eng, best_len);
    if (out_matched_len) *out_matched_len = best_len;
    if (out_anchor_kind) *out_anchor_kind = eng->dsp_ckpt_slots[best_si].anchor_kind;
    return 1;
}

double q4_engine_last_step_unique_experts(const q4_engine_t *eng) {
    return eng ? eng->last_step_unique_exp_per_layer : 0.0;
}

bool q4_engine_supports_m1_m3_hmx_verify(const q4_engine_t *eng) {
    return eng && ((eng->dsp_caps & Q4_DSP_CAP_M1_M3_HMX_VERIFY) != 0u);
}

void q4_engine_set_tier0_proposer(q4_engine_t *eng, const q4_spec_tier0_proposer_t *prop) {
    if (!eng) return;
    if (!prop || !prop->draft_fn) {
        memset(&eng->tier0_proposer, 0, sizeof(eng->tier0_proposer));
        eng->has_tier0_proposer = false;
        return;
    }
    eng->tier0_proposer = *prop;
    if (eng->tier0_proposer.max_draft == 0u || eng->tier0_proposer.max_draft > Q4_DF_MAX_DRAFT) {
        eng->tier0_proposer.max_draft = Q4_DF_MAX_DRAFT;
    }
    if (eng->tier0_proposer.min_mean_prob <= 0.0f) {
        eng->tier0_proposer.min_mean_prob = 0.65f;
    }
    if (eng->tier0_proposer.max_thermal_status <= 0) {
        eng->tier0_proposer.max_thermal_status = 2; /* MODERATE */
    }
    eng->has_tier0_proposer = true;
}

bool q4_engine_get_tier0_proposer(const q4_engine_t *eng, q4_spec_tier0_proposer_t *out) {
    if (!eng || !eng->has_tier0_proposer || !eng->tier0_proposer.draft_fn) return false;
    if (out) *out = eng->tier0_proposer;
    return true;
}

bool q4_engine_supports_nomut_verify(const q4_engine_t *eng) {
    if (!eng) return false;
    if (eng->dsp_ring_active) return true;
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) return true;
#endif
    if (eng->mock_fused_spec || eng->mock_tree_verify) return true;
    return false;
}

uint32_t q4_engine_dsp_caps(const q4_engine_t *eng) {
    return eng ? eng->dsp_caps : 0u;
}

bool q4_engine_supports_spec_commit_and_draft(const q4_engine_t *eng) {
    if (!eng || eng->spec_fused_unsupported) return false;
    if (eng->dsp_ring_active) {
        return eng->has_df_mapped && eng->io_ctrl_host != NULL && eng->io_ctrl_dsp != 0ULL &&
               ((eng->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT) != 0u);
    }
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        return eng->has_df_mapped && eng->io_ctrl_host != NULL &&
               (q4_engine_spec_commit_and_draft != NULL) &&
               ((eng->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT) != 0u);
    }
#endif
    return eng->mock_fused_spec && eng->hw.has_dflash2;
}

bool q4_engine_supports_tree_verify(const q4_engine_t *eng) {
    if (!eng || eng->tree_verify_unsupported) return false;
    if (eng->dsp_ring_active) {
        return eng->has_df_mapped && eng->io_ctrl_host != NULL && eng->io_ctrl_dsp != 0ULL &&
               ((eng->dsp_caps & Q4_DSP_CAP_TREE_VERIFY_K8) != 0u);
    }
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        return eng->has_df_mapped && eng->io_ctrl_host != NULL &&
               ((eng->dsp_caps & Q4_DSP_CAP_TREE_VERIFY_K8) != 0u);
    }
#endif
    return eng->mock_tree_verify && eng->hw.has_dflash2;
}

void q4_engine_set_mock_fused_spec(q4_engine_t *eng, bool enable) {
    if (!eng) return;
    eng->mock_fused_spec = enable;
    if (enable) {
        eng->dsp_caps |= Q4_DSP_CAP_SPEC_COMMIT_DRAFT;
        eng->spec_fused_unsupported = false;
    } else if (!eng->dsp_ring_active
#if defined(Q4_USE_DSP_HOST_REF)
               && !eng->href_active
#endif
              ) {
        eng->dsp_caps &= ~Q4_DSP_CAP_SPEC_COMMIT_DRAFT;
    }
    eng->spec_fused_calls            = 0ULL;
    eng->spec_fused_zero_draft_calls = 0ULL;
    eng->spec_fused_fallback_calls   = 0ULL;
}

void q4_engine_set_mock_tree_verify(q4_engine_t *eng, bool enable, bool force_bimodal_draft) {
    if (!eng) return;
    eng->mock_tree_verify  = enable;
    eng->mock_tree_bimodal = force_bimodal_draft;
    if (enable) {
        eng->dsp_caps |= Q4_DSP_CAP_TREE_VERIFY_K8;
        eng->tree_verify_unsupported = false;
    } else if (!eng->dsp_ring_active
#if defined(Q4_USE_DSP_HOST_REF)
               && !eng->href_active
#endif
              ) {
        eng->dsp_caps &= ~Q4_DSP_CAP_TREE_VERIFY_K8;
    }
}

void q4_engine_get_spec_fused_stats(const q4_engine_t *eng,
                                    uint64_t *out_fused_calls,
                                    uint64_t *out_zero_draft_calls,
                                    uint64_t *out_fallback_calls) {
    if (out_fused_calls)      *out_fused_calls      = eng ? eng->spec_fused_calls            : 0ULL;
    if (out_zero_draft_calls) *out_zero_draft_calls = eng ? eng->spec_fused_zero_draft_calls : 0ULL;
    if (out_fallback_calls)   *out_fallback_calls   = eng ? eng->spec_fused_fallback_calls   : 0ULL;
}

int q4_engine_state_checkpoint(q4_engine_t *eng, uint32_t pos) {
    if (!eng) return -1;
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        size_t need = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * 4u
                    + (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * 4u
                    + (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * 4u + 64u;
        if (!eng->href_ckpt_buf || eng->href_ckpt_bytes < need) {
            free(eng->href_ckpt_buf);
            eng->href_ckpt_buf = (uint8_t *)malloc(need);
            eng->href_ckpt_bytes = eng->href_ckpt_buf ? need : 0u;
        }
        if (eng->href_ckpt_buf) (void)q4_deltanet_state_save(&eng->href_state, eng->href_ckpt_buf);
    }
#endif
    eng->ckpt_pos        = pos;
    eng->ckpt_state_hash = eng->cur_state_hash;
    return 0;
}

int q4_engine_state_rollback(q4_engine_t *eng, uint32_t target_pos) {
    if (!eng) return -1;
    if (target_pos < eng->kv_pos) {
#if defined(Q4_USE_DSP_HOST_REF)
        if (eng->href_active && eng->href_ckpt_buf) {
            (void)q4_deltanet_state_restore(&eng->href_state, eng->href_ckpt_buf);
            eng->href_state.seq_len = target_pos;
        }
#endif
        eng->kv_pos = target_pos;
        eng_hist_truncate(eng, target_pos);
        if (target_pos == eng->ckpt_pos) eng->cur_state_hash = eng->ckpt_state_hash;
        eng->rollback_count++;
    }
    return 0;
}

int q4_engine_state_commit(q4_engine_t *eng, uint32_t n_keep, uint32_t total_k) {
    if (!eng) return -1;
    int rc = 0;
    if (eng->dsp_ring_active && eng->ring) {
        q4_cmd_t cmd; q4_cpl_t cpl;
        memset(&cmd, 0, sizeof(cmd)); memset(&cpl, 0, sizeof(cpl));
        cmd.opcode = Q4_OP_COMMIT_STATE;
        cmd.n_keep = n_keep;
        int prc = eng_ring_submit(eng, &cmd, &cpl, 10000u);
        if (prc != Q4_OK) log_dsp_cmd_fail(eng, "Q4_OP_COMMIT_STATE", &cmd, prc, &cpl);
        rc = (prc == Q4_OK) ? 0 : -1;
        if (rc == 0) eng->kv_pos = cpl.out_seq_len;
    }
#if defined(Q4_USE_DSP_HOST_REF)
    else if (eng->href_active) {
        rc = (q4_engine_commit_state(&eng->href_ctx, n_keep) == Q4_OK) ? 0 : -1;
        if (rc == 0) eng->kv_pos = eng->href_state.seq_len;
    }
#endif
    else if ((eng->mock_fused_spec || eng->mock_tree_verify) && eng->cpu_ref_verify_k > 0u) {
        if (n_keep == 0u || n_keep > eng->cpu_ref_verify_k || n_keep > Q4_MAX_VERIFY_K) {
            rc = -1;
        } else {
            eng->cur_state_hash   = eng->cpu_ref_verify_hashes[n_keep - 1u];
            eng->kv_pos          += n_keep;
            eng->cpu_ref_verify_k = 0u;
        }
    }
    if (rc == 0) {
        eng_hist_commit_verify(eng, NULL, n_keep);
        eng->r_trunk_last_idx = (n_keep > 0) ? (n_keep - 1u) : 0u;
        if (n_keep < total_k) eng->rollback_count++;
    }
    return rc;
}

int q4_spec_build_cmd_commit_tree(const uint8_t win_path[8],
                                  uint32_t n_keep,
                                  q4_cmd_t *out_cmd) {
    if (!win_path || !out_cmd || n_keep == 0u || n_keep > Q4_TREE_MAX_NODES) return -1;
    if (win_path[0] != 0u) return -1;
    uint8_t wp[8];
    memset(wp, 0, sizeof(wp));
    wp[0] = 0u;
    for (uint32_t i = 1u; i < n_keep; i++) {
        if (win_path[i] <= win_path[i - 1u] || win_path[i] >= Q4_TREE_MAX_NODES) return -1;
        wp[i] = win_path[i];
    }
    memset(out_cmd, 0, sizeof(*out_cmd));
    out_cmd->opcode = Q4_OP_COMMIT_STATE;
    out_cmd->n_keep = n_keep;
    out_cmd->flags  = Q4_STEP_FLAG_TREE_VERIFY;
    out_cmd->arg[0] = q4_pack_u8x8(wp);
    return 0;
}

int q4_engine_state_commit_tree(q4_engine_t *eng,
                                const uint8_t win_path[8],
                                uint32_t n_keep,
                                uint32_t total_k) {
    if (!eng || !win_path || n_keep == 0u || n_keep > total_k || total_k > Q4_TREE_MAX_NODES) {
        return -1;
    }
    q4_cmd_t cmd;
    if (q4_spec_build_cmd_commit_tree(win_path, n_keep, &cmd) != 0) return -1;
    for (uint32_t i = 0u; i < n_keep; i++) {
        if (win_path[i] >= total_k) return -1;
    }
    if (eng->io_ctrl_host) {
        memset(eng->io_ctrl_host->hdr.win_path, 0, sizeof(eng->io_ctrl_host->hdr.win_path));
        memcpy(eng->io_ctrl_host->hdr.win_path, win_path, n_keep);
    }

    int rc = 0;
    if (eng->dsp_ring_active && eng->ring) {
        q4_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        int prc = eng_ring_submit(eng, &cmd, &cpl, 10000u);
        if (prc != Q4_OK) log_dsp_cmd_fail(eng, "Q4_OP_COMMIT_STATE[TREE]", &cmd, prc, &cpl);
        rc = (prc == Q4_OK) ? 0 : -1;
        if (rc == 0) eng->kv_pos = cpl.out_seq_len;
    }
#if defined(Q4_USE_DSP_HOST_REF)
    else if (eng->href_active) {
        /* Host-ref linear fallback when path is contiguous [0..n_keep-1]; non-linear requires DSP tree support */
        bool is_linear = true;
        for (uint32_t i = 0u; i < n_keep; i++) {
            if (win_path[i] != (uint8_t)i) { is_linear = false; break; }
        }
        if (!is_linear) return -1;
        rc = (q4_engine_commit_state(&eng->href_ctx, n_keep) == Q4_OK) ? 0 : -1;
        if (rc == 0) eng->kv_pos = eng->href_state.seq_len;
    }
#endif
    else if ((eng->mock_tree_verify || eng->mock_fused_spec) && eng->cpu_ref_verify_k > 0u) {
        uint8_t last_node = win_path[n_keep - 1u];
        if (last_node >= eng->cpu_ref_verify_k || last_node >= Q4_MAX_VERIFY_K) {
            rc = -1;
        } else {
            eng->cur_state_hash   = eng->cpu_ref_verify_hashes[last_node];
            eng->kv_pos          += n_keep;
            eng->cpu_ref_verify_k = 0u;
        }
    }
    if (rc == 0) {
        eng_hist_commit_verify(eng, win_path, n_keep);
        eng->r_trunk_last_idx = n_keep - 1u;
        if (n_keep < total_k) eng->rollback_count++;
    }
    return rc;
}

uint64_t q4_engine_rollback_count(const q4_engine_t *eng) { return eng ? eng->rollback_count : 0; }

static int engine_forward_impl(q4_engine_t *eng,
                               const int32_t *tokens,
                               uint32_t n_tok,
                               uint32_t start_pos,
                               const int32_t *hist_tokens,
                               size_t hist_len,
                               bool all_logits,
                               bool capture_taps,
                               bool verify_nomut,
                               bool taps_dsp_local,
                               const q4_spec_tree_t *tree,
                               float *out_logits,
                               int32_t *out_greedy_toks,
                               bool *out_used_inline) {
    if (out_used_inline) *out_used_inline = false;
    if (!eng || !tokens || n_tok == 0) return -1;
    if (tree != NULL) {
        if (!verify_nomut || n_tok != tree->k_nodes || n_tok > Q4_TREE_MAX_NODES ||
            !q4_tree_validate(tree)) {
            return -1;
        }
    }
    const bool want_greedy = (out_greedy_toks != NULL && out_logits == NULL);
    if (atomic_load_explicit(&eng->power_mode, memory_order_acquire) == 0u) {
        (void)q4_engine_set_power_mode(eng, 1u);
    } else {
        atomic_store_explicit(&eng->last_activity_ns, q4_now_ns(), memory_order_relaxed);
    }
    uint32_t vocab = eng->hw.vocab_size;

    /* Guard against chunks exceeding Q4_LIVE_MAX_BATCH_K on DSP / host-ref */
    if ((eng->dsp_ring_active
#if defined(Q4_USE_DSP_HOST_REF)
         || eng->href_active
#endif
        ) && n_tok > Q4_LIVE_MAX_BATCH_K) {
        if (verify_nomut || all_logits) return -1;
        for (uint32_t off = 0; off < n_tok; ) {
            uint32_t tk = n_tok - off;
            if (tk > Q4_LIVE_MAX_BATCH_K) tk = Q4_LIVE_MAX_BATCH_K;
            bool last = (off + tk == n_tok);
            size_t sub_hl = (hist_tokens && hist_len >= n_tok) ? (hist_len - n_tok + off + tk) : 0;
            int sr = engine_forward_impl(eng, tokens + off, tk, start_pos + off,
                                         sub_hl ? hist_tokens : NULL, sub_hl,
                                         false, capture_taps && last, false, false, NULL,
                                         last ? out_logits : NULL,
                                         last ? out_greedy_toks : NULL,
                                         last ? out_used_inline : NULL);
            if (sr != 0) return sr;
            off += tk;
        }
        return 0;
    }

    float *eng_buf = NULL;
    int eng_job = -1;
    int ple_slot_kind = 0;
    bool eng_buf_owned = false;
    if (tree != NULL) {
        /* Wave-14C-2 + #811: Exact tree-ancestor 3-gram PLE hashing with 0-fork prefetch reuse,
         * 100%-hit calling-thread CLOCK fast-path, reusable 64 KiB buffer, and async overlap! */
        if (!eng->cfg.diag_noplewait && eng->engram && q4_engram_header(eng->engram) &&
            hist_tokens && hist_len >= 1u) {
            if (tree->n_forks == 0u && hist_len == (size_t)start_pos + 1u) {
                eng_buf = ple_try_consume_prefetched(eng, start_pos, n_tok, hist_tokens, hist_len,
                                                     tree->tokens, &ple_slot_kind, &eng_job);
            }
            if (!eng_buf) {
                if (!eng->ple_small_buf) {
                    eng->ple_small_buf = (float *)malloc((size_t)Q4_MAX_VERIFY_K * Q4_PLE_TOTAL_DIM * sizeof(float));
                }
                if (eng->ple_small_buf && n_tok <= Q4_MAX_VERIFY_K) {
                    eng_buf = eng->ple_small_buf;
                } else {
                    eng_buf = (float *)malloc((size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
                    if (eng_buf) eng_buf_owned = true;
                }
                if (eng_buf) {
                    uint64_t rows[Q4_TREE_MAX_NODES * Q4_PLE_TOTAL_HEADS];
                    for (uint32_t t = 0u; t < n_tok; t++) {
                        const int32_t t0 = tree->tokens[t];
                        const uint8_t p1 = tree->parent_idx[t];
                        const uint8_t p2 = (p1 != 0xFFu) ? tree->parent_idx[p1] : 0xFFu;
                        const int32_t tm1 = (p1 != 0xFFu)
                                          ? tree->tokens[p1]
                                          : ((hist_len >= 2u) ? hist_tokens[hist_len - 2u] : -1);
                        const int32_t tm2 = (p2 != 0xFFu)
                                          ? tree->tokens[p2]
                                          : ((p1 != 0xFFu)
                                             ? ((hist_len >= 2u) ? hist_tokens[hist_len - 2u] : -1)
                                             : ((hist_len >= 3u) ? hist_tokens[hist_len - 3u] : -1));
                        q4_engram_hash_token(eng->engram, tm2, tm1, t0, rows + (size_t)t * Q4_PLE_TOTAL_HEADS);
                    }
                    eng_job = q4_engram_prefetch_rows_async(eng->engram, rows,
                                                            (size_t)n_tok * Q4_PLE_TOTAL_HEADS,
                                                            eng_buf, NULL);
                    if (eng_job < 0) {
                        if (eng_buf_owned) free(eng_buf);
                        eng_buf = NULL;
                        eng_buf_owned = false;
                    }
                }
            }
        }
    } else if (!eng->cfg.diag_noplewait &&
        eng->engram && q4_engram_header(eng->engram) && hist_tokens && hist_len >= n_tok) {
        eng_buf = ple_try_consume_prefetched(eng, start_pos, n_tok, hist_tokens, hist_len,
                                             NULL, &ple_slot_kind, &eng_job);
        if (!eng_buf) {
            size_t start_idx = hist_len - n_tok;
            if (n_tok <= Q4_MAX_VERIFY_K) {
                if (!eng->ple_small_buf) {
                    eng->ple_small_buf = (float *)malloc((size_t)Q4_MAX_VERIFY_K * Q4_PLE_TOTAL_DIM * sizeof(float));
                }
                eng_buf = eng->ple_small_buf;
            }
            if (!eng_buf) {
                eng_buf = (float *)malloc((size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
                if (eng_buf) eng_buf_owned = true;
            }
            if (eng_buf) {
                eng_job = q4_engram_prefetch_async(eng->engram, hist_tokens, hist_len,
                                                   start_idx, n_tok, eng_buf, NULL);
                if (eng_job < 0) {
                    if (eng_buf_owned) free(eng_buf);
                    eng_buf = NULL;
                    eng_buf_owned = false;
                }
            }
        }
    }

    if (eng->dsp_ring_active && eng->ring && eng->io_scratch_host) {
        uint32_t out_rows = (out_logits || want_greedy) ? (all_logits ? n_tok : 1u) : 0u;
        if (out_rows > Q4_MAX_VERIFY_K || (want_greedy && out_rows > 8u)) {
            if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
            if (eng_buf_owned) free(eng_buf);
            ple_finish_consumed_slot(eng, ple_slot_kind, start_pos + n_tok);
            return -1;
        }
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
        if (eng->kv_paged && start_pos + n_tok > 65536u) {
            (void)ensure_kv_idx_ext40(eng, start_pos + n_tok);
        }
#endif

        /* Wave-15A-2: Use 128 KiB Q4_RGN_IO_CTRL fast-sync slab for greedy K<=8 decode/verify
         * (syncs ONLY 128 KiB io_ctrl_fd, NEVER 17.0 MiB io_scratch_fd!). */
        bool has_vis_emb = false;
        if (eng->vis_active && eng->vis_emb_rows && start_pos < eng->vis_n_prompt) {
            for (uint32_t i = 0; i < n_tok; i++) {
                uint32_t c = start_pos + i;
                if (c < eng->vis_n_prompt && eng->vis_emb_rows[c]) {
                    has_vis_emb = true;
                    break;
                }
            }
        }
        const bool use_io_ctrl = (eng->io_ctrl_host != NULL && eng->io_ctrl_dsp != 0ULL &&
                                  want_greedy && out_logits == NULL && n_tok <= 8u && !has_vis_emb);
        const int32_t active_sync_fd = use_io_ctrl ? eng->io_ctrl_fd : eng->io_scratch_fd;

        bool has_emb = false;
        bool use_emb_override = false;
        bool use_mrope_3d = false;
        if (use_io_ctrl) {
            for (uint32_t i = 0; i < n_tok; i++) eng->io_ctrl_host->tokens_in[i] = (uint32_t)tokens[i];
            if (tree != NULL) {
                memcpy(eng->io_ctrl_host->hdr.tree_parent, tree->parent_idx, Q4_TREE_MAX_NODES);
                memcpy(eng->io_ctrl_host->hdr.tree_depth,  tree->depth,      Q4_TREE_MAX_NODES);
            }
            if (eng->engram &&
                q4_engram_read_token_embd_bf16(eng->engram, tokens, n_tok,
                                               &eng->io_ctrl_host->embd_in_bf16[0][0]) == 0) {
                has_emb = true;
            }
            if (eng->vis_active && (start_pos < eng->vis_n_prompt || eng->vis_mrope_delta != 0)) {
                for (uint32_t i = 0; i < n_tok; i++) {
                    uint32_t c = tree ? (start_pos + (uint32_t)tree->depth[i]) : (start_pos + i);
                    if (c < eng->vis_n_prompt && eng->vis_pos3d) {
                        eng->io_ctrl_host->pos_3d[i][0] = eng->vis_pos3d[3u*c + 0u];
                        eng->io_ctrl_host->pos_3d[i][1] = eng->vis_pos3d[3u*c + 1u];
                        eng->io_ctrl_host->pos_3d[i][2] = eng->vis_pos3d[3u*c + 2u];
                    } else {
                        int32_t sp = (int32_t)c + eng->vis_mrope_delta;
                        if (sp < 0) sp = 0;
                        eng->io_ctrl_host->pos_3d[i][0] = sp;
                        eng->io_ctrl_host->pos_3d[i][1] = sp;
                        eng->io_ctrl_host->pos_3d[i][2] = sp;
                    }
                }
                use_mrope_3d = true;
            }
        } else {
            uint32_t *t_dst = (uint32_t *)(eng->io_scratch_host + eng->io_lo.tokens_off);
            for (uint32_t i = 0; i < n_tok; i++) t_dst[i] = (uint32_t)tokens[i];

            /* 0-RAM token_embd.weight row reads directly into shared IO_SCRATCH (overlaps Engram!) */
            float *e_dst = (float *)(eng->io_scratch_host + eng->io_lo.embd_in_off);
            if (eng->engram) {
                if (q4_engram_read_token_embd(eng->engram, tokens, n_tok, e_dst, NULL) == 0) {
                    has_emb = true;
                }
            }
            if (eng->vis_active) {
                if (eng->vis_emb_rows && start_pos < eng->vis_n_prompt) {
                    for (uint32_t i = 0; i < n_tok; i++) {
                        uint32_t c = start_pos + i;
                        if (c < eng->vis_n_prompt && eng->vis_emb_rows[c]) {
                            if (!has_emb) {
                                memset(e_dst, 0, (size_t)n_tok * Q4_HIDDEN_SIZE * sizeof(float));
                                has_emb = true;
                            }
                            memcpy(e_dst + (size_t)i * Q4_HIDDEN_SIZE,
                                   eng->vis_emb_rows[c],
                                   Q4_HIDDEN_SIZE * sizeof(float));
                            use_emb_override = true;
                        }
                    }
                }
                if (start_pos < eng->vis_n_prompt || eng->vis_mrope_delta != 0) {
                    int32_t *p3 = (int32_t *)(eng->io_scratch_host + eng->io_lo.pos_3d_off);
                    for (uint32_t i = 0; i < n_tok; i++) {
                        uint32_t c = start_pos + i;
                        if (c < eng->vis_n_prompt && eng->vis_pos3d) {
                            p3[3u*i + 0u] = eng->vis_pos3d[3u*c + 0u];
                            p3[3u*i + 1u] = eng->vis_pos3d[3u*c + 1u];
                            p3[3u*i + 2u] = eng->vis_pos3d[3u*c + 2u];
                        } else {
                            int32_t sp = (int32_t)c + eng->vis_mrope_delta;
                            if (sp < 0) sp = 0;
                            p3[3u*i + 0u] = p3[3u*i + 1u] = p3[3u*i + 2u] = sp;
                        }
                    }
                    use_mrope_3d = true;
                }
            }
        }

        const uint32_t n_layers = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
        /* #1047 fast resume: publish any async T2 preloaded slots that finished in background (0 wait) */
        if (eng->ecache) (void)q4_ecache_flush_deferred_syncs(eng->ecache);
        /* Stage-4 (#133/#134/#135) & #743: auto-slice FORWARD_TRUNK (8 layers/cmd for K>=16, or
         * explicit --layer-slice N) so NO single RPC ever hits SM8850 10.0s watchdog while
         * keeping K=6/K=8 adaptive/tree verify at 1 single 40-layer command!
         * Wave-4 §4.2 (#401): on K=1 (lslice==0), keep synchronous when rolling ple_k1_ema_us
         * <= 120 us (CLOCK LRU hit ~1 us vs 56 us RTT!); trigger 2-slice [0,1)+[1,n_layers)
         * overlap ONLY when rolling ple_k1_ema_us > 120 us! */
        uint32_t lslice = eng->cfg.layer_slice;
        if (lslice == 0u) {
            bool is_v79   = q4_arch_is_v79(eng->hw.arch_ver, eng->hw.hvx_128b_units);
            bool cold_ufs = (eng->ecache != NULL && !q4_ecache_can_fit_all(eng->ecache));
            lslice = q4_select_auto_layer_slice(n_tok, is_v79, cold_ufs);
        }
        /* #811: Never split [0,1)+[1,40) when eng_job already completed inline (100% CLOCK hit!) or
         * finished during OP=19/token_embd overlap; when still reading cold UFS misses, enable
         * [0,1)+[1,40) overlap on BOTH K=1 (>120 us) AND K=2..8 DFlash2/MTP verify (>150 us)! */
        const bool ple_job_pending = (eng_job >= 0 && !q4_engram_job_is_ready(eng->engram, eng_job));
        const bool k1_ovl_slice = (lslice == 0u && !eng->cfg.diag_noplewait &&
                                   eng_buf != NULL && ple_job_pending && n_layers > Q4_PLE_LAYER_ID &&
                                   ((n_tok == 1u && q4_ple_k1_should_overlap(eng->ple_k1_ema_us)) ||
                                    (n_tok >= 2u && n_tok <= Q4_MAX_VERIFY_K &&
                                     q4_ple_verify_should_overlap(eng->ple_verify_ema_us))));
        const bool use_slices = (lslice > 0u && lslice < n_layers) || k1_ovl_slice;
        bool ple_synced = false;

        if (eng->cfg.diag_noplewait && eng->hw.has_engram) {
            /* #150/#154: 0 ms PLE stall diagnostic A/B — feed zeroed ple_emb so blk.1 runs identically */
            if (use_io_ctrl) {
                memset(&eng->io_ctrl_host->ple_emb_bf16[0][0], 0,
                       (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(uint16_t));
            } else {
                memset(eng->io_scratch_host + eng->io_lo.ple_emb_off, 0,
                       (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
            }
            ple_synced = true;
        } else if (!use_slices || (eng_buf != NULL && eng_job < 0)) {
            if (eng_job >= 0) {
                uint64_t work_ns = 0ULL, wait_ns = 0ULL;
                (void)q4_engram_wait_ex(eng->engram, eng_job, &work_ns, &wait_ns);
                eng->ple_wait_ns += wait_ns;
                eng->ple_wait_calls++;
                if (work_ns > wait_ns) eng->ple_ovl_saved_ns += (work_ns - wait_ns);
                if (n_tok == 1u) {
                    const double s_us = (double)work_ns * 1e-3;
                    eng->ple_k1_ema_us = (eng->ple_k1_samples == 0u)
                                       ? s_us : (0.75 * eng->ple_k1_ema_us + 0.25 * s_us);
                    eng->ple_k1_samples++;
                } else if (n_tok >= 2u && n_tok <= Q4_MAX_VERIFY_K) {
                    const double s_us = (double)work_ns * 1e-3;
                    eng->ple_verify_ema_us = (eng->ple_verify_samples == 0u)
                                           ? s_us : (0.75 * eng->ple_verify_ema_us + 0.25 * s_us);
                    eng->ple_verify_samples++;
                }
                eng_job = -1;
            }
            if (eng_buf) {
                if (use_io_ctrl) {
                    const size_t n_el = (size_t)n_tok * Q4_PLE_TOTAL_DIM;
                    uint16_t *p_bf16 = &eng->io_ctrl_host->ple_emb_bf16[0][0];
                    for (size_t pi = 0u; pi < n_el; pi++) p_bf16[pi] = q4ix_fp32_to_bf16_rne(eng_buf[pi]);
                } else {
                    memcpy(eng->io_scratch_host + eng->io_lo.ple_emb_off,
                           eng_buf, (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
                }
                ple_synced = true;
            }
        }
        if (!eng->cfg.no_dmabuf_sync && active_sync_fd >= 0) dmabuf_sync_dir(active_sync_fd, true);

        const bool eff_taps_local = (capture_taps && verify_nomut && taps_dsp_local &&
                                     eng->has_df_mapped && !eng->spec_fused_unsupported &&
                                     ((eng->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT) != 0u));

        uint64_t sum_pcyc = 0ULL, sum_mwait = 0ULL;
        uint32_t final_seq_len = 0u;
        q4_cpl_t last_cpl; memset(&last_cpl, 0, sizeof(last_cpl));
        int rc = Q4_OK;
        uint32_t s0 = 0u;
        while (s0 < n_layers) {
            uint32_t s1 = n_layers;
            if (use_slices) {
                if (k1_ovl_slice) {
                    s1 = (s0 == 0u) ? Q4_PLE_LAYER_ID : n_layers;
                } else if (s0 == 0u && eng_buf && eng_job >= 0 && lslice > 1u && n_layers > Q4_PLE_LAYER_ID) {
                    s1 = Q4_PLE_LAYER_ID; /* [0, 1): blk.0 overlaps async Engram O_DIRECT! */
                } else if (s0 == Q4_PLE_LAYER_ID && lslice > Q4_PLE_LAYER_ID) {
                    s1 = lslice;
                } else {
                    s1 = s0 + lslice;
                }
                if (s1 > n_layers) s1 = n_layers;
            }
            const bool is_first = (s0 == 0u);
            const bool is_last  = (s1 == n_layers);
            const bool has_ple_layer = (s0 <= Q4_PLE_LAYER_ID && s1 > Q4_PLE_LAYER_ID);

            if (has_ple_layer && !ple_synced && eng_buf) {
                if (eng_job >= 0) {
                    uint64_t work_ns = 0ULL, wait_ns = 0ULL;
                    (void)q4_engram_wait_ex(eng->engram, eng_job, &work_ns, &wait_ns);
                    eng->ple_wait_ns += wait_ns;
                    eng->ple_wait_calls++;
                    if (work_ns > wait_ns) eng->ple_ovl_saved_ns += (work_ns - wait_ns);
                    if (n_tok == 1u) {
                        const double s_us = (double)work_ns * 1e-3;
                        eng->ple_k1_ema_us = (eng->ple_k1_samples == 0u)
                                           ? s_us : (0.75 * eng->ple_k1_ema_us + 0.25 * s_us);
                        eng->ple_k1_samples++;
                        if (k1_ovl_slice) eng->ple_k1_ovl_triggers++;
                    } else if (n_tok >= 2u && n_tok <= Q4_MAX_VERIFY_K) {
                        const double s_us = (double)work_ns * 1e-3;
                        eng->ple_verify_ema_us = (eng->ple_verify_samples == 0u)
                                               ? s_us : (0.75 * eng->ple_verify_ema_us + 0.25 * s_us);
                        eng->ple_verify_samples++;
                        if (k1_ovl_slice) eng->ple_verify_ovl_triggers++;
                    }
                    eng_job = -1;
                }
                if (use_io_ctrl) {
                    const size_t n_el = (size_t)n_tok * Q4_PLE_TOTAL_DIM;
                    uint16_t *p_bf16 = &eng->io_ctrl_host->ple_emb_bf16[0][0];
                    for (size_t pi = 0u; pi < n_el; pi++) p_bf16[pi] = q4ix_fp32_to_bf16_rne(eng_buf[pi]);
                } else {
                    memcpy(eng->io_scratch_host + eng->io_lo.ple_emb_off,
                           eng_buf, (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
                }
                if (!eng->cfg.no_dmabuf_sync && active_sync_fd >= 0) dmabuf_sync_dir(active_sync_fd, true);
                ple_synced = true;
            }

            q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.opcode           = Q4_OP_FORWARD_TRUNK;
            cmd.batch_k          = n_tok;
            cmd.pos_start        = start_pos;
            cmd.accel_mask       = Q4_ACCEL_NPU_DEFAULT;
            if (use_io_ctrl) {
                cmd.tokens_vaddr     = eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, tokens_in);
                cmd.embd_in_vaddr    = (is_first && has_emb)
                                     ? (eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, embd_in_bf16)) : 0ULL;
                cmd.ple_emb_vaddr    = (has_ple_layer && ple_synced)
                                     ? (eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, ple_emb_bf16)) : 0ULL;
                cmd.hidden_out_vaddr = 0ULL;
                cmd.logits_out_vaddr = 0ULL;
                cmd.out_tokens_vaddr = eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, out_tokens);
                if (is_first && has_emb)         cmd.arg[7] |= 1ULL; /* BF16 embd_in */
                if (has_ple_layer && ple_synced) cmd.arg[7] |= 2ULL; /* BF16 ple_emb */
            } else {
                cmd.tokens_vaddr     = eng->io_scratch_dsp + eng->io_lo.tokens_off;
                cmd.embd_in_vaddr    = (is_first && has_emb) ? (eng->io_scratch_dsp + eng->io_lo.embd_in_off) : 0ULL;
                cmd.ple_emb_vaddr    = (has_ple_layer && ple_synced) ? (eng->io_scratch_dsp + eng->io_lo.ple_emb_off) : 0ULL;
                cmd.hidden_out_vaddr = eng->io_scratch_dsp + eng->io_lo.hidden_out_off;
                cmd.logits_out_vaddr = (is_last && out_logits) ? (eng->io_scratch_dsp + eng->io_lo.logits_out_off) : 0ULL;
                cmd.out_tokens_vaddr = eng->io_scratch_dsp + eng->io_lo.out_tokens_off;
            }
            cmd.flags            = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_PROFILE_DETAIL;
            if (use_slices) {
                cmd.flags      |= Q4_STEP_FLAG_LAYER_RANGE;
                cmd.start_layer = (uint16_t)s0;
                cmd.end_layer   = (uint16_t)s1; /* half-open [s0, s1) canonical #135 */
            }
            if (is_first && has_emb)          cmd.flags |= Q4_STEP_FLAG_HAS_EMBD_IN;
            if (is_first && use_emb_override) cmd.flags |= Q4_STEP_FLAG_EMBD_OVERRIDE;
            if (use_mrope_3d) {
                cmd.mrope_mode   = 1u;
                cmd.pos_3d_vaddr = use_io_ctrl
                                 ? (eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, pos_3d))
                                 : (eng->io_scratch_dsp + eng->io_lo.pos_3d_off);
                cmd.flags       |= Q4_STEP_FLAG_MROPE_3D;
            }
            if (is_last && (out_logits || want_greedy)) cmd.flags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
            if (is_last && want_greedy)                 cmd.flags |= Q4_STEP_FLAG_GREEDY_ARGMAX;
            if (is_last && all_logits)                  cmd.flags |= Q4_STEP_FLAG_ALL_LOGITS;
            if (capture_taps)                 cmd.flags |= Q4_STEP_FLAG_CAPTURE_TAPS;
            if (eff_taps_local)               cmd.flags |= Q4_STEP_FLAG_TAPS_DSP_LOCAL;
            if (is_last && capture_taps)      cmd.flags |= Q4_STEP_FLAG_SAVE_R_TRUNK;
            if (verify_nomut)                 cmd.flags |= Q4_STEP_FLAG_VERIFY_NOMUT;
            if (tree != NULL) {
                cmd.flags |= Q4_STEP_FLAG_TREE_VERIFY;
                cmd.arg[5] = q4_pack_u8x8(tree->parent_idx);
                cmd.arg[6] = q4_pack_u8x8(tree->depth);
            }
            if (has_ple_layer && ple_synced)  cmd.flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
            if (eng->d05_active && n_tok >= 1u && n_tok <= Q4_D05_MAX_K) {
                cmd.flags |= Q4_STEP_FLAG_PREFETCH_D05;
            }
            cmd.flags = q4_engine_resolve_step_flags(eng, cmd.flags);
            if (eng->moe_top_k != eng->moe_k_train || eng->moe_norm_cal != Q4_MOE_CAL_OFF ||
                eng->moe_k_train != (uint8_t)Q4_TOP_K_EXPERTS) {
                cmd.moe_top_k    = eng->moe_top_k;
                cmd.moe_norm_cal = eng->moe_norm_cal;
                cmd.moe_k_train  = eng->moe_k_train;
            }
            if (eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF) {
                uint8_t lflags = Q4_LOOP_CMD_STRICT_LORA0;
                if (n_tok > 1u && !verify_nomut) lflags |= Q4_LOOP_CMD_PROMPT_LAST_ONLY;
                q4_host_cmd_set_loop(&cmd, (uint8_t)eng->active_loop_mode, lflags);
            } else if (eng->prefill_gpu_ready && eng->cfg.prefill_gpu_share > 0u &&
                       n_tok >= 16u && !verify_nomut) {
                /* Wave-10/11A: STRICT K>=16 prefill-only peel (0% decode K<16 / verify impact!) */
                uint32_t pct = eng->cfg.prefill_gpu_share;
                if (pct > 80u) pct = 80u;
                cmd.accel_mask     |= Q4_ACCEL_GPU_PREFILL_MOE;
                cmd.prefill_gpu_pct = (uint8_t)pct;
            } else if (eng->prefill_gpu_ready && eng->ecache) {
                /* Power hygiene: drop GPU governor back to DEFAULT immediately on K<16 decode/verify! */
                q4_ecache_set_gpu_idle(eng->ecache);
            }
            /* Never set Q4_STEP_FLAG_LM_HEAD_SHORTLIST on target FORWARD_TRUNK (#124: lossless verify!) */

            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            rc = eng_ring_submit(eng, &cmd, &cpl, 120000u);
            q4_ecache_release_dma40_pins(eng->ecache);
            sum_pcyc  += cpl.prof.total_pcycles;
            sum_mwait += cpl.prof.moe_miss_wait_pcycles;
            accum_dsp_prof(eng, &cpl.prof);
            if (rc == Q4_OK && is_last && eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF) {
                eng->turn_loop_tokens += (verify_nomut ? (uint64_t)n_tok : 1ULL);
            }
            if (rc != Q4_OK) {
                log_dsp_cmd_fail(eng, "Q4_OP_FORWARD_TRUNK", &cmd, rc, &cpl);
                break;
            }
            if (is_last) {
                final_seq_len = cpl.out_seq_len;
                last_cpl = cpl;
            }
            s0 = s1;
        }
        if (eng->prefill_gpu_ready && eng->ecache) {
        q4_ecache_set_gpu_idle(eng->ecache);
    }
    eng->last_dsp_pcycles      = sum_pcyc;
        eng->last_dsp_miss_pcycles = sum_mwait;
        if (eng_job >= 0) { (void)q4_engram_wait(eng->engram, eng_job); eng_job = -1; }
        if (eng_buf_owned) free(eng_buf);
        ple_finish_consumed_slot(eng, ple_slot_kind, start_pos + n_tok);
        if (rc != Q4_OK) return -1;
        if (want_greedy && out_rows > 0u) {
            if (q4_cpl_extract_greedy_inline(&last_cpl, out_rows, vocab, out_greedy_toks)) {
                /* Wave-9 A3 fast path: 0 dmabuf_sync, 0 logits memcpy, 0 CPU argmax! */
                if (out_used_inline) *out_used_inline = true;
            } else if (out_rows == 1u && last_cpl.n_out >= 1u && last_cpl.out_val[3] < vocab) {
                /* Older pre-Wave-9 DSP skeleton K=1 fallback directly via cpl.out_val[3] */
                out_greedy_toks[0] = (int32_t)last_cpl.out_val[3];
            } else {
                /* Older pre-Wave-9 DSP skeleton multi-row fallback via out_tokens (io_ctrl or io_scratch) */
                if (!eng->cfg.no_dmabuf_sync && active_sync_fd >= 0) dmabuf_sync_dir(active_sync_fd, false);
                const uint32_t *ot = use_io_ctrl
                                   ? eng->io_ctrl_host->out_tokens
                                   : (const uint32_t *)(eng->io_scratch_host + eng->io_lo.out_tokens_off);
                for (uint32_t r = 0u; r < out_rows; r++) {
                    out_greedy_toks[r] = (ot[r] < vocab) ? (int32_t)ot[r] : 0;
                }
            }
        } else if (out_logits && out_rows > 0) {
            if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, false);
            memcpy(out_logits, eng->io_scratch_host + eng->io_lo.logits_out_off,
                   (size_t)out_rows * vocab * sizeof(float));
        }
        if (!verify_nomut) {
            eng->kv_pos = final_seq_len ? final_seq_len : (start_pos + n_tok);
            eng->r_trunk_last_idx = n_tok - 1u;
            eng_hist_record(eng, start_pos, tokens, n_tok, hist_tokens, hist_len);
        } else {
            eng_hist_stash_verify(eng, start_pos, tokens, n_tok);
        }
        if (capture_taps) eng->taps_valid_pos = start_pos + n_tok;
        eng->last_token = tokens[n_tok - 1];
        return 0;
    }

#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        uint32_t out_rows = (out_logits || want_greedy) ? (all_logits ? n_tok : 1u) : 0u;
        if (want_greedy && out_rows > 8u) {
            if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
            if (eng_buf_owned) free(eng_buf);
            ple_finish_consumed_slot(eng, ple_slot_kind, start_pos + n_tok);
            return -1;
        }
        uint32_t toks_u32[Q4_LIVE_MAX_BATCH_K];
        uint32_t href_am_toks[8];
        memset(href_am_toks, 0, sizeof(href_am_toks));
        for (uint32_t i = 0; i < n_tok; i++) toks_u32[i] = (uint32_t)tokens[i];
        const uint32_t n_layers = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
        /* #1047 fast resume: publish any async T2 preloaded slots that finished in background (0 wait) */
        if (eng->ecache) (void)q4_ecache_flush_deferred_syncs(eng->ecache);
        const uint32_t lslice = eng->cfg.layer_slice;
        const bool use_slices = (lslice > 0u && lslice < n_layers);
        q4_cpl_t last_cpl; memset(&last_cpl, 0, sizeof(last_cpl));
        int rc = Q4_OK;
        uint32_t s0 = 0u;
        if (eng->cfg.diag_noplewait && eng->hw.has_engram && !eng_buf) {
            eng_buf = (float *)calloc((size_t)n_tok * Q4_PLE_TOTAL_DIM, sizeof(float));
            if (eng_buf) eng_buf_owned = true;
        }
        while (s0 < n_layers) {
            uint32_t s1 = n_layers;
            if (use_slices) {
                if (s0 == 0u && eng_buf && eng_job >= 0 && lslice > 1u && n_layers > Q4_PLE_LAYER_ID) {
                    s1 = Q4_PLE_LAYER_ID;
                } else if (s0 == Q4_PLE_LAYER_ID && lslice > Q4_PLE_LAYER_ID) {
                    s1 = lslice;
                } else {
                    s1 = s0 + lslice;
                }
                if (s1 > n_layers) s1 = n_layers;
            }
            const bool is_last = (s1 == n_layers);
            const bool has_ple_layer = (s0 <= Q4_PLE_LAYER_ID && s1 > Q4_PLE_LAYER_ID);
            if ((has_ple_layer || !use_slices) && eng_job >= 0) {
                uint64_t work_ns = 0ULL, wait_ns = 0ULL;
                (void)q4_engram_wait_ex(eng->engram, eng_job, &work_ns, &wait_ns);
                eng->ple_wait_ns += wait_ns;
                eng->ple_wait_calls++;
                if (work_ns > wait_ns) eng->ple_ovl_saved_ns += (work_ns - wait_ns);
                eng_job = -1;
            }
            q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.opcode           = Q4_OP_FORWARD_TRUNK;
            cmd.batch_k          = n_tok;
            cmd.pos_start        = start_pos;
            cmd.accel_mask       = Q4_ACCEL_NPU_DEFAULT;
            cmd.tokens_vaddr     = (uint64_t)(uintptr_t)toks_u32;
            cmd.ple_emb_vaddr    = (has_ple_layer && eng_buf) ? (uint64_t)(uintptr_t)eng_buf : 0ULL;
            cmd.logits_out_vaddr = (is_last && out_logits) ? (uint64_t)(uintptr_t)out_logits : 0ULL;
            cmd.out_tokens_vaddr = (is_last && want_greedy) ? (uint64_t)(uintptr_t)href_am_toks : 0ULL;
            cmd.flags            = 0u;
            if (use_slices) {
                cmd.flags      |= Q4_STEP_FLAG_LAYER_RANGE;
                cmd.start_layer = (uint16_t)s0;
                cmd.end_layer   = (uint16_t)s1;
            }
            if (is_last && (out_logits || want_greedy)) cmd.flags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
            if (is_last && want_greedy)                 cmd.flags |= Q4_STEP_FLAG_GREEDY_ARGMAX;
            if (is_last && all_logits)                  cmd.flags |= Q4_STEP_FLAG_ALL_LOGITS;
            if (capture_taps)               cmd.flags |= Q4_STEP_FLAG_CAPTURE_TAPS;
            if (capture_taps && verify_nomut && taps_dsp_local &&
                eng->has_df_mapped && !eng->spec_fused_unsupported &&
                ((eng->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT) != 0u)) {
                cmd.flags |= Q4_STEP_FLAG_TAPS_DSP_LOCAL;
            }
            if (is_last && capture_taps)    cmd.flags |= Q4_STEP_FLAG_SAVE_R_TRUNK;
            if (verify_nomut)               cmd.flags |= Q4_STEP_FLAG_VERIFY_NOMUT;
            if (tree != NULL) {
                cmd.flags |= Q4_STEP_FLAG_TREE_VERIFY;
                cmd.arg[5] = q4_pack_u8x8(tree->parent_idx);
                cmd.arg[6] = q4_pack_u8x8(tree->depth);
            }
            if (has_ple_layer && eng_buf)   cmd.flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
            cmd.flags = q4_engine_resolve_step_flags(eng, cmd.flags);
            if (eng->moe_top_k != eng->moe_k_train || eng->moe_norm_cal != Q4_MOE_CAL_OFF ||
                eng->moe_k_train != (uint8_t)Q4_TOP_K_EXPERTS) {
                cmd.moe_top_k    = eng->moe_top_k;
                cmd.moe_norm_cal = eng->moe_norm_cal;
                cmd.moe_k_train  = eng->moe_k_train;
            }
            if (eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF) {
                uint8_t lflags = Q4_LOOP_CMD_STRICT_LORA0;
                if (n_tok > 1u && !verify_nomut) lflags |= Q4_LOOP_CMD_PROMPT_LAST_ONLY;
                q4_host_cmd_set_loop(&cmd, (uint8_t)eng->active_loop_mode, lflags);
            } else if (eng->prefill_gpu_ready && eng->cfg.prefill_gpu_share > 0u &&
                       n_tok >= 16u && !verify_nomut) {
                /* Wave-10/11A: STRICT K>=16 prefill-only peel (0% decode K<16 / verify impact!) */
                uint32_t pct = eng->cfg.prefill_gpu_share;
                if (pct > 80u) pct = 80u;
                cmd.accel_mask     |= Q4_ACCEL_GPU_PREFILL_MOE;
                cmd.prefill_gpu_pct = (uint8_t)pct;
            } else if (eng->prefill_gpu_ready && eng->ecache) {
                /* Power hygiene: drop GPU governor back to DEFAULT immediately on K<16 decode/verify! */
                q4_ecache_set_gpu_idle(eng->ecache);
            }
            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            rc = q4_engine_forward_trunk(&eng->href_ctx, &cmd, &cpl);
            accum_dsp_prof(eng, &cpl.prof);
            if (rc == Q4_OK && is_last && eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF) {
                eng->turn_loop_tokens += (verify_nomut ? (uint64_t)n_tok : 1ULL);
            }
            if (rc != Q4_OK) {
                log_dsp_cmd_fail(eng, "Q4_OP_FORWARD_TRUNK", &cmd, rc, &cpl);
                break;
            }
            if (is_last) last_cpl = cpl;
            s0 = s1;
        }
        if (eng_job >= 0) { (void)q4_engram_wait(eng->engram, eng_job); eng_job = -1; }
        if (eng_buf_owned) free(eng_buf);
        ple_finish_consumed_slot(eng, ple_slot_kind, start_pos + n_tok);
        if (rc != Q4_OK) return -1;
        if (want_greedy && out_rows > 0u) {
            if (q4_cpl_extract_greedy_inline(&last_cpl, out_rows, vocab, out_greedy_toks)) {
                if (out_used_inline) *out_used_inline = true;
            } else {
                for (uint32_t r = 0u; r < out_rows; r++) {
                    out_greedy_toks[r] = (href_am_toks[r] < vocab) ? (int32_t)href_am_toks[r] : 0;
                }
            }
        }
        if (!verify_nomut) {
            eng->kv_pos = eng->href_state.seq_len;
            eng->r_trunk_last_idx = n_tok - 1u;
            eng_hist_record(eng, start_pos, tokens, n_tok, hist_tokens, hist_len);
        } else {
            eng_hist_stash_verify(eng, start_pos, tokens, n_tok);
        }
        if (capture_taps) eng->taps_valid_pos = start_pos + n_tok;
        eng->last_token = tokens[n_tok - 1];
        return 0;
    }
#endif

    float *tmp_ref_logits = want_greedy ? (float *)malloc((size_t)vocab * sizeof(float)) : NULL;
    if (want_greedy && !tmp_ref_logits) {
        if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
        if (eng_buf_owned) free(eng_buf);
        ple_finish_consumed_slot(eng, ple_slot_kind, start_pos + n_tok);
        return -1;
    }
    uint64_t st = eng->cur_state_hash;
    if (tree != NULL) {
        /* Wave-14C-2 CPU-ref mock tree verify: each node t hashes strictly from its tree parent
         * at logical pos = start_pos + depth[t], matching linear forward bit-for-bit on any path! */
        uint64_t node_hashes[Q4_TREE_MAX_NODES];
        memset(node_hashes, 0, sizeof(node_hashes));
        for (uint32_t i = 0u; i < n_tok; i++) {
            uint64_t parent_st = (i == 0u) ? eng->cur_state_hash : node_hashes[tree->parent_idx[i]];
            uint32_t p = start_pos + (uint32_t)tree->depth[i];
            uint64_t nst = mix64(parent_st ^ ((uint64_t)(uint32_t)tokens[i] + 0x9E3779B97F4A7C15ULL * (p + 1ULL)));
            node_hashes[i] = nst;
            eng->cpu_ref_verify_hashes[i] = nst;
            if (out_logits) {
                cpu_ref_fill_logits(eng->ascii_tok, nst, tokens[i], p, vocab, out_logits + (size_t)i * vocab, false, 0);
            } else if (want_greedy) {
                cpu_ref_fill_logits(eng->ascii_tok, nst, tokens[i], p, vocab, tmp_ref_logits, false, 0);
                out_greedy_toks[i] = q4_argmax_f32(tmp_ref_logits, vocab);
            }
            eng->last_token = tokens[i];
        }
        free(tmp_ref_logits);
        eng->cpu_ref_verify_k = n_tok;
        eng_hist_stash_verify(eng, start_pos, tokens, n_tok);
        if (capture_taps) eng->taps_valid_pos = eng->kv_pos;
        if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
        if (eng_buf_owned) free(eng_buf);
        ple_finish_consumed_slot(eng, ple_slot_kind, start_pos + n_tok);
        return 0;
    }
    for (uint32_t i = 0; i < n_tok; i++) {
        uint32_t p = start_pos + i;
        st = mix64(st ^ ((uint64_t)(uint32_t)tokens[i] + 0x9E3779B97F4A7C15ULL * (p + 1ULL)));
        if (verify_nomut && (eng->mock_fused_spec || eng->mock_tree_verify) && i < Q4_MAX_VERIFY_K) {
            eng->cpu_ref_verify_hashes[i] = st;
        }
        if (out_logits) {
            if (all_logits) {
                cpu_ref_fill_logits(eng->ascii_tok, st, tokens[i], p, vocab, out_logits + (size_t)i * vocab, false, 0);
            } else if (i + 1 == n_tok) {
                cpu_ref_fill_logits(eng->ascii_tok, st, tokens[i], p, vocab, out_logits, false, 0);
            }
        } else if (want_greedy) {
            if (all_logits && i < 8u) {
                cpu_ref_fill_logits(eng->ascii_tok, st, tokens[i], p, vocab, tmp_ref_logits, false, 0);
                out_greedy_toks[i] = q4_argmax_f32(tmp_ref_logits, vocab);
            } else if (!all_logits && i + 1 == n_tok) {
                cpu_ref_fill_logits(eng->ascii_tok, st, tokens[i], p, vocab, tmp_ref_logits, false, 0);
                out_greedy_toks[0] = q4_argmax_f32(tmp_ref_logits, vocab);
            }
        }
        eng->last_token = tokens[i];
    }
    free(tmp_ref_logits);
    if (verify_nomut && (eng->mock_fused_spec || eng->mock_tree_verify)) {
        eng->cpu_ref_verify_k = (n_tok <= Q4_MAX_VERIFY_K) ? n_tok : Q4_MAX_VERIFY_K;
        eng_hist_stash_verify(eng, start_pos, tokens, n_tok);
    } else {
        eng->cur_state_hash = st;
        eng->kv_pos = start_pos + n_tok;
        eng_hist_record(eng, start_pos, tokens, n_tok, hist_tokens, hist_len);
    }
    if (eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF) {
        uint32_t ltoks = verify_nomut ? n_tok : 1u;
        for (uint32_t li = 0u; li < ltoks; li++) {
            uint32_t passes = 1u;
            if (eng->active_loop_mode == Q4_LOOP_T2) passes = 2u;
            else if (eng->active_loop_mode == Q4_LOOP_T3) passes = 3u;
            else if (eng->active_loop_mode == Q4_LOOP_AUTO) {
                uint64_t h = mix64(st ^ (uint64_t)(start_pos + li));
                passes = ((h & 3ULL) == 0ULL) ? 1u : (((h & 3ULL) == 3ULL) ? 3u : 2u);
            }
            eng->turn_loop_passes += passes;
            if (passes == 1u) eng->turn_loop_p1++;
            else if (passes == 2u) eng->turn_loop_p2++;
            eng->turn_loop_tokens++;
        }
    }
    if (capture_taps) eng->taps_valid_pos = eng->kv_pos;

    if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
    if (eng_buf_owned) free(eng_buf);
    ple_finish_consumed_slot(eng, ple_slot_kind, start_pos + n_tok);
    return 0;
}

bool q4_engine_supports_layer_major(const q4_engine_t *eng) {
    return eng &&
           (eng->cfg.layer_major_prefill || eng->cfg.prefill_mode == Q4_PREFILL_TWO_PASS) &&
           eng->dsp_ring_active && eng->ring && eng->io_scratch_host;
}

int q4_engine_prefill_layer_major(q4_engine_t *eng,
                                  const int32_t *tokens,
                                  const uint32_t *chunk_lens,
                                  uint32_t n_chunks,
                                  uint32_t start_pos,
                                  const int32_t *hist_tokens,
                                  uint32_t mtp_start,
                                  bool want_mtp_r,
                                  float *out_logits) {
    if (!q4_engine_supports_layer_major(eng) || !tokens || !chunk_lens || n_chunks == 0u) return -1;
    uint32_t total_tok = 0u;
    for (uint32_t ci = 0u; ci < n_chunks; ci++) {
        if (chunk_lens[ci] == 0u || chunk_lens[ci] > Q4_LIVE_MAX_BATCH_K) return -1;
        total_tok += chunk_lens[ci];
    }
    if (atomic_load_explicit(&eng->power_mode, memory_order_acquire) == 0u) {
        (void)q4_engine_set_power_mode(eng, 1u);
    } else {
        atomic_store_explicit(&eng->last_activity_ns, q4_now_ns(), memory_order_relaxed);
    }
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (eng->kv_paged && start_pos + total_tok > 65536u) {
        (void)ensure_kv_idx_ext40(eng, start_pos + total_tok);
    }
#endif

    const size_t r_row_floats = (size_t)Q4_HC_STREAMS * Q4_HIDDEN_SIZE; /* 8192 */
    bool h_all_owned = false;
    float *H_all = NULL;
    if (eng->two_pass_arena.r_all && total_tok <= eng->two_pass_arena.layout.k_super) {
        H_all = eng->two_pass_arena.r_all;
    } else {
        H_all = (float *)malloc((size_t)total_tok * r_row_floats * sizeof(float));
        if (!H_all) return -1;
        h_all_owned = true;
    }

    float *ple_all = NULL;
    int eng_job = -1;
    if (!eng->cfg.diag_noplewait && eng->engram && q4_engram_header(eng->engram) && hist_tokens) {
        ple_all = (float *)malloc((size_t)total_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
        if (ple_all) {
            eng_job = q4_engram_prefetch_async(eng->engram, hist_tokens,
                                               (size_t)start_pos + (size_t)total_tok,
                                               (size_t)start_pos, (size_t)total_tok,
                                               ple_all, NULL);
        }
    }

    const uint32_t n_layers = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
    const uint32_t vocab    = eng->hw.vocab_size;
    const uint32_t band     = (eng->cfg.layer_slice > 0u && eng->cfg.layer_slice < n_layers)
                            ? eng->cfg.layer_slice : 1u;
    uint64_t sum_pcyc = 0ULL, sum_mwait = 0ULL;
    int rc = Q4_OK;

    for (uint32_t s0 = 0u; s0 < n_layers && rc == Q4_OK; ) {
        uint32_t s1 = (s0 + band < n_layers) ? (s0 + band) : n_layers;
        if (s0 == 0u && s1 > Q4_PLE_LAYER_ID && eng_job >= 0 && n_layers > Q4_PLE_LAYER_ID) {
            s1 = Q4_PLE_LAYER_ID; /* Layer 0 hides async Engram O_DIRECT reads for all chunks */
        }
        const bool is_first = (s0 == 0u);
        const bool is_last  = (s1 == n_layers);
        const bool has_ple  = (s0 <= Q4_PLE_LAYER_ID && Q4_PLE_LAYER_ID < s1);

        if (has_ple && eng_job >= 0) {
            uint64_t pw0 = q4_now_ns();
            (void)q4_engram_wait(eng->engram, eng_job);
            eng->ple_wait_ns += q4_now_ns() - pw0;
            eng->ple_wait_calls++;
            eng_job = -1;
        }

        uint32_t off = 0u;
        for (uint32_t ci = 0u; ci < n_chunks; ci++) {
            const uint32_t tk = chunk_lens[ci];
            const uint32_t cpos = start_pos + off;
            const bool is_last_chunk = (ci + 1u == n_chunks);
            const bool need_mtp = is_last && want_mtp_r && (cpos >= mtp_start);
            if (q4_engine_abort_requested(eng)) { rc = -1; break; }

            bool has_emb = false, use_emb_override = false, use_mrope_3d = false;
            if (is_first) {
                uint32_t *t_dst = (uint32_t *)(eng->io_scratch_host + eng->io_lo.tokens_off);
                for (uint32_t i = 0u; i < tk; i++) t_dst[i] = (uint32_t)tokens[off + i];
                float *e_dst = (float *)(eng->io_scratch_host + eng->io_lo.embd_in_off);
                if (eng->engram &&
                    q4_engram_read_token_embd(eng->engram, tokens + off, tk, e_dst, NULL) == 0) {
                    has_emb = true;
                }
                if (eng->vis_active && eng->vis_emb_rows && cpos < eng->vis_n_prompt) {
                    for (uint32_t i = 0u; i < tk; i++) {
                        uint32_t c = cpos + i;
                        if (c < eng->vis_n_prompt && eng->vis_emb_rows[c]) {
                            if (!has_emb) {
                                memset(e_dst, 0, (size_t)tk * Q4_HIDDEN_SIZE * sizeof(float));
                                has_emb = true;
                            }
                            memcpy(e_dst + (size_t)i * Q4_HIDDEN_SIZE, eng->vis_emb_rows[c],
                                   Q4_HIDDEN_SIZE * sizeof(float));
                            use_emb_override = true;
                        }
                    }
                }
            } else {
                memcpy(eng->io_scratch_host + eng->io_lo.residual_io_off,
                       H_all + (size_t)off * r_row_floats,
                       (size_t)tk * r_row_floats * sizeof(float));
            }
            if (eng->vis_active && (cpos < eng->vis_n_prompt || eng->vis_mrope_delta != 0)) {
                int32_t *p3 = (int32_t *)(eng->io_scratch_host + eng->io_lo.pos_3d_off);
                for (uint32_t i = 0u; i < tk; i++) {
                    uint32_t c = cpos + i;
                    if (c < eng->vis_n_prompt && eng->vis_pos3d) {
                        p3[3u*i + 0u] = eng->vis_pos3d[3u*c + 0u];
                        p3[3u*i + 1u] = eng->vis_pos3d[3u*c + 1u];
                        p3[3u*i + 2u] = eng->vis_pos3d[3u*c + 2u];
                    } else {
                        int32_t sp = (int32_t)c + eng->vis_mrope_delta;
                        if (sp < 0) sp = 0;
                        p3[3u*i + 0u] = p3[3u*i + 1u] = p3[3u*i + 2u] = sp;
                    }
                }
                use_mrope_3d = true;
            }
            bool ple_ready = false;
            if (has_ple) {
                if (eng->cfg.diag_noplewait && eng->hw.has_engram) {
                    memset(eng->io_scratch_host + eng->io_lo.ple_emb_off, 0,
                           (size_t)tk * Q4_PLE_TOTAL_DIM * sizeof(float));
                    ple_ready = true;
                } else if (ple_all) {
                    memcpy(eng->io_scratch_host + eng->io_lo.ple_emb_off,
                           ple_all + (size_t)off * Q4_PLE_TOTAL_DIM,
                           (size_t)tk * Q4_PLE_TOTAL_DIM * sizeof(float));
                    ple_ready = true;
                }
            }
            if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);

            q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.opcode           = Q4_OP_FORWARD_TRUNK;
            cmd.batch_k          = tk;
            cmd.pos_start        = cpos;
            cmd.accel_mask       = Q4_ACCEL_NPU_DEFAULT;
            cmd.tokens_vaddr     = eng->io_scratch_dsp + eng->io_lo.tokens_off;
            cmd.ple_emb_vaddr    = ple_ready ? (eng->io_scratch_dsp + eng->io_lo.ple_emb_off) : 0ULL;
            cmd.logits_out_vaddr = (is_last && is_last_chunk && out_logits)
                                 ? (eng->io_scratch_dsp + eng->io_lo.logits_out_off) : 0ULL;
            cmd.out_tokens_vaddr = eng->io_scratch_dsp + eng->io_lo.out_tokens_off;
            cmd.flags            = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_PROFILE_DETAIL |
                                   Q4_STEP_FLAG_LAYER_RANGE;
            cmd.start_layer      = (uint16_t)s0;
            cmd.end_layer        = (uint16_t)s1;
            if (is_first) {
                cmd.embd_in_vaddr = has_emb ? (eng->io_scratch_dsp + eng->io_lo.embd_in_off) : 0ULL;
                if (has_emb)          cmd.flags |= Q4_STEP_FLAG_HAS_EMBD_IN;
                if (use_emb_override) cmd.flags |= Q4_STEP_FLAG_EMBD_OVERRIDE;
            } else {
                cmd.embd_in_vaddr = eng->io_scratch_dsp + eng->io_lo.residual_io_off;
                cmd.flags        |= Q4_STEP_FLAG_RESIDUAL_IN;
            }
            if (!is_last) {
                cmd.hidden_out_vaddr = eng->io_scratch_dsp + eng->io_lo.residual_io_off;
                cmd.flags           |= Q4_STEP_FLAG_RESIDUAL_OUT;
            } else {
                cmd.hidden_out_vaddr = eng->io_scratch_dsp + eng->io_lo.hidden_out_off;
                if (is_last_chunk && out_logits) cmd.flags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
                if (need_mtp) cmd.flags |= Q4_STEP_FLAG_CAPTURE_TAPS | Q4_STEP_FLAG_SAVE_R_TRUNK;
            }
            if (use_mrope_3d) {
                cmd.mrope_mode   = 1u;
                cmd.pos_3d_vaddr = eng->io_scratch_dsp + eng->io_lo.pos_3d_off;
                cmd.flags       |= Q4_STEP_FLAG_MROPE_3D;
            }
            if (ple_ready)                 cmd.flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
            cmd.flags = q4_engine_resolve_step_flags(eng, cmd.flags);
            if (eng->moe_top_k != eng->moe_k_train || eng->moe_norm_cal != Q4_MOE_CAL_OFF ||
                eng->moe_k_train != (uint8_t)Q4_TOP_K_EXPERTS) {
                cmd.moe_top_k    = eng->moe_top_k;
                cmd.moe_norm_cal = eng->moe_norm_cal;
                cmd.moe_k_train  = eng->moe_k_train;
            }
            if (is_last_chunk && eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF) {
                q4_host_cmd_set_loop(&cmd, (uint8_t)eng->active_loop_mode,
                                     (uint8_t)(Q4_LOOP_CMD_PROMPT_LAST_ONLY | Q4_LOOP_CMD_STRICT_LORA0));
            } else if (eng->cfg.prefill_mode != Q4_PREFILL_TWO_PASS &&
                       eng->prefill_gpu_ready && eng->cfg.prefill_gpu_share > 0u && tk >= 16u) {
                uint32_t pct = eng->cfg.prefill_gpu_share;
                if (pct > 80u) pct = 80u;
                cmd.accel_mask     |= Q4_ACCEL_GPU_PREFILL_MOE;
                cmd.prefill_gpu_pct = (uint8_t)pct;
            }

            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            rc = eng_ring_submit(eng, &cmd, &cpl, 120000u);
            q4_ecache_release_dma40_pins(eng->ecache);
            sum_pcyc  += cpl.prof.total_pcycles;
            sum_mwait += cpl.prof.moe_miss_wait_pcycles;
            accum_dsp_prof(eng, &cpl.prof);
            if (rc == Q4_OK && is_last && is_last_chunk &&
                eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF) {
                eng->turn_loop_tokens += 1ULL;
            }
            if (rc != Q4_OK) {
                log_dsp_cmd_fail(eng, "Q4_OP_FORWARD_TRUNK_LM", &cmd, rc, &cpl);
                break;
            }
            if (!is_last) {
                if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, false);
                memcpy(H_all + (size_t)off * r_row_floats,
                       eng->io_scratch_host + eng->io_lo.residual_io_off,
                       (size_t)tk * r_row_floats * sizeof(float));
            } else {
                eng->kv_pos = cpl.out_seq_len ? cpl.out_seq_len : (cpos + tk);
                if (need_mtp) {
                    eng->taps_valid_pos = eng->kv_pos;
                    uint32_t n_cu = is_last_chunk ? (tk > 0u ? tk - 1u : 0u) : tk;
                    if (n_cu > 0u) {
                        (void)q4_engine_mtp_catchup(eng, tokens + off + 1u, n_cu, cpos);
                    }
                }
                if (is_last_chunk && out_logits && vocab > 0u) {
                    if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, false);
                    memcpy(out_logits, eng->io_scratch_host + eng->io_lo.logits_out_off,
                           (size_t)vocab * sizeof(float));
                }
            }
            off += tk;
        }
        s0 = s1;
    }

    if (eng->prefill_gpu_ready && eng->ecache) {
        q4_ecache_set_gpu_idle(eng->ecache);
    }
    eng->last_dsp_pcycles      = sum_pcyc;
    eng->last_dsp_miss_pcycles = sum_mwait;
    if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
    free(ple_all);
    if (h_all_owned) free(H_all);
    if (rc == Q4_OK) {
        eng_hist_record(eng, start_pos, tokens, total_tok, hist_tokens, (size_t)(start_pos + total_tok));
    }
    return (rc == Q4_OK) ? 0 : -1;
}

bool q4_engine_supports_two_pass(const q4_engine_t *eng) {
    return eng && eng->cfg.prefill_mode == Q4_PREFILL_TWO_PASS && eng->two_pass_arena.base_ptr != NULL;
}

void q4_engine_reset_two_pass_turn_stats(q4_engine_t *eng) {
    if (!eng) return;
    eng->two_pass_stats.two_pass_super_chunks   = 0ULL;
    eng->two_pass_stats.two_pass_sub_chunks     = 0ULL;
    eng->two_pass_stats.two_pass_tokens         = 0ULL;
    eng->two_pass_stats.two_pass_csr_layers     = 0ULL;
    eng->two_pass_stats.two_pass_dense_layers   = 0ULL;
    eng->two_pass_stats.two_pass_active_experts = 0ULL;
    eng->two_pass_stats.two_pass_routed_pairs   = 0ULL;
    eng->two_pass_stats.two_pass_hmx_pairs      = 0ULL;
    eng->two_pass_stats.two_pass_arena_sync_calls      = 0ULL;
    eng->two_pass_stats.two_pass_ctrl_sync_calls       = 0ULL;
    eng->two_pass_stats.two_pass_io_scratch_sync_calls = 0ULL;
    eng->two_pass_stats.two_pass_oracle_prefetches     = 0ULL;
    eng->two_pass_stats.two_pass_l39_skipped_supers    = 0ULL;
    eng->two_pass_stats.two_pass_l39_last_tok_only     = 0ULL;
    eng->two_pass_stats.two_pass_gpu_layers            = 0ULL;
    eng->two_pass_stats.two_pass_gpu_experts           = 0ULL;
    eng->two_pass_stats.two_pass_gpu_pairs             = 0ULL;
    eng->two_pass_stats.two_pass_gpu_fallbacks         = 0ULL;
    eng->two_pass_stats.two_pass_gpu_launch_ns         = 0ULL;
    eng->two_pass_stats.two_pass_gpu_wait_ns           = 0ULL;
    eng->two_pass_stats.two_pass_gpu_npu_ovl_ns        = 0ULL;
    eng->two_pass_stats.two_pass_gpu_sync_ns           = 0ULL;
    eng->two_pass_stats.two_pass_gpu_pingpong_layers   = 0ULL;
    eng->two_pass_stats.two_pass_gdn_full_stok_cmds    = 0ULL;
    eng->two_pass_stats.two_pass_qsa_full_stok_cmds    = 0ULL;
    eng->two_pass_stats.moe_avg_m_per_expert    = 0.0;
    if (eng->tp_gpu_vk) q4_tier2_gpu_reset_pass_b_prof(eng->tp_gpu_vk);
}

void q4_engine_get_two_pass_stats(const q4_engine_t *eng, q4_two_pass_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eng) return;
    *out = eng->two_pass_stats;
}

static int engine_mtp_catchup_at(q4_engine_t *eng,
                                 const int32_t *next_tokens,
                                 uint32_t n_tok,
                                 uint32_t start_pos,
                                 uint64_t r_trunk_va);
static int engine_dflash2_ingest_at(q4_engine_t *eng,
                                    uint32_t n_tok,
                                    uint32_t start_pos,
                                    uint64_t taps_va,
                                    bool taps_dsp_local);

typedef struct tp_live_run_ctx {
    q4_engine_t   *eng;
    const int32_t *tokens;
    uint32_t       total_tok;
    uint32_t       start_pos;
    const int32_t *hist_tokens;
    uint32_t       mtp_start;
    bool           want_mtp_r;
    bool           want_df2_taps;
    uint32_t       df_start;
    uint64_t       df_taps_va;
    bool           df_taps_local;
    uint32_t       sub_cap;
    bool           is_href;
    float         *ple_all;
    uint32_t       ple_cap_tok;
    int            eng_job;
    uint64_t       sum_pcyc;
    uint64_t       sum_mwait;
    uint32_t       tokens_u32[Q4_TWO_PASS_SUB_CHUNK_MAX];
    int32_t        pos3d_tmp[Q4_TWO_PASS_SUB_CHUNK_MAX * 3u];
    /* #916: Pass B NPU || Adreno CoopMat FP16 scratch buffers & pinned T2 slots */
    bool           gpu_pb_enabled;
    uint16_t      *pb_npu_tok;
    float         *pb_npu_w;
    uint16_t      *pb_gpu_tok;
    float         *pb_gpu_w;
    uint32_t       pb_pinned_t2[Q4_NUM_EXPERTS];
    uint32_t       pb_n_pinned_t2;
    uint64_t       pb_inflight_ygpu_va;
    /* #1327: Adaptive Pass-B GPU fraction controller + per-layer timing snapshot */
    q4_pb_gpu_adapt_ctrl_t pb_adapt;
    uint64_t       pb_last_hw_ns;
    uint64_t       pb_last_wall_ns;
    bool           pb_layer_snap_valid;
    /* #1327: Greedy inline lm_head argmax target */
    int32_t       *out_greedy_tok;
    bool          *out_used_greedy_inline;
} tp_live_run_ctx_t;

static int tp_live_fallback_chunked(void *vctx, float *out_logits) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    if (c->eng_job >= 0) {
        (void)q4_engram_wait(eng->engram, c->eng_job);
        c->eng_job = -1;
    }
    uint32_t off = 0u;
    while (off < c->total_tok) {
        if (q4_engine_abort_requested(eng)) return -1;
        uint32_t tk = c->total_tok - off;
        if (tk > c->sub_cap) tk = c->sub_cap;
        uint32_t abs_p = c->start_pos + off;
        if (c->want_mtp_r && c->mtp_start > abs_p && abs_p + tk > c->mtp_start) {
            tk = c->mtp_start - abs_p;
        }
        bool is_last = (off + tk == c->total_tok);
        bool need_mtp = c->want_mtp_r && (abs_p >= c->mtp_start);
        bool need_df  = c->want_df2_taps && eng->hw.has_dflash2 &&
                        ((uint64_t)abs_p + (uint64_t)tk > (uint64_t)c->df_start);
        int rc;
        if (is_last && !out_logits && c->out_greedy_tok != NULL) {
            rc = q4_engine_forward_greedy(eng, c->tokens + off, tk, abs_p,
                                          c->hist_tokens, (size_t)(abs_p + tk),
                                          false, need_mtp || need_df,
                                          c->out_greedy_tok, c->out_used_greedy_inline);
        } else {
            rc = q4_engine_forward(eng, c->tokens + off, tk, abs_p,
                                   c->hist_tokens, (size_t)(abs_p + tk),
                                   false, need_mtp || need_df, is_last ? out_logits : NULL);
        }
        if (rc != 0) return rc;
        if (need_df) {
            if (q4_engine_dflash2_ingest(eng, tk, abs_p) != 0) return -1;
        }
        if (need_mtp) {
            uint32_t n_cu = is_last ? ((tk > 0u) ? (tk - 1u) : 0u) : tk;
            if (n_cu > 0u) {
                (void)q4_engine_mtp_catchup(eng, c->tokens + off + 1u, n_cu, abs_p);
            }
        }
        off += tk;
    }
    return 0;
}

static int tp_live_embed_init(void *vctx, uint32_t tok_off, uint32_t k_len, float *r_all_dst) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    if (c->eng_job >= 0) {
        (void)q4_engram_wait(eng->engram, c->eng_job);
        c->eng_job = -1;
    }
#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (!c->is_href && eng->kv_paged && c->start_pos + tok_off + k_len > 65536u) {
        (void)ensure_kv_idx_ext40(eng, c->start_pos + tok_off + k_len);
    }
#endif

    /* Reuse arena->x_moe ([k_super, 2048] FP32, free before Layer 0 Pass A) as emb scratch (0 B RAM!) */
    float *emb_tmp = eng->two_pass_arena.x_moe;
    if (!emb_tmp || k_len > eng->two_pass_arena.layout.k_super) return -1;

    bool has_emb = false;
#if defined(Q4_USE_DSP_HOST_REF)
    if (c->is_href) {
        uint32_t done = 0u;
        while (done < k_len) {
            uint32_t take = k_len - done;
            if (take > Q4_TWO_PASS_SUB_CHUNK_MAX) take = Q4_TWO_PASS_SUB_CHUNK_MAX;
            for (uint32_t i = 0u; i < take; i++) {
                c->tokens_u32[i] = (uint32_t)c->tokens[tok_off + done + i];
            }
            q4_cmd_t ecmd;
            memset(&ecmd, 0, sizeof(ecmd));
            ecmd.tokens_vaddr = (uint64_t)(uintptr_t)c->tokens_u32;
            if (q4_load_token_embd_f32(&eng->href_ctx, &ecmd, take,
                                       emb_tmp + (size_t)done * Q4_HIDDEN_SIZE) != Q4_OK) {
                return -1;
            }
            done += take;
        }
        has_emb = true;
    }
#endif
    if (!has_emb) {
        if (!eng->engram ||
            q4_engram_read_token_embd(eng->engram, c->tokens + tok_off, k_len, emb_tmp, NULL) != 0) {
            return -1;
        }
        has_emb = true;
    }

    if (eng->vis_active && eng->vis_emb_rows) {
        const uint32_t base_pos = c->start_pos + tok_off;
        for (uint32_t i = 0u; i < k_len; i++) {
            uint32_t abs_p = base_pos + i;
            if (abs_p < eng->vis_n_prompt && eng->vis_emb_rows[abs_p]) {
                memcpy(emb_tmp + (size_t)i * Q4_HIDDEN_SIZE, eng->vis_emb_rows[abs_p],
                       Q4_HIDDEN_SIZE * sizeof(float));
            }
        }
    }

    /* Bit-exact 4-stream residual broadcast matching dsp/q4_engine.c:3581-3587 */
    const size_t r_row = (size_t)Q4_HC_STREAMS * Q4_HIDDEN_SIZE;
    for (uint32_t t = 0u; t < k_len; t++) {
        const float *et = emb_tmp + (size_t)t * Q4_HIDDEN_SIZE;
        float       *rt = r_all_dst + (size_t)t * r_row;
        for (uint32_t s = 0u; s < Q4_HC_STREAMS; s++) {
            memcpy(rt + (size_t)s * Q4_HIDDEN_SIZE, et, Q4_HIDDEN_SIZE * sizeof(float));
        }
    }

    /* Kick async O_DIRECT Engram PLE prefetch for this super-chunk -> hidden behind Layer 0! */
    if (!eng->cfg.diag_noplewait && eng->engram && q4_engram_header(eng->engram) &&
        c->hist_tokens && c->ple_all && k_len <= c->ple_cap_tok) {
        c->eng_job = q4_engram_prefetch_async(eng->engram, c->hist_tokens,
                                              (size_t)c->start_pos + (size_t)tok_off + (size_t)k_len,
                                              (size_t)c->start_pos + (size_t)tok_off, (size_t)k_len,
                                              c->ple_all, NULL);
    }
    return 0;
}

static int tp_live_prepare_pass_a_sub(void *vctx, uint32_t layer_id, uint32_t tok_off,
                                      uint32_t sub_off, uint32_t sub_k,
                                      uint64_t *out_tokens_va, uint64_t *out_ple_va,
                                      uint64_t *out_pos3d_va, uint64_t *out_taps_va,
                                      uint32_t *io_flags) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    (void)out_taps_va;
    (void)io_flags;
    if (q4_engine_abort_requested(eng)) return -1;

    if (layer_id == Q4_PLE_LAYER_ID && sub_off == 0u && c->eng_job >= 0) {
        uint64_t work_ns = 0ULL, wait_ns = 0ULL;
        (void)q4_engram_wait_ex(eng->engram, c->eng_job, &work_ns, &wait_ns);
        eng->ple_wait_ns += wait_ns;
        eng->ple_wait_calls++;
        if (work_ns > wait_ns) eng->ple_ovl_saved_ns += (work_ns - wait_ns);
        c->eng_job = -1;
    }

    const uint32_t cpos = c->start_pos + tok_off + sub_off;
    if (!c->is_href) {
        const bool has_ple = (layer_id == Q4_PLE_LAYER_ID) &&
                             ((eng->cfg.diag_noplewait && eng->hw.has_engram) || c->ple_all != NULL);
        const bool has_pos3d = eng->vis_active &&
                               (cpos < eng->vis_n_prompt || eng->vis_mrope_delta != 0);
        if (has_ple) {
            if (eng->cfg.diag_noplewait && eng->hw.has_engram) {
                memset(eng->io_scratch_host + eng->io_lo.ple_emb_off, 0,
                       (size_t)sub_k * Q4_PLE_TOTAL_DIM * sizeof(float));
                *out_ple_va = eng->io_scratch_dsp + eng->io_lo.ple_emb_off;
            } else if (c->ple_all) {
                memcpy(eng->io_scratch_host + eng->io_lo.ple_emb_off,
                       c->ple_all + (size_t)sub_off * Q4_PLE_TOTAL_DIM,
                       (size_t)sub_k * Q4_PLE_TOTAL_DIM * sizeof(float));
                *out_ple_va = eng->io_scratch_dsp + eng->io_lo.ple_emb_off;
            }
        }
        if (has_pos3d) {
            int32_t *p3 = (int32_t *)(eng->io_scratch_host + eng->io_lo.pos_3d_off);
            for (uint32_t i = 0u; i < sub_k; i++) {
                uint32_t abs_p = cpos + i;
                if (abs_p < eng->vis_n_prompt && eng->vis_pos3d) {
                    p3[3u * i + 0u] = eng->vis_pos3d[3u * abs_p + 0u];
                    p3[3u * i + 1u] = eng->vis_pos3d[3u * abs_p + 1u];
                    p3[3u * i + 2u] = eng->vis_pos3d[3u * abs_p + 2u];
                } else {
                    int32_t sp = (int32_t)abs_p + eng->vis_mrope_delta;
                    if (sp < 0) sp = 0;
                    p3[3u * i + 0u] = p3[3u * i + 1u] = p3[3u * i + 2u] = sp;
                }
            }
            *out_pos3d_va = eng->io_scratch_dsp + eng->io_lo.pos_3d_off;
        }
        /* #843: Skip dead 96 MiB io_scratch DMA_BUF_IOCTL_SYNC on non-PLE / non-vision
         * layers (cuts 1,280 -> 32 syncs = -120 GiB synced on P=2000!). */
        if (q4_two_pass_pass_a_needs_io_sync(layer_id, has_ple, has_pos3d)) {
            uint32_t *t_dst = (uint32_t *)(eng->io_scratch_host + eng->io_lo.tokens_off);
            for (uint32_t i = 0u; i < sub_k; i++) {
                t_dst[i] = (uint32_t)c->tokens[tok_off + sub_off + i];
            }
            *out_tokens_va = eng->io_scratch_dsp + eng->io_lo.tokens_off;
            if (!eng->cfg.no_dmabuf_sync) {
                dmabuf_sync_dir(eng->io_scratch_fd, true);
                eng->two_pass_stats.two_pass_io_scratch_sync_calls++;
            }
        }
    } else {
        for (uint32_t i = 0u; i < sub_k; i++) {
            c->tokens_u32[i] = (uint32_t)c->tokens[tok_off + sub_off + i];
        }
        *out_tokens_va = (uint64_t)(uintptr_t)c->tokens_u32;
        if (layer_id == Q4_PLE_LAYER_ID && c->ple_all) {
            if (eng->cfg.diag_noplewait && eng->hw.has_engram) {
                memset(c->ple_all + (size_t)sub_off * Q4_PLE_TOTAL_DIM, 0,
                       (size_t)sub_k * Q4_PLE_TOTAL_DIM * sizeof(float));
            }
            *out_ple_va = (uint64_t)(uintptr_t)(c->ple_all + (size_t)sub_off * Q4_PLE_TOTAL_DIM);
        }
        if (eng->vis_active && (cpos < eng->vis_n_prompt || eng->vis_mrope_delta != 0)) {
            for (uint32_t i = 0u; i < sub_k; i++) {
                uint32_t abs_p = cpos + i;
                if (abs_p < eng->vis_n_prompt && eng->vis_pos3d) {
                    c->pos3d_tmp[3u * i + 0u] = eng->vis_pos3d[3u * abs_p + 0u];
                    c->pos3d_tmp[3u * i + 1u] = eng->vis_pos3d[3u * abs_p + 1u];
                    c->pos3d_tmp[3u * i + 2u] = eng->vis_pos3d[3u * abs_p + 2u];
                } else {
                    int32_t sp = (int32_t)abs_p + eng->vis_mrope_delta;
                    if (sp < 0) sp = 0;
                    c->pos3d_tmp[3u * i + 0u] = c->pos3d_tmp[3u * i + 1u] = c->pos3d_tmp[3u * i + 2u] = sp;
                }
            }
            *out_pos3d_va = (uint64_t)(uintptr_t)c->pos3d_tmp;
        }
    }
    return 0;
}

static int tp_live_submit_cmd(void *vctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    if (!c->is_href) {
        int rc = eng_ring_submit(eng, cmd, out_cpl, 120000u);
        q4_ecache_release_dma40_pins(eng->ecache);
        c->sum_pcyc  += out_cpl->prof.total_pcycles;
        c->sum_mwait += out_cpl->prof.moe_miss_wait_pcycles;
        accum_dsp_prof(eng, &out_cpl->prof);
        if (rc != Q4_OK && rc != Q4_ERR_BAD_OPCODE && out_cpl->status != Q4_ERR_BAD_OPCODE) {
            const char *op_name = (cmd->opcode == Q4_OP_TWO_PASS_DENSE_PRE)  ? "Q4_OP_TWO_PASS_DENSE_PRE"
                                : (cmd->opcode == Q4_OP_TWO_PASS_DENSE_POST) ? "Q4_OP_TWO_PASS_DENSE_POST"
                                : (cmd->opcode == Q4_OP_TWO_PASS_PASS_A)     ? "Q4_OP_TWO_PASS_PASS_A"
                                : (cmd->opcode == Q4_OP_TWO_PASS_PASS_B)     ? "Q4_OP_TWO_PASS_PASS_B"
                                : "Q4_OP_TWO_PASS_EPILOGUE";
            log_dsp_cmd_fail(eng, op_name, cmd, rc, out_cpl);
        }
        return rc;
    }
#if defined(Q4_USE_DSP_HOST_REF)
    {
        int rc = Q4_ERR_BAD_OPCODE;
        if (cmd->opcode == Q4_OP_TWO_PASS_DENSE_PRE) {
            rc = q4_engine_two_pass_dense_pre
               ? q4_engine_two_pass_dense_pre(&eng->href_ctx, cmd, out_cpl) : Q4_ERR_BAD_OPCODE;
        } else if (cmd->opcode == Q4_OP_TWO_PASS_DENSE_POST) {
            rc = q4_engine_two_pass_dense_post
               ? q4_engine_two_pass_dense_post(&eng->href_ctx, cmd, out_cpl) : Q4_ERR_BAD_OPCODE;
        } else if (cmd->opcode == Q4_OP_TWO_PASS_PASS_A) {
            rc = q4_engine_two_pass_pass_a
               ? q4_engine_two_pass_pass_a(&eng->href_ctx, cmd, out_cpl) : Q4_ERR_BAD_OPCODE;
        } else if (cmd->opcode == Q4_OP_TWO_PASS_PASS_B) {
            rc = q4_engine_two_pass_pass_b
               ? q4_engine_two_pass_pass_b(&eng->href_ctx, cmd, out_cpl) : Q4_ERR_BAD_OPCODE;
        } else if (cmd->opcode == Q4_OP_TWO_PASS_EPILOGUE) {
            rc = q4_engine_two_pass_epilogue
               ? q4_engine_two_pass_epilogue(&eng->href_ctx, cmd, out_cpl) : Q4_ERR_BAD_OPCODE;
        }
        out_cpl->status = rc;
        accum_dsp_prof(eng, &out_cpl->prof);
        return rc;
    }
#else
    (void)cmd;
    out_cpl->status = Q4_ERR_BAD_OPCODE;
    return Q4_ERR_BAD_OPCODE;
#endif
}

static void tp_live_sync_arena(void *vctx, bool to_device) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    if (!c->is_href && !eng->cfg.no_dmabuf_sync && eng->two_pass_arena.dmabuf_fd >= 0) {
        dmabuf_sync_dir(eng->two_pass_arena.dmabuf_fd, to_device);
    }
}

static void tp_live_sync_ctrl(void *vctx, bool to_device) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    if (c->is_href || eng->cfg.no_dmabuf_sync) return;
    if (eng->two_pass_arena.ctrl_va_mapped && eng->two_pass_arena.ctrl_dmabuf_fd >= 0) {
        dmabuf_sync_dir(eng->two_pass_arena.ctrl_dmabuf_fd, to_device);
    } else if (eng->two_pass_arena.dmabuf_fd >= 0) {
        dmabuf_sync_dir(eng->two_pass_arena.dmabuf_fd, to_device);
    }
}

static uint32_t tp_live_on_pass_a_sub_done(void *vctx, uint32_t layer_id, uint32_t sub_off,
                                           uint32_t sub_k, const uint16_t *router_idx_sub,
                                           uint32_t top_k) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    (void)sub_off;
    if (!eng || !eng->ecache || !router_idx_sub || sub_k == 0u || top_k == 0u) return 0u;
    return q4_ecache_prefetch_exact_async(eng->ecache, layer_id, router_idx_sub, sub_k * top_k);
}

static void tp_live_on_pass_a_flush_hint(void *vctx, uint32_t layer_id) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    (void)layer_id;
    if (eng && eng->ecache) {
        (void)q4_ecache_kick_deferred_flush_async(eng->ecache);
    }
}

static void tp_live_before_pass_b(void *vctx, uint32_t layer_id) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    (void)layer_id;
    if (eng && eng->ecache) {
        (void)q4_ecache_flush_deferred_syncs(eng->ecache);
    }
}

static void tp_audit_sync_dmabuf_read_cb(int32_t fd) {
    dmabuf_sync_dir(fd, false);
}

static int tp_live_gpu_pass_b_launch_impl(void *vctx, uint32_t layer_id, uint32_t s_tok,
                                          uint32_t x_moe_tok_off, size_t ygpu_byte_off,
                                          bool is_pingpong,
                                          const q4_two_pass_csr_t *full_csr,
                                          const uint16_t *full_csr_tok, const float *full_csr_w,
                                          uint32_t *io_arena_csr_off, uint16_t *io_arena_csr_tok,
                                          float *io_arena_csr_w,
                                          uint32_t *out_npu_pairs, uint32_t *out_gpu_experts,
                                          uint32_t *out_gpu_pairs, bool *out_gpu_launched) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c ? c->eng : NULL;
    if (out_gpu_launched) *out_gpu_launched = false;
    if (out_gpu_experts)  *out_gpu_experts  = 0u;
    if (out_gpu_pairs)    *out_gpu_pairs    = 0u;
    if (out_npu_pairs)    *out_npu_pairs    = full_csr ? full_csr->total_pairs : 0u;

    if (!c || !c->gpu_pb_enabled || !eng || !eng->tp_gpu_vk || !eng->ecache || !eng->rm_experts ||
        !c->pb_npu_tok || !c->pb_npu_w || !c->pb_gpu_tok || !c->pb_gpu_w ||
        !full_csr || !full_csr_tok || !full_csr_w || full_csr->total_pairs == 0u) {
        return 0;
    }
    if (c->pb_adapt.enabled && c->pb_adapt.frac_cur == 0u) {
        return 0;
    }

    const uint64_t qmask = (eng->has_rm && eng->rm_hdr.qsa_layer_mask)
                         ? eng->rm_hdr.qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
    const bool is_qsa_l  = (q4_layer_is_qsa(qmask, layer_id) != 0u);
    const uint32_t base_frac = c->pb_adapt.enabled
                             ? c->pb_adapt.frac_cur
                             : (eng->gpu_pass_b_frac_locked
                                ? eng->cfg.gpu_pass_b_frac
                                : (is_pingpong ? Q4_GPU_PASS_B_FRAC_PINGPONG_DEFAULT
                                               : Q4_GPU_PASS_B_FRAC_DEFAULT));
    const uint32_t eff_frac = q4_two_pass_resolve_layer_gpu_frac(
        is_qsa_l, base_frac, eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa);
    const int cur_therm = atomic_load_explicit(&eng->thermal_status, memory_order_relaxed);
    if (!q4_two_pass_gpu_should_enable(eng->cfg.gpu_pass_b, eff_frac,
                                       eng->dsp_caps,
                                       q4_tier2_gpu_supports_coop_pass_b(eng->tp_gpu_vk),
                                       cur_therm)) {
        return 0;
    }

    const uint32_t n_exp = full_csr->n_experts ? full_csr->n_experts : Q4_NUM_EXPERTS;
    const uint32_t inter = eng->rm_hdr.expert_inter_size ? eng->rm_hdr.expert_inter_size : Q4_EXPERT_INTER;

    q4_ecache_t2_gpu_info_t t2_info[Q4_NUM_EXPERTS];
    if (q4_ecache_query_t2_fitq_layer(eng->ecache, layer_id, eng->rm_experts, n_exp, t2_info) == 0u) {
        return 0;
    }

    uint8_t elig[Q4_NUM_EXPERTS];
    memset(elig, 0, sizeof(elig));
    const uint32_t base_key = layer_id * n_exp;
    for (uint32_t e = 0u; e < n_exp; e++) {
        if (!t2_info[e].eligible) continue;
        const q4_expert_desc_t *ed = &eng->rm_experts[base_key + e];
        if (q4_tier2_gpu_supports_expert(eng->tp_gpu_vk, ed, t2_info[e].weights_ptr, inter)) {
            elig[e] = 1u;
        }
    }

    q4_two_pass_csr_t npu_csr, gpu_csr;
    q4_two_pass_gpu_partition_result_t pres;
    memset(&pres, 0, sizeof(pres));
    if (q4_two_pass_partition_csr_npu_gpu(full_csr, full_csr_tok, full_csr_w,
                                          elig, n_exp,
                                          eff_frac,
                                          Q4_GPU_PASS_B_MIN_M_DEFAULT,
                                          &npu_csr, c->pb_npu_tok, c->pb_npu_w,
                                          &gpu_csr, c->pb_gpu_tok, c->pb_gpu_w,
                                          &pres) != 0 ||
        pres.gpu_experts == 0u || pres.gpu_pairs == 0u) {
        return 0;
    }

    q4_pass_b_gpu_expert_t jobs[Q4_NUM_EXPERTS];
    uint32_t n_jobs = 0u;
    for (uint32_t e = 0u; e < n_exp; e++) {
        const uint32_t s = gpu_csr.off[e];
        const uint32_t m = gpu_csr.off[e + 1u] - s;
        if (m == 0u) continue;
        jobs[n_jobs].desc        = &eng->rm_experts[base_key + e];
        jobs[n_jobs].weights_ptr = t2_info[e].weights_ptr;
        jobs[n_jobs].t2_slot_id  = t2_info[e].t2_slot_id;
        jobs[n_jobs].expert_id   = (uint16_t)e;
        jobs[n_jobs].csr_off     = s;
        jobs[n_jobs].csr_cnt     = m;
        c->pb_pinned_t2[n_jobs]  = t2_info[e].t2_slot_id;
        n_jobs++;
    }
    if (n_jobs == 0u) return 0;

    /* Pin GPU Tier-2 slots (in_flight++) BEFORE async Vulkan submit so concurrent DSP miss
     * mailbox servicing during OP=17 can NEVER evict any slab Adreno is reading! */
    q4_ecache_pin_t2_slots(eng->ecache, c->pb_pinned_t2, n_jobs);
    c->pb_n_pinned_t2 = n_jobs;

    /* #1274 opt-in Pass B diagnostic audit (Q4_GPU_PB_AUDIT=1|2; zero overhead when unset!) */
    {
        static int s_pb_audit_env = -1;
        if (__builtin_expect(s_pb_audit_env < 0, 0)) {
            s_pb_audit_env = q4_tier2_gpu_vk_parse_pb_audit_env(getenv("Q4_GPU_PB_AUDIT"));
        }
        if (__builtin_expect(s_pb_audit_env > 0, 0) &&
            eng->two_pass_arena.base_ptr && eng->tp_ygpu_ptr) {
            dmabuf_sync_dir(eng->two_pass_arena.dmabuf_fd, false);
            const float *x_moe_host =
                (const float *)(const void *)(eng->two_pass_arena.base_ptr +
                                              eng->two_pass_arena.layout.x_moe_off) +
                (size_t)x_moe_tok_off * Q4_HIDDEN_SIZE;
            const float *ygpu_host =
                (const float *)(const void *)(eng->tp_ygpu_ptr + ygpu_byte_off);
            (void)q4_tier2_gpu_audit_pass_b_ex(
                eng->tp_gpu_vk, layer_id, s_tok, x_moe_tok_off, ygpu_byte_off,
                x_moe_host, ygpu_host, eng->tp_ygpu_fd, tp_audit_sync_dmabuf_read_cb,
                jobs, n_jobs, c->pb_gpu_tok, c->pb_gpu_w);
        }
    }

    q4_pass_b_gpu_prof_t gpre;
    const bool snap_pre = c->pb_adapt.enabled && !c->pb_layer_snap_valid;
    if (snap_pre) {
        q4_tier2_gpu_get_pass_b_prof(eng->tp_gpu_vk, &gpre);
    }

    if (q4_tier2_gpu_submit_pass_b_async_ex(eng->tp_gpu_vk, s_tok, x_moe_tok_off, ygpu_byte_off,
                                            jobs, n_jobs, c->pb_gpu_tok, c->pb_gpu_w) != 0) {
        q4_ecache_unpin_t2_slots(eng->ecache, c->pb_pinned_t2, c->pb_n_pinned_t2);
        c->pb_n_pinned_t2 = 0u;
        return -1; /* Caller keeps intact full_csr on arena -> lossless Solo-NPU fallback! */
    }
    if (snap_pre) {
        c->pb_last_hw_ns       = gpre.hw_total_ns;
        c->pb_last_wall_ns     = gpre.gpu_wall_ns;
        c->pb_layer_snap_valid = true;
    }
    c->pb_inflight_ygpu_va = eng->tp_ygpu_va + (uint64_t)ygpu_byte_off;

    /* #950/#953: Adreno GPU is already running in hardware and Hexagon DSP is still quiescent
     * before OP=17. Publish any Pass-A exact_pf UFS reads that finished during CSR build +
     * Vulkan submit into sh_slots[]+sh_lookup[] (0.005 ms when io_coh=yes, 0 GPU stall,
     * NG-ISA-10 safe!) so OP=17 hits them directly instead of pushing them to miss_list[]! */
    (void)q4_ecache_flush_deferred_syncs(eng->ecache);

    /* Commit disjoint npu_csr into arena->csr_* for concurrent OP=17 */
    if (io_arena_csr_off) {
        memcpy(io_arena_csr_off, npu_csr.off, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t));
    }
    if (pres.npu_pairs > 0u) {
        memcpy(io_arena_csr_tok, c->pb_npu_tok, (size_t)pres.npu_pairs * sizeof(uint16_t));
        memcpy(io_arena_csr_w,   c->pb_npu_w,   (size_t)pres.npu_pairs * sizeof(float));
    }
    if (out_npu_pairs)    *out_npu_pairs    = pres.npu_pairs;
    if (out_gpu_experts)  *out_gpu_experts  = pres.gpu_experts;
    if (out_gpu_pairs)    *out_gpu_pairs    = pres.gpu_pairs;
    if (out_gpu_launched) *out_gpu_launched = true;
    return 0;
}

static int tp_live_gpu_pass_b_launch_slice(void *vctx, uint32_t layer_id, uint32_t s_tok,
                                           uint32_t x_moe_tok_off, size_t ygpu_byte_off,
                                           const q4_two_pass_csr_t *full_csr,
                                           const uint16_t *full_csr_tok, const float *full_csr_w,
                                           uint32_t *io_arena_csr_off, uint16_t *io_arena_csr_tok,
                                           float *io_arena_csr_w,
                                           uint32_t *out_npu_pairs, uint32_t *out_gpu_experts,
                                           uint32_t *out_gpu_pairs, bool *out_gpu_launched) {
    return tp_live_gpu_pass_b_launch_impl(vctx, layer_id, s_tok, x_moe_tok_off, ygpu_byte_off, true,
                                          full_csr, full_csr_tok, full_csr_w,
                                          io_arena_csr_off, io_arena_csr_tok, io_arena_csr_w,
                                          out_npu_pairs, out_gpu_experts, out_gpu_pairs,
                                          out_gpu_launched);
}

static int tp_live_gpu_pass_b_launch(void *vctx, uint32_t layer_id, uint32_t s_tok,
                                     const q4_two_pass_csr_t *full_csr,
                                     const uint16_t *full_csr_tok, const float *full_csr_w,
                                     uint32_t *io_arena_csr_off, uint16_t *io_arena_csr_tok,
                                     float *io_arena_csr_w,
                                     uint32_t *out_npu_pairs, uint32_t *out_gpu_experts,
                                     uint32_t *out_gpu_pairs, bool *out_gpu_launched) {
    return tp_live_gpu_pass_b_launch_impl(vctx, layer_id, s_tok, 0u, 0u, false,
                                          full_csr, full_csr_tok, full_csr_w,
                                          io_arena_csr_off, io_arena_csr_tok, io_arena_csr_w,
                                          out_npu_pairs, out_gpu_experts, out_gpu_pairs,
                                          out_gpu_launched);
}

static int tp_live_gpu_pass_b_wait(void *vctx, uint32_t layer_id, uint32_t s_tok,
                                   uint64_t *out_y_gpu_dsp_va) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c ? c->eng : NULL;
    (void)layer_id;
    (void)s_tok;
    if (out_y_gpu_dsp_va) *out_y_gpu_dsp_va = 0ULL;
    if (!c || !eng || !eng->tp_gpu_vk) return -1;

    int wrc = q4_tier2_gpu_wait_pass_b(eng->tp_gpu_vk);
    if (c->pb_n_pinned_t2 > 0u && eng->ecache) {
        q4_ecache_unpin_t2_slots(eng->ecache, c->pb_pinned_t2, c->pb_n_pinned_t2);
        c->pb_n_pinned_t2 = 0u;
    }
    const uint64_t yva = c->pb_inflight_ygpu_va ? c->pb_inflight_ygpu_va : eng->tp_ygpu_va;
    c->pb_inflight_ygpu_va = 0ULL;
    if (wrc != 0) return -1;
    if (out_y_gpu_dsp_va) *out_y_gpu_dsp_va = yva;
    return 0;
}

static bool tp_live_gpu_pass_b_is_active(void *vctx, uint32_t layer_id) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    (void)layer_id;
    if (!c || !c->gpu_pb_enabled) return false;
    if (c->pb_adapt.enabled && c->pb_adapt.frac_cur == 0u) return false;
    return true;
}

static void tp_live_gpu_pass_b_feedback(void *vctx, uint32_t layer_id,
                                        uint64_t wait_ns, uint64_t npu_ovl_ns) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c ? c->eng : NULL;
    (void)layer_id;
    if (!c || !eng || !eng->tp_gpu_vk || !c->pb_adapt.enabled) return;

    q4_pass_b_gpu_prof_t gprof;
    q4_tier2_gpu_get_pass_b_prof(eng->tp_gpu_vk, &gprof);
    const uint64_t d_hw_ns   = (c->pb_layer_snap_valid && gprof.hw_total_ns >= c->pb_last_hw_ns)
                             ? (gprof.hw_total_ns - c->pb_last_hw_ns) : 0ULL;
    const uint64_t d_wall_ns = (c->pb_layer_snap_valid && gprof.gpu_wall_ns >= c->pb_last_wall_ns)
                             ? (gprof.gpu_wall_ns - c->pb_last_wall_ns) : 0ULL;
    c->pb_layer_snap_valid = false;

    const double wait_ms = (double)wait_ns * 1e-6;
    const double ovl_ms  = (double)npu_ovl_ns * 1e-6;
    const double gpu_ms  = (d_hw_ns > 0ULL) ? ((double)d_hw_ns * 1e-6)
                         : ((d_wall_ns > 0ULL) ? ((double)d_wall_ns * 1e-6) : 0.0);
    (void)q4_pb_gpu_adapt_update(&c->pb_adapt, wait_ms, ovl_ms, gpu_ms);
}

static int tp_live_read_greedy_tok(void *vctx, int32_t *out_tok) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c ? c->eng : NULL;
    if (!c || !eng || !out_tok || c->is_href || !eng->io_scratch_host) return -1;
    if (!eng->cfg.no_dmabuf_sync && eng->io_scratch_fd >= 0) {
        dmabuf_sync_dir(eng->io_scratch_fd, false);
    }
    const uint32_t vocab = eng->hw.vocab_size ? eng->hw.vocab_size : Q4_VOCAB_SIZE;
    const uint32_t tok_u = *(const uint32_t *)(const void *)(eng->io_scratch_host + eng->io_lo.out_tokens_off);
    *out_tok = (tok_u < vocab) ? (int32_t)tok_u : 0;
    return 0;
}

static int tp_live_read_logits(void *vctx, float *out_logits) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    if (!out_logits || c->is_href) return 0;
    if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, false);
    memcpy(out_logits, eng->io_scratch_host + eng->io_lo.logits_out_off,
           (size_t)eng->hw.vocab_size * sizeof(float));
    return 0;
}

static int tp_live_on_super_done(void *vctx, uint32_t tok_off, uint32_t s_tok,
                                 bool is_last_super, const q4_cpl_t *last_cpl) {
    tp_live_run_ctx_t *c = (tp_live_run_ctx_t *)vctx;
    q4_engine_t *eng = c->eng;
    const uint32_t super_pos = c->start_pos + tok_off;
    eng->kv_pos     = (last_cpl && last_cpl->out_seq_len) ? last_cpl->out_seq_len : (super_pos + s_tok);
    eng->last_token = c->tokens[tok_off + s_tok - 1u];

    if (c->want_mtp_r && eng->has_mtp_mapped) {
        const uint32_t cu_start = (c->mtp_start > super_pos) ? (c->mtp_start - super_pos) : 0u;
        const uint32_t cu_end   = is_last_super ? ((s_tok > 0u) ? (s_tok - 1u) : 0u) : s_tok;
        const q4_two_pass_layout_t *lo = &eng->two_pass_arena.layout;
        const uint64_t r_base_va = eng->two_pass_arena.dsp_vaddr + (uint64_t)lo->r_all_off;
        for (uint32_t p = cu_start; p < cu_end; ) {
            uint32_t take = cu_end - p;
            if (take > Q4_LIVE_MAX_BATCH_K) take = Q4_LIVE_MAX_BATCH_K;
            uint64_t r_va = r_base_va + (uint64_t)p * (uint64_t)lo->r_row_stride_bytes;
            if (engine_mtp_catchup_at(eng, c->tokens + tok_off + p + 1u, take,
                                      super_pos + p, r_va) != 0) {
                return -1;
            }
            p += take;
        }
        if (is_last_super) {
            /* #707: L39 EPILOGUE w/ SAVE_R_TRUNK copied R[s_tok - 1] (32 KiB) to r_trunk_save[0] */
            eng->r_trunk_last_idx = 0u;
            eng->taps_valid_pos   = eng->kv_pos;
        }
    }
    if (c->want_df2_taps && eng->has_df_mapped &&
        (uint64_t)super_pos + (uint64_t)s_tok > (uint64_t)c->df_start) {
        const uint32_t df_lo = (c->df_start > super_pos) ? (c->df_start - super_pos) : 0u;
        const uint64_t df_base_va = c->df_taps_va
                                  ? c->df_taps_va
                                  : (eng->two_pass_arena.dsp_vaddr +
                                     (uint64_t)eng->two_pass_arena.layout.dense_io_off);
        for (uint32_t p = df_lo; p < s_tok; ) {
            uint32_t take = s_tok - p;
            if (take > Q4_LIVE_MAX_BATCH_K) take = Q4_LIVE_MAX_BATCH_K;
            uint64_t t_va = df_base_va + (uint64_t)p * 10240ULL * sizeof(float);
            if (engine_dflash2_ingest_at(eng, take, super_pos + p, t_va, c->df_taps_local) != 0) {
                return -1;
            }
            p += take;
        }
        eng->taps_valid_pos = eng->kv_pos;
    }
    return 0;
}

static int engine_prefill_two_pass_impl(q4_engine_t *eng,
                                        const int32_t *tokens,
                                        uint32_t total_tok,
                                        uint32_t start_pos,
                                        const int32_t *hist_tokens,
                                        uint32_t mtp_start,
                                        bool want_mtp_r,
                                        bool want_df2_taps,
                                        float *out_logits,
                                        int32_t *out_greedy_tok,
                                        bool *out_used_greedy_inline) {
    if (out_used_greedy_inline) *out_used_greedy_inline = false;
    if (!q4_engine_supports_two_pass(eng) || !tokens || total_tok == 0u) return -1;

    const uint32_t arena_ks = eng->two_pass_arena.layout.k_super;
    const uint32_t k_super  = (eng->two_pass_effective_k_super != 0u &&
                               eng->two_pass_effective_k_super < arena_ks)
                            ? eng->two_pass_effective_k_super : arena_ks;
    const uint32_t df_start = q4_two_pass_df_start_pos(start_pos, total_tok);
    const uint32_t max_bk = q4_engine_dsp_max_batch_k(eng);
    uint32_t sub_cap = q4_engine_resolve_two_pass_sub_cap(eng->cfg.prefill_chunk, max_bk);

    const bool live_dsp_ok = eng->dsp_ring_active && eng->ring && eng->io_scratch_host &&
                             eng->two_pass_arena.va_mapped &&
                             eng->two_pass_arena.dsp_vaddr != 0ULL &&
                             eng->two_pass_arena.dsp_vaddr <= 0xFFFFFFFFULL;
#if defined(Q4_USE_DSP_HOST_REF)
    const bool live_href_ok = !live_dsp_ok && eng->href_active && eng->two_pass_arena.dsp_vaddr != 0ULL;
#else
    const bool live_href_ok = false;
#endif
    const bool loop_active = eng->has_loop && eng->active_loop_mode != Q4_LOOP_OFF;

    if ((live_dsp_ok || live_href_ok) && !eng->two_pass_dsp_unsupported && !loop_active) {
        if (live_dsp_ok) {
            if (atomic_load_explicit(&eng->power_mode, memory_order_acquire) == 0u) {
                (void)q4_engine_set_power_mode(eng, 1u);
            } else {
                atomic_store_explicit(&eng->last_activity_ns, q4_now_ns(), memory_order_relaxed);
            }
        }

        const bool eff_df2 = want_df2_taps && eng->has_df_mapped;
        uint64_t df_va = 0ULL;
        if (eff_df2) {
            if (live_dsp_ok) {
                if (eng->tp_df_taps_va_mapped && eng->tp_df_taps_va != 0ULL &&
                    eng->tp_df_taps_va <= 0xFFFFFFFFULL &&
                    eng->tp_df_taps_bytes >= (size_t)k_super * 10240u * sizeof(float)) {
                    df_va = eng->tp_df_taps_va;
                }
            } else if (live_href_ok) {
                if (eng->tp_df_taps_ptr &&
                    eng->tp_df_taps_bytes >= (size_t)k_super * 10240u * sizeof(float)) {
                    df_va = (uint64_t)(uintptr_t)eng->tp_df_taps_ptr;
                }
            }
        }
        const bool df_local = eff_df2 && live_dsp_ok &&
                              ((eng->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT) != 0u);

        tp_live_run_ctx_t lctx;
        memset(&lctx, 0, sizeof(lctx));
        lctx.eng           = eng;
        lctx.tokens        = tokens;
        lctx.total_tok     = total_tok;
        lctx.start_pos     = start_pos;
        lctx.hist_tokens   = hist_tokens;
        lctx.mtp_start     = mtp_start;
        lctx.want_mtp_r    = want_mtp_r;
        lctx.want_df2_taps = eff_df2;
        lctx.df_start      = df_start;
        lctx.df_taps_va    = df_va;
        lctx.df_taps_local = df_local;
        lctx.sub_cap                = sub_cap;
        lctx.is_href                = live_href_ok;
        lctx.eng_job                = -1;
        lctx.out_greedy_tok         = out_greedy_tok;
        lctx.out_used_greedy_inline = out_used_greedy_inline;

        if (eng->engram && q4_engram_header(eng->engram) && (hist_tokens || eng->cfg.diag_noplewait)) {
            uint32_t ple_cap = (total_tok < k_super) ? total_tok : k_super;
            lctx.ple_all = (float *)malloc((size_t)ple_cap * Q4_PLE_TOTAL_DIM * sizeof(float));
            if (lctx.ple_all) lctx.ple_cap_tok = ple_cap;
        }

        q4_two_pass_dsp_transport_t tr;
        memset(&tr, 0, sizeof(tr));
        tr.ctx                = &lctx;
        tr.embed_init         = tp_live_embed_init;
        tr.prepare_pass_a_sub = tp_live_prepare_pass_a_sub;
        tr.submit_cmd         = tp_live_submit_cmd;
        tr.sync_arena         = tp_live_sync_arena;
        tr.sync_ctrl          = tp_live_sync_ctrl;
        if (live_dsp_ok && eng->ecache &&
            (eng->two_pass_arena.ctrl_va_mapped || eng->cfg.no_dmabuf_sync)) {
            tr.on_pass_a_sub_done   = tp_live_on_pass_a_sub_done;
            tr.on_pass_a_flush_hint = tp_live_on_pass_a_flush_hint;
            tr.before_pass_b        = tp_live_before_pass_b;
        }
        tr.read_logits        = tp_live_read_logits;
        tr.on_super_done      = tp_live_on_super_done;
        tr.fallback_chunked   = tp_live_fallback_chunked;
        tr.start_pos          = start_pos;
        tr.base_flags         = q4_engine_resolve_step_flags(
            eng, Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_PROFILE_DETAIL);
        if (eng->moe_top_k != eng->moe_k_train || eng->moe_norm_cal != Q4_MOE_CAL_OFF ||
            eng->moe_k_train != (uint8_t)Q4_TOP_K_EXPERTS) {
            tr.moe_top_k    = eng->moe_top_k;
            tr.moe_norm_cal = eng->moe_norm_cal;
            tr.moe_k_train  = eng->moe_k_train;
        }
        tr.save_r_trunk_last    = want_mtp_r && eng->has_mtp_mapped;
        tr.qsa_layer_mask       = (eng->has_rm && eng->rm_hdr.qsa_layer_mask)
                                ? eng->rm_hdr.qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
        tr.use_dense_batched    = q4_two_pass_should_use_dense_batched(
            eng->dsp_caps, eng->two_pass_dense_unsupported, eng->hw.fitq_dense_tensor_count);
        tr.use_gdn_full_stok    = q4_two_pass_should_use_gdn_full_stok(
            eng->dsp_caps, eng->two_pass_dense_unsupported, eng->hw.fitq_dense_tensor_count) &&
            q4_parse_gdn_full_stok_env(getenv("Q4_GDN_FULL_STOK"));
        tr.use_qsa_full_stok    = q4_two_pass_should_use_qsa_full_stok(
            eng->dsp_caps, eng->two_pass_dense_unsupported, eng->hw.fitq_dense_tensor_count,
            eng->vis_active) &&
            q4_parse_qsa_full_stok_env(getenv("Q4_QSA_FULL_STOK"));
        tr.io_dense_unsupported = &eng->two_pass_dense_unsupported;
        tr.capture_df2_taps     = eff_df2;
        tr.df2_taps_dsp_local   = df_local;
        tr.df2_taps_va          = df_va;
        tr.df2_start_pos        = df_start;
        tr.max_k_super          = k_super;
        const uint32_t n_layers = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
        /* #1047 fast resume: publish any async T2 preloaded slots that finished in background (0 wait) */
        if (eng->ecache) (void)q4_ecache_flush_deferred_syncs(eng->ecache);
        bool has_l39_tap = false;
        uint32_t min_df_tap_layer = 19u;
        if (eff_df2) {
            const uint32_t n_t = (eng->df_hdr.n_target_layers > 0u &&
                                  eng->df_hdr.n_target_layers <= Q4_DF_NUM_TAPS)
                               ? eng->df_hdr.n_target_layers : Q4_DF_NUM_TAPS;
            min_df_tap_layer = n_layers;
            for (uint32_t ti = 0u; ti < n_t; ti++) {
                uint32_t tl = (eng->df_hdr.n_target_layers == Q4_DF_NUM_TAPS)
                            ? eng->df_hdr.target_layer_ids[ti]
                            : (19u + ti * 4u);
                if (tl < min_df_tap_layer) min_df_tap_layer = tl;
                if (tl + 1u >= n_layers) has_l39_tap = true;
            }
        }
        tr.mtp_start_pos             = mtp_start;
        tr.loop_active               = loop_active;
        tr.has_l39_tap               = has_l39_tap;
        tr.gpu_ygpu_aliases_dense_io = eng->tp_ygpu_aliases_dense_io;
        tr.df2_min_tap_layer         = min_df_tap_layer;
        /* #916: Optional Engine v1.2.0 Pass B NPU || Adreno Vulkan CoopMat FP16 co-execution */
        const uint32_t live_gdn_frac = q4_two_pass_resolve_layer_gpu_frac(
            false, eng->cfg.gpu_pass_b_frac, eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa);
        const uint32_t live_qsa_frac = q4_two_pass_resolve_layer_gpu_frac(
            true, eng->cfg.gpu_pass_b_frac, eng->gpu_pass_b_frac_gdn, eng->gpu_pass_b_frac_qsa);
        const uint32_t live_max_frac = (live_gdn_frac > live_qsa_frac) ? live_gdn_frac : live_qsa_frac;
        const int cur_therm = atomic_load_explicit(&eng->thermal_status, memory_order_relaxed);
        const bool live_gpu_pb = live_dsp_ok && eng->tp_gpu_pass_b_ready && eng->tp_gpu_vk &&
                                 eng->tp_ygpu_va_mapped && eng->tp_ygpu_va != 0ULL &&
                                 eng->tp_ygpu_bytes >= (size_t)k_super * Q4_HIDDEN_SIZE * sizeof(float) &&
                                 q4_two_pass_gpu_should_enable(
                                     eng->cfg.gpu_pass_b, live_max_frac,
                                     eng->dsp_caps,
                                     q4_tier2_gpu_supports_coop_pass_b(eng->tp_gpu_vk),
                                     cur_therm);
        if (live_gpu_pb) {
            const size_t cap_pairs = (size_t)eng->two_pass_arena.csr_cap_pairs;
            lctx.pb_npu_tok = (uint16_t *)malloc(cap_pairs * sizeof(uint16_t));
            lctx.pb_npu_w   = (float    *)malloc(cap_pairs * sizeof(float));
            lctx.pb_gpu_tok = (uint16_t *)malloc(cap_pairs * sizeof(uint16_t));
            lctx.pb_gpu_w   = (float    *)malloc(cap_pairs * sizeof(float));
            if (lctx.pb_npu_tok && lctx.pb_npu_w && lctx.pb_gpu_tok && lctx.pb_gpu_w) {
                const bool pp_on = q4_parse_gpu_pass_b_pingpong_env(
                    getenv("HARMONY_GPU_PASS_B_PINGPONG"));
                const bool adapt_on = q4_parse_gpu_pass_b_adaptive_env(
                    getenv("HARMONY_GPU_PASS_B_ADAPTIVE"),
                    getenv("HARMONY_GPU_PASS_B_LOCK_FRAC"));
                q4_pb_gpu_adapt_init(&lctx.pb_adapt, adapt_on,
                                     eng->cfg.gpu_pass_b_frac, eng->gpu_pass_b_frac_locked, pp_on);
                lctx.gpu_pb_enabled        = true;
                tr.gpu_pass_b_active       = true;
                tr.gpu_pass_b_launch       = tp_live_gpu_pass_b_launch;
                tr.gpu_pass_b_launch_slice = tp_live_gpu_pass_b_launch_slice;
                tr.gpu_pass_b_wait         = tp_live_gpu_pass_b_wait;
                tr.gpu_pass_b_is_active    = tp_live_gpu_pass_b_is_active;
                tr.gpu_pass_b_feedback     = adapt_on ? tp_live_gpu_pass_b_feedback : NULL;
                tr.gpu_pass_b_pingpong     = pp_on;
                tr.gpu_pass_b_skip_gdn     = (eng->gpu_pass_b_frac_gdn == 0);
                tr.gpu_pass_b_skip_qsa     = (eng->gpu_pass_b_frac_qsa == 0);
            }
        }
        tr.vocab_size             = eng->hw.vocab_size ? eng->hw.vocab_size : Q4_VOCAB_SIZE;
        tr.out_greedy_tok         = out_greedy_tok;
        tr.out_used_greedy_inline = out_used_greedy_inline;
        tr.read_greedy_tok        = live_dsp_ok ? tp_live_read_greedy_tok : NULL;
        if (live_dsp_ok) {
            tr.hidden_out_va = eng->io_scratch_dsp + eng->io_lo.hidden_out_off;
            tr.logits_out_va = eng->io_scratch_dsp + eng->io_lo.logits_out_off;
            tr.out_tokens_va = eng->io_scratch_dsp + eng->io_lo.out_tokens_off;
        } else {
            tr.hidden_out_va = 0ULL;
            tr.logits_out_va = (uint64_t)(uintptr_t)out_logits;
            tr.out_tokens_va = 0ULL;
        }

        const q4_two_pass_stats_t tp_pre = eng->two_pass_stats;
        if (live_gpu_pb && eng->tp_gpu_vk) {
            q4_tier2_gpu_reset_pass_b_prof(eng->tp_gpu_vk);
            /* #950/#953: Pre-ramp VK_PERF_HINT_TYPE_FREQUENCY_MAX_QCOM BEFORE Layer 0 Pass A
             * on every prefill (P=512 and P=2000) so KGSL DVFS reaches peak clocks before Pass B! */
            q4_tier2_gpu_set_active(eng->tp_gpu_vk);
        }
        bool used_fb = false;
        int rc = q4_two_pass_execute_via_cmds(&eng->two_pass_arena, &tr, total_tok, n_layers,
                                              sub_cap, out_logits, &eng->two_pass_stats, &used_fb);
        /* Power hygiene: always return Adreno governor to DEFAULT immediately after prefill! */
        if (eng->tp_gpu_vk) {
            q4_tier2_gpu_set_idle(eng->tp_gpu_vk);
        }
        if (lctx.pb_n_pinned_t2 > 0u && eng->ecache) {
            q4_ecache_unpin_t2_slots(eng->ecache, lctx.pb_pinned_t2, lctx.pb_n_pinned_t2);
            lctx.pb_n_pinned_t2 = 0u;
        }
        free(lctx.pb_npu_tok);
        free(lctx.pb_npu_w);
        free(lctx.pb_gpu_tok);
        free(lctx.pb_gpu_w);
        if (live_dsp_ok && eng->ecache) {
            q4_ecache_drain_prefetch(eng->ecache);
        }
        if (lctx.eng_job >= 0) {
            (void)q4_engram_wait(eng->engram, lctx.eng_job);
            lctx.eng_job = -1;
        }
        free(lctx.ple_all);
        if (live_dsp_ok && !used_fb) {
            eng->last_dsp_pcycles      = lctx.sum_pcyc;
            eng->last_dsp_miss_pcycles = lctx.sum_mwait;
        }
        if (eng->cfg.verbose && rc == 0 && !used_fb) {
            fprintf(stderr,
                    "[q4-npu] two_pass_l39_skip: skipped_supers=%llu last_tok_only=%llu gdn_full_stok_cmds=%llu qsa_full_stok_cmds=%llu\n",
                    (unsigned long long)eng->two_pass_stats.two_pass_l39_skipped_supers,
                    (unsigned long long)eng->two_pass_stats.two_pass_l39_last_tok_only,
                    (unsigned long long)eng->two_pass_stats.two_pass_gdn_full_stok_cmds,
                    (unsigned long long)eng->two_pass_stats.two_pass_qsa_full_stok_cmds);
            if (eng->two_pass_stats.two_pass_gpu_layers > 0ULL ||
                eng->two_pass_stats.two_pass_gpu_fallbacks > 0ULL) {
                fprintf(stderr,
                        "[q4-npu] pass_b_gpu: layers=%llu pp_layers=%llu experts=%llu pairs=%llu/%llu fallbacks=%llu\n",
                        (unsigned long long)eng->two_pass_stats.two_pass_gpu_layers,
                        (unsigned long long)eng->two_pass_stats.two_pass_gpu_pingpong_layers,
                        (unsigned long long)eng->two_pass_stats.two_pass_gpu_experts,
                        (unsigned long long)eng->two_pass_stats.two_pass_gpu_pairs,
                        (unsigned long long)eng->two_pass_stats.two_pass_routed_pairs,
                        (unsigned long long)eng->two_pass_stats.two_pass_gpu_fallbacks);
                if (eng->tp_gpu_vk && eng->two_pass_stats.two_pass_gpu_layers > tp_pre.two_pass_gpu_layers) {
                    q4_pass_b_gpu_prof_t gprof;
                    q4_tier2_gpu_get_pass_b_prof(eng->tp_gpu_vk, &gprof);
                    const double d_launch = (double)(eng->two_pass_stats.two_pass_gpu_launch_ns  - tp_pre.two_pass_gpu_launch_ns)  / 1e6;
                    const double d_wait   = (double)(eng->two_pass_stats.two_pass_gpu_wait_ns    - tp_pre.two_pass_gpu_wait_ns)    / 1e6;
                    const double d_ovl    = (double)(eng->two_pass_stats.two_pass_gpu_npu_ovl_ns - tp_pre.two_pass_gpu_npu_ovl_ns) / 1e6;
                    const double d_sync   = (double)(eng->two_pass_stats.two_pass_gpu_sync_ns    - tp_pre.two_pass_gpu_sync_ns)    / 1e6;
                    const double hw_ms    = (double)gprof.hw_total_ns / 1e6;
                    const double eff_tf   = (gprof.hw_total_ns > 0ULL && gprof.total_pairs > 0ULL)
                                          ? (((double)gprof.total_pairs * 6291456.0) /
                                             ((double)gprof.hw_total_ns * 1e3))
                                          : 0.0;
                    fprintf(stderr,
                            "[q4-npu] pass_b_prof: mode=%s adapt=%s frac=%u->%u%% gpu_layers=%llu "
                            "prep_ms=%.1f submit_ms=%.1f wait_ms=%.1f "
                            "gpu_only_ms=%.1f hw_gpu_ms=%.1f eff_tflops=%.2f npu_ovl_ms=%.1f "
                            "sync_ms=%.1f gpu_mhz=%u/%u (launch_ms=%.1f sb=%llu strips=%llu)\n",
                            gprof.mode_int8 ? "v2-int8" : "v2-fp16",
                            lctx.pb_adapt.enabled ? "on" : "off",
                            lctx.pb_adapt.frac_init,
                            lctx.pb_adapt.frac_cur,
                            (unsigned long long)(eng->two_pass_stats.two_pass_gpu_layers - tp_pre.two_pass_gpu_layers),
                            (double)gprof.prep_ns / 1e6,
                            (double)gprof.submit_ns / 1e6,
                            d_wait,
                            (double)gprof.gpu_wall_ns / 1e6,
                            hw_ms,
                            eff_tf,
                            d_ovl,
                            d_sync,
                            gprof.gpu_mhz_start,
                            gprof.gpu_mhz_peak,
                            d_launch,
                            (unsigned long long)gprof.subbatches,
                            (unsigned long long)gprof.strips);
                    if (gprof.hw_samples > 0u) {
                        fprintf(stderr,
                                "[q4-npu] pass_b_hw_sb0: samples=%u s0=%.1f s1_gu=%.1f s2_swg=%.1f "
                                "s3_dn=%.1f s4_epi=%.1f s4_red=%.1f ms\n",
                                gprof.hw_samples,
                                (double)gprof.hw_s0_ns / 1e6,
                                (double)gprof.hw_s1_gu_ns / 1e6,
                                (double)gprof.hw_s2_swg_ns / 1e6,
                                (double)gprof.hw_s3_dn_ns / 1e6,
                                (double)gprof.hw_s4_epi_ns / 1e6,
                                (double)gprof.hw_s4_red_ns / 1e6);
                    }
                }
            }
        }
        if (used_fb) {
            eng->two_pass_dsp_unsupported = true;
            if (eng->cfg.verbose) {
                fprintf(stderr,
                        "[q4-npu] WARN: %s backend returned Q4_ERR_BAD_OPCODE for Q4_OP_TWO_PASS_*; "
                        "falling back cleanly to chunked prefill\n",
                        live_href_ok ? "host-ref" : "DSP skeleton");
            }
        }
        if (rc == 0 && !used_fb) {
            eng_hist_record(eng, start_pos, tokens, total_tok, hist_tokens, (size_t)(start_pos + total_tok));
        }
        return rc;
    }

    /* Fallback when DSP lacks two-pass VA/opcodes or Q4LP loop is active, or mock cpu-ref path */
    if ((eng->dsp_ring_active && eng->ring && eng->io_scratch_host) || live_href_ok) {
        tp_live_run_ctx_t fctx;
        memset(&fctx, 0, sizeof(fctx));
        fctx.eng           = eng;
        fctx.tokens        = tokens;
        fctx.total_tok     = total_tok;
        fctx.start_pos     = start_pos;
        fctx.hist_tokens   = hist_tokens;
        fctx.mtp_start     = mtp_start;
        fctx.want_mtp_r    = want_mtp_r;
        fctx.want_df2_taps = want_df2_taps && eng->hw.has_dflash2;
        fctx.df_start               = df_start;
        fctx.sub_cap                = sub_cap;
        fctx.eng_job                = -1;
        fctx.out_greedy_tok         = out_greedy_tok;
        fctx.out_used_greedy_inline = out_used_greedy_inline;
        return tp_live_fallback_chunked(&fctx, out_logits);
    }

    const uint32_t n_supers = q4_two_pass_plan_super_chunks(total_tok, k_super, NULL, 0u);
    uint32_t off = 0u;
    for (uint32_t si = 0u; si < n_supers; si++) {
        if (q4_engine_abort_requested(eng)) return -1;
        const uint32_t rem   = total_tok - off;
        const uint32_t s_tok = (rem > k_super) ? k_super : rem;
        const bool is_last_super = (si + 1u == n_supers);

        uint32_t clens[Q4_TWO_PASS_KSUPER_2048 + 2u];
        uint32_t nc = 0u, cur = 0u;
        while (cur < s_tok && nc < (Q4_TWO_PASS_KSUPER_2048 + 2u)) {
            uint32_t tk = s_tok - cur;
            if (tk > sub_cap) tk = sub_cap;
            uint32_t abs_p = start_pos + off + cur;
            if (want_mtp_r && mtp_start > abs_p && abs_p + tk > mtp_start) {
                tk = mtp_start - abs_p;
            }
            clens[nc++] = tk;
            cur += tk;
        }
        if (cur != s_tok || nc == 0u) return -1;

        int rc = 0;
        uint32_t sub_off = 0u;
        for (uint32_t ci = 0u; ci < nc; ci++) {
            uint32_t tk = clens[ci];
            uint32_t abs_p = start_pos + off + sub_off;
            bool last_emit = is_last_super && (ci + 1u == nc);
            bool need_df   = want_df2_taps && eng->hw.has_dflash2 &&
                             ((uint64_t)abs_p + (uint64_t)tk > (uint64_t)df_start);
            if (last_emit && !out_logits && out_greedy_tok != NULL) {
                rc = q4_engine_forward_greedy(eng, tokens + off + sub_off, tk,
                                              abs_p,
                                              hist_tokens, (size_t)(abs_p + tk),
                                              false, want_mtp_r || need_df,
                                              out_greedy_tok, out_used_greedy_inline);
            } else {
                rc = q4_engine_forward(eng, tokens + off + sub_off, tk,
                                       abs_p,
                                       hist_tokens, (size_t)(abs_p + tk),
                                       false, want_mtp_r || need_df,
                                       last_emit ? out_logits : NULL);
            }
            if (rc != 0) break;
            if (need_df) {
                rc = q4_engine_dflash2_ingest(eng, tk, abs_p);
                if (rc != 0) break;
            }
            sub_off += tk;
        }
        if (rc != 0) return rc;

        eng->two_pass_stats.two_pass_super_chunks++;
        eng->two_pass_stats.two_pass_sub_chunks += nc;
        eng->two_pass_stats.two_pass_tokens     += s_tok;
        if (eng->two_pass_stats.two_pass_csr_layers == 0ULL) {
            uint32_t tk_moe = eng->moe_top_k ? (uint32_t)eng->moe_top_k : Q4_TOP_K_EXPERTS;
            uint32_t n_lay  = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
            double est_active = (double)Q4_NUM_EXPERTS *
                (1.0 - pow(1.0 - (double)tk_moe / (double)Q4_NUM_EXPERTS, (double)s_tok));
            if (est_active > 1e-6) {
                eng->two_pass_stats.two_pass_routed_pairs   += (uint64_t)n_lay * (uint64_t)s_tok * (uint64_t)tk_moe;
                eng->two_pass_stats.two_pass_active_experts += (uint64_t)((double)n_lay * est_active + 0.5);
                eng->two_pass_stats.moe_avg_m_per_expert =
                    (double)eng->two_pass_stats.two_pass_routed_pairs /
                    (double)eng->two_pass_stats.two_pass_active_experts;
            }
        }
        off += s_tok;
    }
    return 0;
}

int q4_engine_prefill_two_pass_ex(q4_engine_t *eng,
                                  const int32_t *tokens,
                                  uint32_t total_tok,
                                  uint32_t start_pos,
                                  const int32_t *hist_tokens,
                                  uint32_t mtp_start,
                                  bool want_mtp_r,
                                  bool want_df2_taps,
                                  float *out_logits) {
    return engine_prefill_two_pass_impl(eng, tokens, total_tok, start_pos, hist_tokens,
                                        mtp_start, want_mtp_r, want_df2_taps,
                                        out_logits, NULL, NULL);
}

int q4_engine_prefill_two_pass_greedy(q4_engine_t *eng,
                                      const int32_t *tokens,
                                      uint32_t total_tok,
                                      uint32_t start_pos,
                                      const int32_t *hist_tokens,
                                      uint32_t mtp_start,
                                      bool want_mtp_r,
                                      bool want_df2_taps,
                                      int32_t *out_greedy_tok,
                                      bool *out_used_inline) {
    if (!out_greedy_tok) return -1;
    return engine_prefill_two_pass_impl(eng, tokens, total_tok, start_pos, hist_tokens,
                                        mtp_start, want_mtp_r, want_df2_taps,
                                        NULL, out_greedy_tok, out_used_inline);
}

int q4_engine_prefill_two_pass(q4_engine_t *eng,
                               const int32_t *tokens,
                               uint32_t total_tok,
                               uint32_t start_pos,
                               const int32_t *hist_tokens,
                               uint32_t mtp_start,
                               bool want_mtp_r,
                               float *out_logits) {
    return q4_engine_prefill_two_pass_ex(eng, tokens, total_tok, start_pos,
                                         hist_tokens, mtp_start, want_mtp_r, false, out_logits);
}

int q4_engine_forward(q4_engine_t *eng,
                      const int32_t *tokens,
                      uint32_t n_tok,
                      uint32_t start_pos,
                      const int32_t *hist_tokens,
                      size_t hist_len,
                      bool all_logits,
                      bool capture_taps,
                      float *out_logits) {
    return engine_forward_impl(eng, tokens, n_tok, start_pos, hist_tokens, hist_len,
                               all_logits, capture_taps, false, false, NULL, out_logits, NULL, NULL);
}

int q4_engine_forward_verify(q4_engine_t *eng,
                             const int32_t *tokens,
                             uint32_t n_tok,
                             uint32_t start_pos,
                             const int32_t *hist_tokens,
                             size_t hist_len,
                             bool capture_taps,
                             float *out_logits) {
    return engine_forward_impl(eng, tokens, n_tok, start_pos, hist_tokens, hist_len,
                               true, capture_taps, true, false, NULL, out_logits, NULL, NULL);
}

int q4_engine_forward_greedy(q4_engine_t *eng,
                             const int32_t *tokens,
                             uint32_t n_tok,
                             uint32_t start_pos,
                             const int32_t *hist_tokens,
                             size_t hist_len,
                             bool all_logits,
                             bool capture_taps,
                             int32_t *out_greedy_toks,
                             bool *out_used_inline) {
    return engine_forward_impl(eng, tokens, n_tok, start_pos, hist_tokens, hist_len,
                               all_logits, capture_taps, false, false, NULL, NULL, out_greedy_toks, out_used_inline);
}

int q4_engine_forward_verify_greedy(q4_engine_t *eng,
                                    const int32_t *tokens,
                                    uint32_t n_tok,
                                    uint32_t start_pos,
                                    const int32_t *hist_tokens,
                                    size_t hist_len,
                                    bool capture_taps,
                                    int32_t *out_greedy_toks,
                                    bool *out_used_inline) {
    return engine_forward_impl(eng, tokens, n_tok, start_pos, hist_tokens, hist_len,
                               true, capture_taps, true, false, NULL, NULL, out_greedy_toks, out_used_inline);
}

int q4_engine_forward_verify_greedy_ex(q4_engine_t *eng,
                                       const int32_t *tokens,
                                       uint32_t n_tok,
                                       uint32_t start_pos,
                                       const int32_t *hist_tokens,
                                       size_t hist_len,
                                       bool capture_taps,
                                       bool taps_dsp_local,
                                       int32_t *out_greedy_toks,
                                       bool *out_used_inline) {
    return engine_forward_impl(eng, tokens, n_tok, start_pos, hist_tokens, hist_len,
                               true, capture_taps, true, taps_dsp_local, NULL, NULL, out_greedy_toks, out_used_inline);
}

int q4_engine_forward_verify_tree_greedy(q4_engine_t *eng,
                                         const q4_spec_tree_t *tree,
                                         uint32_t start_pos,
                                         const int32_t *hist_tokens,
                                         size_t hist_len,
                                         bool capture_taps,
                                         bool taps_dsp_local,
                                         int32_t *out_greedy_toks,
                                         bool *out_used_inline) {
    if (!tree || !q4_tree_validate(tree)) return -1;
    return engine_forward_impl(eng, tree->tokens, tree->k_nodes, start_pos, hist_tokens, hist_len,
                               true, capture_taps, true, taps_dsp_local, tree, NULL, out_greedy_toks, out_used_inline);
}

static int engine_mtp_catchup_at(q4_engine_t *eng,
                                 const int32_t *next_tokens,
                                 uint32_t n_tok,
                                 uint32_t start_pos,
                                 uint64_t r_trunk_va) {
    if (!eng || !next_tokens || n_tok == 0) return 0;
    if (eng->dsp_ring_active && eng->ring && eng->has_mtp_mapped && eng->io_scratch_host) {
        if (n_tok > Q4_LIVE_MAX_BATCH_K) n_tok = Q4_LIVE_MAX_BATCH_K;
        /* #1239: Bound each MTP_CATCHUP wave by blk.40 dynamic slot capacity so a single
         * 256-expert Q4_K wave can NEVER exhaust T1+T2 wave pins with ENOSPC (errno=28). */
        uint32_t safe_k = Q4_LIVE_MAX_BATCH_K;
        if (eng->ecache) {
            const uint32_t wcap = q4_ecache_layer_wave_cap(eng->ecache, Q4_MTP_LAYER_ID);
            const uint32_t tk   = eng->moe_top_k ? (uint32_t)eng->moe_top_k : Q4_TOP_K_EXPERTS;
            const uint32_t nexp = eng->hw.n_experts ? eng->hw.n_experts : Q4_NUM_EXPERTS;
            safe_k = q4_mtp_catchup_safe_batch_k(wcap, tk, nexp);
        }
        const uint64_t r_base_va = r_trunk_va ? r_trunk_va : eng->ring->state.r_trunk_save_vaddr;
        for (uint32_t off = 0u; off < n_tok; ) {
            uint32_t take = n_tok - off;
            if (take > safe_k) take = safe_k;
            const uint32_t cur_pos = start_pos + off;
            float *e_dst = (float *)(eng->io_scratch_host + eng->io_lo.embd_in_off);
            if (!eng->engram || q4_engram_read_token_embd(eng->engram, next_tokens + off, take, e_dst, NULL) != 0) {
                return -1;
            }
            bool use_mtp_ov = false, use_mtp_mrope = false;
            if (eng->vis_active) {
                if (eng->vis_emb_rows) {
                    for (uint32_t i = 0; i < take; i++) {
                        uint32_t c = cur_pos + 1u + i;
                        if (c < eng->vis_n_prompt && eng->vis_emb_rows[c]) {
                            memcpy(e_dst + (size_t)i * Q4_HIDDEN_SIZE,
                                   eng->vis_emb_rows[c], Q4_HIDDEN_SIZE * sizeof(float));
                            use_mtp_ov = true;
                        }
                    }
                }
                if (cur_pos < eng->vis_n_prompt || eng->vis_mrope_delta != 0) {
                    int32_t *p3 = (int32_t *)(eng->io_scratch_host + eng->io_lo.pos_3d_off);
                    for (uint32_t i = 0; i < take; i++) {
                        uint32_t c = cur_pos + i;
                        if (c < eng->vis_n_prompt && eng->vis_pos3d) {
                            p3[3u*i + 0u] = eng->vis_pos3d[3u*c + 0u];
                            p3[3u*i + 1u] = eng->vis_pos3d[3u*c + 1u];
                            p3[3u*i + 2u] = eng->vis_pos3d[3u*c + 2u];
                        } else {
                            int32_t sp = (int32_t)c + eng->vis_mrope_delta;
                            if (sp < 0) sp = 0;
                            p3[3u*i + 0u] = p3[3u*i + 1u] = p3[3u*i + 2u] = sp;
                        }
                    }
                    use_mtp_mrope = true;
                }
            }
            if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);
            q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.opcode        = Q4_OP_MTP_CATCHUP;
            cmd.batch_k       = take;
            cmd.pos_start     = cur_pos;
            cmd.embd_in_vaddr = eng->io_scratch_dsp + eng->io_lo.embd_in_off;
            cmd.aux_vaddr     = r_base_va + (uint64_t)off * 8192ULL * sizeof(float);
            cmd.flags         = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_USE_HMX;
            if (use_mtp_ov) cmd.flags |= Q4_STEP_FLAG_EMBD_OVERRIDE;
            if (use_mtp_mrope) {
                cmd.mrope_mode   = 1u;
                cmd.pos_3d_vaddr = eng->io_scratch_dsp + eng->io_lo.pos_3d_off;
                cmd.flags       |= Q4_STEP_FLAG_MROPE_3D;
            }
            if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
            if (eng->cfg.nop_perturb)       cmd.flags |= Q4_STEP_FLAG_NOP_PERTURB;
            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            int prc = eng_ring_submit(eng, &cmd, &cpl, 60000u);
            q4_ecache_release_dma40_pins(eng->ecache);
            accum_dsp_prof(eng, &cpl.prof);
            if (prc != Q4_OK) {
                log_dsp_cmd_fail(eng, "Q4_OP_MTP_CATCHUP", &cmd, prc, &cpl);
                return -1;
            }
            if (cur_pos + take > eng->mtp_live_pos) eng->mtp_live_pos = cur_pos + take;
            off += take;
        }
        return 0;
    }
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active && eng->has_mtp_mapped) {
        if (n_tok > Q4_LIVE_MAX_BATCH_K) n_tok = Q4_LIVE_MAX_BATCH_K;
        uint32_t toks_u32[Q4_LIVE_MAX_BATCH_K];
        for (uint32_t i = 0; i < n_tok; i++) toks_u32[i] = (uint32_t)next_tokens[i];
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode       = Q4_OP_MTP_CATCHUP;
        cmd.batch_k      = n_tok;
        cmd.pos_start    = start_pos;
        cmd.tokens_vaddr = (uint64_t)(uintptr_t)toks_u32;
        cmd.aux_vaddr    = r_trunk_va ? r_trunk_va : eng->href_state.r_trunk_save_vaddr;
        if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
        int mrc = (q4_spec_mtp_catchup(&eng->href_ctx, &cmd, NULL) == Q4_OK) ? 0 : -1;
        if (mrc == 0 && start_pos + n_tok > eng->mtp_live_pos) eng->mtp_live_pos = start_pos + n_tok;
        return mrc;
    }
#endif
    if (start_pos + n_tok > eng->mtp_live_pos) eng->mtp_live_pos = start_pos + n_tok;
    (void)r_trunk_va;
    return 0;
}

int q4_engine_mtp_catchup(q4_engine_t *eng,
                          const int32_t *next_tokens,
                          uint32_t n_tok,
                          uint32_t start_pos) {
    return engine_mtp_catchup_at(eng, next_tokens, n_tok, start_pos, 0ULL);
}

int q4_engine_mtp_draft(q4_engine_t *eng,
                        int32_t prev_token,
                        uint32_t pos,
                        uint32_t step_idx,
                        float *out_logits) {
    if (!eng || !out_logits) return -1;
    uint32_t mtp_pos = (pos > 0u) ? (pos - 1u) : 0u;

    if (eng->dsp_ring_active && eng->ring && eng->io_scratch_host) {
        if (!eng->has_mtp_mapped) return -1;
        float *e_dst = (float *)(eng->io_scratch_host + eng->io_lo.embd_in_off);
        if (!eng->engram || q4_engram_read_token_embd(eng->engram, &prev_token, 1, e_dst, NULL) != 0) {
            return -1;
        }
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode           = Q4_OP_MTP_DRAFT;
        cmd.draft_steps      = 1u;
        cmd.pos_start        = mtp_pos;
        cmd.anchor_token_id  = (uint32_t)prev_token;
        cmd.embd_in_vaddr    = eng->io_scratch_dsp + eng->io_lo.embd_in_off;
        /* #68: aux_vaddr=0xFFFFFFFFULL chains directly from DSP ctx->buf_r_mtp for MTP-2/3! */
        cmd.aux_vaddr        = (step_idx == 0u)
                             ? (eng->ring->state.r_trunk_save_vaddr
                                + (uint64_t)eng->r_trunk_last_idx * 8192ULL * sizeof(float))
                             : 0xFFFFFFFFULL;
        cmd.logits_out_vaddr = eng->io_scratch_dsp + eng->io_lo.logits_out_off;
        cmd.out_tokens_vaddr = eng->io_scratch_dsp + eng->io_lo.out_tokens_off;
        cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_USE_HMX;
        if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
        if (eng->cfg.nop_perturb)       cmd.flags |= Q4_STEP_FLAG_NOP_PERTURB;
        if (eng->cfg.lm_head_shortlist) cmd.flags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;
        if (eng->vis_active && eng->vis_mrope_delta != 0) {
            int32_t *p3 = (int32_t *)(eng->io_scratch_host + eng->io_lo.pos_3d_off);
            int32_t sp = (int32_t)mtp_pos + eng->vis_mrope_delta;
            if (sp < 0) sp = 0;
            p3[0] = p3[1] = p3[2] = sp;
            if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);
            cmd.mrope_mode   = 1u;
            cmd.pos_3d_vaddr = eng->io_scratch_dsp + eng->io_lo.pos_3d_off;
            cmd.flags       |= Q4_STEP_FLAG_MROPE_3D;
        }
        q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
        int prc = eng_ring_submit(eng, &cmd, &cpl, 60000u);
        q4_ecache_release_dma40_pins(eng->ecache);
        accum_dsp_prof(eng, &cpl.prof);
        if (prc != Q4_OK) {
            log_dsp_cmd_fail(eng, "Q4_OP_MTP_DRAFT", &cmd, prc, &cpl);
            return -1;
        }
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, false);
        memcpy(out_logits, eng->io_scratch_host + eng->io_lo.logits_out_off,
               (size_t)eng->hw.vocab_size * sizeof(float));
        return 0;
    }

#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        if (!eng->has_mtp_mapped || !eng->engram) return -1;
        float emb[Q4_HIDDEN_SIZE];
        if (q4_engram_read_token_embd(eng->engram, &prev_token, 1, emb, NULL) != 0) return -1;
        const float *r_in = (step_idx == 0u)
                          ? ((const float *)(uintptr_t)eng->href_state.r_trunk_save_vaddr
                             + (size_t)eng->r_trunk_last_idx * 8192u)
                          : eng->href_r_mtp;
        float r_out[8192];
        uint32_t sflags = 0u;
        if (eng->cfg.dsp_ref_c_kernels) sflags |= Q4_STEP_FLAG_REF_C_KERNELS;
        if (eng->cfg.lm_head_shortlist) sflags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;
        int rc = q4_spec_mtp_step_ref(&eng->href_ctx, r_in, emb, mtp_pos, sflags,
                                      r_out, NULL, out_logits, NULL);
        if (rc != Q4_OK) return -1;
        memcpy(eng->href_r_mtp, r_out, sizeof(r_out));
        return 0;
    }
#endif

    uint64_t sim_st = mix64(eng->cur_state_hash ^ ((uint64_t)(uint32_t)prev_token + step_idx));
    cpu_ref_fill_logits(eng->ascii_tok, sim_st, prev_token, pos, eng->hw.vocab_size, out_logits, true, 3u);
    return 0;
}

static int engine_dflash2_ingest_at(q4_engine_t *eng,
                                    uint32_t n_tok,
                                    uint32_t start_pos,
                                    uint64_t taps_va,
                                    bool taps_dsp_local) {
    if (!eng || n_tok == 0u) return 0;
    if (eng->dsp_ring_active && eng->ring && eng->has_df_mapped) {
        if (n_tok > Q4_LIVE_MAX_BATCH_K) n_tok = Q4_LIVE_MAX_BATCH_K;
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode    = Q4_OP_DFLASH2_CONTEXT;
        cmd.batch_k   = n_tok;
        cmd.pos_start = start_pos;
        cmd.aux_vaddr = taps_va ? taps_va : eng->ring->state.df_taps_vaddr;
        cmd.flags     = Q4_STEP_FLAG_USE_HMX;
        if (taps_dsp_local)             cmd.flags |= Q4_STEP_FLAG_TAPS_DSP_LOCAL;
        if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
        q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
        int prc = eng_ring_submit(eng, &cmd, &cpl, 30000u);
        accum_dsp_prof(eng, &cpl.prof);
        if (prc != Q4_OK) {
            log_dsp_cmd_fail(eng, "Q4_OP_DFLASH2_CONTEXT", &cmd, prc, &cpl);
            return -1;
        }
        eng->dflash2_kv_pos = start_pos + n_tok;
        return 0;
    }
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active && eng->has_df_mapped) {
        if (n_tok > Q4_LIVE_MAX_BATCH_K) n_tok = Q4_LIVE_MAX_BATCH_K;
        uint32_t positions[Q4_LIVE_MAX_BATCH_K];
        for (uint32_t i = 0u; i < n_tok; i++) positions[i] = start_pos + i;
        uint64_t tva = taps_va ? taps_va : eng->href_state.df_taps_vaddr;
        int rc = q4_spec_dflash2_ingest_ref(&eng->href_ctx,
                                            (const float *)(uintptr_t)tva,
                                            positions, n_tok,
                                            eng->cfg.dsp_ref_c_kernels ? Q4_STEP_FLAG_REF_C_KERNELS : 0u);
        if (rc != Q4_OK) return -1;
        eng->dflash2_kv_pos = start_pos + n_tok;
        return 0;
    }
#endif
    (void)taps_va;
    (void)taps_dsp_local;
    eng->dflash2_kv_pos = start_pos + n_tok;
    return 0;
}

int q4_engine_dflash2_ingest(q4_engine_t *eng, uint32_t n_tok, uint32_t start_pos) {
    return engine_dflash2_ingest_at(eng, n_tok, start_pos, 0ULL, false);
}

int q4_engine_dflash2_draft_ex(q4_engine_t *eng,
                               int32_t anchor_token,
                               uint32_t anchor_pos,
                               uint32_t n_draft,
                               float *out_logits,
                               int32_t *out_sel_tokens,
                               float *out_sel_probs) {
    if (!eng || (!out_logits && !out_sel_tokens) || n_draft == 0) return -1;
    if (n_draft > Q4_DF_MAX_DRAFT) n_draft = Q4_DF_MAX_DRAFT;
    uint32_t vocab = eng->hw.vocab_size;

    if (eng->dsp_ring_active && eng->ring && eng->io_scratch_host) {
        if (!eng->has_df_mapped || !eng->engram) return -1;
        int32_t mask_id = eng->df_hdr.mask_token_id ? (int32_t)eng->df_hdr.mask_token_id
                                                    : (int32_t)Q4_TOK_DFLASH_MASK;
        int32_t blk_ids[Q4_DF_BLOCK_SIZE];
        blk_ids[0] = anchor_token;
        for (uint32_t b = 1; b < Q4_DF_BLOCK_SIZE; b++) blk_ids[b] = mask_id;
        float *e_dst = (float *)(eng->io_scratch_host + eng->io_lo.embd_in_off);
        if (q4_engram_read_token_embd(eng->engram, blk_ids, 2, e_dst, NULL) != 0) return -1;
        for (uint32_t b = 2; b < Q4_DF_BLOCK_SIZE; b++) {
            memcpy(e_dst + (size_t)b * Q4_HIDDEN_SIZE, e_dst + Q4_HIDDEN_SIZE,
                   Q4_HIDDEN_SIZE * sizeof(float));
        }
        if (out_sel_probs) {
            float *op_init = (float *)(eng->io_scratch_host + eng->io_lo.top16_vals_off);
            for (uint32_t i = 0; i < n_draft; i++) op_init[i] = 1.0f;
        }
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);

        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode           = Q4_OP_DFLASH2_DRAFT;
        cmd.draft_steps      = n_draft;
        cmd.pos_start        = anchor_pos;
        cmd.anchor_token_id  = (uint32_t)anchor_token;
        cmd.embd_in_vaddr    = eng->io_scratch_dsp + eng->io_lo.embd_in_off;
        cmd.logits_out_vaddr = out_sel_tokens ? 0ULL : (eng->io_scratch_dsp + eng->io_lo.logits_out_off);
        cmd.out_tokens_vaddr = eng->io_scratch_dsp + eng->io_lo.out_tokens_off;
        cmd.top16_vals_vaddr = eng->io_scratch_dsp + eng->io_lo.top16_vals_off;
        cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_USE_HMX;
        if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
        if (eng->cfg.nop_perturb)       cmd.flags |= Q4_STEP_FLAG_NOP_PERTURB;
        if (eng->cfg.lm_head_shortlist) cmd.flags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;
        q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
        int prc = eng_ring_submit(eng, &cmd, &cpl, 60000u);
        accum_dsp_prof(eng, &cpl.prof);
        if (prc != Q4_OK) {
            log_dsp_cmd_fail(eng, "Q4_OP_DFLASH2_DRAFT", &cmd, prc, &cpl);
            return -1;
        }
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, false);
        if (out_sel_tokens) {
            const uint32_t *ot = (const uint32_t *)(eng->io_scratch_host + eng->io_lo.out_tokens_off);
            for (uint32_t i = 0; i < n_draft; i++) out_sel_tokens[i] = (int32_t)ot[i];
        } else {
            memcpy(out_logits, eng->io_scratch_host + eng->io_lo.logits_out_off,
                   (size_t)n_draft * vocab * sizeof(float));
        }
        if (out_sel_probs) {
            const float *op = (const float *)(eng->io_scratch_host + eng->io_lo.top16_vals_off);
            for (uint32_t i = 0; i < n_draft; i++) {
                float p = op[i];
                out_sel_probs[i] = (isfinite(p) && p >= 0.0f && p <= 1.0f) ? p : 1.0f;
            }
        }
        return 0;
    }

#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        if (!eng->has_df_mapped || !eng->engram) return -1;
        int32_t mask_id = eng->df_hdr.mask_token_id ? (int32_t)eng->df_hdr.mask_token_id
                                                    : (int32_t)Q4_TOK_DFLASH_MASK;
        float blk_embd[Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE];
        int32_t pair[2] = { anchor_token, mask_id };
        if (q4_engram_read_token_embd(eng->engram, pair, 2, blk_embd, NULL) != 0) return -1;
        for (uint32_t b = 2; b < Q4_DF_BLOCK_SIZE; b++) {
            memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE, blk_embd + Q4_HIDDEN_SIZE,
                   Q4_HIDDEN_SIZE * sizeof(float));
        }
        uint32_t dtoks[Q4_DF_MAX_DRAFT] = {0};
        float    dprobs[Q4_DF_MAX_DRAFT];
        for (uint32_t i = 0; i < Q4_DF_MAX_DRAFT; i++) dprobs[i] = 1.0f;
        uint32_t sflags = 0u;
        if (eng->cfg.dsp_ref_c_kernels) sflags |= Q4_STEP_FLAG_REF_C_KERNELS;
        if (eng->cfg.lm_head_shortlist) sflags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;
        int rc = q4_spec_dflash2_block_ref(&eng->href_ctx, blk_embd, anchor_pos,
                                           (uint32_t)anchor_token, n_draft, sflags,
                                           NULL, dtoks, out_sel_probs ? dprobs : NULL,
                                           out_sel_tokens ? NULL : out_logits);
        if (rc != Q4_OK) return -1;
        if (out_sel_tokens) {
            for (uint32_t i = 0; i < n_draft; i++) out_sel_tokens[i] = (int32_t)dtoks[i];
        }
        if (out_sel_probs) {
            for (uint32_t i = 0; i < n_draft; i++) {
                float p = dprobs[i];
                out_sel_probs[i] = (isfinite(p) && p >= 0.0f && p <= 1.0f) ? p : 1.0f;
            }
        }
        return 0;
    }
#endif

    float *tmp_row = out_logits ? NULL : (float *)malloc((size_t)vocab * sizeof(float));
    if (!out_logits && !tmp_row) return -1;
    int32_t prev = anchor_token;
    for (uint32_t i = 0; i < n_draft; i++) {
        uint32_t p = anchor_pos + i;
        uint64_t sim_st = mix64(eng->cur_state_hash ^ ((uint64_t)(uint32_t)prev + i));
        float *row = out_logits ? (out_logits + (size_t)i * vocab) : tmp_row;
        cpu_ref_fill_logits(eng->ascii_tok, sim_st, prev, p, vocab, row, true, 5u);
        prev = q4_argmax_f32(row, vocab);
        if (out_sel_tokens) out_sel_tokens[i] = prev;
        if (out_sel_probs)  out_sel_probs[i]  = q4_spec_logit_prob(row, vocab, prev, 1.0f);
    }
    free(tmp_row);
    eng->dflash2_kv_pos = anchor_pos + n_draft;
    return 0;
}

int q4_engine_dflash2_draft(q4_engine_t *eng,
                            int32_t anchor_token,
                            uint32_t anchor_pos,
                            uint32_t n_draft,
                            float *out_logits,
                            int32_t *out_sel_tokens) {
    return q4_engine_dflash2_draft_ex(eng, anchor_token, anchor_pos, n_draft,
                                      out_logits, out_sel_tokens, NULL);
}

/* ============================================================================
 * Wave-15A-2: Fused Q4_OP_SPEC_COMMIT_AND_DRAFT (19) & 128 KiB Q4_RGN_IO_CTRL
 * ============================================================================ */
static inline float spec_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (uint32_t)((h >> 10) & 0x1Fu);
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t u = 0u;
    if (exp5 == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else if (exp5 == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const uint32_t two_m24_bits = 0x33800000u; /* 2^-24 exact */
            float two_m24 = 0.0f;
            memcpy(&two_m24, &two_m24_bits, sizeof(two_m24));
            float mag = (float)mant * two_m24;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

bool q4_cpl_extract_draft_inline(const q4_cpl_t *cpl,
                                 uint32_t max_ndraft,
                                 uint32_t vocab,
                                 int32_t *out_toks,
                                 float *out_probs,
                                 uint32_t *out_n_drafted) {
    if (out_n_drafted) *out_n_drafted = 0u;
    if (!cpl || vocab == 0u) return false;
    if ((cpl->flags & Q4_CPL_FLAG_GREEDY_INLINE) == 0u) return false;
    uint32_t n = cpl->n_out;
    if (n > Q4_DF_MAX_DRAFT) n = Q4_DF_MAX_DRAFT;
    if (max_ndraft > 0u && n > max_ndraft) n = max_ndraft;
    for (uint32_t i = 0u; i < n; i++) {
        if (cpl->greedy_toks[i] >= vocab) return false;
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (out_toks) out_toks[i] = (int32_t)cpl->greedy_toks[i];
        if (out_probs) {
            float p = spec_f16_bits_to_f32(cpl->greedy_top1_f16[i]);
            out_probs[i] = (isfinite(p) && p >= 0.0f && p <= 1.0f) ? p : 1.0f;
        }
    }
    if (out_n_drafted) *out_n_drafted = n;
    return true;
}

bool q4_io_ctrl_extract_draft_top2(const q4_io_ctrl_slab_t *slab,
                                   uint32_t max_ndraft,
                                   uint32_t vocab,
                                   int32_t *out_tok1,
                                   int32_t *out_tok2,
                                   float *out_p1,
                                   float *out_p2,
                                   uint32_t *out_n_drafted) {
    if (out_n_drafted) *out_n_drafted = 0u;
    if (!slab || vocab == 0u || max_ndraft == 0u) return false;
    uint32_t n = (max_ndraft > Q4_DF_MAX_DRAFT) ? Q4_DF_MAX_DRAFT : max_ndraft;
    for (uint32_t i = 0u; i < n; i++) {
        if (slab->draft_toks_top1[i] >= vocab || slab->draft_toks_top2[i] >= vocab) return false;
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (out_tok1) out_tok1[i] = (int32_t)slab->draft_toks_top1[i];
        if (out_tok2) out_tok2[i] = (int32_t)slab->draft_toks_top2[i];
        if (out_p1) {
            float p1 = spec_f16_bits_to_f32(slab->draft_p1_f16[i]);
            out_p1[i] = (isfinite(p1) && p1 >= 0.0f && p1 <= 1.0f) ? p1 : 1.0f;
        }
        if (out_p2) {
            float p2 = spec_f16_bits_to_f32(slab->draft_p2_f16[i]);
            out_p2[i] = (isfinite(p2) && p2 >= 0.0f && p2 <= 1.0f) ? p2 : 0.0f;
        }
    }
    if (out_n_drafted) *out_n_drafted = n;
    return true;
}

int q4_spec_build_cmd_commit_and_draft_tree(uint64_t io_ctrl_dsp_va,
                                            uint32_t n_keep,
                                            uint32_t pos_start,
                                            uint32_t draft_steps,
                                            int32_t anchor_token_id,
                                            bool taps_dsp_local,
                                            bool mask_embd_valid,
                                            bool tree_verify,
                                            const uint8_t win_path[8],
                                            bool want_top2,
                                            uint32_t extra_step_flags,
                                            q4_cmd_t *out_cmd) {
    if (!out_cmd || io_ctrl_dsp_va == 0ULL || n_keep == 0u || n_keep > 8u ||
        draft_steps > Q4_DF_MAX_DRAFT) {
        return -1;
    }
    uint8_t wp[8];
    memset(wp, 0, sizeof(wp));
    if (tree_verify) {
        if (!win_path || win_path[0] != 0u) return -1;
        wp[0] = 0u;
        for (uint32_t i = 1u; i < n_keep; i++) {
            if (win_path[i] <= win_path[i - 1u] || win_path[i] >= Q4_TREE_MAX_NODES) return -1;
            wp[i] = win_path[i];
        }
    }
    memset(out_cmd, 0, sizeof(*out_cmd));
    out_cmd->opcode          = Q4_OP_SPEC_COMMIT_AND_DRAFT;
    out_cmd->flags           = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_HAS_EMBD_IN | extra_step_flags;
    if (taps_dsp_local)             out_cmd->flags |= Q4_STEP_FLAG_TAPS_DSP_LOCAL;
    if (tree_verify)                out_cmd->flags |= Q4_STEP_FLAG_TREE_VERIFY;
    if (want_top2 && draft_steps > 0u) out_cmd->flags |= Q4_STEP_FLAG_TOP16_LOGITS;
    out_cmd->n_keep          = n_keep;
    out_cmd->pos_start       = pos_start;
    out_cmd->draft_steps     = draft_steps;
    out_cmd->anchor_token_id = (uint32_t)anchor_token_id;
    out_cmd->embd_in_vaddr   = io_ctrl_dsp_va + (uint64_t)offsetof(q4_io_ctrl_slab_t, anchor_embd_bf16);
    out_cmd->aux_vaddr       = io_ctrl_dsp_va;
    out_cmd->arg[0]          = tree_verify ? q4_pack_u8x8(wp) : 0ULL;
    out_cmd->arg[1]          = mask_embd_valid
                             ? (io_ctrl_dsp_va + (uint64_t)offsetof(q4_io_ctrl_slab_t, mask_embd_bf16))
                             : 0ULL;
    out_cmd->arg[7]          = 1ULL; /* BF16 indicator for anchor_embd_bf16 & mask_embd_bf16 */
    return 0;
}

int q4_spec_build_cmd_commit_and_draft(uint64_t io_ctrl_dsp_va,
                                       uint32_t n_keep,
                                       uint32_t pos_start,
                                       uint32_t draft_steps,
                                       int32_t anchor_token_id,
                                       bool taps_dsp_local,
                                       bool mask_embd_valid,
                                       uint32_t extra_step_flags,
                                       q4_cmd_t *out_cmd) {
    return q4_spec_build_cmd_commit_and_draft_tree(io_ctrl_dsp_va, n_keep, pos_start,
                                                   draft_steps, anchor_token_id,
                                                   taps_dsp_local, mask_embd_valid,
                                                   false, NULL, false,
                                                   extra_step_flags, out_cmd);
}

int q4_spec_stage_verify_io_ctrl(q4_io_ctrl_slab_t *slab,
                                 uint64_t slab_dsp_va,
                                 const int32_t *tokens,
                                 uint32_t n_tok,
                                 const uint16_t *embd_bf16,
                                 const float *ple_f32,
                                 bool ple_zero_fill,
                                 const int32_t *pos_3d,
                                 uint32_t start_pos,
                                 bool capture_taps,
                                 bool taps_dsp_local,
                                 bool verify_nomut,
                                 uint32_t extra_step_flags,
                                 q4_cmd_t *out_cmd) {
    if (!slab || slab_dsp_va == 0ULL || !tokens || !out_cmd || n_tok == 0u || n_tok > 8u) {
        return -1;
    }
    for (uint32_t i = 0u; i < n_tok; i++) slab->tokens_in[i] = (uint32_t)tokens[i];
    if (embd_bf16) {
        memcpy(&slab->embd_in_bf16[0][0], embd_bf16,
               (size_t)n_tok * Q4_HIDDEN_SIZE * sizeof(uint16_t));
    }
    bool has_ple = false;
    if (ple_zero_fill) {
        memset(&slab->ple_emb_bf16[0][0], 0, (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(uint16_t));
        has_ple = true;
    } else if (ple_f32) {
        const size_t n_el = (size_t)n_tok * Q4_PLE_TOTAL_DIM;
        uint16_t *dst = &slab->ple_emb_bf16[0][0];
        for (size_t i = 0u; i < n_el; i++) dst[i] = q4ix_fp32_to_bf16_rne(ple_f32[i]);
        has_ple = true;
    }
    if (pos_3d) {
        for (uint32_t i = 0u; i < n_tok; i++) {
            slab->pos_3d[i][0] = pos_3d[3u * i + 0u];
            slab->pos_3d[i][1] = pos_3d[3u * i + 1u];
            slab->pos_3d[i][2] = pos_3d[3u * i + 2u];
        }
    }
    memset(out_cmd, 0, sizeof(*out_cmd));
    out_cmd->opcode           = Q4_OP_FORWARD_TRUNK;
    out_cmd->batch_k          = n_tok;
    out_cmd->pos_start        = start_pos;
    out_cmd->accel_mask       = Q4_ACCEL_NPU_DEFAULT;
    out_cmd->tokens_vaddr     = slab_dsp_va + (uint64_t)offsetof(q4_io_ctrl_slab_t, tokens_in);
    out_cmd->embd_in_vaddr    = embd_bf16
                              ? (slab_dsp_va + (uint64_t)offsetof(q4_io_ctrl_slab_t, embd_in_bf16)) : 0ULL;
    out_cmd->ple_emb_vaddr    = has_ple
                              ? (slab_dsp_va + (uint64_t)offsetof(q4_io_ctrl_slab_t, ple_emb_bf16)) : 0ULL;
    out_cmd->hidden_out_vaddr = 0ULL;
    out_cmd->logits_out_vaddr = 0ULL;
    out_cmd->out_tokens_vaddr = slab_dsp_va + (uint64_t)offsetof(q4_io_ctrl_slab_t, out_tokens);
    out_cmd->flags            = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_PROFILE_DETAIL |
                                Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX |
                                Q4_STEP_FLAG_ALL_LOGITS | extra_step_flags;
    if (embd_bf16) {
        out_cmd->flags  |= Q4_STEP_FLAG_HAS_EMBD_IN;
        out_cmd->arg[7] |= 1ULL;
    }
    if (has_ple) {
        out_cmd->flags  |= Q4_STEP_FLAG_HAS_PLE_EMB;
        out_cmd->arg[7] |= 2ULL;
    }
    if (pos_3d) {
        out_cmd->mrope_mode   = 1u;
        out_cmd->pos_3d_vaddr = slab_dsp_va + (uint64_t)offsetof(q4_io_ctrl_slab_t, pos_3d);
        out_cmd->flags       |= Q4_STEP_FLAG_MROPE_3D;
    }
    if (capture_taps) {
        out_cmd->flags |= Q4_STEP_FLAG_CAPTURE_TAPS | Q4_STEP_FLAG_SAVE_R_TRUNK;
        if (verify_nomut && taps_dsp_local) out_cmd->flags |= Q4_STEP_FLAG_TAPS_DSP_LOCAL;
    }
    if (verify_nomut) out_cmd->flags |= Q4_STEP_FLAG_VERIFY_NOMUT;
    return 0;
}

int q4_spec_stage_verify_tree_io_ctrl(q4_io_ctrl_slab_t *slab,
                                      uint64_t slab_dsp_va,
                                      const q4_spec_tree_t *tree,
                                      const uint16_t *embd_bf16,
                                      const float *ple_f32,
                                      bool ple_zero_fill,
                                      const int32_t *pos_3d,
                                      uint32_t start_pos,
                                      bool capture_taps,
                                      bool taps_dsp_local,
                                      uint32_t extra_step_flags,
                                      q4_cmd_t *out_cmd) {
    if (!tree || !q4_tree_validate(tree)) return -1;
    int rc = q4_spec_stage_verify_io_ctrl(slab, slab_dsp_va, tree->tokens, tree->k_nodes,
                                          embd_bf16, ple_f32, ple_zero_fill, pos_3d,
                                          start_pos, capture_taps, taps_dsp_local,
                                          true /* verify_nomut */, extra_step_flags, out_cmd);
    if (rc != 0) return rc;
    memcpy(slab->hdr.tree_parent, tree->parent_idx, Q4_TREE_MAX_NODES);
    memcpy(slab->hdr.tree_depth,  tree->depth,      Q4_TREE_MAX_NODES);
    out_cmd->flags |= Q4_STEP_FLAG_TREE_VERIFY;
    out_cmd->arg[5] = q4_pack_u8x8(tree->parent_idx);
    out_cmd->arg[6] = q4_pack_u8x8(tree->depth);
    return 0;
}

int q4_spec_commit_and_draft_via_transport(const q4_spec_fused_transport_t *tr,
                                           uint32_t n_keep,
                                           uint32_t verify_k,
                                           uint32_t pos_start,
                                           int32_t next_anchor_tok,
                                           uint32_t next_draft_steps,
                                           int32_t *out_sel_tokens,
                                           float *out_sel_probs,
                                           uint32_t *out_n_drafted,
                                           bool *out_used_fused,
                                           q4_cpl_t *out_cpl) {
    if (out_n_drafted)  *out_n_drafted  = 0u;
    if (out_used_fused) *out_used_fused = false;
    if (tr && tr->out_has_top2) *tr->out_has_top2 = false;
    if (out_cpl) memset(out_cpl, 0, sizeof(*out_cpl));
    if (!tr || n_keep == 0u || n_keep > 8u || next_draft_steps > Q4_DF_MAX_DRAFT) return -1;

    const bool fused_disabled = (tr->io_fused_unsupported && *tr->io_fused_unsupported);
    const bool can_fuse = (!fused_disabled &&
                           tr->io_ctrl_host != NULL &&
                           tr->io_ctrl_dsp_va != 0ULL &&
                           tr->submit_cmd != NULL &&
                           ((tr->dsp_caps & Q4_DSP_CAP_SPEC_COMMIT_DRAFT) != 0u));

    if (!can_fuse) {
        if (!tr->fallback_3op) return -1;
        return tr->fallback_3op(tr->ctx, n_keep, verify_k, pos_start,
                                next_anchor_tok, next_draft_steps,
                                out_sel_tokens, out_sel_probs, out_n_drafted);
    }

    q4_io_ctrl_slab_t *ioc = tr->io_ctrl_host;
    ioc->hdr.magic           = Q4_IO_CTRL_MAGIC;
    ioc->hdr.version         = Q4_IO_CTRL_VER;
    if (tr->want_top2 && next_draft_steps > 0u) {
        ioc->hdr.flags |= Q4_IO_CTRL_FLAG_WANT_TOP2;
    } else {
        ioc->hdr.flags &= ~Q4_IO_CTRL_FLAG_WANT_TOP2;
    }
    ioc->hdr.commit_count    = n_keep;
    ioc->hdr.draft_steps     = next_draft_steps;
    ioc->hdr.taps_pos_start  = pos_start;
    ioc->hdr.taps_flags      = (tr->taps_dsp_local ? 1u : 0u) | (tr->tree_verify ? 2u : 0u);
    ioc->hdr.anchor_token_id = (uint32_t)next_anchor_tok;
    if (tr->tree_verify) {
        memset(ioc->hdr.win_path, 0, sizeof(ioc->hdr.win_path));
        memcpy(ioc->hdr.win_path, tr->win_path, n_keep);
    }

    if (next_draft_steps > 0u) {
        if (!tr->load_anchor_bf16 ||
            tr->load_anchor_bf16(tr->ctx, next_anchor_tok, ioc->anchor_embd_bf16) != 0) {
            return -1;
        }
    }

    /* Single 128 KiB pre-sync on io_ctrl_fd ONLY (NEVER 17.0 MiB io_scratch_fd!) */
    if (!tr->no_dmabuf_sync && tr->sync_fd && tr->io_ctrl_fd >= 0) {
        tr->sync_fd(tr->ctx, tr->io_ctrl_fd, true);
    }

    q4_cmd_t cmd;
    if (q4_spec_build_cmd_commit_and_draft_tree(tr->io_ctrl_dsp_va, n_keep, pos_start,
                                                next_draft_steps, next_anchor_tok,
                                                tr->taps_dsp_local, tr->mask_embd_valid,
                                                tr->tree_verify,
                                                tr->tree_verify ? tr->win_path : NULL,
                                                tr->want_top2,
                                                tr->base_step_flags, &cmd) != 0) {
        return -1;
    }

    q4_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    int prc = tr->submit_cmd(tr->ctx, &cmd, &cpl);
    if (out_cpl) *out_cpl = cpl;

    if (prc == Q4_ERR_BAD_OPCODE || cpl.status == Q4_ERR_BAD_OPCODE) {
        if (tr->io_fused_unsupported) *tr->io_fused_unsupported = true;
        if (out_used_fused) *out_used_fused = false;
        if (!tr->fallback_3op) return Q4_ERR_BAD_OPCODE;
        return tr->fallback_3op(tr->ctx, n_keep, verify_k, pos_start,
                                next_anchor_tok, next_draft_steps,
                                out_sel_tokens, out_sel_probs, out_n_drafted);
    }
    if (prc != Q4_OK || cpl.status != Q4_OK) {
        return -1;
    }

    if (out_used_fused) *out_used_fused = true;
    if (next_draft_steps == 0u || cpl.n_out == 0u) {
        /* Commit + context ingest only (EOS/stop/SAM/max_tokens) or clean mid-op abort: 0 post-sync! */
        if (out_n_drafted) *out_n_drafted = 0u;
        return 0;
    }

    /* Wave-14C-2 top-2 draft readback: ONLY syncs 128 KiB io_ctrl_fd when DSP sets Q4_CPL_FLAG_DRAFT_TOP2! */
    if (tr->want_top2 && ((cpl.flags & Q4_CPL_FLAG_DRAFT_TOP2) != 0u)) {
        if (!tr->no_dmabuf_sync && tr->sync_fd && tr->io_ctrl_fd >= 0) {
            tr->sync_fd(tr->ctx, tr->io_ctrl_fd, false);
        }
        uint32_t max_n = (cpl.n_out < next_draft_steps) ? cpl.n_out : next_draft_steps;
        uint32_t nd_out = 0u;
        if (q4_io_ctrl_extract_draft_top2(ioc, max_n, tr->vocab_size,
                                          out_sel_tokens, tr->out_tok2,
                                          out_sel_probs, tr->out_p2, &nd_out)) {
            if (tr->out_has_top2) *tr->out_has_top2 = true;
            if (out_n_drafted) *out_n_drafted = nd_out;
            return 0;
        }
    }

    uint32_t nd_out = 0u;
    if (q4_cpl_extract_draft_inline(&cpl, next_draft_steps, tr->vocab_size,
                                    out_sel_tokens, out_sel_probs, &nd_out)) {
        /* Fast path: inline cpl.greedy_toks + cpl.greedy_top1_f16 -> 0 post-sync! */
        if (tr->out_tok2 && out_sel_tokens) {
            for (uint32_t i = 0u; i < nd_out; i++) tr->out_tok2[i] = out_sel_tokens[i];
        }
        if (tr->out_p2) {
            for (uint32_t i = 0u; i < nd_out; i++) tr->out_p2[i] = 0.0f;
        }
        if (out_n_drafted) *out_n_drafted = nd_out;
        return 0;
    }

    /* Defensive fallback if a skeleton did not set Q4_CPL_FLAG_GREEDY_INLINE: sync 128 KiB io_ctrl_fd only */
    if (!tr->no_dmabuf_sync && tr->sync_fd && tr->io_ctrl_fd >= 0) {
        tr->sync_fd(tr->ctx, tr->io_ctrl_fd, false);
    }
    uint32_t n = cpl.n_out;
    if (n > next_draft_steps) n = next_draft_steps;
    if (n > Q4_DF_MAX_DRAFT)  n = Q4_DF_MAX_DRAFT;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t t = ioc->draft_toks_top1[i];
        if (t >= tr->vocab_size) return -1;
        if (out_sel_tokens) out_sel_tokens[i] = (int32_t)t;
        if (tr->out_tok2)   tr->out_tok2[i]   = (int32_t)t;
        if (out_sel_probs) {
            float p = spec_f16_bits_to_f32(ioc->draft_p1_f16[i]);
            out_sel_probs[i] = (isfinite(p) && p >= 0.0f && p <= 1.0f) ? p : 1.0f;
        }
        if (tr->out_p2) tr->out_p2[i] = 0.0f;
    }
    if (out_n_drafted) *out_n_drafted = n;
    return 0;
}

static int eng_spec_load_anchor_bf16(void *ctx, int32_t anchor_tok, uint16_t *dst_2048) {
    q4_engine_t *eng = (q4_engine_t *)ctx;
    if (!eng || !eng->engram || !dst_2048) return -1;
    return q4_engram_read_token_embd_bf16(eng->engram, &anchor_tok, 1u, dst_2048);
}

static void eng_spec_sync_fd(void *ctx, int32_t fd, bool is_write) {
    (void)ctx;
    dmabuf_sync_dir(fd, is_write);
}

static int eng_spec_submit_dsp(void *ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    q4_engine_t *eng = (q4_engine_t *)ctx;
    int prc = eng_ring_submit(eng, cmd, out_cpl, 60000u);
    if (prc != Q4_OK && prc != Q4_ERR_BAD_OPCODE) {
        log_dsp_cmd_fail(eng, "Q4_OP_SPEC_COMMIT_AND_DRAFT", cmd, prc, out_cpl);
    }
    return prc;
}

#if defined(Q4_USE_DSP_HOST_REF)
static int eng_spec_submit_href(void *ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    q4_engine_t *eng = (q4_engine_t *)ctx;
    if (!eng || !eng->href_active || !q4_engine_spec_commit_and_draft) return Q4_ERR_BAD_OPCODE;
    int rc = q4_engine_spec_commit_and_draft(&eng->href_ctx, cmd, out_cpl);
    if (out_cpl) out_cpl->status = rc;
    return rc;
}
#endif

typedef struct eng_spec_fb_ctx {
    q4_engine_t   *eng;
    bool           tree_verify;
    uint8_t        win_path[8];
    bool           want_top2;
    int32_t       *out_tok2;
    float         *out_p2;
    bool          *out_has_top2;
} eng_spec_fb_ctx_t;

static int eng_spec_load_anchor_bf16_fb(void *ctx, int32_t anchor_tok, uint16_t *dst_2048) {
    eng_spec_fb_ctx_t *fc = (eng_spec_fb_ctx_t *)ctx;
    return eng_spec_load_anchor_bf16(fc ? fc->eng : NULL, anchor_tok, dst_2048);
}

static int eng_spec_submit_dsp_fb(void *ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    eng_spec_fb_ctx_t *fc = (eng_spec_fb_ctx_t *)ctx;
    return eng_spec_submit_dsp(fc ? fc->eng : NULL, cmd, out_cpl);
}

#if defined(Q4_USE_DSP_HOST_REF)
static int eng_spec_submit_href_fb(void *ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    eng_spec_fb_ctx_t *fc = (eng_spec_fb_ctx_t *)ctx;
    return eng_spec_submit_href(fc ? fc->eng : NULL, cmd, out_cpl);
}
#endif

static int eng_spec_fallback_3op_tree(void *ctx,
                                      uint32_t n_keep,
                                      uint32_t verify_k,
                                      uint32_t pos_start,
                                      int32_t next_anchor_tok,
                                      uint32_t next_draft_steps,
                                      int32_t *out_sel_tokens,
                                      float *out_sel_probs,
                                      uint32_t *out_n_drafted) {
    eng_spec_fb_ctx_t *fc = (eng_spec_fb_ctx_t *)ctx;
    q4_engine_t *eng = fc ? fc->eng : NULL;
    if (out_n_drafted) *out_n_drafted = 0u;
    if (fc && fc->out_has_top2) *fc->out_has_top2 = false;
    if (!eng) return -1;
    if (fc->tree_verify) {
        if (q4_engine_state_commit_tree(eng, fc->win_path, n_keep, verify_k) != 0) return -1;
    } else {
        if (q4_engine_state_commit(eng, n_keep, verify_k) != 0) return -1;
    }
    (void)q4_engine_dflash2_ingest(eng, n_keep, pos_start);
    if (next_draft_steps > 0u) {
        if (fc->want_top2) {
            bool got_t2 = false;
            if (q4_engine_dflash2_draft_top2(eng, next_anchor_tok, pos_start + n_keep,
                                             next_draft_steps,
                                             out_sel_tokens, fc->out_tok2,
                                             out_sel_probs, fc->out_p2, &got_t2) != 0) {
                return -1;
            }
            if (fc->out_has_top2) *fc->out_has_top2 = got_t2;
        } else {
            if (q4_engine_dflash2_draft_ex(eng, next_anchor_tok, pos_start + n_keep,
                                           next_draft_steps, NULL,
                                           out_sel_tokens, out_sel_probs) != 0) {
                return -1;
            }
        }
        if (out_n_drafted) *out_n_drafted = next_draft_steps;
    }
    return 0;
}

int q4_engine_dflash2_draft_top2(q4_engine_t *eng,
                                 int32_t anchor_token,
                                 uint32_t anchor_pos,
                                 uint32_t n_draft,
                                 int32_t *out_tok1,
                                 int32_t *out_tok2,
                                 float *out_p1,
                                 float *out_p2,
                                 bool *out_has_top2) {
    if (out_has_top2) *out_has_top2 = false;
    if (!eng || !out_tok1 || n_draft == 0u) return -1;
    if (n_draft > Q4_DF_MAX_DRAFT) n_draft = Q4_DF_MAX_DRAFT;
    const uint32_t vocab = eng->hw.vocab_size;

    /* Live DSP path: use 128 KiB Q4_RGN_IO_CTRL + Q4_STEP_FLAG_TOP16_LOGITS when CAP_TREE_VERIFY_K8 advertised */
    if (eng->dsp_ring_active && eng->ring && eng->has_df_mapped && eng->engram &&
        eng->io_ctrl_host && eng->io_ctrl_dsp != 0ULL &&
        ((eng->dsp_caps & Q4_DSP_CAP_TREE_VERIFY_K8) != 0u)) {
        q4_io_ctrl_slab_t *ioc = eng->io_ctrl_host;
        ioc->hdr.magic           = Q4_IO_CTRL_MAGIC;
        ioc->hdr.version         = Q4_IO_CTRL_VER;
        ioc->hdr.flags          |= Q4_IO_CTRL_FLAG_WANT_TOP2;
        ioc->hdr.draft_steps     = n_draft;
        ioc->hdr.anchor_token_id = (uint32_t)anchor_token;
        if (q4_engram_read_token_embd_bf16(eng->engram, &anchor_token, 1u,
                                           ioc->anchor_embd_bf16) != 0) {
            return -1;
        }
        if (!eng->cfg.no_dmabuf_sync && eng->io_ctrl_fd >= 0) {
            dmabuf_sync_dir(eng->io_ctrl_fd, true);
        }

        q4_cmd_t cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.opcode           = Q4_OP_DFLASH2_DRAFT;
        cmd.draft_steps      = n_draft;
        cmd.pos_start        = anchor_pos;
        cmd.anchor_token_id  = (uint32_t)anchor_token;
        cmd.embd_in_vaddr    = eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, anchor_embd_bf16);
        cmd.aux_vaddr        = eng->io_ctrl_dsp;
        cmd.out_tokens_vaddr = eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, out_tokens);
        cmd.arg[1]           = eng->io_ctrl_mask_valid
                             ? (eng->io_ctrl_dsp + (uint64_t)offsetof(q4_io_ctrl_slab_t, mask_embd_bf16))
                             : 0ULL;
        cmd.arg[7]           = 1ULL; /* BF16 anchor & mask */
        cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_TOP16_LOGITS;
        if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
        if (eng->cfg.nop_perturb)       cmd.flags |= Q4_STEP_FLAG_NOP_PERTURB;
        if (eng->cfg.lm_head_shortlist) cmd.flags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;

        q4_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        int prc = eng_ring_submit(eng, &cmd, &cpl, 60000u);
        accum_dsp_prof(eng, &cpl.prof);
        if (prc != Q4_OK) {
            log_dsp_cmd_fail(eng, "Q4_OP_DFLASH2_DRAFT[TOP2]", &cmd, prc, &cpl);
            return -1;
        }
        if ((cpl.flags & Q4_CPL_FLAG_DRAFT_TOP2) != 0u) {
            if (!eng->cfg.no_dmabuf_sync && eng->io_ctrl_fd >= 0) {
                dmabuf_sync_dir(eng->io_ctrl_fd, false);
            }
            uint32_t got_n = 0u;
            if (q4_io_ctrl_extract_draft_top2(ioc, n_draft, vocab,
                                              out_tok1, out_tok2, out_p1, out_p2, &got_n) &&
                got_n >= n_draft) {
                if (out_has_top2) *out_has_top2 = true;
                return 0;
            }
        }
        /* Graceful fallback if DSP omitted Q4_CPL_FLAG_DRAFT_TOP2 */
        uint32_t got_n = 0u;
        if (!q4_cpl_extract_draft_inline(&cpl, n_draft, vocab, out_tok1, out_p1, &got_n)) {
            if (!eng->cfg.no_dmabuf_sync && eng->io_ctrl_fd >= 0) {
                dmabuf_sync_dir(eng->io_ctrl_fd, false);
            }
            for (uint32_t i = 0u; i < n_draft; i++) {
                out_tok1[i] = (int32_t)ioc->out_tokens[i];
                if (out_p1) out_p1[i] = 1.0f;
            }
        }
        for (uint32_t i = 0u; i < n_draft; i++) {
            if (out_tok2) out_tok2[i] = out_tok1[i];
            if (out_p2)   out_p2[i]   = 0.0f;
        }
        return 0;
    }

    if (eng->dsp_ring_active
#if defined(Q4_USE_DSP_HOST_REF)
        || eng->href_active
#endif
       ) {
        if (q4_engine_dflash2_draft_ex(eng, anchor_token, anchor_pos, n_draft,
                                       NULL, out_tok1, out_p1) != 0) {
            return -1;
        }
        for (uint32_t i = 0u; i < n_draft; i++) {
            if (out_tok2) out_tok2[i] = out_tok1[i];
            if (out_p2)   out_p2[i]   = 0.0f;
        }
        return 0;
    }

    /* CPU-ref mock top-2 draft (exact bimodal fork rescue test support for [UNIT-32C]!) */
    float *tmp_row = (float *)malloc((size_t)vocab * sizeof(float));
    if (!tmp_row) return -1;
    uint64_t sim_target_st = eng->cur_state_hash;
    int32_t  prev = anchor_token;
    for (uint32_t i = 0u; i < n_draft; i++) {
        uint32_t p = anchor_pos + i;
        sim_target_st = mix64(sim_target_st ^ ((uint64_t)(uint32_t)prev + 0x9E3779B97F4A7C15ULL * (p + 1ULL)));
        cpu_ref_fill_logits(eng->ascii_tok, sim_target_st, prev, p, vocab, tmp_row, false, 0u);
        int32_t target_best = q4_argmax_f32(tmp_row, vocab);
        int32_t second_best = (target_best + 1) % (int32_t)vocab;
        float best2 = -1e30f;
        for (uint32_t v = 0u; v < vocab; v++) {
            if ((int32_t)v == target_best) continue;
            if (tmp_row[v] > best2) { best2 = tmp_row[v]; second_best = (int32_t)v; }
        }
        if (eng->mock_tree_bimodal && (i == 0u || i == 1u)) {
            /* Deterministic bimodal rescue: place exact target_best as runner-up tok2[i] (p1=0.52, p2=0.35)! */
            out_tok1[i] = second_best;
            if (out_tok2) out_tok2[i] = target_best;
            if (out_p1)   out_p1[i]   = 0.52f;
            if (out_p2)   out_p2[i]   = 0.35f;
            prev = target_best;
        } else {
            out_tok1[i] = target_best;
            if (out_tok2) out_tok2[i] = second_best;
            if (out_p1)   out_p1[i]   = 0.90f;
            if (out_p2)   out_p2[i]   = 0.05f;
            prev = target_best;
        }
    }
    free(tmp_row);
    eng->dflash2_kv_pos = anchor_pos + n_draft;
    if (out_has_top2) *out_has_top2 = true;
    return 0;
}

int q4_engine_dflash2_commit_and_draft_tree(q4_engine_t *eng,
                                            uint32_t n_keep,
                                            uint32_t verify_k,
                                            uint32_t pos_start,
                                            int32_t next_anchor_tok,
                                            uint32_t next_draft_steps,
                                            bool taps_dsp_local,
                                            bool tree_verify,
                                            const uint8_t win_path[8],
                                            bool want_top2,
                                            int32_t *out_tok1,
                                            int32_t *out_tok2,
                                            float *out_p1,
                                            float *out_p2,
                                            uint32_t *out_n_drafted,
                                            bool *out_has_top2,
                                            bool *out_used_fused) {
    if (out_n_drafted)  *out_n_drafted  = 0u;
    if (out_has_top2)   *out_has_top2   = false;
    if (out_used_fused) *out_used_fused = false;
    if (!eng || n_keep == 0u || n_keep > 8u || next_draft_steps > Q4_DF_MAX_DRAFT) return -1;
    if (tree_verify && !win_path) return -1;

    uint32_t extra_flags = 0u;
    if (eng->cfg.dsp_ref_c_kernels) extra_flags |= Q4_STEP_FLAG_REF_C_KERNELS;
    if (eng->cfg.nop_perturb)       extra_flags |= Q4_STEP_FLAG_NOP_PERTURB;
    if (eng->cfg.lm_head_shortlist) extra_flags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;

    eng_spec_fb_ctx_t fc;
    memset(&fc, 0, sizeof(fc));
    fc.eng          = eng;
    fc.tree_verify  = tree_verify;
    fc.want_top2    = want_top2;
    fc.out_tok2     = out_tok2;
    fc.out_p2       = out_p2;
    fc.out_has_top2 = out_has_top2;
    if (tree_verify) memcpy(fc.win_path, win_path, n_keep);

    if (eng->dsp_ring_active && eng->ring && eng->has_df_mapped) {
        q4_spec_fused_transport_t tr;
        memset(&tr, 0, sizeof(tr));
        tr.ctx                  = &fc;
        tr.io_ctrl_host         = eng->io_ctrl_host;
        tr.io_ctrl_dsp_va       = eng->io_ctrl_dsp;
        tr.io_ctrl_fd           = eng->io_ctrl_fd;
        tr.vocab_size           = eng->hw.vocab_size;
        tr.dsp_caps             = eng->dsp_caps;
        tr.base_step_flags      = extra_flags;
        tr.mask_embd_valid      = eng->io_ctrl_mask_valid;
        tr.taps_dsp_local       = taps_dsp_local;
        tr.no_dmabuf_sync       = eng->cfg.no_dmabuf_sync;
        tr.io_fused_unsupported = &eng->spec_fused_unsupported;
        tr.tree_verify          = tree_verify;
        if (tree_verify) memcpy(tr.win_path, win_path, n_keep);
        tr.want_top2            = want_top2;
        tr.out_tok2             = out_tok2;
        tr.out_p2               = out_p2;
        tr.out_has_top2         = out_has_top2;
        tr.load_anchor_bf16     = eng_spec_load_anchor_bf16_fb;
        tr.sync_fd              = eng_spec_sync_fd;
        tr.submit_cmd           = eng_spec_submit_dsp_fb;
        tr.fallback_3op         = eng_spec_fallback_3op_tree;

        q4_cpl_t cpl;
        bool used = false;
        int rc = q4_spec_commit_and_draft_via_transport(&tr, n_keep, verify_k, pos_start,
                                                        next_anchor_tok, next_draft_steps,
                                                        out_tok1, out_p1,
                                                        out_n_drafted, &used, &cpl);
        if (rc != 0) return rc;
        if (out_used_fused) *out_used_fused = used;
        if (used) {
            accum_dsp_prof(eng, &cpl.prof);
            eng_hist_commit_verify(eng, tree_verify ? win_path : NULL, n_keep);
            eng->kv_pos           = cpl.out_seq_len ? cpl.out_seq_len : (pos_start + n_keep);
            eng->dflash2_kv_pos   = cpl.out_df_ctx_len ? cpl.out_df_ctx_len : (pos_start + n_keep);
            eng->r_trunk_last_idx = n_keep - 1u;
            if (n_keep < verify_k) eng->rollback_count++;
            eng->spec_fused_calls++;
            if (next_draft_steps == 0u) eng->spec_fused_zero_draft_calls++;
        } else {
            eng->spec_fused_fallback_calls++;
        }
        return 0;
    }

#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active && eng->has_df_mapped) {
        q4_spec_fused_transport_t tr;
        memset(&tr, 0, sizeof(tr));
        tr.ctx                  = &fc;
        tr.io_ctrl_host         = eng->io_ctrl_host;
        tr.io_ctrl_dsp_va       = eng->io_ctrl_dsp;
        tr.io_ctrl_fd           = -1;
        tr.vocab_size           = eng->hw.vocab_size;
        tr.dsp_caps             = eng->dsp_caps;
        tr.base_step_flags      = extra_flags;
        tr.mask_embd_valid      = eng->io_ctrl_mask_valid;
        tr.taps_dsp_local       = taps_dsp_local;
        tr.no_dmabuf_sync       = true;
        tr.io_fused_unsupported = &eng->spec_fused_unsupported;
        tr.tree_verify          = tree_verify;
        if (tree_verify) memcpy(tr.win_path, win_path, n_keep);
        tr.want_top2            = want_top2;
        tr.out_tok2             = out_tok2;
        tr.out_p2               = out_p2;
        tr.out_has_top2         = out_has_top2;
        tr.load_anchor_bf16     = eng_spec_load_anchor_bf16_fb;
        tr.sync_fd              = NULL;
        tr.submit_cmd           = eng_spec_submit_href_fb;
        tr.fallback_3op         = eng_spec_fallback_3op_tree;

        q4_cpl_t cpl;
        bool used = false;
        int rc = q4_spec_commit_and_draft_via_transport(&tr, n_keep, verify_k, pos_start,
                                                        next_anchor_tok, next_draft_steps,
                                                        out_tok1, out_p1,
                                                        out_n_drafted, &used, &cpl);
        if (rc != 0) return rc;
        if (out_used_fused) *out_used_fused = used;
        if (used) {
            accum_dsp_prof(eng, &cpl.prof);
            eng_hist_commit_verify(eng, tree_verify ? win_path : NULL, n_keep);
            eng->kv_pos           = eng->href_state.seq_len;
            eng->dflash2_kv_pos   = eng->href_state.df_ctx_len;
            eng->r_trunk_last_idx = n_keep - 1u;
            if (n_keep < verify_k) eng->rollback_count++;
            eng->spec_fused_calls++;
            if (next_draft_steps == 0u) eng->spec_fused_zero_draft_calls++;
        } else {
            eng->spec_fused_fallback_calls++;
        }
        return 0;
    }
#endif

    /* CPU-ref backend (plus mock_fused_spec / mock_tree_verify for [UNIT-32A/C] end-to-end parity!) */
    int rc = eng_spec_fallback_3op_tree(&fc, n_keep, verify_k, pos_start,
                                        next_anchor_tok, next_draft_steps,
                                        out_tok1, out_p1, out_n_drafted);
    if (rc != 0) return rc;
    if (eng->mock_fused_spec) {
        if (out_used_fused) *out_used_fused = true;
        eng->spec_fused_calls++;
        if (next_draft_steps == 0u) eng->spec_fused_zero_draft_calls++;
    } else {
        eng->spec_fused_fallback_calls++;
    }
    return 0;
}

int q4_engine_dflash2_commit_and_draft(q4_engine_t *eng,
                                       uint32_t n_keep,
                                       uint32_t verify_k,
                                       uint32_t pos_start,
                                       int32_t next_anchor_tok,
                                       uint32_t next_draft_steps,
                                       bool taps_dsp_local,
                                       int32_t *out_sel_tokens,
                                       float *out_sel_probs,
                                       uint32_t *out_n_drafted,
                                       bool *out_used_fused) {
    return q4_engine_dflash2_commit_and_draft_tree(eng, n_keep, verify_k, pos_start,
                                                   next_anchor_tok, next_draft_steps,
                                                   taps_dsp_local, false, NULL, false,
                                                   out_sel_tokens, NULL,
                                                   out_sel_probs, NULL,
                                                   out_n_drafted, NULL, out_used_fused);
}

int q4_engine_dflash2_rewind(q4_engine_t *eng, uint32_t target_pos) {
    if (!eng) return -1;
    if (target_pos < eng->dflash2_kv_pos) eng->dflash2_kv_pos = target_pos;
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active && eng->has_df_mapped) {
        uint32_t old_len = eng->href_state.df_ctx_len;
        if (target_pos < old_len) {
            if (eng->href_ctx.df_ring_tags) {
                if (old_len - target_pos >= Q4_DF_RING_SIZE) {
                    memset(eng->href_ctx.df_ring_tags, 0,
                           (size_t)Q4_DF_RING_SIZE * sizeof(uint64_t));
                } else {
                    const uint64_t ep_hi = (uint64_t)eng->href_state.df_epoch << 32;
                    for (uint32_t p = target_pos; p < old_len; p++) {
                        uint32_t slot = p % Q4_DF_RING_SIZE;
                        if (eng->href_ctx.df_ring_tags[slot] == (ep_hi | (uint64_t)p)) {
                            eng->href_ctx.df_ring_tags[slot] = 0ULL;
                        }
                    }
                }
            }
            eng->href_state.df_ctx_len = target_pos;
        }
    }
#endif
    return 0;
}

static int write_bin_file(const char *dir, const char *name, const void *data, size_t bytes) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    bool ok = (bytes == 0) || (fwrite(data, 1, bytes, f) == bytes);
    fclose(f);
    return ok ? 0 : -1;
}

int q4_engine_verify_golden(q4_engine_t *eng,
                            const char *out_dir,
                            const int32_t *tokens,
                            uint32_t n_tok) {
    if (!eng || !out_dir || !tokens || n_tok == 0) return -1;
    (void)mkdir(out_dir, 0755);

    uint32_t vocab = eng->hw.vocab_size;
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    float *logits_rb = (float *)malloc((size_t)vocab * sizeof(float));
    if (!logits || !logits_rb) { free(logits); free(logits_rb); return -1; }

    /* Dump 0-RAM token_embd + PLE hash IDs + PLE emb */
    if (eng->engram) {
        float temb[Q4_HIDDEN_SIZE];
        if (q4_engram_read_token_embd(eng->engram, &tokens[n_tok - 1], 1, temb, NULL) == 0) {
            (void)write_bin_file(out_dir, "token_embd.f32", temb, sizeof(temb));
        }
    }
    uint32_t hids[Q4_PLE_TOTAL_HEADS];
    uint64_t r64[Q4_PLE_TOTAL_HEADS];
    int32_t t0  = tokens[n_tok - 1];
    int32_t tm1 = (n_tok >= 2) ? tokens[n_tok - 2] : -1;
    int32_t tm2 = (n_tok >= 3) ? tokens[n_tok - 3] : -1;
    q4_engram_hash_token(eng->engram, tm2, tm1, t0, r64);
    for (uint32_t h = 0; h < Q4_PLE_TOTAL_HEADS; h++) hids[h] = (uint32_t)r64[h];
    (void)write_bin_file(out_dir, "ple_hash_ids.u32", hids, sizeof(hids));
    if (eng->engram && q4_engram_header(eng->engram)) {
        float ple_emb[Q4_PLE_TOTAL_DIM];
        if (q4_engram_read_rows_sync(eng->engram, r64, Q4_PLE_TOTAL_HEADS, ple_emb, NULL) == 0) {
            (void)write_bin_file(out_dir, "ple_emb.f32", ple_emb, sizeof(ple_emb));
        }
    }

    q4_engine_reset_kv(eng);
    int rc = q4_engine_forward(eng, tokens, n_tok, 0, tokens, n_tok, false, true, logits);
    char logits_sha[65] = {0};
    if (rc == 0) {
        q4_sha256_hex(logits, (size_t)vocab * sizeof(float), logits_sha);
        rc = write_bin_file(out_dir, "logits.bin", logits, (size_t)vocab * sizeof(float));
        (void)write_bin_file(out_dir, "final_logits.f32", logits, (size_t)vocab * sizeof(float));
    }

    int32_t probe_tok = (rc == 0) ? q4_argmax_f32(logits, vocab) : 0;
    if (rc == 0 && eng->hw.has_mtp) {
        if (n_tok > 1) {
            (void)q4_engine_mtp_catchup(eng, tokens + 1, n_tok - 1u, 0u);
        }
        float *mtp = (float *)malloc((size_t)vocab * sizeof(float));
        if (mtp) {
            if (q4_engine_mtp_draft(eng, probe_tok, n_tok, 0, mtp) == 0) {
                (void)write_bin_file(out_dir, "mtp_logits.bin", mtp, (size_t)vocab * sizeof(float));
                (void)write_bin_file(out_dir, "mtp_logits.f32", mtp, (size_t)vocab * sizeof(float));
            }
            free(mtp);
        }
    }
    if (rc == 0 && eng->hw.has_dflash2 && eng->has_df_mapped) {
        if (q4_engine_dflash2_ingest(eng, n_tok, 0u) == 0) {
            int32_t df_toks[Q4_DF_MAX_DRAFT] = {0};
            if (q4_engine_dflash2_draft(eng, probe_tok, n_tok, Q4_DF_MAX_DRAFT, logits_rb, df_toks) == 0) {
                uint32_t u_df[Q4_DF_MAX_DRAFT];
                for (uint32_t i = 0; i < Q4_DF_MAX_DRAFT; i++) u_df[i] = (uint32_t)df_toks[i];
                (void)write_bin_file(out_dir, "dflash2_tokens.u32", u_df, sizeof(u_df));
            }
        }
    }

    double rb_max_diff = 0.0;
    if (rc == 0) {
        int32_t bad_draft[3] = { (probe_tok + 1) % (int32_t)vocab, 42, 99 };
        int32_t *h_probe = (int32_t *)malloc((size_t)(n_tok + 3u) * sizeof(int32_t));
        if (h_probe) {
            memcpy(h_probe, tokens, (size_t)n_tok * sizeof(int32_t));
            h_probe[n_tok] = probe_tok;
        }
        if (q4_engine_supports_nomut_verify(eng)) {
            int32_t *h_bad = (int32_t *)malloc((size_t)(n_tok + 3u) * sizeof(int32_t));
            if (h_bad) {
                memcpy(h_bad, tokens, (size_t)n_tok * sizeof(int32_t));
                memcpy(h_bad + n_tok, bad_draft, 3u * sizeof(int32_t));
            }
            if (q4_engine_forward_verify(eng, bad_draft, 3, n_tok,
                                         h_bad, h_bad ? (size_t)(n_tok + 3u) : 0u, false, NULL) != 0) rc = -1;
            if (rc == 0 && q4_engine_state_commit(eng, 0u, 3u) != 0) rc = -1; /* 0 kept = pure rollback */
            free(h_bad);
        } else {
            q4_engine_state_checkpoint(eng, n_tok);
            if (q4_engine_forward(eng, bad_draft, 3, n_tok, NULL, 0, false, false, NULL) != 0) rc = -1;
            q4_engine_state_rollback(eng, n_tok);
        }
        if (rc == 0 && q4_engine_forward(eng, &probe_tok, 1, n_tok,
                                         h_probe, h_probe ? (size_t)(n_tok + 1u) : 0u,
                                         false, false, logits_rb) != 0) rc = -1;

        if (rc == 0) {
            q4_engine_reset_kv(eng);
            if (q4_engine_forward(eng, tokens, n_tok, 0, tokens, n_tok, false, false, NULL) != 0) rc = -1;
            if (rc == 0 && q4_engine_forward(eng, &probe_tok, 1, n_tok,
                                             h_probe, h_probe ? (size_t)(n_tok + 1u) : 0u,
                                             false, false, logits) != 0) rc = -1;
        }
        free(h_probe);
        if (rc != 0) { free(logits); free(logits_rb); return -1; }

        for (uint32_t i = 0; i < vocab; i++) {
            double d = fabs((double)logits[i] - (double)logits_rb[i]);
            if (d > rb_max_diff) rb_max_diff = d;
        }
        char meta[768];
        snprintf(meta, sizeof(meta),
                 "{\n  \"backend\": \"%s\",\n  \"quant_profile\": \"%s\",\n"
                 "  \"n_tokens\": %u,\n  \"vocab_size\": %u,\n  \"top1_id\": %d,\n"
                 "  \"logits_sha256\": \"%s\",\n"
                 "  \"rollback_max_abs_diff\": %.9g,\n  \"rollback_exact\": %s,\n"
                 "  \"nop_perturb\": %s,\n  \"ref_c_kernels\": %s\n}\n",
                 eng->hw.backend, eng->hw.quant_profile, n_tok, vocab, probe_tok,
                 logits_sha, rb_max_diff, (rb_max_diff == 0.0) ? "true" : "false",
                 eng->cfg.nop_perturb ? "true" : "false",
                 eng->cfg.dsp_ref_c_kernels ? "true" : "false");
        (void)write_bin_file(out_dir, "verify_meta.json", meta, strlen(meta));
    }

    free(logits);
    free(logits_rb);
    return rc;
}

void q4_engine_get_live_timings(q4_engine_t *eng, q4_turn_timings_t *out, bool *out_busy) {
    if (!eng) return;
    pthread_mutex_lock(&eng->stat_mu);
    if (out) {
        *out = eng->live_timings;
        if (!out->quant_profile[0] && eng->hw.quant_profile[0]) {
            snprintf(out->quant_profile, sizeof(out->quant_profile), "%s", eng->hw.quant_profile);
        }
        if (!out->kv_fmt[0]) {
            snprintf(out->kv_fmt, sizeof(out->kv_fmt), "%s", q4_kv_fmt_to_str(eng->hw.kv_format));
        }
        out->dsp_pcycles           = eng->last_dsp_pcycles;
        out->dsp_miss_wait_pcycles = eng->last_dsp_miss_pcycles;
    }
    if (out_busy) *out_busy = eng->live_busy;
    pthread_mutex_unlock(&eng->stat_mu);
}

void q4_engine_update_live_timings(q4_engine_t *eng, const q4_turn_timings_t *t, bool busy) {
    if (!eng) return;
    pthread_mutex_lock(&eng->stat_mu);
    if (t) eng->live_timings = *t;
    eng->live_busy = busy;
    pthread_mutex_unlock(&eng->stat_mu);
}

void q4_engine_request_abort(q4_engine_t *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->abort_flag, true, memory_order_release);
    if (eng->ring) {
        __atomic_store_n(&eng->ring->abort_miss_wait, 1u, __ATOMIC_RELEASE);
        q4_arm64_dsb_osh();
    }
}

void q4_engine_clear_abort(q4_engine_t *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->abort_flag, false, memory_order_release);
    if (eng->ring) {
        __atomic_store_n(&eng->ring->abort_miss_wait, 0u, __ATOMIC_RELEASE);
        q4_arm64_dsb_osh();
    }
}

bool q4_engine_abort_requested(const q4_engine_t *eng) {
    return g_sig_stop || (eng && atomic_load_explicit(&eng->abort_flag, memory_order_acquire));
}

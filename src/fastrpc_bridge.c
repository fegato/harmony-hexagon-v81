/*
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
#endif

/* Safe margin under verified 3.50 GiB simultaneous 32-bit DSP VA limit */
#define Q4_TIER1_VA_BUDGET_MAX  (Q4_SM8850_DSP_VA_LIMIT - (64ULL * 1024ULL * 1024ULL))
#define Q4_TIER1_STAGING_BYTES  (96ULL * 1024ULL * 1024ULL)
#ifndef Q4_LIVE_MAX_BATCH_K
#define Q4_LIVE_MAX_BATCH_K     64u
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

void q4_read_sys_info(q4_sys_info_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->vm_rss_mb     = read_proc_kb("/proc/self/status", "VmRSS:") / 1024.0;
    out->mem_total_mb  = read_proc_kb("/proc/meminfo", "MemTotal:") / 1024.0;
    out->mem_avail_mb  = read_proc_kb("/proc/meminfo", "MemAvailable:") / 1024.0;
    out->page_cache_mb = read_proc_kb("/proc/meminfo", "Cached:") / 1024.0;
    out->thermal_c     = read_thermal_c();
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
    cfg->engram_cache_mb    = 64u;                /* #281: bounded 64 MiB PLE/Engram LRU cache (0=0-RAM) */
    cfg->prefill_cold_admit  = true;              /* #281: admit unseen K>=32 prefill experts at LRU tail */
    cfg->layer_major_prefill = false;             /* v3.7/arm13: enable via --layer-major 1 (requires arm13+) */
    cfg->layer_slice       = 0u;                 /* 0 = auto (8 layers/cmd for K>=8 on DSP, #134) */
    cfg->prefill_chunk     = 0u;                 /* 0 = auto (32) */
    cfg->fastrpc_qos_mode  = Q4_FASTRPC_QOS_POLL;/* Live SM8850 -40% RTT (93.7->56.0 us, #129!) */
    cfg->fastrpc_qos_us    = Q4_FASTRPC_QOS_DEF_US; /* 1000 us (hard cap <= 5000, NG-HW-16!) */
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
    /* #200/#204 (tqllm borrow_spare_bytes): 1536 MiB base + 384 MiB explicit borrow spare
     * (1920 MiB), rising to a hard 2.0 GiB MemAvailable guard when mem_avail >= 12 GiB.
     * Unlocks ~9.3-10.5 GiB post-trim on 16 GB phones while keeping ~7.16 GiB at 9.03 GiB. */
    uint64_t headroom = (1536ULL * MiB) + Q4_BORROW_SPARE_BYTES;
    if (mem_avail_b >= 12ULL * 1024ULL * MiB) {
        uint64_t guard_2g = 2048ULL * MiB;
        if (headroom < guard_2g) headroom = guard_2g;
    }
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

/* Streaming file loader w/ POSIX_FADV_DONTNEED + DMA_BUF_IOCTL_SYNC (zero page-cache bloat) */
static int load_file_slice_clean(const char *path, uint64_t file_off,
                                 uint8_t *dst, size_t nbytes, int32_t dmabuf_fd) {
    if (nbytes == 0) return 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    const size_t CH = 4u * 1024u * 1024u;
    size_t done = 0;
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

static inline void q4_arm64_dsb_osh(void) {
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
    __asm__ volatile("dsb osh" ::: "memory");
#endif
}

/* ============================================================================
 * Persistent SPSC IPC Ring Submit + Concurrent Miss-Mailbox Pump
 * Used by BOTH live Hexagon v81 DSP AND in-process unit-test loopback!
 * ============================================================================ */
int q4_ipc_ring_submit_and_pump_ex(q4_ipc_ring_t *ring,
                                   q4_expert_cache_t *ec,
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

    /* Wait for matching completion while immediately servicing DSP miss_mb! */
    uint32_t spins = 0;
    for (;;) {
        if (ec) {
            uint64_t rseq = __atomic_load_n(&ring->miss_mb.dsp_req_seq, __ATOMIC_ACQUIRE);
            uint64_t aseq = __atomic_load_n(&ring->miss_mb.host_ack_seq, __ATOMIC_RELAXED);
            if (rseq != aseq) {
                (void)q4_ecache_serve_mailbox(ec, &ring->miss_mb);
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
                if (out_cpl) *out_cpl = c;
                return c.status;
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

int q4_ipc_ring_submit_and_pump(q4_ipc_ring_t *ring,
                                q4_expert_cache_t *ec,
                                const q4_cmd_t *cmd,
                                q4_cpl_t *out_cpl,
                                _Atomic bool *abort_flag,
                                uint64_t timeout_ms) {
    return q4_ipc_ring_submit_and_pump_ex(ring, ec, cmd, out_cpl, abort_flag, NULL, NULL, timeout_ms);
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

static void compute_io_layout(uint32_t vocab, q4_io_layout_t *lo) {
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

struct q4_engine {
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
    int                 exp_slot_slab_idx;
    uint32_t            res_ctx_len;
    uint32_t            r_trunk_last_idx;
    uint64_t            t1_used_bytes;
    uint64_t            t1_cap_bytes;
    uint64_t            tot_alloc_bytes;
    bool                has_df_mapped;
    bool                has_mtp_mapped;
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
    uint32_t            taps_valid_pos;
    uint64_t            last_dsp_pcycles;
    uint64_t            last_dsp_miss_pcycles;
    q4_prof_t           cum_prof;        /* #136: summed stage breakdown printed under -v */
    uint64_t            cum_prof_steps;
    uint64_t            ple_wait_ns;     /* #150/#154: cumulative wall ns blocked in q4_engram_wait */
    uint64_t            ple_wait_calls;

    pthread_mutex_t     stat_mu;
    q4_turn_timings_t   live_timings;
    bool                live_busy;
    _Atomic bool        abort_flag;
    /* Tandem idle DCVS_v3 power-mode state (#72/#83): 1=MAX turbo, 0=idle (~0.22W) */
    _Atomic uint32_t    power_mode;
    _Atomic uint64_t    power_transitions;
    _Atomic uint64_t    last_activity_ns;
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
    fclose(f);
    eng->has_rm = true;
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
static bool compute_mtp_dense_span(const q4_engine_t *eng, uint64_t *out_off, uint64_t *out_bytes) {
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
static size_t layout_state_slab(q4_state_desc_t *st, uint64_t base_va, bool with_df) {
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
        if (st) st->df_kv_ring_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + df_kv_b, 128u);
        if (st) st->df_taps_vaddr = base_va + off;
        off = (size_t)q4_align_up_u64(off + df_taps_b, 128u);
    }
    return (size_t)q4_align_up_u64(off, 4096u);
}

/* Compute exact flat resident KV slab matching dsp/qsa_attn.c (indexer grows lazily on demand). */
static size_t layout_kv_slab(q4_state_desc_t *st, uint64_t base_va,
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
        st->qsa_k_idx_vaddr = 0ULL; /* lazy-growing up to 1M/4+1 inside q4_engine.c! */
        st->mtp_k_idx_vaddr = 0ULL;
        st->max_ctx_len     = res_ctx;
        st->kv_format       = kv_fmt;
        st->gdn_state_dtype = 0u;   /* exact FP32 DeltaNet state */
    }
    return (size_t)q4_align_up_u64(off, 4096u);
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
    size_t sz = (size_t)q4_align_up_u64((uint64_t)(bytes ? bytes : 4096u), 4096ULL);
    if (posix_memalign(&p, 4096u, sz) != 0) return NULL;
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
        eng->href_dense = href_alloc_zero((size_t)eng->rm_hdr.dense_data_bytes);
        if (!eng->href_dense ||
            load_file_slice_clean(eng->cfg.model_path, eng->rm_hdr.dense_data_off,
                                  eng->href_dense, (size_t)eng->rm_hdr.dense_data_bytes, -1) != 0) {
            return -1;
        }
        q4_mem_region_t *mr = &eng->href_regions[ri];
        mr->region_id = ri++; mr->kind = Q4_RGN_DENSE_TRUNK;
        mr->flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY;
        mr->host_vaddr = mr->dsp_vaddr = (uint64_t)(uintptr_t)eng->href_dense;
        mr->size_bytes = eng->rm_hdr.dense_data_bytes;
        mr->file_base_off = eng->rm_hdr.dense_data_off;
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
        eng->href_mtp_dense = href_alloc_zero((size_t)mtp_b);
        if (eng->href_mtp_dense &&
            load_file_slice_clean(eng->cfg.model_path, mtp_off, eng->href_mtp_dense, (size_t)mtp_b, -1) == 0) {
            q4_mem_region_t *mr = &eng->href_regions[ri];
            mr->region_id = ri++; mr->kind = Q4_RGN_MTP_DENSE;
            mr->flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_READONLY;
            mr->host_vaddr = mr->dsp_vaddr = (uint64_t)(uintptr_t)eng->href_mtp_dense;
            mr->size_bytes = mtp_b;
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

    int rc = q4_engine_init(&eng->href_ctx, NULL, eng->href_regions, &eng->href_state,
                            NULL, Q4_LIVE_MAX_BATCH_K);
    if (rc != Q4_OK) return -1;
    eng->href_ctx.host_exp_fn   = href_load_expert_cb;
    eng->href_ctx.host_exp_user = eng;
    eng->href_ctx.host_row_fn   = href_load_row_cb;
    eng->href_ctx.host_row_user = eng;
    (void)q4_engine_reset_state(&eng->href_ctx);

    eng->href_active     = true;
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

    int rc = q4_ipc_ring_submit_and_pump_ex(
        eng->ring, eng->ecache, cmd, out_cpl, &eng->abort_flag,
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
    if (*io_t1_used + size_b > t1_cap) return -1;
    void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, rpc_flags, size_b);
    if (!p) return -1;
    int fd = rpcmem_to_fd(p);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, size_b, FASTRPC_MAP_FD) != 0) {
        rpcmem_free(p);
        return -1;
    }
    int32_t mrc = -1;
    uint64 dva = 0, dpa = 0;
    if (q4_dsp_map_fd_va(eng->dsp_h, fd, &mrc, &dva, &dpa) != 0 || mrc != 0 || dva == 0ULL) {
        if (eng->cfg.verbose) {
            fprintf(stderr, "[q4-npu] map_fd_va(kind=%u, sz=%.1f MiB) failed mrc=%d\n",
                    kind, (double)size_b / 1048576.0, mrc);
        }
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, size_b);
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
    int si = alloc_t1_slab(eng, kind, (size_t)seg_bytes, seg_off,
                           RPCMEM_DEFAULT_FLAGS, Q4_RGN_FLAG_READONLY,
                           io_t1_used, t1_cap, io_tot);
    if (si >= 0) {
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
            if (q4_align_up_u64(cand - b0, 4096ULL) > Q4_MAX_SINGLE_SLAB_B) break;
            be = cand;
            cur++;
        }
        uint64_t csz = q4_align_up_u64(be - b0, 4096ULL);
        int sub = alloc_t1_slab(eng, kind, (size_t)csz, b0,
                                RPCMEM_DEFAULT_FLAGS, Q4_RGN_FLAG_READONLY,
                                io_t1_used, t1_cap, io_tot);
        if (sub < 0) { free(sp); return -1; }
        if (load_file_slice_clean(path, b0, eng->slabs[sub].host_ptr,
                                  (size_t)(be - b0), eng->slabs[sub].dmabuf_fd) != 0) {
            free(sp); return -1;
        }
    }
    free(sp);
    return 0;
}

static int init_hexagon_v81_session(q4_engine_t *eng, uint64_t total_budget_b) {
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

    const char *uri = q4_dsp_URI "&_dom=cdsp";
    rc = q4_dsp_open(uri, &eng->dsp_h);
    if (rc != 0) {
        if (eng->cfg.verbose) fprintf(stderr, "[q4-npu] q4_dsp_open rc=0x%x\n", rc);
        return -1;
    }
    eng->dsp_open = true;

    uint32_t abi=0, hwt=0, hvx=0, hmx=0, vtcm=0, clk=0;
    int32_t pwr_rc=-1, hmx_rc=-1;
    if (q4_dsp_get_caps(eng->dsp_h, &abi, &hwt, &hvx, &hmx, &vtcm, &clk, &pwr_rc, &hmx_rc) == 0) {
        eng->hw.arch_ver       = 0x8081u;
        eng->hw.hw_threads     = hwt;
        eng->hw.hvx_128b_units = hvx;
        eng->hw.hmx_units      = hmx;
        eng->hw.vtcm_bytes     = vtcm;
        eng->hw.clk_mhz        = clk;
        eng->hw.hmx_enabled    = (hmx_rc == 0);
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
        memset(eng->slabs[ss].host_ptr, 0, st_b);
        layout_state_slab(&eng->ring->state, eng->slabs[ss].dsp_va, eng->has_df_mapped);
        dmabuf_sync_dir(eng->slabs[ss].dmabuf_fd, true);
        eng->hw.state_bytes = st_b;

        /* 2g. Resident flat KV slab (shrinks by halves only if VA tight; indexer grows lazily!) */
        uint32_t res_ctx = (eng->cfg.max_context < eng->cfg.kv_resident_toks)
                         ? eng->cfg.max_context : eng->cfg.kv_resident_toks;
        if (res_ctx < 64u) res_ctx = 64u;
        res_ctx = (res_ctx + 63u) & ~63u;
        int skv = -1; size_t kv_b = 0;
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
        dmabuf_sync_dir(eng->slabs[skv].dmabuf_fd, true);
        eng->res_ctx_len = res_ctx;
        eng->hw.kv_bytes = kv_b;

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
    }

    /* 3. Fill remaining Tier-1 3.50 GiB DSP VA with hot expert cache slabs (leave 4 MiB for slot table) */
    const uint64_t sizes[3] = { 256ULL << 20, 128ULL << 20, 64ULL << 20 };
    const uint64_t reserve_tail = 4ULL << 20;
    for (int sz_i = 0; sz_i < 3; sz_i++) {
        uint64_t csz = sizes[sz_i];
        while (t1_used + csz + reserve_tail <= t1_cap &&
               eng->n_slabs < Q4_MAX_MEM_REGIONS - 2u &&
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
        for (int sz_i = 0; sz_i < 4; sz_i++) {
            uint64_t csz = ext_sizes[sz_i];
            while (tot_alloc + csz <= total_budget_b && eng->n_t2_chunks < Q4_MAX_MEM_REGIONS) {
                void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, q4_t2_rpc_flags, (size_t)csz);
                if (!p) break;
                int fd = rpcmem_to_fd(p);
                int mflags = FASTRPC_MAP_FD_EXTENDED;
                if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, (size_t)csz, mflags) != 0) {
                    mflags = FASTRPC_MAP_FD_DELAYED_EXTENDED;
                    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, (size_t)csz, mflags) != 0) {
                        rpcmem_free(p);
                        break;
                    }
                }
                int32_t dmrc = -1;
                uint64 dva = 0ULL, dpa = 0ULL;
                if (q4_dsp_map_fd_va(eng->dsp_h, fd, &dmrc, &dva, &dpa) != 0 ||
                    dmrc != 0 || !q4_va_is_ext40(dva)) {
                    if (eng->cfg.verbose) {
                        fprintf(stderr, "[q4-npu] dma40 map_fd_va(sz=%.0f MiB, flag=%d) mrc=%d dva=0x%llx\n",
                                (double)csz / 1048576.0, mflags, dmrc, (unsigned long long)dva);
                    }
                    (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, (size_t)csz);
                    rpcmem_free(p);
                    if (t2_dma40_cnt == 0u) goto dma40_fallback;
                    break;
                }
                uint32_t idx = eng->n_t2_chunks++;
                uint32_t rgn_id = 100u + idx;
                if (eng->ring && eng->n_slabs < Q4_MAX_MEM_REGIONS - 1u) {
                    /* Leave 1 slab slot for EXP_SLOT_TABLE in finalize_hexagon_v81_ring */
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
                    if (posix_memalign(&p, 4096u, (size_t)csz) != 0 || !p) break;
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
        for (uint32_t i = 0; i < eng->n_t2_chunks; i++) {
            if (eng->t2_chunk_is_rpcmem[i]) db_t2 += eng->t2_chunks[i].size_bytes;
        }
        eng->hw.dma_buf_t1_bytes    = db_t1;
        eng->hw.dma_buf_t2_bytes    = db_t2;
        eng->hw.dma_buf_total_bytes = db_t1 + db_t2;
    }
    eng->hw.dsp_va_limit_mb    = (uint32_t)(Q4_SM8850_DSP_VA_LIMIT >> 20);

    snprintf(eng->hw.backend, sizeof(eng->hw.backend), "hexagon-v81");
    eng->use_dsp = true;
    return 0;
}

static int finalize_hexagon_v81_ring(q4_engine_t *eng) {
    if (!eng || !eng->use_dsp || !eng->ring || !eng->ring_va_mapped) return -1;

    /* 5. Allocate UN-CACHED coherent Q4_RGN_EXP_SLOT_TABLE after ecache is built! */
    if (eng->ecache && eng->has_rm) {
        uint32_t n_exp_tot = (uint32_t)eng->rm_hdr.expert_count;
        uint32_t max_slots = q4_ecache_total_slots(eng->ecache);
        size_t off_lkp = (size_t)q4_align_up_u64(sizeof(q4_exp_cache_hdr_t), 128u);
        size_t off_slt = (size_t)q4_align_up_u64(off_lkp + (size_t)n_exp_tot * sizeof(uint32_t), 128u);
        size_t tbl_b   = (size_t)q4_align_up_u64(off_slt + (size_t)max_slots * sizeof(q4_exp_slot_t), 4096u);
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
                                 eng->ring->requested_threads, 0u, &act_w);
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

    if (eng->has_rm) {
        memset(&cmd, 0, sizeof(cmd)); memset(&cpl, 0, sizeof(cpl));
        cmd.opcode  = Q4_OP_INIT;
        /* Size CDSP scratch to 32 by default (0 extra PD heap); expand to 64 on --prefill-chunk > 32 (#204) */
        cmd.batch_k = (eng->cfg.prefill_chunk > Q4_DEFAULT_PREFILL_CHUNK)
                    ? Q4_LIVE_MAX_BATCH_K : Q4_DEFAULT_PREFILL_CHUNK;
        int irc = eng_ring_submit(eng, &cmd, &cpl, 15000u);
        if (irc != Q4_OK) {
            if (eng->cfg.verbose) log_ring_diag(eng, "Q4_OP_INIT", irc, cpl.status);
            return -1;
        }
        eng->dsp_ring_active = true;
    }
    return 0;
}
#else
static int eng_ring_submit(q4_engine_t *eng, const q4_cmd_t *cmd,
                           q4_cpl_t *out_cpl, uint64_t timeout_ms) {
    if (!eng || !eng->ring || !cmd) return Q4_ERR_INVALID_ARG;
    return q4_ipc_ring_submit_and_pump(eng->ring, eng->ecache, cmd, out_cpl,
                                       &eng->abort_flag, timeout_ms);
}
#endif

q4_engine_t *q4_engine_open(const q4_engine_config_t *cfg) {
    q4_engine_config_t local;
    if (cfg) local = *cfg;
    else q4_engine_config_default(&local);

    if (local.shortlist_k == 0u)                 local.shortlist_k = Q4_SHORTLIST_K_DEFAULT;
    else if (local.shortlist_k < Q4_SHORTLIST_K_MIN) local.shortlist_k = Q4_SHORTLIST_K_MIN;
    else if (local.shortlist_k > Q4_SHORTLIST_K_MAX) local.shortlist_k = Q4_SHORTLIST_K_MAX;

    q4_engine_t *eng = (q4_engine_t *)calloc(1, sizeof(*eng));
    if (!eng) return NULL;
    eng->cfg = local;
    eng->ring_fd = -1;
    pthread_mutex_init(&eng->stat_mu, NULL);
    atomic_init(&eng->abort_flag, false);
    atomic_init(&eng->power_mode, 1u);
    atomic_init(&eng->power_transitions, 0ULL);
    atomic_init(&eng->last_activity_ns, q4_now_ns());

    q4_sys_info_t sys;
    q4_read_sys_info(&sys);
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
            fprintf(stderr, "[q4-npu] WARN: failed to open Q4EN Engram '%s'\n", local.engram_path);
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
            uint32_t qt = Q4_QT_BF16;
            uint32_t rb = eng->rm_hdr.hidden_size * 2u;
            for (uint64_t i = 0; i < eng->rm_hdr.tensor_count; i++) {
                if (eng->rm_tensors[i].tensor_id == Q4_TID_TOKEN_EMBD) {
                    qt = eng->rm_tensors[i].qtype;
                    uint64_t raw = q4_qtype_raw_bytes((uint16_t)qt, eng->rm_hdr.hidden_size);
                    if (raw > 0) rb = (uint32_t)raw;
                    break;
                }
            }
            (void)q4_engram_attach_token_embd(eng->engram, local.model_path,
                                              eng->rm_hdr.embd_data_off,
                                              eng->rm_hdr.vocab_size,
                                              eng->rm_hdr.hidden_size, qt, rb, rb);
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
    /* Intelligence-first auto KV (#42/#57): use K8V4_G64 when calibrated 20 KiB kv_v_center
     * is present, else INT8_SYM (cos=0.9999967 vs 0.9940281 uncentered K8V4)! */
    if (!local.kv_format_explicit && eng->has_rm) {
        local.kv_format = eng->hw.has_kv_v_center ? Q4_KV_FMT_K8V4_G64 : Q4_KV_FMT_INT8_SYM;
    }
    /* #245/#294: auto-select --tier2-mode dma40 on TRELLIS32 FNT-i8 / FITQ32 packs unless explicit */
    if (!local.tier2_mode_explicit && eng->has_rm) {
        bool has_trellis32 = (eng->rm_hdr.default_layout_mode == Q4_LAYOUT_HVX_TRELLIS32 ||
                              eng->rm_hdr.default_layout_mode == Q4_LAYOUT_HVX_FITQ32);
        bool has_fitq32 = (eng->rm_hdr.default_layout_mode == Q4_LAYOUT_HVX_FITQ32);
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
    eng->exp_slot_slab_idx = -1;
#if defined(Q4_USE_DSP_HOST_REF)
    eng->href_rm_fd = -1;
    eng->href_df_fd = -1;
#endif

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (!local.cpu_ref_mode) {
        if (init_hexagon_v81_session(eng, budget_b) != 0 && local.verbose) {
            fprintf(stderr, "[q4-npu] WARN: falling back to cpu-ref backend\n");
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
                (void)q4_ecache_attach_tier2(eng->ecache, eng->t2_chunks, eng->n_t2_chunks);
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
                }
            }
            if (eng->ecache && local.expert_profile_in && local.expert_profile_in[0]) {
                int loaded = q4_ecache_load_profile(eng->ecache, local.expert_profile_in, true, 0.70);
                if (local.verbose) {
                    fprintf(stderr, "[q4-npu] preloaded %d warm experts (T1+T2) from '%s'\n",
                            loaded, local.expert_profile_in);
                }
            }
        }
    }

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
    if (eng->use_dsp && finalize_hexagon_v81_ring(eng) != 0) {
        if (local.verbose) fprintf(stderr, "[q4-npu] WARN: DSP ring init failed; falling back to cpu-ref\n");
        eng->dsp_ring_active = false;
        snprintf(eng->hw.backend, sizeof(eng->hw.backend), "cpu-ref");
    }
#endif

    if (local.prefix_cache_dir && local.prefix_cache_dir[0]) {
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
        uint8_t fp_sha[32];
        q4_sha256(fp_in, sizeof(fp_in), fp_sha);
        eng->prefix_cache = q4_prefix_cache_open(local.prefix_cache_dir, fp_sha, 32u);
        if (!eng->prefix_cache && local.verbose) {
            fprintf(stderr, "[q4-npu] WARN: failed to open prefix cache dir '%s'\n",
                    local.prefix_cache_dir);
        }
    }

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
    fprintf(f, "  features      : mtp=%s dflash2=%s shortlist_1bit=%s shortlist_k=%u rnorm=%s kv_v_center=%s tier2=%s dmabuf_sync=%s\n",
            hw->has_mtp ? "yes" : "no",
            hw->has_dflash2 ? "yes" : "no",
            hw->has_1bit_lm_head ? "yes" : "no",
            eng->cfg.shortlist_k,
            hw->has_lm_head_rnorm ? "yes" : "no",
            hw->has_kv_v_center ? "yes" : "no",
            q4_tier2_mode_to_str(eng->cfg.tier2_mode),
            eng->cfg.no_dmabuf_sync ? "off" : "on");
    if (eng->cfg.engram_cache_mb || eng->cfg.prefetch_experts || eng->cfg.idle_power_ms || eng->prefix_cache) {
        fprintf(f, "  stage3b       : engram_cache_mb=%u prefetch_experts=%u idle_power_ms=%u prefix_cache=%s\n",
                eng->cfg.engram_cache_mb, eng->cfg.prefetch_experts, eng->cfg.idle_power_ms,
                eng->prefix_cache ? "on" : "off");
    }
    if (eng->has_rm) {
        print_scale_audit(f, "rm_scale_audit", &hw->rm_scale_audit);
        if (eng->rm_experts && eng->rm_hdr.expert_count > 0) {
            uint32_t g_cnt[64] = {0}, d_cnt[64] = {0};
            uint32_t min_b = UINT32_MAX, max_b = 0, tile32 = 0, trellis32 = 0, fitq32 = 0, fwht = 0;
            uint64_t sum_b = 0;
            for (uint64_t i = 0; i < eng->rm_hdr.expert_count; i++) {
                const q4_expert_desc_t *ed = &eng->rm_experts[i];
                if (ed->gate_qtype < 64) g_cnt[ed->gate_qtype]++;
                if (ed->down_qtype < 64) d_cnt[ed->down_qtype]++;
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
            for (uint16_t q = 0; q < 64; q++) if (g_cnt[q]) fprintf(f, " %s=%u", q4_qtype_name(q), g_cnt[q]);
            fprintf(f, "\n  down_qtypes   :");
            for (uint16_t q = 0; q < 64; q++) if (d_cnt[q]) fprintf(f, " %s=%u", q4_qtype_name(q), d_cnt[q]);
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

void q4_engine_set_layer_slice(q4_engine_t *eng, uint32_t layer_slice) {
    if (!eng) return;
    eng->cfg.layer_slice = layer_slice;
}

uint32_t q4_engine_prefill_chunk(const q4_engine_t *eng) {
    if (!eng || eng->cfg.prefill_chunk == 0u) return Q4_DEFAULT_PREFILL_CHUNK;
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
    c->scalar_fallbacks        += p->scalar_fallbacks;
    c->tile32_scalar_fallbacks += p->tile32_scalar_fallbacks;
    eng->cum_prof_steps++;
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

void q4_engine_close(q4_engine_t *eng) {
    if (!eng) return;
    if (eng->cfg.verbose) {
        /* #151/#154: log true unified memory (VmRSS + off-RSS DMA-BUF T1+T2 + MemAvailable)
         * BEFORE freeing slabs/rpcmem so live footprint is captured accurately! */
        q4_sys_info_t csys;
        q4_read_sys_info(&csys);
        double db_tot = (double)eng->hw.dma_buf_total_bytes / 1048576.0;
        double db_t1  = (double)eng->hw.dma_buf_t1_bytes / 1048576.0;
        double db_t2  = (double)eng->hw.dma_buf_t2_bytes / 1048576.0;
        fprintf(stderr,
                "[q4-npu] mem_close: VmRSS=%.1f MB dma_buf=%.1f MB (T1=%.1f T2=%.1f) "
                "unified=%.1f MB MemAvail=%.1f MB\n",
                csys.vm_rss_mb, db_tot, db_t1, db_t2,
                csys.vm_rss_mb + db_tot, csys.mem_avail_mb);
        if (eng->ple_wait_calls > 0 || eng->cfg.diag_noplewait) {
            fprintf(stderr,
                    "[q4-npu] ple_wait: calls=%llu wait=%.2f ms (diag_noplewait=%s)\n",
                    (unsigned long long)eng->ple_wait_calls,
                    (double)eng->ple_wait_ns * 1e-6,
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
    }
    if (eng->ecache && eng->cfg.expert_profile_out && eng->cfg.expert_profile_out[0]) {
        (void)q4_ecache_save_profile(eng->ecache, eng->cfg.expert_profile_out);
    }

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR) && defined(Q4_HAVE_DSP_STUB)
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
    if (eng->dsp_open) (void)q4_dsp_shutdown_session(eng->dsp_h);
    for (uint32_t i = 0; i < eng->n_slabs; i++) {
        if (eng->slabs[i].dsp_va_mapped && eng->dsp_open) {
            int32_t urc = 0;
            (void)q4_dsp_unmap_fd_va(eng->dsp_h, eng->slabs[i].dmabuf_fd, &urc);
            eng->slabs[i].dsp_va_mapped = false;
        }
        if (eng->slabs[i].dsp_mapped && eng->slabs[i].host_ptr) {
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, eng->slabs[i].dmabuf_fd,
                                 eng->slabs[i].host_ptr, eng->slabs[i].size_bytes);
            eng->slabs[i].dsp_mapped = false;
        }
    }
    for (uint32_t i = 0; i < eng->n_t2_chunks; i++) {
        if (eng->t2_chunk_va_mapped[i] && eng->dsp_open && eng->t2_chunks[i].dmabuf_fd >= 0) {
            int32_t urc = 0;
            (void)q4_dsp_unmap_fd_va(eng->dsp_h, eng->t2_chunks[i].dmabuf_fd, &urc);
            eng->t2_chunk_va_mapped[i] = false;
        }
        if (eng->t2_chunk_dsp_mapped[i] && eng->t2_chunks[i].host_ptr && eng->t2_chunks[i].dmabuf_fd >= 0) {
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, eng->t2_chunks[i].dmabuf_fd,
                                 eng->t2_chunks[i].host_ptr, eng->t2_chunks[i].size_bytes);
            eng->t2_chunk_dsp_mapped[i] = false;
        }
    }
    if (eng->ring && eng->ring_va_mapped && eng->dsp_open) {
        int32_t urc = 0;
        (void)q4_dsp_unmap_fd_va(eng->dsp_h, eng->ring_fd, &urc);
        eng->ring_va_mapped = false;
    }
    if (eng->ring && eng->ring_dsp_mapped) {
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, eng->ring_fd, eng->ring, 65536u);
        eng->ring_dsp_mapped = false;
    }
    if (eng->dsp_open) { (void)q4_dsp_close(eng->dsp_h); eng->dsp_open = false; }
#endif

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
#endif

    q4_prefix_cache_close(eng->prefix_cache);
    q4_kv_destroy(eng->kv_spill);
    if (eng->ecache) {
        if (eng->cfg.verbose) {
            q4_expert_cache_stats_t ecs;
            q4_ecache_get_stats(eng->ecache, &ecs);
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
            if (ecs.t2_gpu_active || ecs.t2_gpu_calls > 0 || ecs.t2_gpu_fallbacks > 0) {
                double gbw = (ecs.t2_gpu_ns > 0)
                    ? ((double)ecs.t2_gpu_bytes / (double)ecs.t2_gpu_ns)
                    : 0.0;
                fprintf(stderr,
                        "[q4-npu] tier2_gpu: calls=%llu experts=%llu bytes=%.1f MiB time=%.2f ms "
                        "(%.1f GB/s) zero_copy=%s fallback=%llu rec_replays=%llu\n",
                        (unsigned long long)ecs.t2_gpu_calls,
                        (unsigned long long)ecs.t2_gpu_experts,
                        (double)ecs.t2_gpu_bytes / 1048576.0,
                        (double)ecs.t2_gpu_ns * 1e-6, gbw,
                        ecs.t2_gpu_zero_copy ? "yes" : "no",
                        (unsigned long long)ecs.t2_gpu_fallbacks,
                        (unsigned long long)ecs.t2_gpu_rec_replays);
            }
        }
        q4_ecache_drain_prefetch(eng->ecache);
    }
    if (eng->cfg.verbose && eng->cum_prof_steps > 0 && eng->cum_prof.total_pcycles > 0) {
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
    q4_ecache_destroy(eng->ecache);
    q4_engram_close(eng->engram);
    q4_tok_free(eng->tok);

#if !defined(Q4_CPU_REF) && defined(__ANDROID__) && defined(Q4_HAVE_FASTRPC_HDR)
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
#else
    free(eng->ring);
    for (uint32_t i = 0; i < eng->n_slabs; i++) free(eng->slabs[i].host_ptr);
    for (uint32_t i = 0; i < eng->n_t2_chunks; i++) free(eng->t2_chunks[i].host_ptr);
#endif

    free(eng->rm_tensors);
    free(eng->rm_experts);
    free(eng->df_tensors);
    pthread_mutex_destroy(&eng->stat_mu);
    free(eng);
}

const q4_hw_info_t *q4_engine_hw_info(const q4_engine_t *eng) { return eng ? &eng->hw : NULL; }
q4_tokenizer_t     *q4_engine_tokenizer(q4_engine_t *eng)     { return eng ? eng->tok : NULL; }
q4_expert_cache_t  *q4_engine_ecache(q4_engine_t *eng)        { return eng ? eng->ecache : NULL; }
q4_engram_ctx_t    *q4_engine_engram(q4_engine_t *eng)        { return eng ? eng->engram : NULL; }
q4_prefix_cache_t  *q4_engine_prefix_cache(q4_engine_t *eng)  { return eng ? eng->prefix_cache : NULL; }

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

typedef struct q4_cpu_ref_pc_aux {
    uint64_t cur_state_hash;
    uint64_t ckpt_state_hash;
    uint32_t kv_pos;
    uint32_t dflash2_kv_pos;
    int32_t  last_token;
    uint32_t r_trunk_last_idx;
} q4_cpu_ref_pc_aux_t;

int q4_engine_export_state(q4_engine_t *eng,
                           const int32_t *hist_tokens,
                           uint32_t hist_len,
                           q4_prefix_state_t *out_state) {
    if (!eng || !out_state) return -1;
    memset(out_state, 0, sizeof(*out_state));
    out_state->ngram_window[0] = (hist_tokens && hist_len >= 3u) ? hist_tokens[hist_len - 3u] : -1;
    out_state->ngram_window[1] = (hist_tokens && hist_len >= 2u) ? hist_tokens[hist_len - 2u] : -1;
    out_state->ngram_window[2] = (hist_tokens && hist_len >= 1u) ? hist_tokens[hist_len - 1u] : -1;
    out_state->kv_format       = eng->cfg.kv_format;
    out_state->gdn_state_dtype = 0u;
    out_state->seq_len         = eng->kv_pos;
    out_state->df_ctx_len      = eng->dflash2_kv_pos;

    if (eng->dsp_ring_active) {
        /* Live Hexagon v81 keeps flat KV slab in non-snooped L2 write-back cache;
         * refuse silent partial export until DSP exposes a KV_CACHE clean opcode. */
        return -1;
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
        out_state->df_ctx_len      = st->df_ctx_len;
        out_state->df_epoch        = st->df_epoch;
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

        size_t df_kv_b = eng->has_df_mapped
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
            eng->dflash2_kv_pos, eng->last_token, eng->r_trunk_last_idx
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
        eng->dflash2_kv_pos, eng->last_token, eng->r_trunk_last_idx
    };
    out_state->aux_data = (uint8_t *)malloc(sizeof(meta));
    if (!out_state->aux_data) return -1;
    memcpy(out_state->aux_data, &meta, sizeof(meta));
    out_state->aux_bytes = sizeof(meta);
    return 0;
}

int q4_engine_import_state(q4_engine_t *eng, const q4_prefix_state_t *state) {
    if (!eng || !state || eng->dsp_ring_active) return -1;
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
            eng->dflash2_kv_pos   = state->df_ctx_len;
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
            eng->dflash2_kv_pos = state->df_ctx_len;
        }
        return 0;
    }
#endif

    if (!state->aux_data || state->aux_bytes < sizeof(q4_cpu_ref_pc_aux_t)) return -1;
    q4_cpu_ref_pc_aux_t meta;
    memcpy(&meta, state->aux_data, sizeof(meta));
    eng->cur_state_hash   = meta.cur_state_hash;
    eng->ckpt_state_hash  = meta.ckpt_state_hash;
    eng->kv_pos           = meta.kv_pos;
    eng->dflash2_kv_pos   = meta.dflash2_kv_pos;
    eng->last_token       = meta.last_token;
    eng->r_trunk_last_idx = meta.r_trunk_last_idx;
    return 0;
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
    out->verbose             = eng->cfg.verbose;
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
    eng->kv_pos = eng->dflash2_kv_pos = eng->ckpt_pos = eng->r_trunk_last_idx = 0;
    eng->cur_state_hash  = 0x517cc1b727220a95ULL;
    eng->ckpt_state_hash = eng->cur_state_hash;
    eng->last_token      = 0;
    return 0;
}

uint32_t q4_engine_kv_pos(const q4_engine_t *eng) { return eng ? eng->kv_pos : 0; }

bool q4_engine_supports_nomut_verify(const q4_engine_t *eng) {
    if (!eng) return false;
    if (eng->dsp_ring_active) return true;
#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) return true;
#endif
    return false;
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
    if (rc == 0) {
        eng->r_trunk_last_idx = (n_keep > 0) ? (n_keep - 1u) : 0u;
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
                               float *out_logits) {
    if (!eng || !tokens || n_tok == 0) return -1;
    if (atomic_load_explicit(&eng->power_mode, memory_order_acquire) == 0u) {
        (void)q4_engine_set_power_mode(eng, 1u);
    } else if (eng->cfg.idle_power_ms > 0u) {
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
                                         false, capture_taps && last, false,
                                         last ? out_logits : NULL);
            if (sr != 0) return sr;
            off += tk;
        }
        return 0;
    }

    float *eng_buf = NULL;
    int eng_job = -1;
    if (!eng->cfg.diag_noplewait &&
        eng->engram && q4_engram_header(eng->engram) && hist_tokens && hist_len >= n_tok) {
        size_t start_idx = hist_len - n_tok;
        eng_buf = (float *)malloc((size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
        if (eng_buf) {
            eng_job = q4_engram_prefetch_async(eng->engram, hist_tokens, hist_len,
                                               start_idx, n_tok, eng_buf, NULL);
        }
    }

    if (eng->dsp_ring_active && eng->ring && eng->io_scratch_host) {
        uint32_t out_rows = out_logits ? (all_logits ? n_tok : 1u) : 0u;
        if (out_rows > Q4_MAX_VERIFY_K) {
            if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
            free(eng_buf);
            return -1;
        }

        uint32_t *t_dst = (uint32_t *)(eng->io_scratch_host + eng->io_lo.tokens_off);
        for (uint32_t i = 0; i < n_tok; i++) t_dst[i] = (uint32_t)tokens[i];

        /* 0-RAM token_embd.weight row reads directly into shared IO_SCRATCH (overlaps Engram!) */
        bool has_emb = false;
        bool use_emb_override = false;
        bool use_mrope_3d = false;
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

        const uint32_t n_layers = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
        /* Stage-4 (#133/#134/#135): auto-slice FORWARD_TRUNK (8 layers/cmd for K>=8, or
         * explicit --layer-slice N) so NO single RPC ever hits SM8850 10.0s watchdog!
         * SlackTier (#111/#134): when sliced and Engram prefetch is active, run blk.0 [0,1)
         * FIRST while Engram O_DIRECT reads complete, then await right before blk.1! */
        uint32_t lslice = eng->cfg.layer_slice;
        if (lslice == 0u && n_tok >= 8u) lslice = 8u;
        const bool use_slices = (lslice > 0u && lslice < n_layers);
        bool ple_synced = false;

        if (eng->cfg.diag_noplewait && eng->hw.has_engram) {
            /* #150/#154: 0 ms PLE stall diagnostic A/B — feed zeroed ple_emb so blk.1 runs identically */
            memset(eng->io_scratch_host + eng->io_lo.ple_emb_off, 0,
                   (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
            ple_synced = true;
        } else if (!use_slices) {
            if (eng_job >= 0) {
                uint64_t pw0 = q4_now_ns();
                (void)q4_engram_wait(eng->engram, eng_job);
                eng->ple_wait_ns += q4_now_ns() - pw0;
                eng->ple_wait_calls++;
                eng_job = -1;
            }
            if (eng_buf) {
                memcpy(eng->io_scratch_host + eng->io_lo.ple_emb_off,
                       eng_buf, (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
                ple_synced = true;
            }
        }
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);

        uint64_t sum_pcyc = 0ULL, sum_mwait = 0ULL;
        uint32_t final_seq_len = 0u;
        int rc = Q4_OK;
        uint32_t s0 = 0u;
        while (s0 < n_layers) {
            uint32_t s1 = n_layers;
            if (use_slices) {
                if (s0 == 0u && eng_buf && eng_job >= 0 && lslice > 1u && n_layers > Q4_PLE_LAYER_ID) {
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
                    uint64_t pw0 = q4_now_ns();
                    (void)q4_engram_wait(eng->engram, eng_job);
                    eng->ple_wait_ns += q4_now_ns() - pw0;
                    eng->ple_wait_calls++;
                    eng_job = -1;
                }
                memcpy(eng->io_scratch_host + eng->io_lo.ple_emb_off,
                       eng_buf, (size_t)n_tok * Q4_PLE_TOTAL_DIM * sizeof(float));
                if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);
                ple_synced = true;
            }

            q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.opcode           = Q4_OP_FORWARD_TRUNK;
            cmd.batch_k          = n_tok;
            cmd.pos_start        = start_pos;
            cmd.accel_mask       = Q4_ACCEL_NPU_DEFAULT;
            cmd.tokens_vaddr     = eng->io_scratch_dsp + eng->io_lo.tokens_off;
            cmd.embd_in_vaddr    = (is_first && has_emb) ? (eng->io_scratch_dsp + eng->io_lo.embd_in_off) : 0ULL;
            cmd.ple_emb_vaddr    = (has_ple_layer && ple_synced) ? (eng->io_scratch_dsp + eng->io_lo.ple_emb_off) : 0ULL;
            cmd.hidden_out_vaddr = eng->io_scratch_dsp + eng->io_lo.hidden_out_off;
            cmd.logits_out_vaddr = (is_last && out_logits) ? (eng->io_scratch_dsp + eng->io_lo.logits_out_off) : 0ULL;
            cmd.out_tokens_vaddr = eng->io_scratch_dsp + eng->io_lo.out_tokens_off;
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
                cmd.pos_3d_vaddr = eng->io_scratch_dsp + eng->io_lo.pos_3d_off;
                cmd.flags       |= Q4_STEP_FLAG_MROPE_3D;
            }
            if (is_last && out_logits)        cmd.flags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
            if (is_last && all_logits)        cmd.flags |= Q4_STEP_FLAG_ALL_LOGITS;
            if (capture_taps)                 cmd.flags |= Q4_STEP_FLAG_CAPTURE_TAPS;
            if (is_last && capture_taps)      cmd.flags |= Q4_STEP_FLAG_SAVE_R_TRUNK;
            if (verify_nomut)                 cmd.flags |= Q4_STEP_FLAG_VERIFY_NOMUT;
            if (has_ple_layer && ple_synced)  cmd.flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
            if (eng->cfg.dsp_ref_c_kernels)   cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
            if (eng->cfg.nop_perturb)         cmd.flags |= Q4_STEP_FLAG_NOP_PERTURB;
            /* Never set Q4_STEP_FLAG_LM_HEAD_SHORTLIST on target FORWARD_TRUNK (#124: lossless verify!) */

            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            rc = eng_ring_submit(eng, &cmd, &cpl, 120000u);
            q4_ecache_release_dma40_pins(eng->ecache);
            sum_pcyc  += cpl.prof.total_pcycles;
            sum_mwait += cpl.prof.moe_miss_wait_pcycles;
            accum_dsp_prof(eng, &cpl.prof);
            if (rc != Q4_OK) {
                log_dsp_cmd_fail(eng, "Q4_OP_FORWARD_TRUNK", &cmd, rc, &cpl);
                break;
            }
            if (is_last) final_seq_len = cpl.out_seq_len;
            s0 = s1;
        }
        eng->last_dsp_pcycles      = sum_pcyc;
        eng->last_dsp_miss_pcycles = sum_mwait;
        if (eng_job >= 0) { (void)q4_engram_wait(eng->engram, eng_job); eng_job = -1; }
        free(eng_buf);
        if (rc != Q4_OK) return -1;
        if (out_logits && out_rows > 0) {
            if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, false);
            memcpy(out_logits, eng->io_scratch_host + eng->io_lo.logits_out_off,
                   (size_t)out_rows * vocab * sizeof(float));
        }
        if (!verify_nomut) {
            eng->kv_pos = final_seq_len ? final_seq_len : (start_pos + n_tok);
            eng->r_trunk_last_idx = n_tok - 1u;
        }
        if (capture_taps) eng->taps_valid_pos = start_pos + n_tok;
        eng->last_token = tokens[n_tok - 1];
        return 0;
    }

#if defined(Q4_USE_DSP_HOST_REF)
    if (eng->href_active) {
        uint32_t toks_u32[Q4_LIVE_MAX_BATCH_K];
        for (uint32_t i = 0; i < n_tok; i++) toks_u32[i] = (uint32_t)tokens[i];
        const uint32_t n_layers = eng->hw.n_layers ? eng->hw.n_layers : Q4_TRUNK_LAYERS;
        const uint32_t lslice = eng->cfg.layer_slice;
        const bool use_slices = (lslice > 0u && lslice < n_layers);
        int rc = Q4_OK;
        uint32_t s0 = 0u;
        if (eng->cfg.diag_noplewait && eng->hw.has_engram && !eng_buf) {
            eng_buf = (float *)calloc((size_t)n_tok * Q4_PLE_TOTAL_DIM, sizeof(float));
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
                uint64_t pw0 = q4_now_ns();
                (void)q4_engram_wait(eng->engram, eng_job);
                eng->ple_wait_ns += q4_now_ns() - pw0;
                eng->ple_wait_calls++;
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
            cmd.flags            = 0u;
            if (use_slices) {
                cmd.flags      |= Q4_STEP_FLAG_LAYER_RANGE;
                cmd.start_layer = (uint16_t)s0;
                cmd.end_layer   = (uint16_t)s1;
            }
            if (is_last && out_logits)      cmd.flags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
            if (is_last && all_logits)      cmd.flags |= Q4_STEP_FLAG_ALL_LOGITS;
            if (capture_taps)               cmd.flags |= Q4_STEP_FLAG_CAPTURE_TAPS;
            if (is_last && capture_taps)    cmd.flags |= Q4_STEP_FLAG_SAVE_R_TRUNK;
            if (verify_nomut)               cmd.flags |= Q4_STEP_FLAG_VERIFY_NOMUT;
            if (has_ple_layer && eng_buf)   cmd.flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
            if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
            if (eng->cfg.nop_perturb)       cmd.flags |= Q4_STEP_FLAG_NOP_PERTURB;
            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            rc = q4_engine_forward_trunk(&eng->href_ctx, &cmd, &cpl);
            accum_dsp_prof(eng, &cpl.prof);
            if (rc != Q4_OK) {
                log_dsp_cmd_fail(eng, "Q4_OP_FORWARD_TRUNK", &cmd, rc, &cpl);
                break;
            }
            s0 = s1;
        }
        if (eng_job >= 0) { (void)q4_engram_wait(eng->engram, eng_job); eng_job = -1; }
        free(eng_buf);
        if (rc != Q4_OK) return -1;
        if (!verify_nomut) {
            eng->kv_pos = eng->href_state.seq_len;
            eng->r_trunk_last_idx = n_tok - 1u;
        }
        if (capture_taps) eng->taps_valid_pos = start_pos + n_tok;
        eng->last_token = tokens[n_tok - 1];
        return 0;
    }
#endif

    uint64_t st = eng->cur_state_hash;
    for (uint32_t i = 0; i < n_tok; i++) {
        uint32_t p = start_pos + i;
        st = mix64(st ^ ((uint64_t)(uint32_t)tokens[i] + 0x9E3779B97F4A7C15ULL * (p + 1ULL)));
        if (out_logits) {
            if (all_logits) {
                cpu_ref_fill_logits(eng->ascii_tok, st, tokens[i], p, vocab, out_logits + (size_t)i * vocab, false, 0);
            } else if (i + 1 == n_tok) {
                cpu_ref_fill_logits(eng->ascii_tok, st, tokens[i], p, vocab, out_logits, false, 0);
            }
        }
        eng->last_token = tokens[i];
    }
    eng->cur_state_hash = st;
    eng->kv_pos = start_pos + n_tok;
    if (capture_taps) eng->taps_valid_pos = eng->kv_pos;

    if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
    free(eng_buf);
    return 0;
}

bool q4_engine_supports_layer_major(const q4_engine_t *eng) {
    return eng && eng->cfg.layer_major_prefill && eng->dsp_ring_active &&
           eng->ring && eng->io_scratch_host;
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
    } else if (eng->cfg.idle_power_ms > 0u) {
        atomic_store_explicit(&eng->last_activity_ns, q4_now_ns(), memory_order_relaxed);
    }

    const size_t r_row_floats = (size_t)Q4_HC_STREAMS * Q4_HIDDEN_SIZE; /* 8192 */
    float *H_all = (float *)malloc((size_t)total_tok * r_row_floats * sizeof(float));
    if (!H_all) return -1;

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
            if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
            if (eng->cfg.nop_perturb)       cmd.flags |= Q4_STEP_FLAG_NOP_PERTURB;

            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            rc = eng_ring_submit(eng, &cmd, &cpl, 120000u);
            q4_ecache_release_dma40_pins(eng->ecache);
            sum_pcyc  += cpl.prof.total_pcycles;
            sum_mwait += cpl.prof.moe_miss_wait_pcycles;
            accum_dsp_prof(eng, &cpl.prof);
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

    eng->last_dsp_pcycles      = sum_pcyc;
    eng->last_dsp_miss_pcycles = sum_mwait;
    if (eng_job >= 0) (void)q4_engram_wait(eng->engram, eng_job);
    free(ple_all);
    free(H_all);
    return (rc == Q4_OK) ? 0 : -1;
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
                               all_logits, capture_taps, false, out_logits);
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
                               true, capture_taps, true, out_logits);
}

int q4_engine_mtp_catchup(q4_engine_t *eng,
                          const int32_t *next_tokens,
                          uint32_t n_tok,
                          uint32_t start_pos) {
    if (!eng || !next_tokens || n_tok == 0) return 0;
    if (eng->dsp_ring_active && eng->ring && eng->has_mtp_mapped && eng->io_scratch_host) {
        if (n_tok > Q4_LIVE_MAX_BATCH_K) n_tok = Q4_LIVE_MAX_BATCH_K;
        float *e_dst = (float *)(eng->io_scratch_host + eng->io_lo.embd_in_off);
        if (!eng->engram || q4_engram_read_token_embd(eng->engram, next_tokens, n_tok, e_dst, NULL) != 0) {
            return -1;
        }
        bool use_mtp_ov = false, use_mtp_mrope = false;
        if (eng->vis_active) {
            if (eng->vis_emb_rows) {
                for (uint32_t i = 0; i < n_tok; i++) {
                    uint32_t c = start_pos + 1u + i;
                    if (c < eng->vis_n_prompt && eng->vis_emb_rows[c]) {
                        memcpy(e_dst + (size_t)i * Q4_HIDDEN_SIZE,
                               eng->vis_emb_rows[c], Q4_HIDDEN_SIZE * sizeof(float));
                        use_mtp_ov = true;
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
                use_mtp_mrope = true;
            }
        }
        if (!eng->cfg.no_dmabuf_sync) dmabuf_sync_dir(eng->io_scratch_fd, true);
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode        = Q4_OP_MTP_CATCHUP;
        cmd.batch_k       = n_tok;
        cmd.pos_start     = start_pos;
        cmd.embd_in_vaddr = eng->io_scratch_dsp + eng->io_lo.embd_in_off;
        cmd.aux_vaddr     = eng->ring->state.r_trunk_save_vaddr;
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
        cmd.aux_vaddr    = eng->href_state.r_trunk_save_vaddr;
        if (eng->cfg.dsp_ref_c_kernels) cmd.flags |= Q4_STEP_FLAG_REF_C_KERNELS;
        return (q4_spec_mtp_catchup(&eng->href_ctx, &cmd, NULL) == Q4_OK) ? 0 : -1;
    }
#endif
    (void)start_pos;
    return 0;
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

int q4_engine_dflash2_ingest(q4_engine_t *eng, uint32_t n_tok, uint32_t start_pos) {
    if (!eng || n_tok == 0) return 0;
    if (eng->dsp_ring_active && eng->ring && eng->has_df_mapped) {
        if (n_tok > Q4_LIVE_MAX_BATCH_K) n_tok = Q4_LIVE_MAX_BATCH_K;
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode    = Q4_OP_DFLASH2_CONTEXT;
        cmd.batch_k   = n_tok;
        cmd.pos_start = start_pos;
        cmd.aux_vaddr = eng->ring->state.df_taps_vaddr;
        cmd.flags     = Q4_STEP_FLAG_USE_HMX;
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
        for (uint32_t i = 0; i < n_tok; i++) positions[i] = start_pos + i;
        int rc = q4_spec_dflash2_ingest_ref(&eng->href_ctx,
                                            (const float *)(uintptr_t)eng->href_state.df_taps_vaddr,
                                            positions, n_tok,
                                            eng->cfg.dsp_ref_c_kernels ? Q4_STEP_FLAG_REF_C_KERNELS : 0u);
        if (rc != Q4_OK) return -1;
        eng->dflash2_kv_pos = start_pos + n_tok;
        return 0;
    }
#endif
    (void)start_pos;
    return 0;
}

int q4_engine_dflash2_draft_ex(q4_engine_t *eng,
                               int32_t anchor_token,
                               uint32_t anchor_pos,
                               uint32_t n_draft,
                               float *out_logits,
                               int32_t *out_sel_tokens,
                               float *out_sel_probs) {
    if (!eng || !out_logits || n_draft == 0) return -1;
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

    int32_t prev = anchor_token;
    for (uint32_t i = 0; i < n_draft; i++) {
        uint32_t p = anchor_pos + i;
        uint64_t sim_st = mix64(eng->cur_state_hash ^ ((uint64_t)(uint32_t)prev + i));
        float *row = out_logits + (size_t)i * vocab;
        cpu_ref_fill_logits(eng->ascii_tok, sim_st, prev, p, vocab, row, true, 5u);
        prev = q4_argmax_f32(row, vocab);
        if (out_sel_tokens) out_sel_tokens[i] = prev;
        if (out_sel_probs)  out_sel_probs[i]  = q4_spec_logit_prob(row, vocab, prev, 1.0f);
    }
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

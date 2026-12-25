/*
 * vision_enc.c - Clean-room zero-dependency Qwen4-35B-A3B multimodal vision
 *                encoder (Q4V1, PNG/JPEG/BMP/PPM decode, Keys bicubic resize,
 *                Oryon NEON 6T + Adreno OpenCL dlopen backend, M-RoPE 3D).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define _GNU_SOURCE
#include "vision_enc.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static inline void vis_fadvise_dontneed(int fd) {
#if defined(POSIX_FADV_DONTNEED)
    if (fd >= 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
    (void)fd;
#endif
}

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <sys/syscall.h>
#endif
#if defined(__ANDROID__)
#include <sys/syscall.h>
typedef struct APerformanceHintManager APerformanceHintManager;
typedef struct APerformanceHintSession APerformanceHintSession;
typedef APerformanceHintManager *(*vis_adpf_get_mgr_fn)(void);
typedef APerformanceHintSession *(*vis_adpf_create_fn)(APerformanceHintManager *, const int32_t *, size_t, int64_t);
typedef void    (*vis_adpf_close_fn)(APerformanceHintSession *);
typedef int     (*vis_adpf_report_fn)(APerformanceHintSession *, int64_t);
typedef int64_t (*vis_adpf_rate_fn)(APerformanceHintManager *);
typedef int     (*vis_adpf_pref_eff_fn)(APerformanceHintSession *, bool);
typedef int     (*vis_adpf_workload_inc_fn)(APerformanceHintSession *, bool, bool, const char *);

static int64_t vis_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define Q4_VIS_HAVE_NEON 1
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define Q4_VIS_ARM64_I8MM        1
#define Q4_VIS_HAVE_I8MM_KERNELS 1
#define Q4_VIS_I8MM_FUNC_ATTR
static inline bool vis_use_i8mm(void) { return true; }
#elif defined(Q4_ANDROID_APK_DLOPEN) && defined(__ARM_FEATURE_DOTPROD)
#include <sys/auxv.h>
#define Q4_VIS_ARM64_I8MM_RT     1
#define Q4_VIS_HAVE_I8MM_KERNELS 1
#define Q4_VIS_I8MM_FUNC_ATTR    __attribute__((target("+i8mm"), noinline))
static inline bool vis_use_i8mm(void) {
    static _Atomic int s_i8mm = -1;
    int v = atomic_load_explicit(&s_i8mm, memory_order_relaxed);
    if (v < 0) {
        unsigned long hw2 = getauxval(26 /* AT_HWCAP2 */);
        v = ((hw2 & (1UL << 13 /* HWCAP2_I8MM */)) != 0UL) ? 1 : 0;
        atomic_store_explicit(&s_i8mm, v, memory_order_relaxed);
    }
    return v != 0;
}
#endif
#else
#define Q4_VIS_HAVE_NEON 0
#endif

static double vis_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

const char *q4_vis_backend_to_str(q4_vis_backend_t b) {
    switch (b) {
        case Q4_VIS_BACKEND_NPU: return "npu";
        case Q4_VIS_BACKEND_GPU: return "gpu";
        case Q4_VIS_BACKEND_CPU: return "cpu";
        default:                 return "auto";
    }
}

bool q4_vis_backend_from_str(const char *s, q4_vis_backend_t *out) {
    if (!s || !out) return false;
    if (strcasecmp(s, "auto") == 0) { *out = Q4_VIS_BACKEND_AUTO; return true; }
    if (strcasecmp(s, "npu") == 0 || strcasecmp(s, "dsp") == 0 ||
        strcasecmp(s, "hmx") == 0 || strcasecmp(s, "hexagon") == 0) {
        *out = Q4_VIS_BACKEND_NPU; return true;
    }
    if (strcasecmp(s, "gpu") == 0 || strcasecmp(s, "opencl") == 0) { *out = Q4_VIS_BACKEND_GPU; return true; }
    if (strcasecmp(s, "cpu") == 0 || strcasecmp(s, "neon") == 0)   { *out = Q4_VIS_BACKEND_CPU; return true; }
    return false;
}

void q4_vis_encode_opts_default(q4_vis_encode_opts_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->backend             = Q4_VIS_BACKEND_AUTO;
    opts->min_pixels          = Q4_VIS_IMG_MIN_PIXELS;
    opts->max_pixels          = Q4_VIS_MOBILE_MAX_PIXELS;
    opts->n_threads           = 0u;
    opts->override_min_pixels = false;
    opts->verify_crc          = true;
    opts->verify_tensor_crc   = false;
    opts->verbose             = false;
}

void q4_vis_image_free(q4_vis_image_t *img) {
    if (!img) return;
    free(img->rgb);
    img->rgb = NULL;
    img->w = img->h = 0u;
}

void q4_vis_emb_free(q4_vis_emb_t *emb) {
    if (!emb) return;
    free(emb->data);
    memset(emb, 0, sizeof(*emb));
}

void q4_vis_patches_free(q4_vis_patches_t *p) {
    if (!p) return;
    free(p->patches);
    memset(p, 0, sizeof(*p));
}

/* ============================================================================
 * 1. IEEE 802.3 CRC32 & Half/BF16 Scalar Conversions
 * ========================================================================== */

static uint32_t g_crc32_tab[256];
static pthread_once_t g_crc32_once = PTHREAD_ONCE_INIT;

static void crc32_init_tab(void) {
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_tab[i] = c;
    }
}

uint32_t q4_vis_crc32(const void *data, size_t len) {
    pthread_once(&g_crc32_once, crc32_init_tab);
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = g_crc32_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

static inline float vis_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float vis_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t vis_rd_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t vis_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t vis_rd_u16_be(const uint8_t *p) {
    return ((uint16_t)p[0] << 8) | (uint16_t)p[1];
}
static inline uint32_t vis_rd_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static inline uint8_t vis_clamp_u8(int v) {
    return (v < 0) ? 0u : ((v > 255) ? 255u : (uint8_t)v);
}

static bool vis_dims_valid(uint32_t w, uint32_t h) {
    if (w == 0u || h == 0u || w > Q4_VIS_MAX_IMG_DIM || h > Q4_VIS_MAX_IMG_DIM) return false;
    return (uint64_t)w * (uint64_t)h <= (uint64_t)Q4_VIS_MAX_DECODED_PIXELS;
}

/* ============================================================================
 * 2. Base64 & Strict data:image/...;base64,... Decoder
 * ========================================================================== */

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

int q4_vis_base64_decode(const char *b64, size_t b64_len,
                         uint8_t **out_buf, size_t *out_len, size_t max_out) {
    if (!b64 || !out_buf || !out_len) return -1;
    *out_buf = NULL;
    *out_len = 0u;
    if (max_out == 0u) max_out = Q4_VIS_MAX_FILE_BYTES;
    size_t est = (b64_len / 4u) * 3u + 4u;
    if (est > max_out + 4u) {
        /* Count non-whitespace chars before rejecting */
        size_t non_ws = 0u;
        for (size_t i = 0; i < b64_len; i++) {
            unsigned char ch = (unsigned char)b64[i];
            if (!isspace(ch) && ch != '=') non_ws++;
        }
        if ((non_ws * 3u) / 4u > max_out) return -1;
        est = max_out + 4u;
    }
    uint8_t *dst = (uint8_t *)malloc(est);
    if (!dst) return -1;
    size_t n = 0u;
    uint32_t acc = 0u;
    int bits = 0;
    bool pad_seen = false;
    for (size_t i = 0; i < b64_len; i++) {
        unsigned char ch = (unsigned char)b64[i];
        if (isspace(ch)) continue;
        if (ch == '=') { pad_seen = true; continue; }
        if (pad_seen) { free(dst); return -1; }
        int v = b64_val(ch);
        if (v < 0) { free(dst); return -1; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (n >= max_out) { free(dst); return -1; }
            dst[n++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    if (n == 0u) { free(dst); return -1; }
    *out_buf = dst;
    *out_len = n;
    return 0;
}

int q4_vis_decode_data_uri(const char *uri, size_t max_bytes, q4_vis_image_t *out) {
    if (!uri || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (max_bytes == 0u || max_bytes > Q4_VIS_MAX_FILE_BYTES) max_bytes = Q4_VIS_MAX_FILE_BYTES;
    /* Security: ONLY allow data:image/<type>;base64,<payload> (no local paths, no HTTP) */
    if (strncasecmp(uri, "data:image/", 11) != 0) return -1;
    const char *comma = strchr(uri + 11, ',');
    if (!comma || (size_t)(comma - uri) > 128u) return -1;
    if (comma - uri < 7 || strncasecmp(comma - 7, ";base64", 7) != 0) return -1;
    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    if (q4_vis_base64_decode(comma + 1, strlen(comma + 1), &raw, &raw_len, max_bytes) != 0) {
        return -1;
    }
    int rc = q4_vis_decode_mem(raw, raw_len, out);
    free(raw);
    return rc;
}

/* ============================================================================
 * 3. Clean-Room RFC 1950/1951 Inflate + PNG Decoder
 * ========================================================================== */

typedef struct {
    const uint8_t *src;
    size_t len, pos;
    uint64_t bits;
    int nbits;
} inf_br_t;

static inline void inf_fill(inf_br_t *br, int need) {
    while (br->nbits < need && br->pos < br->len) {
        br->bits |= (uint64_t)br->src[br->pos++] << br->nbits;
        br->nbits += 8;
    }
}

static inline uint32_t inf_take(inf_br_t *br, int n, bool *ok) {
    if (n == 0) return 0u;
    inf_fill(br, n);
    if (br->nbits < n) { *ok = false; return 0u; }
    uint32_t v = (uint32_t)(br->bits & ((1ULL << n) - 1ULL));
    br->bits >>= n;
    br->nbits -= n;
    return v;
}

#define INF_FAST_BITS 9
#define INF_FAST_SIZE (1 << INF_FAST_BITS)
#define INF_FAST_MASK (INF_FAST_SIZE - 1)

typedef struct {
    uint16_t count[16];
    uint16_t sym[288];
    uint16_t fast[INF_FAST_SIZE]; /* (len << 9) | sym for bit-reversed codes len <= 9, else 0 */
    int max_len;
} inf_huff_t;

static inline uint32_t inf_rev9(uint32_t v, int bits) {
    uint32_t r = 0u;
    for (int i = 0; i < bits; i++) {
        r = (r << 1) | (v & 1u);
        v >>= 1;
    }
    return r;
}

static bool inf_huff_build(inf_huff_t *h, const uint8_t *lens, int nsym) {
    memset(h, 0, sizeof(*h));
    for (int i = 0; i < nsym; i++) {
        if (lens[i] > 15u) return false;
        if (lens[i] > 0u) {
            h->count[lens[i]]++;
            if (lens[i] > h->max_len) h->max_len = lens[i];
        }
    }
    if (h->max_len == 0) return true;
    int left = 1;
    for (int l = 1; l <= 15; l++) {
        left <<= 1;
        left -= h->count[l];
        if (left < 0) return false;
    }
    uint16_t offs[16];
    offs[1] = 0u;
    for (int l = 1; l < 15; l++) offs[l + 1] = (uint16_t)(offs[l] + h->count[l]);
    for (int i = 0; i < nsym; i++) {
        if (lens[i] > 0u) h->sym[offs[lens[i]]++] = (uint16_t)i;
    }
    /* Populate 9-bit bit-reversed fast lookup table (exact 0-byte parity with canonical tree) */
    uint32_t code = 0u;
    int idx = 0;
    for (int l = 1; l <= INF_FAST_BITS && l <= h->max_len; l++) {
        int cnt = h->count[l];
        uint32_t step = 1u << l;
        for (int k = 0; k < cnt; k++) {
            uint16_t entry = (uint16_t)(((uint32_t)l << 9) | (uint32_t)h->sym[idx++]);
            uint32_t rev = inf_rev9(code, l);
            for (uint32_t fill = rev; fill < INF_FAST_SIZE; fill += step) {
                h->fast[fill] = entry;
            }
            code++;
        }
        code <<= 1;
    }
    return true;
}

static inline int inf_huff_dec(inf_br_t *br, const inf_huff_t *h, bool *ok) {
    inf_fill(br, INF_FAST_BITS);
    if (br->nbits > 0) {
        uint16_t e = h->fast[br->bits & INF_FAST_MASK];
        int flen = (int)(e >> 9);
        if (flen > 0 && flen <= br->nbits) {
            br->bits >>= flen;
            br->nbits -= flen;
            return (int)(e & 0x1FFu);
        }
    }
    int code = 0, first = 0, idx = 0;
    for (int l = 1; l <= h->max_len; l++) {
        code |= (int)inf_take(br, 1, ok);
        if (!*ok) return -1;
        int cnt = h->count[l];
        if (code - cnt < first) return (int)h->sym[idx + (code - first)];
        idx += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    *ok = false;
    return -1;
}

static bool inf_zlib_decode(const uint8_t *src, size_t src_len,
                            uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (src_len < 6u) return false;
    uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0Fu) != 8u || (cmf >> 4) > 7u) return false;
    if ((((uint32_t)cmf << 8) | flg) % 31u != 0u) return false;
    if (flg & 0x20u) return false; /* preset dict unsupported in PNG */

    static const uint16_t k_len_base[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static const uint8_t k_len_ext[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static const uint16_t k_dist_base[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static const uint8_t k_dist_ext[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static const uint8_t k_cl_ord[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    inf_br_t br = { src + 2, src_len - 2u, 0u, 0ULL, 0 };
    size_t op = 0u;
    bool ok = true;
    uint32_t bfinal = 0u;

    do {
        bfinal = inf_take(&br, 1, &ok);
        uint32_t btype = inf_take(&br, 2, &ok);
        if (!ok) return false;
        if (btype == 0u) {
            int skip = br.nbits & 7;
            if (skip) { br.bits >>= skip; br.nbits -= skip; }
            uint32_t blen = inf_take(&br, 16, &ok);
            uint32_t nlen = inf_take(&br, 16, &ok);
            if (!ok || ((blen ^ 0xFFFFu) != nlen)) return false;
            if (op + blen > dst_cap) return false;
            while (blen > 0u && br.nbits >= 8) {
                dst[op++] = (uint8_t)(br.bits & 0xFFu);
                br.bits >>= 8; br.nbits -= 8; blen--;
            }
            if (br.pos + blen > br.len) return false;
            if (blen > 0u) {
                memcpy(dst + op, br.src + br.pos, blen);
                op += blen; br.pos += blen;
            }
        } else if (btype == 1u || btype == 2u) {
            inf_huff_t lit, dist;
            uint8_t lens[288 + 32];
            if (btype == 1u) {
                int i = 0;
                for (; i <= 143; i++) lens[i] = 8u;
                for (; i <= 255; i++) lens[i] = 9u;
                for (; i <= 279; i++) lens[i] = 7u;
                for (; i <= 287; i++) lens[i] = 8u;
                if (!inf_huff_build(&lit, lens, 288)) return false;
                for (i = 0; i < 32; i++) lens[i] = 5u;
                if (!inf_huff_build(&dist, lens, 32)) return false;
            } else {
                int hlit  = (int)inf_take(&br, 5, &ok) + 257;
                int hdist = (int)inf_take(&br, 5, &ok) + 1;
                int hclen = (int)inf_take(&br, 4, &ok) + 4;
                if (!ok || hlit > 286 || hdist > 30) return false;
                uint8_t cl[19];
                memset(cl, 0, sizeof(cl));
                for (int i = 0; i < hclen; i++) cl[k_cl_ord[i]] = (uint8_t)inf_take(&br, 3, &ok);
                inf_huff_t ch;
                if (!ok || !inf_huff_build(&ch, cl, 19)) return false;
                int total = hlit + hdist, i = 0;
                while (i < total) {
                    int s = inf_huff_dec(&br, &ch, &ok);
                    if (!ok || s < 0) return false;
                    if (s < 16) {
                        lens[i++] = (uint8_t)s;
                    } else if (s == 16) {
                        if (i == 0) return false;
                        int rep = (int)inf_take(&br, 2, &ok) + 3;
                        if (!ok || i + rep > total) return false;
                        uint8_t prev = lens[i - 1];
                        while (rep--) lens[i++] = prev;
                    } else if (s == 17) {
                        int rep = (int)inf_take(&br, 3, &ok) + 3;
                        if (!ok || i + rep > total) return false;
                        while (rep--) lens[i++] = 0u;
                    } else if (s == 18) {
                        int rep = (int)inf_take(&br, 7, &ok) + 11;
                        if (!ok || i + rep > total) return false;
                        while (rep--) lens[i++] = 0u;
                    } else {
                        return false;
                    }
                }
                if (!inf_huff_build(&lit, lens, hlit) || !inf_huff_build(&dist, lens + hlit, hdist)) {
                    return false;
                }
            }
            for (;;) {
                int s = inf_huff_dec(&br, &lit, &ok);
                if (!ok || s < 0) return false;
                if (s < 256) {
                    if (op >= dst_cap) return false;
                    dst[op++] = (uint8_t)s;
                } else if (s == 256) {
                    break;
                } else {
                    int li = s - 257;
                    if (li >= 29) return false;
                    uint32_t mlen = k_len_base[li] + inf_take(&br, k_len_ext[li], &ok);
                    int di = inf_huff_dec(&br, &dist, &ok);
                    if (!ok || di < 0 || di >= 30) return false;
                    uint32_t mdist = k_dist_base[di] + inf_take(&br, k_dist_ext[di], &ok);
                    if (!ok || mdist == 0u || mdist > op || op + mlen > dst_cap) return false;
                    for (uint32_t k = 0u; k < mlen; k++) {
                        dst[op] = dst[op - mdist];
                        op++;
                    }
                }
            }
        } else {
            return false;
        }
    } while (!bfinal);

    *out_len = op;
    return true;
}

static inline uint8_t png_paeth(int a, int b, int c) {
    int p = a + b - c;
    int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

static inline size_t png_row_bytes(uint32_t pw, uint32_t ch, uint8_t bit_depth) {
    if (bit_depth >= 8u) return (size_t)pw * (size_t)ch * (size_t)(bit_depth / 8u);
    uint32_t ppb = 8u / (uint32_t)bit_depth;
    return ((size_t)pw + (size_t)ppb - 1u) / (size_t)ppb;
}

static bool png_unfilter_pass(uint8_t *raw, size_t raw_len, uint32_t pw, uint32_t ph,
                              uint32_t bpp_bytes, size_t row_bytes, size_t *consumed) {
    if (pw == 0u || ph == 0u) return true;
    if (row_bytes == 0u || row_bytes < (size_t)bpp_bytes) return false;
    size_t need = (size_t)ph * (1u + row_bytes);
    if (need > raw_len || *consumed > raw_len - need) return false;
    uint8_t *base = raw + *consumed;
    uint8_t *prev = NULL;
    for (uint32_t y = 0; y < ph; y++) {
        uint8_t *row = base + (size_t)y * (1u + row_bytes);
        uint8_t f = row[0];
        uint8_t *cur = row + 1;
        switch (f) {
            case 0u: break;
            case 1u:
                for (size_t x = bpp_bytes; x < row_bytes; x++) cur[x] = (uint8_t)(cur[x] + cur[x - bpp_bytes]);
                break;
            case 2u:
                if (prev) for (size_t x = 0; x < row_bytes; x++) cur[x] = (uint8_t)(cur[x] + prev[x]);
                break;
            case 3u:
                for (size_t x = 0; x < row_bytes; x++) {
                    int a = (x >= bpp_bytes) ? cur[x - bpp_bytes] : 0;
                    int b = prev ? prev[x] : 0;
                    cur[x] = (uint8_t)(cur[x] + ((a + b) >> 1));
                }
                break;
            case 4u:
                for (size_t x = 0; x < row_bytes; x++) {
                    int a = (x >= bpp_bytes) ? cur[x - bpp_bytes] : 0;
                    int b = prev ? prev[x] : 0;
                    int c = (prev && x >= bpp_bytes) ? prev[x - bpp_bytes] : 0;
                    cur[x] = (uint8_t)(cur[x] + png_paeth(a, b, c));
                }
                break;
            default: return false;
        }
        prev = cur;
    }
    *consumed += need;
    return true;
}

static inline uint8_t png_blend_white(uint8_t c, uint8_t a) {
    if (a == 255u) return c;
    if (a == 0u) return 255u;
    return (uint8_t)(((uint32_t)c * (uint32_t)a + 255u * (255u - (uint32_t)a) + 127u) / 255u);
}

static void png_put_pixel(uint8_t *dst_rgb, const uint8_t *row, size_t row_bytes, uint32_t px,
                          uint8_t ctype, uint8_t bit_depth,
                          const uint8_t pal[256][3], uint32_t pal_n,
                          bool have_trns, const uint8_t trns_pal[256],
                          uint16_t trns_gray, uint16_t trns_r, uint16_t trns_g, uint16_t trns_b) {
    uint8_t r = 0, g = 0, b = 0;
    const size_t pxs = (size_t)px;
    if (bit_depth == 8u) {
        if (ctype == 0u) {
            if (pxs < row_bytes) {
                uint8_t gv = row[pxs];
                r = g = b = (have_trns && gv == (uint8_t)trns_gray) ? 255u : gv;
            }
        } else if (ctype == 2u) {
            if (pxs * 3u + 2u < row_bytes) {
                r = row[3u*pxs]; g = row[3u*pxs+1u]; b = row[3u*pxs+2u];
                if (have_trns && r == (uint8_t)trns_r && g == (uint8_t)trns_g && b == (uint8_t)trns_b) {
                    r = g = b = 255u;
                }
            }
        } else if (ctype == 3u) {
            if (pxs < row_bytes) {
                uint8_t idx = row[pxs];
                if (idx < pal_n) {
                    uint8_t a = have_trns ? trns_pal[idx] : 255u;
                    r = png_blend_white(pal[idx][0], a);
                    g = png_blend_white(pal[idx][1], a);
                    b = png_blend_white(pal[idx][2], a);
                }
            }
        } else if (ctype == 4u) {
            if (pxs * 2u + 1u < row_bytes) {
                uint8_t gv = row[2u*pxs];
                uint8_t a  = row[2u*pxs + 1u];
                r = g = b = png_blend_white(gv, a);
            }
        } else if (ctype == 6u) {
            if (pxs * 4u + 3u < row_bytes) {
                uint8_t a = row[4u*pxs + 3u];
                r = png_blend_white(row[4u*pxs],      a);
                g = png_blend_white(row[4u*pxs + 1u], a);
                b = png_blend_white(row[4u*pxs + 2u], a);
            }
        }
    } else if (bit_depth == 16u) {
        if (ctype == 0u) {
            if (pxs * 2u + 1u < row_bytes) {
                if (have_trns && vis_rd_u16_be(row + 2u*pxs) == trns_gray) {
                    r = g = b = 255u;
                } else {
                    r = g = b = row[2u*pxs];
                }
            }
        } else if (ctype == 2u) {
            if (pxs * 6u + 5u < row_bytes) {
                if (have_trns &&
                    vis_rd_u16_be(row + 6u*pxs)      == trns_r &&
                    vis_rd_u16_be(row + 6u*pxs + 2u) == trns_g &&
                    vis_rd_u16_be(row + 6u*pxs + 4u) == trns_b) {
                    r = g = b = 255u;
                } else {
                    r = row[6u*pxs]; g = row[6u*pxs+2u]; b = row[6u*pxs+4u];
                }
            }
        } else if (ctype == 4u) {
            if (pxs * 4u + 3u < row_bytes) {
                uint8_t gv = row[4u*pxs];
                uint8_t a  = row[4u*pxs + 2u];
                r = g = b = png_blend_white(gv, a);
            }
        } else if (ctype == 6u) {
            if (pxs * 8u + 7u < row_bytes) {
                uint8_t a = row[8u*pxs + 6u];
                r = png_blend_white(row[8u*pxs],      a);
                g = png_blend_white(row[8u*pxs + 2u], a);
                b = png_blend_white(row[8u*pxs + 4u], a);
            }
        }
    } else {
        /* 1/2/4-bit grayscale or indexed */
        uint32_t ppb = 8u / bit_depth;
        if (pxs / ppb < row_bytes) {
            uint32_t shift = (ppb - 1u - (px % ppb)) * bit_depth;
            uint32_t mask = (1u << bit_depth) - 1u;
            uint32_t val = (row[pxs / ppb] >> shift) & mask;
            if (ctype == 3u) {
                if (val < pal_n) {
                    uint8_t a = have_trns ? trns_pal[val] : 255u;
                    r = png_blend_white(pal[val][0], a);
                    g = png_blend_white(pal[val][1], a);
                    b = png_blend_white(pal[val][2], a);
                }
            } else {
                if (have_trns && val == (uint32_t)trns_gray) {
                    r = g = b = 255u;
                } else {
                    uint8_t gv = (uint8_t)((val * 255u) / mask);
                    r = g = b = gv;
                }
            }
        }
    }
    dst_rgb[0] = r; dst_rgb[1] = g; dst_rgb[2] = b;
}

static int decode_png(const uint8_t *buf, size_t len, q4_vis_image_t *out) {
    static const uint8_t k_sig[8] = {137,80,78,71,13,10,26,10};
    if (len < 33u || memcmp(buf, k_sig, 8) != 0) return -1;
    uint32_t w = 0, h = 0, pal_n = 0;
    uint8_t bit_depth = 0, ctype = 0, interlace = 0;
    bool have_ihdr = false;
    bool have_trns = false;
    uint8_t pal[256][3];
    uint8_t trns_pal[256];
    uint16_t trns_gray = 0u, trns_r = 0u, trns_g = 0u, trns_b = 0u;
    memset(pal, 0, sizeof(pal));
    memset(trns_pal, 255, sizeof(trns_pal));

    uint8_t *idat = NULL;
    size_t idat_len = 0u, idat_cap = 0u;
    size_t pos = 8u;
    while (pos + 12u <= len) {
        uint32_t clen = vis_rd_u32_be(buf + pos);
        const uint8_t *tp = buf + pos + 4u;
        pos += 8u;
        if ((uint64_t)pos + (uint64_t)clen + 4ULL > len) { free(idat); return -1; }
        if (memcmp(tp, "IHDR", 4) == 0 && clen == 13u) {
            w = vis_rd_u32_be(buf + pos);
            h = vis_rd_u32_be(buf + pos + 4u);
            bit_depth = buf[pos + 8u];
            ctype     = buf[pos + 9u];
            if (buf[pos + 10u] != 0u || buf[pos + 11u] != 0u) { free(idat); return -1; }
            interlace = buf[pos + 12u];
            have_ihdr = true;
        } else if (memcmp(tp, "PLTE", 4) == 0 && (clen % 3u) == 0u) {
            pal_n = clen / 3u;
            if (pal_n > 256u) pal_n = 256u;
            for (uint32_t i = 0; i < pal_n; i++) {
                pal[i][0] = buf[pos + 3u*i];
                pal[i][1] = buf[pos + 3u*i + 1u];
                pal[i][2] = buf[pos + 3u*i + 2u];
            }
        } else if (memcmp(tp, "tRNS", 4) == 0 && have_ihdr) {
            if (ctype == 3u) {
                uint32_t n = (clen < 256u) ? clen : 256u;
                memcpy(trns_pal, buf + pos, n);
                have_trns = true;
            } else if (ctype == 0u && clen >= 2u) {
                trns_gray = vis_rd_u16_be(buf + pos);
                have_trns = true;
            } else if (ctype == 2u && clen >= 6u) {
                trns_r = vis_rd_u16_be(buf + pos);
                trns_g = vis_rd_u16_be(buf + pos + 2u);
                trns_b = vis_rd_u16_be(buf + pos + 4u);
                have_trns = true;
            }
        } else if (memcmp(tp, "IDAT", 4) == 0) {
            if (clen > 0u) {
                if (idat_len + clen > Q4_VIS_MAX_FILE_BYTES) { free(idat); return -1; }
                if (idat_len + clen > idat_cap) {
                    size_t nc = idat_cap ? idat_cap * 2u : 4096u;
                    while (nc < idat_len + clen) nc *= 2u;
                    uint8_t *ni = (uint8_t *)realloc(idat, nc);
                    if (!ni) { free(idat); return -1; }
                    idat = ni; idat_cap = nc;
                }
                memcpy(idat + idat_len, buf + pos, clen);
                idat_len += clen;
            }
        } else if (memcmp(tp, "IEND", 4) == 0) {
            break;
        }
        pos += clen + 4u;
    }
    if (!have_ihdr || !idat || !vis_dims_valid(w, h) || interlace > 1u) { free(idat); return -1; }
    uint32_t ch = 0u;
    if (ctype == 0u) ch = 1u;
    else if (ctype == 2u) ch = 3u;
    else if (ctype == 3u) ch = 1u;
    else if (ctype == 4u) ch = 2u;
    else if (ctype == 6u) ch = 4u;
    else { free(idat); return -1; }
    if (bit_depth != 1u && bit_depth != 2u && bit_depth != 4u && bit_depth != 8u && bit_depth != 16u) {
        free(idat); return -1;
    }
    if (bit_depth < 8u && ctype != 0u && ctype != 3u) { free(idat); return -1; }
    if (bit_depth == 16u && ctype == 3u) { free(idat); return -1; }

    uint32_t bpp_bits = ch * bit_depth;
    uint32_t bpp_bytes = (bpp_bits + 7u) / 8u;
    static const uint32_t a7_x0[7] = {0,4,0,2,0,1,0}, a7_y0[7] = {0,0,4,0,2,0,1};
    static const uint32_t a7_dx[7] = {8,8,4,4,2,2,1}, a7_dy[7] = {8,8,8,4,4,2,2};

    size_t raw_need = 0u;
    if (interlace == 0u) {
        size_t rb = png_row_bytes(w, ch, bit_depth);
        if (rb == 0u || (size_t)h > SIZE_MAX / (1u + rb)) { free(idat); return -1; }
        raw_need = (size_t)h * (1u + rb);
        if (raw_need < 1u + rb) { free(idat); return -1; }
    } else {
        for (int p = 0; p < 7; p++) {
            uint32_t pw = (w > a7_x0[p]) ? ((w - a7_x0[p] + a7_dx[p] - 1u) / a7_dx[p]) : 0u;
            uint32_t ph = (h > a7_y0[p]) ? ((h - a7_y0[p] + a7_dy[p] - 1u) / a7_dy[p]) : 0u;
            if (pw && ph) {
                size_t rb = png_row_bytes(pw, ch, bit_depth);
                if (rb == 0u || (size_t)ph > SIZE_MAX / (1u + rb)) { free(idat); return -1; }
                size_t pn = (size_t)ph * (1u + rb);
                if (pn < 1u + rb || pn > SIZE_MAX - raw_need) { free(idat); return -1; }
                raw_need += pn;
            }
        }
    }
    if (raw_need == 0u) { free(idat); return -1; }
    uint8_t *raw = (uint8_t *)malloc(raw_need);
    if (!raw) { free(idat); return -1; }
    size_t raw_got = 0u;
    bool inf_ok = inf_zlib_decode(idat, idat_len, raw, raw_need, &raw_got);
    free(idat);
    if (!inf_ok || raw_got < raw_need) { free(raw); return -1; }
    if (raw_got > raw_need) raw_got = raw_need;

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) { free(raw); return -1; }

    size_t off = 0u;
    if (interlace == 0u) {
        size_t rb = png_row_bytes(w, ch, bit_depth);
        if (!png_unfilter_pass(raw, raw_got, w, h, bpp_bytes, rb, &off)) {
            free(raw); free(rgb); return -1;
        }
        for (uint32_t y = 0; y < h; y++) {
            size_t row_off = (size_t)y * (1u + rb);
            if (row_off >= raw_need || 1u + rb > raw_need - row_off) { free(raw); free(rgb); return -1; }
            const uint8_t *row = raw + row_off + 1u;
            uint8_t *dp = rgb + (size_t)y * w * 3u;
            for (uint32_t x = 0; x < w; x++) {
                png_put_pixel(dp + (size_t)x * 3u, row, rb, x, ctype, bit_depth, pal, pal_n,
                              have_trns, trns_pal, trns_gray, trns_r, trns_g, trns_b);
            }
        }
    } else {
        for (int p = 0; p < 7; p++) {
            uint32_t pw = (w > a7_x0[p]) ? ((w - a7_x0[p] + a7_dx[p] - 1u) / a7_dx[p]) : 0u;
            uint32_t ph = (h > a7_y0[p]) ? ((h - a7_y0[p] + a7_dy[p] - 1u) / a7_dy[p]) : 0u;
            if (!pw || !ph) continue;
            size_t rb = png_row_bytes(pw, ch, bit_depth);
            size_t p_start = off;
            if (!png_unfilter_pass(raw, raw_got, pw, ph, bpp_bytes, rb, &off)) {
                free(raw); free(rgb); return -1;
            }
            for (uint32_t y = 0; y < ph; y++) {
                size_t row_off = p_start + (size_t)y * (1u + rb);
                if (row_off >= raw_need || 1u + rb > raw_need - row_off) { free(raw); free(rgb); return -1; }
                const uint8_t *row = raw + row_off + 1u;
                uint32_t dy = a7_y0[p] + y * a7_dy[p];
                for (uint32_t x = 0; x < pw; x++) {
                    uint32_t dx = a7_x0[p] + x * a7_dx[p];
                    png_put_pixel(rgb + ((size_t)dy * w + dx) * 3u, row, rb, x, ctype, bit_depth, pal, pal_n,
                                  have_trns, trns_pal, trns_gray, trns_r, trns_g, trns_b);
                }
            }
        }
    }
    free(raw);
    out->rgb = rgb; out->w = w; out->h = h;
    return 0;
}

/* ============================================================================
 * 4. Clean-Room Baseline (SOF0/SOF1) + Progressive (SOF2) + CMYK/YCCK + EXIF JPEG Decoder
 * ========================================================================== */

typedef struct {
    uint16_t count[17];
    uint8_t  sym[256];
    int      max_len;
    bool     valid;
} jpg_huff_t;

typedef struct {
    const uint8_t *src;
    size_t len, pos;
    uint32_t bits;
    int nbits;
    bool hit_marker;
    bool err;
} jpg_br_t;

static void jpg_fill(jpg_br_t *br, int need) {
    while (br->nbits < need) {
        if (br->hit_marker || br->pos >= br->len) { br->err = true; return; }
        uint8_t b = br->src[br->pos++];
        if (b == 0xFFu) {
            size_t ff_start = br->pos - 1u;
            while (br->pos < br->len && br->src[br->pos] == 0xFFu) br->pos++;
            if (br->pos >= br->len) { br->err = true; return; }
            uint8_t b2 = br->src[br->pos++];
            if (b2 != 0x00u) {
                /* Marker encountered (RST/EOI/next SOS): rewind to first 0xFF and stop feeding bits
                 * instead of silently zero-padding truncated entropy bitstreams (#95/#128). */
                br->pos = ff_start;
                br->hit_marker = true;
                br->err = true;
                return;
            }
        }
        br->bits = (br->bits << 8) | b;
        br->nbits += 8;
    }
}

static int jpg_get_bits(jpg_br_t *br, int n) {
    if (n == 0) return 0;
    jpg_fill(br, n);
    if (br->err || br->nbits < n) { br->err = true; return 0; }
    br->nbits -= n;
    return (int)((br->bits >> br->nbits) & ((1u << n) - 1u));
}

static int jpg_huff_dec(jpg_br_t *br, const jpg_huff_t *h) {
    if (!h->valid) { br->err = true; return 0; }
    int code = 0, first = 0, idx = 0;
    for (int l = 1; l <= h->max_len; l++) {
        code = (code << 1) | jpg_get_bits(br, 1);
        if (br->err) return 0;
        int cnt = h->count[l];
        if (code - cnt < first) return (int)h->sym[idx + (code - first)];
        idx += cnt;
        first = (first + cnt) << 1;
    }
    br->err = true;
    return 0;
}

static inline int jpg_extend(int v, int nbits) {
    if (nbits == 0) return 0;
    int vt = 1 << (nbits - 1);
    return (v < vt) ? (v - ((1 << nbits) - 1)) : v;
}

static inline uint16_t jpg_rd16_end(const uint8_t *p, bool le) {
    return le ? vis_rd_u16_le(p) : vis_rd_u16_be(p);
}

static inline uint32_t jpg_rd32_end(const uint8_t *p, bool le) {
    return le ? vis_rd_u32_le(p) : vis_rd_u32_be(p);
}

/* Parse EXIF APP1 Orientation tag (0x0112, values 1..8); returns 1 on absent/invalid. */
static int jpg_parse_exif_orientation(const uint8_t *sp, size_t sdata) {
    if (sdata < 14u || memcmp(sp, "Exif\0\0", 6) != 0) return 1;
    const uint8_t *tp = sp + 6u;
    size_t tlen = sdata - 6u;
    bool le = (tp[0] == 'I' && tp[1] == 'I');
    bool be = (tp[0] == 'M' && tp[1] == 'M');
    if (!le && !be) return 1;
    if (jpg_rd16_end(tp + 2u, le) != 42u) return 1;
    uint32_t ifd0 = jpg_rd32_end(tp + 4u, le);
    if ((uint64_t)ifd0 + 2ULL > (uint64_t)tlen) return 1;
    uint16_t nent = jpg_rd16_end(tp + ifd0, le);
    for (uint32_t e = 0u; e < (uint32_t)nent; e++) {
        uint64_t eoff = (uint64_t)ifd0 + 2ULL + (uint64_t)e * 12ULL;
        if (eoff + 12ULL > (uint64_t)tlen) break;
        const uint8_t *ent = tp + (size_t)eoff;
        uint16_t tag  = jpg_rd16_end(ent, le);
        uint16_t type = jpg_rd16_end(ent + 2u, le);
        uint32_t cnt  = jpg_rd32_end(ent + 4u, le);
        if (tag == 0x0112u && type == 3u && cnt >= 1u) {
            uint16_t ori = jpg_rd16_end(ent + 8u, le);
            if (ori >= 1u && ori <= 8u) return (int)ori;
        }
    }
    return 1;
}

static bool jpg_apply_exif_orient(uint8_t **io_rgb, uint32_t *io_w, uint32_t *io_h, int ori) {
    if (ori <= 1 || ori > 8 || !io_rgb || !*io_rgb) return true;
    const uint32_t w = *io_w, h = *io_h;
    const uint32_t ow = (ori >= 5) ? h : w;
    const uint32_t oh = (ori >= 5) ? w : h;
    uint8_t *dst = (uint8_t *)malloc((size_t)ow * (size_t)oh * 3u);
    if (!dst) return false;
    const uint8_t *src = *io_rgb;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint32_t dx = x, dy = y;
            switch (ori) {
                case 2: dx = w - 1u - x; dy = y;          break;
                case 3: dx = w - 1u - x; dy = h - 1u - y; break;
                case 4: dx = x;          dy = h - 1u - y; break;
                case 5: dx = y;          dy = x;          break;
                case 6: dx = h - 1u - y; dy = x;          break;
                case 7: dx = h - 1u - y; dy = w - 1u - x; break;
                case 8: dx = y;          dy = w - 1u - x; break;
                default: break;
            }
            const uint8_t *sp = src + ((size_t)y * w + x) * 3u;
            uint8_t       *dp = dst + ((size_t)dy * ow + dx) * 3u;
            dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
        }
    }
    free(*io_rgb);
    *io_rgb = dst;
    *io_w   = ow;
    *io_h   = oh;
    return true;
}

static float          g_jpg_ctab[8][8];
static pthread_once_t g_jpg_idct_once = PTHREAD_ONCE_INIT;

static void jpg_idct_init(void) {
    const double pi = 3.14159265358979323846;
    for (int u = 0; u < 8; u++) {
        double alpha = (u == 0) ? 0.35355339059327376 : 0.5;
        for (int x = 0; x < 8; x++) {
            g_jpg_ctab[u][x] = (float)(alpha * cos(((2.0 * x + 1.0) * u * pi) / 16.0));
        }
    }
}

static void jpg_idct8x8(const float blk[64], uint8_t out[64]) {
    pthread_once(&g_jpg_idct_once, jpg_idct_init);
    float tmp[64];
    for (int r = 0; r < 8; r++) {
        for (int x = 0; x < 8; x++) {
            float s = 0.0f;
            for (int u = 0; u < 8; u++) s += blk[r * 8 + u] * g_jpg_ctab[u][x];
            tmp[r * 8 + x] = s;
        }
    }
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            float s = 0.0f;
            for (int v = 0; v < 8; v++) s += tmp[v * 8 + x] * g_jpg_ctab[v][y];
            out[y * 8 + x] = vis_clamp_u8((int)lrintf(s + 128.0f));
        }
    }
}

/* Exact ITU-T T.81 / libjpeg fancy bilinear (3:1 / 9:3:3:1) sample fetch for 1x or 2x axis */
static inline int jpg_sample_plane(const uint8_t *pl, uint32_t pw_stride,
                                   uint32_t img_cw, uint32_t img_ch,
                                   uint32_t x, uint32_t y,
                                   uint32_t hs, uint32_t vs,
                                   uint32_t max_h, uint32_t max_v) {
    if (hs == max_h && vs == max_v) {
        return (int)pl[(size_t)y * pw_stride + x];
    }
    if (hs < max_h && vs == max_v) {
        /* 4:2:2 horizontal 2x fancy 3:1 upsample */
        uint32_t cx = x >> 1;
        uint32_t cx2 = (x & 1u) ? ((cx + 1u < img_cw) ? (cx + 1u) : cx)
                                : ((cx > 0u) ? (cx - 1u) : 0u);
        const uint8_t *row = pl + (size_t)y * pw_stride;
        return (3 * (int)row[cx] + (int)row[cx2] + ((x & 1u) ? 2 : 1)) >> 2;
    }
    if (hs == max_h && vs < max_v) {
        /* 4:4:0 vertical 2x fancy 3:1 upsample */
        uint32_t cy = y >> 1;
        uint32_t cy2 = (y & 1u) ? ((cy + 1u < img_ch) ? (cy + 1u) : cy)
                                : ((cy > 0u) ? (cy - 1u) : 0u);
        int a = (int)pl[(size_t)cy * pw_stride + x];
        int b = (int)pl[(size_t)cy2 * pw_stride + x];
        return (3 * a + b + ((y & 1u) ? 2 : 1)) >> 2;
    }
    /* 4:2:0 2D fancy 9:3:3:1 triangle upsample across MCU boundaries */
    uint32_t cx  = x >> 1, cy = y >> 1;
    uint32_t cx2 = (x & 1u) ? ((cx + 1u < img_cw) ? (cx + 1u) : cx)
                            : ((cx > 0u) ? (cx - 1u) : 0u);
    uint32_t cy2 = (y & 1u) ? ((cy + 1u < img_ch) ? (cy + 1u) : cy)
                            : ((cy > 0u) ? (cy - 1u) : 0u);
    const uint8_t *r0 = pl + (size_t)cy  * pw_stride;
    const uint8_t *r1 = pl + (size_t)cy2 * pw_stride;
    int col0 = 3 * (int)r0[cx]  + (int)r1[cx];
    int col1 = 3 * (int)r0[cx2] + (int)r1[cx2];
    return (3 * col0 + col1 + ((x & 1u) ? 8 : 7)) >> 4;
}

static bool jpg_consume_rst(jpg_br_t *br) {
    br->nbits = 0;
    br->bits  = 0u;
    br->hit_marker = false;
    if (br->pos >= br->len || br->src[br->pos] != 0xFFu) return false;
    while (br->pos < br->len && br->src[br->pos] == 0xFFu) br->pos++;
    if (br->pos >= br->len || br->src[br->pos] < 0xD0u || br->src[br->pos] > 0xD7u) return false;
    br->pos++;
    return true;
}

static bool jpg_dec_prog_ac_first(jpg_br_t *br, const jpg_huff_t *ac, int16_t *cb,
                                  int Ss, int Se, int Al, int *eobrun) {
    if (*eobrun > 0) {
        (*eobrun)--;
        return true;
    }
    for (int k = Ss; k <= Se; ) {
        int rs = jpg_huff_dec(br, ac);
        if (br->err) return false;
        int r = rs >> 4, s = rs & 0x0F;
        if (s == 0) {
            if (r == 15) {
                k += 16;
                continue;
            }
            int run = 1 << r;
            if (r > 0) {
                run += jpg_get_bits(br, r);
                if (br->err) return false;
            }
            *eobrun = run - 1;
            return true;
        }
        if (s > 11) return false;
        k += r;
        if (k > Se) return false;
        int v = jpg_extend(jpg_get_bits(br, s), s);
        if (br->err) return false;
        cb[k] = (int16_t)(v * (1 << Al));
        k++;
    }
    return true;
}

static bool jpg_dec_prog_ac_refine(jpg_br_t *br, const jpg_huff_t *ac, int16_t *cb,
                                   int Ss, int Se, int Al, int *eobrun) {
    const int p1 = 1 << Al;
    const int m1 = -p1;
    int k = Ss;
    if (*eobrun == 0) {
        while (k <= Se) {
            int rs = jpg_huff_dec(br, ac);
            if (br->err) return false;
            int r = rs >> 4, s = rs & 0x0F;
            int nz_val = 0;
            if (s == 1) {
                int bit = jpg_get_bits(br, 1);
                if (br->err) return false;
                nz_val = bit ? p1 : m1;
            } else if (s == 0) {
                if (r < 15) {
                    int run = 1 << r;
                    if (r > 0) {
                        run += jpg_get_bits(br, r);
                        if (br->err) return false;
                    }
                    *eobrun = run;
                    break;
                }
                /* r == 15: ZRL skips 16 zero coefficients while refining nonzeros */
            } else {
                return false;
            }
            bool placed = false;
            while (k <= Se) {
                if (cb[k] != 0) {
                    int bit = jpg_get_bits(br, 1);
                    if (br->err) return false;
                    if (bit && (cb[k] & p1) == 0) {
                        cb[k] = (int16_t)(cb[k] + ((cb[k] > 0) ? p1 : m1));
                    }
                } else {
                    if (r == 0) {
                        if (nz_val != 0) cb[k] = (int16_t)nz_val;
                        k++;
                        placed = true;
                        break;
                    }
                    r--;
                }
                k++;
            }
            if (nz_val != 0 && !placed) return false;
        }
    }
    if (*eobrun > 0) {
        for (; k <= Se; k++) {
            if (cb[k] != 0) {
                int bit = jpg_get_bits(br, 1);
                if (br->err) return false;
                if (bit && (cb[k] & p1) == 0) {
                    cb[k] = (int16_t)(cb[k] + ((cb[k] > 0) ? p1 : m1));
                }
            }
        }
        (*eobrun)--;
    }
    return true;
}

static int decode_jpeg(const uint8_t *buf, size_t len, q4_vis_image_t *out) {
    static const uint8_t k_zz[64] = {
         0, 1, 8,16, 9, 2, 3,10,17,24,32,25,18,11, 4, 5,
        12,19,26,33,40,48,41,34,27,20,13, 6, 7,14,21,28,
        35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,
        58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63
    };
    if (len < 4u || buf[0] != 0xFFu || buf[1] != 0xD8u) return -1;
    uint16_t qt[4][64]; bool qt_ok[4] = {false,false,false,false};
    jpg_huff_t dc_h[4], ac_h[4];
    memset(dc_h, 0, sizeof(dc_h));
    memset(ac_h, 0, sizeof(ac_h));
    uint32_t w = 0, h = 0, ncomp = 0, restart_int = 0;
    struct { uint8_t id, hs, vs, tq, td, ta; int dc; } comp[4];
    memset(comp, 0, sizeof(comp));
    bool have_sof = false;
    bool is_progressive = false;
    bool adobe_app14 = false;
    uint8_t adobe_transform = 0u;
    int exif_orient = 1;

    uint32_t max_h = 1u, max_v = 1u;
    uint32_t n_mcux = 0u, n_mcuy = 0u;
    uint32_t blk_w[4] = {0}, blk_h[4] = {0};
    uint32_t cp_w[4] = {0}, cp_h[4] = {0};
    uint32_t img_cw[4] = {0}, img_ch[4] = {0};
    int16_t *coeffs[4] = {NULL, NULL, NULL, NULL};
    bool comp_seen_any[4] = {false, false, false, false};
    uint32_t n_scans = 0u;
    int rc = -1;
    size_t pos = 2u;

    while (pos + 2u <= len) {
        while (pos < len && buf[pos] != 0xFFu) pos++;
        while (pos < len && buf[pos] == 0xFFu) pos++;
        if (pos >= len) break;
        uint8_t m = buf[pos++];
        if (m == 0xD9u) { /* EOI */
            break;
        }
        if (m == 0x01u || (m >= 0xD0u && m <= 0xD7u)) continue;
        if (pos + 2u > len) goto cleanup;
        uint16_t slen = vis_rd_u16_be(buf + pos);
        if (slen < 2u || pos + slen > len) goto cleanup;
        const uint8_t *sp = buf + pos + 2u;
        size_t sdata = slen - 2u;
        pos += slen;

        if (m == 0xE1u) { /* APP1 (EXIF Orientation) */
            int ori = jpg_parse_exif_orientation(sp, sdata);
            if (ori != 1) exif_orient = ori;
        } else if (m == 0xEEu && sdata >= 12u && memcmp(sp, "Adobe", 5) == 0) { /* APP14 */
            adobe_app14 = true;
            adobe_transform = sp[11];
        } else if (m == 0xDBu) { /* DQT */
            size_t p = 0u;
            while (p < sdata) {
                uint8_t pq = sp[p] >> 4, tq = sp[p] & 0x0Fu; p++;
                if (tq >= 4u) goto cleanup;
                if (pq == 0u) {
                    if (p + 64u > sdata) goto cleanup;
                    for (int i = 0; i < 64; i++) qt[tq][i] = sp[p++];
                } else if (pq == 1u) {
                    if (p + 128u > sdata) goto cleanup;
                    for (int i = 0; i < 64; i++) { qt[tq][i] = vis_rd_u16_be(sp + p); p += 2u; }
                } else goto cleanup;
                qt_ok[tq] = true;
            }
        } else if (m == 0xC4u) { /* DHT */
            size_t p = 0u;
            while (p < sdata) {
                if (p + 17u > sdata) goto cleanup;
                uint8_t tc = sp[p] >> 4, th = sp[p] & 0x0Fu; p++;
                if (tc > 1u || th >= 4u) goto cleanup;
                jpg_huff_t *ht = tc ? &ac_h[th] : &dc_h[th];
                memset(ht, 0, sizeof(*ht));
                int tot = 0;
                int code_space = 0;
                for (int l = 1; l <= 16; l++) {
                    ht->count[l] = sp[p++];
                    if (ht->count[l]) ht->max_len = l;
                    tot += ht->count[l];
                    /* #95: Kraft inequality validation rejects oversubscribed Huffman trees */
                    code_space = (code_space << 1) + (int)ht->count[l];
                    if (code_space > (1 << l)) goto cleanup;
                }
                if (tot > 256 || p + (size_t)tot > sdata) goto cleanup;
                memcpy(ht->sym, sp + p, (size_t)tot);
                p += (size_t)tot;
                ht->valid = true;
            }
        } else if (m == 0xDDu && sdata == 2u) { /* DRI */
            restart_int = vis_rd_u16_be(sp);
        } else if (m == 0xC0u || m == 0xC1u || m == 0xC2u) { /* SOF0 / SOF1 / SOF2 (Progressive) */
            if (have_sof || sdata < 6u || sp[0] != 8u) goto cleanup;
            is_progressive = (m == 0xC2u);
            h = vis_rd_u16_be(sp + 1u);
            w = vis_rd_u16_be(sp + 3u);
            ncomp = sp[5];
            if ((ncomp != 1u && ncomp != 3u && ncomp != 4u) ||
                sdata != 6u + ncomp * 3u || !vis_dims_valid(w, h)) goto cleanup;
            max_h = 1u; max_v = 1u;
            for (uint32_t c = 0; c < ncomp; c++) {
                comp[c].id = sp[6u + 3u*c];
                comp[c].hs = sp[6u + 3u*c + 1u] >> 4;
                comp[c].vs = sp[6u + 3u*c + 1u] & 0x0Fu;
                comp[c].tq = sp[6u + 3u*c + 2u];
                if (comp[c].hs == 0u || comp[c].hs > 2u || comp[c].vs == 0u || comp[c].vs > 2u || comp[c].tq >= 4u) {
                    goto cleanup;
                }
                /* #95/#106: Reject duplicate component IDs in SOF */
                for (uint32_t j = 0; j < c; j++) {
                    if (comp[j].id == comp[c].id) goto cleanup;
                }
            }
            if (ncomp == 1u) { comp[0].hs = 1u; comp[0].vs = 1u; } /* ITU-T T.81 A.2.2 non-interleaved */
            for (uint32_t c = 0; c < ncomp; c++) {
                if (comp[c].hs > max_h) max_h = comp[c].hs;
                if (comp[c].vs > max_v) max_v = comp[c].vs;
            }
            uint32_t mcu_w = max_h * 8u, mcu_h = max_v * 8u;
            n_mcux = (w + mcu_w - 1u) / mcu_w;
            n_mcuy = (h + mcu_h - 1u) / mcu_h;
            uint64_t total_coeff_bytes = 0ULL;
            for (uint32_t c = 0; c < ncomp; c++) {
                blk_w[c]  = n_mcux * comp[c].hs;
                blk_h[c]  = n_mcuy * comp[c].vs;
                cp_w[c]   = blk_w[c] * 8u;
                cp_h[c]   = blk_h[c] * 8u;
                img_cw[c] = (w * comp[c].hs + max_h - 1u) / max_h;
                img_ch[c] = (h * comp[c].vs + max_v - 1u) / max_v;
                uint64_t nblk = (uint64_t)blk_w[c] * (uint64_t)blk_h[c];
                if (nblk == 0ULL || nblk > (128ULL * 1024ULL * 1024ULL) / (64ULL * sizeof(int16_t))) {
                    goto cleanup;
                }
                total_coeff_bytes += nblk * 64ULL * sizeof(int16_t);
            }
            if (total_coeff_bytes > 128ULL * 1024ULL * 1024ULL) goto cleanup;
            have_sof = true;
        } else if (m >= 0xC3u && m <= 0xCFu && m != 0xC4u && m != 0xCCu) {
            goto cleanup; /* lossless / arithmetic unsupported -> clean error */
        } else if (m == 0xDAu) { /* SOS */
            if (!have_sof || sdata < 4u) goto cleanup;
            uint8_t ns = sp[0];
            if (ns == 0u || ns > ncomp || sdata != 1u + (size_t)ns * 2u + 3u) goto cleanup;
            uint32_t scan_order[4] = { 0u, 1u, 2u, 3u };
            bool seen_in_scan[4]   = { false, false, false, false };
            for (uint32_t s = 0; s < ns; s++) {
                uint8_t cs = sp[1u + 2u*s];
                uint8_t td = sp[1u + 2u*s + 1u] >> 4;
                uint8_t ta = sp[1u + 2u*s + 1u] & 0x0Fu;
                if (td >= 4u || ta >= 4u) goto cleanup;
                bool found = false;
                for (uint32_t c = 0; c < ncomp; c++) {
                    if (comp[c].id == cs) {
                        /* #95/#106: Reject duplicate component IDs in SOS */
                        if (seen_in_scan[c]) goto cleanup;
                        seen_in_scan[c] = true;
                        comp_seen_any[c] = true;
                        comp[c].td = td; comp[c].ta = ta;
                        scan_order[s] = c;
                        found = true; break;
                    }
                }
                if (!found) goto cleanup;
            }
            int Ss = (int)sp[1u + 2u*ns];
            int Se = (int)sp[2u + 2u*ns];
            int Ah = (int)(sp[3u + 2u*ns] >> 4);
            int Al = (int)(sp[3u + 2u*ns] & 0x0Fu);
            if (Ss > Se || Se >= 64 || Ah > 13 || Al > 13) goto cleanup;
            if (!is_progressive) {
                if (Ss != 0 || Se != 63 || Ah != 0 || Al != 0) goto cleanup;
                for (uint32_t s = 0; s < ns; s++) {
                    uint32_t c = scan_order[s];
                    if (!dc_h[comp[c].td].valid || !ac_h[comp[c].ta].valid) goto cleanup;
                }
            } else {
                if (Ss == 0 && Se != 0) goto cleanup;
                if (Ss > 0 && ns != 1u) goto cleanup; /* ITU-T T.81 G.1.1.1.1: AC scans non-interleaved */
                if (Ah != 0 && Ah != Al + 1) goto cleanup;
                for (uint32_t s = 0; s < ns; s++) {
                    uint32_t c = scan_order[s];
                    if (Ss == 0) {
                        if (Ah == 0 && !dc_h[comp[c].td].valid) goto cleanup;
                    } else {
                        if (!ac_h[comp[c].ta].valid) goto cleanup;
                    }
                }
            }

            /* Allocate zero-initialized coefficient planes on first SOS */
            if (!coeffs[0]) {
                for (uint32_t c = 0; c < ncomp; c++) {
                    size_t nblk = (size_t)blk_w[c] * (size_t)blk_h[c];
                    coeffs[c] = (int16_t *)calloc(nblk * 64u, sizeof(int16_t));
                    if (!coeffs[c]) goto cleanup;
                }
            }

            for (uint32_t c = 0; c < ncomp; c++) comp[c].dc = 0;
            jpg_br_t br = { buf, len, pos, 0u, 0, false, false };
            uint32_t mcu_cnt = 0u;
            int eobrun = 0;
            bool ok = true;

            if (ns == 1u) {
                uint32_t c = scan_order[0];
                uint32_t sbx = (img_cw[c] + 7u) / 8u;
                uint32_t sby = (img_ch[c] + 7u) / 8u;
                if (sbx > blk_w[c]) sbx = blk_w[c];
                if (sby > blk_h[c]) sby = blk_h[c];
                for (uint32_t by = 0; by < sby && ok; by++) {
                    for (uint32_t bx = 0; bx < sbx && ok; bx++) {
                        if (restart_int > 0u && mcu_cnt > 0u && (mcu_cnt % restart_int) == 0u) {
                            if (!jpg_consume_rst(&br)) { ok = false; break; }
                            comp[c].dc = 0;
                            eobrun = 0;
                        }
                        int16_t *cb = coeffs[c] + ((size_t)by * blk_w[c] + bx) * 64u;
                        if (!is_progressive) {
                            int t = jpg_huff_dec(&br, &dc_h[comp[c].td]);
                            if (t > 11 || br.err) { ok = false; break; }
                            int diff = jpg_extend(jpg_get_bits(&br, t), t);
                            if (br.err) { ok = false; break; }
                            comp[c].dc += diff;
                            cb[0] = (int16_t)comp[c].dc;
                            for (int k = 1; k < 64; ) {
                                int rs = jpg_huff_dec(&br, &ac_h[comp[c].ta]);
                                if (br.err) { ok = false; break; }
                                int r = rs >> 4, s = rs & 0x0F;
                                if (s == 0) {
                                    if (r == 15) { k += 16; continue; }
                                    break;
                                }
                                if (s > 11) { ok = false; break; }
                                k += r;
                                if (k >= 64) { ok = false; break; }
                                int av = jpg_extend(jpg_get_bits(&br, s), s);
                                if (br.err) { ok = false; break; }
                                cb[k] = (int16_t)av;
                                k++;
                            }
                        } else if (Ss == 0) {
                            if (Ah == 0) {
                                int t = jpg_huff_dec(&br, &dc_h[comp[c].td]);
                                if (t > 11 || br.err) { ok = false; break; }
                                int diff = jpg_extend(jpg_get_bits(&br, t), t);
                                if (br.err) { ok = false; break; }
                                int64_t next_dc = (int64_t)comp[c].dc + (int64_t)diff;
                                if (next_dc < -32768) next_dc = -32768;
                                else if (next_dc > 32767) next_dc = 32767;
                                comp[c].dc = (int)next_dc;
                                cb[0] = (int16_t)((uint32_t)comp[c].dc << Al);
                            } else {
                                int bit = jpg_get_bits(&br, 1);
                                if (br.err) { ok = false; break; }
                                if (bit) cb[0] = (int16_t)(cb[0] + (1 << Al));
                            }
                        } else {
                            if (Ah == 0) {
                                if (!jpg_dec_prog_ac_first(&br, &ac_h[comp[c].ta], cb, Ss, Se, Al, &eobrun)) {
                                    ok = false; break;
                                }
                            } else {
                                if (!jpg_dec_prog_ac_refine(&br, &ac_h[comp[c].ta], cb, Ss, Se, Al, &eobrun)) {
                                    ok = false; break;
                                }
                            }
                        }
                        mcu_cnt++;
                    }
                }
            } else {
                for (uint32_t my = 0; my < n_mcuy && ok; my++) {
                    for (uint32_t mx = 0; mx < n_mcux && ok; mx++) {
                        if (restart_int > 0u && mcu_cnt > 0u && (mcu_cnt % restart_int) == 0u) {
                            if (!jpg_consume_rst(&br)) { ok = false; break; }
                            for (uint32_t c = 0; c < ncomp; c++) comp[c].dc = 0;
                        }
                        for (uint32_t si = 0; si < ns && ok; si++) {
                            uint32_t c = scan_order[si];
                            uint32_t bx0 = mx * comp[c].hs;
                            uint32_t by0 = my * comp[c].vs;
                            for (uint32_t bv = 0; bv < comp[c].vs && ok; bv++) {
                                for (uint32_t bh = 0; bh < comp[c].hs && ok; bh++) {
                                    int16_t *cb = coeffs[c] + ((size_t)(by0 + bv) * blk_w[c] + (bx0 + bh)) * 64u;
                                    if (!is_progressive) {
                                        int t = jpg_huff_dec(&br, &dc_h[comp[c].td]);
                                        if (t > 11 || br.err) { ok = false; break; }
                                        int diff = jpg_extend(jpg_get_bits(&br, t), t);
                                        if (br.err) { ok = false; break; }
                                        comp[c].dc += diff;
                                        cb[0] = (int16_t)comp[c].dc;
                                        for (int k = 1; k < 64; ) {
                                            int rs = jpg_huff_dec(&br, &ac_h[comp[c].ta]);
                                            if (br.err) { ok = false; break; }
                                            int r = rs >> 4, s = rs & 0x0F;
                                            if (s == 0) {
                                                if (r == 15) { k += 16; continue; }
                                                break;
                                            }
                                            if (s > 11) { ok = false; break; }
                                            k += r;
                                            if (k >= 64) { ok = false; break; }
                                            int av = jpg_extend(jpg_get_bits(&br, s), s);
                                            if (br.err) { ok = false; break; }
                                            cb[k] = (int16_t)av;
                                            k++;
                                        }
                                    } else {
                                        /* Interleaved progressive scan is strictly DC (Ss==0, Se==0) */
                                        if (Ah == 0) {
                                            int t = jpg_huff_dec(&br, &dc_h[comp[c].td]);
                                            if (t > 11 || br.err) { ok = false; break; }
                                            int diff = jpg_extend(jpg_get_bits(&br, t), t);
                                            if (br.err) { ok = false; break; }
                                            int64_t next_dc = (int64_t)comp[c].dc + (int64_t)diff;
                                            if (next_dc < -32768) next_dc = -32768;
                                            else if (next_dc > 32767) next_dc = 32767;
                                            comp[c].dc = (int)next_dc;
                                            cb[0] = (int16_t)((uint32_t)comp[c].dc << Al);
                                        } else {
                                            int bit = jpg_get_bits(&br, 1);
                                            if (br.err) { ok = false; break; }
                                            if (bit) cb[0] = (int16_t)(cb[0] + (1 << Al));
                                        }
                                    }
                                }
                            }
                        }
                        mcu_cnt++;
                    }
                }
            }
            if (!ok) goto cleanup;
            n_scans++;
            pos = br.pos;
            if (!is_progressive) {
                bool all_seen = true;
                for (uint32_t c = 0; c < ncomp; c++) {
                    if (!comp_seen_any[c]) all_seen = false;
                }
                if (all_seen) break;
            }
        }
    }

    if (!have_sof || n_scans == 0u || !coeffs[0]) goto cleanup;
    for (uint32_t c = 0; c < ncomp; c++) {
        if (!comp_seen_any[c] || !qt_ok[comp[c].tq]) goto cleanup;
    }

    /* Dequantize + 8x8 IDCT into zero-initialized component planes (#95/#106 calloc defense-in-depth) */
    uint8_t *cplane[4] = { NULL, NULL, NULL, NULL };
    for (uint32_t c = 0; c < ncomp; c++) {
        cplane[c] = (uint8_t *)calloc((size_t)cp_w[c] * (size_t)cp_h[c], 1u);
        if (!cplane[c]) {
            for (uint32_t k = 0; k < c; k++) free(cplane[k]);
            goto cleanup;
        }
        for (uint32_t by = 0; by < blk_h[c]; by++) {
            for (uint32_t bx = 0; bx < blk_w[c]; bx++) {
                const int16_t *cb = coeffs[c] + ((size_t)by * blk_w[c] + bx) * 64u;
                float blk[64];
                for (int k = 0; k < 64; k++) {
                    blk[k_zz[k]] = (float)cb[k] * (float)qt[comp[c].tq][k];
                }
                uint8_t b8[64];
                jpg_idct8x8(blk, b8);
                uint32_t px0 = bx * 8u, py0 = by * 8u;
                for (uint32_t y = 0; y < 8u; y++) {
                    memcpy(cplane[c] + (size_t)(py0 + y) * cp_w[c] + px0, b8 + y * 8u, 8u);
                }
            }
        }
    }

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) {
        for (uint32_t c = 0; c < ncomp; c++) free(cplane[c]);
        goto cleanup;
    }
    bool is_rgb_ids = (ncomp == 3u &&
                       ((comp[0].id == 'R' && comp[1].id == 'G' && comp[2].id == 'B') ||
                        (adobe_app14 && adobe_transform == 0u)));
    for (uint32_t y = 0; y < h; y++) {
        uint8_t *dp = rgb + (size_t)y * w * 3u;
        if (ncomp == 1u) {
            const uint8_t *yr = cplane[0] + (size_t)y * cp_w[0];
            for (uint32_t x = 0; x < w; x++) dp[3u*x] = dp[3u*x+1u] = dp[3u*x+2u] = yr[x];
        } else if (ncomp == 4u) {
            for (uint32_t x = 0; x < w; x++) {
                int s0 = jpg_sample_plane(cplane[0], cp_w[0], img_cw[0], img_ch[0], x, y, comp[0].hs, comp[0].vs, max_h, max_v);
                int s1 = jpg_sample_plane(cplane[1], cp_w[1], img_cw[1], img_ch[1], x, y, comp[1].hs, comp[1].vs, max_h, max_v);
                int s2 = jpg_sample_plane(cplane[2], cp_w[2], img_cw[2], img_ch[2], x, y, comp[2].hs, comp[2].vs, max_h, max_v);
                int s3 = jpg_sample_plane(cplane[3], cp_w[3], img_cw[3], img_ch[3], x, y, comp[3].hs, comp[3].vs, max_h, max_v);
                int c_inv, m_inv, y_inv, k_inv;
                if (adobe_app14 && adobe_transform == 2u) {
                    /* Adobe YCCK: YCbCr -> inverted CMY, K is inverted */
                    float Y  = (float)s0;
                    float Cb = (float)s1 - 128.0f;
                    float Cr = (float)s2 - 128.0f;
                    c_inv = vis_clamp_u8((int)lrintf(Y + 1.402f * Cr));
                    m_inv = vis_clamp_u8((int)lrintf(Y - 0.344136f * Cb - 0.714136f * Cr));
                    y_inv = vis_clamp_u8((int)lrintf(Y + 1.772f * Cb));
                    k_inv = s3;
                } else if (adobe_app14) {
                    /* Adobe APP14 transform=0: inverted CMYK */
                    c_inv = s0; m_inv = s1; y_inv = s2; k_inv = s3;
                } else {
                    /* Standard non-Adobe CMYK */
                    c_inv = 255 - s0; m_inv = 255 - s1; y_inv = 255 - s2; k_inv = 255 - s3;
                }
                dp[3u*x + 0u] = (uint8_t)((c_inv * k_inv + 127) / 255);
                dp[3u*x + 1u] = (uint8_t)((m_inv * k_inv + 127) / 255);
                dp[3u*x + 2u] = (uint8_t)((y_inv * k_inv + 127) / 255);
            }
        } else if (is_rgb_ids) {
            for (uint32_t x = 0; x < w; x++) {
                dp[3u*x + 0u] = (uint8_t)jpg_sample_plane(cplane[0], cp_w[0], img_cw[0], img_ch[0], x, y, comp[0].hs, comp[0].vs, max_h, max_v);
                dp[3u*x + 1u] = (uint8_t)jpg_sample_plane(cplane[1], cp_w[1], img_cw[1], img_ch[1], x, y, comp[1].hs, comp[1].vs, max_h, max_v);
                dp[3u*x + 2u] = (uint8_t)jpg_sample_plane(cplane[2], cp_w[2], img_cw[2], img_ch[2], x, y, comp[2].hs, comp[2].vs, max_h, max_v);
            }
        } else {
            for (uint32_t x = 0; x < w; x++) {
                float Y  = (float)jpg_sample_plane(cplane[0], cp_w[0], img_cw[0], img_ch[0], x, y, comp[0].hs, comp[0].vs, max_h, max_v);
                float Cb = (float)jpg_sample_plane(cplane[1], cp_w[1], img_cw[1], img_ch[1], x, y, comp[1].hs, comp[1].vs, max_h, max_v) - 128.0f;
                float Cr = (float)jpg_sample_plane(cplane[2], cp_w[2], img_cw[2], img_ch[2], x, y, comp[2].hs, comp[2].vs, max_h, max_v) - 128.0f;
                dp[3u*x + 0u] = vis_clamp_u8((int)lrintf(Y + 1.402f * Cr));
                dp[3u*x + 1u] = vis_clamp_u8((int)lrintf(Y - 0.344136f * Cb - 0.714136f * Cr));
                dp[3u*x + 2u] = vis_clamp_u8((int)lrintf(Y + 1.772f * Cb));
            }
        }
    }
    for (uint32_t c = 0; c < ncomp; c++) free(cplane[c]);
    if (!jpg_apply_exif_orient(&rgb, &w, &h, exif_orient)) {
        free(rgb);
        goto cleanup;
    }
    out->rgb = rgb; out->w = w; out->h = h;
    rc = 0;

cleanup:
    for (uint32_t c = 0; c < 4u; c++) free(coeffs[c]);
    return rc;
}

/* ============================================================================
 * 4b. WebP Decoder (runtime dlopen libwebp / Android AImageDecoder, 0 DT_NEEDED)
 * ========================================================================== */

static int decode_webp(const uint8_t *buf, size_t len, q4_vis_image_t *out) {
    if (!buf || len < 16u || memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8u, "WEBP", 4) != 0) {
        return -1;
    }
    /* Path A: Runtime dlopen of system libwebp (0 new DT_NEEDED) */
    typedef int      (*webp_info_fn)(const uint8_t *, size_t, int *, int *);
    typedef uint8_t *(*webp_dec_rgba_fn)(const uint8_t *, size_t, int *, int *);
    typedef void     (*webp_free_fn)(void *);
    static const char *const kLibs[3] = { "libwebp.so.7", "libwebp.so.6", "libwebp.so" };
    void *dl = NULL;
    for (size_t i = 0; i < 3u && !dl; i++) {
        dl = dlopen(kLibs[i], RTLD_NOW | RTLD_LOCAL);
    }
    if (dl) {
        webp_info_fn     fn_info = (webp_info_fn)(uintptr_t)dlsym(dl, "WebPGetInfo");
        webp_dec_rgba_fn fn_dec  = (webp_dec_rgba_fn)(uintptr_t)dlsym(dl, "WebPDecodeRGBA");
        webp_free_fn     fn_free = (webp_free_fn)(uintptr_t)dlsym(dl, "WebPFree");
        int iw = 0, ih = 0;
        if (fn_info && fn_dec && fn_info(buf, len, &iw, &ih) &&
            iw > 0 && ih > 0 && vis_dims_valid((uint32_t)iw, (uint32_t)ih)) {
            uint8_t *rgba = fn_dec(buf, len, &iw, &ih);
            if (rgba && iw > 0 && ih > 0 && vis_dims_valid((uint32_t)iw, (uint32_t)ih)) {
                size_t npix = (size_t)iw * (size_t)ih;
                uint8_t *rgb = (uint8_t *)malloc(npix * 3u);
                if (rgb) {
                    for (size_t i = 0; i < npix; i++) {
                        uint8_t a = rgba[4u*i + 3u];
                        rgb[3u*i + 0u] = png_blend_white(rgba[4u*i + 0u], a);
                        rgb[3u*i + 1u] = png_blend_white(rgba[4u*i + 1u], a);
                        rgb[3u*i + 2u] = png_blend_white(rgba[4u*i + 2u], a);
                    }
                    if (fn_free) fn_free(rgba); else free(rgba);
                    dlclose(dl);
                    out->rgb = rgb; out->w = (uint32_t)iw; out->h = (uint32_t)ih;
                    return 0;
                }
            }
            if (rgba) { if (fn_free) fn_free(rgba); else free(rgba); }
        }
        dlclose(dl);
    }
#if defined(__ANDROID__)
    /* Path B (Android API 30+): Runtime dlopen of libjnigraphics.so AImageDecoder */
    {
        typedef struct AImageDecoder AImageDecoder;
        typedef struct AImageDecoderHeaderInfo AImageDecoderHeaderInfo;
        typedef int     (*aid_create_fn)(const void *, size_t, AImageDecoder **);
        typedef void    (*aid_delete_fn)(AImageDecoder *);
        typedef const AImageDecoderHeaderInfo *(*aid_hdr_fn)(const AImageDecoder *);
        typedef int32_t (*aid_dim_fn)(const AImageDecoderHeaderInfo *);
        typedef int     (*aid_fmt_fn)(AImageDecoder *, int32_t);
        typedef size_t  (*aid_stride_fn)(AImageDecoder *);
        typedef int     (*aid_decode_fn)(AImageDecoder *, void *, size_t, size_t);
        void *jg = dlopen("libjnigraphics.so", RTLD_NOW | RTLD_LOCAL);
        if (jg) {
            aid_create_fn f_create = (aid_create_fn)(uintptr_t)dlsym(jg, "AImageDecoder_createFromBuffer");
            aid_delete_fn f_delete = (aid_delete_fn)(uintptr_t)dlsym(jg, "AImageDecoder_delete");
            aid_hdr_fn    f_hdr    = (aid_hdr_fn)(uintptr_t)dlsym(jg, "AImageDecoder_getHeaderInfo");
            aid_dim_fn    f_w      = (aid_dim_fn)(uintptr_t)dlsym(jg, "AImageDecoderHeaderInfo_getWidth");
            aid_dim_fn    f_h      = (aid_dim_fn)(uintptr_t)dlsym(jg, "AImageDecoderHeaderInfo_getHeight");
            aid_fmt_fn    f_fmt    = (aid_fmt_fn)(uintptr_t)dlsym(jg, "AImageDecoder_setAndroidBitmapFormat");
            aid_stride_fn f_stride = (aid_stride_fn)(uintptr_t)dlsym(jg, "AImageDecoder_getMinimumStride");
            aid_decode_fn f_dec    = (aid_decode_fn)(uintptr_t)dlsym(jg, "AImageDecoder_decodeImage");
            if (f_create && f_delete && f_hdr && f_w && f_h && f_fmt && f_stride && f_dec) {
                AImageDecoder *dec = NULL;
                if (f_create(buf, len, &dec) == 0 && dec) {
                    const AImageDecoderHeaderInfo *hi = f_hdr(dec);
                    int32_t iw = hi ? f_w(hi) : 0, ih = hi ? f_h(hi) : 0;
                    if (iw > 0 && ih > 0 && vis_dims_valid((uint32_t)iw, (uint32_t)ih) &&
                        f_fmt(dec, 1 /* ANDROID_BITMAP_FORMAT_RGBA_8888 */) == 0) {
                        size_t stride = f_stride(dec);
                        size_t rsz = stride * (size_t)ih;
                        uint8_t *rgba = (uint8_t *)malloc(rsz);
                        if (rgba && f_dec(dec, rgba, stride, rsz) == 0) {
                            uint8_t *rgb = (uint8_t *)malloc((size_t)iw * (size_t)ih * 3u);
                            if (rgb) {
                                for (uint32_t y = 0; y < (uint32_t)ih; y++) {
                                    const uint8_t *sr = rgba + (size_t)y * stride;
                                    uint8_t       *dr = rgb  + (size_t)y * (size_t)iw * 3u;
                                    for (uint32_t x = 0; x < (uint32_t)iw; x++) {
                                        uint8_t a = sr[4u*x + 3u];
                                        dr[3u*x + 0u] = png_blend_white(sr[4u*x + 0u], a);
                                        dr[3u*x + 1u] = png_blend_white(sr[4u*x + 1u], a);
                                        dr[3u*x + 2u] = png_blend_white(sr[4u*x + 2u], a);
                                    }
                                }
                                free(rgba);
                                f_delete(dec);
                                dlclose(jg);
                                out->rgb = rgb; out->w = (uint32_t)iw; out->h = (uint32_t)ih;
                                return 0;
                            }
                        }
                        free(rgba);
                    }
                    f_delete(dec);
                }
            }
            dlclose(jg);
        }
    }
#endif
    return -1;
}

/* ============================================================================
 * 5. Clean-Room BMP & PPM/PGM Decoders
 * ========================================================================== */

static int decode_bmp(const uint8_t *buf, size_t len, q4_vis_image_t *out) {
    if (len < 54u || buf[0] != 'B' || buf[1] != 'M') return -1;
    uint32_t pix_off = vis_rd_u32_le(buf + 10u);
    uint32_t dib_sz  = vis_rd_u32_le(buf + 14u);
    /* #123: Widen header math to uint64_t so dib_sz=0xFFFFFFF8 cannot wrap 14u+dib_sz! */
    uint64_t hdr_end = 14ULL + (uint64_t)dib_sz;
    if (dib_sz < 40u || hdr_end > (uint64_t)len ||
        (uint64_t)pix_off >= (uint64_t)len || (uint64_t)pix_off < hdr_end) return -1;
    int32_t sw = (int32_t)vis_rd_u32_le(buf + 18u);
    int32_t sh = (int32_t)vis_rd_u32_le(buf + 22u);
    uint16_t bpp = vis_rd_u16_le(buf + 28u);
    uint32_t comp = vis_rd_u32_le(buf + 30u);
    /* #123: Reject INT32_MIN before negation to prevent signed integer overflow UB. */
    if (sw <= 0 || sh == 0 || sh == INT32_MIN) return -1;
    bool top_down = (sh < 0);
    uint32_t w = (uint32_t)sw;
    uint32_t h = top_down ? (0u - (uint32_t)sh) : (uint32_t)sh;
    if (!vis_dims_valid(w, h)) return -1;
    if (comp != 0u && !(comp == 3u && bpp == 32u)) return -1;
    if (bpp != 8u && bpp != 24u && bpp != 32u) return -1;

    size_t stride = (((size_t)w * bpp + 31u) / 32u) * 4u;
    uint64_t pix_bytes = (uint64_t)stride * (uint64_t)h;
    if (stride == 0u || pix_bytes / (uint64_t)stride != (uint64_t)h ||
        pix_bytes > (uint64_t)len - (uint64_t)pix_off) return -1;
    size_t hdr_end_sz = (size_t)hdr_end;
    const uint8_t *pal = (bpp == 8u) ? (buf + hdr_end_sz) : NULL;
    size_t pal_n = (bpp == 8u && (size_t)pix_off > hdr_end_sz)
                 ? (((size_t)pix_off - hdr_end_sz) / 4u) : 0u;

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) return -1;
    for (uint32_t y = 0; y < h; y++) {
        uint32_t sy = top_down ? y : (h - 1u - y);
        const uint8_t *sr = buf + pix_off + (size_t)sy * stride;
        uint8_t *dr = rgb + (size_t)y * w * 3u;
        if (bpp == 24u) {
            for (uint32_t x = 0; x < w; x++) {
                dr[3u*x] = sr[3u*x+2u]; dr[3u*x+1u] = sr[3u*x+1u]; dr[3u*x+2u] = sr[3u*x];
            }
        } else if (bpp == 32u) {
            for (uint32_t x = 0; x < w; x++) {
                dr[3u*x] = sr[4u*x+2u]; dr[3u*x+1u] = sr[4u*x+1u]; dr[3u*x+2u] = sr[4u*x];
            }
        } else {
            for (uint32_t x = 0; x < w; x++) {
                uint8_t idx = sr[x];
                if (idx < pal_n) {
                    dr[3u*x] = pal[4u*idx+2u]; dr[3u*x+1u] = pal[4u*idx+1u]; dr[3u*x+2u] = pal[4u*idx];
                } else {
                    dr[3u*x] = dr[3u*x+1u] = dr[3u*x+2u] = 0u;
                }
            }
        }
    }
    out->rgb = rgb; out->w = w; out->h = h;
    return 0;
}

static bool pnm_next_u32(const uint8_t *buf, size_t len, size_t *pos, uint32_t *val) {
    while (*pos < len) {
        if (buf[*pos] == '#') { while (*pos < len && buf[*pos] != '\n') (*pos)++; }
        else if (isspace(buf[*pos])) (*pos)++;
        else break;
    }
    if (*pos >= len || !isdigit(buf[*pos])) return false;
    uint64_t v = 0u;
    while (*pos < len && isdigit(buf[*pos])) {
        v = v * 10u + (uint64_t)(buf[(*pos)++] - '0');
        if (v > 0xFFFFFFFFULL) return false;
    }
    *val = (uint32_t)v;
    return true;
}

static int decode_pnm(const uint8_t *buf, size_t len, q4_vis_image_t *out) {
    if (len < 7u || buf[0] != 'P') return -1;
    char kind = (char)buf[1];
    if (kind != '2' && kind != '3' && kind != '5' && kind != '6') return -1;
    size_t pos = 2u;
    uint32_t w = 0, h = 0, maxv = 0;
    if (!pnm_next_u32(buf, len, &pos, &w) ||
        !pnm_next_u32(buf, len, &pos, &h) ||
        !pnm_next_u32(buf, len, &pos, &maxv)) return -1;
    if (!vis_dims_valid(w, h) || maxv == 0u || maxv > 65535u) return -1;
    if (kind == '5' || kind == '6') {
        if (pos >= len || !isspace(buf[pos])) return -1;
        pos++;
    }
    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) return -1;
    size_t npix = (size_t)w * (size_t)h;
    if (kind == '6') {
        size_t bps = (maxv > 255u) ? 2u : 1u;
        if (pos + npix * 3u * bps > len) { free(rgb); return -1; }
        if (bps == 1u && maxv == 255u) {
            memcpy(rgb, buf + pos, npix * 3u);
        } else {
            for (size_t i = 0; i < npix * 3u; i++) {
                uint32_t v = (bps == 1u) ? buf[pos + i] : vis_rd_u16_be(buf + pos + 2u * i);
                rgb[i] = (uint8_t)((v * 255u + maxv / 2u) / maxv);
            }
        }
    } else if (kind == '5') {
        size_t bps = (maxv > 255u) ? 2u : 1u;
        if (pos + npix * bps > len) { free(rgb); return -1; }
        for (size_t i = 0; i < npix; i++) {
            uint32_t v = (bps == 1u) ? buf[pos + i] : vis_rd_u16_be(buf + pos + 2u * i);
            uint8_t g = (maxv == 255u) ? (uint8_t)v : (uint8_t)((v * 255u + maxv / 2u) / maxv);
            rgb[3u*i] = rgb[3u*i+1u] = rgb[3u*i+2u] = g;
        }
    } else if (kind == '3') {
        for (size_t i = 0; i < npix * 3u; i++) {
            uint32_t v = 0;
            if (!pnm_next_u32(buf, len, &pos, &v)) { free(rgb); return -1; }
            if (v > maxv) v = maxv;
            rgb[i] = (uint8_t)((v * 255u + maxv / 2u) / maxv);
        }
    } else {
        for (size_t i = 0; i < npix; i++) {
            uint32_t v = 0;
            if (!pnm_next_u32(buf, len, &pos, &v)) { free(rgb); return -1; }
            if (v > maxv) v = maxv;
            uint8_t g = (uint8_t)((v * 255u + maxv / 2u) / maxv);
            rgb[3u*i] = rgb[3u*i+1u] = rgb[3u*i+2u] = g;
        }
    }
    out->rgb = rgb; out->w = w; out->h = h;
    return 0;
}

int q4_vis_decode_mem(const uint8_t *buf, size_t len, q4_vis_image_t *out) {
    if (!buf || len < 4u || !out || len > Q4_VIS_MAX_FILE_BYTES) return -1;
    memset(out, 0, sizeof(*out));
    if (len >= 8u && buf[0] == 137u && buf[1] == 'P' && buf[2] == 'N' && buf[3] == 'G') {
        return decode_png(buf, len, out);
    }
    if (buf[0] == 0xFFu && buf[1] == 0xD8u) {
        return decode_jpeg(buf, len, out);
    }
    if (len >= 16u && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8u, "WEBP", 4) == 0) {
        return decode_webp(buf, len, out);
    }
    if (buf[0] == 'B' && buf[1] == 'M') {
        return decode_bmp(buf, len, out);
    }
    if (buf[0] == 'P' && (buf[1] == '2' || buf[1] == '3' || buf[1] == '5' || buf[1] == '6')) {
        return decode_pnm(buf, len, out);
    }
    return -1;
}

int q4_vis_decode_file(const char *path, q4_vis_image_t *out) {
    if (!path || !out) return -1;
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || (uint64_t)sz > Q4_VIS_MAX_FILE_BYTES) { fclose(f); return -1; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { vis_fadvise_dontneed(fileno(f)); free(buf); fclose(f); return -1; }
    vis_fadvise_dontneed(fileno(f));
    fclose(f);
    int rc = q4_vis_decode_mem(buf, (size_t)sz, out);
    free(buf);
    return rc;
}

/* ============================================================================
 * 6. Preprocessing: smart_resize, Keys Bicubic (a=-0.5), RGB Normalize
 * ========================================================================== */

int q4_vis_smart_resize(uint32_t w, uint32_t h, uint32_t align,
                        uint32_t min_pixels, uint32_t max_pixels,
                        uint32_t *out_w, uint32_t *out_h) {
    if (w == 0u || h == 0u || align == 0u || !out_w || !out_h) return -1;
    int a = (int)align;
    int wb = (int)roundf((float)w / (float)a) * a;
    int hb = (int)roundf((float)h / (float)a) * a;
    if (wb < a) wb = a;
    if (hb < a) hb = a;
    int64_t area = (int64_t)hb * (int64_t)wb;
    if (max_pixels > 0u && area > (int64_t)max_pixels) {
        float beta = sqrtf(((float)h * (float)w) / (float)max_pixels);
        hb = (int)floorf((float)h / beta / (float)a) * a;
        wb = (int)floorf((float)w / beta / (float)a) * a;
        if (hb < a) hb = a;
        if (wb < a) wb = a;
    } else if (min_pixels > 0u && area < (int64_t)min_pixels) {
        float beta = sqrtf((float)min_pixels / ((float)h * (float)w));
        hb = (int)ceilf((float)h * beta / (float)a) * a;
        wb = (int)ceilf((float)w * beta / (float)a) * a;
    }
    *out_w = (uint32_t)wb;
    *out_h = (uint32_t)hb;
    return 0;
}

static inline double keys_cubic(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

typedef struct {
    int   *xmin;
    int   *klen;
    int32_t *coeff; /* 22-bit fixed point (matches Pillow bicubic precision) */
    int    ksize;
} bic_plan_t;

static bool bic_plan_init(bic_plan_t *p, uint32_t in_sz, uint32_t out_sz) {
    double scale = (double)in_sz / (double)out_sz;
    double fscale = (scale > 1.0) ? scale : 1.0;
    double support = 2.0 * fscale;
    int ksize = (int)ceil(support) * 2 + 1;
    p->xmin  = (int *)malloc(out_sz * sizeof(int));
    p->klen  = (int *)malloc(out_sz * sizeof(int));
    p->coeff = (int32_t *)calloc((size_t)out_sz * (size_t)ksize, sizeof(int32_t));
    p->ksize = ksize;
    if (!p->xmin || !p->klen || !p->coeff) {
        free(p->xmin); free(p->klen); free(p->coeff);
        memset(p, 0, sizeof(*p));
        return false;
    }
    double inv_f = 1.0 / fscale;
    double *wk = (double *)malloc((size_t)ksize * sizeof(double));
    if (!wk) { free(p->xmin); free(p->klen); free(p->coeff); memset(p, 0, sizeof(*p)); return false; }
    for (uint32_t o = 0; o < out_sz; o++) {
        double center = ((double)o + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > (int)in_sz) xmax = (int)in_sz;
        int cnt = xmax - xmin;
        if (cnt > ksize) cnt = ksize;
        double sum = 0.0;
        for (int k = 0; k < cnt; k++) {
            double w = keys_cubic(((double)(xmin + k) - center + 0.5) * inv_f);
            wk[k] = w;
            sum += w;
        }
        int32_t *dst = p->coeff + (size_t)o * (size_t)ksize;
        double inv_s = (sum != 0.0) ? ((double)(1 << 22) / sum) : 0.0;
        for (int k = 0; k < cnt; k++) {
            double v = wk[k] * inv_s;
            dst[k] = (v < 0.0) ? (int32_t)(v - 0.5) : (int32_t)(v + 0.5);
        }
        p->xmin[o] = xmin;
        p->klen[o] = cnt;
    }
    free(wk);
    return true;
}

static void bic_plan_free(bic_plan_t *p) {
    free(p->xmin); free(p->klen); free(p->coeff);
    memset(p, 0, sizeof(*p));
}

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    uint32_t sw, sh, dw, dh;
    const bic_plan_t *plan;
    uint32_t y0, y1;
} bic_strip_t;

static void bic_horiz_strip(const uint8_t *src, uint8_t *tmp, uint32_t sw, uint32_t dw,
                            const bic_plan_t *px, uint32_t y0, uint32_t y1) {
    const int64_t half_fp = 1LL << 21;
    const int ksize = px->ksize;
    for (uint32_t y = y0; y < y1; y++) {
        const uint8_t *sr = src + (size_t)y * sw * 3u;
        uint8_t *tr = tmp + (size_t)y * dw * 3u;
        for (uint32_t ox = 0; ox < dw; ox++) {
            int xm = px->xmin[ox], kl = px->klen[ox];
            const int32_t *cf = px->coeff + (size_t)ox * (size_t)ksize;
            const uint8_t *sp = sr + (size_t)xm * 3u;
            int64_t s0 = half_fp, s1 = half_fp, s2 = half_fp;
            for (int k = 0; k < kl; k++) {
                int64_t w = cf[k];
                s0 += (int64_t)sp[0] * w;
                s1 += (int64_t)sp[1] * w;
                s2 += (int64_t)sp[2] * w;
                sp += 3;
            }
            tr[3u*ox + 0u] = vis_clamp_u8((int)(s0 >> 22));
            tr[3u*ox + 1u] = vis_clamp_u8((int)(s1 >> 22));
            tr[3u*ox + 2u] = vis_clamp_u8((int)(s2 >> 22));
        }
    }
}

static void bic_vert_strip(const uint8_t *tmp, uint8_t *dst, uint32_t dw, uint32_t sh,
                           const bic_plan_t *py, uint32_t oy0, uint32_t oy1) {
    const int64_t half_fp = 1LL << 21;
    const size_t row_b = (size_t)dw * 3u;
    const int ksize = py->ksize;
    for (uint32_t oy = oy0; oy < oy1; oy++) {
        int ym = py->xmin[oy], kl = py->klen[oy];
        if (ym < 0 || kl <= 0 || (uint32_t)ym >= sh) continue;
        if ((uint32_t)kl > sh - (uint32_t)ym) kl = (int)(sh - (uint32_t)ym);
        if (kl > ksize) kl = ksize;
        const int32_t *cf = py->coeff + (size_t)oy * (size_t)ksize;
        uint8_t *dr = dst + (size_t)oy * row_b;
        size_t x = 0u;
#if Q4_VIS_HAVE_NEON
        const int64x2_t vhalf = vdupq_n_s64(half_fp);
        for (; x + 8u <= row_b; x += 8u) {
            int64x2_t a0 = vhalf, a1 = vhalf, a2 = vhalf, a3 = vhalf;
            for (int k = 0; k < kl; k++) {
                const uint8_t *tp = tmp + (size_t)(uint32_t)(ym + k) * row_b + x;
                uint8x8_t v8 = vld1_u8(tp);
                uint16x8_t v16 = vmovl_u8(v8);
                int32x4_t lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16)));
                int32x4_t hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v16)));
                int32x2_t vw = vdup_n_s32(cf[k]);
                a0 = vmlal_s32(a0, vget_low_s32(lo),  vw);
                a1 = vmlal_s32(a1, vget_high_s32(lo), vw);
                a2 = vmlal_s32(a2, vget_low_s32(hi),  vw);
                a3 = vmlal_s32(a3, vget_high_s32(hi), vw);
            }
            int32x4_t rlo = vcombine_s32(vshrn_n_s64(a0, 22), vshrn_n_s64(a1, 22));
            int32x4_t rhi = vcombine_s32(vshrn_n_s64(a2, 22), vshrn_n_s64(a3, 22));
            uint16x8_t u16 = vcombine_u16(vqmovun_s32(rlo), vqmovun_s32(rhi));
            vst1_u8(dr + x, vqmovn_u16(u16));
        }
#endif
        for (; x + 4u <= row_b; x += 4u) {
            int64_t a0 = half_fp, a1 = half_fp, a2 = half_fp, a3 = half_fp;
            for (int k = 0; k < kl; k++) {
                const uint8_t *tp = tmp + (size_t)(uint32_t)(ym + k) * row_b + x;
                const int64_t wk = (int64_t)cf[k];
                a0 += (int64_t)tp[0] * wk;
                a1 += (int64_t)tp[1] * wk;
                a2 += (int64_t)tp[2] * wk;
                a3 += (int64_t)tp[3] * wk;
            }
            dr[x + 0u] = vis_clamp_u8((int)(a0 >> 22));
            dr[x + 1u] = vis_clamp_u8((int)(a1 >> 22));
            dr[x + 2u] = vis_clamp_u8((int)(a2 >> 22));
            dr[x + 3u] = vis_clamp_u8((int)(a3 >> 22));
        }
        for (; x < row_b; x++) {
            int64_t s = half_fp;
            for (int k = 0; k < kl; k++) {
                s += (int64_t)tmp[(size_t)(uint32_t)(ym + k) * row_b + x] * (int64_t)cf[k];
            }
            dr[x] = vis_clamp_u8((int)(s >> 22));
        }
    }
}

static void *bic_horiz_thread(void *arg) {
    bic_strip_t *s = (bic_strip_t *)arg;
    bic_horiz_strip(s->src, s->dst, s->sw, s->dw, s->plan, s->y0, s->y1);
    return NULL;
}

static void *bic_vert_thread(void *arg) {
    bic_strip_t *s = (bic_strip_t *)arg;
    bic_vert_strip(s->src, s->dst, s->dw, s->sh, s->plan, s->y0, s->y1);
    return NULL;
}

static void bic_run_horiz(const uint8_t *src, uint8_t *dst, uint32_t sw, uint32_t sh,
                          uint32_t dw, const bic_plan_t *px) {
    const uint32_t nt = ((uint64_t)sh * (uint64_t)dw >= 1048576ULL && sh >= 64u) ? 4u : 1u;
    if (nt == 1u) {
        bic_horiz_strip(src, dst, sw, dw, px, 0u, sh);
        return;
    }
    pthread_t th[4];
    bic_strip_t st[4];
    uint32_t created = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        uint32_t r0 = (uint32_t)(((uint64_t)t * sh) / nt);
        uint32_t r1 = (uint32_t)(((uint64_t)(t + 1u) * sh) / nt);
        st[t].src = src; st[t].dst = dst; st[t].sw = sw; st[t].sh = sh;
        st[t].dw = dw; st[t].dh = sh; st[t].plan = px; st[t].y0 = r0; st[t].y1 = r1;
        if (t + 1u < nt && pthread_create(&th[created], NULL, bic_horiz_thread, &st[t]) == 0) {
            created++;
        } else {
            bic_horiz_strip(src, dst, sw, dw, px, r0, r1);
        }
    }
    for (uint32_t t = 0u; t < created; t++) pthread_join(th[t], NULL);
}

static void bic_run_vert(const uint8_t *src, uint8_t *dst, uint32_t dw, uint32_t sh,
                         uint32_t dh, const bic_plan_t *py) {
    const uint32_t nt = ((uint64_t)dh * (uint64_t)dw >= 1048576ULL && dh >= 64u) ? 4u : 1u;
    if (nt == 1u) {
        bic_vert_strip(src, dst, dw, sh, py, 0u, dh);
        return;
    }
    pthread_t th[4];
    bic_strip_t st[4];
    uint32_t created = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        uint32_t r0 = (uint32_t)(((uint64_t)t * dh) / nt);
        uint32_t r1 = (uint32_t)(((uint64_t)(t + 1u) * dh) / nt);
        st[t].src = src; st[t].dst = dst; st[t].sw = dw; st[t].sh = sh;
        st[t].dw = dw; st[t].dh = dh; st[t].plan = py; st[t].y0 = r0; st[t].y1 = r1;
        if (t + 1u < nt && pthread_create(&th[created], NULL, bic_vert_thread, &st[t]) == 0) {
            created++;
        } else {
            bic_vert_strip(src, dst, dw, sh, py, r0, r1);
        }
    }
    for (uint32_t t = 0u; t < created; t++) pthread_join(th[t], NULL);
}

int q4_vis_resize_bicubic_rgb(const uint8_t *src, uint32_t sw, uint32_t sh,
                              uint8_t *dst, uint32_t dw, uint32_t dh) {
    if (!src || !dst || sw == 0u || sh == 0u || dw == 0u || dh == 0u) return -1;
    if (sw == dw && sh == dh) {
        memcpy(dst, src, (size_t)sw * (size_t)sh * 3u);
        return 0;
    }
    /* Keys bicubic at scale==1.0 is bit-exact identity (w=[1<<22] at center, 0 elsewhere):
     * bypass the identity axis completely with zero tmp allocation! */
    if (sw == dw) {
        bic_plan_t py = {0};
        if (!bic_plan_init(&py, sh, dh)) return -1;
        bic_run_vert(src, dst, dw, sh, dh, &py);
        bic_plan_free(&py);
        return 0;
    }
    if (sh == dh) {
        bic_plan_t px = {0};
        if (!bic_plan_init(&px, sw, dw)) return -1;
        bic_run_horiz(src, dst, sw, sh, dw, &px);
        bic_plan_free(&px);
        return 0;
    }
    bic_plan_t px = {0}, py = {0};
    uint8_t *tmp = (uint8_t *)malloc((size_t)sh * (size_t)dw * 3u);
    if (!tmp || !bic_plan_init(&px, sw, dw) || !bic_plan_init(&py, sh, dh)) {
        free(tmp); bic_plan_free(&px); bic_plan_free(&py);
        return -1;
    }
    bic_run_horiz(src, tmp, sw, sh, dw, &px);
    bic_run_vert(tmp, dst, dw, sh, dh, &py);
    free(tmp);
    bic_plan_free(&px);
    bic_plan_free(&py);
    return 0;
}

#if Q4_VIS_HAVE_NEON
static inline void vis_neon_norm16_u8(uint8x16_t v, float32x4_t vinv255,
                                      float32x4_t vmean, float32x4_t vinvs,
                                      float *dst) {
    uint16x8_t lo16 = vmovl_u8(vget_low_u8(v));
    uint16x8_t hi16 = vmovl_u8(vget_high_u8(v));
    float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
    float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
    float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
    float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
    vst1q_f32(dst +  0u, vmulq_f32(vsubq_f32(vmulq_f32(f0, vinv255), vmean), vinvs));
    vst1q_f32(dst +  4u, vmulq_f32(vsubq_f32(vmulq_f32(f1, vinv255), vmean), vinvs));
    vst1q_f32(dst +  8u, vmulq_f32(vsubq_f32(vmulq_f32(f2, vinv255), vmean), vinvs));
    vst1q_f32(dst + 12u, vmulq_f32(vsubq_f32(vmulq_f32(f3, vinv255), vmean), vinvs));
}
#endif

void q4_vis_normalize_chw(const uint8_t *rgb, uint32_t w, uint32_t h,
                          const float mean[3], const float std[3], float *out_chw) {
    const float inv255 = 1.0f / 255.0f;
    const size_t plane = (size_t)w * (size_t)h;
    float inv_s[3] = {
        (std[0] != 0.0f) ? (1.0f / std[0]) : 1.0f,
        (std[1] != 0.0f) ? (1.0f / std[1]) : 1.0f,
        (std[2] != 0.0f) ? (1.0f / std[2]) : 1.0f
    };
    float *p0 = out_chw;
    float *p1 = out_chw + plane;
    float *p2 = out_chw + 2u * plane;
    size_t i = 0u;
#if Q4_VIS_HAVE_NEON
    const float32x4_t vinv255 = vdupq_n_f32(inv255);
    const float32x4_t vm0 = vdupq_n_f32(mean[0]), vs0 = vdupq_n_f32(inv_s[0]);
    const float32x4_t vm1 = vdupq_n_f32(mean[1]), vs1 = vdupq_n_f32(inv_s[1]);
    const float32x4_t vm2 = vdupq_n_f32(mean[2]), vs2 = vdupq_n_f32(inv_s[2]);
    for (; i + 16u <= plane; i += 16u) {
        uint8x16x3_t px = vld3q_u8(rgb + 3u * i);
        vis_neon_norm16_u8(px.val[0], vinv255, vm0, vs0, p0 + i);
        vis_neon_norm16_u8(px.val[1], vinv255, vm1, vs1, p1 + i);
        vis_neon_norm16_u8(px.val[2], vinv255, vm2, vs2, p2 + i);
    }
#endif
    for (; i < plane; i++) {
        p0[i] = ((float)rgb[3u*i + 0u] * inv255 - mean[0]) * inv_s[0];
        p1[i] = ((float)rgb[3u*i + 1u] * inv255 - mean[1]) * inv_s[1];
        p2[i] = ((float)rgb[3u*i + 2u] * inv255 - mean[2]) * inv_s[2];
    }
}

/* Fused single-pass RGB u8 -> normalized 2x2 merge-order patches [N, 3*P*P].
 * Eliminates the temporary 3*rw*rh*4 B CHW buffer and second full-image pass while
 * staying 0-ULP bit-exact vs q4_vis_normalize_chw + patch gather! */
static void vis_normalize_rgb_to_patches(const uint8_t *rgb, uint32_t rw, uint32_t rh,
                                         uint32_t P, const float mean[3], const float std[3],
                                         float *p_col, uint32_t *tx_arr, uint32_t *ty_arr) {
    const uint32_t pw = rw / P;
    const uint32_t ph = rh / P;
    const uint32_t nx = pw / 2u;
    const uint32_t N  = pw * ph;
    const uint32_t pp = P * P;
    const uint32_t K_still = 3u * pp;
    const float inv255 = 1.0f / 255.0f;
    float inv_s[3] = {
        (std[0] != 0.0f) ? (1.0f / std[0]) : 1.0f,
        (std[1] != 0.0f) ? (1.0f / std[1]) : 1.0f,
        (std[2] != 0.0f) ? (1.0f / std[2]) : 1.0f
    };
#if Q4_VIS_HAVE_NEON
    const float32x4_t vinv255 = vdupq_n_f32(inv255);
    const float32x4_t vm0 = vdupq_n_f32(mean[0]), vs0 = vdupq_n_f32(inv_s[0]);
    const float32x4_t vm1 = vdupq_n_f32(mean[1]), vs1 = vdupq_n_f32(inv_s[1]);
    const float32x4_t vm2 = vdupq_n_f32(mean[2]), vs2 = vdupq_n_f32(inv_s[2]);
#endif
    for (uint32_t t = 0u; t < N; t++) {
        uint32_t tx = 0u, ty = 0u;
        q4_vis_patch_xy(t, nx, &tx, &ty);
        if (tx_arr) tx_arr[t] = tx;
        if (ty_arr) ty_arr[t] = ty;
        float *pd0 = p_col + (size_t)t * K_still;
        float *pd1 = pd0 + pp;
        float *pd2 = pd1 + pp;
        for (uint32_t ky = 0u; ky < P; ky++) {
            const uint8_t *row_rgb = rgb + ((size_t)(ty * P + ky) * rw + (size_t)tx * P) * 3u;
            float *d0 = pd0 + (size_t)ky * P;
            float *d1 = pd1 + (size_t)ky * P;
            float *d2 = pd2 + (size_t)ky * P;
            uint32_t kx = 0u;
#if Q4_VIS_HAVE_NEON
            for (; kx + 16u <= P; kx += 16u) {
                uint8x16x3_t px = vld3q_u8(row_rgb + 3u * kx);
                vis_neon_norm16_u8(px.val[0], vinv255, vm0, vs0, d0 + kx);
                vis_neon_norm16_u8(px.val[1], vinv255, vm1, vs1, d1 + kx);
                vis_neon_norm16_u8(px.val[2], vinv255, vm2, vs2, d2 + kx);
            }
#endif
            for (; kx < P; kx++) {
                d0[kx] = ((float)row_rgb[3u*kx + 0u] * inv255 - mean[0]) * inv_s[0];
                d1[kx] = ((float)row_rgb[3u*kx + 1u] * inv255 - mean[1]) * inv_s[1];
                d2[kx] = ((float)row_rgb[3u*kx + 2u] * inv255 - mean[2]) * inv_s[2];
            }
        }
    }
}

/* ============================================================================
 * 7. Row Dot Products & 4-Token Tiled GEMM (Oryon NEON + Scalar C11)
 * ========================================================================== */

float q4_vis_dot_row_f32(uint32_t dtype, const void *w_row, const float *x, uint32_t K) {
    switch (dtype) {
        case Q4_VDT_F32: {
            const float *w = (const float *)w_row;
            uint32_t k = 0u;
            float sum = 0.0f;
#if Q4_VIS_HAVE_NEON
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; k + 8u <= K; k += 8u) {
                a0 = vfmaq_f32(a0, vld1q_f32(w + k),      vld1q_f32(x + k));
                a1 = vfmaq_f32(a1, vld1q_f32(w + k + 4u), vld1q_f32(x + k + 4u));
            }
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; k < K; k++) sum += w[k] * x[k];
            return sum;
        }
        case Q4_VDT_F16: {
            const uint16_t *w = (const uint16_t *)w_row;
            uint32_t k = 0u;
            float sum = 0.0f;
#if Q4_VIS_HAVE_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; k + 8u <= K; k += 8u) {
                float16x8_t hw = vld1q_f16((const __fp16 *)(w + k));
                a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(hw)),  vld1q_f32(x + k));
                a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(hw)), vld1q_f32(x + k + 4u));
            }
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; k < K; k++) sum += vis_f16_to_f32(w[k]) * x[k];
            return sum;
        }
        case Q4_VDT_BF16: {
            const uint16_t *w = (const uint16_t *)w_row;
            uint32_t k = 0u;
            float sum = 0.0f;
#if Q4_VIS_HAVE_NEON
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; k + 8u <= K; k += 8u) {
                uint16x8_t hw = vld1q_u16(w + k);
                uint32x4_t u0 = vshll_n_u16(vget_low_u16(hw), 16);
                uint32x4_t u1 = vshll_n_u16(vget_high_u16(hw), 16);
                a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(u0), vld1q_f32(x + k));
                a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(u1), vld1q_f32(x + k + 4u));
            }
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; k < K; k++) sum += vis_bf16_to_f32(w[k]) * x[k];
            return sum;
        }
        case Q4_VDT_Q8_0: {
            /* Respects Q4_VTFLAG_Q8_TAIL_ZPAD (e.g. mlp.linear_fc2 K=4304 = 134*32 + 16)! */
            const uint8_t *bp = (const uint8_t *)w_row;
            uint32_t nfull = K / 32u;
            uint32_t tail  = K % 32u;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nfull; b++) {
                uint16_t dh = vis_rd_u16_le(bp);
                const int8_t *qs = (const int8_t *)(bp + 2u);
                const float *xb = x + (size_t)b * 32u;
                float d = vis_f16_to_f32(dh);
                float bs = 0.0f;
#if Q4_VIS_HAVE_NEON
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < 32; i += 8) {
                    int16x8_t q16 = vmovl_s8(vld1_s8(qs + i));
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vld1q_f32(xb + i));
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(xb + i + 4));
                }
                bs = vaddvq_f32(vaddq_f32(a0, a1));
#else
                for (int i = 0; i < 32; i++) bs += (float)qs[i] * xb[i];
#endif
                sum += d * bs;
                bp += Q4_VIS_Q8_0_BLOCK_BYTES;
            }
            if (tail > 0u) {
                uint16_t dh = vis_rd_u16_le(bp);
                const int8_t *qs = (const int8_t *)(bp + 2u);
                const float *xb = x + (size_t)nfull * 32u;
                float bs = 0.0f;
                for (uint32_t i = 0; i < tail; i++) bs += (float)qs[i] * xb[i];
                sum += vis_f16_to_f32(dh) * bs;
            }
            return sum;
        }
        case Q4_VDT_Q8_ROW: {
            const uint8_t *rp = (const uint8_t *)w_row;
            float d = 0.0f;
            memcpy(&d, rp, sizeof(d));
            const int8_t *qs = (const int8_t *)(rp + 4u);
            uint32_t k = 0u;
            float sum = 0.0f;
#if Q4_VIS_HAVE_NEON
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; k + 8u <= K; k += 8u) {
                int16x8_t q16 = vmovl_s8(vld1_s8(qs + k));
                a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vld1q_f32(x + k));
                a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(x + k + 4u));
            }
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; k < K; k++) sum += (float)qs[k] * x[k];
            return d * sum;
        }
        default:
            return 0.0f;
    }
}

/* 4-token-at-a-time weight-reuse kernel: loads each weight row ONCE for 4 tokens (4x less DRAM BW!) */
static void vis_dot_row_4x(uint32_t dtype, const void *w_row,
                           const float *x0, const float *x1, const float *x2, const float *x3,
                           uint32_t K, float out[4]) {
    if (dtype == Q4_VDT_Q8_0) {
        const uint8_t *bp = (const uint8_t *)w_row;
        uint32_t nfull = K / 32u, tail = K % 32u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t b = 0; b < nfull; b++) {
            float d = vis_f16_to_f32(vis_rd_u16_le(bp));
            const int8_t *qs = (const int8_t *)(bp + 2u);
            size_t off = (size_t)b * 32u;
#if Q4_VIS_HAVE_NEON
            float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
            float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 32; i += 4) {
                int16x4_t q16 = vget_low_s16(vmovl_s8(vld1_s8(qs + i)));
                float32x4_t wf = vcvtq_f32_s32(vmovl_s16(q16));
                v0 = vfmaq_f32(v0, wf, vld1q_f32(x0 + off + i));
                v1 = vfmaq_f32(v1, wf, vld1q_f32(x1 + off + i));
                v2 = vfmaq_f32(v2, wf, vld1q_f32(x2 + off + i));
                v3 = vfmaq_f32(v3, wf, vld1q_f32(x3 + off + i));
            }
            s0 += d * vaddvq_f32(v0); s1 += d * vaddvq_f32(v1);
            s2 += d * vaddvq_f32(v2); s3 += d * vaddvq_f32(v3);
#else
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (int i = 0; i < 32; i++) {
                float wf = (float)qs[i];
                b0 += wf * x0[off + i]; b1 += wf * x1[off + i];
                b2 += wf * x2[off + i]; b3 += wf * x3[off + i];
            }
            s0 += d * b0; s1 += d * b1; s2 += d * b2; s3 += d * b3;
#endif
            bp += Q4_VIS_Q8_0_BLOCK_BYTES;
        }
        if (tail > 0u) {
            float d = vis_f16_to_f32(vis_rd_u16_le(bp));
            const int8_t *qs = (const int8_t *)(bp + 2u);
            size_t off = (size_t)nfull * 32u;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (uint32_t i = 0; i < tail; i++) {
                float wf = (float)qs[i];
                b0 += wf * x0[off + i]; b1 += wf * x1[off + i];
                b2 += wf * x2[off + i]; b3 += wf * x3[off + i];
            }
            s0 += d * b0; s1 += d * b1; s2 += d * b2; s3 += d * b3;
        }
        out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
        return;
    }
    if (dtype == Q4_VDT_F16) {
        const uint16_t *w = (const uint16_t *)w_row;
        uint32_t k = 0u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if Q4_VIS_HAVE_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        for (; k + 4u <= K; k += 4u) {
            float32x4_t wf = vcvt_f32_f16(vld1_f16((const __fp16 *)(w + k)));
            v0 = vfmaq_f32(v0, wf, vld1q_f32(x0 + k));
            v1 = vfmaq_f32(v1, wf, vld1q_f32(x1 + k));
            v2 = vfmaq_f32(v2, wf, vld1q_f32(x2 + k));
            v3 = vfmaq_f32(v3, wf, vld1q_f32(x3 + k));
        }
        s0 = vaddvq_f32(v0); s1 = vaddvq_f32(v1); s2 = vaddvq_f32(v2); s3 = vaddvq_f32(v3);
#endif
        for (; k < K; k++) {
            float wf = vis_f16_to_f32(w[k]);
            s0 += wf * x0[k]; s1 += wf * x1[k]; s2 += wf * x2[k]; s3 += wf * x3[k];
        }
        out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
        return;
    }
    if (dtype == Q4_VDT_BF16) {
        const uint16_t *w = (const uint16_t *)w_row;
        uint32_t k = 0u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if Q4_VIS_HAVE_NEON
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        for (; k + 4u <= K; k += 4u) {
            float32x4_t wf = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w + k), 16));
            v0 = vfmaq_f32(v0, wf, vld1q_f32(x0 + k));
            v1 = vfmaq_f32(v1, wf, vld1q_f32(x1 + k));
            v2 = vfmaq_f32(v2, wf, vld1q_f32(x2 + k));
            v3 = vfmaq_f32(v3, wf, vld1q_f32(x3 + k));
        }
        s0 = vaddvq_f32(v0); s1 = vaddvq_f32(v1); s2 = vaddvq_f32(v2); s3 = vaddvq_f32(v3);
#endif
        for (; k < K; k++) {
            float wf = vis_bf16_to_f32(w[k]);
            s0 += wf * x0[k]; s1 += wf * x1[k]; s2 += wf * x2[k]; s3 += wf * x3[k];
        }
        out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
        return;
    }
    if (dtype == Q4_VDT_Q8_ROW) {
        const uint8_t *rp = (const uint8_t *)w_row;
        float d = 0.0f; memcpy(&d, rp, sizeof(d));
        const int8_t *qs = (const int8_t *)(rp + 4u);
        uint32_t k = 0u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if Q4_VIS_HAVE_NEON
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        for (; k + 4u <= K; k += 4u) {
            int16x4_t q16 = vget_low_s16(vmovl_s8(vld1_s8(qs + k)));
            float32x4_t wf = vcvtq_f32_s32(vmovl_s16(q16));
            v0 = vfmaq_f32(v0, wf, vld1q_f32(x0 + k));
            v1 = vfmaq_f32(v1, wf, vld1q_f32(x1 + k));
            v2 = vfmaq_f32(v2, wf, vld1q_f32(x2 + k));
            v3 = vfmaq_f32(v3, wf, vld1q_f32(x3 + k));
        }
        s0 = vaddvq_f32(v0); s1 = vaddvq_f32(v1); s2 = vaddvq_f32(v2); s3 = vaddvq_f32(v3);
#endif
        for (; k < K; k++) {
            float wf = (float)qs[k];
            s0 += wf * x0[k]; s1 += wf * x1[k]; s2 += wf * x2[k]; s3 += wf * x3[k];
        }
        out[0] = d * s0; out[1] = d * s1; out[2] = d * s2; out[3] = d * s3;
        return;
    }
    out[0] = q4_vis_dot_row_f32(dtype, w_row, x0, K);
    out[1] = q4_vis_dot_row_f32(dtype, w_row, x1, K);
    out[2] = q4_vis_dot_row_f32(dtype, w_row, x2, K);
    out[3] = q4_vis_dot_row_f32(dtype, w_row, x3, K);
}

static void vis_unpack_vec_f32(uint32_t dtype, const void *src, uint32_t n, float *dst) {
    if (dtype == Q4_VDT_F32) {
        memcpy(dst, src, (size_t)n * sizeof(float));
    } else if (dtype == Q4_VDT_F16) {
        const uint16_t *p = (const uint16_t *)src;
        for (uint32_t i = 0; i < n; i++) dst[i] = vis_f16_to_f32(p[i]);
    } else if (dtype == Q4_VDT_BF16) {
        const uint16_t *p = (const uint16_t *)src;
        for (uint32_t i = 0; i < n; i++) dst[i] = vis_bf16_to_f32(p[i]);
    } else if (dtype == Q4_VDT_Q8_0) {
        const uint8_t *bp = (const uint8_t *)src;
        for (uint32_t i = 0; i < n; i += 32u) {
            float d = vis_f16_to_f32(vis_rd_u16_le(bp));
            const int8_t *qs = (const int8_t *)(bp + 2u);
            uint32_t cnt = (n - i < 32u) ? (n - i) : 32u;
            for (uint32_t j = 0; j < cnt; j++) dst[i + j] = d * (float)qs[j];
            bp += Q4_VIS_Q8_0_BLOCK_BYTES;
        }
    } else if (dtype == Q4_VDT_Q8_ROW) {
        const uint8_t *rp = (const uint8_t *)src;
        float d = 0.0f; memcpy(&d, rp, sizeof(d));
        const int8_t *qs = (const int8_t *)(rp + 4u);
        for (uint32_t i = 0; i < n; i++) dst[i] = d * (float)qs[i];
    }
}

/* ============================================================================
 * 8. Optional Runtime-dlopen Adreno OpenCL GEMM Backend (0 new DT_NEEDED!)
 *    Uses ZERO `convert_half` instructions; releases all GPU buffers on close.
 * ========================================================================== */

typedef int32_t  vcl_int;
typedef uint32_t vcl_uint;
typedef uint64_t vcl_ulong;
typedef void    *vcl_platform_id;
typedef void    *vcl_device_id;
typedef void    *vcl_context;
typedef void    *vcl_command_queue;
typedef void    *vcl_mem;
typedef void    *vcl_program;
typedef void    *vcl_kernel;

typedef vcl_int (*pfn_clGetPlatformIDs)(vcl_uint, vcl_platform_id *, vcl_uint *);
typedef vcl_int (*pfn_clGetDeviceIDs)(vcl_platform_id, vcl_ulong, vcl_uint, vcl_device_id *, vcl_uint *);
typedef vcl_context (*pfn_clCreateContext)(const intptr_t *, vcl_uint, const vcl_device_id *, void (*)(const char *, const void *, size_t, void *), void *, vcl_int *);
typedef vcl_command_queue (*pfn_clCreateCommandQueue)(vcl_context, vcl_device_id, vcl_ulong, vcl_int *);
typedef vcl_program (*pfn_clCreateProgramWithSource)(vcl_context, vcl_uint, const char **, const size_t *, vcl_int *);
typedef vcl_int (*pfn_clBuildProgram)(vcl_program, vcl_uint, const vcl_device_id *, const char *, void (*)(vcl_program, void *), void *);
typedef vcl_kernel (*pfn_clCreateKernel)(vcl_program, const char *, vcl_int *);
typedef vcl_mem (*pfn_clCreateBuffer)(vcl_context, vcl_ulong, size_t, void *, vcl_int *);
typedef vcl_int (*pfn_clSetKernelArg)(vcl_kernel, vcl_uint, size_t, const void *);
typedef vcl_int (*pfn_clEnqueueNDRangeKernel)(vcl_command_queue, vcl_kernel, vcl_uint, const size_t *, const size_t *, const size_t *, vcl_uint, const void *, void *);
typedef vcl_int (*pfn_clEnqueueWriteBuffer)(vcl_command_queue, vcl_mem, vcl_uint, size_t, size_t, const void *, vcl_uint, const void *, void *);
typedef vcl_int (*pfn_clEnqueueReadBuffer)(vcl_command_queue, vcl_mem, vcl_uint, size_t, size_t, void *, vcl_uint, const void *, void *);
typedef vcl_int (*pfn_clReleaseMemObject)(vcl_mem);
typedef vcl_int (*pfn_clReleaseKernel)(vcl_kernel);
typedef vcl_int (*pfn_clReleaseProgram)(vcl_program);
typedef vcl_int (*pfn_clReleaseCommandQueue)(vcl_command_queue);
typedef vcl_int (*pfn_clReleaseContext)(vcl_context);

typedef struct {
    void *so;
    vcl_context ctx;
    vcl_command_queue q;
    vcl_program prog;
    vcl_kernel k_f16, k_bf16, k_f32, k_q8_0, k_q8_row;
    pfn_clCreateBuffer CreateBuffer;
    pfn_clSetKernelArg SetKernelArg;
    pfn_clEnqueueNDRangeKernel EnqueueNDRangeKernel;
    pfn_clEnqueueWriteBuffer EnqueueWriteBuffer;
    pfn_clEnqueueReadBuffer EnqueueReadBuffer;
    pfn_clReleaseMemObject ReleaseMemObject;
    pfn_clReleaseKernel ReleaseKernel;
    pfn_clReleaseProgram ReleaseProgram;
    pfn_clReleaseCommandQueue ReleaseCommandQueue;
    pfn_clReleaseContext ReleaseContext;
    bool ok;
} vis_ocl_t;

static const char *k_vis_ocl_src =
"inline float f16_u16(ushort h) {\n"
"  return vload_half(0, (const __private half *)&h);\n"
"}\n"
"inline float gelu_t(float z) {\n"
"  float t = tanh(0.79788456f * z * (1.0f + 0.044715f * z * z));\n"
"  return 0.5f * z * (1.0f + t);\n"
"}\n"
"__kernel void vis_gemm_f32(__global const float *X, __global const float *W,\n"
"    __global const float *B, __global float *Y,\n"
"    uint M, uint N, uint K, uint rstride, uint add_res, uint do_gelu) {\n"
"  uint o = get_global_id(0), t = get_global_id(1);\n"
"  if (o >= N || t >= M) return;\n"
"  __global const float *xr = X + (ulong)t * K;\n"
"  __global const float *wr = (__global const float *)((__global const uchar *)W + (ulong)o * rstride);\n"
"  float s = B ? B[o] : 0.0f;\n"
"  for (uint k = 0; k < K; k++) s = mad(wr[k], xr[k], s);\n"
"  if (do_gelu) s = gelu_t(s);\n"
"  ulong yi = (ulong)t * N + o;\n"
"  Y[yi] = add_res ? (Y[yi] + s) : s;\n"
"}\n"
"__kernel void vis_gemm_f16(__global const float *X, __global const uchar *W,\n"
"    __global const float *B, __global float *Y,\n"
"    uint M, uint N, uint K, uint rstride, uint add_res, uint do_gelu) {\n"
"  uint o = get_global_id(0), t = get_global_id(1);\n"
"  if (o >= N || t >= M) return;\n"
"  __global const float *xr = X + (ulong)t * K;\n"
"  __global const half *wr = (__global const half *)(W + (ulong)o * rstride);\n"
"  float4 acc = (float4)(0.0f);\n"
"  uint k = 0;\n"
"  for (; k + 4 <= K; k += 4) acc = mad(vload_half4(k >> 2, wr), vload4(k >> 2, xr), acc);\n"
"  float s = (B ? B[o] : 0.0f) + acc.x + acc.y + acc.z + acc.w;\n"
"  for (; k < K; k++) s = mad(vload_half(k, wr), xr[k], s);\n"
"  if (do_gelu) s = gelu_t(s);\n"
"  ulong yi = (ulong)t * N + o;\n"
"  Y[yi] = add_res ? (Y[yi] + s) : s;\n"
"}\n"
"__kernel void vis_gemm_bf16(__global const float *X, __global const uchar *W,\n"
"    __global const float *B, __global float *Y,\n"
"    uint M, uint N, uint K, uint rstride, uint add_res, uint do_gelu) {\n"
"  uint o = get_global_id(0), t = get_global_id(1);\n"
"  if (o >= N || t >= M) return;\n"
"  __global const float *xr = X + (ulong)t * K;\n"
"  __global const ushort *wr = (__global const ushort *)(W + (ulong)o * rstride);\n"
"  float s = B ? B[o] : 0.0f;\n"
"  for (uint k = 0; k < K; k++) s = mad(as_float((uint)wr[k] << 16), xr[k], s);\n"
"  if (do_gelu) s = gelu_t(s);\n"
"  ulong yi = (ulong)t * N + o;\n"
"  Y[yi] = add_res ? (Y[yi] + s) : s;\n"
"}\n"
"__kernel void vis_gemm_q8_0(__global const float *X, __global const uchar *W,\n"
"    __global const float *B, __global float *Y,\n"
"    uint M, uint N, uint K, uint rstride, uint add_res, uint do_gelu) {\n"
"  uint o = get_global_id(0), t = get_global_id(1);\n"
"  if (o >= N || t >= M) return;\n"
"  __global const float *xr = X + (ulong)t * K;\n"
"  __global const uchar *bp = W + (ulong)o * rstride;\n"
"  uint nfull = K >> 5, tail = K & 31u;\n"
"  float s = B ? B[o] : 0.0f;\n"
"  for (uint b = 0; b < nfull; b++) {\n"
"    ushort dh = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"    float d = f16_u16(dh);\n"
"    __global const char *qs = (__global const char *)(bp + 2);\n"
"    __global const float *xb = xr + (b << 5);\n"
"    float bs = 0.0f;\n"
"    for (uint i = 0; i < 32; i++) bs = mad((float)qs[i], xb[i], bs);\n"
"    s = mad(d, bs, s);\n"
"    bp += 34;\n"
"  }\n"
"  if (tail > 0u) {\n"
"    ushort dh = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"    float d = f16_u16(dh);\n"
"    __global const char *qs = (__global const char *)(bp + 2);\n"
"    __global const float *xb = xr + (nfull << 5);\n"
"    float bs = 0.0f;\n"
"    for (uint i = 0; i < tail; i++) bs = mad((float)qs[i], xb[i], bs);\n"
"    s = mad(d, bs, s);\n"
"  }\n"
"  if (do_gelu) s = gelu_t(s);\n"
"  ulong yi = (ulong)t * N + o;\n"
"  Y[yi] = add_res ? (Y[yi] + s) : s;\n"
"}\n"
"__kernel void vis_gemm_q8_row(__global const float *X, __global const uchar *W,\n"
"    __global const float *B, __global float *Y,\n"
"    uint M, uint N, uint K, uint rstride, uint add_res, uint do_gelu) {\n"
"  uint o = get_global_id(0), t = get_global_id(1);\n"
"  if (o >= N || t >= M) return;\n"
"  __global const float *xr = X + (ulong)t * K;\n"
"  __global const uchar *rp = W + (ulong)o * rstride;\n"
"  float d = *(__global const float *)rp;\n"
"  __global const char *qs = (__global const char *)(rp + 4);\n"
"  float s = 0.0f;\n"
"  for (uint k = 0; k < K; k++) s = mad((float)qs[k], xr[k], s);\n"
"  s = mad(d, s, B ? B[o] : 0.0f);\n"
"  if (do_gelu) s = gelu_t(s);\n"
"  ulong yi = (ulong)t * N + o;\n"
"  Y[yi] = add_res ? (Y[yi] + s) : s;\n"
"}\n";

static void vis_ocl_close(vis_ocl_t *o) {
    if (!o) return;
    if (o->k_f16    && o->ReleaseKernel) o->ReleaseKernel(o->k_f16);
    if (o->k_bf16   && o->ReleaseKernel) o->ReleaseKernel(o->k_bf16);
    if (o->k_f32    && o->ReleaseKernel) o->ReleaseKernel(o->k_f32);
    if (o->k_q8_0   && o->ReleaseKernel) o->ReleaseKernel(o->k_q8_0);
    if (o->k_q8_row && o->ReleaseKernel) o->ReleaseKernel(o->k_q8_row);
    if (o->prog && o->ReleaseProgram) o->ReleaseProgram(o->prog);
    if (o->q    && o->ReleaseCommandQueue) o->ReleaseCommandQueue(o->q);
    if (o->ctx  && o->ReleaseContext) o->ReleaseContext(o->ctx);
    if (o->so) dlclose(o->so);
    memset(o, 0, sizeof(*o));
}

static bool vis_ocl_try_init(vis_ocl_t *o) {
    memset(o, 0, sizeof(*o));
    static const char *k_paths[] = {
        "/vendor/lib64/libOpenCL.so", "libOpenCL.so", "libOpenCL.so.1", NULL
    };
    for (int i = 0; k_paths[i]; i++) {
        o->so = dlopen(k_paths[i], RTLD_NOW | RTLD_LOCAL);
        if (o->so) break;
    }
    if (!o->so) return false;
    #define VCL_SYM(var, type, name) do { \
        void *_p = dlsym(o->so, name); \
        if (!_p) { vis_ocl_close(o); return false; } \
        memcpy(&(var), &_p, sizeof(var)); \
    } while (0)
    pfn_clGetPlatformIDs GetPlat = NULL;
    pfn_clGetDeviceIDs GetDev = NULL;
    pfn_clCreateContext CreateCtx = NULL;
    pfn_clCreateCommandQueue CreateQ = NULL;
    pfn_clCreateProgramWithSource CreateProg = NULL;
    pfn_clBuildProgram BuildProg = NULL;
    pfn_clCreateKernel CreateKern = NULL;
    VCL_SYM(GetPlat, pfn_clGetPlatformIDs, "clGetPlatformIDs");
    VCL_SYM(GetDev, pfn_clGetDeviceIDs, "clGetDeviceIDs");
    VCL_SYM(CreateCtx, pfn_clCreateContext, "clCreateContext");
    VCL_SYM(CreateQ, pfn_clCreateCommandQueue, "clCreateCommandQueue");
    VCL_SYM(CreateProg, pfn_clCreateProgramWithSource, "clCreateProgramWithSource");
    VCL_SYM(BuildProg, pfn_clBuildProgram, "clBuildProgram");
    VCL_SYM(CreateKern, pfn_clCreateKernel, "clCreateKernel");
    VCL_SYM(o->CreateBuffer, pfn_clCreateBuffer, "clCreateBuffer");
    VCL_SYM(o->SetKernelArg, pfn_clSetKernelArg, "clSetKernelArg");
    VCL_SYM(o->EnqueueNDRangeKernel, pfn_clEnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    VCL_SYM(o->EnqueueWriteBuffer, pfn_clEnqueueWriteBuffer, "clEnqueueWriteBuffer");
    VCL_SYM(o->EnqueueReadBuffer, pfn_clEnqueueReadBuffer, "clEnqueueReadBuffer");
    VCL_SYM(o->ReleaseMemObject, pfn_clReleaseMemObject, "clReleaseMemObject");
    VCL_SYM(o->ReleaseKernel, pfn_clReleaseKernel, "clReleaseKernel");
    VCL_SYM(o->ReleaseProgram, pfn_clReleaseProgram, "clReleaseProgram");
    VCL_SYM(o->ReleaseCommandQueue, pfn_clReleaseCommandQueue, "clReleaseCommandQueue");
    VCL_SYM(o->ReleaseContext, pfn_clReleaseContext, "clReleaseContext");
    #undef VCL_SYM

    vcl_platform_id plat = NULL; vcl_uint np = 0;
    if (GetPlat(1, &plat, &np) != 0 || np == 0) { vis_ocl_close(o); return false; }
    vcl_device_id dev = NULL; vcl_uint nd = 0;
    if (GetDev(plat, 4ULL /* CL_DEVICE_TYPE_GPU */, 1, &dev, &nd) != 0 || nd == 0) {
        vis_ocl_close(o); return false;
    }
    vcl_int err = 0;
    o->ctx = CreateCtx(NULL, 1, &dev, NULL, NULL, &err);
    if (!o->ctx || err != 0) { vis_ocl_close(o); return false; }
    o->q = CreateQ(o->ctx, dev, 0ULL, &err);
    if (!o->q || err != 0) { vis_ocl_close(o); return false; }
    const char *src = k_vis_ocl_src;
    size_t slen = strlen(src);
    o->prog = CreateProg(o->ctx, 1, &src, &slen, &err);
    if (!o->prog || err != 0) { vis_ocl_close(o); return false; }
    if (BuildProg(o->prog, 1, &dev, "-cl-mad-enable", NULL, NULL) != 0) {
        vis_ocl_close(o); return false;
    }
    o->k_f32    = CreateKern(o->prog, "vis_gemm_f32", &err);
    o->k_f16    = CreateKern(o->prog, "vis_gemm_f16", &err);
    o->k_bf16   = CreateKern(o->prog, "vis_gemm_bf16", &err);
    o->k_q8_0   = CreateKern(o->prog, "vis_gemm_q8_0", &err);
    o->k_q8_row = CreateKern(o->prog, "vis_gemm_q8_row", &err);
    if (!o->k_f32 || !o->k_f16 || !o->k_bf16 || !o->k_q8_0 || !o->k_q8_row) {
        vis_ocl_close(o); return false;
    }
    o->ok = true;
    return true;
}

static bool vis_ocl_gemm(vis_ocl_t *o, uint32_t dtype,
                         const float *X, const void *W, size_t w_bytes, uint32_t rstride,
                         const float *B, float *Y,
                         uint32_t M, uint32_t N, uint32_t K,
                         bool add_res, bool do_gelu) {
    if (!o || !o->ok) return false;
    vcl_kernel kern = NULL;
    if      (dtype == Q4_VDT_F32)    kern = o->k_f32;
    else if (dtype == Q4_VDT_F16)    kern = o->k_f16;
    else if (dtype == Q4_VDT_BF16)   kern = o->k_bf16;
    else if (dtype == Q4_VDT_Q8_0)   kern = o->k_q8_0;
    else if (dtype == Q4_VDT_Q8_ROW) kern = o->k_q8_row;
    else return false;

    const vcl_ulong CL_RO_COPY = (1ULL << 2) | (1ULL << 5); /* READ_ONLY | COPY_HOST_PTR */
    const vcl_ulong CL_RW      = (1ULL << 0);               /* READ_WRITE */
    const vcl_ulong CL_RW_COPY = CL_RW | (1ULL << 5);
    vcl_int err = 0;
    size_t x_bytes = (size_t)M * K * sizeof(float);
    size_t y_bytes = (size_t)M * N * sizeof(float);
    vcl_mem bx = o->CreateBuffer(o->ctx, CL_RO_COPY, x_bytes, (void *)(uintptr_t)X, &err);
    vcl_mem bw = (err == 0) ? o->CreateBuffer(o->ctx, CL_RO_COPY, w_bytes, (void *)(uintptr_t)W, &err) : NULL;
    vcl_mem bb = (err == 0 && B) ? o->CreateBuffer(o->ctx, CL_RO_COPY, (size_t)N * sizeof(float), (void *)(uintptr_t)B, &err) : NULL;
    vcl_mem by = (err == 0) ? o->CreateBuffer(o->ctx, add_res ? CL_RW_COPY : CL_RW, y_bytes, add_res ? (void *)Y : NULL, &err) : NULL;
    bool ok = false;
    if (err == 0 && bx && bw && by) {
        vcl_uint uM = M, uN = N, uK = K, uRS = rstride, uAdd = add_res ? 1u : 0u, uG = do_gelu ? 1u : 0u;
        err |= o->SetKernelArg(kern, 0, sizeof(vcl_mem), &bx);
        err |= o->SetKernelArg(kern, 1, sizeof(vcl_mem), &bw);
        err |= o->SetKernelArg(kern, 2, sizeof(vcl_mem), &bb);
        err |= o->SetKernelArg(kern, 3, sizeof(vcl_mem), &by);
        err |= o->SetKernelArg(kern, 4, sizeof(vcl_uint), &uM);
        err |= o->SetKernelArg(kern, 5, sizeof(vcl_uint), &uN);
        err |= o->SetKernelArg(kern, 6, sizeof(vcl_uint), &uK);
        err |= o->SetKernelArg(kern, 7, sizeof(vcl_uint), &uRS);
        err |= o->SetKernelArg(kern, 8, sizeof(vcl_uint), &uAdd);
        err |= o->SetKernelArg(kern, 9, sizeof(vcl_uint), &uG);
        size_t gsz[2] = { ((size_t)N + 15u) & ~15u, (size_t)M };
        size_t lsz[2] = { 16u, 1u };
        if (err == 0 && o->EnqueueNDRangeKernel(o->q, kern, 2, NULL, gsz, lsz, 0, NULL, NULL) == 0) {
            if (o->EnqueueReadBuffer(o->q, by, 1u, 0, y_bytes, Y, 0, NULL, NULL) == 0) ok = true;
        }
    }
    if (by) o->ReleaseMemObject(by);
    if (bb) o->ReleaseMemObject(bb);
    if (bw) o->ReleaseMemObject(bw);
    if (bx) o->ReleaseMemObject(bx);
    return ok;
}

/* ============================================================================
 * 9. Parallel CPU Primitives (Oryon 6T [2..7] / 8T [2..7,0..1] + Persistent Pool)
 * ========================================================================== */

static inline float vis_gelu_tanh(float z) {
    const float k = 0.7978845608f;
    return 0.5f * z * (1.0f + tanhf(k * z * (1.0f + 0.044715f * z * z)));
}

static inline float vis_gelu_erf(float z) {
    return 0.5f * z * (1.0f + erff(z * 0.70710678118654752440f));
}

/* Fast degree-5 minimax expf(x) (measured max_rel_err <= 3.2e-5 across [-87, 20]):
 *   2^t = 2^n * poly5(f), where t = x * log2(e), n = round(t), f = t - n in [-0.5, 0.5]. */
static inline float vis_fast_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x >  88.0f) x = 88.0f;
    const float log2e = 1.4426950408889634f;
    float t = x * log2e;
    float n = nearbyintf(t);
    float f = t - n;
    float p = 0.0018775767f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    int32_t ni = ((int32_t)n + 127) << 23;
    float pow2n;
    memcpy(&pow2n, &ni, sizeof(pow2n));
    return p * pow2n;
}

#if Q4_VIS_HAVE_NEON
static inline float32x4_t vis_exp_f32x4_neon(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-88.0f);
    const float32x4_t hi = vdupq_n_f32( 88.0f);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    float32x4_t t = vmulq_f32(x, vdupq_n_f32(1.4426950408889634f));
    float32x4_t n = vrndnq_f32(t);
    float32x4_t f = vsubq_f32(t, n);
    float32x4_t p = vdupq_n_f32(0.0018775767f);
    p = vfmaq_f32(vdupq_n_f32(0.0096181291f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.0555041087f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.2402265070f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.6931471806f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, f);
    int32x4_t ni = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ni));
}

static inline float32x4_t vis_gelu_tanh_f32x4_neon(float32x4_t z) {
    /* 0.5 * z * (1 + tanh(u)) = z / (1 + exp(-2u)), clamping -2u to [-20, 20] avoids overflow! */
    const float32x4_t k   = vdupq_n_f32(0.7978845608028654f);
    const float32x4_t c   = vdupq_n_f32(0.044715f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t z2  = vmulq_f32(z, z);
    float32x4_t u   = vmulq_f32(vmulq_f32(k, z), vfmaq_f32(one, c, z2));
    float32x4_t m2u = vminq_f32(vmaxq_f32(vmulq_f32(u, vdupq_n_f32(-2.0f)), vdupq_n_f32(-20.0f)), vdupq_n_f32(20.0f));
    float32x4_t e   = vis_exp_f32x4_neon(m2u);
    return vdivq_f32(z, vaddq_f32(one, e));
}
#endif

#if defined(__ANDROID__) && defined(__aarch64__)
static uint32_t       g_vis_fast_cores[32];
static uint32_t       g_vis_n_fast_cores = 0u;
static pthread_once_t g_vis_topo_once    = PTHREAD_ONCE_INIT;

static void vis_detect_cpu_topology(void) {
    /* #83: Topology-aware core ranking (highest max_freq first, avoiding cpu0 IRQ core when >=4 CPUs)
     * instead of hardcoding SM8850 [2..7] (which fails or pins onto LITTLE cores on non-SM8850 SoCs). */
    long ncpu_l = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t ncpu = (ncpu_l > 0 && ncpu_l <= 32) ? (uint32_t)ncpu_l : 0u;
    if (ncpu == 0u) return;
    struct { uint32_t cpu; uint64_t freq; } cinfo[32];
    uint32_t cnt = 0u;
    for (uint32_t c = 0u; c < ncpu; c++) {
        char path[96];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", c);
        uint64_t khz = 0ULL;
        FILE *f = fopen(path, "r");
        if (f) {
            (void)fscanf(f, "%llu", (unsigned long long *)&khz);
            fclose(f);
        }
        cinfo[cnt].cpu  = c;
        cinfo[cnt].freq = khz;
        cnt++;
    }
    /* Stable descending sort by max_freq; tie-break higher CPU index first (avoids cpu0 IRQ core). */
    for (uint32_t i = 0u; i < cnt; i++) {
        for (uint32_t j = i + 1u; j < cnt; j++) {
            if (cinfo[j].freq > cinfo[i].freq ||
                (cinfo[j].freq == cinfo[i].freq && cinfo[j].cpu > cinfo[i].cpu)) {
                uint32_t tc = cinfo[i].cpu; uint64_t tf = cinfo[i].freq;
                cinfo[i] = cinfo[j];
                cinfo[j].cpu = tc; cinfo[j].freq = tf;
            }
        }
    }
    for (uint32_t i = 0u; i < cnt; i++) g_vis_fast_cores[i] = cinfo[i].cpu;
    g_vis_n_fast_cores = cnt;
}
#endif

static void vis_pin_core(uint32_t tid, uint32_t n_threads) {
#if defined(__ANDROID__) && defined(__aarch64__)
    pthread_once(&g_vis_topo_once, vis_detect_cpu_topology);
    if (g_vis_n_fast_cores == 0u) return;
    (void)n_threads;
    /* Pick fastest non-cpu0 cores first (on SM8850: 2 Prime [6,7] + 4 Perf [5,4,3,2]);
     * only spill onto cpu0 if n_threads >= ncpu. */
    uint32_t pool_n = (g_vis_n_fast_cores >= 4u && n_threads < g_vis_n_fast_cores)
                    ? (g_vis_n_fast_cores - 1u) : g_vis_n_fast_cores;
    uint32_t core = g_vis_fast_cores[tid % pool_n];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((int)core, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)tid;
    (void)n_threads;
#endif
}

/* Persistent per-encode pthread worker pool (pure condvar fast path: live SM8850 A-B-B-A
 * verified 313.6 ms vs 325.1 ms spin-then-futex; eliminates ~137 pthread_create/join and
 * ~220 malloc/free cycles per image; 0 lingering threads after encode). */
typedef void (*vis_pool_fn_t)(void *arg, uint32_t tid, uint32_t nw);

typedef struct vis_pool_s {
    pthread_t       ths[8];
    pthread_mutex_t mu;
    pthread_cond_t  cv_go;
    pthread_cond_t  cv_done;
    vis_pool_fn_t   fn;
    void           *arg;
    uint32_t        nw;
    uint32_t        active_nw;
    uint32_t        gen;
    uint32_t        done_cnt;
    bool            stop;
    bool            inited;
#if defined(__ANDROID__) && defined(__aarch64__)
    cpu_set_t       prev_aff;
    bool            has_prev_aff;
#endif
#if defined(__ANDROID__)
    int32_t                  worker_tids[8];
    uint32_t                 tids_ready;
    void                    *adpf_dl;
    APerformanceHintSession *adpf_sess;
    vis_adpf_close_fn        adpf_close;
    vis_adpf_report_fn       adpf_report;
    int64_t                  adpf_target_ns;
    int64_t                  adpf_min_interval_ns;
    int64_t                  adpf_last_report_ns;
#endif
    int8_t         *xq;
    size_t          xq_cap;
    float          *xd;
    size_t          xd_cap;
} vis_pool_t;

typedef struct {
    vis_pool_t *pool;
    uint32_t    tid;
    uint32_t    pin_nw;
} vis_pool_warg_t;

#if defined(__ANDROID__)
/* #364: Runtime dlopen ADPF performance hint session (0 extra DT_NEEDED) eliminating
 * 13x cold-idle EAS CPU ramp (384 MHz -> 3.63-4.40 GHz) on standalone Vision encode. */
static void vis_adpf_start(vis_pool_t *p, bool gpu_boost) {
    if (!p || p->nw == 0u || p->nw > 8u) return;
    for (uint32_t i = 0u; i < p->nw; i++) {
        if (p->worker_tids[i] <= 0) return;
    }
    void *dl = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) return;
    vis_adpf_get_mgr_fn get_mgr = (vis_adpf_get_mgr_fn)(uintptr_t)dlsym(dl, "APerformanceHint_getManager");
    vis_adpf_create_fn  create  = (vis_adpf_create_fn)(uintptr_t)dlsym(dl, "APerformanceHint_createSession");
    vis_adpf_close_fn   close_f = (vis_adpf_close_fn)(uintptr_t)dlsym(dl, "APerformanceHint_closeSession");
    APerformanceHintManager *mgr = (get_mgr && create && close_f) ? get_mgr() : NULL;
    const int64_t target_ns = 2000000LL; /* 2 ms target -> immediate OPP boost for ~10 ms ViT blocks */
    APerformanceHintSession *sess = mgr ? create(mgr, p->worker_tids, (size_t)p->nw, target_ns) : NULL;
    if (!sess) {
        dlclose(dl);
        return;
    }
    p->adpf_dl              = dl;
    p->adpf_sess            = sess;
    p->adpf_close           = close_f;
    p->adpf_report          = (vis_adpf_report_fn)(uintptr_t)dlsym(dl, "APerformanceHint_reportActualWorkDuration");
    p->adpf_target_ns       = target_ns;
    p->adpf_min_interval_ns = 1000000LL;

    vis_adpf_rate_fn rate_f = (vis_adpf_rate_fn)(uintptr_t)dlsym(dl, "APerformanceHint_getPreferredUpdateRateNanos");
    if (rate_f) {
        int64_t r = rate_f(mgr);
        if (r > 0) p->adpf_min_interval_ns = (r > 10000000LL) ? 10000000LL : r;
    }
    vis_adpf_pref_eff_fn pref_eff = (vis_adpf_pref_eff_fn)(uintptr_t)dlsym(dl, "APerformanceHint_setPreferPowerEfficiency");
    if (pref_eff) (void)pref_eff(sess, false);
    vis_adpf_workload_inc_fn notify_inc = (vis_adpf_workload_inc_fn)(uintptr_t)dlsym(dl, "APerformanceHint_notifyWorkloadIncrease");
    if (notify_inc) (void)notify_inc(sess, true, gpu_boost, "q4_vis");
    /* Immediate overrun report before L0 so API 33-36 PowerHAL PID lifts uclamp_min from cold idle */
    if (p->adpf_report) (void)p->adpf_report(sess, target_ns * 8LL);
    p->adpf_last_report_ns = vis_now_ns();
}

static void vis_adpf_report(vis_pool_t *p, int64_t work_ns) {
    if (!p || !p->adpf_sess || !p->adpf_report) return;
    int64_t now = vis_now_ns();
    if (now - p->adpf_last_report_ns < p->adpf_min_interval_ns) return;
    if (work_ns < 1LL) work_ns = 1LL;
    (void)p->adpf_report(p->adpf_sess, work_ns);
    p->adpf_last_report_ns = now;
}

static void vis_adpf_close(vis_pool_t *p) {
    if (!p) return;
    if (p->adpf_sess && p->adpf_close) {
        p->adpf_close(p->adpf_sess);
        p->adpf_sess = NULL;
    }
    if (p->adpf_dl) {
        dlclose(p->adpf_dl);
        p->adpf_dl = NULL;
    }
    p->adpf_close  = NULL;
    p->adpf_report = NULL;
}
#endif

static void *vis_pool_worker_fn(void *varg) {
    vis_pool_warg_t wa = *(vis_pool_warg_t *)varg;
    free(varg);
    vis_pool_t *p = wa.pool;
    const uint32_t tid = wa.tid;
    vis_pin_core(tid, wa.pin_nw);
#if defined(__ANDROID__)
    pthread_mutex_lock(&p->mu);
    p->worker_tids[tid] = (int32_t)syscall(SYS_gettid);
    p->tids_ready++;
    if (p->tids_ready + 1u >= p->nw) {
        pthread_cond_signal(&p->cv_done);
    }
    pthread_mutex_unlock(&p->mu);
#endif
    uint32_t my_gen = 0u;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == my_gen) {
            pthread_cond_wait(&p->cv_go, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        my_gen = p->gen;
        vis_pool_fn_t fn = p->fn;
        void *arg = p->arg;
        uint32_t anw = p->active_nw;
        pthread_mutex_unlock(&p->mu);

        if (tid < anw && fn) fn(arg, tid, anw);

        pthread_mutex_lock(&p->mu);
        p->done_cnt++;
        if (p->done_cnt + 1u >= p->nw) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void vis_pool_init(vis_pool_t *p, uint32_t n_threads, bool gpu_boost) {
    memset(p, 0, sizeof(*p));
    uint32_t nw = (n_threads > 0u) ? n_threads : 1u;
    if (nw > 8u) nw = 8u;
    p->nw = nw;
#if defined(__ANDROID__) && defined(__aarch64__)
    if (sched_getaffinity(0, sizeof(p->prev_aff), &p->prev_aff) == 0) {
        p->has_prev_aff = true;
    }
#endif
    vis_pin_core(0u, nw);
#if defined(__ANDROID__)
    p->worker_tids[0] = (int32_t)syscall(SYS_gettid);
#else
    (void)gpu_boost;
#endif
    if (nw > 1u) {
        if (pthread_mutex_init(&p->mu, NULL) != 0) {
            p->nw = 1u;
        } else if (pthread_cond_init(&p->cv_go, NULL) != 0) {
            pthread_mutex_destroy(&p->mu);
            p->nw = 1u;
        } else if (pthread_cond_init(&p->cv_done, NULL) != 0) {
            pthread_cond_destroy(&p->cv_go);
            pthread_mutex_destroy(&p->mu);
            p->nw = 1u;
        } else {
            p->inited = true;
            /* Hold p->mu across pthread_create loop so p->nw is finalized before any worker reads it */
            pthread_mutex_lock(&p->mu);
            uint32_t started = 1u;
            for (uint32_t i = 1u; i < nw; i++) {
                vis_pool_warg_t *wa = (vis_pool_warg_t *)malloc(sizeof(*wa));
                if (!wa) break;
                wa->pool = p; wa->tid = i; wa->pin_nw = nw;
                if (pthread_create(&p->ths[i], NULL, vis_pool_worker_fn, wa) != 0) {
                    free(wa);
                    break;
                }
                started++;
            }
            p->nw = started;
#if defined(__ANDROID__)
            while (p->tids_ready + 1u < p->nw) {
                pthread_cond_wait(&p->cv_done, &p->mu);
            }
#endif
            pthread_mutex_unlock(&p->mu);
            if (p->nw <= 1u) {
                pthread_cond_destroy(&p->cv_done);
                pthread_cond_destroy(&p->cv_go);
                pthread_mutex_destroy(&p->mu);
                p->inited = false;
            }
        }
    }
#if defined(__ANDROID__)
    vis_adpf_start(p, gpu_boost);
#endif
}

static void vis_pool_run(vis_pool_t *p, uint32_t req_nw, vis_pool_fn_t fn, void *arg) {
    if (!p || !p->inited || p->nw <= 1u || req_nw <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    uint32_t anw = (req_nw < p->nw) ? req_nw : p->nw;
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->arg = arg;
    p->active_nw = anw;
    p->done_cnt = 0u;
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);

    fn(arg, 0u, anw);

    pthread_mutex_lock(&p->mu);
    while (p->done_cnt + 1u < p->nw) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

static void vis_pool_destroy(vis_pool_t *p) {
    if (!p) return;
#if defined(__ANDROID__)
    vis_adpf_close(p);
#endif
    if (p->inited && p->nw > 1u) {
        pthread_mutex_lock(&p->mu);
        p->stop = true;
        pthread_cond_broadcast(&p->cv_go);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 1u; i < p->nw; i++) {
            pthread_join(p->ths[i], NULL);
        }
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_go);
        pthread_mutex_destroy(&p->mu);
    }
#if defined(__ANDROID__) && defined(__aarch64__)
    if (p->has_prev_aff) {
        (void)sched_setaffinity(0, sizeof(p->prev_aff), &p->prev_aff);
    }
#endif
    free(p->xq);
    free(p->xd);
    memset(p, 0, sizeof(*p));
}

#if Q4_VIS_HAVE_NEON && defined(__ARM_FEATURE_DOTPROD)
static inline float32x4_t vis_f16_load4_f32(const uint8_t *p0, const uint8_t *p1,
                                            const uint8_t *p2, const uint8_t *p3) {
    uint16_t h[4] = {
        vis_rd_u16_le(p0), vis_rd_u16_le(p1),
        vis_rd_u16_le(p2), vis_rd_u16_le(p3)
    };
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float16x4_t hv;
    memcpy(&hv, h, sizeof(hv));
    return vcvt_f32_f16(hv);
#else
    float f[4] = {
        vis_f16_to_f32(h[0]), vis_f16_to_f32(h[1]),
        vis_f16_to_f32(h[2]), vis_f16_to_f32(h[3])
    };
    return vld1q_f32(f);
#endif
}

static inline float vis_f16_load1_f32(const uint8_t *p) {
    uint16_t h = vis_rd_u16_le(p);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 hf;
    memcpy(&hf, &h, sizeof(hf));
    return (float)hf;
#else
    return vis_f16_to_f32(h);
#endif
}

static inline void vis_quant_blk32_q8_0(const float *xb, int8_t *qb, float *db) {
    float32x4_t v0 = vld1q_f32(xb + 0);
    float32x4_t v1 = vld1q_f32(xb + 4);
    float32x4_t v2 = vld1q_f32(xb + 8);
    float32x4_t v3 = vld1q_f32(xb + 12);
    float32x4_t v4 = vld1q_f32(xb + 16);
    float32x4_t v5 = vld1q_f32(xb + 20);
    float32x4_t v6 = vld1q_f32(xb + 24);
    float32x4_t v7 = vld1q_f32(xb + 28);
    float32x4_t m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    float32x4_t m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    float32x4_t m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    float32x4_t m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
    if (amax > 0.0f) {
        *db = amax * (1.0f / 127.0f);
        float32x4_t vi = vdupq_n_f32(127.0f / amax);
        int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vi))));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vi))));
        int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vi))));
        int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vi))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vi))));
        vst1q_s8(qb + 0,  vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        vst1q_s8(qb + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
    } else {
        int8x16_t z8 = vdupq_n_s8(0);
        *db = 0.0f;
        vst1q_s8(qb + 0,  z8);
        vst1q_s8(qb + 16, z8);
    }
}

typedef struct {
    const float *X;
    uint32_t M, K, nblk;
    int8_t *xq;
    float  *xd;
} vis_quant_task_t;

static void vis_quant_mat_q8_0_worker(void *varg, uint32_t tid, uint32_t nw) {
    const vis_quant_task_t *qt = (const vis_quant_task_t *)varg;
    const uint32_t M = qt->M, K = qt->K, nblk = qt->nblk;
    const uint32_t nfull = K / 32u;
    const uint32_t tail  = K % 32u;
#if defined(Q4_VIS_HAVE_I8MM_KERNELS)
    if (vis_use_i8mm()) {
        /* B4 i8mm: pre-pack token pairs (2p, 2p+1) for M_main = M & ~3u into 2x8 SMMLA blocks
         * (4 x int8x16_t per block) so the hot 4x4 kernel needs zero activation vzip ops! */
        const uint32_t m_main = M & ~3u;
        const uint32_t npairs = m_main >> 1;
        for (uint32_t p = tid; p < npairs; p += nw) {
            const float *xr0 = qt->X + (size_t)(p * 2u + 0u) * K;
            const float *xr1 = qt->X + (size_t)(p * 2u + 1u) * K;
            int8_t *qp = qt->xq + (size_t)p * nblk * 64u;
            float  *dp = qt->xd + (size_t)p * nblk * 2u;
            for (uint32_t b = 0u; b < nfull; b++) {
                int8_t q0[32], q1[32];
                float d0 = 0.0f, d1 = 0.0f;
                vis_quant_blk32_q8_0(xr0 + (size_t)b * 32u, q0, &d0);
                vis_quant_blk32_q8_0(xr1 + (size_t)b * 32u, q1, &d1);
                int64x2_t a0 = vreinterpretq_s64_s8(vld1q_s8(q0 + 0));
                int64x2_t a1 = vreinterpretq_s64_s8(vld1q_s8(q0 + 16));
                int64x2_t b0 = vreinterpretq_s64_s8(vld1q_s8(q1 + 0));
                int64x2_t b1 = vreinterpretq_s64_s8(vld1q_s8(q1 + 16));
                int8_t *dst = qp + (size_t)b * 64u;
                vst1q_s8(dst + 0,  vreinterpretq_s8_s64(vzip1q_s64(a0, b0)));
                vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(a0, b0)));
                vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(a1, b1)));
                vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(a1, b1)));
                dp[(size_t)b * 2u + 0u] = d0;
                dp[(size_t)b * 2u + 1u] = d1;
            }
            if (tail > 0u) {
                float t0[32], t1[32];
                int8_t q0[32], q1[32];
                float d0 = 0.0f, d1 = 0.0f;
                memset(t0, 0, sizeof(t0)); memset(t1, 0, sizeof(t1));
                memcpy(t0, xr0 + (size_t)nfull * 32u, (size_t)tail * sizeof(float));
                memcpy(t1, xr1 + (size_t)nfull * 32u, (size_t)tail * sizeof(float));
                vis_quant_blk32_q8_0(t0, q0, &d0);
                vis_quant_blk32_q8_0(t1, q1, &d1);
                int64x2_t a0 = vreinterpretq_s64_s8(vld1q_s8(q0 + 0));
                int64x2_t a1 = vreinterpretq_s64_s8(vld1q_s8(q0 + 16));
                int64x2_t b0 = vreinterpretq_s64_s8(vld1q_s8(q1 + 0));
                int64x2_t b1 = vreinterpretq_s64_s8(vld1q_s8(q1 + 16));
                int8_t *dst = qp + (size_t)nfull * 64u;
                vst1q_s8(dst + 0,  vreinterpretq_s8_s64(vzip1q_s64(a0, b0)));
                vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(a0, b0)));
                vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(a1, b1)));
                vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(a1, b1)));
                dp[(size_t)nfull * 2u + 0u] = d0;
                dp[(size_t)nfull * 2u + 1u] = d1;
            }
        }
        if (tid == 0u) {
            for (uint32_t t = m_main; t < M; t++) {
                const float *xr = qt->X + (size_t)t * K;
                int8_t *qr = qt->xq + (size_t)t * nblk * 32u;
                float  *dr = qt->xd + (size_t)t * nblk;
                for (uint32_t b = 0u; b < nfull; b++) {
                    vis_quant_blk32_q8_0(xr + (size_t)b * 32u, qr + (size_t)b * 32u, dr + b);
                }
                if (tail > 0u) {
                    float tmp[32];
                    memset(tmp, 0, sizeof(tmp));
                    memcpy(tmp, xr + (size_t)nfull * 32u, (size_t)tail * sizeof(float));
                    vis_quant_blk32_q8_0(tmp, qr + (size_t)nfull * 32u, dr + nfull);
                }
            }
        }
        return;
    }
#endif
    for (uint32_t t = tid; t < M; t += nw) {
        const float *xr = qt->X + (size_t)t * K;
        int8_t *qr = qt->xq + (size_t)t * nblk * 32u;
        float  *dr = qt->xd + (size_t)t * nblk;
        for (uint32_t b = 0u; b < nfull; b++) {
            vis_quant_blk32_q8_0(xr + (size_t)b * 32u, qr + (size_t)b * 32u, dr + b);
        }
        if (tail > 0u) {
            float tmp[32];
            memset(tmp, 0, sizeof(tmp));
            memcpy(tmp, xr + (size_t)nfull * 32u, (size_t)tail * sizeof(float));
            vis_quant_blk32_q8_0(tmp, qr + (size_t)nfull * 32u, dr + nfull);
        }
    }
}

#if defined(Q4_VIS_HAVE_I8MM_KERNELS)
/* B4 ARMv8.4 i8mm SMMLA 4-row x 4-token micro-kernel:
 * 16x vmmlaq_s32 (512 int8 MACs/block, 2x SDOT MAC/insn), ZERO vaddvq_s32 reductions! */
static Q4_VIS_I8MM_FUNC_ATTR void vis_dot_q8_0_i8mm_4x4(
                                  const uint8_t *w0, const uint8_t *w1,
                                  const uint8_t *w2, const uint8_t *w3,
                                  const int8_t *xp01, const int8_t *xp23,
                                  const float *xd01, const float *xd23,
                                  uint32_t nblk, float out[4][4]) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc00 = vdupq_n_f32(0.0f); /* [r0t0, r0t1, r1t0, r1t1] */
    float32x4_t acc01 = vdupq_n_f32(0.0f); /* [r0t2, r0t3, r1t2, r1t3] */
    float32x4_t acc10 = vdupq_n_f32(0.0f); /* [r2t0, r2t1, r3t0, r3t1] */
    float32x4_t acc11 = vdupq_n_f32(0.0f); /* [r2t2, r2t3, r3t2, r3t3] */
    for (uint32_t b = 0u; b < nblk; b++) {
        const size_t wo = (size_t)b * Q4_VIS_Q8_0_BLOCK_BYTES;
        const size_t xo = (size_t)b * 64u;
        const uint8_t *p0 = w0 + wo, *p1 = w1 + wo, *p2 = w2 + wo, *p3 = w3 + wo;
        float32x4_t w_sc   = vis_f16_load4_f32(p0, p1, p2, p3);
        float32x4_t w01_sc = vzip1q_f32(w_sc, w_sc); /* [dw0, dw0, dw1, dw1] */
        float32x4_t w23_sc = vzip2q_f32(w_sc, w_sc); /* [dw2, dw2, dw3, dw3] */
        float32x2_t d01    = vld1_f32(xd01 + (size_t)b * 2u);
        float32x2_t d23    = vld1_f32(xd23 + (size_t)b * 2u);
        float32x4_t x01_sc = vcombine_f32(d01, d01); /* [dx0, dx1, dx0, dx1] */
        float32x4_t x23_sc = vcombine_f32(d23, d23); /* [dx2, dx3, dx2, dx3] */

        int8x16_t xa0 = vld1q_s8(xp01 + xo + 0);
        int8x16_t xa1 = vld1q_s8(xp01 + xo + 16);
        int8x16_t xa2 = vld1q_s8(xp01 + xo + 32);
        int8x16_t xa3 = vld1q_s8(xp01 + xo + 48);
        int8x16_t xb0 = vld1q_s8(xp23 + xo + 0);
        int8x16_t xb1 = vld1q_s8(xp23 + xo + 16);
        int8x16_t xb2 = vld1q_s8(xp23 + xo + 32);
        int8x16_t xb3 = vld1q_s8(xp23 + xo + 48);

        /* Rows 0 & 1 */
        int64x2_t r0l = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 2)));
        int64x2_t r1l = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 2)));
        int64x2_t r0h = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 18)));
        int64x2_t r1h = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 18)));
        int8x16_t w01_0 = vreinterpretq_s8_s64(vzip1q_s64(r0l, r1l));
        int8x16_t w01_1 = vreinterpretq_s8_s64(vzip2q_s64(r0l, r1l));
        int8x16_t w01_2 = vreinterpretq_s8_s64(vzip1q_s64(r0h, r1h));
        int8x16_t w01_3 = vreinterpretq_s8_s64(vzip2q_s64(r0h, r1h));
        int32x4_t s00 = vmmlaq_s32(z,   w01_0, xa0);
        int32x4_t s01 = vmmlaq_s32(z,   w01_0, xb0);
        s00 = vmmlaq_s32(s00, w01_1, xa1);
        s01 = vmmlaq_s32(s01, w01_1, xb1);
        s00 = vmmlaq_s32(s00, w01_2, xa2);
        s01 = vmmlaq_s32(s01, w01_2, xb2);
        s00 = vmmlaq_s32(s00, w01_3, xa3);
        s01 = vmmlaq_s32(s01, w01_3, xb3);
        acc00 = vfmaq_f32(acc00, vcvtq_f32_s32(s00), vmulq_f32(w01_sc, x01_sc));
        acc01 = vfmaq_f32(acc01, vcvtq_f32_s32(s01), vmulq_f32(w01_sc, x23_sc));

        /* Rows 2 & 3 */
        int64x2_t r2l = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p2 + 2)));
        int64x2_t r3l = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p3 + 2)));
        int64x2_t r2h = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p2 + 18)));
        int64x2_t r3h = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p3 + 18)));
        int8x16_t w23_0 = vreinterpretq_s8_s64(vzip1q_s64(r2l, r3l));
        int8x16_t w23_1 = vreinterpretq_s8_s64(vzip2q_s64(r2l, r3l));
        int8x16_t w23_2 = vreinterpretq_s8_s64(vzip1q_s64(r2h, r3h));
        int8x16_t w23_3 = vreinterpretq_s8_s64(vzip2q_s64(r2h, r3h));
        int32x4_t s10 = vmmlaq_s32(z,   w23_0, xa0);
        int32x4_t s11 = vmmlaq_s32(z,   w23_0, xb0);
        s10 = vmmlaq_s32(s10, w23_1, xa1);
        s11 = vmmlaq_s32(s11, w23_1, xb1);
        s10 = vmmlaq_s32(s10, w23_2, xa2);
        s11 = vmmlaq_s32(s11, w23_2, xb2);
        s10 = vmmlaq_s32(s10, w23_3, xa3);
        s11 = vmmlaq_s32(s11, w23_3, xb3);
        acc10 = vfmaq_f32(acc10, vcvtq_f32_s32(s10), vmulq_f32(w23_sc, x01_sc));
        acc11 = vfmaq_f32(acc11, vcvtq_f32_s32(s11), vmulq_f32(w23_sc, x23_sc));
    }
    out[0][0] = vgetq_lane_f32(acc00, 0); out[0][1] = vgetq_lane_f32(acc00, 1);
    out[1][0] = vgetq_lane_f32(acc00, 2); out[1][1] = vgetq_lane_f32(acc00, 3);
    out[0][2] = vgetq_lane_f32(acc01, 0); out[0][3] = vgetq_lane_f32(acc01, 1);
    out[1][2] = vgetq_lane_f32(acc01, 2); out[1][3] = vgetq_lane_f32(acc01, 3);
    out[2][0] = vgetq_lane_f32(acc10, 0); out[2][1] = vgetq_lane_f32(acc10, 1);
    out[3][0] = vgetq_lane_f32(acc10, 2); out[3][1] = vgetq_lane_f32(acc10, 3);
    out[2][2] = vgetq_lane_f32(acc11, 0); out[2][3] = vgetq_lane_f32(acc11, 1);
    out[3][2] = vgetq_lane_f32(acc11, 2); out[3][3] = vgetq_lane_f32(acc11, 3);
}

static Q4_VIS_I8MM_FUNC_ATTR void vis_dot_q8_0_i8mm_1x4(
                                  const uint8_t *w0,
                                  const int8_t *xp01, const int8_t *xp23,
                                  const float *xd01, const float *xd23,
                                  uint32_t nblk, float out4[4]) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x2_t acc01 = vdup_n_f32(0.0f);
    float32x2_t acc23 = vdup_n_f32(0.0f);
    for (uint32_t b = 0u; b < nblk; b++) {
        const uint8_t *p0 = w0 + (size_t)b * Q4_VIS_Q8_0_BLOCK_BYTES;
        const size_t xo = (size_t)b * 64u;
        float dw = vis_f16_load1_f32(p0);
        int64x2_t rl = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 2)));
        int64x2_t rh = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 18)));
        int8x16_t ww0 = vreinterpretq_s8_s64(vzip1q_s64(rl, rl));
        int8x16_t ww1 = vreinterpretq_s8_s64(vzip2q_s64(rl, rl));
        int8x16_t ww2 = vreinterpretq_s8_s64(vzip1q_s64(rh, rh));
        int8x16_t ww3 = vreinterpretq_s8_s64(vzip2q_s64(rh, rh));
        int32x4_t s0 = vmmlaq_s32(z,  ww0, vld1q_s8(xp01 + xo + 0));
        int32x4_t s1 = vmmlaq_s32(z,  ww0, vld1q_s8(xp23 + xo + 0));
        s0 = vmmlaq_s32(s0, ww1, vld1q_s8(xp01 + xo + 16));
        s1 = vmmlaq_s32(s1, ww1, vld1q_s8(xp23 + xo + 16));
        s0 = vmmlaq_s32(s0, ww2, vld1q_s8(xp01 + xo + 32));
        s1 = vmmlaq_s32(s1, ww2, vld1q_s8(xp23 + xo + 32));
        s0 = vmmlaq_s32(s0, ww3, vld1q_s8(xp01 + xo + 48));
        s1 = vmmlaq_s32(s1, ww3, vld1q_s8(xp23 + xo + 48));
        float32x2_t dw2 = vdup_n_f32(dw);
        acc01 = vfma_f32(acc01, vcvt_f32_s32(vget_low_s32(s0)), vmul_f32(dw2, vld1_f32(xd01 + (size_t)b * 2u)));
        acc23 = vfma_f32(acc23, vcvt_f32_s32(vget_low_s32(s1)), vmul_f32(dw2, vld1_f32(xd23 + (size_t)b * 2u)));
    }
    vst1_f32(out4 + 0, acc01);
    vst1_f32(out4 + 2, acc23);
}
#endif
#if !defined(Q4_VIS_ARM64_I8MM)
/* 4-row x 4-token ARMv8.2-A SDOT micro-kernel: 512 int8 MACs/iter, 21/32 vec regs (0 spills). */
static void vis_dot_q8_0_sdot_4x4(const uint8_t *w0, const uint8_t *w1,
                                  const uint8_t *w2, const uint8_t *w3,
                                  const int8_t *x0, const int8_t *x1,
                                  const int8_t *x2, const int8_t *x3,
                                  const float *xd0, const float *xd1,
                                  const float *xd2, const float *xd3,
                                  uint32_t nblk, float out[4][4]) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nblk; b++) {
        float32x4_t dw = vis_f16_load4_f32(w0, w1, w2, w3);
        float dxa[4] = { xd0[b], xd1[b], xd2[b], xd3[b] };
        float32x4_t dx = vld1q_f32(dxa);
        int8x16_t x0a = vld1q_s8(x0), x0b = vld1q_s8(x0 + 16);
        int8x16_t x1a = vld1q_s8(x1), x1b = vld1q_s8(x1 + 16);
        int8x16_t x2a = vld1q_s8(x2), x2b = vld1q_s8(x2 + 16);
        int8x16_t x3a = vld1q_s8(x3), x3b = vld1q_s8(x3 + 16);
#define VIS_SDOT_ROW(acc, wp, lane) do { \
    int8x16_t wa = vld1q_s8((const int8_t *)((wp) + 2)); \
    int8x16_t wb = vld1q_s8((const int8_t *)((wp) + 18)); \
    int32x4_t p0 = vdotq_s32(vdotq_s32(z, wa, x0a), wb, x0b); \
    int32x4_t p1 = vdotq_s32(vdotq_s32(z, wa, x1a), wb, x1b); \
    int32x4_t p2 = vdotq_s32(vdotq_s32(z, wa, x2a), wb, x2b); \
    int32x4_t p3 = vdotq_s32(vdotq_s32(z, wa, x3a), wb, x3b); \
    int32x4_t s4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)); \
    (acc) = vfmaq_f32((acc), vcvtq_f32_s32(s4), vmulq_laneq_f32(dx, dw, (lane))); \
} while (0)
        VIS_SDOT_ROW(a0, w0, 0);
        VIS_SDOT_ROW(a1, w1, 1);
        VIS_SDOT_ROW(a2, w2, 2);
        VIS_SDOT_ROW(a3, w3, 3);
#undef VIS_SDOT_ROW
        w0 += Q4_VIS_Q8_0_BLOCK_BYTES; w1 += Q4_VIS_Q8_0_BLOCK_BYTES;
        w2 += Q4_VIS_Q8_0_BLOCK_BYTES; w3 += Q4_VIS_Q8_0_BLOCK_BYTES;
        x0 += 32; x1 += 32; x2 += 32; x3 += 32;
    }
    vst1q_f32(out[0], a0);
    vst1q_f32(out[1], a1);
    vst1q_f32(out[2], a2);
    vst1q_f32(out[3], a3);
}

static void vis_dot_q8_0_sdot_1x4(const uint8_t *w0,
                                  const int8_t *x0, const int8_t *x1,
                                  const int8_t *x2, const int8_t *x3,
                                  const float *xd0, const float *xd1,
                                  const float *xd2, const float *xd3,
                                  uint32_t nblk, float out[4]) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nblk; b++) {
        float dw = vis_f16_load1_f32(w0);
        float dxa[4] = { xd0[b], xd1[b], xd2[b], xd3[b] };
        int8x16_t wa = vld1q_s8((const int8_t *)(w0 + 2));
        int8x16_t wb = vld1q_s8((const int8_t *)(w0 + 18));
        int32x4_t p0 = vdotq_s32(vdotq_s32(z, wa, vld1q_s8(x0)), wb, vld1q_s8(x0 + 16));
        int32x4_t p1 = vdotq_s32(vdotq_s32(z, wa, vld1q_s8(x1)), wb, vld1q_s8(x1 + 16));
        int32x4_t p2 = vdotq_s32(vdotq_s32(z, wa, vld1q_s8(x2)), wb, vld1q_s8(x2 + 16));
        int32x4_t p3 = vdotq_s32(vdotq_s32(z, wa, vld1q_s8(x3)), wb, vld1q_s8(x3 + 16));
        int32x4_t s4 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(s4), vmulq_n_f32(vld1q_f32(dxa), dw));
        w0 += Q4_VIS_Q8_0_BLOCK_BYTES;
        x0 += 32; x1 += 32; x2 += 32; x3 += 32;
    }
    vst1q_f32(out, acc);
}
#endif

static float vis_dot_q8_0_sdot_1x1(const uint8_t *w0, const int8_t *x0,
                                   const float *xd0, uint32_t nblk) {
    const int32x4_t z = vdupq_n_s32(0);
    float sum = 0.0f;
    for (uint32_t b = 0; b < nblk; b++) {
        float dw = vis_f16_load1_f32(w0);
        int8x16_t wa = vld1q_s8((const int8_t *)(w0 + 2));
        int8x16_t wb = vld1q_s8((const int8_t *)(w0 + 18));
        int32x4_t p = vdotq_s32(vdotq_s32(z, wa, vld1q_s8(x0)), wb, vld1q_s8(x0 + 16));
        sum += (dw * xd0[b]) * (float)vaddvq_s32(p);
        w0 += Q4_VIS_Q8_0_BLOCK_BYTES;
        x0 += 32;
    }
    return sum;
}
#endif

typedef struct {
    uint32_t dtype, M, N, K, rstride, nblk;
    const float *X, *B, *xd;
    const int8_t *xq;
    const uint8_t *W;
    float *Y;
    bool add_res, do_gelu;
    _Atomic uint32_t next_o;
    uint32_t tid;
} gemm_task_t;

static void gemm_run_worker(void *varg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    gemm_task_t *tk = (gemm_task_t *)varg;
    const uint32_t M = tk->M, N = tk->N, K = tk->K, rs = tk->rstride;
#if Q4_VIS_HAVE_NEON && defined(__ARM_FEATURE_DOTPROD)
    if (tk->xq && tk->xd) {
        const uint32_t nblk = tk->nblk;
        const size_t xq_rs = (size_t)nblk * 32u;
        const size_t xd_rs = (size_t)nblk;
        for (;;) {
            uint32_t o0 = atomic_fetch_add_explicit(&tk->next_o, 16u, memory_order_relaxed);
            if (o0 >= N) break;
            uint32_t o1 = (o0 + 16u < N) ? (o0 + 16u) : N;
            uint32_t o = o0;
            for (; o + 4u <= o1; o += 4u) {
                const uint8_t *w0 = tk->W + (size_t)(o + 0u) * rs;
                const uint8_t *w1 = tk->W + (size_t)(o + 1u) * rs;
                const uint8_t *w2 = tk->W + (size_t)(o + 2u) * rs;
                const uint8_t *w3 = tk->W + (size_t)(o + 3u) * rs;
                float bv0 = tk->B ? tk->B[o + 0u] : 0.0f;
                float bv1 = tk->B ? tk->B[o + 1u] : 0.0f;
                float bv2 = tk->B ? tk->B[o + 2u] : 0.0f;
                float bv3 = tk->B ? tk->B[o + 3u] : 0.0f;
                float bva[4] = { bv0, bv1, bv2, bv3 };
                uint32_t t = 0u;
                for (; t + 4u <= M; t += 4u) {
                    float r44[4][4];
#if defined(Q4_VIS_ARM64_I8MM)
                    const uint32_t p0 = t >> 1;
                    vis_dot_q8_0_i8mm_4x4(w0, w1, w2, w3,
                                          tk->xq + (size_t)(p0 + 0u) * nblk * 64u,
                                          tk->xq + (size_t)(p0 + 1u) * nblk * 64u,
                                          tk->xd + (size_t)(p0 + 0u) * nblk * 2u,
                                          tk->xd + (size_t)(p0 + 1u) * nblk * 2u,
                                          nblk, r44);
#elif defined(Q4_VIS_ARM64_I8MM_RT)
                    if (vis_use_i8mm()) {
                        const uint32_t p0 = t >> 1;
                        vis_dot_q8_0_i8mm_4x4(w0, w1, w2, w3,
                                              tk->xq + (size_t)(p0 + 0u) * nblk * 64u,
                                              tk->xq + (size_t)(p0 + 1u) * nblk * 64u,
                                              tk->xd + (size_t)(p0 + 0u) * nblk * 2u,
                                              tk->xd + (size_t)(p0 + 1u) * nblk * 2u,
                                              nblk, r44);
                    } else {
                        vis_dot_q8_0_sdot_4x4(w0, w1, w2, w3,
                                              tk->xq + (size_t)(t + 0u) * xq_rs,
                                              tk->xq + (size_t)(t + 1u) * xq_rs,
                                              tk->xq + (size_t)(t + 2u) * xq_rs,
                                              tk->xq + (size_t)(t + 3u) * xq_rs,
                                              tk->xd + (size_t)(t + 0u) * xd_rs,
                                              tk->xd + (size_t)(t + 1u) * xd_rs,
                                              tk->xd + (size_t)(t + 2u) * xd_rs,
                                              tk->xd + (size_t)(t + 3u) * xd_rs,
                                              nblk, r44);
                    }
#else
                    vis_dot_q8_0_sdot_4x4(w0, w1, w2, w3,
                                          tk->xq + (size_t)(t + 0u) * xq_rs,
                                          tk->xq + (size_t)(t + 1u) * xq_rs,
                                          tk->xq + (size_t)(t + 2u) * xq_rs,
                                          tk->xq + (size_t)(t + 3u) * xq_rs,
                                          tk->xd + (size_t)(t + 0u) * xd_rs,
                                          tk->xd + (size_t)(t + 1u) * xd_rs,
                                          tk->xd + (size_t)(t + 2u) * xd_rs,
                                          tk->xd + (size_t)(t + 3u) * xd_rs,
                                          nblk, r44);
#endif
                    float32x4_t vbv = vld1q_f32(bva);
                    for (uint32_t i = 0; i < 4u; i++) {
                        float *yr = tk->Y + (size_t)(t + i) * N + o;
                        float rv[4] = { r44[0][i], r44[1][i], r44[2][i], r44[3][i] };
                        float32x4_t vv = vaddq_f32(vld1q_f32(rv), vbv);
                        if (tk->do_gelu) vv = vis_gelu_tanh_f32x4_neon(vv);
                        if (tk->add_res) vv = vaddq_f32(vld1q_f32(yr), vv);
                        vst1q_f32(yr, vv);
                    }
                }
                for (; t < M; t++) {
                    const int8_t *xqt = tk->xq + (size_t)t * xq_rs;
                    const float  *xdt = tk->xd + (size_t)t * xd_rs;
                    const uint8_t *ws[4] = { w0, w1, w2, w3 };
                    float *yr = tk->Y + (size_t)t * N + o;
                    for (uint32_t r = 0; r < 4u; r++) {
                        float v = vis_dot_q8_0_sdot_1x1(ws[r], xqt, xdt, nblk) + bva[r];
                        if (tk->do_gelu) v = vis_gelu_tanh(v);
                        yr[r] = tk->add_res ? (yr[r] + v) : v;
                    }
                }
            }
            for (; o < o1; o++) {
                const uint8_t *wr = tk->W + (size_t)o * rs;
                float bv = tk->B ? tk->B[o] : 0.0f;
                uint32_t t = 0u;
                for (; t + 4u <= M; t += 4u) {
                    float r4[4];
#if defined(Q4_VIS_ARM64_I8MM)
                    const uint32_t p0 = t >> 1;
                    vis_dot_q8_0_i8mm_1x4(wr,
                                          tk->xq + (size_t)(p0 + 0u) * nblk * 64u,
                                          tk->xq + (size_t)(p0 + 1u) * nblk * 64u,
                                          tk->xd + (size_t)(p0 + 0u) * nblk * 2u,
                                          tk->xd + (size_t)(p0 + 1u) * nblk * 2u,
                                          nblk, r4);
#elif defined(Q4_VIS_ARM64_I8MM_RT)
                    if (vis_use_i8mm()) {
                        const uint32_t p0 = t >> 1;
                        vis_dot_q8_0_i8mm_1x4(wr,
                                              tk->xq + (size_t)(p0 + 0u) * nblk * 64u,
                                              tk->xq + (size_t)(p0 + 1u) * nblk * 64u,
                                              tk->xd + (size_t)(p0 + 0u) * nblk * 2u,
                                              tk->xd + (size_t)(p0 + 1u) * nblk * 2u,
                                              nblk, r4);
                    } else {
                        vis_dot_q8_0_sdot_1x4(wr,
                                              tk->xq + (size_t)(t + 0u) * xq_rs,
                                              tk->xq + (size_t)(t + 1u) * xq_rs,
                                              tk->xq + (size_t)(t + 2u) * xq_rs,
                                              tk->xq + (size_t)(t + 3u) * xq_rs,
                                              tk->xd + (size_t)(t + 0u) * xd_rs,
                                              tk->xd + (size_t)(t + 1u) * xd_rs,
                                              tk->xd + (size_t)(t + 2u) * xd_rs,
                                              tk->xd + (size_t)(t + 3u) * xd_rs,
                                              nblk, r4);
                    }
#else
                    vis_dot_q8_0_sdot_1x4(wr,
                                          tk->xq + (size_t)(t + 0u) * xq_rs,
                                          tk->xq + (size_t)(t + 1u) * xq_rs,
                                          tk->xq + (size_t)(t + 2u) * xq_rs,
                                          tk->xq + (size_t)(t + 3u) * xq_rs,
                                          tk->xd + (size_t)(t + 0u) * xd_rs,
                                          tk->xd + (size_t)(t + 1u) * xd_rs,
                                          tk->xd + (size_t)(t + 2u) * xd_rs,
                                          tk->xd + (size_t)(t + 3u) * xd_rs,
                                          nblk, r4);
#endif
                    for (uint32_t i = 0; i < 4u; i++) {
                        float v = r4[i] + bv;
                        if (tk->do_gelu) v = vis_gelu_tanh(v);
                        size_t yi = (size_t)(t + i) * N + o;
                        tk->Y[yi] = tk->add_res ? (tk->Y[yi] + v) : v;
                    }
                }
                for (; t < M; t++) {
                    float v = vis_dot_q8_0_sdot_1x1(wr,
                                                    tk->xq + (size_t)t * xq_rs,
                                                    tk->xd + (size_t)t * xd_rs,
                                                    nblk) + bv;
                    if (tk->do_gelu) v = vis_gelu_tanh(v);
                    size_t yi = (size_t)t * N + o;
                    tk->Y[yi] = tk->add_res ? (tk->Y[yi] + v) : v;
                }
            }
        }
        return;
    }
#endif
    for (;;) {
        uint32_t o0 = atomic_fetch_add_explicit(&tk->next_o, 16u, memory_order_relaxed);
        if (o0 >= N) break;
        uint32_t o1 = (o0 + 16u < N) ? (o0 + 16u) : N;
        for (uint32_t o = o0; o < o1; o++) {
            const uint8_t *wr = tk->W + (size_t)o * rs;
            float bv = tk->B ? tk->B[o] : 0.0f;
            uint32_t t = 0u;
            for (; t + 4u <= M; t += 4u) {
                float r4[4];
                vis_dot_row_4x(tk->dtype, wr,
                               tk->X + (size_t)(t + 0u) * K,
                               tk->X + (size_t)(t + 1u) * K,
                               tk->X + (size_t)(t + 2u) * K,
                               tk->X + (size_t)(t + 3u) * K, K, r4);
                for (uint32_t i = 0; i < 4u; i++) {
                    float v = r4[i] + bv;
                    if (tk->do_gelu) v = vis_gelu_tanh(v);
                    size_t yi = (size_t)(t + i) * N + o;
                    tk->Y[yi] = tk->add_res ? (tk->Y[yi] + v) : v;
                }
            }
            for (; t < M; t++) {
                float v = q4_vis_dot_row_f32(tk->dtype, wr, tk->X + (size_t)t * K, K) + bv;
                if (tk->do_gelu) v = vis_gelu_tanh(v);
                size_t yi = (size_t)t * N + o;
                tk->Y[yi] = tk->add_res ? (tk->Y[yi] + v) : v;
            }
        }
    }
}

static void vis_linear(vis_ocl_t *ocl, vis_pool_t *pool, uint32_t n_threads, uint32_t dtype,
                       const float *X, const void *W, size_t w_bytes, uint32_t rstride,
                       const float *B, float *Y,
                       uint32_t M, uint32_t N, uint32_t K,
                       bool add_res, bool do_gelu) {
    if (ocl && ocl->ok && M >= 16u && (uint64_t)M * N * K >= 1000000ULL) {
        if (vis_ocl_gemm(ocl, dtype, X, W, w_bytes, rstride, B, Y, M, N, K, add_res, do_gelu)) {
            return;
        }
    }
    int8_t *xq_buf = NULL;
    float  *xd_buf = NULL;
    bool    own_scratch = false;
    uint32_t nblk  = 0u;
#if Q4_VIS_HAVE_NEON && defined(__ARM_FEATURE_DOTPROD)
    if (dtype == Q4_VDT_Q8_0 && M >= 4u && K > 0u) {
        nblk = (K + 31u) / 32u;
        if ((size_t)rstride >= (size_t)nblk * Q4_VIS_Q8_0_BLOCK_BYTES &&
            w_bytes >= (size_t)N * (size_t)rstride) {
            size_t qbytes = (size_t)M * (size_t)nblk * 32u;
            size_t dbytes = (size_t)M * (size_t)nblk * sizeof(float);
            if (pool) {
                if (pool->xq_cap < qbytes) {
                    int8_t *nq = (int8_t *)realloc(pool->xq, qbytes);
                    if (nq) { pool->xq = nq; pool->xq_cap = qbytes; }
                }
                if (pool->xd_cap < dbytes) {
                    float *nd = (float *)realloc(pool->xd, dbytes);
                    if (nd) { pool->xd = nd; pool->xd_cap = dbytes; }
                }
                if (pool->xq_cap >= qbytes && pool->xd_cap >= dbytes) {
                    xq_buf = pool->xq;
                    xd_buf = pool->xd;
                }
            }
            if (!xq_buf || !xd_buf) {
                xq_buf = (int8_t *)malloc(qbytes);
                xd_buf = (float  *)malloc(dbytes);
                own_scratch = true;
            }
            if (xq_buf && xd_buf) {
                vis_quant_task_t qt = { X, M, K, nblk, xq_buf, xd_buf };
                uint32_t qnw = (M >= 16u && n_threads > 1u) ? n_threads : 1u;
                vis_pool_run(pool, qnw, vis_quant_mat_q8_0_worker, &qt);
            } else {
                if (own_scratch) { free(xq_buf); free(xd_buf); }
                xq_buf = NULL; xd_buf = NULL; own_scratch = false;
            }
        }
    }
#endif
    gemm_task_t tk;
    tk.dtype = dtype; tk.M = M; tk.N = N; tk.K = K; tk.rstride = rstride; tk.nblk = nblk;
    tk.X = X; tk.W = (const uint8_t *)W; tk.B = B; tk.Y = Y;
    tk.xq = xq_buf; tk.xd = xd_buf;
    tk.add_res = add_res; tk.do_gelu = do_gelu;
    atomic_init(&tk.next_o, 0u);
    uint32_t nw = (n_threads > 1u && N >= 32u && (uint64_t)M * N * K >= 65536ULL) ? n_threads : 1u;
    if (nw > 8u) nw = 8u;
    vis_pool_run(pool, nw, gemm_run_worker, &tk);
    if (own_scratch) {
        free(xq_buf);
        free(xd_buf);
    }
}

static void vis_layernorm_range(const float *x, const float *w, const float *b,
                                float *y, uint32_t t0, uint32_t t1, uint32_t D, float eps) {
    for (uint32_t t = t0; t < t1; t++) {
        const float *xr = x + (size_t)t * D;
        float *yr = y + (size_t)t * D;
        uint32_t d = 0u;
        float sum_f = 0.0f;
#if Q4_VIS_HAVE_NEON
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (; d + 16u <= D; d += 16u) {
            s0 = vaddq_f32(s0, vld1q_f32(xr + d +  0u));
            s1 = vaddq_f32(s1, vld1q_f32(xr + d +  4u));
            s2 = vaddq_f32(s2, vld1q_f32(xr + d +  8u));
            s3 = vaddq_f32(s3, vld1q_f32(xr + d + 12u));
        }
        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        for (; d + 4u <= D; d += 4u) s0 = vaddq_f32(s0, vld1q_f32(xr + d));
        sum_f = vaddvq_f32(s0);
#endif
        for (; d < D; d++) sum_f += xr[d];
        const float mu = sum_f / (float)D;
        d = 0u;
        float vsum_f = 0.0f;
#if Q4_VIS_HAVE_NEON
        float32x4_t vmu = vdupq_n_f32(mu);
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        for (; d + 16u <= D; d += 16u) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + d +  0u), vmu);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xr + d +  4u), vmu);
            float32x4_t d2 = vsubq_f32(vld1q_f32(xr + d +  8u), vmu);
            float32x4_t d3 = vsubq_f32(vld1q_f32(xr + d + 12u), vmu);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
            v2 = vfmaq_f32(v2, d2, d2);
            v3 = vfmaq_f32(v3, d3, d3);
        }
        v0 = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
        for (; d + 4u <= D; d += 4u) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + d), vmu);
            v0 = vfmaq_f32(v0, d0, d0);
        }
        vsum_f = vaddvq_f32(v0);
#endif
        for (; d < D; d++) {
            float diff = xr[d] - mu;
            vsum_f += diff * diff;
        }
        const float inv = 1.0f / sqrtf(vsum_f / (float)D + eps);
        /* Direct weight w[d] (NOT 1 + w[d]!) per QWEN4_VISION_SPEC.md Section 4.5 */
        d = 0u;
#if Q4_VIS_HAVE_NEON
        float32x4_t vinv = vdupq_n_f32(inv);
        for (; d + 16u <= D; d += 16u) {
            float32x4_t a0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + d +  0u), vmu), vinv);
            float32x4_t a1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + d +  4u), vmu), vinv);
            float32x4_t a2 = vmulq_f32(vsubq_f32(vld1q_f32(xr + d +  8u), vmu), vinv);
            float32x4_t a3 = vmulq_f32(vsubq_f32(vld1q_f32(xr + d + 12u), vmu), vinv);
            vst1q_f32(yr + d +  0u, vfmaq_f32(vld1q_f32(b + d +  0u), a0, vld1q_f32(w + d +  0u)));
            vst1q_f32(yr + d +  4u, vfmaq_f32(vld1q_f32(b + d +  4u), a1, vld1q_f32(w + d +  4u)));
            vst1q_f32(yr + d +  8u, vfmaq_f32(vld1q_f32(b + d +  8u), a2, vld1q_f32(w + d +  8u)));
            vst1q_f32(yr + d + 12u, vfmaq_f32(vld1q_f32(b + d + 12u), a3, vld1q_f32(w + d + 12u)));
        }
        for (; d + 4u <= D; d += 4u) {
            float32x4_t a0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + d), vmu), vinv);
            vst1q_f32(yr + d, vfmaq_f32(vld1q_f32(b + d), a0, vld1q_f32(w + d)));
        }
#endif
        for (; d < D; d++) {
            yr[d] = (xr[d] - mu) * inv * w[d] + b[d];
        }
    }
}

typedef struct {
    const float *x, *w, *b;
    float *y;
    uint32_t N, D;
    float eps;
} vis_ln_task_t;

static void vis_ln_mt_worker(void *varg, uint32_t tid, uint32_t nw) {
    const vis_ln_task_t *t = (const vis_ln_task_t *)varg;
    uint32_t r0 = (uint32_t)(((uint64_t)tid * t->N) / nw);
    uint32_t r1 = (uint32_t)(((uint64_t)(tid + 1u) * t->N) / nw);
    vis_layernorm_range(t->x, t->w, t->b, t->y, r0, r1, t->D, t->eps);
}

static void vis_layernorm_mt(vis_pool_t *pool, uint32_t n_threads,
                             const float *x, const float *w, const float *b,
                             float *y, uint32_t N, uint32_t D, float eps) {
    if (!pool || n_threads <= 1u || N < 32u) {
        vis_layernorm_range(x, w, b, y, 0u, N, D, eps);
        return;
    }
    vis_ln_task_t lt = { x, w, b, y, N, D, eps };
    uint32_t nw = (n_threads > 8u) ? 8u : n_threads;
    if (nw > N / 8u) nw = N / 8u;
    if (nw <= 1u) { vis_layernorm_range(x, w, b, y, 0u, N, D, eps); return; }
    vis_pool_run(pool, nw, vis_ln_mt_worker, &lt);
}

typedef struct {
    float *qkv;
    const float *rope_c, *rope_s;
    uint32_t N, N_sp, D, H, HD;
} vis_rope_task_t;

static void vis_rope_mt_worker(void *varg, uint32_t tid, uint32_t nw) {
    const vis_rope_task_t *rt = (const vis_rope_task_t *)varg;
    const uint32_t t0 = (uint32_t)(((uint64_t)tid * rt->N) / nw);
    const uint32_t t1 = (uint32_t)(((uint64_t)(tid + 1u) * rt->N) / nw);
    const uint32_t D = rt->D, H = rt->H, HD = rt->HD, half = HD / 2u;
    const size_t stride3 = (size_t)3u * D;
    if (rt->N_sp == 0u || half == 0u) return;
    for (uint32_t t = t0; t < t1; t++) {
        const uint32_t ts = (rt->N_sp == rt->N) ? t : (t % rt->N_sp);
        float *qr = rt->qkv + (size_t)t * stride3;
        float *kr = qr + D;
        const float *cr = rt->rope_c + (size_t)ts * half;
        const float *sr = rt->rope_s + (size_t)ts * half;
        for (uint32_t hi = 0u; hi < H; hi++) {
            float *qh = qr + (size_t)hi * HD;
            float *kh = kr + (size_t)hi * HD;
            uint32_t j = 0u;
#if Q4_VIS_HAVE_NEON
            for (; j + 4u <= half; j += 4u) {
                float32x4_t vc = vld1q_f32(cr + j);
                float32x4_t vs = vld1q_f32(sr + j);
                float32x4_t q0 = vld1q_f32(qh + j), q1 = vld1q_f32(qh + j + half);
                vst1q_f32(qh + j,        vfmsq_f32(vmulq_f32(q0, vc), q1, vs));
                vst1q_f32(qh + j + half, vfmaq_f32(vmulq_f32(q1, vc), q0, vs));
                float32x4_t k0 = vld1q_f32(kh + j), k1 = vld1q_f32(kh + j + half);
                vst1q_f32(kh + j,        vfmsq_f32(vmulq_f32(k0, vc), k1, vs));
                vst1q_f32(kh + j + half, vfmaq_f32(vmulq_f32(k1, vc), k0, vs));
            }
#endif
            for (; j < half; j++) {
                float c = cr[j], s = sr[j];
                float q0 = qh[j], q1 = qh[j + half];
                qh[j] = q0 * c - q1 * s; qh[j + half] = q1 * c + q0 * s;
                float k0 = kh[j], k1 = kh[j + half];
                kh[j] = k0 * c - k1 * s; kh[j + half] = k1 * c + k0 * s;
            }
        }
    }
}

static void vis_apply_rope_mt(vis_pool_t *pool, uint32_t n_threads,
                              float *qkv, const float *rope_c, const float *rope_s,
                              uint32_t N, uint32_t N_sp, uint32_t D, uint32_t H, uint32_t HD) {
    vis_rope_task_t rt = { qkv, rope_c, rope_s, N, N_sp, D, H, HD };
    if (!pool || n_threads <= 1u || N < 32u) {
        vis_rope_mt_worker(&rt, 0u, 1u);
        return;
    }
    uint32_t nw = (n_threads > 8u) ? 8u : n_threads;
    if (nw > N / 8u) nw = N / 8u;
    if (nw <= 1u) { vis_rope_mt_worker(&rt, 0u, 1u); return; }
    vis_pool_run(pool, nw, vis_rope_mt_worker, &rt);
}

typedef struct {
    float *buf;
    size_t n;
} vis_gelu_erf_task_t;

static void vis_gelu_erf_mt_worker(void *varg, uint32_t tid, uint32_t nw) {
    const vis_gelu_erf_task_t *gt = (const vis_gelu_erf_task_t *)varg;
    size_t i0 = (size_t)(((uint64_t)tid * gt->n) / nw);
    size_t i1 = (size_t)(((uint64_t)(tid + 1u) * gt->n) / nw);
    for (size_t i = i0; i < i1; i++) gt->buf[i] = vis_gelu_erf(gt->buf[i]);
}

static void vis_gelu_erf_mt(vis_pool_t *pool, uint32_t n_threads, float *buf, size_t n) {
    vis_gelu_erf_task_t gt = { buf, n };
    if (!pool || n_threads <= 1u || n < 16384u) {
        vis_gelu_erf_mt_worker(&gt, 0u, 1u);
        return;
    }
    uint32_t nw = (n_threads > 8u) ? 8u : n_threads;
    vis_pool_run(pool, nw, vis_gelu_erf_mt_worker, &gt);
}

typedef struct {
    const float *qkv;
    float *ctx;
    uint32_t N, D, H, HD;
    float scale;
    _Atomic uint32_t next_h;
} attn_task_t;

static void attn_run_worker(void *varg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    attn_task_t *at = (attn_task_t *)varg;
    const uint32_t N = at->N, D = at->D, HD = at->HD;
    const size_t qkv_stride = (size_t)3u * D;
    const float scale = at->scale;
    /* Pack contiguous head-local K_h[N x HD] & V_h[N x HD] once per head (eliminates
     * 13.8 KiB strided TLB thrashing across all N queries) + 4x query-tiled scores[4 x N]. */
    float *k_pack = (float *)malloc((size_t)N * HD * sizeof(float));
    float *v_pack = (float *)malloc((size_t)N * HD * sizeof(float));
    float *scores = (float *)malloc((size_t)4u * N * sizeof(float));
    if (!k_pack || !v_pack || !scores) { free(k_pack); free(v_pack); free(scores); return; }
    for (;;) {
        uint32_t h = atomic_fetch_add_explicit(&at->next_h, 1u, memory_order_relaxed);
        if (h >= at->H) break;
        const size_t q_off = (size_t)h * HD;
        const size_t k_off = (size_t)D + (size_t)h * HD;
        const size_t v_off = (size_t)2u * D + (size_t)h * HD;
        for (uint32_t j = 0; j < N; j++) {
            const float *row = at->qkv + (size_t)j * qkv_stride;
            memcpy(k_pack + (size_t)j * HD, row + k_off, (size_t)HD * sizeof(float));
            memcpy(v_pack + (size_t)j * HD, row + v_off, (size_t)HD * sizeof(float));
        }

        /* 4x Query-Tiled ViT Attention: shares every K[j] and V[j] load across 4 queries! */
        uint32_t i = 0u;
        for (; i + 4u <= N; i += 4u) {
            const float *q0 = at->qkv + (size_t)(i + 0u) * qkv_stride + q_off;
            const float *q1 = at->qkv + (size_t)(i + 1u) * qkv_stride + q_off;
            const float *q2 = at->qkv + (size_t)(i + 2u) * qkv_stride + q_off;
            const float *q3 = at->qkv + (size_t)(i + 3u) * qkv_stride + q_off;
            float *s0 = scores + (size_t)0u * N;
            float *s1 = scores + (size_t)1u * N;
            float *s2 = scores + (size_t)2u * N;
            float *s3 = scores + (size_t)3u * N;
            float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mx3 = -1e30f;
            for (uint32_t j = 0; j < N; j++) {
                const float *kj = k_pack + (size_t)j * HD;
                uint32_t d = 0u;
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#if Q4_VIS_HAVE_NEON
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (; d + 4u <= HD; d += 4u) {
                    float32x4_t vk = vld1q_f32(kj + d);
                    a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), vk);
                    a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), vk);
                    a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), vk);
                    a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), vk);
                }
                r0 = vaddvq_f32(a0); r1 = vaddvq_f32(a1);
                r2 = vaddvq_f32(a2); r3 = vaddvq_f32(a3);
#endif
                for (; d < HD; d++) {
                    float kv = kj[d];
                    r0 += q0[d] * kv; r1 += q1[d] * kv;
                    r2 += q2[d] * kv; r3 += q3[d] * kv;
                }
                r0 *= scale; r1 *= scale; r2 *= scale; r3 *= scale;
                s0[j] = r0; if (r0 > mx0) mx0 = r0;
                s1[j] = r1; if (r1 > mx1) mx1 = r1;
                s2[j] = r2; if (r2 > mx2) mx2 = r2;
                s3[j] = r3; if (r3 > mx3) mx3 = r3;
            }
            /* Vectorized softmax across all 4 query rows (0 scalar libm expf() calls!) */
            float *srows[4] = { s0, s1, s2, s3 };
            float  mxs[4]   = { mx0, mx1, mx2, mx3 };
            float  invs[4];
            for (uint32_t q = 0; q < 4u; q++) {
                float *sr = srows[q];
                const float mx = mxs[q];
                uint32_t j = 0u;
                float esum = 0.0f;
#if Q4_VIS_HAVE_NEON
                float32x4_t vmx = vdupq_n_f32(mx);
                float32x4_t ves = vdupq_n_f32(0.0f);
                for (; j + 4u <= N; j += 4u) {
                    float32x4_t ev = vis_exp_f32x4_neon(vsubq_f32(vld1q_f32(sr + j), vmx));
                    vst1q_f32(sr + j, ev);
                    ves = vaddq_f32(ves, ev);
                }
                esum = vaddvq_f32(ves);
#endif
                for (; j < N; j++) {
                    float e = vis_fast_expf(sr[j] - mx);
                    sr[j] = e;
                    esum += e;
                }
                invs[q] = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
            }
            float *c0 = at->ctx + (size_t)(i + 0u) * D + q_off;
            float *c1 = at->ctx + (size_t)(i + 1u) * D + q_off;
            float *c2 = at->ctx + (size_t)(i + 2u) * D + q_off;
            float *c3 = at->ctx + (size_t)(i + 3u) * D + q_off;
            memset(c0, 0, (size_t)HD * sizeof(float));
            memset(c1, 0, (size_t)HD * sizeof(float));
            memset(c2, 0, (size_t)HD * sizeof(float));
            memset(c3, 0, (size_t)HD * sizeof(float));
            for (uint32_t j = 0; j < N; j++) {
                const float w0 = s0[j] * invs[0], w1 = s1[j] * invs[1];
                const float w2 = s2[j] * invs[2], w3 = s3[j] * invs[3];
                const float *vj = v_pack + (size_t)j * HD;
                uint32_t d = 0u;
#if Q4_VIS_HAVE_NEON
                for (; d + 4u <= HD; d += 4u) {
                    float32x4_t vv = vld1q_f32(vj + d);
                    vst1q_f32(c0 + d, vfmaq_n_f32(vld1q_f32(c0 + d), vv, w0));
                    vst1q_f32(c1 + d, vfmaq_n_f32(vld1q_f32(c1 + d), vv, w1));
                    vst1q_f32(c2 + d, vfmaq_n_f32(vld1q_f32(c2 + d), vv, w2));
                    vst1q_f32(c3 + d, vfmaq_n_f32(vld1q_f32(c3 + d), vv, w3));
                }
#endif
                for (; d < HD; d++) {
                    float vv = vj[d];
                    c0[d] += w0 * vv; c1[d] += w1 * vv;
                    c2[d] += w2 * vv; c3[d] += w3 * vv;
                }
            }
        }
        /* Tail queries (N % 4) */
        for (; i < N; i++) {
            const float *qi = at->qkv + (size_t)i * qkv_stride + q_off;
            float smax = -1e30f;
            for (uint32_t j = 0; j < N; j++) {
                float s = q4_vis_dot_row_f32(Q4_VDT_F32, k_pack + (size_t)j * HD, qi, HD) * scale;
                scores[j] = s;
                if (s > smax) smax = s;
            }
            uint32_t j = 0u;
            float esum = 0.0f;
#if Q4_VIS_HAVE_NEON
            float32x4_t vmx = vdupq_n_f32(smax);
            float32x4_t ves = vdupq_n_f32(0.0f);
            for (; j + 4u <= N; j += 4u) {
                float32x4_t ev = vis_exp_f32x4_neon(vsubq_f32(vld1q_f32(scores + j), vmx));
                vst1q_f32(scores + j, ev);
                ves = vaddq_f32(ves, ev);
            }
            esum = vaddvq_f32(ves);
#endif
            for (; j < N; j++) {
                float e = vis_fast_expf(scores[j] - smax);
                scores[j] = e;
                esum += e;
            }
            float inv = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
            float *ci = at->ctx + (size_t)i * D + q_off;
            memset(ci, 0, (size_t)HD * sizeof(float));
            for (uint32_t jj = 0; jj < N; jj++) {
                float w = scores[jj] * inv;
                const float *vj = v_pack + (size_t)jj * HD;
                uint32_t d = 0u;
#if Q4_VIS_HAVE_NEON
                for (; d + 4u <= HD; d += 4u) {
                    vst1q_f32(ci + d, vfmaq_n_f32(vld1q_f32(ci + d), vld1q_f32(vj + d), w));
                }
#endif
                for (; d < HD; d++) ci[d] += w * vj[d];
            }
        }
    }
    free(scores);
    free(v_pack);
    free(k_pack);
}

/* ============================================================================
 * 10. Q4V1 Container Validation, Slot Lookup & Lazy Zero-RAM ViT Forward
 * ========================================================================== */

static const q4_vis_tensor_desc_t *q4v_find_tensor(const q4_vis_tensor_desc_t *dir,
                                                   uint64_t n_desc,
                                                   uint16_t tid, uint16_t layer_id) {
    /* Try O(1) canonical slot first (for standard 27L Q4V1), then linear fallback (for tiny tests) */
    uint16_t slot = q4_vis_tensor_slot(tid, layer_id);
    if (slot < n_desc && dir[slot].tid == tid && dir[slot].layer_id == layer_id) {
        return &dir[slot];
    }
    for (uint64_t i = 0; i < n_desc; i++) {
        if (dir[i].tid == tid && dir[i].layer_id == layer_id) return &dir[i];
    }
    return NULL;
}

static int q4v_validate_mem(const uint8_t *base, size_t fsize,
                            bool verify_crc, bool verify_tensor_crc,
                            q4_vis_header_t *hdr_out) {
    if (!base || fsize < Q4_VIS_HEADER_BYTES) return -1;
    q4_vis_header_t h;
    memcpy(&h, base, sizeof(h));
    if (h.magic != Q4_VIS_MAGIC) return -1;
    if ((h.version >> 16) != Q4_VIS_VERSION_MAJOR) return -1;
    if (h.header_bytes != Q4_VIS_HEADER_BYTES) return -1;
    if (h.file_bytes != (uint64_t)fsize) return -1;
    if (h.tensor_align < Q4_VIS_TENSOR_ALIGN_MIN || (h.tensor_align & (h.tensor_align - 1u)) != 0u) return -1;
    if (h.tensor_count == 0u || h.tensor_count > 4096u) return -1;
    if (h.tensor_dir_bytes != h.tensor_count * sizeof(q4_vis_tensor_desc_t)) return -1;
    /* #123: Overflow-safe subtraction bounds checks + alignment check on tensor directory */
    if (h.data_off > h.file_bytes ||
        h.tensor_dir_off < Q4_VIS_HEADER_BYTES ||
        h.tensor_dir_off > h.data_off ||
        h.tensor_dir_bytes > h.data_off - h.tensor_dir_off ||
        (h.tensor_dir_off % _Alignof(q4_vis_tensor_desc_t)) != 0u) return -1;
    if (h.depth == 0u || h.hidden_size == 0u || h.num_heads == 0u ||
        (uint64_t)h.head_dim * (uint64_t)h.num_heads != (uint64_t)h.hidden_size ||
        (h.head_dim % 4u) != 0u) return -1;
    if (h.patch_size == 0u || h.patch_size > 64u || h.spatial_merge_size != 2u || h.in_channels != 3u) return -1;
    if (h.pos_grid_size == 0u ||
        (uint64_t)h.pos_grid_size * (uint64_t)h.pos_grid_size != (uint64_t)h.num_pos_embed) return -1;
    if ((uint64_t)h.merger_in_size != (uint64_t)h.hidden_size * 4ULL || h.out_hidden_size == 0u) return -1;

    if (verify_crc && (h.flags & Q4_VFLAG_HAS_HEADER_CRC32)) {
        uint8_t htmp[Q4_VIS_HEADER_BYTES];
        memcpy(htmp, base, Q4_VIS_HEADER_BYTES);
        memset(htmp + 72u, 0, 4u); /* header_crc32 @ offset 72 */
        if (q4_vis_crc32(htmp, Q4_VIS_HEADER_BYTES) != h.header_crc32) return -1;
    }
    if (verify_crc && (h.flags & Q4_VFLAG_HAS_DIR_CRC32)) {
        if (q4_vis_crc32(base + h.tensor_dir_off, (size_t)h.tensor_dir_bytes) != h.dir_crc32) return -1;
    }
    if (verify_tensor_crc && (h.flags & Q4_VFLAG_HAS_DATA_CRC32) && h.data_crc32 != 0u) {
        if (q4_vis_crc32(base + h.data_off, (size_t)(h.file_bytes - h.data_off)) != h.data_crc32) return -1;
    }

    for (uint64_t i = 0; i < h.tensor_count; i++) {
        q4_vis_tensor_desc_t d;
        memcpy(&d, base + h.tensor_dir_off + i * sizeof(q4_vis_tensor_desc_t), sizeof(d));
        if (d.dtype >= Q4_VDT_COUNT || d.ndims == 0u || d.ndims > 5u) return -1;
        if (d.file_offset < h.data_off || d.file_offset > h.file_bytes ||
            (d.file_offset % h.tensor_align) != 0u) return -1;
        if (d.byte_size > h.file_bytes - d.file_offset) return -1;
        if (verify_tensor_crc && (d.flags & Q4_VTFLAG_HAS_CRC32)) {
            if (q4_vis_crc32(base + d.file_offset, (size_t)d.byte_size) != d.crc32) return -1;
        }
    }
    if (hdr_out) *hdr_out = h;
    return 0;
}

int q4_vis_validate_q4v(const char *q4v_path, bool verify_tensor_crc, q4_vis_header_t *out_hdr) {
    if (!q4v_path) return -1;
    int fd = open(q4v_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)Q4_VIS_HEADER_BYTES) { close(fd); return -1; }
    size_t fsz = (size_t)st.st_size;
    void *mp = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) { close(fd); return -1; }
    int rc = q4v_validate_mem((const uint8_t *)mp, fsz, true, verify_tensor_crc, out_hdr);
#if defined(MADV_DONTNEED)
    (void)madvise(mp, fsz, MADV_DONTNEED);
#endif
    munmap(mp, fsz);
    vis_fadvise_dontneed(fd);
    close(fd);
    return rc;
}

int q4_vis_prepare_still_patches(const char *q4v_path, const uint8_t *rgb, uint32_t w, uint32_t h,
                                 const q4_vis_encode_opts_t *opts, q4_vis_patches_t *out) {
    if (!q4v_path || !rgb || !out || !vis_dims_valid(w, h)) return -1;
    memset(out, 0, sizeof(*out));
    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    q4_vis_header_t hdr;
    if (q4_vis_validate_q4v(q4v_path, o.verify_tensor_crc, &hdr) != 0) {
        return -1;
    }
    const uint32_t P     = hdr.patch_size;
    const uint32_t align = P * hdr.spatial_merge_size;
    uint32_t min_px = o.override_min_pixels ? o.min_pixels : hdr.img_min_pixels;
    uint32_t max_px = o.max_pixels ? o.max_pixels : Q4_VIS_MOBILE_MAX_PIXELS;
    if (hdr.img_max_pixels > 0u && max_px > hdr.img_max_pixels) max_px = hdr.img_max_pixels;

    uint32_t rw = 0u, rh = 0u;
    if (q4_vis_smart_resize(w, h, align, min_px, max_px, &rw, &rh) != 0) return -1;

    const uint32_t pw      = rw / P;
    const uint32_t ph      = rh / P;
    const uint32_t nx      = pw / 2u;
    const uint32_t ny      = ph / 2u;
    const uint32_t N       = pw * ph;
    const uint32_t M       = nx * ny;
    const uint32_t K_still = 3u * P * P;

    uint8_t *res_rgb = (uint8_t *)malloc((size_t)rw * rh * 3u);
    float   *p_col   = (float *)malloc((size_t)N * K_still * sizeof(float));
    if (!res_rgb || !p_col) {
        free(res_rgb); free(p_col);
        return -1;
    }
    if (q4_vis_resize_bicubic_rgb(rgb, w, h, res_rgb, rw, rh) != 0) {
        free(res_rgb); free(p_col);
        return -1;
    }
    /* Fused single-pass NEON normalize + exact 2x2 merge-order patch gather (0 CHW buffer!) */
    vis_normalize_rgb_to_patches(res_rgb, rw, rh, P, hdr.image_mean, hdr.image_std,
                                 p_col, NULL, NULL);
    free(res_rgb);

    out->patches   = p_col;
    out->n_patches = N;
    out->patch_dim = K_still;
    out->grid_t    = 1u;
    out->pw        = pw;
    out->ph        = ph;
    out->nx        = nx;
    out->ny        = ny;
    out->n_tokens  = M;
    out->src_w     = w;
    out->src_h     = h;
    out->resized_w = rw;
    out->resized_h = rh;
    out->hdr       = hdr;
    return 0;
}

static bool check_mat2d(const q4_vis_tensor_desc_t *d, uint32_t rows, uint32_t cols, uint32_t *rstride_out) {
    if (!d || d->ndims != 2u || d->dims[0] != rows || d->dims[1] != cols) return false;
    if (d->flags & Q4_VTFLAG_TRANSPOSED_KN) return false;
    uint32_t min_rs = q4_vis_row_bytes(d->dtype, cols);
    uint32_t rs = d->row_stride_bytes ? d->row_stride_bytes : min_rs;
    if (min_rs == 0u || rs < min_rs) return false;
    if ((uint64_t)rows * (uint64_t)rs > d->byte_size) return false;
    *rstride_out = rs;
    return true;
}

static bool load_vec1d(const uint8_t *base, const q4_vis_tensor_desc_t *d, uint32_t len, float *dst) {
    if (!d || d->ndims != 1u || d->dims[0] != len) return false;
    if (d->byte_size < q4_vis_row_bytes(d->dtype, len)) return false;
    vis_unpack_vec_f32(d->dtype, base + d->file_offset, len, dst);
    return true;
}

int q4_vis_encode_rgb(const char *q4v_path, const uint8_t *rgb, uint32_t w, uint32_t h,
                      const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out) {
    if (!q4v_path || !rgb || !out || !vis_dims_valid(w, h)) return -1;
    memset(out, 0, sizeof(*out));
    double t0 = vis_now_ms();

    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    /* Lazy mmap — released before returning so text-only & post-prefill weight RAM is 0 MB! */
    int fd = open(q4v_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)Q4_VIS_HEADER_BYTES) { close(fd); return -1; }
    size_t fsz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return -1; }
#if defined(MADV_SEQUENTIAL)
    (void)madvise(base, fsz, MADV_SEQUENTIAL);
#endif

    q4_vis_header_t hdr;
    if (q4v_validate_mem(base, fsz, o.verify_crc, o.verify_tensor_crc, &hdr) != 0) {
        munmap(base, fsz);
        vis_fadvise_dontneed(fd);
        close(fd);
        return -1;
    }
    const q4_vis_tensor_desc_t *dir = (const q4_vis_tensor_desc_t *)(base + hdr.tensor_dir_off);
    const uint32_t D   = hdr.hidden_size;
    const uint32_t H   = hdr.num_heads;
    const uint32_t HD  = hdr.head_dim;
    const uint32_t FFN = hdr.intermediate_size;
    const uint32_t P   = hdr.patch_size;
    const uint32_t G   = hdr.pos_grid_size;
    const uint32_t MI  = hdr.merger_in_size;
    const uint32_t MH  = hdr.merger_hidden_size;
    const uint32_t DO  = hdr.out_hidden_size;
    const uint32_t align = P * hdr.spatial_merge_size;

    uint32_t min_px = o.override_min_pixels ? o.min_pixels : hdr.img_min_pixels;
    uint32_t max_px = o.max_pixels ? o.max_pixels : Q4_VIS_MOBILE_MAX_PIXELS;
    if (hdr.img_max_pixels > 0u && max_px > hdr.img_max_pixels) max_px = hdr.img_max_pixels;
    uint32_t rw = 0u, rh = 0u;
    if (q4_vis_smart_resize(w, h, align, min_px, max_px, &rw, &rh) != 0) {
        munmap(base, fsz); vis_fadvise_dontneed(fd); close(fd); return -1;
    }
    const uint32_t pw = rw / P, ph = rh / P;
    const uint32_t nx = pw / 2u, ny = ph / 2u;
    const uint32_t N  = pw * ph;
    const uint32_t M  = nx * ny;
    const uint32_t K_still = 3u * P * P;

    uint32_t n_threads = o.n_threads;
    if (n_threads == 0u) {
        long nc = sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = (nc > 6) ? 6u : ((nc > 0) ? (uint32_t)nc : 1u);
    }

    vis_ocl_t ocl;
    memset(&ocl, 0, sizeof(ocl));
    /* #285#1: default Q4_VIS_BACKEND_AUTO to Oryon NEON 6T cpu (15-70x faster live than
     * un-tiled OpenCL: 3.23s vs 227.5s on 384x256). Use --vision-backend gpu explicitly. */
    if (o.backend == Q4_VIS_BACKEND_GPU) {
        (void)vis_ocl_try_init(&ocl);
    }

    vis_pool_t pool;
    vis_pool_init(&pool, ocl.ok ? 1u : n_threads, ocl.ok);
#if defined(__ANDROID__)
    if (o.verbose) {
        fprintf(stderr, "[q4-npu] vision: adpf=%s (nw=%u)\n",
                pool.adpf_sess ? "active" : "unavailable", pool.nw);
    }
#endif

    /* Scratch buffers (fused normalize+patchify eliminates temporary CHW allocation!) */
    uint8_t *res_rgb = (uint8_t *)malloc((size_t)rw * rh * 3u);
    float   *p_col   = (float *)malloc((size_t)N * K_still * sizeof(float));
    float   *w_still = (float *)malloc((size_t)D * K_still * sizeof(float));
    float   *x       = (float *)malloc((size_t)N * D * sizeof(float));
    float   *hbuf    = (float *)malloc((size_t)N * D * sizeof(float));
    float   *qkv     = (float *)malloc((size_t)N * 3u * D * sizeof(float));
    float   *ffn_buf = (float *)malloc((size_t)N * FFN * sizeof(float));
    uint32_t vmax_len = 3u * D;
    if (FFN > vmax_len) vmax_len = FFN;
    if (MH  > vmax_len) vmax_len = MH;
    if (DO  > vmax_len) vmax_len = DO;
    float   *vec_max = (float *)malloc((size_t)vmax_len * sizeof(float));
    const size_t norm_cap = (MI > D) ? (size_t)MI : (size_t)D;
    float   *nw_buf  = (float *)malloc(norm_cap * sizeof(float));
    float   *nb_buf  = (float *)malloc(norm_cap * sizeof(float));
    float   *m1      = (float *)malloc((size_t)M * MH * sizeof(float));
    float   *y_out   = (float *)malloc((size_t)M * DO * sizeof(float));
    uint32_t *tx_arr = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *ty_arr = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    float   *rope_c  = (float *)malloc((size_t)N * (HD / 2u) * sizeof(float));
    float   *rope_s  = (float *)malloc((size_t)N * (HD / 2u) * sizeof(float));

    int rc = -1;
    if (!res_rgb || !p_col || !w_still || !x || !hbuf || !qkv || !ffn_buf ||
        !vec_max || !nw_buf || !nb_buf || !m1 || !y_out || !tx_arr || !ty_arr || !rope_c || !rope_s) {
        goto done;
    }

    if (q4_vis_resize_bicubic_rgb(rgb, w, h, res_rgb, rw, rh) != 0) goto done;
    /* Step 1: Fused single-pass NEON normalize + 2x2 merge-order patch gather */
    vis_normalize_rgb_to_patches(res_rgb, rw, rh, P, hdr.image_mean, hdr.image_std,
                                 p_col, tx_arr, ty_arr);
    free(res_rgb); res_rgb = NULL;

    /* Step 2: Conv3D patch embedding (still image sums temporal taps t=0 + t=1!) */
    const q4_vis_tensor_desc_t *d_pw = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *d_pb = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_PATCH_EMBED_B, Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *d_pe = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_POS_EMBED_W,   Q4_VIS_LAYER_GLOBAL);
    if (!d_pw || !d_pb || !d_pe) goto done;
    if (d_pw->ndims != 5u || d_pw->dims[0] != D || d_pw->dims[1] != 3u ||
        (d_pw->dims[2] != 1u && d_pw->dims[2] != 2u) || d_pw->dims[3] != P || d_pw->dims[4] != P) goto done;
    {
        uint32_t pt = d_pw->dims[2];
        uint32_t row_elems = 3u * pt * P * P;
        uint32_t min_rs = q4_vis_row_bytes(d_pw->dtype, row_elems);
        uint32_t rs = d_pw->row_stride_bytes ? d_pw->row_stride_bytes : min_rs;
        if (rs < min_rs || (uint64_t)D * rs > d_pw->byte_size) goto done;
        float *rtmp = (float *)malloc((size_t)row_elems * sizeof(float));
        if (!rtmp) goto done;
        const uint32_t pp = P * P;
        for (uint32_t o_i = 0; o_i < D; o_i++) {
            vis_unpack_vec_f32(d_pw->dtype, base + d_pw->file_offset + (size_t)o_i * rs, row_elems, rtmp);
            float *wd = w_still + (size_t)o_i * K_still;
            if (pt == 1u) {
                memcpy(wd, rtmp, (size_t)K_still * sizeof(float));
            } else {
                for (uint32_t c = 0; c < 3u; c++) {
                    const float *t0p = rtmp + (size_t)(c * 2u + 0u) * pp;
                    const float *t1p = rtmp + (size_t)(c * 2u + 1u) * pp;
                    float *cd = wd + (size_t)c * pp;
                    for (uint32_t i = 0; i < pp; i++) cd[i] = t0p[i] + t1p[i];
                }
            }
        }
        free(rtmp);
    }
    if (!load_vec1d(base, d_pb, D, vec_max)) goto done;
    vis_linear(&ocl, &pool, n_threads, Q4_VDT_F32, p_col, w_still,
               (size_t)D * K_still * sizeof(float), K_still * (uint32_t)sizeof(float),
               vec_max, x, N, D, K_still, false, false);
    free(p_col); p_col = NULL;
    free(w_still); w_still = NULL;

    /* Step 3: 48x48 (GxG) bilinear pos_embed (align_corners = true) */
    {
        uint32_t pe_rs = 0u;
        if (!check_mat2d(d_pe, G * G, D, &pe_rs)) goto done;
        float *r00 = (float *)malloc((size_t)D * sizeof(float));
        float *r01 = (float *)malloc((size_t)D * sizeof(float));
        float *r10 = (float *)malloc((size_t)D * sizeof(float));
        float *r11 = (float *)malloc((size_t)D * sizeof(float));
        if (!r00 || !r01 || !r10 || !r11) { free(r00); free(r01); free(r10); free(r11); goto done; }
        double sfx = (pw > 1u && G > 1u) ? ((double)(pw - 1u) / (double)(G - 1u)) : ((double)pw / (double)G);
        double sfy = (ph > 1u && G > 1u) ? ((double)(ph - 1u) / (double)(G - 1u)) : ((double)ph / (double)G);
        const uint8_t *pe_base = base + d_pe->file_offset;
        for (uint32_t t = 0; t < N; t++) {
            double fy = (double)ty_arr[t] / sfy;
            double fx = (double)tx_arr[t] / sfx;
            int y0 = (int)floor(fy); if (y0 < 0) y0 = 0; if (y0 >= (int)G) y0 = (int)G - 1;
            int x0 = (int)floor(fx); if (x0 < 0) x0 = 0; if (x0 >= (int)G) x0 = (int)G - 1;
            int y1 = (y0 + 1 < (int)G) ? (y0 + 1) : ((int)G - 1);
            int x1 = (x0 + 1 < (int)G) ? (x0 + 1) : ((int)G - 1);
            double dy = fy - (double)y0; if (dy < 0.0) dy = 0.0; if (dy > 1.0) dy = 1.0;
            double dx = fx - (double)x0; if (dx < 0.0) dx = 0.0; if (dx > 1.0) dx = 1.0;
            float w00 = (float)((1.0 - dy) * (1.0 - dx));
            float w01 = (float)((1.0 - dy) * dx);
            float w10 = (float)(dy * (1.0 - dx));
            float w11 = (float)(dy * dx);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y0 * G + (uint32_t)x0) * pe_rs, D, r00);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y0 * G + (uint32_t)x1) * pe_rs, D, r01);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y1 * G + (uint32_t)x0) * pe_rs, D, r10);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y1 * G + (uint32_t)x1) * pe_rs, D, r11);
            float *xt = x + (size_t)t * D;
            for (uint32_t d = 0; d < D; d++) {
                xt[d] += w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
            }
        }
        free(r00); free(r01); free(r10); free(r11);
    }

    /* Step 4: Precompute 2D ViT NeoX split-half RoPE tables (first HD/4 = Y, next HD/4 = X) */
    {
        const uint32_t half = HD / 2u, quarter = HD / 4u;
        double theta = (hdr.rope_theta > 0.0f) ? (double)hdr.rope_theta : 10000.0;
        double inv_f[128];
        if (quarter == 0u || quarter > 128u) goto done;
        for (uint32_t m = 0; m < quarter; m++) {
            inv_f[m] = pow(theta, -2.0 * (double)m / (double)half);
        }
        for (uint32_t t = 0; t < N; t++) {
            float *cr = rope_c + (size_t)t * half;
            float *sr = rope_s + (size_t)t * half;
            for (uint32_t j = 0; j < half; j++) {
                double p = (j < quarter) ? (double)ty_arr[t] : (double)tx_arr[t];
                double ang = p * inv_f[j % quarter];
                cr[j] = (float)cos(ang);
                sr[j] = (float)sin(ang);
            }
        }
    }

    /* Step 5: 27 Transformer blocks (Pre-LN, full bidirectional global attention, tanh-GELU MLP) */
    for (uint32_t L = 0; L < hdr.depth; L++) {
#if defined(__ANDROID__)
        int64_t t_blk0 = vis_now_ns();
#endif
        uint16_t lid = (uint16_t)L;
        const q4_vis_tensor_desc_t *n1w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM1_W,     lid);
        const q4_vis_tensor_desc_t *n1b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM1_B,     lid);
        const q4_vis_tensor_desc_t *qkvw = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_QKV_W,  lid);
        const q4_vis_tensor_desc_t *qkvb = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_QKV_B,  lid);
        const q4_vis_tensor_desc_t *prjw = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_PROJ_W, lid);
        const q4_vis_tensor_desc_t *prjb = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_PROJ_B, lid);
        const q4_vis_tensor_desc_t *n2w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM2_W,     lid);
        const q4_vis_tensor_desc_t *n2b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM2_B,     lid);
        const q4_vis_tensor_desc_t *fc1w = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC1_W,   lid);
        const q4_vis_tensor_desc_t *fc1b = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC1_B,   lid);
        const q4_vis_tensor_desc_t *fc2w = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC2_W,   lid);
        const q4_vis_tensor_desc_t *fc2b = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC2_B,   lid);
        uint32_t rs_qkv = 0, rs_prj = 0, rs_fc1 = 0, rs_fc2 = 0;
        if (!load_vec1d(base, n1w, D, nw_buf) || !load_vec1d(base, n1b, D, nb_buf) ||
            !check_mat2d(qkvw, 3u * D, D, &rs_qkv) || !load_vec1d(base, qkvb, 3u * D, vec_max) ||
            !check_mat2d(prjw, D, D, &rs_prj) ||
            !check_mat2d(fc1w, FFN, D, &rs_fc1) || !check_mat2d(fc2w, D, FFN, &rs_fc2)) {
            goto done;
        }

        vis_layernorm_mt(&pool, n_threads, x, nw_buf, nb_buf, hbuf, N, D, hdr.norm_eps);
        vis_linear(&ocl, &pool, n_threads, qkvw->dtype, hbuf, base + qkvw->file_offset,
                   (size_t)qkvw->byte_size, rs_qkv, vec_max, qkv, N, 3u * D, D, false, false);

        /* Apply 2D NeoX RoPE in-place to contiguous Q [0..D-1] and K [D..2D-1] */
        vis_apply_rope_mt(&pool, n_threads, qkv, rope_c, rope_s, N, N, D, H, HD);

        /* Global bidirectional multi-head attention (reuse hbuf as ctx [N, D]) */
        attn_task_t at = { qkv, hbuf, N, D, H, HD, 1.0f / sqrtf((float)HD), 0 };
        atomic_init(&at.next_h, 0u);
        uint32_t anw = (n_threads > 1u && H >= 2u && N >= 16u) ? ((n_threads < H) ? n_threads : H) : 1u;
        if (anw > 8u) anw = 8u;
        vis_pool_run(&pool, anw, attn_run_worker, &at);

        if (!load_vec1d(base, prjb, D, vec_max)) goto done;
        vis_linear(&ocl, &pool, n_threads, prjw->dtype, hbuf, base + prjw->file_offset,
                   (size_t)prjw->byte_size, rs_prj, vec_max, x, N, D, D, true, false);

        /* MLP sub-block (fc1 + tanh-GELU, then fc2 [D, 4304] w/ Q8_0 135-blk tail zpad!) */
        if (!load_vec1d(base, n2w, D, nw_buf) || !load_vec1d(base, n2b, D, nb_buf) ||
            !load_vec1d(base, fc1b, FFN, vec_max)) goto done;
        vis_layernorm_mt(&pool, n_threads, x, nw_buf, nb_buf, hbuf, N, D, hdr.norm_eps);
        vis_linear(&ocl, &pool, n_threads, fc1w->dtype, hbuf, base + fc1w->file_offset,
                   (size_t)fc1w->byte_size, rs_fc1, vec_max, ffn_buf, N, FFN, D, false, true);

        if (!load_vec1d(base, fc2b, D, vec_max)) goto done;
        vis_linear(&ocl, &pool, n_threads, fc2w->dtype, ffn_buf, base + fc2w->file_offset,
                   (size_t)fc2w->byte_size, rs_fc2, vec_max, x, N, D, FFN, true, false);

#if defined(MADV_DONTNEED)
        /* Release completed block's resident mmap pages immediately (~16-30 MiB peak RSS!) */
        uint64_t b_lo = n1w->file_offset;
        uint64_t b_hi = fc2b->file_offset + fc2b->byte_size;
        if (b_hi > b_lo) {
            size_t ps = (size_t)sysconf(_SC_PAGESIZE);
            if (ps == 0u) ps = 4096u;
            size_t p0 = ((size_t)b_lo + ps - 1u) & ~(ps - 1u);
            size_t p1 = (size_t)b_hi & ~(ps - 1u);
            if (p1 > p0) (void)madvise(base + p0, p1 - p0, MADV_DONTNEED);
        }
#endif
#if defined(__ANDROID__)
        vis_adpf_report(&pool, vis_now_ns() - t_blk0);
#endif
    }

    /* Step 6: PRE-MERGE LayerNorm [D=1152] -> zero-copy reshape [M, 4*D=4608] -> 2-layer merger MLP */
    {
        const q4_vis_tensor_desc_t *mnw  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_NORM_W, Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *mnb  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_NORM_B, Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m1w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC1_W,  Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m1b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC1_B,  Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m2w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC2_W,  Q4_VIS_LAYER_GLOBAL);
        const q4_vis_tensor_desc_t *m2b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC2_B,  Q4_VIS_LAYER_GLOBAL);
        uint32_t rs_m1 = 0u, rs_m2 = 0u;
        const bool post_norm = (mnw != NULL && mnw->ndims == 1u && mnw->dims[0] == MI);
        const uint32_t mn_dim = post_norm ? MI : D;
        if (!load_vec1d(base, mnw, mn_dim, nw_buf) || !load_vec1d(base, mnb, mn_dim, nb_buf) ||
            !check_mat2d(m1w, MH, MI, &rs_m1) || !load_vec1d(base, m1b, MH, vec_max) ||
            !check_mat2d(m2w, DO, MH, &rs_m2)) goto done;
        vis_layernorm_mt(&pool, n_threads, x, nw_buf, nb_buf, hbuf, post_norm ? M : N, mn_dim, hdr.norm_eps);
        vis_linear(&ocl, &pool, n_threads, m1w->dtype, hbuf, base + m1w->file_offset,
                   (size_t)m1w->byte_size, rs_m1, vec_max, m1, M, MH, MI, false,
                   o.merger_gelu_tanh);
        if (!o.merger_gelu_tanh) {
            vis_gelu_erf_mt(&pool, n_threads, m1, (size_t)M * (size_t)MH);
        }
        if (!load_vec1d(base, m2b, DO, vec_max)) goto done;
        vis_linear(&ocl, &pool, n_threads, m2w->dtype, m1, base + m2w->file_offset,
                   (size_t)m2w->byte_size, rs_m2, vec_max, y_out, M, DO, MH, false, false);
    }

    out->data      = y_out; y_out = NULL;
    out->n_tokens  = M;
    out->grid_t    = 1u;
    out->grid_y    = ny;
    out->grid_x    = nx;
    out->out_dim   = DO;
    out->src_w     = w;
    out->src_h     = h;
    out->resized_w = rw;
    out->resized_h = rh;
    out->encode_ms = vis_now_ms() - t0;
#if Q4_VIS_HAVE_NEON && defined(__ARM_FEATURE_MATMUL_INT8)
    const char *cpu_tag = "neon-i8mm";
#elif Q4_VIS_HAVE_NEON
    const char *cpu_tag = "neon-cpu";
#else
    const char *cpu_tag = "cpu";
#endif
    snprintf(out->backend_used, sizeof(out->backend_used), "%s",
             ocl.ok ? "opencl" : cpu_tag);
    if (o.verbose) {
        fprintf(stderr, "[q4-npu] vision: %ux%u -> %ux%u (grid %ux%u, %u toks, %uD) backend=%s %.1f ms\n",
                w, h, rw, rh, ny, nx, M, DO, out->backend_used, out->encode_ms);
    }
    rc = 0;

done:
    vis_pool_destroy(&pool);
    vis_ocl_close(&ocl);
    free(res_rgb); free(p_col); free(w_still);
    free(x); free(hbuf); free(qkv); free(ffn_buf);
    free(vec_max); free(nw_buf); free(nb_buf); free(m1); free(y_out);
    free(tx_arr); free(ty_arr); free(rope_c); free(rope_s);
#if defined(MADV_DONTNEED)
    (void)madvise(base, fsz, MADV_DONTNEED);
#endif
    munmap(base, fsz);
    vis_fadvise_dontneed(fd);
    close(fd);
    return rc;
}

int q4_vis_encode_file(const char *q4v_path, const char *img_path,
                       const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out) {
    q4_vis_image_t img;
    if (q4_vis_decode_file(img_path, &img) != 0) return -1;
    int rc = q4_vis_encode_rgb(q4v_path, img.rgb, img.w, img.h, opts, out);
    q4_vis_image_free(&img);
    return rc;
}

/* ============================================================================
 * 11. Q4VE Embedding Record I/O & 3D Interleaved M-RoPE Position Builder
 * ========================================================================== */

int q4_vis_save_q4ve(const char *path, const q4_vis_emb_t *emb) {
    if (!path || !emb || !emb->data || emb->n_tokens == 0u || emb->out_dim == 0u) return -1;
    uint64_t dbytes = (uint64_t)emb->n_tokens * (uint64_t)emb->out_dim * sizeof(float);
    q4_vis_emb_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic      = Q4_VIS_EMB_MAGIC;
    h.version    = Q4_VIS_VERSION;
    h.dtype      = Q4_VDT_F32;
    h.n_tokens   = emb->n_tokens;
    h.grid_t     = emb->grid_t ? emb->grid_t : 1u;
    h.grid_y     = emb->grid_y;
    h.grid_x     = emb->grid_x;
    h.out_dim    = emb->out_dim;
    h.src_w      = emb->src_w;
    h.src_h      = emb->src_h;
    h.resized_w  = emb->resized_w;
    h.resized_h  = emb->resized_h;
    h.data_crc32 = q4_vis_crc32(emb->data, (size_t)dbytes);
    h.data_bytes = dbytes;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    bool ok = (fwrite(&h, 1, sizeof(h), f) == sizeof(h)) &&
              (fwrite(emb->data, 1, (size_t)dbytes, f) == (size_t)dbytes);
    fclose(f);
    return ok ? 0 : -1;
}

int q4_vis_load_q4ve(const char *path, q4_vis_emb_t *out) {
    if (!path || !out) return -1;
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    q4_vis_emb_hdr_t h;
    if (fread(&h, 1, sizeof(h), f) != sizeof(h)) { fclose(f); return -1; }
    if (h.magic != Q4_VIS_EMB_MAGIC || h.n_tokens == 0u || h.out_dim == 0u ||
        (h.dtype != Q4_VDT_F32 && h.dtype != Q4_VDT_F16)) { fclose(f); return -1; }
    const uint64_t max_bytes = 256ULL * 1024ULL * 1024ULL;
    const uint64_t elem_sz   = (h.dtype == Q4_VDT_F32) ? 4ULL : 2ULL;
    const uint64_t max_elems = max_bytes / 4ULL; /* also bounds F16->F32 unpack <= 256 MiB */
    if ((uint64_t)h.n_tokens > max_elems ||
        (uint64_t)h.out_dim > (max_elems / (uint64_t)h.n_tokens)) {
        fclose(f); return -1;
    }
    const uint64_t ne_u64 = (uint64_t)h.n_tokens * (uint64_t)h.out_dim;
    const uint64_t need   = ne_u64 * elem_sz;
    if (need == 0ULL || h.data_bytes != need || need > max_bytes) { fclose(f); return -1; }
    uint8_t *raw = (uint8_t *)malloc((size_t)need);
    if (!raw) { fclose(f); return -1; }
    if (fread(raw, 1, (size_t)need, f) != (size_t)need) { vis_fadvise_dontneed(fileno(f)); free(raw); fclose(f); return -1; }
    vis_fadvise_dontneed(fileno(f));
    fclose(f);
    if (h.data_crc32 != 0u && q4_vis_crc32(raw, (size_t)need) != h.data_crc32) {
        free(raw); return -1;
    }
    float *data = NULL;
    if (h.dtype == Q4_VDT_F32) {
        data = (float *)raw;
    } else {
        size_t ne = (size_t)h.n_tokens * h.out_dim;
        data = (float *)malloc(ne * sizeof(float));
        if (!data) { free(raw); return -1; }
        vis_unpack_vec_f32(Q4_VDT_F16, raw, (uint32_t)ne, data);
        free(raw);
    }
    out->data = data;
    out->n_tokens = h.n_tokens; out->grid_t = h.grid_t;
    out->grid_y = h.grid_y; out->grid_x = h.grid_x; out->out_dim = h.out_dim;
    out->src_w = h.src_w; out->src_h = h.src_h;
    out->resized_w = h.resized_w; out->resized_h = h.resized_h;
    return 0;
}

void q4_vis_mrope_opts_default(q4_vis_mrope_opts_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->tok_vision_start   = (int32_t)Q4_VIS_TOK_VISION_START;
    opts->tok_image_pad      = (int32_t)Q4_VIS_TOK_IMAGE_PAD;
    opts->tok_video_pad      = (int32_t)Q4_VIS_TOK_VIDEO_PAD;
    opts->out_dim            = Q4_VIS_OUT_HIDDEN_SIZE;
    opts->allow_trailing_pad = false;
}

static bool vis_mrope_validate_span(const q4_vis_span_t *sp, bool allow_zero_t,
                                    uint32_t *out_gt, uint32_t *out_gh, uint32_t *out_gw) {
    if (!sp) return false;
    uint32_t gt = sp->grid_t;
    if (gt == 0u) {
        if (!allow_zero_t) return false;
        gt = 1u;
    }
    uint32_t gh = sp->grid_y;
    uint32_t gw = sp->grid_x;
    if (gh == 0u || gw == 0u) return false;
    uint64_t hw = (uint64_t)gh * (uint64_t)gw;
    if (hw == 0ULL || hw > (uint64_t)UINT32_MAX) return false;
    uint64_t total = (uint64_t)gt * hw;
    if (total == 0ULL || total > (uint64_t)INT32_MAX) return false;
    if (out_gt) *out_gt = gt;
    if (out_gh) *out_gh = gh;
    if (out_gw) *out_gw = gw;
    return true;
}

int q4_vis_build_pos3d_ex(const int32_t *tokens, uint32_t n_tok,
                          const q4_vis_span_t *image_spans, uint32_t n_image_spans,
                          const q4_vis_span_t *video_spans, uint32_t n_video_spans,
                          const q4_vis_mrope_opts_t *opts,
                          int32_t *out_pos3d, int32_t *out_mrope_delta) {
    if (!tokens || n_tok == 0u || n_tok > (uint32_t)INT32_MAX || !out_pos3d || !out_mrope_delta) {
        return -1;
    }
    if ((n_image_spans > 0u && !image_spans) || (n_video_spans > 0u && !video_spans)) {
        return -1;
    }
    q4_vis_mrope_opts_t o;
    if (opts) o = *opts;
    else q4_vis_mrope_opts_default(&o);
    if (o.tok_vision_start == o.tok_image_pad ||
        o.tok_vision_start == o.tok_video_pad ||
        o.tok_image_pad    == o.tok_video_pad) {
        return -1;
    }
    if (!o.allow_trailing_pad &&
        (tokens[n_tok - 1u] == o.tok_image_pad || tokens[n_tok - 1u] == o.tok_video_pad)) {
        return -1;
    }
    for (uint32_t k = 0u; k < n_image_spans; k++) {
        if (!vis_mrope_validate_span(&image_spans[k], false, NULL, NULL, NULL)) return -1;
    }
    for (uint32_t k = 0u; k < n_video_spans; k++) {
        if (!vis_mrope_validate_span(&video_spans[k], false, NULL, NULL, NULL)) return -1;
    }

    uint32_t img_idx = 0u;
    uint32_t vid_idx = 0u;
    uint32_t pending_video = 0u;
    int64_t  pos = 0;
    uint32_t i = 0u;
    while (i < n_tok) {
        int32_t tid = tokens[i];
        if (tid != o.tok_image_pad && tid != o.tok_video_pad) {
            if (pos > (int64_t)INT32_MAX) return -1;
            out_pos3d[(size_t)i * 3u + 0u] = (int32_t)pos;
            out_pos3d[(size_t)i * 3u + 1u] = (int32_t)pos;
            out_pos3d[(size_t)i * 3u + 2u] = (int32_t)pos;
            pos += 1;
            i += 1u;
            continue;
        }
        /* Every visual run must immediately follow <|vision_start|> */
        if (i == 0u || tokens[i - 1u] != o.tok_vision_start) return -1;
        uint32_t end = i + 1u;
        while (end < n_tok && tokens[end] == tid) end++;
        uint32_t run_n = end - i;

        uint32_t gt = 0u, gh = 0u, gw = 0u;
        if (tid == o.tok_image_pad) {
            if (pending_video != 0u) return -1; /* interrupted video */
            if (img_idx >= n_image_spans) return -1;
            const q4_vis_span_t *sp = &image_spans[img_idx++];
            gt = sp->grid_t;
            gh = sp->grid_y;
            gw = sp->grid_x;
        } else {
            if (vid_idx >= n_video_spans) return -1;
            const q4_vis_span_t *sp = &video_spans[vid_idx];
            gt = sp->grid_t;
            gh = sp->grid_y;
            gw = sp->grid_x;
            uint64_t hw = (uint64_t)gh * (uint64_t)gw;
            if (pending_video != 0u || (uint64_t)run_n == hw) {
                pending_video = ((pending_video == 0u) ? gt : pending_video) - 1u;
                gt = 1u;
            }
            if (pending_video == 0u) vid_idx++;
        }

        uint64_t expected = (uint64_t)gt * (uint64_t)gh * (uint64_t)gw;
        if ((uint64_t)run_n != expected) return -1;

        uint32_t bump = gt;
        if (gh > bump) bump = gh;
        if (gw > bump) bump = gw;
        int64_t next_pos = pos + (int64_t)bump;
        if (next_pos > (int64_t)INT32_MAX) return -1;

        uint32_t hw32 = gh * gw;
        for (uint32_t j = 0u; j < run_n; j++) {
            uint32_t tt = j / hw32;
            uint32_t rem = j % hw32;
            uint32_t hh = rem / gw;
            uint32_t ww = rem % gw;
            out_pos3d[(size_t)(i + j) * 3u + 0u] = (int32_t)(pos + (int64_t)tt);
            out_pos3d[(size_t)(i + j) * 3u + 1u] = (int32_t)(pos + (int64_t)hh);
            out_pos3d[(size_t)(i + j) * 3u + 2u] = (int32_t)(pos + (int64_t)ww);
        }
        pos = next_pos;
        i = end;
    }

    if (pending_video != 0u || img_idx != n_image_spans || vid_idx != n_video_spans) return -1;
    int64_t delta = pos - (int64_t)n_tok;
    if (delta < (int64_t)INT32_MIN || delta > (int64_t)INT32_MAX) return -1;
    *out_mrope_delta = (int32_t)delta;
    return 0;
}

int q4_vis_build_pos3d(const int32_t *tokens, uint32_t n_tok,
                       const q4_vis_span_t *spans, uint32_t n_spans,
                       int32_t *out_pos3d, int32_t *out_mrope_delta) {
    if (!tokens || n_tok == 0u || n_tok > (uint32_t)INT32_MAX || !out_pos3d || !out_mrope_delta) {
        return -1;
    }
    if (n_spans > 0u && !spans) return -1;
    /* Rule 3 (QWEN4_VISION_SPEC.md Section 5.2): prompt cannot end in <|image_pad|> / <|video_pad|> */
    if (tokens[n_tok - 1u] == (int32_t)Q4_VIS_TOK_IMAGE_PAD ||
        tokens[n_tok - 1u] == (int32_t)Q4_VIS_TOK_VIDEO_PAD) {
        return -1;
    }
    for (uint32_t k = 0u; k < n_spans; k++) {
        if (!vis_mrope_validate_span(&spans[k], true, NULL, NULL, NULL)) return -1;
    }

    int64_t  p = 0;
    uint32_t si = 0u;
    uint32_t pending_video = 0u;
    uint32_t i = 0u;
    while (i < n_tok) {
        int32_t tid = tokens[i];
        if (tid == (int32_t)Q4_VIS_TOK_IMAGE_PAD || tid == (int32_t)Q4_VIS_TOK_VIDEO_PAD) {
            if (i == 0u || tokens[i - 1u] != (int32_t)Q4_VIS_TOK_VISION_START) return -1;
            uint32_t end = i + 1u;
            while (end < n_tok && tokens[end] == tid) end++;
            uint32_t run_n = end - i;

            uint32_t nt = 0u, ny = 0u, nx = 0u;
            if (tid == (int32_t)Q4_VIS_TOK_IMAGE_PAD) {
                if (pending_video != 0u) return -1; /* interrupted video */
                if (!spans || si >= n_spans) return -1;
                const q4_vis_span_t *sp = &spans[si++];
                nt = sp->grid_t ? sp->grid_t : 1u;
                ny = sp->grid_y;
                nx = sp->grid_x;
            } else {
                if (!spans || si >= n_spans) return -1;
                const q4_vis_span_t *sp = &spans[si];
                nt = sp->grid_t ? sp->grid_t : 1u;
                ny = sp->grid_y;
                nx = sp->grid_x;
                uint64_t hw = (uint64_t)ny * (uint64_t)nx;
                if (pending_video != 0u || (uint64_t)run_n == hw) {
                    pending_video = ((pending_video == 0u) ? nt : pending_video) - 1u;
                    nt = 1u;
                }
                if (pending_video == 0u) si++;
            }

            uint64_t expected = (uint64_t)nt * (uint64_t)ny * (uint64_t)nx;
            if ((uint64_t)run_n != expected) return -1;

            uint32_t adv = nt;
            if (ny > adv) adv = ny;
            if (nx > adv) adv = nx;
            int64_t next_p = p + (int64_t)adv;
            if (next_p > (int64_t)INT32_MAX) return -1;

            uint32_t hw32 = ny * nx;
            for (uint32_t j = 0u; j < run_n; j++) {
                uint32_t tt = j / hw32;
                uint32_t rem = j % hw32;
                uint32_t yy = rem / nx;
                uint32_t xx = rem % nx;
                out_pos3d[(size_t)(i + j) * 3u + 0u] = (int32_t)(p + (int64_t)tt);
                out_pos3d[(size_t)(i + j) * 3u + 1u] = (int32_t)(p + (int64_t)yy);
                out_pos3d[(size_t)(i + j) * 3u + 2u] = (int32_t)(p + (int64_t)xx);
            }
            p = next_p;
            i = end;
        } else {
            if (p > (int64_t)INT32_MAX) return -1;
            out_pos3d[(size_t)i * 3u + 0u] = (int32_t)p;
            out_pos3d[(size_t)i * 3u + 1u] = (int32_t)p;
            out_pos3d[(size_t)i * 3u + 2u] = (int32_t)p;
            p += 1;
            i += 1u;
        }
    }
    if (pending_video != 0u || si != n_spans) return -1;
    int64_t delta = p - (int64_t)n_tok;
    if (delta < (int64_t)INT32_MIN || delta > (int64_t)INT32_MAX) return -1;
    *out_mrope_delta = (int32_t)delta;
    return 0;
}

int q4_vis_map_prompt_embs_ex(const int32_t *tokens, uint32_t n_tok,
                              const q4_vis_span_t *image_spans, uint32_t n_image_spans,
                              const q4_vis_span_t *video_spans, uint32_t n_video_spans,
                              const q4_vis_mrope_opts_t *opts,
                              const float **out_row_ptrs) {
    if (!tokens || !out_row_ptrs || n_tok > (uint32_t)INT32_MAX) return -1;
    if ((n_image_spans > 0u && !image_spans) || (n_video_spans > 0u && !video_spans)) return -1;

    q4_vis_mrope_opts_t o;
    if (opts) o = *opts;
    else q4_vis_mrope_opts_default(&o);
    if (o.tok_vision_start == o.tok_image_pad ||
        o.tok_vision_start == o.tok_video_pad ||
        o.tok_image_pad    == o.tok_video_pad) {
        return -1;
    }
    const size_t row_stride = o.out_dim ? (size_t)o.out_dim : (size_t)Q4_VIS_OUT_HIDDEN_SIZE;

    for (uint32_t k = 0u; k < n_tok; k++) out_row_ptrs[k] = NULL;
    if (n_tok == 0u) {
        return (n_image_spans == 0u && n_video_spans == 0u) ? 0 : -1;
    }
    if (!o.allow_trailing_pad &&
        (tokens[n_tok - 1u] == o.tok_image_pad || tokens[n_tok - 1u] == o.tok_video_pad)) {
        return -1;
    }
    for (uint32_t k = 0u; k < n_image_spans; k++) {
        if (!image_spans[k].emb || !vis_mrope_validate_span(&image_spans[k], false, NULL, NULL, NULL)) {
            return -1;
        }
    }
    for (uint32_t k = 0u; k < n_video_spans; k++) {
        if (!video_spans[k].emb || !vis_mrope_validate_span(&video_spans[k], false, NULL, NULL, NULL)) {
            return -1;
        }
    }

    uint32_t img_idx = 0u;
    uint32_t vid_idx = 0u;
    uint32_t pending_video = 0u;
    uint64_t matched = 0ULL;
    uint32_t i = 0u;
    while (i < n_tok) {
        int32_t tid = tokens[i];
        if (tid != o.tok_image_pad && tid != o.tok_video_pad) {
            i += 1u;
            continue;
        }
        if (i == 0u || tokens[i - 1u] != o.tok_vision_start) return -1;
        uint32_t end = i + 1u;
        while (end < n_tok && tokens[end] == tid) end++;
        uint32_t run_n = end - i;

        const q4_vis_span_t *sp = NULL;
        uint32_t eff_gt = 0u, gh = 0u, gw = 0u, slice_idx = 0u;
        if (tid == o.tok_image_pad) {
            if (pending_video != 0u) return -1;
            if (img_idx >= n_image_spans) return -1;
            sp = &image_spans[img_idx++];
            eff_gt = sp->grid_t;
            gh = sp->grid_y;
            gw = sp->grid_x;
        } else {
            if (vid_idx >= n_video_spans) return -1;
            sp = &video_spans[vid_idx];
            uint32_t full_gt = sp->grid_t;
            gh = sp->grid_y;
            gw = sp->grid_x;
            uint64_t hw = (uint64_t)gh * (uint64_t)gw;
            if (pending_video != 0u || (uint64_t)run_n == hw) {
                slice_idx = (pending_video == 0u) ? 0u : (full_gt - pending_video);
                pending_video = ((pending_video == 0u) ? full_gt : pending_video) - 1u;
                eff_gt = 1u;
            } else {
                eff_gt = full_gt;
            }
            if (pending_video == 0u) vid_idx++;
        }

        uint64_t hw = (uint64_t)gh * (uint64_t)gw;
        uint64_t expected = (uint64_t)eff_gt * hw;
        if ((uint64_t)run_n != expected) return -1;

        const size_t base_row = (size_t)slice_idx * (size_t)hw;
        for (uint32_t j = 0u; j < run_n; j++) {
            out_row_ptrs[i + j] = sp->emb + (base_row + (size_t)j) * row_stride;
        }
        matched += (uint64_t)run_n;
        if (matched > (uint64_t)INT32_MAX) return -1;
        i = end;
    }

    if (pending_video != 0u || img_idx != n_image_spans || vid_idx != n_video_spans) return -1;
    return (int)matched;
}

int q4_vis_map_prompt_embs(const int32_t *tokens, uint32_t n_tok,
                           const q4_vis_span_t *spans, uint32_t n_spans,
                           const float **out_row_ptrs) {
    if (!tokens || !out_row_ptrs || n_tok > (uint32_t)INT32_MAX) return -1;
    if (n_spans > 0u && !spans) return -1;
    for (uint32_t k = 0u; k < n_tok; k++) out_row_ptrs[k] = NULL;
    for (uint32_t k = 0u; k < n_spans; k++) {
        if (!spans[k].emb || !vis_mrope_validate_span(&spans[k], true, NULL, NULL, NULL)) {
            return -1;
        }
    }

    uint32_t si = 0u, i = 0u, pending_video = 0u;
    uint64_t matched = 0ULL;
    while (i < n_tok) {
        int32_t tid = tokens[i];
        if (tid == (int32_t)Q4_VIS_TOK_IMAGE_PAD || tid == (int32_t)Q4_VIS_TOK_VIDEO_PAD) {
            if (i == 0u || tokens[i - 1u] != (int32_t)Q4_VIS_TOK_VISION_START) return -1;
            uint32_t end = i + 1u;
            while (end < n_tok && tokens[end] == tid) end++;
            uint32_t run_n = end - i;

            const q4_vis_span_t *sp = NULL;
            uint32_t eff_nt = 0u, ny = 0u, nx = 0u, slice_idx = 0u;
            if (tid == (int32_t)Q4_VIS_TOK_IMAGE_PAD) {
                if (pending_video != 0u) return -1;
                if (!spans || si >= n_spans) return -1;
                sp = &spans[si++];
                eff_nt = sp->grid_t ? sp->grid_t : 1u;
                ny = sp->grid_y;
                nx = sp->grid_x;
            } else {
                if (!spans || si >= n_spans) return -1;
                sp = &spans[si];
                uint32_t full_nt = sp->grid_t ? sp->grid_t : 1u;
                ny = sp->grid_y;
                nx = sp->grid_x;
                uint64_t hw = (uint64_t)ny * (uint64_t)nx;
                if (pending_video != 0u || (uint64_t)run_n == hw) {
                    slice_idx = (pending_video == 0u) ? 0u : (full_nt - pending_video);
                    pending_video = ((pending_video == 0u) ? full_nt : pending_video) - 1u;
                    eff_nt = 1u;
                } else {
                    eff_nt = full_nt;
                }
                if (pending_video == 0u) si++;
            }

            uint64_t hw = (uint64_t)ny * (uint64_t)nx;
            uint64_t expected = (uint64_t)eff_nt * hw;
            if ((uint64_t)run_n != expected) return -1;

            const size_t base_row = (size_t)slice_idx * (size_t)hw;
            for (uint32_t j = 0u; j < run_n; j++) {
                out_row_ptrs[i + j] = sp->emb + (base_row + (size_t)j) * (size_t)Q4_VIS_OUT_HIDDEN_SIZE;
            }
            matched += (uint64_t)run_n;
            if (matched > (uint64_t)INT32_MAX) return -1;
            i = end;
        } else {
            i++;
        }
    }
    if (pending_video != 0u || si != n_spans) return -1;
    return (int)matched;
}

int q4_vis_mrope_phase(int32_t pos_t, int32_t pos_h, int32_t pos_w,
                       float out_cos[32], float out_sin[32]) {
    if (pos_t < 0 || pos_h < 0 || pos_w < 0 || !out_cos || !out_sin) return -1;
    static const double INV_TWO_PI = 0.159154943091895335768883763372514362;
    static const double TWO_PI_HI  = 6.283185307179586231995926937088370323e+00;
    static const double TWO_PI_LO  = 2.449293598294706413580420064234383276e-16;
    static const double THETA      = 10000000.0;
    for (uint32_t i = 0u; i < 32u; i++) {
        uint32_t axis = q4_vis_mrope_axis(i); /* section = [11, 11, 10] */
        int32_t p = (axis == 0u) ? pos_t : ((axis == 1u) ? pos_h : pos_w);
        double inv_freq = 1.0 / pow(THETA, (double)(2u * i) / 64.0);
        double angle = (double)p * inv_freq;
        if (fabs(angle) > 3.14159265358979323846) {
            double k = floor(angle * INV_TWO_PI + 0.5);
            angle = (angle - k * TWO_PI_HI) - k * TWO_PI_LO;
        }
        out_cos[i] = (float)cos(angle);
        out_sin[i] = (float)sin(angle);
    }
    return 0;
}

int q4_vis_mrope_rotate_head(float *head, uint32_t head_dim,
                             int32_t pos_t, int32_t pos_h, int32_t pos_w) {
    if (!head || head_dim < 64u) return -1;
    float cos_t[32], sin_t[32];
    if (q4_vis_mrope_phase(pos_t, pos_h, pos_w, cos_t, sin_t) != 0) return -1;
    for (uint32_t j = 0u; j < 32u; j++) {
        float a = head[j];
        float b = head[j + 32u];
        head[j]       = a * cos_t[j] - b * sin_t[j];
        head[j + 32u] = b * cos_t[j] + a * sin_t[j];
    }
    return 0;
}

/* ============================================================================
 * 12. Native Video Encoding (Conv3D[2,16,16], 3D M-RoPE, libmediandk / ffmpeg)
 * ========================================================================== */

void q4_vis_video_frames_free(q4_vis_video_frames_t *vf) {
    if (!vf) return;
    if (vf->frames) {
        for (uint32_t i = 0; i < vf->n_frames; i++) {
            q4_vis_image_free(&vf->frames[i]);
        }
        free(vf->frames);
    }
    free(vf->indices);
    memset(vf, 0, sizeof(*vf));
}

int q4_vis_sample_frame_indices(uint32_t total_num_frames, double src_fps,
                                double target_fps, uint32_t target_num_frames,
                                uint32_t min_frames, uint32_t max_frames,
                                uint32_t *out_indices, uint32_t *out_count) {
    if (total_num_frames == 0u || !out_indices || !out_count) return -1;
    /* Reject conflicting explicit target_num_frames AND target_fps */
    if (target_num_frames > 0u && target_fps > 0.0) return -1;
    if (max_frames == 0u) max_frames = Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES;
    if (max_frames > Q4_VIS_HARD_MAX_FRAMES) max_frames = Q4_VIS_HARD_MAX_FRAMES;
    if (min_frames == 0u) min_frames = 1u;
    if (src_fps <= 0.0) src_fps = 24.0;

    uint32_t n_samp = 0u;
    if (target_num_frames > 0u) {
        n_samp = target_num_frames;
    } else {
        double tf = (target_fps > 0.0) ? target_fps : Q4_VIS_DEFAULT_VIDEO_FPS;
        double est = ((double)total_num_frames / src_fps) * tf;
        n_samp = (est > (double)Q4_VIS_HARD_MAX_FRAMES) ? Q4_VIS_HARD_MAX_FRAMES
                                                        : (uint32_t)est;
    }
    if (n_samp < min_frames) n_samp = min_frames;
    if (n_samp > max_frames) n_samp = max_frames;
    if (n_samp > total_num_frames) n_samp = total_num_frames;
    if (n_samp == 0u) n_samp = 1u;

    if (n_samp == 1u) {
        out_indices[0] = 0u;
    } else {
        double step = (double)(total_num_frames - 1u) / (double)(n_samp - 1u);
        for (uint32_t k = 0; k < n_samp; k++) {
            long long idx = llrint((double)k * step);
            if (idx < 0) idx = 0;
            if ((uint64_t)idx >= (uint64_t)total_num_frames) idx = (long long)(total_num_frames - 1u);
            out_indices[k] = (uint32_t)idx;
        }
    }
    *out_count = n_samp;
    return 0;
}

int q4_vis_compute_timestamps(const uint32_t *indices, uint32_t n_frames,
                              double meta_fps,
                              double *out_timestamps, uint32_t *out_nt) {
    if (!indices || n_frames == 0u || meta_fps <= 0.0 || !out_timestamps || !out_nt) return -1;
    uint32_t t_pad = (n_frames & 1u) ? (n_frames + 1u) : n_frames;
    uint32_t nt = t_pad / 2u;
    for (uint32_t f = 0; f < nt; f++) {
        uint32_t i0 = indices[2u * f];
        uint32_t i1 = (2u * f + 1u < n_frames) ? indices[2u * f + 1u] : indices[n_frames - 1u];
        double t0 = (double)i0 / meta_fps;
        double t1 = (double)i1 / meta_fps;
        out_timestamps[f] = 0.5 * (t0 + t1);
    }
    *out_nt = nt;
    return 0;
}

int q4_vis_smart_resize_video(uint32_t n_frames, uint32_t w, uint32_t h,
                              uint32_t align, uint32_t temporal_factor,
                              uint64_t min_pixels, uint64_t max_pixels,
                              uint32_t *out_w, uint32_t *out_h) {
    if (n_frames == 0u || w == 0u || h == 0u || align == 0u || temporal_factor == 0u ||
        !out_w || !out_h) {
        return -1;
    }
    uint32_t t_bar = ((n_frames + temporal_factor - 1u) / temporal_factor) * temporal_factor;
    double fh = (double)h, fw = (double)w;
    if (h < align || w < align) {
        double sc = ((double)align / fh > (double)align / fw)
                  ? ((double)align / fh) : ((double)align / fw);
        h = (uint32_t)(fh * sc);
        w = (uint32_t)(fw * sc);
        if (h == 0u) h = 1u;
        if (w == 0u) w = 1u;
        fh = (double)h;
        fw = (double)w;
    }
    double aspect = (fh > fw) ? (fh / fw) : (fw / fh);
    if (aspect > 200.0) return -1;

    uint32_t hb = (uint32_t)llrint(fh / (double)align) * align;
    uint32_t wb = (uint32_t)llrint(fw / (double)align) * align;
    if (hb < align) hb = align;
    if (wb < align) wb = align;

    uint64_t vol = (uint64_t)t_bar * (uint64_t)hb * (uint64_t)wb;
    if (max_pixels > 0ULL && vol > max_pixels) {
        double beta = sqrt(((double)t_bar * fh * fw) / (double)max_pixels);
        hb = (uint32_t)floor(fh / beta / (double)align) * align;
        wb = (uint32_t)floor(fw / beta / (double)align) * align;
        if (hb < align) hb = align;
        if (wb < align) wb = align;
    } else if (min_pixels > 0ULL && vol < min_pixels) {
        double beta = sqrt((double)min_pixels / ((double)t_bar * fh * fw));
        hb = (uint32_t)ceil(fh * beta / (double)align) * align;
        wb = (uint32_t)ceil(fw * beta / (double)align) * align;
    }
    /* Guard: each single spatial frame must fit DSP per-call ceiling (pw*ph <= 4096) */
    const uint32_t ps = (align >= 2u) ? (align / 2u) : 1u;
    while (((uint64_t)(wb / ps) * (uint64_t)(hb / ps)) > 4096ULL && (wb > align || hb > align)) {
        if (wb >= hb && wb > align) wb -= align;
        else if (hb > align)        hb -= align;
    }
    *out_w = wb;
    *out_h = hb;
    return 0;
}

int q4_vis_expand_emb_to_spans(const q4_vis_emb_t *emb,
                               q4_vis_span_t *out_spans, uint32_t out_cap) {
    if (!emb || !emb->data || emb->grid_y == 0u || emb->grid_x == 0u || !out_spans) return -1;
    uint32_t nt = emb->grid_t ? emb->grid_t : 1u;
    if (nt > out_cap) return -1;
    size_t per_pair = (size_t)emb->grid_y * (size_t)emb->grid_x;
    if ((uint64_t)nt * (uint64_t)per_pair != (uint64_t)emb->n_tokens) return -1;
    const size_t stride = emb->out_dim ? (size_t)emb->out_dim : (size_t)Q4_VIS_OUT_HIDDEN_SIZE;
    for (uint32_t f = 0; f < nt; f++) {
        out_spans[f].grid_t = 1u;
        out_spans[f].grid_y = emb->grid_y;
        out_spans[f].grid_x = emb->grid_x;
        out_spans[f].emb    = emb->data + (size_t)f * per_pair * stride;
    }
    return (int)nt;
}

static uint64_t vis_effective_vid_max_pixels(const q4_vis_header_t *hdr,
                                             const q4_vis_encode_opts_t *o) {
    if (o->vid_max_pixels > 0ULL) {
        return (o->vid_max_pixels > 469762048ULL) ? 469762048ULL : o->vid_max_pixels;
    }
    uint64_t max_px = Q4_VIS_MOBILE_VID_MAX_PIXELS;
    if (hdr->vid_max_pixels > 0u && max_px > (uint64_t)hdr->vid_max_pixels) {
        max_px = (uint64_t)hdr->vid_max_pixels;
    }
    return max_px;
}

int q4_vis_prepare_video_patches(const char *q4v_path,
                                 const q4_vis_image_t *frames, uint32_t n_frames,
                                 const q4_vis_encode_opts_t *opts,
                                 q4_vis_patches_t *out) {
    if (!q4v_path || !frames || n_frames == 0u || n_frames > Q4_VIS_HARD_MAX_FRAMES || !out) {
        return -1;
    }
    for (uint32_t i = 0; i < n_frames; i++) {
        if (!frames[i].rgb || !vis_dims_valid(frames[i].w, frames[i].h)) return -1;
    }
    memset(out, 0, sizeof(*out));
    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    /* Validate header + verify full Conv3D dims[2] == 2 (reject still-only .q4v!) */
    int fd = open(q4v_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)Q4_VIS_HEADER_BYTES) { close(fd); return -1; }
    size_t fsz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return -1; }

    q4_vis_header_t hdr;
    int vrc = q4v_validate_mem(base, fsz, o.verify_crc, o.verify_tensor_crc, &hdr);
    bool conv3d_ok = false;
    if (vrc == 0) {
        const q4_vis_tensor_desc_t *dir = (const q4_vis_tensor_desc_t *)(base + hdr.tensor_dir_off);
        const q4_vis_tensor_desc_t *d_pw = q4v_find_tensor(dir, hdr.tensor_count,
                                                           Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL);
        if ((hdr.flags & Q4_VFLAG_STILL_PRE_SUMMED) == 0u &&
            hdr.temporal_patch_size == 2u &&
            d_pw && d_pw->ndims == 5u && d_pw->dims[2] == 2u &&
            (d_pw->flags & Q4_VTFLAG_TEMPORAL_SUMMED) == 0u) {
            conv3d_ok = true;
        }
    }
#if defined(MADV_DONTNEED)
    (void)madvise(base, fsz, MADV_DONTNEED);
#endif
    munmap(base, fsz);
    vis_fadvise_dontneed(fd);
    close(fd);

    if (vrc != 0) return -1;
    if (!conv3d_ok) {
        fprintf(stderr, "[q4-npu] vision: Vision archive is still-only (dims[2]!=2); "
                        "video requires full Conv3D .q4v\n");
        return -1;
    }

    const uint32_t P     = hdr.patch_size;
    const uint32_t align = P * hdr.spatial_merge_size;
    uint64_t min_px = o.override_min_pixels
                    ? (uint64_t)o.min_pixels
                    : (uint64_t)(hdr.vid_min_pixels ? hdr.vid_min_pixels : Q4_VIS_VID_MIN_PIXELS);
    uint64_t max_px = vis_effective_vid_max_pixels(&hdr, &o);

    uint32_t rw = 0u, rh = 0u;
    if (q4_vis_smart_resize_video(n_frames, frames[0].w, frames[0].h, align, 2u,
                                  min_px, max_px, &rw, &rh) != 0) {
        return -1;
    }

    const uint32_t t_pad = (n_frames & 1u) ? (n_frames + 1u) : n_frames;
    const uint32_t nt    = t_pad / 2u;
    const uint32_t pw    = rw / P;
    const uint32_t ph    = rh / P;
    const uint32_t nx    = pw / 2u;
    const uint32_t ny    = ph / 2u;
    const uint32_t N_sp  = pw * ph;
    const uint32_t N     = nt * N_sp;
    const uint32_t M     = nt * nx * ny;
    const uint32_t K_vid = 3u * 2u * P * P; /* 1536 */

    /* Stream ONLY 2 resized frames at a time (< 4 MiB RGB+CHW scratch even for 64 frames!) */
    uint8_t *res_rgb = (uint8_t *)malloc((size_t)rw * rh * 3u);
    float   *chw0    = (float *)malloc((size_t)3u * rw * rh * sizeof(float));
    float   *chw1    = (float *)malloc((size_t)3u * rw * rh * sizeof(float));
    float   *p_col   = (float *)malloc((size_t)N * K_vid * sizeof(float));
    if (!res_rgb || !chw0 || !chw1 || !p_col) {
        free(res_rgb); free(chw0); free(chw1); free(p_col);
        return -1;
    }

    const size_t plane = (size_t)rw * rh;
    const uint32_t pp = P * P;
    for (uint32_t ti = 0; ti < nt; ti++) {
        uint32_t i0 = 2u * ti;
        uint32_t i1 = (2u * ti + 1u < n_frames) ? (2u * ti + 1u) : (n_frames - 1u);

        if (frames[i0].w == rw && frames[i0].h == rh) {
            q4_vis_normalize_chw(frames[i0].rgb, rw, rh, hdr.image_mean, hdr.image_std, chw0);
        } else {
            if (q4_vis_resize_bicubic_rgb(frames[i0].rgb, frames[i0].w, frames[i0].h,
                                          res_rgb, rw, rh) != 0) {
                free(res_rgb); free(chw0); free(chw1); free(p_col);
                return -1;
            }
            q4_vis_normalize_chw(res_rgb, rw, rh, hdr.image_mean, hdr.image_std, chw0);
        }

        const float *p_chw1 = chw0;
        if (i1 != i0) {
            if (frames[i1].w == rw && frames[i1].h == rh) {
                q4_vis_normalize_chw(frames[i1].rgb, rw, rh, hdr.image_mean, hdr.image_std, chw1);
            } else {
                if (q4_vis_resize_bicubic_rgb(frames[i1].rgb, frames[i1].w, frames[i1].h,
                                              res_rgb, rw, rh) != 0) {
                    free(res_rgb); free(chw0); free(chw1); free(p_col);
                    return -1;
                }
                q4_vis_normalize_chw(res_rgb, rw, rh, hdr.image_mean, hdr.image_std, chw1);
            }
            p_chw1 = chw1;
        }

        for (uint32_t t_sp = 0; t_sp < N_sp; t_sp++) {
            uint32_t tx = 0u, ty = 0u;
            q4_vis_patch_xy(t_sp, nx, &tx, &ty);
            const size_t row = (size_t)ti * (size_t)N_sp + (size_t)t_sp;
            float *pd = p_col + row * (size_t)K_vid;
            for (uint32_t c = 0; c < 3u; c++) {
                const float *cp0 = chw0   + (size_t)c * plane;
                const float *cp1 = p_chw1 + (size_t)c * plane;
                for (uint32_t ky = 0; ky < P; ky++) {
                    const size_t src_off = (size_t)(ty * P + ky) * (size_t)rw + (size_t)tx * P;
                    memcpy(pd + (size_t)(c * 2u + 0u) * pp + (size_t)ky * P,
                           cp0 + src_off, (size_t)P * sizeof(float));
                    memcpy(pd + (size_t)(c * 2u + 1u) * pp + (size_t)ky * P,
                           cp1 + src_off, (size_t)P * sizeof(float));
                }
            }
        }
    }

    free(res_rgb);
    free(chw0);
    free(chw1);

    out->patches   = p_col;
    out->n_patches = N;
    out->patch_dim = K_vid;
    out->grid_t    = nt;
    out->pw        = pw;
    out->ph        = ph;
    out->nx        = nx;
    out->ny        = ny;
    out->n_tokens  = M;
    out->src_w     = frames[0].w;
    out->src_h     = frames[0].h;
    out->resized_w = rw;
    out->resized_h = rh;
    out->hdr       = hdr;
    return 0;
}

int q4_vis_encode_video_patches(const char *q4v_path,
                                const q4_vis_patches_t *vp,
                                const q4_vis_encode_opts_t *opts,
                                q4_vis_emb_t *out) {
    if (!q4v_path || !vp || !vp->patches || !out) return -1;
    if (vp->grid_t == 0u || vp->pw == 0u || vp->ph == 0u ||
        (vp->pw & 1u) != 0u || (vp->ph & 1u) != 0u) {
        return -1;
    }
    const uint32_t nt   = vp->grid_t;
    const uint32_t pw   = vp->pw;
    const uint32_t ph   = vp->ph;
    const uint32_t nx   = pw / 2u;
    const uint32_t ny   = ph / 2u;
    const uint64_t n_sp64 = (uint64_t)pw * (uint64_t)ph;
    const uint64_t m_sp64 = (uint64_t)nx * (uint64_t)ny;
    if (vp->nx != nx || vp->ny != ny ||
        n_sp64 == 0ULL || n_sp64 > (uint64_t)UINT32_MAX ||
        (uint64_t)nt * n_sp64 != (uint64_t)vp->n_patches ||
        (uint64_t)nt * m_sp64 != (uint64_t)vp->n_tokens) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    double t0 = vis_now_ms();

    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    int fd = open(q4v_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)Q4_VIS_HEADER_BYTES) {
        close(fd); return -1;
    }
    size_t fsz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return -1; }
#if defined(MADV_SEQUENTIAL)
    (void)madvise(base, fsz, MADV_SEQUENTIAL);
#endif

    q4_vis_header_t hdr;
    if (q4v_validate_mem(base, fsz, o.verify_crc, o.verify_tensor_crc, &hdr) != 0) {
#if defined(MADV_DONTNEED)
        (void)madvise(base, fsz, MADV_DONTNEED);
#endif
        munmap(base, fsz); vis_fadvise_dontneed(fd); close(fd);
        return -1;
    }
    const q4_vis_tensor_desc_t *dir = (const q4_vis_tensor_desc_t *)(base + hdr.tensor_dir_off);
    const uint32_t D   = hdr.hidden_size;
    const uint32_t H   = hdr.num_heads;
    const uint32_t HD  = hdr.head_dim;
    const uint32_t FFN = hdr.intermediate_size;
    const uint32_t P   = hdr.patch_size;
    const uint32_t G   = hdr.pos_grid_size;
    const uint32_t MI  = hdr.merger_in_size;
    const uint32_t MH  = hdr.merger_hidden_size;
    const uint32_t DO  = hdr.out_hidden_size;

    const uint32_t N_sp  = (uint32_t)n_sp64;
    const uint32_t M_sp  = (uint32_t)m_sp64;
    const uint32_t M     = vp->n_tokens;
    const uint32_t K_vid = 3u * 2u * P * P; /* 1536 for P=16 */

    /* Temporal chunk ceiling matching DSP <=4096 patches/call (0-ULP invariant!) */
    uint32_t nt_chunk = (N_sp > 0u) ? (4096u / N_sp) : 1u;
    if (nt_chunk == 0u) nt_chunk = 1u;
    if (o.video_max_chunk_nt > 0u && o.video_max_chunk_nt < nt_chunk) {
        nt_chunk = o.video_max_chunk_nt;
    }
    if (nt_chunk > nt) nt_chunk = nt;
    const uint32_t N_max = nt_chunk * N_sp;
    const uint32_t M_max = nt_chunk * M_sp;

    uint32_t n_threads = o.n_threads;
    if (n_threads == 0u) {
        long nc = sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = (nc > 6) ? 6u : ((nc > 0) ? (uint32_t)nc : 1u);
    }

    vis_ocl_t ocl;
    memset(&ocl, 0, sizeof(ocl));
    if (o.backend == Q4_VIS_BACKEND_GPU) (void)vis_ocl_try_init(&ocl);

    vis_pool_t pool;
    vis_pool_init(&pool, ocl.ok ? 1u : n_threads, ocl.ok);

    float    *x       = (float *)malloc((size_t)N_max * D * sizeof(float));
    float    *hbuf    = (float *)malloc((size_t)N_max * D * sizeof(float));
    float    *qkv     = (float *)malloc((size_t)N_max * 3u * D * sizeof(float));
    float    *ffn_buf = (float *)malloc((size_t)N_max * FFN * sizeof(float));
    uint32_t vmax_len = 3u * D;
    if (FFN > vmax_len) vmax_len = FFN;
    if (MH  > vmax_len) vmax_len = MH;
    if (DO  > vmax_len) vmax_len = DO;
    float    *vec_max = (float *)malloc((size_t)vmax_len * sizeof(float));
    const size_t norm_cap = (MI > D) ? (size_t)MI : (size_t)D;
    float    *nw_buf  = (float *)malloc(norm_cap * sizeof(float));
    float    *nb_buf  = (float *)malloc(norm_cap * sizeof(float));
    float    *m1      = (float *)malloc((size_t)M_max * MH * sizeof(float));
    float    *y_out   = (float *)malloc((size_t)M * DO * sizeof(float));
    float    *pos_sp  = (float *)malloc((size_t)N_sp * D * sizeof(float));
    uint32_t *tx_arr  = (uint32_t *)malloc((size_t)N_sp * sizeof(uint32_t));
    uint32_t *ty_arr  = (uint32_t *)malloc((size_t)N_sp * sizeof(uint32_t));
    float    *rope_c  = (float *)malloc((size_t)N_sp * (HD / 2u) * sizeof(float));
    float    *rope_s  = (float *)malloc((size_t)N_sp * (HD / 2u) * sizeof(float));

    int rc = -1;
    if (!x || !hbuf || !qkv || !ffn_buf || !vec_max || !nw_buf || !nb_buf ||
        !m1 || !y_out || !pos_sp || !tx_arr || !ty_arr || !rope_c || !rope_s) {
        goto done;
    }

    if ((hdr.flags & Q4_VFLAG_STILL_PRE_SUMMED) != 0u ||
        hdr.temporal_patch_size != 2u || vp->patch_dim != K_vid) {
        goto done;
    }

    const q4_vis_tensor_desc_t *d_pw = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *d_pb = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_PATCH_EMBED_B, Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *d_pe = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_POS_EMBED_W,   Q4_VIS_LAYER_GLOBAL);
    if (!d_pw || !d_pb || !d_pe) goto done;
    if ((d_pw->flags & Q4_VTFLAG_TEMPORAL_SUMMED) != 0u ||
        d_pw->ndims != 5u || d_pw->dims[0] != D || d_pw->dims[1] != 3u ||
        d_pw->dims[2] != 2u || d_pw->dims[3] != P || d_pw->dims[4] != P) goto done;
    uint32_t min_rs_pw = q4_vis_row_bytes(d_pw->dtype, K_vid);
    uint32_t rs_pw = d_pw->row_stride_bytes ? d_pw->row_stride_bytes : min_rs_pw;
    if (min_rs_pw == 0u || rs_pw < min_rs_pw || (uint64_t)D * rs_pw > d_pw->byte_size) goto done;

    for (uint32_t s = 0; s < N_sp; s++) {
        q4_vis_patch_xy(s, nx, &tx_arr[s], &ty_arr[s]);
    }

    /* Precompute shared spatial pos_embed [N_sp, D] once (identical for all temporal pairs ti) */
    {
        uint32_t pe_rs = 0u;
        if (!check_mat2d(d_pe, G * G, D, &pe_rs)) goto done;
        float *r00 = (float *)malloc((size_t)D * sizeof(float));
        float *r01 = (float *)malloc((size_t)D * sizeof(float));
        float *r10 = (float *)malloc((size_t)D * sizeof(float));
        float *r11 = (float *)malloc((size_t)D * sizeof(float));
        if (!r00 || !r01 || !r10 || !r11) { free(r00); free(r01); free(r10); free(r11); goto done; }
        double sfx = (pw > 1u && G > 1u) ? ((double)(pw - 1u) / (double)(G - 1u)) : ((double)pw / (double)G);
        double sfy = (ph > 1u && G > 1u) ? ((double)(ph - 1u) / (double)(G - 1u)) : ((double)ph / (double)G);
        const uint8_t *pe_base = base + d_pe->file_offset;
        for (uint32_t s = 0; s < N_sp; s++) {
            double fy = (double)ty_arr[s] / sfy;
            double fx = (double)tx_arr[s] / sfx;
            int y0 = (int)floor(fy); if (y0 < 0) y0 = 0; if (y0 >= (int)G) y0 = (int)G - 1;
            int x0 = (int)floor(fx); if (x0 < 0) x0 = 0; if (x0 >= (int)G) x0 = (int)G - 1;
            int y1 = (y0 + 1 < (int)G) ? (y0 + 1) : ((int)G - 1);
            int x1 = (x0 + 1 < (int)G) ? (x0 + 1) : ((int)G - 1);
            double dy = fy - (double)y0; if (dy < 0.0) dy = 0.0; if (dy > 1.0) dy = 1.0;
            double dx = fx - (double)x0; if (dx < 0.0) dx = 0.0; if (dx > 1.0) dx = 1.0;
            float w00 = (float)((1.0 - dy) * (1.0 - dx));
            float w01 = (float)((1.0 - dy) * dx);
            float w10 = (float)(dy * (1.0 - dx));
            float w11 = (float)(dy * dx);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y0 * G + (uint32_t)x0) * pe_rs, D, r00);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y0 * G + (uint32_t)x1) * pe_rs, D, r01);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y1 * G + (uint32_t)x0) * pe_rs, D, r10);
            vis_unpack_vec_f32(d_pe->dtype, pe_base + (size_t)((uint32_t)y1 * G + (uint32_t)x1) * pe_rs, D, r11);
            float *ps = pos_sp + (size_t)s * D;
            for (uint32_t d = 0; d < D; d++) {
                ps[d] = w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
            }
        }
        free(r00); free(r01); free(r10); free(r11);
    }

    /* Precompute shared 2D ViT NeoX split-half RoPE tables [N_sp, HD/2] once */
    {
        const uint32_t half = HD / 2u, quarter = HD / 4u;
        double theta = (hdr.rope_theta > 0.0f) ? (double)hdr.rope_theta : 10000.0;
        double inv_f[128];
        if (quarter == 0u || quarter > 128u) goto done;
        for (uint32_t m = 0; m < quarter; m++) {
            inv_f[m] = pow(theta, -2.0 * (double)m / (double)half);
        }
        for (uint32_t s = 0; s < N_sp; s++) {
            float *cr = rope_c + (size_t)s * half;
            float *sr = rope_s + (size_t)s * half;
            for (uint32_t j = 0; j < half; j++) {
                double p = (j < quarter) ? (double)ty_arr[s] : (double)tx_arr[s];
                double ang = p * inv_f[j % quarter];
                cr[j] = (float)cos(ang);
                sr[j] = (float)sin(ang);
            }
        }
    }

    const q4_vis_tensor_desc_t *mnw  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_NORM_W, Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *mnb  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_NORM_B, Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *m1w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC1_W,  Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *m1b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC1_B,  Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *m2w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC2_W,  Q4_VIS_LAYER_GLOBAL);
    const q4_vis_tensor_desc_t *m2b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_MERGER_FC2_B,  Q4_VIS_LAYER_GLOBAL);
    uint32_t rs_m1 = 0u, rs_m2 = 0u;
    if (!check_mat2d(m1w, MH, MI, &rs_m1) || !check_mat2d(m2w, DO, MH, &rs_m2)) goto done;
    const bool post_norm = (mnw != NULL && mnw->ndims == 1u && mnw->dims[0] == MI);
    const uint32_t mn_dim = post_norm ? MI : D;

    /* Chunked forward pass across temporal pairs (0-ULP invariant vs single chunk!) */
    for (uint32_t ti0 = 0; ti0 < nt; ti0 += nt_chunk) {
        const uint32_t tc = (ti0 + nt_chunk <= nt) ? nt_chunk : (nt - ti0);
        const uint32_t nc = tc * N_sp;
        const uint32_t mc = tc * M_sp;
        const float *p_chunk = vp->patches + (size_t)ti0 * (size_t)N_sp * (size_t)K_vid;

        if (!load_vec1d(base, d_pb, D, vec_max)) goto done;
        vis_linear(&ocl, &pool, n_threads, d_pw->dtype, p_chunk, base + d_pw->file_offset,
                   (size_t)d_pw->byte_size, rs_pw, vec_max, x, nc, D, K_vid, false, false);

        for (uint32_t ti = 0; ti < tc; ti++) {
            float *x_ti = x + (size_t)ti * N_sp * D;
            for (uint32_t s = 0; s < N_sp; s++) {
                float *xt = x_ti + (size_t)s * D;
                const float *ps = pos_sp + (size_t)s * D;
                for (uint32_t d = 0; d < D; d++) xt[d] += ps[d];
            }
        }

        for (uint32_t L = 0; L < hdr.depth; L++) {
#if defined(__ANDROID__)
            int64_t t_blk0 = vis_now_ns();
#endif
            uint16_t lid = (uint16_t)L;
            const q4_vis_tensor_desc_t *n1w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM1_W,     lid);
            const q4_vis_tensor_desc_t *n1b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM1_B,     lid);
            const q4_vis_tensor_desc_t *qkvw = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_QKV_W,  lid);
            const q4_vis_tensor_desc_t *qkvb = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_QKV_B,  lid);
            const q4_vis_tensor_desc_t *prjw = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_PROJ_W, lid);
            const q4_vis_tensor_desc_t *prjb = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_ATTN_PROJ_B, lid);
            const q4_vis_tensor_desc_t *n2w  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM2_W,     lid);
            const q4_vis_tensor_desc_t *n2b  = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_NORM2_B,     lid);
            const q4_vis_tensor_desc_t *fc1w = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC1_W,   lid);
            const q4_vis_tensor_desc_t *fc1b = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC1_B,   lid);
            const q4_vis_tensor_desc_t *fc2w = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC2_W,   lid);
            const q4_vis_tensor_desc_t *fc2b = q4v_find_tensor(dir, hdr.tensor_count, Q4_VTID_BLK_MLP_FC2_B,   lid);
            uint32_t rs_qkv = 0, rs_prj = 0, rs_fc1 = 0, rs_fc2 = 0;
            if (!load_vec1d(base, n1w, D, nw_buf) || !load_vec1d(base, n1b, D, nb_buf) ||
                !check_mat2d(qkvw, 3u * D, D, &rs_qkv) || !load_vec1d(base, qkvb, 3u * D, vec_max) ||
                !check_mat2d(prjw, D, D, &rs_prj) ||
                !check_mat2d(fc1w, FFN, D, &rs_fc1) || !check_mat2d(fc2w, D, FFN, &rs_fc2)) {
                goto done;
            }

            vis_layernorm_mt(&pool, n_threads, x, nw_buf, nb_buf, hbuf, nc, D, hdr.norm_eps);
            vis_linear(&ocl, &pool, n_threads, qkvw->dtype, hbuf, base + qkvw->file_offset,
                       (size_t)qkvw->byte_size, rs_qkv, vec_max, qkv, nc, 3u * D, D, false, false);

            /* Apply shared 2D NeoX RoPE per temporal pair */
            vis_apply_rope_mt(&pool, n_threads, qkv, rope_c, rope_s, nc, N_sp, D, H, HD);

            /* Per-pair block-diagonal FlashAttention (cu_seqlens = N_sp per temporal pair!) */
            for (uint32_t ti = 0; ti < tc; ti++) {
                float *qkv_ti  = qkv  + (size_t)ti * N_sp * 3u * D;
                float *hbuf_ti = hbuf + (size_t)ti * N_sp * D;
                attn_task_t at = { qkv_ti, hbuf_ti, N_sp, D, H, HD, 1.0f / sqrtf((float)HD), 0 };
                atomic_init(&at.next_h, 0u);
                uint32_t anw = (n_threads > 1u && H >= 2u && N_sp >= 16u)
                             ? ((n_threads < H) ? n_threads : H) : 1u;
                if (anw > 8u) anw = 8u;
                vis_pool_run(&pool, anw, attn_run_worker, &at);
            }

            if (!load_vec1d(base, prjb, D, vec_max)) goto done;
            vis_linear(&ocl, &pool, n_threads, prjw->dtype, hbuf, base + prjw->file_offset,
                       (size_t)prjw->byte_size, rs_prj, vec_max, x, nc, D, D, true, false);

            if (!load_vec1d(base, n2w, D, nw_buf) || !load_vec1d(base, n2b, D, nb_buf) ||
                !load_vec1d(base, fc1b, FFN, vec_max)) goto done;
            vis_layernorm_mt(&pool, n_threads, x, nw_buf, nb_buf, hbuf, nc, D, hdr.norm_eps);
            vis_linear(&ocl, &pool, n_threads, fc1w->dtype, hbuf, base + fc1w->file_offset,
                       (size_t)fc1w->byte_size, rs_fc1, vec_max, ffn_buf, nc, FFN, D, false, true);

            if (!load_vec1d(base, fc2b, D, vec_max)) goto done;
            vis_linear(&ocl, &pool, n_threads, fc2w->dtype, ffn_buf, base + fc2w->file_offset,
                       (size_t)fc2w->byte_size, rs_fc2, vec_max, x, nc, D, FFN, true, false);

#if defined(__ANDROID__)
            vis_adpf_report(&pool, vis_now_ns() - t_blk0);
#endif
        }

        if (!load_vec1d(base, mnw, mn_dim, nw_buf) || !load_vec1d(base, mnb, mn_dim, nb_buf) ||
            !load_vec1d(base, m1b, MH, vec_max)) goto done;
        vis_layernorm_mt(&pool, n_threads, x, nw_buf, nb_buf, hbuf, post_norm ? mc : nc, mn_dim, hdr.norm_eps);
        vis_linear(&ocl, &pool, n_threads, m1w->dtype, hbuf, base + m1w->file_offset,
                   (size_t)m1w->byte_size, rs_m1, vec_max, m1, mc, MH, MI, false,
                   o.merger_gelu_tanh);
        if (!o.merger_gelu_tanh) {
            vis_gelu_erf_mt(&pool, n_threads, m1, (size_t)mc * (size_t)MH);
        }
        if (!load_vec1d(base, m2b, DO, vec_max)) goto done;
        vis_linear(&ocl, &pool, n_threads, m2w->dtype, m1, base + m2w->file_offset,
                   (size_t)m2w->byte_size, rs_m2, vec_max,
                   y_out + (size_t)ti0 * M_sp * DO, mc, DO, MH, false, false);
    }

    out->data      = y_out; y_out = NULL;
    out->n_tokens  = M;
    out->grid_t    = nt;
    out->grid_y    = ny;
    out->grid_x    = nx;
    out->out_dim   = DO;
    out->src_w     = vp->src_w;
    out->src_h     = vp->src_h;
    out->resized_w = vp->resized_w;
    out->resized_h = vp->resized_h;
    out->encode_ms = vis_now_ms() - t0;
#if Q4_VIS_HAVE_NEON && defined(__ARM_FEATURE_MATMUL_INT8)
    const char *cpu_tag = "neon-i8mm";
#elif Q4_VIS_HAVE_NEON
    const char *cpu_tag = "neon-cpu";
#else
    const char *cpu_tag = "cpu";
#endif
    snprintf(out->backend_used, sizeof(out->backend_used), "%s",
             ocl.ok ? "opencl" : cpu_tag);
    rc = 0;

done:
    vis_pool_destroy(&pool);
    vis_ocl_close(&ocl);
    free(x); free(hbuf); free(qkv); free(ffn_buf);
    free(vec_max); free(nw_buf); free(nb_buf); free(m1); free(y_out);
    free(pos_sp); free(tx_arr); free(ty_arr); free(rope_c); free(rope_s);
#if defined(MADV_DONTNEED)
    (void)madvise(base, fsz, MADV_DONTNEED);
#endif
    munmap(base, fsz);
    vis_fadvise_dontneed(fd);
    close(fd);
    return rc;
}

int q4_vis_encode_video_frames(const char *q4v_path,
                               const q4_vis_image_t *frames, uint32_t n_frames,
                               const q4_vis_encode_opts_t *opts,
                               q4_vis_emb_t *out) {
    if (!q4v_path || !frames || n_frames == 0u || !out) return -1;
    memset(out, 0, sizeof(*out));
    double t0 = vis_now_ms();

    q4_vis_encode_opts_t o;
    if (opts) o = *opts;
    else q4_vis_encode_opts_default(&o);

    q4_vis_patches_t vp;
    if (q4_vis_prepare_video_patches(q4v_path, frames, n_frames, &o, &vp) != 0) {
        return -1;
    }

    /* Header + optional tensor CRCs were already verified in q4_vis_prepare_video_patches() */
    q4_vis_encode_opts_t o_enc = o;
    o_enc.verify_crc = false;
    o_enc.verify_tensor_crc = false;
    o_enc.verbose = false;

    int rc = q4_vis_encode_video_patches(q4v_path, &vp, &o_enc, out);
    if (rc == 0) {
        out->encode_ms = vis_now_ms() - t0;
        if (o.verbose) {
            fprintf(stderr, "[q4-npu] video: %u frames (%ux%u -> %ux%u, grid %ux%ux%u, %u toks) backend=%s %.1f ms\n",
                    n_frames, vp.src_w, vp.src_h, vp.resized_w, vp.resized_h,
                    out->grid_t, out->grid_y, out->grid_x, out->n_tokens,
                    out->backend_used, out->encode_ms);
        }
    }
    q4_vis_patches_free(&vp);
    return rc;
}

/* ---- Natural-numeric string comparator for --video-dir sorting ---- */
static int cmp_natural_str(const void *va, const void *vb) {
    const char *a = *(const char *const *)va;
    const char *b = *(const char *const *)vb;
    while (*a && *b) {
        if (isdigit((unsigned char)*a) && isdigit((unsigned char)*b)) {
            while (*a == '0' && isdigit((unsigned char)a[1])) a++;
            while (*b == '0' && isdigit((unsigned char)b[1])) b++;
            const char *ea = a, *eb = b;
            while (isdigit((unsigned char)*ea)) ea++;
            while (isdigit((unsigned char)*eb)) eb++;
            size_t la = (size_t)(ea - a), lb = (size_t)(eb - b);
            if (la != lb) return (la < lb) ? -1 : 1;
            int c = memcmp(a, b, la);
            if (c != 0) return c;
            a = ea; b = eb;
        } else {
            unsigned char ca = (unsigned char)*a++;
            unsigned char cb = (unsigned char)*b++;
            if (ca != cb) return (ca < cb) ? -1 : 1;
        }
    }
    if (*a == *b) return 0;
    return (*a == '\0') ? -1 : 1;
}

static bool has_image_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot || dot == name) return false;
    return (strcasecmp(dot, ".png")  == 0 || strcasecmp(dot, ".jpg") == 0 ||
            strcasecmp(dot, ".jpeg") == 0 || strcasecmp(dot, ".bmp") == 0 ||
            strcasecmp(dot, ".ppm")  == 0 || strcasecmp(dot, ".pgm") == 0);
}

int q4_vis_load_video_frame_list(const char *const *paths, uint32_t n_paths,
                                 double fps, uint32_t max_frames,
                                 q4_vis_video_frames_t *out) {
    if (!paths || n_paths == 0u || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (fps <= 0.0) fps = Q4_VIS_DEFAULT_VIDEO_FPS;
    if (max_frames == 0u) max_frames = Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES;
    if (max_frames > Q4_VIS_HARD_MAX_FRAMES) max_frames = Q4_VIS_HARD_MAX_FRAMES;

    const uint32_t idx_cap = (n_paths > max_frames) ? max_frames : n_paths;
    uint32_t use_n = n_paths;
    uint32_t *indices = (uint32_t *)malloc((size_t)idx_cap * sizeof(uint32_t));
    if (!indices) return -1;

    if (n_paths > max_frames) {
        if (q4_vis_sample_frame_indices(n_paths, fps, 0.0, max_frames, 1u, max_frames,
                                        indices, &use_n) != 0 ||
            use_n == 0u || use_n > idx_cap) {
            free(indices);
            return -1;
        }
    } else {
        for (uint32_t i = 0; i < n_paths; i++) indices[i] = i;
    }

    q4_vis_image_t *frames = (q4_vis_image_t *)calloc(use_n, sizeof(q4_vis_image_t));
    if (!frames) { free(indices); return -1; }

    for (uint32_t k = 0; k < use_n; k++) {
        if (indices[k] >= n_paths || q4_vis_decode_file(paths[indices[k]], &frames[k]) != 0) {
            for (uint32_t j = 0; j < k; j++) q4_vis_image_free(&frames[j]);
            free(frames);
            free(indices);
            return -1;
        }
    }

    out->frames   = frames;
    out->n_frames = use_n;
    out->indices  = indices;
    out->meta_fps = fps;
    out->src_w    = frames[0].w;
    out->src_h    = frames[0].h;
    return 0;
}

int q4_vis_load_video_dir(const char *dir_path, double fps, uint32_t max_frames,
                          q4_vis_video_frames_t *out) {
    if (!dir_path || !out) return -1;
    DIR *d = opendir(dir_path);
    if (!d) return -1;

    char **names = NULL;
    size_t n_names = 0, cap = 0;
    struct dirent *de = NULL;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        if (!has_image_ext(de->d_name)) continue;
        if (n_names == cap) {
            size_t nc = cap ? cap * 2 : 32;
            char **nn = (char **)realloc(names, nc * sizeof(char *));
            if (!nn) {
                for (size_t i = 0; i < n_names; i++) free(names[i]);
                free(names); closedir(d); return -1;
            }
            names = nn; cap = nc;
        }
        names[n_names] = strdup(de->d_name);
        if (!names[n_names]) {
            for (size_t i = 0; i < n_names; i++) free(names[i]);
            free(names); closedir(d); return -1;
        }
        n_names++;
    }
    closedir(d);
    if (n_names == 0) { free(names); return -1; }

    qsort(names, n_names, sizeof(char *), cmp_natural_str);

    size_t dlen = strlen(dir_path);
    char **full_paths = (char **)calloc(n_names, sizeof(char *));
    if (!full_paths) {
        for (size_t i = 0; i < n_names; i++) free(names[i]);
        free(names); return -1;
    }
    bool ok = true;
    for (size_t i = 0; i < n_names; i++) {
        size_t nl = strlen(names[i]);
        full_paths[i] = (char *)malloc(dlen + nl + 2);
        if (!full_paths[i]) { ok = false; break; }
        snprintf(full_paths[i], dlen + nl + 2, "%s/%s", dir_path, names[i]);
    }
    for (size_t i = 0; i < n_names; i++) free(names[i]);
    free(names);

    int rc = -1;
    if (ok) {
        rc = q4_vis_load_video_frame_list((const char *const *)full_paths,
                                          (uint32_t)n_names, fps, max_frames, out);
    }
    for (size_t i = 0; i < n_names; i++) free(full_paths[i]);
    free(full_paths);
    return rc;
}

/* ---- Runtime dlopen("libmediandk.so") Android Video Decoder (0 extra DT_NEEDED!) ---- */
typedef struct AMediaExtractor AMediaExtractor;
typedef struct AMediaFormat    AMediaFormat;
typedef struct AMediaCodec     AMediaCodec;
typedef struct AMediaCodecBufferInfo_s {
    int32_t  offset;
    int32_t  size;
    int64_t  presentationTimeUs;
    uint32_t flags;
} AMediaCodecBufferInfo_t;

typedef struct vis_mndk_api {
    void *lib;
    AMediaExtractor *(*ex_new)(void);
    int32_t          (*ex_del)(AMediaExtractor *);
    int32_t          (*ex_set_fd)(AMediaExtractor *, int, int64_t, int64_t);
    size_t           (*ex_track_count)(AMediaExtractor *);
    AMediaFormat    *(*ex_track_fmt)(AMediaExtractor *, size_t);
    int32_t          (*ex_sel_track)(AMediaExtractor *, size_t);
    ssize_t          (*ex_read)(AMediaExtractor *, uint8_t *, size_t);
    int64_t          (*ex_time)(AMediaExtractor *);
    bool             (*ex_adv)(AMediaExtractor *);
    int32_t          (*fmt_del)(AMediaFormat *);
    bool             (*fmt_get_str)(AMediaFormat *, const char *, const char **);
    bool             (*fmt_get_i32)(AMediaFormat *, const char *, int32_t *);
    bool             (*fmt_get_i64)(AMediaFormat *, const char *, int64_t *);
    bool             (*fmt_get_f32)(AMediaFormat *, const char *, float *);
    AMediaCodec     *(*mc_create)(const char *);
    int32_t          (*mc_del)(AMediaCodec *);
    int32_t          (*mc_cfg)(AMediaCodec *, const AMediaFormat *, void *, void *, uint32_t);
    int32_t          (*mc_start)(AMediaCodec *);
    int32_t          (*mc_stop)(AMediaCodec *);
    ssize_t          (*mc_deq_in)(AMediaCodec *, int64_t);
    uint8_t         *(*mc_get_in)(AMediaCodec *, size_t, size_t *);
    int32_t          (*mc_q_in)(AMediaCodec *, size_t, int64_t, size_t, uint64_t, uint32_t);
    ssize_t          (*mc_deq_out)(AMediaCodec *, AMediaCodecBufferInfo_t *, int64_t);
    uint8_t         *(*mc_get_out)(AMediaCodec *, size_t, size_t *);
    AMediaFormat    *(*mc_out_fmt)(AMediaCodec *);
    int32_t          (*mc_rel_out)(AMediaCodec *, size_t, bool);
} vis_mndk_api_t;

static bool vis_mndk_load(vis_mndk_api_t *a) {
    memset(a, 0, sizeof(*a));
    a->lib = dlopen("libmediandk.so", RTLD_NOW | RTLD_LOCAL);
    if (!a->lib) return false;
#define MNDK_SYM(field, name) do { \
    *(void **)(&a->field) = dlsym(a->lib, name); \
    if (!a->field) { dlclose(a->lib); a->lib = NULL; return false; } \
} while (0)
    MNDK_SYM(ex_new,         "AMediaExtractor_new");
    MNDK_SYM(ex_del,         "AMediaExtractor_delete");
    MNDK_SYM(ex_set_fd,      "AMediaExtractor_setDataSourceFd");
    MNDK_SYM(ex_track_count, "AMediaExtractor_getTrackCount");
    MNDK_SYM(ex_track_fmt,   "AMediaExtractor_getTrackFormat");
    MNDK_SYM(ex_sel_track,   "AMediaExtractor_selectTrack");
    MNDK_SYM(ex_read,        "AMediaExtractor_readSampleData");
    MNDK_SYM(ex_time,        "AMediaExtractor_getSampleTime");
    MNDK_SYM(ex_adv,         "AMediaExtractor_advance");
    MNDK_SYM(fmt_del,        "AMediaFormat_delete");
    MNDK_SYM(fmt_get_str,    "AMediaFormat_getString");
    MNDK_SYM(fmt_get_i32,    "AMediaFormat_getInt32");
    MNDK_SYM(fmt_get_i64,    "AMediaFormat_getInt64");
    MNDK_SYM(fmt_get_f32,    "AMediaFormat_getFloat");
    MNDK_SYM(mc_create,      "AMediaCodec_createDecoderByType");
    MNDK_SYM(mc_del,         "AMediaCodec_delete");
    MNDK_SYM(mc_cfg,         "AMediaCodec_configure");
    MNDK_SYM(mc_start,       "AMediaCodec_start");
    MNDK_SYM(mc_stop,        "AMediaCodec_stop");
    MNDK_SYM(mc_deq_in,      "AMediaCodec_dequeueInputBuffer");
    MNDK_SYM(mc_get_in,      "AMediaCodec_getInputBuffer");
    MNDK_SYM(mc_q_in,        "AMediaCodec_queueInputBuffer");
    MNDK_SYM(mc_deq_out,     "AMediaCodec_dequeueOutputBuffer");
    MNDK_SYM(mc_get_out,     "AMediaCodec_getOutputBuffer");
    MNDK_SYM(mc_out_fmt,     "AMediaCodec_getOutputFormat");
    MNDK_SYM(mc_rel_out,     "AMediaCodec_releaseOutputBuffer");
#undef MNDK_SYM
    return true;
}

static inline uint8_t clamp_u8_i32(int32_t v) {
    return (v < 0) ? 0u : ((v > 255) ? 255u : (uint8_t)v);
}

/* Convert NV12 (semi-planar) or I420 (planar) YUV420 frame to RGB24 with crop/stride support */
static void vis_yuv420_to_rgb24(const uint8_t *buf, size_t buf_sz,
                                int32_t stride, int32_t slice_h,
                                int32_t crop_l, int32_t crop_t,
                                uint32_t w, uint32_t h,
                                bool is_planar, uint8_t *dst_rgb) {
    if (stride < (int32_t)w) stride = (int32_t)w;
    if (slice_h < (int32_t)h) slice_h = (int32_t)h;
    if (crop_l < 0) crop_l = 0;
    if (crop_t < 0) crop_t = 0;
    const size_t y_plane_sz = (size_t)stride * (size_t)slice_h;
    const size_t uv_plane_sz = (size_t)(stride / 2) * (size_t)(slice_h / 2);

    for (uint32_t y = 0; y < h; y++) {
        uint32_t sy = (uint32_t)crop_t + y;
        uint8_t *row_out = dst_rgb + (size_t)y * w * 3u;
        for (uint32_t x = 0; x < w; x++) {
            uint32_t sx = (uint32_t)crop_l + x;
            size_t y_off = (size_t)sy * (size_t)stride + (size_t)sx;
            int32_t Y = (y_off < buf_sz) ? (int32_t)buf[y_off] : 0;
            int32_t U = 128, V = 128;
            if (is_planar) {
                size_t u_off = y_plane_sz + (size_t)(sy / 2u) * (size_t)(stride / 2) + (size_t)(sx / 2u);
                size_t v_off = y_plane_sz + uv_plane_sz + (size_t)(sy / 2u) * (size_t)(stride / 2) + (size_t)(sx / 2u);
                if (u_off < buf_sz) U = (int32_t)buf[u_off];
                if (v_off < buf_sz) V = (int32_t)buf[v_off];
            } else {
                size_t uv_off = y_plane_sz + (size_t)(sy / 2u) * (size_t)stride + (size_t)(sx & ~1u);
                if (uv_off + 1u < buf_sz) {
                    U = (int32_t)buf[uv_off];
                    V = (int32_t)buf[uv_off + 1u];
                }
            }
            int32_t C = Y - 16;
            int32_t D = U - 128;
            int32_t E = V - 128;
            row_out[x * 3u + 0u] = clamp_u8_i32((298 * C + 409 * E + 128) >> 8);
            row_out[x * 3u + 1u] = clamp_u8_i32((298 * C - 100 * D - 208 * E + 128) >> 8);
            row_out[x * 3u + 2u] = clamp_u8_i32((298 * C + 516 * D + 128) >> 8);
        }
    }
}

static int vis_decode_video_mediandk_fd(int fd, int64_t file_len, double target_fps,
                                        uint32_t max_frames, uint64_t max_pixels,
                                        q4_vis_video_frames_t *out) {
    if (max_frames == 0u) max_frames = Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES;
    if (max_frames > Q4_VIS_HARD_MAX_FRAMES) max_frames = Q4_VIS_HARD_MAX_FRAMES;
    vis_mndk_api_t m;
    if (!vis_mndk_load(&m)) return -2; /* libmediandk.so unavailable -> allow fallback */

    int rc = -1;
    AMediaExtractor *ex = m.ex_new();
    AMediaFormat *vfmt = NULL;
    AMediaCodec *mc = NULL;
    uint32_t *indices = NULL;
    q4_vis_image_t *frames = NULL;
    uint8_t *tmp_rgb = NULL;
    uint32_t collected = 0u;

    if (!ex || m.ex_set_fd(ex, fd, 0, file_len) != 0) goto cleanup;

    size_t n_tracks = m.ex_track_count(ex);
    size_t v_track = SIZE_MAX;
    const char *mime = NULL;
    for (size_t t = 0; t < n_tracks; t++) {
        AMediaFormat *f = m.ex_track_fmt(ex, t);
        if (!f) continue;
        const char *mm = NULL;
        if (m.fmt_get_str(f, "mime", &mm) && mm && strncmp(mm, "video/", 6) == 0) {
            vfmt = f;
            v_track = t;
            mime = mm;
            break;
        }
        m.fmt_del(f);
    }
    if (v_track == SIZE_MAX || !vfmt || !mime) goto cleanup;

    int32_t w32 = 0, h32 = 0, fps_i32 = 0;
    int64_t dur_us = 0;
    float fps_f32 = 0.0f;
    if (!m.fmt_get_i32(vfmt, "width", &w32) || !m.fmt_get_i32(vfmt, "height", &h32) ||
        w32 <= 0 || h32 <= 0 || !vis_dims_valid((uint32_t)w32, (uint32_t)h32)) {
        goto cleanup;
    }
    (void)m.fmt_get_i64(vfmt, "durationUs", &dur_us);
    double src_fps = 24.0;
    if (m.fmt_get_f32(vfmt, "frame-rate", &fps_f32) && fps_f32 > 0.1f) src_fps = (double)fps_f32;
    else if (m.fmt_get_i32(vfmt, "frame-rate", &fps_i32) && fps_i32 > 0) src_fps = (double)fps_i32;

    uint32_t total_est = (dur_us > 0)
                       ? (uint32_t)llrint(((double)dur_us * 1e-6) * src_fps)
                       : max_frames;
    if (total_est == 0u) total_est = 1u;

    indices = (uint32_t *)malloc((size_t)max_frames * sizeof(uint32_t));
    if (!indices) goto cleanup;
    uint32_t n_samp = 0u;
    if (q4_vis_sample_frame_indices(total_est, src_fps, target_fps, 0u,
                                    (total_est < 4u) ? total_est : 4u, max_frames,
                                    indices, &n_samp) != 0 ||
        n_samp == 0u || n_samp > max_frames) {
        goto cleanup;
    }

    /* Enforce pixel budget BEFORE allocating output frames (< 8 MiB RGB RAM!) */
    uint32_t rw = 0u, rh = 0u;
    if (q4_vis_smart_resize_video(n_samp, (uint32_t)w32, (uint32_t)h32, 32u, 2u,
                                  Q4_VIS_VID_MIN_PIXELS,
                                  max_pixels ? max_pixels : Q4_VIS_MOBILE_VID_MAX_PIXELS,
                                  &rw, &rh) != 0) {
        goto cleanup;
    }

    frames = (q4_vis_image_t *)calloc(n_samp, sizeof(q4_vis_image_t));
    tmp_rgb = (uint8_t *)malloc((size_t)w32 * (size_t)h32 * 3u);
    if (!frames || !tmp_rgb) goto cleanup;

    if (m.ex_sel_track(ex, v_track) != 0) goto cleanup;
    mc = m.mc_create(mime);
    if (!mc) goto cleanup;
    if (m.mc_cfg(mc, vfmt, NULL, NULL, 0u) != 0 || m.mc_start(mc) != 0) goto cleanup;

    int32_t out_stride = w32, out_slice = h32, out_cf = 21;
    int32_t crop_l = 0, crop_t = 0, crop_w = w32, crop_h = h32;
    bool in_eos = false, out_eos = false;
    uint32_t next_k = 0u;
    const double t_deadline = vis_now_ms() + 15000.0;
    uint32_t idle_polls = 0u;

    while (!out_eos && next_k < n_samp) {
        /* #123: Enforce 15s wall-clock deadline + consecutive TRY_AGAIN cap so corrupt streams never spin forever. */
        if (vis_now_ms() >= t_deadline || idle_polls >= 500u) break;
        bool made_progress = false;
        if (!in_eos) {
            ssize_t in_idx = m.mc_deq_in(mc, 10000);
            if (in_idx >= 0) {
                made_progress = true;
                size_t in_sz = 0;
                uint8_t *in_buf = m.mc_get_in(mc, (size_t)in_idx, &in_sz);
                ssize_t samp = in_buf ? m.ex_read(ex, in_buf, in_sz) : -1;
                if (samp < 0) {
                    (void)m.mc_q_in(mc, (size_t)in_idx, 0, 0, 0, 4u /* EOS */);
                    in_eos = true;
                } else {
                    int64_t pts = m.ex_time(ex);
                    if (pts < 0) pts = 0;
                    (void)m.mc_q_in(mc, (size_t)in_idx, 0, (size_t)samp, (uint64_t)pts, 0u);
                    (void)m.ex_adv(ex);
                }
            }
        }

        AMediaCodecBufferInfo_t info;
        memset(&info, 0, sizeof(info));
        ssize_t out_idx = m.mc_deq_out(mc, &info, 10000);
        if (out_idx == -2 /* OUTPUT_FORMAT_CHANGED */) {
            made_progress = true;
            AMediaFormat *of = m.mc_out_fmt(mc);
            if (of) {
                int32_t cr = 0, cb = 0;
                (void)m.fmt_get_i32(of, "stride", &out_stride);
                (void)m.fmt_get_i32(of, "slice-height", &out_slice);
                (void)m.fmt_get_i32(of, "color-format", &out_cf);
                if (m.fmt_get_i32(of, "crop-left", &crop_l) &&
                    m.fmt_get_i32(of, "crop-right", &cr)) {
                    if (crop_l < 0) crop_l = 0;
                    if (cr >= crop_l) crop_w = cr - crop_l + 1;
                }
                if (m.fmt_get_i32(of, "crop-top", &crop_t) &&
                    m.fmt_get_i32(of, "crop-bottom", &cb)) {
                    if (crop_t < 0) crop_t = 0;
                    if (cb >= crop_t) crop_h = cb - crop_t + 1;
                }
                if (crop_l < 0) crop_l = 0;
                if (crop_t < 0) crop_t = 0;
                if (crop_w <= 0 || crop_w > w32) crop_w = w32;
                if (crop_h <= 0 || crop_h > h32) crop_h = h32;
                m.fmt_del(of);
            }
        } else if (out_idx >= 0) {
            made_progress = true;
            size_t ob_sz = 0;
            uint8_t *ob = m.mc_get_out(mc, (size_t)out_idx, &ob_sz);
            int64_t target_us = (int64_t)llrint(((double)indices[next_k] / src_fps) * 1.0e6);
            /* #123: Require info.offset >= 0 && (size_t)info.offset < ob_sz (never fall back to full ob_sz!) */
            if (ob && info.size > 0 && info.offset >= 0 && (size_t)info.offset < ob_sz &&
                info.presentationTimeUs + 5000 >= target_us) {
                bool planar = (out_cf == 19);
                const uint8_t *base_yuv = ob + (size_t)info.offset;
                size_t avail = ob_sz - (size_t)info.offset;
                vis_yuv420_to_rgb24(base_yuv, avail, out_stride, out_slice,
                                    crop_l, crop_t, (uint32_t)crop_w, (uint32_t)crop_h,
                                    planar, tmp_rgb);
                uint8_t *dst = (uint8_t *)malloc((size_t)rw * rh * 3u);
                if (dst && q4_vis_resize_bicubic_rgb(tmp_rgb, (uint32_t)crop_w, (uint32_t)crop_h,
                                                     dst, rw, rh) == 0) {
                    frames[collected].rgb = dst;
                    frames[collected].w   = rw;
                    frames[collected].h   = rh;
                    indices[collected]    = (uint32_t)llrint(((double)info.presentationTimeUs * 1e-6) * src_fps);
                    collected++;
                    next_k++;
                } else {
                    free(dst);
                }
            }
            (void)m.mc_rel_out(mc, (size_t)out_idx, false);
            if (info.flags & 4u) out_eos = true;
        }
        if (made_progress) idle_polls = 0u;
        else idle_polls++;
    }

    (void)m.mc_stop(mc);
    if (collected > 0u) {
        out->frames   = frames;   frames  = NULL;
        out->n_frames = collected;
        out->indices  = indices;  indices = NULL;
        out->meta_fps = src_fps;
        out->src_w    = (uint32_t)w32;
        out->src_h    = (uint32_t)h32;
        rc = 0;
    }

cleanup:
    free(tmp_rgb);
    if (frames) {
        for (uint32_t i = 0; i < collected; i++) q4_vis_image_free(&frames[i]);
        free(frames);
    }
    free(indices);
    if (mc)   m.mc_del(mc);
    if (vfmt) m.fmt_del(vfmt);
    if (ex)   m.ex_del(ex);
    if (m.lib) dlclose(m.lib);
    return rc;
}

/* ---- Desktop / Fallback fork+execvp("ffprobe"/"ffmpeg") Pipe (ZERO shell, 15s timeout) ---- */
static int vis_exec_read_pipe_timeout(char *const argv[], uint8_t **out_buf, size_t *out_len,
                                      size_t max_bytes, int timeout_ms) {
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return -1; }
    if (pid == 0) {
        close(pfd[0]);
        (void)dup2(pfd[1], STDOUT_FILENO);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { (void)dup2(dn, STDERR_FILENO); close(dn); }
        close(pfd[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);

    size_t cap = 4096, len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) { close(pfd[0]); kill(pid, SIGKILL); (void)waitpid(pid, NULL, 0); return -1; }

    double t_end = vis_now_ms() + (double)timeout_ms;
    bool timed_out = false, too_big = false;
    for (;;) {
        double rem = t_end - vis_now_ms();
        if (rem <= 0.0) { timed_out = true; break; }
        struct pollfd pf;
        pf.fd = pfd[0];
        pf.events = POLLIN;
        pf.revents = 0;
        int pr = poll(&pf, 1, (int)rem);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) { timed_out = true; break; }
        if (len + 4096 > cap) {
            size_t nc = cap * 2;
            if (nc > max_bytes + 4096) nc = max_bytes + 4096;
            uint8_t *nb = (uint8_t *)realloc(buf, nc);
            if (!nb) { too_big = true; break; }
            buf = nb; cap = nc;
        }
        ssize_t n = read(pfd[0], buf + len, cap - len);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        len += (size_t)n;
        if (len > max_bytes) { too_big = true; break; }
    }
    close(pfd[0]);

    int status = 0;
    if (timed_out || too_big) {
        kill(pid, SIGKILL);
        (void)waitpid(pid, &status, 0);
        free(buf);
        return -1;
    }
    (void)waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        free(buf);
        return (WIFEXITED(status) && WEXITSTATUS(status) == 127) ? -2 : -1;
    }
    *out_buf = buf;
    *out_len = len;
    return 0;
}

static int vis_decode_video_ffmpeg_path(const char *video_path, double target_fps,
                                        uint32_t max_frames, uint64_t max_pixels,
                                        q4_vis_video_frames_t *out) {
    if (!video_path || !video_path[0]) return -1;
    /* #123: Defeat CLI option injection (-prefixed filenames) and ffmpeg protocol injection
     * (concat:, http://, subfile:) by prefixing local paths with file: + -protocol_whitelist file. */
    size_t vplen = strlen(video_path);
    char *safe_uri = (char *)malloc(vplen + 10u);
    if (!safe_uri) return -1;
    if (video_path[0] == '/') {
        snprintf(safe_uri, vplen + 10u, "file:%s", video_path);
    } else {
        snprintf(safe_uri, vplen + 10u, "file:./%s", video_path);
    }
    char *probe_argv[] = {
        (char *)"ffprobe", (char *)"-v", (char *)"error",
        (char *)"-protocol_whitelist", (char *)"file",
        (char *)"-select_streams", (char *)"v:0",
        (char *)"-show_entries", (char *)"stream=width,height,r_frame_rate,nb_frames,duration",
        (char *)"-of", (char *)"default=noprint_wrappers=1",
        (char *)"-i", safe_uri, NULL
    };
    uint8_t *pbuf = NULL;
    size_t plen = 0;
    int prc = vis_exec_read_pipe_timeout(probe_argv, &pbuf, &plen, 65536u, 5000);
    if (prc != 0) { free(safe_uri); return prc; } /* -2 if ffprobe not on PATH */

    uint32_t src_w = 0u, src_h = 0u, nb_frames = 0u;
    double src_fps = 24.0, dur_s = 0.0;
    char *txt = (char *)malloc(plen + 1);
    if (!txt) { free(pbuf); free(safe_uri); return -1; }
    memcpy(txt, pbuf, plen);
    txt[plen] = '\0';
    free(pbuf);

    for (char *line = txt; line && *line; ) {
        char *nl = strchr(line, '\n');
        if (nl) *nl = '\0';
        if (strncmp(line, "width=", 6) == 0) src_w = (uint32_t)strtoul(line + 6, NULL, 10);
        else if (strncmp(line, "height=", 7) == 0) src_h = (uint32_t)strtoul(line + 7, NULL, 10);
        else if (strncmp(line, "nb_frames=", 10) == 0) nb_frames = (uint32_t)strtoul(line + 10, NULL, 10);
        else if (strncmp(line, "duration=", 9) == 0) dur_s = strtod(line + 9, NULL);
        else if (strncmp(line, "r_frame_rate=", 13) == 0) {
            double num = 0.0, den = 1.0;
            if (sscanf(line + 13, "%lf/%lf", &num, &den) == 2 && den > 0.0 && num > 0.0) {
                src_fps = num / den;
            }
        }
        line = nl ? (nl + 1) : NULL;
    }
    free(txt);
    if (!vis_dims_valid(src_w, src_h)) { free(safe_uri); return -1; }

    uint32_t total_est = nb_frames ? nb_frames
                       : ((dur_s > 0.0) ? (uint32_t)llrint(dur_s * src_fps) : max_frames);
    if (total_est == 0u) total_est = 1u;
    uint32_t est_samp = (uint32_t)((double)total_est / src_fps * target_fps);
    if (est_samp < 1u) est_samp = 1u;
    if (est_samp > max_frames) est_samp = max_frames;

    uint32_t rw = 0u, rh = 0u;
    if (q4_vis_smart_resize_video(est_samp, src_w, src_h, 32u, 2u, Q4_VIS_VID_MIN_PIXELS,
                                  max_pixels ? max_pixels : Q4_VIS_MOBILE_VID_MAX_PIXELS,
                                  &rw, &rh) != 0) {
        free(safe_uri);
        return -1;
    }

    char vf_arg[128], maxf_arg[32];
    snprintf(vf_arg, sizeof(vf_arg), "fps=%.6g,scale=%u:%u:flags=bicubic", target_fps, rw, rh);
    snprintf(maxf_arg, sizeof(maxf_arg), "%u", max_frames);

    char *ff_argv[] = {
        (char *)"ffmpeg", (char *)"-nostdin", (char *)"-v", (char *)"error",
        (char *)"-protocol_whitelist", (char *)"file",
        (char *)"-i", safe_uri,
        (char *)"-vf", vf_arg,
        (char *)"-frames:v", maxf_arg,
        (char *)"-f", (char *)"rawvideo",
        (char *)"-pix_fmt", (char *)"rgb24",
        (char *)"pipe:1", NULL
    };

    const size_t frame_bytes = (size_t)rw * (size_t)rh * 3u;
    const size_t max_raw = frame_bytes * (size_t)max_frames;
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    int frc = vis_exec_read_pipe_timeout(ff_argv, &raw, &raw_len, max_raw, 15000);
    free(safe_uri);
    if (frc != 0) return frc;

    uint32_t got = (uint32_t)(raw_len / frame_bytes);
    if (got == 0u) { free(raw); return -1; }
    if (got > max_frames) got = max_frames;

    q4_vis_image_t *frames = (q4_vis_image_t *)calloc(got, sizeof(q4_vis_image_t));
    uint32_t *indices = (uint32_t *)malloc((size_t)got * sizeof(uint32_t));
    if (!frames || !indices) { free(raw); free(frames); free(indices); return -1; }

    for (uint32_t k = 0; k < got; k++) {
        frames[k].rgb = (uint8_t *)malloc(frame_bytes);
        if (!frames[k].rgb) {
            for (uint32_t j = 0; j < k; j++) q4_vis_image_free(&frames[j]);
            free(frames); free(indices); free(raw);
            return -1;
        }
        memcpy(frames[k].rgb, raw + (size_t)k * frame_bytes, frame_bytes);
        frames[k].w = rw;
        frames[k].h = rh;
        indices[k]  = k;
    }
    free(raw);

    out->frames   = frames;
    out->n_frames = got;
    out->indices  = indices;
    out->meta_fps = target_fps;
    out->src_w    = src_w;
    out->src_h    = src_h;
    return 0;
}

int q4_vis_decode_video_file(const char *video_path, double target_fps,
                             uint32_t max_frames, uint64_t max_pixels,
                             q4_vis_video_frames_t *out,
                             char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!video_path || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (target_fps <= 0.0) target_fps = Q4_VIS_DEFAULT_VIDEO_FPS;
    if (max_frames == 0u) max_frames = Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES;
    if (max_frames > Q4_VIS_HARD_MAX_FRAMES) max_frames = Q4_VIS_HARD_MAX_FRAMES;

    int fd = open(video_path, O_RDONLY);
    if (fd < 0) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "cannot open video file: %s", video_path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "empty or unreadable video file");
        return -1;
    }

    int mrc = vis_decode_video_mediandk_fd(fd, (int64_t)st.st_size, target_fps,
                                           max_frames, max_pixels, out);
    close(fd);
    if (mrc == 0) return 0;

    int frc = vis_decode_video_ffmpeg_path(video_path, target_fps, max_frames, max_pixels, out);
    if (frc == 0) return 0;

    if (err_buf && err_cap > 0) {
        if (mrc == -2 && frc == -2) {
            snprintf(err_buf, err_cap,
                     "--video requires Android libmediandk.so or 'ffmpeg' on PATH "
                     "(or pass pre-extracted frames via --video-frames / --video-dir)");
        } else {
            snprintf(err_buf, err_cap, "failed to decode video stream from %s", video_path);
        }
    }
    return -1;
}

int q4_vis_decode_video_mem(const uint8_t *data, size_t len, double target_fps,
                            uint32_t max_frames, uint64_t max_pixels,
                            q4_vis_video_frames_t *out,
                            char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!data || len == 0u || len > Q4_VIS_MAX_VIDEO_FILE_BYTES || !out) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "video payload empty or exceeds 32 MiB limit");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (target_fps <= 0.0) target_fps = Q4_VIS_DEFAULT_VIDEO_FPS;
    if (max_frames == 0u) max_frames = Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES;
    if (max_frames > Q4_VIS_HARD_MAX_FRAMES) max_frames = Q4_VIS_HARD_MAX_FRAMES;

    /* 1. Try Android libmediandk.so over an anonymous memfd (zero disk writes!) */
    int mfd = -1;
#if defined(SYS_memfd_create)
    mfd = (int)syscall(SYS_memfd_create, "q4vid", 1u /* MFD_CLOEXEC */);
#endif
    if (mfd >= 0) {
        size_t off = 0;
        bool wok = true;
        while (off < len) {
            ssize_t nw = write(mfd, data + off, len - off);
            if (nw <= 0) { wok = false; break; }
            off += (size_t)nw;
        }
        if (wok && lseek(mfd, 0, SEEK_SET) == 0) {
            int mrc = vis_decode_video_mediandk_fd(mfd, (int64_t)len, target_fps,
                                                   max_frames, max_pixels, out);
            if (mrc == 0) { close(mfd); return 0; }
        }
        close(mfd);
    }

    /* 2. Fallback: unlinked-after-use temp file + ffmpeg pipe (15s timeout, zero shell) */
    const char *tmp_dir = getenv("TMPDIR");
    if (!tmp_dir || !tmp_dir[0]) tmp_dir = "/tmp";
    char tmpl[256];
    snprintf(tmpl, sizeof(tmpl), "%s/q4vid_XXXXXX", tmp_dir);
    int tfd = mkstemp(tmpl);
    if (tfd < 0) {
        snprintf(tmpl, sizeof(tmpl), "/data/local/tmp/q4vid_XXXXXX");
        tfd = mkstemp(tmpl);
    }
    if (tfd < 0) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "cannot allocate temporary video buffer");
        return -1;
    }
    size_t off = 0;
    bool wok = true;
    while (off < len) {
        ssize_t nw = write(tfd, data + off, len - off);
        if (nw <= 0) { wok = false; break; }
        off += (size_t)nw;
    }
    if (wok) {
        /* Try libmediandk on temp fd too (in case memfd_create was unavailable) */
        if (lseek(tfd, 0, SEEK_SET) == 0 &&
            vis_decode_video_mediandk_fd(tfd, (int64_t)len, target_fps,
                                         max_frames, max_pixels, out) == 0) {
            close(tfd);
            unlink(tmpl);
            return 0;
        }
    }
    close(tfd);

    int frc = wok ? vis_decode_video_ffmpeg_path(tmpl, target_fps, max_frames, max_pixels, out) : -1;
    unlink(tmpl);
    if (frc == 0) return 0;

    if (err_buf && err_cap > 0) {
        snprintf(err_buf, err_cap,
                 "data:video/* decoding requires Android libmediandk.so or 'ffmpeg' on PATH; "
                 "alternatively submit pre-sampled frames via "
                 "{\"type\":\"video\",\"frames\":[\"data:image/jpeg;base64,...\"],\"fps\":2.0}");
    }
    return -1;
}

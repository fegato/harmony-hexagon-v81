/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_engine.c — Bare-Metal Q4OCR001 mmap Loader, DBNet & Waraqa v1 Reader
 *
 * Implements the complete offline Waraqa v1 Arabic OCR pipeline:
 *   - Zero-copy mmap loader for Q4OCR001 (.q4ocr) with ARMv8-A HW SHA-256 check
 *   - One-time parallel pre-packing of all Q8_ROW tensors into 64B-aligned SMMLA/SDOT panels
 *   - 102-op liveness-scheduled PP-OCRv5 DBNet executor with fused activations
 *   - Batched Waraqa v1 Reader (fused CNN stem + pre-packed 6L Pre-LN Transformer +
 *     contiguous NEON MHA + CTC + exact UAX #9 BiDi)
 *   - Auto-orientation (90/270 deg) + RTL/spread/column reading order
 *   - Per-stage micro-profiling & UTF-8 JSON serializer matching WaraqaNativeBridge 1:1.
 */

#define _GNU_SOURCE
#include "q4_ocr.h"
#include "q4_ocr_dsp.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Q4OCR001 Binary Container Format (exact 1:1 with pack_waraqa_q4ocr.py)
 * ========================================================================= */

#define Q4OCR_MAGIC_STR          "Q4OCR001"
#define Q4OCR_VERSION_1          1u
#define Q4OCR_FLAG_HAS_READER    (1u << 0)
#define Q4OCR_FLAG_HAS_DBNET     (1u << 1)
#define Q4OCR_FLAG_HAS_SHA256    (1u << 2)
#define Q4OCR_FLAG_HAS_CHARLM6   (1u << 3)
#define Q4OCR_SHA256_BYTES       32u

#define Q4OCR_DTYPE_FP32         0u
#define Q4OCR_DTYPE_Q8_ROW       1u

#define Q4OCR_DB_CONV2D          1u
#define Q4OCR_DB_CONV_TRANSPOSE  2u
#define Q4OCR_DB_GAP             3u
#define Q4OCR_DB_MUL_CH          4u
#define Q4OCR_DB_ADD             5u
#define Q4OCR_DB_RESIZE_NEAREST  6u
#define Q4OCR_DB_CONCAT          7u

typedef struct q4ocr_header {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t total_file_bytes;

    uint32_t line_height;
    uint32_t max_width;
    uint32_t pad_right;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_layers;
    uint32_t ffn_dim;
    uint32_t n_classes;
    uint32_t pos_kernel;
    float    ln_eps;

    uint32_t db_long_side;
    float    db_threshold;
    float    db_box_threshold;
    float    db_unclip_ratio;
    uint32_t db_min_size;
    uint32_t db_max_candidates;
    float    db_mean[3];
    float    db_std[3];
    uint32_t db_num_slots;
    uint32_t db_output_slot;

    uint64_t alphabet_offset;
    uint32_t alphabet_bytes;
    uint32_t alphabet_count;

    uint64_t tensors_offset;
    uint32_t tensor_count;
    uint32_t reserved0;

    uint64_t db_ops_offset;
    uint32_t db_op_count;
    uint32_t reserved1;

    uint64_t payload_offset;
    uint64_t payload_bytes;

    char     model_version[32];
    uint64_t charlm6_offset;
    uint64_t charlm6_bytes;
    uint8_t  reserved2[24];
} q4ocr_header_t;

typedef struct q4ocr_tensor_desc {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t data_off;
    uint64_t data_bytes;
    uint64_t scale_off;
    uint64_t scale_bytes;
    uint32_t reserved[2];
} q4ocr_tensor_desc_t;

typedef struct q4ocr_db_op {
    uint8_t  opcode;
    uint8_t  act;
    uint8_t  n_inputs;
    uint8_t  scale;
    uint16_t out_slot;
    uint16_t groups;
    uint16_t in_slots[4];
    int32_t  w_idx;
    int32_t  b_idx;
    uint16_t kh;
    uint16_t kw;
    uint16_t sh;
    uint16_t sw;
    uint16_t pad_h;
    uint16_t pad_w;
    uint16_t in_c;
    uint16_t out_c;
    float    act_p0;
    float    act_p1;
    uint32_t free_mask;
    uint32_t reserved[3];
} q4ocr_db_op_t;

_Static_assert(sizeof(q4ocr_header_t) == 256, "q4ocr_header_t must be 256 bytes");
_Static_assert(sizeof(q4ocr_tensor_desc_t) == 128, "q4ocr_tensor_desc_t must be 128 bytes");
_Static_assert(sizeof(q4ocr_db_op_t) == 64, "q4ocr_db_op_t must be 64 bytes");

typedef struct ocr_tensor_view {
    const void   *data;
    const int8_t *packed;
    const float  *scales;
    const float  *scales_pad;
    uint32_t      dtype;
    uint32_t      ndim;
    uint32_t      shape[4];
    uint64_t      data_bytes;
    uint64_t      scale_bytes;
} ocr_tensor_view_t;

typedef struct ocr_enc_layer_views {
    ocr_tensor_view_t norm1_w, norm1_b;
    ocr_tensor_view_t in_proj_w, in_proj_b;
    ocr_tensor_view_t out_proj_w, out_proj_b;
    ocr_tensor_view_t norm2_w, norm2_b;
    ocr_tensor_view_t lin1_w, lin1_b;
    ocr_tensor_view_t lin2_w, lin2_b;
} ocr_enc_layer_views_t;

struct q4_ocr_engine {
    int                     fd;
    const uint8_t          *map_ptr;
    size_t                  map_size;
    q4ocr_header_t          hdr;
    q4_ocr_backend_t        backend;
    q4_ocr_tpool_t         *pool;

    char                  **alphabet;
    uint32_t                n_alphabet;

    ocr_tensor_view_t      *tensors;
    uint32_t                n_tensors;

    /* One-time 64B-aligned pre-packed Q8 weight arena & padded scales */
    int8_t                 *q8_pack_arena;
    float                  *q8_scale_arena;
    float                  *pos_w_9c;

    const q4ocr_db_op_t    *db_ops;
    uint32_t                n_db_ops;

    ocr_tensor_view_t       stem_w[8];
    ocr_tensor_view_t       stem_b[8];
    ocr_tensor_view_t       proj_w, proj_b;
    ocr_tensor_view_t       pos_w, pos_b;
    ocr_enc_layer_views_t  *enc;
    uint32_t                n_layers;
    ocr_tensor_view_t       norm_w, norm_b;
    ocr_tensor_view_t       head_w, head_b;

    q4_ocr_opts_t           opts;
    q4_ocr_dsp_ctx_t       *dsp;
    q4_ocr_charlm6_t       *charlm;
    q4_ocr_profile_t        prof;
    q4_ocr_stats_t          stats;
};

static int bind_named_tensor(const q4ocr_tensor_desc_t *descs,
                             const ocr_tensor_view_t *views,
                             uint32_t n_tensors,
                             const char *name,
                             ocr_tensor_view_t *out) {
    for (uint32_t i = 0u; i < n_tensors; i++) {
        if (strncmp(descs[i].name, name, 64u) == 0) {
            *out = views[i];
            return Q4_OCR_OK;
        }
    }
    return Q4_OCR_ERR_FORMAT;
}

static bool validate_vec_fp32(const ocr_tensor_view_t *v, uint32_t len) {
    if (!v || !v->data || v->dtype != Q4OCR_DTYPE_FP32 || len == 0u) return false;
    if (v->shape[0] != len) return false;
    return v->data_bytes >= (uint64_t)len * (uint64_t)sizeof(float);
}

static bool validate_mat_linear(const ocr_tensor_view_t *v, uint32_t rows, uint32_t cols) {
    if (!v || !v->data || rows == 0u || cols == 0u) return false;
    if (v->shape[0] != rows || v->shape[1] != cols) return false;
    if (v->dtype == Q4OCR_DTYPE_FP32) {
        return v->data_bytes >= (uint64_t)rows * (uint64_t)cols * (uint64_t)sizeof(float);
    }
    if (v->dtype == Q4OCR_DTYPE_Q8_ROW) {
        return v->scales != NULL &&
               v->data_bytes >= (uint64_t)rows * (uint64_t)cols &&
               v->scale_bytes >= (uint64_t)rows * (uint64_t)sizeof(float);
    }
    return false;
}

static bool validate_conv3x3_weight(const ocr_tensor_view_t *v, uint32_t out_c, uint32_t in_c) {
    if (!v || !v->data || out_c == 0u || in_c == 0u) return false;
    if (v->shape[0] != out_c || v->shape[1] != in_c || v->shape[2] != 3u || v->shape[3] != 3u) {
        return false;
    }
    const uint64_t elems = (uint64_t)out_c * (uint64_t)in_c * 9ULL;
    if (v->dtype == Q4OCR_DTYPE_FP32) {
        return v->data_bytes >= elems * (uint64_t)sizeof(float);
    }
    if (v->dtype == Q4OCR_DTYPE_Q8_ROW) {
        return v->scales != NULL &&
               v->data_bytes >= elems &&
               v->scale_bytes >= (uint64_t)out_c * (uint64_t)sizeof(float);
    }
    return false;
}

static bool validate_pos_weight_fp32(const ocr_tensor_view_t *v, uint32_t d_model) {
    if (!v || !v->data || v->dtype != Q4OCR_DTYPE_FP32 || d_model == 0u) return false;
    if (v->shape[0] != d_model) return false;
    const bool shape_ok = (v->shape[1] == 1u && v->shape[2] == 9u) ||
                          (v->shape[1] == 9u && (v->shape[2] == 1u || v->shape[2] == 0u));
    if (!shape_ok) return false;
    return v->data_bytes >= (uint64_t)d_model * 9ULL * (uint64_t)sizeof(float);
}

typedef struct ocr_pack_task {
    const int8_t *src;
    int8_t       *dst;
    uint32_t      N;
    uint32_t      K;
} ocr_pack_task_t;

typedef struct ocr_pack_job {
    q4_ocr_backend_t     backend;
    const ocr_pack_task_t *tasks;
} ocr_pack_job_t;

static void ocr_pack_q8_worker(void *arg, uint32_t idx) {
    const ocr_pack_job_t *j = (const ocr_pack_job_t *)arg;
    const ocr_pack_task_t *t = &j->tasks[idx];
    q4_ocr_q8_pack_weights(j->backend, t->src, t->N, t->K, t->dst);
}

void q4_ocr_opts_default(q4_ocr_opts_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->num_threads          = 4;
    opts->dsp_mode             = Q4_OCR_DSP_AUTO;
    opts->dsp_min_lines        = Q4_OCR_DSP_DEFAULT_MIN_LINES;
    opts->dsp_use_fp16_attn    = false;
    opts->dsp_lib_dir          = NULL;
    opts->normalize_uthmani    = false;
    opts->enable_charlm        = false;
    opts->charlm_path          = NULL;
    opts->charlm_alpha         = Q4_OCR_CHARLM6_DEFAULT_ALPHA;
    opts->charlm_beta          = Q4_OCR_CHARLM6_DEFAULT_BETA;
    opts->charlm_beam_width    = Q4_OCR_CHARLM6_DEFAULT_BEAM;
    opts->charlm_top_k         = Q4_OCR_CHARLM6_DEFAULT_TOPK;
    opts->charlm_conf_mean_thr = Q4_OCR_CHARLM6_DEFAULT_MEAN_THR;
    opts->charlm_conf_min_thr  = Q4_OCR_CHARLM6_DEFAULT_MIN_THR;
}

void q4_ocr_get_last_profile(const q4_ocr_engine_t *eng, q4_ocr_profile_t *out_prof) {
    if (!out_prof) return;
    memset(out_prof, 0, sizeof(*out_prof));
    if (eng) *out_prof = eng->prof;
}

void q4_ocr_get_last_stats(const q4_ocr_engine_t *eng, q4_ocr_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (eng) *out_stats = eng->stats;
}

void q4_ocr_set_uthmani_normalize(q4_ocr_engine_t *eng, bool enable) {
    if (!eng) return;
    eng->opts.normalize_uthmani = enable;
}

bool q4_ocr_get_uthmani_normalize(const q4_ocr_engine_t *eng) {
    return eng ? eng->opts.normalize_uthmani : false;
}

bool q4_ocr_has_charlm6(const q4_ocr_engine_t *eng) {
    return (eng && eng->charlm != NULL);
}

void q4_ocr_set_charlm_enabled(q4_ocr_engine_t *eng, bool enable) {
    if (!eng) return;
    eng->opts.enable_charlm = enable;
}

bool q4_ocr_get_charlm_enabled(const q4_ocr_engine_t *eng) {
    return eng ? eng->opts.enable_charlm : false;
}

void q4_ocr_dsp_set_mock_runner(q4_ocr_engine_t *eng,
                                q4_ocr_dsp_mock_fn fn,
                                void *ctx,
                                const char *mock_backend_name) {
    if (!eng || !eng->dsp) return;
    q4_ocr_dsp_set_mock(eng->dsp, fn, ctx, mock_backend_name);
}

int q4_ocr_init(const char *q4ocr_path, int32_t num_threads, q4_ocr_engine_t **out_eng) {
    q4_ocr_opts_t opts;
    q4_ocr_opts_default(&opts);
    opts.num_threads = num_threads;
    return q4_ocr_init_ex(q4ocr_path, &opts, out_eng);
}

static bool ocr_ranges_disjoint(uint64_t a0, uint64_t alen, uint64_t b0, uint64_t blen) {
    if (alen == 0ULL || blen == 0ULL) return true;
    return (a0 + alen <= b0) || (b0 + blen <= a0);
}

int q4_ocr_init_ex(const char *q4ocr_path, const q4_ocr_opts_t *opts_in, q4_ocr_engine_t **out_eng) {
    if (out_eng) *out_eng = NULL;
    if (!q4ocr_path || !q4ocr_path[0] || !out_eng) return Q4_OCR_ERR_ARG;

    q4_ocr_opts_t opts;
    if (opts_in) {
        opts = *opts_in;
        if (opts.dsp_min_lines == 0u) opts.dsp_min_lines = Q4_OCR_DSP_DEFAULT_MIN_LINES;
        if (opts.charlm_beam_width == 0u) opts.charlm_beam_width = Q4_OCR_CHARLM6_DEFAULT_BEAM;
        if (opts.charlm_beam_width > Q4_OCR_CHARLM6_MAX_BEAM) {
            opts.charlm_beam_width = Q4_OCR_CHARLM6_MAX_BEAM;
        }
        if (opts.charlm_top_k == 0u) opts.charlm_top_k = Q4_OCR_CHARLM6_DEFAULT_TOPK;
        if (opts.charlm_top_k > Q4_OCR_CHARLM6_MAX_TOPK) {
            opts.charlm_top_k = Q4_OCR_CHARLM6_MAX_TOPK;
        }
        if (!isfinite(opts.charlm_alpha) || !isfinite(opts.charlm_beta) ||
            !isfinite(opts.charlm_conf_mean_thr) || !isfinite(opts.charlm_conf_min_thr)) {
            return Q4_OCR_ERR_ARG;
        }
    } else {
        q4_ocr_opts_default(&opts);
    }
    const char   *ext_charlm_path = opts.charlm_path;
    const int32_t num_threads     = opts.num_threads;

    int fd = open(q4ocr_path, O_RDONLY);
    if (fd < 0) return Q4_OCR_ERR_IO;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)(sizeof(q4ocr_header_t) + Q4OCR_SHA256_BYTES)) {
        close(fd);
        return Q4_OCR_ERR_FORMAT;
    }
    const size_t fsize = (size_t)st.st_size;
    void *mp = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED || !mp) {
        close(fd);
        return Q4_OCR_ERR_IO;
    }
    (void)madvise(mp, fsize, MADV_SEQUENTIAL);
    (void)madvise(mp, fsize, MADV_WILLNEED);

    const uint8_t *base = (const uint8_t *)mp;
    q4ocr_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));

    if (memcmp(hdr.magic, Q4OCR_MAGIC_STR, 8u) != 0 ||
        hdr.version != Q4OCR_VERSION_1 ||
        hdr.total_file_bytes != (uint64_t)fsize ||
        (hdr.flags & Q4OCR_FLAG_HAS_SHA256) == 0u ||
        hdr.line_height == 0u || (hdr.line_height % 8u) != 0u ||
        hdr.max_width == 0u ||
        hdr.d_model == 0u || hdr.d_model > (UINT32_MAX / 3u) ||
        hdr.ffn_dim == 0u ||
        hdr.n_heads == 0u || (hdr.d_model % hdr.n_heads) != 0u ||
        hdr.n_layers == 0u || hdr.n_layers > 32u ||
        !isfinite(hdr.ln_eps) || hdr.ln_eps < 0.0f ||
        hdr.db_num_slots == 0u || hdr.db_num_slots > 32u ||
        hdr.db_output_slot >= hdr.db_num_slots) {
        munmap(mp, fsize);
        close(fd);
        return Q4_OCR_ERR_FORMAT;
    }
    for (int c = 0; c < 3; c++) {
        if (!(hdr.db_std[c] > 0.0f) || !isfinite(hdr.db_std[c]) || !isfinite(hdr.db_mean[c])) {
            munmap(mp, fsize);
            close(fd);
            return Q4_OCR_ERR_FORMAT;
        }
    }

    double sha_ms = 0.0;
    {
        const uint64_t ts0 = q4_ocr_now_ns();
        uint8_t digest[32];
        q4_ocr_sha256(base, fsize - Q4OCR_SHA256_BYTES, digest);
        sha_ms = (double)(q4_ocr_now_ns() - ts0) * 1e-6;
        if (memcmp(digest, base + (fsize - Q4OCR_SHA256_BYTES), 32u) != 0) {
            munmap(mp, fsize);
            close(fd);
            return Q4_OCR_ERR_FORMAT;
        }
    }

    const uint64_t body_end = (uint64_t)fsize - Q4OCR_SHA256_BYTES;
    if (hdr.tensor_count > 65536u ||
        hdr.db_op_count > 65536u ||
        hdr.alphabet_count == UINT32_MAX ||
        hdr.alphabet_count + 1u != hdr.n_classes) {
        munmap(mp, fsize);
        close(fd);
        return Q4_OCR_ERR_FORMAT;
    }
    const uint64_t t_dir_b  = (uint64_t)hdr.tensor_count * (uint64_t)sizeof(q4ocr_tensor_desc_t);
    const uint64_t d_ops_b  = (uint64_t)hdr.db_op_count * (uint64_t)sizeof(q4ocr_db_op_t);
    if (hdr.alphabet_offset > body_end || hdr.alphabet_bytes > body_end - hdr.alphabet_offset ||
        hdr.tensors_offset  > body_end || t_dir_b            > body_end - hdr.tensors_offset  ||
        hdr.db_ops_offset   > body_end || d_ops_b            > body_end - hdr.db_ops_offset   ||
        (hdr.tensors_offset & 7ULL) != 0ULL ||
        (hdr.db_ops_offset  & 3ULL) != 0ULL) {
        munmap(mp, fsize);
        close(fd);
        return Q4_OCR_ERR_FORMAT;
    }

    q4_ocr_engine_t *eng = (q4_ocr_engine_t *)calloc(1u, sizeof(*eng));
    if (!eng) {
        munmap(mp, fsize);
        close(fd);
        return Q4_OCR_ERR_OOM;
    }
    eng->fd               = fd;
    eng->map_ptr          = base;
    eng->map_size         = fsize;
    eng->hdr              = hdr;
    eng->opts             = opts;
    eng->opts.dsp_lib_dir = NULL;
    eng->opts.charlm_path = NULL;
    eng->backend          = q4_ocr_detect_cpu_backend();
    eng->prof.init_sha_ms = sha_ms;
    eng->prof.read_backend = q4_ocr_backend_name(eng->backend);
    eng->stats.read_backend = q4_ocr_backend_name(eng->backend);
    eng->dsp              = q4_ocr_dsp_create(&opts);
    if (!eng->dsp) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
    eng->pool             = q4_ocr_tpool_create((num_threads > 0) ? (uint32_t)num_threads : 4u);
    if (!eng->pool) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }

    /* Parse UTF-8 alphabet table (overflow-safe & memcpy-safe against unaligned offsets) */
    const uint32_t acnt       = hdr.alphabet_count;
    const uint64_t offs_bytes = ((uint64_t)acnt + 1ULL) * (uint64_t)sizeof(uint32_t);
    if (offs_bytes > hdr.alphabet_bytes) { q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT; }
    const uint8_t *a_offs_raw = base + hdr.alphabet_offset;
    const uint8_t *a_pool     = base + hdr.alphabet_offset + (size_t)offs_bytes;
    const size_t   a_plen     = (size_t)(hdr.alphabet_bytes - offs_bytes);

    eng->alphabet = (char **)calloc((size_t)acnt, sizeof(char *));
    if (!eng->alphabet) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
    eng->n_alphabet = acnt;
    for (uint32_t i = 0u; i < acnt; i++) {
        uint32_t s0 = 0u, s1 = 0u;
        memcpy(&s0, a_offs_raw + (size_t)i * sizeof(uint32_t), sizeof(uint32_t));
        memcpy(&s1, a_offs_raw + (size_t)(i + 1u) * sizeof(uint32_t), sizeof(uint32_t));
        if (s1 < s0 || (size_t)s1 > a_plen) { q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT; }
        const size_t len = (size_t)(s1 - s0);
        eng->alphabet[i] = (char *)malloc(len + 1u);
        if (!eng->alphabet[i]) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
        memcpy(eng->alphabet[i], a_pool + s0, len);
        eng->alphabet[i][len] = '\0';
    }

    /* Parse tensor descriptors & compute pre-pack arena layout */
    const q4ocr_tensor_desc_t *descs = (const q4ocr_tensor_desc_t *)(base + hdr.tensors_offset);
    eng->tensors = (ocr_tensor_view_t *)calloc((size_t)hdr.tensor_count, sizeof(ocr_tensor_view_t));
    if (!eng->tensors) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
    eng->n_tensors = hdr.tensor_count;

    size_t   total_pack_bytes  = 0u;
    size_t   total_scale_elems = 0u;
    uint32_t n_pack_tasks      = 0u;

    for (uint32_t i = 0u; i < hdr.tensor_count; i++) {
        const q4ocr_tensor_desc_t *td = &descs[i];
        if (td->data_off > body_end || td->data_bytes > body_end - td->data_off) {
            q4_ocr_destroy(eng);
            return Q4_OCR_ERR_FORMAT;
        }
        if (td->dtype == Q4OCR_DTYPE_Q8_ROW) {
            const uint64_t req_scales = (uint64_t)td->shape[0] * (uint64_t)sizeof(float);
            if (td->scale_off > body_end || td->scale_bytes > body_end - td->scale_off ||
                td->scale_bytes == 0u || (td->scale_off & 3ULL) != 0ULL ||
                (td->shape[0] > 0u && td->scale_bytes < req_scales)) {
                q4_ocr_destroy(eng);
                return Q4_OCR_ERR_FORMAT;
            }
        } else if (td->dtype == Q4OCR_DTYPE_FP32) {
            if ((td->data_off & 3ULL) != 0ULL) {
                q4_ocr_destroy(eng);
                return Q4_OCR_ERR_FORMAT;
            }
        } else {
            q4_ocr_destroy(eng);
            return Q4_OCR_ERR_FORMAT;
        }
        eng->tensors[i].data        = base + td->data_off;
        eng->tensors[i].scales      = (td->dtype == Q4OCR_DTYPE_Q8_ROW) ? (const float *)(base + td->scale_off) : NULL;
        eng->tensors[i].dtype       = td->dtype;
        eng->tensors[i].ndim        = td->ndim;
        eng->tensors[i].data_bytes  = td->data_bytes;
        eng->tensors[i].scale_bytes = td->scale_bytes;
        for (int k = 0; k < 4; k++) eng->tensors[i].shape[k] = td->shape[k];

        if (td->dtype == Q4OCR_DTYPE_Q8_ROW && td->shape[0] > 0u) {
            const uint32_t N = td->shape[0];
            const uint64_t K64 = td->data_bytes / N;
            if (K64 > 0ULL && K64 <= (uint64_t)UINT32_MAX && (uint64_t)N * K64 == td->data_bytes) {
                const uint32_t K = (uint32_t)K64;
                const size_t pb = q4_ocr_q8_packed_bytes(eng->backend, N, K);
                if (pb > 0u) {
                    const size_t k_max_pack = (size_t)(1ULL << 30);
                    if (pb > k_max_pack - 64u || total_pack_bytes > k_max_pack - 64u - pb) {
                        q4_ocr_destroy(eng);
                        return Q4_OCR_ERR_FORMAT;
                    }
                    total_pack_bytes  = (total_pack_bytes + 63u) & ~(size_t)63u;
                    total_pack_bytes += pb;
                    n_pack_tasks++;
                    if ((N & 7u) != 0u) total_scale_elems += (size_t)((N + 7u) & ~7u);
                }
            }
        }
    }

    /* One-time parallel pre-packing of all Q8_ROW tensors into SMMLA/SDOT panels */
    const uint64_t tp0 = q4_ocr_now_ns();
    if (total_pack_bytes > 0u && n_pack_tasks > 0u) {
        void *arena = NULL;
        if (posix_memalign(&arena, 64u, total_pack_bytes) != 0 || !arena) {
            q4_ocr_destroy(eng);
            return Q4_OCR_ERR_OOM;
        }
        eng->q8_pack_arena = (int8_t *)arena;
        if (total_scale_elems > 0u) {
            eng->q8_scale_arena = (float *)calloc(total_scale_elems, sizeof(float));
            if (!eng->q8_scale_arena) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
        }
        ocr_pack_task_t *ptasks = (ocr_pack_task_t *)malloc((size_t)n_pack_tasks * sizeof(*ptasks));
        if (!ptasks) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }

        size_t   poff = 0u, soff = 0u;
        uint32_t ti   = 0u;
        for (uint32_t i = 0u; i < hdr.tensor_count; i++) {
            const q4ocr_tensor_desc_t *td = &descs[i];
            if (td->dtype != Q4OCR_DTYPE_Q8_ROW || td->shape[0] == 0u) continue;
            const uint32_t N = td->shape[0];
            const uint32_t K = (uint32_t)(td->data_bytes / N);
            if (K == 0u || (uint64_t)N * K != td->data_bytes) continue;
            const size_t pb = q4_ocr_q8_packed_bytes(eng->backend, N, K);
            if (pb == 0u) continue;

            poff = (poff + 63u) & ~(size_t)63u;
            int8_t *dst = eng->q8_pack_arena + poff;
            eng->tensors[i].packed = dst;
            if ((N & 7u) != 0u) {
                float *sp = eng->q8_scale_arena + soff;
                memcpy(sp, eng->tensors[i].scales, (size_t)N * sizeof(float));
                eng->tensors[i].scales_pad = sp;
                soff += (size_t)((N + 7u) & ~7u);
            } else {
                eng->tensors[i].scales_pad = eng->tensors[i].scales;
            }
            ptasks[ti++] = (ocr_pack_task_t){ (const int8_t *)eng->tensors[i].data, dst, N, K };
            poff += pb;
        }

        ocr_pack_job_t pjob = { eng->backend, ptasks };
        q4_ocr_tpool_run_dyn(eng->pool, ti, ocr_pack_q8_worker, &pjob);
        free(ptasks);

        /* Release raw mmap pages of large Q8 tensors so peak RSS stays < 30 MB */
        const long pgsz_l = sysconf(_SC_PAGESIZE);
        const size_t pgsz = (pgsz_l > 0) ? (size_t)pgsz_l : 4096u;
        for (uint32_t i = 0u; i < hdr.tensor_count; i++) {
            const q4ocr_tensor_desc_t *td = &descs[i];
            if (td->dtype == Q4OCR_DTYPE_Q8_ROW && eng->tensors[i].packed && td->data_bytes >= 65536u) {
                const size_t a0 = ((size_t)td->data_off + pgsz - 1u) & ~(pgsz - 1u);
                const size_t a1 = ((size_t)(td->data_off + td->data_bytes)) & ~(pgsz - 1u);
                if (a1 > a0) {
                    (void)madvise((void *)(uintptr_t)(base + a0), a1 - a0, MADV_DONTNEED);
                }
            }
        }
    }
    eng->prof.init_pack_ms = (double)(q4_ocr_now_ns() - tp0) * 1e-6;

    eng->db_ops   = (const q4ocr_db_op_t *)(base + hdr.db_ops_offset);
    eng->n_db_ops = hdr.db_op_count;

    /* Bind & strictly validate all Reader tensors (dtype, shape & byte size, #124) */
    static const char *const k_stem_names[8] = {
        "reader.stem.0", "reader.stem.3", "reader.stem.6",
        "reader.stem.9.a0", "reader.stem.9.a3", "reader.stem.10",
        "reader.stem.13.a0", "reader.stem.13.a3"
    };
    static const uint32_t k_stem_in_c[8]  = {  1u, 32u, 64u, 96u, 96u,  96u, 128u, 128u };
    static const uint32_t k_stem_out_c[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };
    char nm[64];
    for (int i = 0; i < 8; i++) {
        snprintf(nm, sizeof(nm), "%s.w", k_stem_names[i]);
        if (bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &eng->stem_w[i]) != Q4_OCR_OK ||
            !validate_conv3x3_weight(&eng->stem_w[i], k_stem_out_c[i], k_stem_in_c[i])) {
            q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT;
        }
        snprintf(nm, sizeof(nm), "%s.b", k_stem_names[i]);
        if (bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &eng->stem_b[i]) != Q4_OCR_OK ||
            !validate_vec_fp32(&eng->stem_b[i], k_stem_out_c[i])) {
            q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT;
        }
    }
    const uint32_t fdim = 128u * (hdr.line_height / 8u);
    if (bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.proj.w", &eng->proj_w) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.proj.b", &eng->proj_b) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.pos.w",  &eng->pos_w)  != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.pos.b",  &eng->pos_b)  != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.norm.w", &eng->norm_w) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.norm.b", &eng->norm_b) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.head.w", &eng->head_w) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.head.b", &eng->head_b) != Q4_OCR_OK ||
        !validate_mat_linear(&eng->proj_w, hdr.d_model, fdim) ||
        !validate_vec_fp32(&eng->proj_b, hdr.d_model) ||
        !validate_pos_weight_fp32(&eng->pos_w, hdr.d_model) ||
        !validate_vec_fp32(&eng->pos_b, hdr.d_model) ||
        !validate_vec_fp32(&eng->norm_w, hdr.d_model) ||
        !validate_vec_fp32(&eng->norm_b, hdr.d_model) ||
        !validate_mat_linear(&eng->head_w, hdr.n_classes, hdr.d_model) ||
        !validate_vec_fp32(&eng->head_b, hdr.n_classes)) {
        q4_ocr_destroy(eng);
        return Q4_OCR_ERR_FORMAT;
    }

    /* Pre-transpose reader.pos.w [D, 9] -> [9, D] for contiguous NEON dw_conv1d_k9_add_fast */
    eng->pos_w_9c = (float *)malloc((size_t)9u * hdr.d_model * sizeof(float));
    if (!eng->pos_w_9c) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
    {
        const float *pw = (const float *)eng->pos_w.data;
        for (uint32_t c = 0u; c < hdr.d_model; c++) {
            for (uint32_t k = 0u; k < 9u; k++) {
                eng->pos_w_9c[(size_t)k * hdr.d_model + c] = pw[(size_t)c * 9u + k];
            }
        }
    }

    eng->n_layers = hdr.n_layers;
    eng->enc = (ocr_enc_layer_views_t *)calloc((size_t)hdr.n_layers, sizeof(ocr_enc_layer_views_t));
    if (!eng->enc) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
    for (uint32_t i = 0u; i < hdr.n_layers; i++) {
        ocr_enc_layer_views_t *el = &eng->enc[i];
        int ok = Q4_OCR_OK;
        snprintf(nm, sizeof(nm), "reader.enc.%u.norm1.w",    i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->norm1_w);
        snprintf(nm, sizeof(nm), "reader.enc.%u.norm1.b",    i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->norm1_b);
        snprintf(nm, sizeof(nm), "reader.enc.%u.in_proj.w",  i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->in_proj_w);
        snprintf(nm, sizeof(nm), "reader.enc.%u.in_proj.b",  i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->in_proj_b);
        snprintf(nm, sizeof(nm), "reader.enc.%u.out_proj.w", i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->out_proj_w);
        snprintf(nm, sizeof(nm), "reader.enc.%u.out_proj.b", i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->out_proj_b);
        snprintf(nm, sizeof(nm), "reader.enc.%u.norm2.w",    i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->norm2_w);
        snprintf(nm, sizeof(nm), "reader.enc.%u.norm2.b",    i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->norm2_b);
        snprintf(nm, sizeof(nm), "reader.enc.%u.lin1.w",     i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->lin1_w);
        snprintf(nm, sizeof(nm), "reader.enc.%u.lin1.b",     i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->lin1_b);
        snprintf(nm, sizeof(nm), "reader.enc.%u.lin2.w",     i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->lin2_w);
        snprintf(nm, sizeof(nm), "reader.enc.%u.lin2.b",     i); ok |= bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &el->lin2_b);
        if (ok != Q4_OCR_OK ||
            !validate_vec_fp32(&el->norm1_w, hdr.d_model) ||
            !validate_vec_fp32(&el->norm1_b, hdr.d_model) ||
            !validate_mat_linear(&el->in_proj_w, 3u * hdr.d_model, hdr.d_model) ||
            !validate_vec_fp32(&el->in_proj_b, 3u * hdr.d_model) ||
            !validate_mat_linear(&el->out_proj_w, hdr.d_model, hdr.d_model) ||
            !validate_vec_fp32(&el->out_proj_b, hdr.d_model) ||
            !validate_vec_fp32(&el->norm2_w, hdr.d_model) ||
            !validate_vec_fp32(&el->norm2_b, hdr.d_model) ||
            !validate_mat_linear(&el->lin1_w, hdr.ffn_dim, hdr.d_model) ||
            !validate_vec_fp32(&el->lin1_b, hdr.ffn_dim) ||
            !validate_mat_linear(&el->lin2_w, hdr.d_model, hdr.ffn_dim) ||
            !validate_vec_fp32(&el->lin2_b, hdr.d_model)) {
            q4_ocr_destroy(eng);
            return Q4_OCR_ERR_FORMAT;
        }
    }

    /* Optional Phase-2 CharLM6 binary trailer (embedded in Q4OCR001 via Q4OCR_FLAG_HAS_CHARLM6,
     * and/or standalone file via opts.charlm_path). Strictly fail-closed on malformed trailers;
     * inactive during decoding unless opts.enable_charlm == true! */
    if ((hdr.flags & Q4OCR_FLAG_HAS_CHARLM6) != 0u) {
        if (hdr.charlm6_offset < (uint64_t)sizeof(q4ocr_header_t) ||
            (hdr.charlm6_offset & 63ULL) != 0ULL ||
            hdr.charlm6_bytes == 0ULL ||
            hdr.charlm6_offset > body_end ||
            hdr.charlm6_bytes > body_end - hdr.charlm6_offset ||
            !ocr_ranges_disjoint(hdr.charlm6_offset, hdr.charlm6_bytes, hdr.alphabet_offset, hdr.alphabet_bytes) ||
            !ocr_ranges_disjoint(hdr.charlm6_offset, hdr.charlm6_bytes, hdr.tensors_offset, t_dir_b) ||
            !ocr_ranges_disjoint(hdr.charlm6_offset, hdr.charlm6_bytes, hdr.db_ops_offset, d_ops_b) ||
            (hdr.payload_offset <= body_end && hdr.payload_bytes <= body_end - hdr.payload_offset &&
             !ocr_ranges_disjoint(hdr.charlm6_offset, hdr.charlm6_bytes, hdr.payload_offset, hdr.payload_bytes))) {
            q4_ocr_destroy(eng);
            return Q4_OCR_ERR_FORMAT;
        }
        const int lrc = q4_ocr_charlm6_parse_mem(base + (size_t)hdr.charlm6_offset,
                                                 (size_t)hdr.charlm6_bytes,
                                                 hdr.n_classes,
                                                 &eng->charlm);
        if (lrc != Q4_OCR_OK) {
            q4_ocr_destroy(eng);
            return lrc;
        }
    }
    if (ext_charlm_path && ext_charlm_path[0] != '\0') {
        q4_ocr_charlm6_t *ext_lm = NULL;
        const int lrc = q4_ocr_charlm6_load_file(ext_charlm_path, hdr.n_classes, &ext_lm);
        if (lrc != Q4_OCR_OK || !ext_lm) {
            q4_ocr_charlm6_free(ext_lm);
            q4_ocr_destroy(eng);
            return (lrc != Q4_OCR_OK) ? lrc : Q4_OCR_ERR_FORMAT;
        }
        q4_ocr_charlm6_free(eng->charlm);
        eng->charlm = ext_lm;
    }
    if (eng->charlm) {
        q4_ocr_charlm6_set_neutral_digits_from_alphabet(
            eng->charlm, (const char *const *)eng->alphabet, eng->n_alphabet);
    }

    *out_eng = eng;
    return Q4_OCR_OK;
}

void q4_ocr_destroy(q4_ocr_engine_t *eng) {
    if (!eng) return;
    q4_ocr_charlm6_free(eng->charlm);
    q4_ocr_dsp_destroy(eng->dsp);
    q4_ocr_tpool_destroy(eng->pool);
    if (eng->alphabet) {
        for (uint32_t i = 0u; i < eng->n_alphabet; i++) free(eng->alphabet[i]);
        free(eng->alphabet);
    }
    free(eng->q8_pack_arena);
    free(eng->q8_scale_arena);
    free(eng->pos_w_9c);
    free(eng->tensors);
    free(eng->enc);
    if (eng->map_ptr) munmap((void *)(uintptr_t)eng->map_ptr, eng->map_size);
    if (eng->fd >= 0) close(eng->fd);
    free(eng);
}

/* =========================================================================
 * 2. PP-OCRv5 DBNet Executor (102-Op Liveness-Scheduled Graph, Fused Acts)
 * ========================================================================= */

typedef struct db_slot {
    float   *data;
    uint32_t c, h, w;
} db_slot_t;

static int run_dbnet_raw_ex(q4_ocr_engine_t *eng,
                            const uint8_t *gray, uint32_t w, uint32_t h,
                            uint32_t orig_w, uint32_t orig_h,
                            q4_ocr_box_t **out_boxes, uint32_t *out_n_boxes,
                            float *out_skew_deg) {
    *out_boxes   = NULL;
    *out_n_boxes = 0u;
    if (out_skew_deg) *out_skew_deg = 0.0f;
    const uint64_t t_db0 = q4_ocr_now_ns();
    const q4ocr_header_t *hdr = &eng->hdr;
    const uint32_t long_side = hdr->db_long_side ? hdr->db_long_side : 960u;
    const uint32_t max_hw    = (w > h) ? w : h;
    const float    ratio     = (max_hw > long_side) ? ((float)long_side / (float)max_hw) : 1.0f;
    int32_t rh = (int32_t)lrintf(floorf((float)h * ratio) / 32.0f) * 32;
    int32_t rw = (int32_t)lrintf(floorf((float)w * ratio) / 32.0f) * 32;
    if (rh < 32) rh = 32;
    if (rw < 32) rw = 32;
    const uint32_t in_h = (uint32_t)rh, in_w = (uint32_t)rw;

    uint8_t *rsz = (uint8_t *)malloc((size_t)in_h * in_w);
    float   *x0  = (float *)malloc((size_t)3u * in_h * in_w * sizeof(float));
    if (!rsz || !x0) { free(rsz); free(x0); return Q4_OCR_ERR_OOM; }

    q4_ocr_resize_u8_linear(gray, w, h, rsz, in_w, in_h);
    const size_t sp0 = (size_t)in_h * in_w;

    /* Dark-theme auto-inversion for DBNet (#98): invert & white-level light-on-dark
     * screenshots (e.g. #1E1E24 dark themes) before ImageNet normalization. */
    {
        uint64_t hist[256];
        memset(hist, 0, sizeof(hist));
        for (size_t i = 0u; i < sp0; i++) hist[rsz[i]]++;
        const uint64_t r1  = (uint64_t)((sp0 - 1u) / 100u);
        const uint64_t r99 = (uint64_t)(((sp0 - 1u) * 99u) / 100u);
        uint64_t acc = 0ULL;
        int p1 = 0, p99 = 255;
        bool got1 = false;
        for (int v = 0; v < 256; v++) {
            acc += hist[v];
            if (!got1 && acc > r1) { p1 = v; got1 = true; }
            if (acc > r99) { p99 = v; break; }
        }
        if (p99 - p1 >= 25) {
            const float mid = 0.5f * (float)(p1 + p99);
            size_t bright = 0u;
            for (size_t i = 0u; i < sp0; i++) {
                if ((float)rsz[i] > mid) bright++;
            }
            if ((double)bright < 0.5 * (double)sp0) {
                const float lo_i = (float)(255 - p99);
                const float hi_i = (float)(255 - p1);
                const float sc_i = (hi_i - lo_i >= 25.0f) ? (255.0f / (hi_i - lo_i)) : 1.0f;
                for (size_t i = 0u; i < sp0; i++) {
                    float v = ((float)(255u - rsz[i]) - lo_i) * sc_i;
                    if (v < 0.0f) v = 0.0f;
                    if (v > 255.0f) v = 255.0f;
                    rsz[i] = (uint8_t)v;
                }
            }
        }
    }

    for (uint32_t c = 0u; c < 3u; c++) {
        const float inv255_std = 1.0f / (255.0f * hdr->db_std[c]);
        const float shift      = -hdr->db_mean[c] / hdr->db_std[c];
        float *dst = x0 + (size_t)c * sp0;
        size_t i = 0u;
#if defined(__aarch64__)
        const float32x4_t vsc = vdupq_n_f32(inv255_std);
        const float32x4_t vsh = vdupq_n_f32(shift);
        for (; i + 8u <= sp0; i += 8u) {
            uint16x8_t u16 = vmovl_u8(vld1_u8(rsz + i));
            float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
            float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
            vst1q_f32(dst + i,      vfmaq_f32(vsh, f0, vsc));
            vst1q_f32(dst + i + 4u, vfmaq_f32(vsh, f1, vsc));
        }
#endif
        for (; i < sp0; i++) dst[i] = (float)rsz[i] * inv255_std + shift;
    }
    free(rsz);

    db_slot_t slots[32];
    memset(slots, 0, sizeof(slots));
    slots[0].data = x0;
    slots[0].c    = 3u;
    slots[0].h    = in_h;
    slots[0].w    = in_w;

    int rc = Q4_OCR_OK;
    for (uint32_t oi = 0u; oi < eng->n_db_ops && rc == Q4_OCR_OK; oi++) {
        const q4ocr_db_op_t *op = &eng->db_ops[oi];
        if (op->out_slot >= hdr->db_num_slots || op->n_inputs == 0u || op->n_inputs > 4u ||
            op->in_slots[0] >= hdr->db_num_slots) {
            rc = Q4_OCR_ERR_FORMAT;
            break;
        }
        const db_slot_t *in0 = &slots[op->in_slots[0]];
        if (!in0->data) { rc = Q4_OCR_ERR_FORMAT; break; }

        db_slot_t out = { NULL, 0u, 0u, 0u };
        switch (op->opcode) {
            case Q4OCR_DB_CONV2D: {
                if (op->w_idx < 0 || (uint32_t)op->w_idx >= eng->n_tensors ||
                    op->out_c == 0u || op->kh == 0u || op->kw == 0u ||
                    op->sh == 0u || op->sw == 0u) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const uint32_t grp = op->groups ? op->groups : 1u;
                if (grp == 0u || (in0->c % grp) != 0u || (op->out_c % grp) != 0u ||
                    (uint64_t)in0->h + 2ULL * (uint64_t)op->pad_h < (uint64_t)op->kh ||
                    (uint64_t)in0->w + 2ULL * (uint64_t)op->pad_w < (uint64_t)op->kw) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const ocr_tensor_view_t *wt = &eng->tensors[op->w_idx];
                const uint64_t w_elem = (wt->dtype == Q4OCR_DTYPE_Q8_ROW) ? 1ULL : (uint64_t)sizeof(float);
                const uint64_t w_need = (uint64_t)op->out_c * (uint64_t)(in0->c / grp) *
                                        (uint64_t)op->kh * (uint64_t)op->kw * w_elem;
                if (wt->data_bytes < w_need ||
                    (wt->dtype == Q4OCR_DTYPE_Q8_ROW &&
                     (!wt->scales || wt->scale_bytes < (uint64_t)op->out_c * sizeof(float)))) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const float *bias = NULL;
                if (op->b_idx >= 0) {
                    if ((uint32_t)op->b_idx >= eng->n_tensors) { rc = Q4_OCR_ERR_FORMAT; break; }
                    const ocr_tensor_view_t *bt = &eng->tensors[op->b_idx];
                    if (bt->dtype != Q4OCR_DTYPE_FP32 ||
                        bt->data_bytes < (uint64_t)op->out_c * sizeof(float)) {
                        rc = Q4_OCR_ERR_FORMAT; break;
                    }
                    bias = (const float *)bt->data;
                } else if (op->b_idx < -1) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const uint64_t oh64 = ((uint64_t)in0->h + 2ULL * (uint64_t)op->pad_h - (uint64_t)op->kh) / (uint64_t)op->sh + 1ULL;
                const uint64_t ow64 = ((uint64_t)in0->w + 2ULL * (uint64_t)op->pad_w - (uint64_t)op->kw) / (uint64_t)op->sw + 1ULL;
                if (oh64 > 65536ULL || ow64 > 65536ULL ||
                    (uint64_t)op->out_c * oh64 * ow64 > (1ULL << 28)) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const uint32_t oh = (uint32_t)oh64;
                const uint32_t ow = (uint32_t)ow64;
                out.c = op->out_c; out.h = oh; out.w = ow;
                out.data = (float *)malloc((size_t)out.c * oh * ow * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                rc = q4_ocr_conv2d_ex(eng->pool, eng->backend,
                                      in0->data, in0->c, in0->h, in0->w,
                                      wt->data, (wt->dtype == Q4OCR_DTYPE_Q8_ROW),
                                      wt->packed, wt->scales, wt->scales_pad, bias,
                                      op->out_c, op->kh, op->kw, op->sh, op->sw, op->pad_h, op->pad_w,
                                      grp,
                                      (q4_ocr_act_t)op->act, op->act_p0, op->act_p1,
                                      NULL, out.data, NULL, NULL);
                break;
            }
            case Q4OCR_DB_CONV_TRANSPOSE: {
                if (op->w_idx < 0 || (uint32_t)op->w_idx >= eng->n_tensors ||
                    op->out_c == 0u || op->kh == 0u || op->kw == 0u ||
                    op->sh == 0u || op->sw == 0u || in0->h == 0u || in0->w == 0u) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const uint64_t h_num = (uint64_t)(in0->h - 1u) * (uint64_t)op->sh + (uint64_t)op->kh;
                const uint64_t w_num = (uint64_t)(in0->w - 1u) * (uint64_t)op->sw + (uint64_t)op->kw;
                if (h_num <= 2ULL * (uint64_t)op->pad_h || w_num <= 2ULL * (uint64_t)op->pad_w) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const uint64_t oh64 = h_num - 2ULL * (uint64_t)op->pad_h;
                const uint64_t ow64 = w_num - 2ULL * (uint64_t)op->pad_w;
                if (oh64 > 65536ULL || ow64 > 65536ULL ||
                    (uint64_t)op->out_c * oh64 * ow64 > (1ULL << 28)) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const ocr_tensor_view_t *wt = &eng->tensors[op->w_idx];
                const uint64_t w_elem = (wt->dtype == Q4OCR_DTYPE_Q8_ROW) ? 1ULL : (uint64_t)sizeof(float);
                const uint64_t w_need = (uint64_t)in0->c * (uint64_t)op->out_c *
                                        (uint64_t)op->kh * (uint64_t)op->kw * w_elem;
                if (wt->data_bytes < w_need ||
                    (wt->dtype == Q4OCR_DTYPE_Q8_ROW &&
                     (!wt->scales || wt->scale_bytes < (uint64_t)in0->c * sizeof(float)))) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const float *bias = NULL;
                if (op->b_idx >= 0) {
                    if ((uint32_t)op->b_idx >= eng->n_tensors) { rc = Q4_OCR_ERR_FORMAT; break; }
                    const ocr_tensor_view_t *bt = &eng->tensors[op->b_idx];
                    if (bt->dtype != Q4OCR_DTYPE_FP32 ||
                        bt->data_bytes < (uint64_t)op->out_c * sizeof(float)) {
                        rc = Q4_OCR_ERR_FORMAT; break;
                    }
                    bias = (const float *)bt->data;
                } else if (op->b_idx < -1) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const uint32_t oh = (uint32_t)oh64;
                const uint32_t ow = (uint32_t)ow64;
                out.c = op->out_c; out.h = oh; out.w = ow;
                out.data = (float *)malloc((size_t)out.c * oh * ow * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                rc = q4_ocr_conv_transpose2d_ex(eng->pool,
                                                in0->data, in0->c, in0->h, in0->w,
                                                wt->data, (wt->dtype == Q4OCR_DTYPE_Q8_ROW), wt->scales, bias,
                                                op->out_c, op->kh, op->kw, op->sh, op->sw, op->pad_h, op->pad_w,
                                                (q4_ocr_act_t)op->act, op->act_p0, op->act_p1,
                                                out.data, NULL, NULL);
                break;
            }
            case Q4OCR_DB_GAP: {
                out.c = in0->c; out.h = 1u; out.w = 1u;
                out.data = (float *)malloc((size_t)out.c * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                q4_ocr_global_avg_pool_nchw(in0->data, out.data, in0->c, in0->h, in0->w);
                break;
            }
            case Q4OCR_DB_MUL_CH: {
                if (op->n_inputs < 2u || op->in_slots[1] >= hdr->db_num_slots || !slots[op->in_slots[1]].data) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const db_slot_t *a = in0;
                const db_slot_t *b = &slots[op->in_slots[1]];
                if (a->h == 1u && a->w == 1u && (b->h > 1u || b->w > 1u)) {
                    const db_slot_t *tmp = a; a = b; b = tmp;
                }
                if (b->c != a->c || !((b->h == 1u && b->w == 1u) || (b->h == a->h && b->w == a->w))) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                out.c = a->c; out.h = a->h; out.w = a->w;
                const size_t nel = (size_t)out.c * out.h * out.w;
                out.data = (float *)malloc(nel * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                if (b->h == 1u && b->w == 1u) {
                    const size_t sp = (size_t)out.h * out.w;
                    for (uint32_t c = 0u; c < out.c; c++) {
                        const float *sa = a->data + (size_t)c * sp;
                        float       *da = out.data + (size_t)c * sp;
                        const float  sc = b->data[c];
                        size_t i = 0u;
#if defined(__aarch64__)
                        const float32x4_t vs = vdupq_n_f32(sc);
                        for (; i + 8u <= sp; i += 8u) {
                            vst1q_f32(da + i,      vmulq_f32(vld1q_f32(sa + i),      vs));
                            vst1q_f32(da + i + 4u, vmulq_f32(vld1q_f32(sa + i + 4u), vs));
                        }
#endif
                        for (; i < sp; i++) da[i] = sa[i] * sc;
                    }
                } else {
                    size_t i = 0u;
#if defined(__aarch64__)
                    for (; i + 4u <= nel; i += 4u) {
                        vst1q_f32(out.data + i, vmulq_f32(vld1q_f32(a->data + i), vld1q_f32(b->data + i)));
                    }
#endif
                    for (; i < nel; i++) out.data[i] = a->data[i] * b->data[i];
                }
                break;
            }
            case Q4OCR_DB_ADD: {
                if (op->n_inputs < 2u || op->in_slots[1] >= hdr->db_num_slots || !slots[op->in_slots[1]].data) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const db_slot_t *b = &slots[op->in_slots[1]];
                if (b->c != in0->c || b->h != in0->h || b->w != in0->w) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                out.c = in0->c; out.h = in0->h; out.w = in0->w;
                const size_t nel = (size_t)out.c * out.h * out.w;
                out.data = (float *)malloc(nel * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                size_t i = 0u;
#if defined(__aarch64__)
                for (; i + 8u <= nel; i += 8u) {
                    vst1q_f32(out.data + i,      vaddq_f32(vld1q_f32(in0->data + i),      vld1q_f32(b->data + i)));
                    vst1q_f32(out.data + i + 4u, vaddq_f32(vld1q_f32(in0->data + i + 4u), vld1q_f32(b->data + i + 4u)));
                }
#endif
                for (; i < nel; i++) out.data[i] = in0->data[i] + b->data[i];
                break;
            }
            case Q4OCR_DB_RESIZE_NEAREST: {
                const uint32_t sc = op->scale ? op->scale : 2u;
                const uint64_t oh64 = (uint64_t)in0->h * (uint64_t)sc;
                const uint64_t ow64 = (uint64_t)in0->w * (uint64_t)sc;
                if (oh64 == 0ULL || ow64 == 0ULL || oh64 > 65536ULL || ow64 > 65536ULL ||
                    (uint64_t)in0->c * oh64 * ow64 > (1ULL << 28)) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                out.c = in0->c; out.h = (uint32_t)oh64; out.w = (uint32_t)ow64;
                out.data = (float *)malloc((size_t)out.c * out.h * out.w * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                q4_ocr_resize_nearest_2x_nchw(in0->data, out.data, in0->c, in0->h, in0->w, out.h, out.w);
                break;
            }
            case Q4OCR_DB_CONCAT: {
                uint64_t tot_c64 = 0ULL;
                for (uint8_t k = 0u; k < op->n_inputs; k++) {
                    if (op->in_slots[k] >= hdr->db_num_slots || !slots[op->in_slots[k]].data) {
                        rc = Q4_OCR_ERR_FORMAT; break;
                    }
                    const db_slot_t *sk = &slots[op->in_slots[k]];
                    if (sk->h != in0->h || sk->w != in0->w) {
                        rc = Q4_OCR_ERR_FORMAT; break;
                    }
                    tot_c64 += (uint64_t)sk->c;
                }
                if (rc != Q4_OCR_OK) break;
                if (tot_c64 == 0ULL || tot_c64 > 65536ULL ||
                    tot_c64 * (uint64_t)in0->h * (uint64_t)in0->w > (1ULL << 28)) {
                    rc = Q4_OCR_ERR_FORMAT; break;
                }
                const uint32_t tot_c = (uint32_t)tot_c64;
                out.c = tot_c; out.h = in0->h; out.w = in0->w;
                const size_t sp = (size_t)out.h * out.w;
                out.data = (float *)malloc((size_t)tot_c * sp * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                size_t coff = 0u;
                for (uint8_t k = 0u; k < op->n_inputs; k++) {
                    const db_slot_t *s = &slots[op->in_slots[k]];
                    const size_t cnt = (size_t)s->c * sp;
                    memcpy(out.data + coff, s->data, cnt * sizeof(float));
                    coff += cnt;
                }
                break;
            }
            default:
                rc = Q4_OCR_ERR_UNSUP;
                break;
        }
        if (rc != Q4_OCR_OK) { free(out.data); break; }

        free(slots[op->out_slot].data);
        slots[op->out_slot] = out;

        for (uint32_t s = 0u; s < hdr->db_num_slots; s++) {
            if (op->free_mask & (1u << s)) {
                free(slots[s].data);
                slots[s].data = NULL;
                slots[s].c = slots[s].h = slots[s].w = 0u;
            }
        }
    }
    const uint64_t t_db1 = q4_ocr_now_ns();
    eng->prof.db_ms += (double)(t_db1 - t_db0) * 1e-6;

    if (rc == Q4_OCR_OK) {
        const db_slot_t *prob = &slots[hdr->db_output_slot];
        if (!prob->data || prob->h == 0u || prob->w == 0u) {
            rc = Q4_OCR_ERR_FORMAT;
        } else {
            q4_ocr_db_settings_t st;
            st.long_side      = hdr->db_long_side;
            st.threshold      = hdr->db_threshold;
            st.box_threshold  = hdr->db_box_threshold;
            st.unclip_ratio   = hdr->db_unclip_ratio;
            st.min_size       = (float)hdr->db_min_size;
            st.max_candidates = hdr->db_max_candidates;
            rc = q4_ocr_db_boxes_from_map_ex(prob->data, prob->w, prob->h, orig_w, orig_h, &st,
                                             out_boxes, out_n_boxes, out_skew_deg);
            if (rc == Q4_OCR_OK) {
                /* Weak-contour reflected line recovery (waraqa#34) */
                q4_ocr_box_t *weak_b = NULL;
                uint32_t n_weak = 0u;
                if (q4_ocr_db_recover_weak_lines(prob->data, prob->w, prob->h, orig_w, orig_h,
                                                 &st, *out_boxes, *out_n_boxes,
                                                 &weak_b, &n_weak) == Q4_OCR_OK && n_weak > 0u) {
                    const uint32_t tot = *out_n_boxes + n_weak;
                    q4_ocr_box_t *merged = (q4_ocr_box_t *)realloc(*out_boxes, (size_t)tot * sizeof(q4_ocr_box_t));
                    if (merged) {
                        memcpy(merged + *out_n_boxes, weak_b, (size_t)n_weak * sizeof(q4_ocr_box_t));
                        *out_boxes   = merged;
                        *out_n_boxes = tot;
                    }
                }
                free(weak_b);
            }
        }
    }
    eng->prof.db_post_ms += (double)(q4_ocr_now_ns() - t_db1) * 1e-6;

    for (uint32_t s = 0u; s < 32u; s++) free(slots[s].data);
    return rc;
}

static int run_dbnet_detect_ex(q4_ocr_engine_t *eng,
                               const uint8_t *gray, uint32_t w, uint32_t h,
                               q4_ocr_box_t **out_boxes, uint32_t *out_n_boxes,
                               float *out_skew_deg) {
    if (out_boxes)    *out_boxes    = NULL;
    if (out_n_boxes)  *out_n_boxes  = 0u;
    if (out_skew_deg) *out_skew_deg = 0.0f;

    /* Mobile max_image_side = 2200 analysis cap (waraqa#33): downscale oversized
     * camera photos for DBNet layout analysis, mapping boxes back to native (w, h). */
    uint32_t aw = w, ah = h;
    q4_ocr_compute_analysis_dims(w, h, Q4_OCR_MAX_ANALYSIS_SIDE, &aw, &ah);
    if (aw != w || ah != h) {
        uint8_t *an = (uint8_t *)malloc((size_t)aw * ah);
        if (!an) return Q4_OCR_ERR_OOM;
        q4_ocr_resize_u8_area(gray, w, h, an, aw, ah);
        int rc = run_dbnet_raw_ex(eng, an, aw, ah, aw, ah, out_boxes, out_n_boxes, out_skew_deg);
        free(an);
        if (rc == Q4_OCR_OK && *out_n_boxes > 0u) {
            q4_ocr_scale_boxes(*out_boxes, *out_n_boxes,
                               (float)w / (float)aw, (float)h / (float)ah,
                               (float)w, (float)h);
        }
        return rc;
    }

    if (h >= 160u) {
        return run_dbnet_raw_ex(eng, gray, w, h, w, h, out_boxes, out_n_boxes, out_skew_deg);
    }
    const uint32_t M  = 8u;
    const uint32_t pw = w + 2u * M;
    const uint32_t ph = h + 2u * M;
    uint8_t *pad = (uint8_t *)malloc((size_t)pw * ph);
    if (!pad) return Q4_OCR_ERR_OOM;
    for (uint32_t y = 0u; y < ph; y++) {
        uint32_t sy = (y < M) ? 0u : ((y - M >= h) ? (h - 1u) : (y - M));
        for (uint32_t x = 0u; x < pw; x++) {
            uint32_t sx = (x < M) ? 0u : ((x - M >= w) ? (w - 1u) : (x - M));
            pad[(size_t)y * pw + x] = gray[(size_t)sy * w + sx];
        }
    }
    float scale = 160.0f / (float)ph;
    if (scale < 1.0f) scale = 1.0f;
    if (scale > 4.0f) scale = 4.0f;
    const uint32_t bw = (uint32_t)lrintf((float)pw * scale);
    const uint32_t bh = (uint32_t)lrintf((float)ph * scale);
    uint8_t *big = (uint8_t *)malloc((size_t)bw * bh);
    if (!big) { free(pad); return Q4_OCR_ERR_OOM; }
    q4_ocr_resize_u8_cubic(pad, pw, ph, big, bw, bh);
    free(pad);

    q4_ocr_box_t *raw_b = NULL;
    uint32_t raw_n = 0u;
    int rc = run_dbnet_raw_ex(eng, big, bw, bh, bw, bh, &raw_b, &raw_n, out_skew_deg);
    free(big);
    if (rc != Q4_OCR_OK) return rc;

    const float sx = (float)bw / (float)pw;
    const float sy = (float)bh / (float)ph;
    uint32_t keep = 0u;
    for (uint32_t i = 0u; i < raw_n; i++) {
        float x0 = raw_b[i].x0 / sx - (float)M; if (x0 < 0.0f) x0 = 0.0f;
        float y0 = raw_b[i].y0 / sy - (float)M; if (y0 < 0.0f) y0 = 0.0f;
        float x1 = raw_b[i].x1 / sx - (float)M; if (x1 > (float)w) x1 = (float)w;
        float y1 = raw_b[i].y1 / sy - (float)M; if (y1 > (float)h) y1 = (float)h;
        if (x1 - x0 >= 2.0f && y1 - y0 >= 2.0f) {
            raw_b[keep++] = (q4_ocr_box_t){ x0, y0, x1, y1 };
        }
    }
    *out_boxes   = raw_b;
    *out_n_boxes = keep;
    return Q4_OCR_OK;
}

/* =========================================================================
 * 3. Waraqa v1 Batched Reader (Fused Stem + Pre-Packed 6L Transformer + MHA)
 * ========================================================================= */

static int run_linear_ex(q4_ocr_engine_t *eng,
                         const ocr_tensor_view_t *w,
                         const ocr_tensor_view_t *b,
                         const float *X, float *Y,
                         uint32_t M,
                         q4_ocr_act_t act, bool add_to_c,
                         int8_t *a_scratch, size_t a_scratch_bytes,
                         float *asc_scratch, uint32_t asc_scratch_cap) {
    const uint32_t N = w->shape[0];
    const uint32_t K = w->shape[1];
    const float *bias = b ? (const float *)b->data : NULL;
    if (w->dtype == Q4OCR_DTYPE_Q8_ROW) {
        return q4_ocr_gemm_i8_f32_ex(eng->pool, eng->backend, X,
                                     (const int8_t *)w->data, w->packed,
                                     w->scales, w->scales_pad, bias,
                                     Y, M, N, K, N, act, add_to_c,
                                     a_scratch, a_scratch_bytes,
                                     asc_scratch, asc_scratch_cap);
    }
    if (add_to_c) {
        const size_t nel = (size_t)M * (size_t)N;
        float *tmp = (float *)malloc(nel * sizeof(float));
        if (!tmp) return Q4_OCR_ERR_OOM;
        q4_ocr_gemm_f32(eng->pool, X, (const float *)w->data, bias, tmp, M, N, K, N);
        if (act != Q4_OCR_ACT_NONE) q4_ocr_apply_act_par(eng->pool, tmp, nel, act, 0.0f, 0.0f);
        for (size_t i = 0u; i < nel; i++) Y[i] += tmp[i];
        free(tmp);
        return Q4_OCR_OK;
    }
    q4_ocr_gemm_f32(eng->pool, X, (const float *)w->data, bias, Y, M, N, K, N);
    if (act != Q4_OCR_ACT_NONE) q4_ocr_apply_act_par(eng->pool, Y, (size_t)M * N, act, 0.0f, 0.0f);
    return Q4_OCR_OK;
}

static int run_stem_conv_fused(q4_ocr_engine_t *eng,
                               int stem_idx,
                               const float *in, uint32_t C_in, uint32_t H, uint32_t W,
                               uint32_t sh, uint32_t sw,
                               q4_ocr_act_t act, const float *res_add,
                               float *out) {
    const ocr_tensor_view_t *w = &eng->stem_w[stem_idx];
    const ocr_tensor_view_t *b = &eng->stem_b[stem_idx];
    return q4_ocr_conv2d_ex(eng->pool, eng->backend, in, C_in, H, W,
                            w->data, (w->dtype == Q4OCR_DTYPE_Q8_ROW),
                            w->packed, w->scales, w->scales_pad, (const float *)b->data,
                            w->shape[0], 3u, 3u, sh, sw, 1u, 1u, 1u,
                            act, 0.0f, 0.0f, res_add, out, NULL, NULL);
}

static int run_reader_stem_one(q4_ocr_engine_t *eng,
                               const float *ink_hw, uint32_t H, uint32_t W_pad,
                               float *bA, float *bB,
                               float *out_tc1024) {
    const uint32_t h1 = H / 2u, w1 = W_pad / 2u; /* 32 x W/2 */
    const uint32_t h2 = H / 4u, w2 = W_pad / 4u; /* 16 x W/4 */
    const uint32_t h3 = H / 8u, w3 = W_pad / 4u; /*  8 x W/4 */

    int rc = Q4_OCR_OK;
    /* stem.0: 1->32 s=(2,2) + fused GELU */
    rc = run_stem_conv_fused(eng, 0, ink_hw, 1u, H, W_pad, 2u, 2u, Q4_OCR_ACT_GELU, NULL, bA);
    /* stem.3: 32->64 s=(1,1) + fused GELU */
    if (rc == Q4_OCR_OK) rc = run_stem_conv_fused(eng, 1, bA, 32u, h1, w1, 1u, 1u, Q4_OCR_ACT_GELU, NULL, bB);
    /* stem.6: 64->96 s=(2,2) + fused GELU */
    if (rc == Q4_OCR_OK) rc = run_stem_conv_fused(eng, 2, bB, 64u, h1, w1, 2u, 2u, Q4_OCR_ACT_GELU, NULL, bA);
    /* Res(96): stem.9.a0 (+GELU) -> stem.9.a3 (+bA +GELU in-place into bA!) */
    if (rc == Q4_OCR_OK) rc = run_stem_conv_fused(eng, 3, bA, 96u, h2, w2, 1u, 1u, Q4_OCR_ACT_GELU, NULL, bB);
    if (rc == Q4_OCR_OK) rc = run_stem_conv_fused(eng, 4, bB, 96u, h2, w2, 1u, 1u, Q4_OCR_ACT_GELU, bA,   bA);
    /* stem.10: 96->128 s=(2,1) + fused GELU */
    if (rc == Q4_OCR_OK) rc = run_stem_conv_fused(eng, 5, bA, 96u, h2, w2, 2u, 1u, Q4_OCR_ACT_GELU, NULL, bB);
    /* Res(128): stem.13.a0 (+GELU) -> stem.13.a3 (+bB +GELU in-place into bB!) */
    if (rc == Q4_OCR_OK) rc = run_stem_conv_fused(eng, 6, bB, 128u, h3, w3, 1u, 1u, Q4_OCR_ACT_GELU, NULL, bA);
    if (rc == Q4_OCR_OK) rc = run_stem_conv_fused(eng, 7, bA, 128u, h3, w3, 1u, 1u, Q4_OCR_ACT_GELU, bB,   bB);

    if (rc == Q4_OCR_OK) {
        /* Permute [128, h3, w3] -> [w3, 128*h3] exact match to f.permute(0,3,1,2).reshape(b,t,c*h) */
        const uint32_t fdim = 128u * h3;
        for (uint32_t t = 0u; t < w3; t++) {
            float *dst = out_tc1024 + (size_t)t * fdim;
            for (uint32_t c = 0u; c < 128u; c++) {
                const float *src_c = bB + (size_t)c * h3 * w3;
                for (uint32_t y = 0u; y < h3; y++) {
                    dst[(size_t)c * h3 + y] = src_c[(size_t)y * w3 + t];
                }
            }
        }
    }
    return rc;
}

/* --- Contiguous NEON Multi-Head Attention with Dynamic (b, h, q_blk) Work-Stealing --- */

typedef struct ocr_pack_kv_job {
    const float    *qkv;      /* [B, T, 3*D] */
    float          *K_heads;  /* [B*nh, T, hd] */
    float          *V_heads;  /* [B*nh, T, hd] */
    const uint32_t *valid;
    uint32_t        B, T, D, n_heads, hd;
} ocr_pack_kv_job_t;

static void ocr_pack_kv_dyn_worker(void *arg, uint32_t bh) {
    const ocr_pack_kv_job_t *j = (const ocr_pack_kv_job_t *)arg;
    const uint32_t b     = bh / j->n_heads;
    const uint32_t h     = bh % j->n_heads;
    const uint32_t vl    = j->valid[b];
    const uint32_t h_off = h * j->hd;
    const float   *qkv_b = j->qkv + (size_t)b * j->T * 3u * j->D;
    float         *kh    = j->K_heads + (size_t)bh * j->T * j->hd;
    float         *vh    = j->V_heads + (size_t)bh * j->T * j->hd;
    const size_t   hd_b  = (size_t)j->hd * sizeof(float);

    for (uint32_t t = 0u; t < vl; t++) {
        const float *row = qkv_b + (size_t)t * 3u * j->D;
        memcpy(kh + (size_t)t * j->hd, row + j->D      + h_off, hd_b);
        memcpy(vh + (size_t)t * j->hd, row + 2u * j->D + h_off, hd_b);
    }
}

typedef struct ocr_mha_dyn_job {
    const float    *qkv;
    const float    *K_heads;
    const float    *V_heads;
    float          *out;
    const uint32_t *valid;
    uint32_t        B, T, D, n_heads, hd;
    uint32_t        q_blk, q_groups;
} ocr_mha_dyn_job_t;

static void ocr_mha_dyn_worker(void *arg, uint32_t task_idx) {
    const ocr_mha_dyn_job_t *j = (const ocr_mha_dyn_job_t *)arg;
    const uint32_t bh  = task_idx / j->q_groups;
    const uint32_t qg  = task_idx % j->q_groups;
    const uint32_t b   = bh / j->n_heads;
    const uint32_t h   = bh % j->n_heads;
    const uint32_t tq0 = qg * j->q_blk;
    uint32_t       tq1 = tq0 + j->q_blk;
    if (tq1 > j->T) tq1 = j->T;
    if (tq0 >= tq1) return;

    const uint32_t T = j->T, D = j->D, hd = j->hd;
    const uint32_t vl = j->valid[b];
    const float scale = 1.0f / sqrtf((float)hd);
    const float *qkv_b = j->qkv + (size_t)b * T * 3u * D;
    const float *kh    = j->K_heads + (size_t)bh * T * hd;
    const float *vh    = j->V_heads + (size_t)bh * T * hd;
    float       *out_b = j->out + (size_t)b * T * D;
    const uint32_t h_off = h * hd;

    float scores_stack[1024];
    float *scores = (vl <= 1024u) ? scores_stack : (float *)malloc((size_t)vl * sizeof(float));
    if (!scores) return;

    for (uint32_t tq = tq0; tq < tq1; tq++) {
        const float *q = qkv_b + (size_t)tq * 3u * D + h_off;
        float mx = -1e30f;

        uint32_t tk = 0u;
#if defined(__aarch64__)
        for (; tk + 4u <= vl; tk += 4u) {
            const float *k0 = kh + (size_t)(tk + 0u) * hd;
            const float *k1 = kh + (size_t)(tk + 1u) * hd;
            const float *k2 = kh + (size_t)(tk + 2u) * hd;
            const float *k3 = kh + (size_t)(tk + 3u) * hd;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            uint32_t d = 0u;
            for (; d + 4u <= hd; d += 4u) {
                const float32x4_t qv = vld1q_f32(q + d);
                a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + d));
                a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + d));
                a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + d));
                a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + d));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (; d < hd; d++) {
                s0 += q[d] * k0[d]; s1 += q[d] * k1[d]; s2 += q[d] * k2[d]; s3 += q[d] * k3[d];
            }
            s0 *= scale; s1 *= scale; s2 *= scale; s3 *= scale;
            scores[tk + 0u] = s0; scores[tk + 1u] = s1; scores[tk + 2u] = s2; scores[tk + 3u] = s3;
            if (s0 > mx) mx = s0;
            if (s1 > mx) mx = s1;
            if (s2 > mx) mx = s2;
            if (s3 > mx) mx = s3;
        }
#endif
        for (; tk < vl; tk++) {
            const float *k = kh + (size_t)tk * hd;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < hd; d++) dot += q[d] * k[d];
            dot *= scale;
            scores[tk] = dot;
            if (dot > mx) mx = dot;
        }

        for (uint32_t i = 0u; i < vl; i++) scores[i] -= mx;
        q4_ocr_fast_exp_vec(scores, scores, vl);
        float sum = 0.0f;
        uint32_t i = 0u;
#if defined(__aarch64__)
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (; i + 4u <= vl; i += 4u) vsum = vaddq_f32(vsum, vld1q_f32(scores + i));
        sum = vaddvq_f32(vsum);
#endif
        for (; i < vl; i++) sum += scores[i];
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        float *dst = out_b + (size_t)tq * D + h_off;
#if defined(__aarch64__)
        if (hd == 64u) {
            float32x4_t acc[16];
            for (int r = 0; r < 16; r++) acc[r] = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < vl; k++) {
                const float32x4_t wv = vdupq_n_f32(scores[k] * inv);
                const float *vv = vh + (size_t)k * 64u;
                for (int r = 0; r < 16; r++) {
                    acc[r] = vfmaq_f32(acc[r], wv, vld1q_f32(vv + (size_t)r * 4u));
                }
            }
            for (int r = 0; r < 16; r++) vst1q_f32(dst + (size_t)r * 4u, acc[r]);
            continue;
        }
#endif
        memset(dst, 0, (size_t)hd * sizeof(float));
        for (uint32_t k = 0u; k < vl; k++) {
            const float wv = scores[k] * inv;
            const float *vv = vh + (size_t)k * hd;
            uint32_t d = 0u;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(wv);
            for (; d + 4u <= hd; d += 4u) {
                vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vw, vld1q_f32(vv + d)));
            }
#endif
            for (; d < hd; d++) dst[d] += wv * vv[d];
        }
    }
    if (scores != scores_stack) free(scores);
}

static char *trim_ascii_ws_dup(const char *s) {
    if (!s) {
        char *e = (char *)calloc(1u, 1u);
        return e;
    }
    const char *p = s;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    size_t len = strlen(p);
    while (len > 0u && (p[len - 1u] == ' ' || p[len - 1u] == '\t' ||
                        p[len - 1u] == '\r' || p[len - 1u] == '\n')) {
        len--;
    }
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    memcpy(out, p, len);
    out[len] = '\0';
    return out;
}

static int ctc_decode_one(const q4_ocr_engine_t *eng,
                          const float *logits, uint32_t valid_len,
                          char **out_logical, char **out_visual, float *out_conf) {
    const uint32_t C = eng->hdr.n_classes;
    size_t vis_cap = (size_t)valid_len * 4u + 16u;
    char  *vis     = (char *)malloc(vis_cap);
    float *confs   = (float *)malloc((size_t)(valid_len + 1u) * sizeof(float));
    if (!vis || !confs) { free(vis); free(confs); return Q4_OCR_ERR_OOM; }

    size_t   vpos   = 0u;
    uint32_t n_conf = 0u;
    uint32_t prev   = 0u;

    for (uint32_t t = 0u; t < valid_len; t++) {
        const float *row = logits + (size_t)t * C;
        uint32_t best_k = 0u;
        float    mx     = row[0];
        for (uint32_t k = 1u; k < C; k++) {
            if (row[k] > mx) { mx = row[k]; best_k = k; }
        }
        float sum = 0.0f;
        for (uint32_t k = 0u; k < C; k++) sum += expf(row[k] - mx);
        const float peak_prob = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        if (best_k != 0u && best_k != prev) {
            const char *tok = (best_k - 1u < eng->n_alphabet) ? eng->alphabet[best_k - 1u] : "";
            const size_t tlen = strlen(tok);
            if (vpos + tlen + 1u > vis_cap) {
                vis_cap = (vis_cap + tlen + 64u) * 2u;
                char *nv = (char *)realloc(vis, vis_cap);
                if (!nv) { free(vis); free(confs); return Q4_OCR_ERR_OOM; }
                vis = nv;
            }
            memcpy(vis + vpos, tok, tlen);
            vpos += tlen;
            confs[n_conf++] = peak_prob;
        } else if (best_k != 0u && n_conf > 0u) {
            if (peak_prob > confs[n_conf - 1u]) confs[n_conf - 1u] = peak_prob;
        }
        prev = best_k;
    }
    vis[vpos] = '\0';

    double csum = 0.0;
    float  min_conf = 1.0f;
    for (uint32_t i = 0u; i < n_conf; i++) {
        csum += (double)confs[i];
        if (confs[i] < min_conf) min_conf = confs[i];
    }
    float final_conf = (n_conf > 0u) ? (float)(csum / (double)n_conf) : 0.0f;
    free(confs);

    /* Opt-in Phase-2 CharLM6 CTC prefix beam search shallow fusion (STRICTLY default OFF!).
     * When eng->opts.enable_charlm == false (default), the greedy path above is 100% bit-identical. */
    if (eng->opts.enable_charlm && eng->charlm &&
        valid_len > 0u && valid_len <= Q4_OCR_CHARLM6_MAX_SEQ_LEN) {
        const bool gate_active = (eng->opts.charlm_conf_mean_thr > 0.0f &&
                                  eng->opts.charlm_conf_mean_thr < 1.0f);
        const bool need_beam   = !gate_active ||
                                 (n_conf == 0u) ||
                                 (final_conf < eng->opts.charlm_conf_mean_thr) ||
                                 (min_conf   < eng->opts.charlm_conf_min_thr);
        if (need_beam) {
            uint16_t *beam_ids = (uint16_t *)malloc((size_t)valid_len * sizeof(uint16_t));
            if (!beam_ids) {
                free(vis);
                return Q4_OCR_ERR_OOM;
            }
            q4_ocr_beam_params_t bp;
            bp.alpha      = eng->opts.charlm_alpha;
            bp.beta       = eng->opts.charlm_beta;
            bp.beam_width = eng->opts.charlm_beam_width;
            bp.top_k      = eng->opts.charlm_top_k;

            uint32_t beam_len  = 0u;
            float    beam_conf = 0.0f;
            if (q4_ocr_ctc_beam_search_charlm6(logits, valid_len, C, eng->charlm, &bp,
                                               beam_ids, valid_len, &beam_len, &beam_conf,
                                               NULL) == Q4_OCR_OK &&
                beam_len <= valid_len) {
                size_t bpos = 0u;
                bool   oom  = false;
                for (uint32_t i = 0u; i < beam_len; i++) {
                    const uint32_t cid = (uint32_t)beam_ids[i];
                    const char *tok = (cid > 0u && cid - 1u < eng->n_alphabet)
                                    ? eng->alphabet[cid - 1u] : "";
                    const size_t tlen = strlen(tok);
                    if (bpos + tlen + 1u > vis_cap) {
                        vis_cap = (vis_cap + tlen + 64u) * 2u;
                        char *nv = (char *)realloc(vis, vis_cap);
                        if (!nv) { oom = true; break; }
                        vis = nv;
                    }
                    memcpy(vis + bpos, tok, tlen);
                    bpos += tlen;
                }
                if (oom) {
                    free(beam_ids);
                    free(vis);
                    return Q4_OCR_ERR_OOM;
                }
                vis[bpos]  = '\0';
                final_conf = beam_conf;
            }
            free(beam_ids);
        }
    }

    char *vis_trim = trim_ascii_ws_dup(vis);
    free(vis);
    if (!vis_trim) return Q4_OCR_ERR_OOM;

    char *log_raw  = q4_ocr_bidi_logical_from_visual(vis_trim);
    char *log_trim = trim_ascii_ws_dup(log_raw ? log_raw : vis_trim);
    free(log_raw);
    if (log_trim) q4_ocr_normalize_arabic_decimals(log_trim);
    if (log_trim && eng->opts.normalize_uthmani) {
        char *norm_u = q4_ocr_normalize_uthmani_to_imlai(log_trim);
        if (norm_u) {
            free(log_trim);
            log_trim = norm_u;
        }
    }

    *out_visual  = vis_trim;
    *out_logical = log_trim ? log_trim : trim_ascii_ws_dup("");
    *out_conf    = final_conf;
    return Q4_OCR_OK;
}

static int run_reader_batch(q4_ocr_engine_t *eng,
                            const float *const *inks,
                            const uint32_t *widths,
                            uint32_t B,
                            q4_ocr_line_result_t *out_lines) {
    if (B == 0u) return Q4_OCR_OK;
    const uint32_t H    = eng->hdr.line_height;
    const uint32_t D    = eng->hdr.d_model;
    const uint32_t FFN  = eng->hdr.ffn_dim;
    const uint32_t Ccls = eng->hdr.n_classes;
    const uint32_t nh   = eng->hdr.n_heads;
    const uint32_t hd   = D / nh;
    const uint32_t fdim = 128u * (H / 8u);

    uint32_t max_w = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        if (widths[b] > max_w) max_w = widths[b];
    }
    const uint32_t W_pad = ((max_w + eng->hdr.pad_right + 3u) / 4u) * 4u;
    const uint32_t T     = W_pad / 4u;
    const uint32_t BT    = B * T;
    const uint32_t BT8   = (BT + 7u) & ~7u;
    const uint32_t max_k = (FFN > fdim) ? FFN : fdim;
    const size_t   a_scr_bytes = (size_t)BT8 * ((max_k + 7u) & ~7u);

    const uint32_t h1 = H / 2u, w1 = W_pad / 2u;
    const uint32_t h2 = H / 4u, w2 = W_pad / 4u;
    const size_t   stem_buf_sz = ((size_t)64u * h1 * w1 > (size_t)96u * h2 * w2)
                               ? ((size_t)64u * h1 * w1) : ((size_t)96u * h2 * w2);

    uint32_t *valid_lens = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    float    *pad_img    = (float *)malloc((size_t)H * W_pad * sizeof(float));
    float    *stem_bA    = (float *)malloc(stem_buf_sz * sizeof(float));
    float    *stem_bB    = (float *)malloc(stem_buf_sz * sizeof(float));
    float    *stem_feat  = (float *)malloc((size_t)BT * fdim * sizeof(float));
    if (!valid_lens || !pad_img || !stem_bA || !stem_bB || !stem_feat) {
        free(valid_lens); free(pad_img); free(stem_bA); free(stem_bB); free(stem_feat);
        return Q4_OCR_ERR_OOM;
    }

    const uint64_t ts0 = q4_ocr_now_ns();
    int rc = Q4_OCR_OK;
    for (uint32_t b = 0u; b < B && rc == Q4_OCR_OK; b++) {
        uint32_t vl = (widths[b] + 3u) / 4u;
        if (vl > T) vl = T;
        if (vl == 0u) vl = 1u;
        valid_lens[b] = vl;

        memset(pad_img, 0, (size_t)H * W_pad * sizeof(float));
        for (uint32_t y = 0u; y < H; y++) {
            memcpy(pad_img + (size_t)y * W_pad, inks[b] + (size_t)y * widths[b],
                   (size_t)widths[b] * sizeof(float));
        }
        rc = run_reader_stem_one(eng, pad_img, H, W_pad, stem_bA, stem_bB,
                                 stem_feat + (size_t)b * T * fdim);
    }
    eng->prof.stem_ms += (double)(q4_ocr_now_ns() - ts0) * 1e-6;
    free(pad_img);
    free(stem_bA);
    free(stem_bB);
    if (rc != Q4_OCR_OK) { free(valid_lens); free(stem_feat); return rc; }

    const uint64_t tx0 = q4_ocr_now_ns();
    float  *z        = (float *)malloc((size_t)BT * D * sizeof(float));
    float  *z_tmp    = (float *)malloc((size_t)BT * D * sizeof(float));
    float  *qkv      = (float *)malloc((size_t)BT * 3u * D * sizeof(float));
    float  *kv_pack  = (float *)malloc((size_t)2u * BT * D * sizeof(float));
    float  *ff       = (float *)malloc((size_t)BT * FFN * sizeof(float));
    float  *logits   = (float *)malloc((size_t)BT * Ccls * sizeof(float));
    int8_t *a_scr    = (int8_t *)malloc(a_scr_bytes);
    float  *asc_scr  = (float *)malloc((size_t)BT8 * sizeof(float));
    if (!z || !z_tmp || !qkv || !kv_pack || !ff || !logits || !a_scr || !asc_scr) {
        free(valid_lens); free(stem_feat); free(z); free(z_tmp); free(qkv);
        free(kv_pack); free(ff); free(logits); free(a_scr); free(asc_scr);
        return Q4_OCR_ERR_OOM;
    }

    /* proj: [BT, 1024] -> [BT, D] */
    rc = run_linear_ex(eng, &eng->proj_w, &eng->proj_b, stem_feat, z_tmp, BT,
                       Q4_OCR_ACT_NONE, false, a_scr, a_scr_bytes, asc_scr, BT8);
    free(stem_feat);
    stem_feat = NULL;

    /* pos: contiguous NEON depthwise Conv1d(k=9, pad=4) + residual per line b */
    if (rc == Q4_OCR_OK) {
        const float *pb = (const float *)eng->pos_b.data;
        for (uint32_t b = 0u; b < B; b++) {
            q4_ocr_dw_conv1d_k9_add_fast(eng->pool,
                                         z_tmp + (size_t)b * T * D,
                                         eng->pos_w_9c, pb,
                                         z + (size_t)b * T * D, T, D);
        }
    }

    float *K_heads = kv_pack;
    float *V_heads = kv_pack + (size_t)BT * D;

    /* 6-Layer Pre-LN Transformer Encoder (pre-packed Q8, fused GELU & residual add, NEON MHA) */
    for (uint32_t l = 0u; l < eng->n_layers && rc == Q4_OCR_OK; l++) {
        const ocr_enc_layer_views_t *el = &eng->enc[l];

        q4_ocr_layernorm_rows_par(eng->pool, z,
                                  (const float *)el->norm1_w.data, (const float *)el->norm1_b.data,
                                  z_tmp, BT, D, eng->hdr.ln_eps);
        rc = run_linear_ex(eng, &el->in_proj_w, &el->in_proj_b, z_tmp, qkv, BT,
                           Q4_OCR_ACT_NONE, false, a_scr, a_scr_bytes, asc_scr, BT8);
        if (rc != Q4_OCR_OK) break;

        ocr_pack_kv_job_t pkj = { qkv, K_heads, V_heads, valid_lens, B, T, D, nh, hd };
        q4_ocr_tpool_run_dyn(eng->pool, B * nh, ocr_pack_kv_dyn_worker, &pkj);

        const uint32_t q_blk    = (T >= 64u) ? 32u : T;
        const uint32_t q_groups = (T + q_blk - 1u) / q_blk;
        ocr_mha_dyn_job_t mj = { qkv, K_heads, V_heads, z_tmp, valid_lens, B, T, D, nh, hd, q_blk, q_groups };
        q4_ocr_tpool_run_dyn(eng->pool, B * nh * q_groups, ocr_mha_dyn_worker, &mj);

        /* Fused residual add: z += out_proj(z_tmp) */
        rc = run_linear_ex(eng, &el->out_proj_w, &el->out_proj_b, z_tmp, z, BT,
                           Q4_OCR_ACT_NONE, true, a_scr, a_scr_bytes, asc_scr, BT8);
        if (rc != Q4_OCR_OK) break;

        q4_ocr_layernorm_rows_par(eng->pool, z,
                                  (const float *)el->norm2_w.data, (const float *)el->norm2_b.data,
                                  z_tmp, BT, D, eng->hdr.ln_eps);
        /* Fused GELU inside lin1 GEMM! */
        rc = run_linear_ex(eng, &el->lin1_w, &el->lin1_b, z_tmp, ff, BT,
                           Q4_OCR_ACT_GELU, false, a_scr, a_scr_bytes, asc_scr, BT8);
        if (rc != Q4_OCR_OK) break;
        /* Fused residual add: z += lin2(ff) */
        rc = run_linear_ex(eng, &el->lin2_w, &el->lin2_b, ff, z, BT,
                           Q4_OCR_ACT_NONE, true, a_scr, a_scr_bytes, asc_scr, BT8);
        if (rc != Q4_OCR_OK) break;
    }

    /* Final LayerNorm + CTC Head */
    if (rc == Q4_OCR_OK) {
        q4_ocr_layernorm_rows_par(eng->pool, z,
                                  (const float *)eng->norm_w.data, (const float *)eng->norm_b.data,
                                  z_tmp, BT, D, eng->hdr.ln_eps);
        rc = run_linear_ex(eng, &eng->head_w, &eng->head_b, z_tmp, logits, BT,
                           Q4_OCR_ACT_NONE, false, a_scr, a_scr_bytes, asc_scr, BT8);
    }

    if (rc == Q4_OCR_OK) {
        for (uint32_t b = 0u; b < B; b++) {
            rc = ctc_decode_one(eng, logits + (size_t)b * T * Ccls, valid_lens[b],
                                &out_lines[b].text, &out_lines[b].visual, &out_lines[b].conf);
            if (rc != Q4_OCR_OK) break;
        }
    }
    eng->prof.xformer_ms += (double)(q4_ocr_now_ns() - tx0) * 1e-6;

    free(valid_lens);
    free(z);
    free(z_tmp);
    free(qkv);
    free(kv_pack);
    free(ff);
    free(logits);
    free(a_scr);
    free(asc_scr);
    return rc;
}

/* CPU-only Reader path over a caller-selected subset of lines */
static int recognize_ink_lines_cpu_subset(q4_ocr_engine_t *eng,
                                          float *const *inks,
                                          const uint32_t *widths,
                                          const uint32_t *ids,
                                          uint32_t count,
                                          q4_ocr_line_result_t *out_lines) {
    if (count == 0u) return Q4_OCR_OK;
    const float *b_inks[8];
    uint32_t     b_widths[8];
    q4_ocr_line_result_t b_res[8];
    int rc = Q4_OCR_OK;

    uint32_t pos = 0u;
    while (pos < count && rc == Q4_OCR_OK) {
        uint32_t end = pos + 1u;
        while (end < count && (end - pos) < 8u) {
            const uint32_t cnt   = end - pos + 1u;
            const uint32_t pad_w = ((widths[ids[end]] + eng->hdr.pad_right + 3u) / 4u) * 4u;
            const uint32_t tok_b = cnt * (pad_w / 4u);
            if (tok_b > 1600u) break;
            end++;
        }
        const uint32_t B = end - pos;
        memset(b_res, 0, sizeof(b_res));
        for (uint32_t k = 0u; k < B; k++) {
            b_inks[k]   = inks[ids[pos + k]];
            b_widths[k] = widths[ids[pos + k]];
        }
        rc = run_reader_batch(eng, b_inks, b_widths, B, b_res);
        if (rc == Q4_OCR_OK) {
            for (uint32_t k = 0u; k < B; k++) {
                const uint32_t orig_i = ids[pos + k];
                out_lines[orig_i].text   = b_res[k].text;
                out_lines[orig_i].visual = b_res[k].visual;
                out_lines[orig_i].conf   = b_res[k].conf;
            }
        } else {
            for (uint32_t k = 0u; k < B; k++) q4_ocr_line_result_free(&b_res[k]);
        }
        pos = end;
    }
    return rc;
}

static void fill_dsp_tensor(const ocr_tensor_view_t *v, q4_ocr_dsp_tensor_t *out) {
    out->data   = v->data;
    out->scales = v->scales;
    out->is_q8  = (v->dtype == Q4OCR_DTYPE_Q8_ROW);
    out->n_rows = v->shape[0];
    out->k_cols = v->shape[1];
}

/* Recognize ink lines: auto-route to Hexagon HMX when DSP is available &
 * n_lines >= dsp_min_lines, with width-bucketing and fail-closed CPU fallback. */
static int recognize_ink_lines(q4_ocr_engine_t *eng,
                               float *const *inks,
                               const uint32_t *widths,
                               uint32_t n_lines,
                               q4_ocr_line_result_t *out_lines) {
    if (n_lines == 0u) return Q4_OCR_OK;

    const bool want_dsp =
        (eng->opts.dsp_mode == Q4_OCR_DSP_ON) ||
        (eng->opts.dsp_mode == Q4_OCR_DSP_AUTO && n_lines >= eng->opts.dsp_min_lines);

    if (want_dsp && eng->dsp && eng->n_layers > 0u && eng->n_layers <= 16u &&
        eng->stem_w[0].dtype == Q4OCR_DTYPE_FP32) {
        q4_ocr_dsp_enc_layer_t enc_views[16];
        q4_ocr_dsp_model_view_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.line_height = eng->hdr.line_height;
        mv.d_model     = eng->hdr.d_model;
        mv.n_heads     = eng->hdr.n_heads;
        mv.n_layers    = eng->n_layers;
        mv.ffn_dim     = eng->hdr.ffn_dim;
        mv.n_classes   = eng->hdr.n_classes;
        mv.ln_eps      = eng->hdr.ln_eps;
        mv.stem_c[0]   = eng->stem_w[0].shape[0];
        mv.stem0_w     = (const float *)eng->stem_w[0].data;
        mv.stem0_b     = (const float *)eng->stem_b[0].data;
        bool stem_q8_ok = true;
        for (uint32_t i = 1u; i < 8u; i++) {
            if (eng->stem_w[i].dtype != Q4OCR_DTYPE_Q8_ROW) { stem_q8_ok = false; break; }
            mv.stem_c[i]    = eng->stem_w[i].shape[0];
            mv.stem_q_w[i]  = (const int8_t *)eng->stem_w[i].data;
            mv.stem_q_sc[i] = eng->stem_w[i].scales;
            mv.stem_q_b[i]  = (const float *)eng->stem_b[i].data;
        }
        fill_dsp_tensor(&eng->proj_w, &mv.proj_w);
        mv.proj_b   = (const float *)eng->proj_b.data;
        mv.pos_w_9c = eng->pos_w_9c;
        mv.pos_b    = (const float *)eng->pos_b.data;
        for (uint32_t l = 0u; l < eng->n_layers; l++) {
            enc_views[l].norm1_w = (const float *)eng->enc[l].norm1_w.data;
            enc_views[l].norm1_b = (const float *)eng->enc[l].norm1_b.data;
            enc_views[l].norm2_w = (const float *)eng->enc[l].norm2_w.data;
            enc_views[l].norm2_b = (const float *)eng->enc[l].norm2_b.data;
            fill_dsp_tensor(&eng->enc[l].in_proj_w,  &enc_views[l].in_proj_w);
            enc_views[l].in_proj_b  = (const float *)eng->enc[l].in_proj_b.data;
            fill_dsp_tensor(&eng->enc[l].out_proj_w, &enc_views[l].out_proj_w);
            enc_views[l].out_proj_b = (const float *)eng->enc[l].out_proj_b.data;
            fill_dsp_tensor(&eng->enc[l].lin1_w,     &enc_views[l].lin1_w);
            enc_views[l].lin1_b     = (const float *)eng->enc[l].lin1_b.data;
            fill_dsp_tensor(&eng->enc[l].lin2_w,     &enc_views[l].lin2_w);
            enc_views[l].lin2_b     = (const float *)eng->enc[l].lin2_b.data;
        }
        mv.layers = enc_views;
        mv.norm_w = (const float *)eng->norm_w.data;
        mv.norm_b = (const float *)eng->norm_b.data;
        fill_dsp_tensor(&eng->head_w, &mv.head_w);
        mv.head_b = (const float *)eng->head_b.data;

        if (stem_q8_ok && q4_ocr_dsp_prepare(eng->dsp, &mv)) {
            uint32_t *order = (uint32_t *)malloc((size_t)n_lines * sizeof(uint32_t));
            q4_ocr_width_bucket_t *buckets =
                (q4_ocr_width_bucket_t *)malloc((size_t)n_lines * sizeof(*buckets));
            uint32_t *vlens = (uint32_t *)malloc((size_t)n_lines * sizeof(uint32_t));
            if (!order || !buckets || !vlens) {
                free(order); free(buckets); free(vlens);
                return Q4_OCR_ERR_OOM;
            }

            const uint32_t nb = q4_ocr_plan_width_buckets(
                widths, n_lines, eng->hdr.pad_right,
                eng->hdr.line_height, eng->hdr.d_model, eng->hdr.ffn_dim,
                mv.stem_c, Q4_OCR_DSP_MAX_SCRATCH_BYTES,
                order, buckets, n_lines);

            if (nb == 0u) {
                free(order);
                free(buckets);
                free(vlens);
                /* Cannot fit in DSP scratch budget -> fall through cleanly to CPU Reader */
                goto cpu_fallback_all;
            }

            int rc = Q4_OCR_OK;
            bool fallback_rest = false;
            const uint32_t Ccls = eng->hdr.n_classes;

            for (uint32_t bi = 0u; bi < nb && rc == Q4_OCR_OK; bi++) {
                const q4_ocr_width_bucket_t *bk = &buckets[bi];
                const uint32_t *bids = order + bk->start;
                if (!fallback_rest) {
                    const uint64_t tr0 = q4_ocr_now_ns();
                    const float *logits = NULL;
                    uint64_t pc = 0ULL;
                    int drc = q4_ocr_dsp_run_bucket(eng->dsp, inks, widths, bids,
                                                    bk->count, bk->w_pad,
                                                    &logits, vlens, &pc);
                    if (drc == Q4_OCR_OK && logits) {
                        const uint32_t T = bk->w_pad >> 2;
                        for (uint32_t k = 0u; k < bk->count; k++) {
                            const uint32_t orig_i = bids[k];
                            rc = ctc_decode_one(eng,
                                                logits + (size_t)k * T * Ccls,
                                                vlens[k],
                                                &out_lines[orig_i].text,
                                                &out_lines[orig_i].visual,
                                                &out_lines[orig_i].conf);
                            if (rc != Q4_OCR_OK) break;
                        }
                        eng->prof.xformer_ms  += (double)(q4_ocr_now_ns() - tr0) * 1e-6;
                        eng->stats.dsp_pcycles += pc;
                        eng->stats.n_dsp_buckets++;
                        continue;
                    }
                    /* Fail-closed transparent fallback to ARM64 CPU on preemption (-14) or error */
                    eng->stats.last_dsp_rc = drc;
                    eng->stats.n_dsp_fallbacks++;
                    fallback_rest = true;
                }
                rc = recognize_ink_lines_cpu_subset(eng, inks, widths, bids, bk->count, out_lines);
            }

            free(order);
            free(buckets);
            free(vlens);
            if (eng->stats.n_dsp_buckets > 0u && eng->stats.n_dsp_fallbacks == 0u) {
                eng->stats.read_backend = q4_ocr_dsp_backend_name(eng->dsp);
            } else {
                eng->stats.read_backend = q4_ocr_backend_name(eng->backend);
            }
            return rc;
        }
    }

cpu_fallback_all:;
    uint32_t *order = (uint32_t *)malloc((size_t)n_lines * sizeof(uint32_t));
    if (!order) return Q4_OCR_ERR_OOM;
    for (uint32_t i = 0u; i < n_lines; i++) order[i] = i;
    for (uint32_t i = 1u; i < n_lines; i++) {
        uint32_t key = order[i];
        uint32_t kw  = widths[key];
        uint32_t j   = i;
        while (j > 0u && widths[order[j - 1u]] > kw) { order[j] = order[j - 1u]; j--; }
        order[j] = key;
    }
    int rc = recognize_ink_lines_cpu_subset(eng, inks, widths, order, n_lines, out_lines);
    free(order);
    eng->stats.read_backend = q4_ocr_backend_name(eng->backend);
    return rc;
}

/* =========================================================================
 * 4. End-to-End Page & Single-Line Recognition + Auto-Orientation
 * ========================================================================= */

static int crop_box_to_ink_margins(const uint8_t *gray, uint32_t w, uint32_t h,
                                   q4_ocr_box_t box, float v_pad_frac, float h_pad_frac,
                                   uint32_t line_height, uint32_t max_width,
                                   const q4_ocr_page_norm_t *pn_opt,
                                   float **out_ink, uint32_t *out_w) {
    const float th = fmaxf(1.0f, box.y1 - box.y0);
    int32_t cy0 = (int32_t)lrintf(box.y0 - v_pad_frac * th);
    int32_t cy1 = (int32_t)lrintf(box.y1 + v_pad_frac * th);
    int32_t cx0 = (int32_t)lrintf(box.x0 - h_pad_frac * th);
    int32_t cx1 = (int32_t)lrintf(box.x1 + h_pad_frac * th);
    if (cy0 < 0) cy0 = 0;
    if (cx0 < 0) cx0 = 0;
    if (cy1 > (int32_t)h) cy1 = (int32_t)h;
    if (cx1 > (int32_t)w) cx1 = (int32_t)w;
    if (cy1 <= cy0 || cx1 <= cx0) return Q4_OCR_ERR_ARG;

    const uint32_t cw = (uint32_t)(cx1 - cx0);
    const uint32_t ch = (uint32_t)(cy1 - cy0);
    uint8_t *crop = (uint8_t *)malloc((size_t)cw * ch);
    if (!crop) return Q4_OCR_ERR_OOM;
    if (pn_opt) {
        q4_ocr_page_norm_apply_crop(pn_opt, gray, (uint32_t)cx0, (uint32_t)cy0, cw, ch, crop);
    } else {
        for (uint32_t y = 0u; y < ch; y++) {
            memcpy(crop + (size_t)y * cw, gray + (size_t)(cy0 + (int32_t)y) * w + (size_t)cx0, cw);
        }
    }
    int rc = q4_ocr_scale_to_height(crop, cw, ch, line_height, max_width, out_ink, out_w);
    free(crop);
    return rc;
}

static int crop_box_to_ink(const uint8_t *gray, uint32_t w, uint32_t h,
                           q4_ocr_box_t box, uint32_t line_height, uint32_t max_width,
                           const q4_ocr_page_norm_t *pn_opt,
                           float **out_ink, uint32_t *out_w) {
    return crop_box_to_ink_margins(gray, w, h, box, 0.15f, 0.20f,
                                   line_height, max_width, pn_opt, out_ink, out_w);
}

static bool boxes_look_vertical(const q4_ocr_box_t *boxes, uint32_t n) {
    uint32_t n_vert = 0u, n_horiz = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const float bw = boxes[i].x1 - boxes[i].x0;
        const float bh = boxes[i].y1 - boxes[i].y0;
        if (fmaxf(bw, bh) < 16.0f) continue;
        if (bh > 1.3f * bw) n_vert++;
        else if (bw > 1.3f * bh) n_horiz++;
    }
    return (n_vert > 0u && n_vert > n_horiz);
}

static float median_line_conf(const q4_ocr_line_result_t *lines, uint32_t n) {
    if (!lines || n == 0u) return 0.0f;
    if (n == 1u) return lines[0].conf;
    float *cs = (float *)malloc((size_t)n * sizeof(float));
    if (!cs) return lines[0].conf;
    for (uint32_t i = 0u; i < n; i++) cs[i] = lines[i].conf;
    for (uint32_t i = 1u; i < n; i++) {
        const float key = cs[i];
        uint32_t j = i;
        while (j > 0u && cs[j - 1u] > key) { cs[j] = cs[j - 1u]; j--; }
        cs[j] = key;
    }
    const float med = (n & 1u) ? cs[n / 2u] : 0.5f * (cs[n / 2u - 1u] + cs[n / 2u]);
    free(cs);
    return med;
}

static q4_ocr_box_t unrotate_deskew_box(q4_ocr_box_t b,
                                        uint32_t dw, uint32_t dh,
                                        uint32_t ww, uint32_t wh,
                                        uint32_t orig_w, uint32_t orig_h,
                                        float angle_deg_ccw) {
    const float rad = angle_deg_ccw * (3.14159265358979323846f / 180.0f);
    const float cs  = cosf(rad);
    const float sn  = sinf(rad);
    const float dcx = 0.5f * (float)(dw - 1u);
    const float dcy = 0.5f * (float)(dh - 1u);
    const float wcx = 0.5f * (float)(ww - 1u);
    const float wcy = 0.5f * (float)(wh - 1u);
    const float sx  = (float)orig_w / (float)ww;
    const float sy  = (float)orig_h / (float)wh;
    const float xs[4] = { b.x0, b.x1, b.x1, b.x0 };
    const float ys[4] = { b.y0, b.y0, b.y1, b.y1 };
    float ox0 = 1e30f, oy0 = 1e30f, ox1 = -1e30f, oy1 = -1e30f;
    for (int k = 0; k < 4; k++) {
        const float dx = xs[k] - dcx;
        const float dy = ys[k] - dcy;
        const float wx = wcx + dx * cs - dy * sn;
        const float wy = wcy + dx * sn + dy * cs;
        const float nx = wx * sx;
        const float ny = wy * sy;
        if (nx < ox0) ox0 = nx;
        if (nx > ox1) ox1 = nx;
        if (ny < oy0) oy0 = ny;
        if (ny > oy1) oy1 = ny;
    }
    if (ox0 < 0.0f) ox0 = 0.0f;
    if (oy0 < 0.0f) oy0 = 0.0f;
    if (ox1 > (float)orig_w) ox1 = (float)orig_w;
    if (oy1 > (float)orig_h) oy1 = (float)orig_h;
    return (q4_ocr_box_t){ ox0, oy0, ox1, oy1 };
}

static int recognize_gray_page_core(q4_ocr_engine_t *eng,
                                    const uint8_t *gray, uint32_t w, uint32_t h,
                                    q4_ocr_box_t *boxes, uint32_t n_boxes,
                                    q4_ocr_line_result_t **out_lines,
                                    uint32_t *out_n_lines,
                                    float *out_mean_conf) {
    *out_lines     = NULL;
    *out_n_lines   = 0u;
    *out_mean_conf = 0.0f;
    if (n_boxes == 0u) return Q4_OCR_OK;

    const uint64_t tc0 = q4_ocr_now_ns();
    /* Dense merged-line midpoint split retry (waraqa#31) */
    q4_ocr_box_t *split_boxes = NULL;
    uint32_t      n_split     = 0u;
    const q4_ocr_box_t *use_boxes = boxes;
    uint32_t            n_use     = n_boxes;
    if (q4_ocr_split_dense_lines(gray, w, h, boxes, n_boxes, &split_boxes, &n_split) == Q4_OCR_OK &&
        split_boxes && n_split > 0u) {
        use_boxes = split_boxes;
        n_use     = n_split;
    }

    uint32_t *ord = (uint32_t *)malloc((size_t)n_use * sizeof(uint32_t));
    if (!ord) { free(split_boxes); return Q4_OCR_ERR_OOM; }
    int rc = q4_ocr_order_lines(use_boxes, n_use, (float)w, (float)h, ord);
    if (rc != Q4_OCR_OK) { free(ord); free(split_boxes); return rc; }

    /* Avoid giant full-page contrast-norm allocations on oversized (> 2200 px) mobile photos */
    const bool large_page = (w > Q4_OCR_MAX_ANALYSIS_SIDE || h > Q4_OCR_MAX_ANALYSIS_SIDE);
    uint8_t *norm = NULL;
    q4_ocr_page_norm_t pn;
    memset(&pn, 0, sizeof(pn));
    const q4_ocr_page_norm_t *pn_ptr = NULL;
    const uint8_t *src_for_crop = gray;
    if (!large_page) {
        norm = (uint8_t *)malloc((size_t)w * h);
        if (!norm) { free(ord); free(split_boxes); return Q4_OCR_ERR_OOM; }
        rc = q4_ocr_normalize_contrast(gray, w, h, true, norm);
        if (rc != Q4_OCR_OK) { free(norm); free(ord); free(split_boxes); return rc; }
        src_for_crop = norm;
    } else {
        rc = q4_ocr_page_norm_init(gray, w, h, true, &pn);
        if (rc != Q4_OCR_OK) { free(ord); free(split_boxes); return rc; }
        pn_ptr = &pn;
    }

    float   **inks   = (float **)calloc((size_t)n_use, sizeof(float *));
    uint32_t *widths = (uint32_t *)calloc((size_t)n_use, sizeof(uint32_t));
    q4_ocr_box_t *ob = (q4_ocr_box_t *)calloc((size_t)n_use, sizeof(q4_ocr_box_t));
    if (!inks || !widths || !ob) {
        free(inks); free(widths); free(ob); free(norm); q4_ocr_page_norm_free(&pn); free(ord); free(split_boxes);
        return Q4_OCR_ERR_OOM;
    }

    uint32_t nv = 0u;
    for (uint32_t i = 0u; i < n_use; i++) {
        const q4_ocr_box_t bx = use_boxes[ord[i]];
        if (crop_box_to_ink(src_for_crop, w, h, bx, eng->hdr.line_height, eng->hdr.max_width,
                            pn_ptr, &inks[nv], &widths[nv]) == Q4_OCR_OK) {
            ob[nv] = bx;
            nv++;
        }
    }
    free(ord);
    free(split_boxes);
    eng->prof.cc_ms += (double)(q4_ocr_now_ns() - tc0) * 1e-6;

    if (nv == 0u) {
        free(norm); q4_ocr_page_norm_free(&pn);
        free(inks); free(widths); free(ob);
        return Q4_OCR_OK;
    }

    q4_ocr_line_result_t *raw_lines = (q4_ocr_line_result_t *)calloc((size_t)nv, sizeof(*raw_lines));
    if (!raw_lines) {
        for (uint32_t i = 0u; i < nv; i++) free(inks[i]);
        free(norm); q4_ocr_page_norm_free(&pn);
        free(inks); free(widths); free(ob);
        return Q4_OCR_ERR_OOM;
    }
    for (uint32_t i = 0u; i < nv; i++) raw_lines[i].box = ob[i];

    rc = recognize_ink_lines(eng, inks, widths, nv, raw_lines);
    for (uint32_t i = 0u; i < nv; i++) free(inks[i]);
    free(inks); free(widths); free(ob);

    /* 3-margin crop consensus re-read for suspicious decimal/dash/borderline cells (waraqa#21-#24).
     * Clean high-confidence lines are untouched (0 extra Reader calls!).
     * Skip on page-wide low-confidence (< 0.72) passes so 180-deg auto-orientation triggers first. */
    const bool page_looks_upright = (nv < 2u || median_line_conf(raw_lines, nv) >= 0.72f);
    if (rc == Q4_OCR_OK && page_looks_upright) {
        uint32_t *rr_ids = (uint32_t *)malloc((size_t)nv * sizeof(uint32_t));
        uint32_t  n_rr   = 0u;
        if (rr_ids) {
            for (uint32_t i = 0u; i < nv; i++) {
                if (q4_ocr_text_needs_margin_reread(raw_lines[i].text, raw_lines[i].conf)) {
                    rr_ids[n_rr++] = i;
                }
            }
            if (n_rr > 0u) {
                const uint32_t nb2 = n_rr * 2u;
                float   **rr_inks   = (float **)calloc((size_t)nb2, sizeof(float *));
                uint32_t *rr_widths = (uint32_t *)calloc((size_t)nb2, sizeof(uint32_t));
                q4_ocr_line_result_t *rr_res = (q4_ocr_line_result_t *)calloc((size_t)nb2, sizeof(*rr_res));
                uint32_t *rr_map    = (uint32_t *)malloc((size_t)nb2 * sizeof(uint32_t));
                if (rr_inks && rr_widths && rr_res && rr_map) {
                    uint32_t m = 0u;
                    for (uint32_t k = 0u; k < n_rr; k++) {
                        const uint32_t li = rr_ids[k];
                        const q4_ocr_box_t bx = raw_lines[li].box;
                        if (crop_box_to_ink_margins(src_for_crop, w, h, bx, 0.08f, 0.12f,
                                                    eng->hdr.line_height, eng->hdr.max_width,
                                                    pn_ptr, &rr_inks[m], &rr_widths[m]) == Q4_OCR_OK) {
                            rr_map[m++] = (k << 1) | 0u;
                        }
                        if (crop_box_to_ink_margins(src_for_crop, w, h, bx, 0.24f, 0.30f,
                                                    eng->hdr.line_height, eng->hdr.max_width,
                                                    pn_ptr, &rr_inks[m], &rr_widths[m]) == Q4_OCR_OK) {
                            rr_map[m++] = (k << 1) | 1u;
                        }
                    }
                    const char *saved_backend = eng->stats.read_backend;
                    if (m > 0u && recognize_ink_lines(eng, rr_inks, rr_widths, m, rr_res) == Q4_OCR_OK) {
                        eng->stats.read_backend = saved_backend;
                        int *slot_tight = (int *)malloc((size_t)n_rr * sizeof(int));
                        int *slot_loose = (int *)malloc((size_t)n_rr * sizeof(int));
                        if (slot_tight && slot_loose) {
                            for (uint32_t k = 0u; k < n_rr; k++) { slot_tight[k] = -1; slot_loose[k] = -1; }
                            for (uint32_t p = 0u; p < m; p++) {
                                const uint32_t k = rr_map[p] >> 1;
                                if ((rr_map[p] & 1u) == 0u) slot_tight[k] = (int)p;
                                else                        slot_loose[k] = (int)p;
                            }
                            for (uint32_t k = 0u; k < n_rr; k++) {
                                const uint32_t li = rr_ids[k];
                                const int st = slot_tight[k], sl = slot_loose[k];
                                const char *texts[3] = {
                                    raw_lines[li].text ? raw_lines[li].text : "",
                                    (st >= 0 && rr_res[st].text) ? rr_res[st].text : "",
                                    (sl >= 0 && rr_res[sl].text) ? rr_res[sl].text : ""
                                };
                                const float confs[3] = {
                                    raw_lines[li].conf,
                                    (st >= 0) ? rr_res[st].conf : 0.0f,
                                    (sl >= 0) ? rr_res[sl].conf : 0.0f
                                };
                                int best_idx = 0;
                                bool drop_dash = false;
                                if (q4_ocr_select_3margin_consensus(texts, confs, &best_idx, &drop_dash) == Q4_OCR_OK) {
                                    if (drop_dash) {
                                        free(raw_lines[li].text);
                                        raw_lines[li].text = trim_ascii_ws_dup("");
                                        raw_lines[li].conf = 0.0f;
                                    } else if (best_idx == 1 && st >= 0) {
                                        free(raw_lines[li].text);
                                        free(raw_lines[li].visual);
                                        raw_lines[li].text   = rr_res[st].text;   rr_res[st].text   = NULL;
                                        raw_lines[li].visual = rr_res[st].visual; rr_res[st].visual = NULL;
                                        raw_lines[li].conf   = rr_res[st].conf;
                                    } else if (best_idx == 2 && sl >= 0) {
                                        free(raw_lines[li].text);
                                        free(raw_lines[li].visual);
                                        raw_lines[li].text   = rr_res[sl].text;   rr_res[sl].text   = NULL;
                                        raw_lines[li].visual = rr_res[sl].visual; rr_res[sl].visual = NULL;
                                        raw_lines[li].conf   = rr_res[sl].conf;
                                    }
                                }
                            }
                        }
                        free(slot_tight);
                        free(slot_loose);
                    }
                    for (uint32_t p = 0u; p < m; p++) {
                        free(rr_inks[p]);
                        q4_ocr_line_result_free(&rr_res[p]);
                    }
                }
                free(rr_inks); free(rr_widths); free(rr_res); free(rr_map);
            }
            free(rr_ids);
        }
    }

    free(norm);
    q4_ocr_page_norm_free(&pn);

    if (rc != Q4_OCR_OK) {
        for (uint32_t i = 0u; i < nv; i++) q4_ocr_line_result_free(&raw_lines[i]);
        free(raw_lines);
        return rc;
    }

    uint32_t keep = 0u;
    double   csum = 0.0;
    for (uint32_t i = 0u; i < nv; i++) {
        if (raw_lines[i].text && raw_lines[i].text[0] != '\0') {
            if (keep != i) raw_lines[keep] = raw_lines[i];
            csum += (double)raw_lines[keep].conf;
            keep++;
        } else {
            q4_ocr_line_result_free(&raw_lines[i]);
        }
    }
    if (keep == 0u) {
        free(raw_lines);
        raw_lines = NULL;
    }
    *out_lines     = raw_lines;
    *out_n_lines   = keep;
    *out_mean_conf = (keep > 0u) ? (float)(csum / (double)keep) : 0.0f;
    return Q4_OCR_OK;
}

static char *join_lines_text(const q4_ocr_line_result_t *lines, uint32_t n) {
    size_t tot = 1u;
    for (uint32_t i = 0u; i < n; i++) {
        if (lines[i].text) tot += strlen(lines[i].text) + 1u;
    }
    char *out = (char *)malloc(tot);
    if (!out) return NULL;
    size_t pos = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (!lines[i].text || !lines[i].text[0]) continue;
        if (pos > 0u) out[pos++] = '\n';
        const size_t l = strlen(lines[i].text);
        memcpy(out + pos, lines[i].text, l);
        pos += l;
    }
    out[pos] = '\0';
    return out;
}

static int recognize_upright_pass(q4_ocr_engine_t *eng,
                                  const uint8_t *gray, uint32_t w, uint32_t h,
                                  q4_ocr_box_t *boxes_opt, uint32_t n_boxes_opt,
                                  float skew_opt,
                                  q4_ocr_line_result_t **out_lines,
                                  uint32_t *out_n_lines,
                                  float *out_mean_conf,
                                  float *out_med_conf) {
    *out_lines     = NULL;
    *out_n_lines   = 0u;
    *out_mean_conf = 0.0f;
    *out_med_conf  = 0.0f;

    q4_ocr_box_t *owned_boxes = NULL;
    q4_ocr_box_t *boxes       = boxes_opt;
    uint32_t      n_boxes     = n_boxes_opt;
    float         skew_deg    = skew_opt;
    if (!boxes) {
        int rc = run_dbnet_detect_ex(eng, gray, w, h, &owned_boxes, &n_boxes, &skew_deg);
        if (rc != Q4_OCR_OK) return rc;
        boxes = owned_boxes;
    }
    if (n_boxes == 0u) {
        free(owned_boxes);
        return Q4_OCR_OK;
    }

    /* Quad-slope deskew (waraqa#35): if dominant line tilt is in [0.8, 9.0] deg,
     * rotate with white paper fill & re-detect before reading to avoid tilt CER collapse. */
    int rc = Q4_OCR_OK;
    bool deskew_done = false;
    if (!boxes_look_vertical(boxes, n_boxes) &&
        fabsf(skew_deg) >= 0.8f && fabsf(skew_deg) <= 9.0f) {
        uint32_t ww = w, wh = h;
        q4_ocr_compute_analysis_dims(w, h, Q4_OCR_MAX_ANALYSIS_SIDE, &ww, &wh);
        uint8_t *work_alloc = NULL;
        const uint8_t *work = gray;
        if (ww != w || wh != h) {
            work_alloc = (uint8_t *)malloc((size_t)ww * wh);
            if (work_alloc) {
                q4_ocr_resize_u8_area(gray, w, h, work_alloc, ww, wh);
                work = work_alloc;
            } else {
                ww = w; wh = h;
            }
        }
        uint8_t *deskew = NULL;
        uint32_t dw = 0u, dh = 0u;
        if (q4_ocr_rotate_gray_deg_expand(work, ww, wh, skew_deg, 255u,
                                          &deskew, &dw, &dh) == Q4_OCR_OK) {
            q4_ocr_box_t *d_boxes = NULL;
            uint32_t d_nb = 0u;
            if (run_dbnet_detect_ex(eng, deskew, dw, dh, &d_boxes, &d_nb, NULL) == Q4_OCR_OK &&
                d_nb > 0u) {
                rc = recognize_gray_page_core(eng, deskew, dw, dh, d_boxes, d_nb,
                                              out_lines, out_n_lines, out_mean_conf);
                if (rc == Q4_OCR_OK) {
                    for (uint32_t i = 0u; i < *out_n_lines; i++) {
                        (*out_lines)[i].box = unrotate_deskew_box(
                            (*out_lines)[i].box, dw, dh, ww, wh, w, h, skew_deg);
                    }
                    deskew_done = true;
                }
            }
            free(d_boxes);
            free(deskew);
        }
        free(work_alloc);
    }

    if (!deskew_done && rc == Q4_OCR_OK) {
        rc = recognize_gray_page_core(eng, gray, w, h, boxes, n_boxes,
                                      out_lines, out_n_lines, out_mean_conf);
    }
    free(owned_boxes);
    if (rc == Q4_OCR_OK) {
        *out_med_conf = median_line_conf(*out_lines, *out_n_lines);
    }
    return rc;
}

int q4_ocr_recognize_page_rgba(q4_ocr_engine_t *eng,
                               const uint8_t *rgba,
                               uint32_t width,
                               uint32_t height,
                               bool auto_orient,
                               q4_ocr_page_result_t *out_page) {
    if (out_page) memset(out_page, 0, sizeof(*out_page));
    if (!eng || !rgba || width == 0u || height == 0u || !out_page) return Q4_OCR_ERR_ARG;

    const double saved_sha  = eng->prof.init_sha_ms;
    const double saved_pack = eng->prof.init_pack_ms;
    memset(&eng->prof, 0, sizeof(eng->prof));
    memset(&eng->stats, 0, sizeof(eng->stats));
    eng->prof.init_sha_ms   = saved_sha;
    eng->prof.init_pack_ms  = saved_pack;
    eng->stats.read_backend = q4_ocr_backend_name(eng->backend);

    const uint64_t t0 = q4_ocr_now_ns();
    uint8_t *gray = (uint8_t *)malloc((size_t)width * height);
    if (!gray) return Q4_OCR_ERR_OOM;
    q4_ocr_rgba_to_gray(rgba, width, height, gray);

    /* Zero-binarization scan border cleaner & Bulaq border frame rule suppression (waraqa#37).
     * Clean white-margin pages exit early with zero pixels modified. */
    if (width <= Q4_OCR_MAX_ANALYSIS_SIDE && height <= Q4_OCR_MAX_ANALYSIS_SIDE) {
        (void)q4_ocr_clean_scan_borders(gray, width, height, gray);
        bool has_bulaq = false;
        (void)q4_ocr_split_bulaq_frame(gray, width, height, NULL, &has_bulaq, gray);
        if (has_bulaq) {
            (void)q4_ocr_despeckle_preserve_nuqat(gray, width, height, gray);
        }
    }

    q4_ocr_box_t *boxes = NULL;
    uint32_t n_boxes = 0u;
    float    skew_deg = 0.0f;
    int rc = run_dbnet_detect_ex(eng, gray, width, height, &boxes, &n_boxes, &skew_deg);
    if (rc != Q4_OCR_OK) { free(gray); return rc; }

    q4_ocr_line_result_t *lines = NULL;
    uint32_t n_lines = 0u;
    float mean_conf  = 0.0f;
    float med_conf   = 0.0f;
    int32_t rotation = 0;

    if (auto_orient && n_boxes > 0u && boxes_look_vertical(boxes, n_boxes)) {
        uint8_t *g90 = (uint8_t *)malloc((size_t)width * height);
        if (g90) {
            q4_ocr_rotate_gray_90ccw(gray, width, height, g90);
            const uint32_t rw = height, rh = width;
            q4_ocr_box_t *b90 = NULL;
            uint32_t nb90 = 0u;
            float sk90 = 0.0f;
            if (run_dbnet_detect_ex(eng, g90, rw, rh, &b90, &nb90, &sk90) == Q4_OCR_OK && nb90 > 0u) {
                rc = recognize_upright_pass(eng, g90, rw, rh, b90, nb90, sk90,
                                            &lines, &n_lines, &mean_conf, &med_conf);
                rotation = 90;
                free(b90);
                if (rc == Q4_OCR_OK && (med_conf < 0.72f || mean_conf < 0.72f)) {
                    uint8_t *g270 = (uint8_t *)malloc((size_t)width * height);
                    if (g270) {
                        q4_ocr_rotate_gray_90cw(gray, width, height, g270);
                        q4_ocr_line_result_t *l270 = NULL;
                        uint32_t nl270 = 0u;
                        float c270 = 0.0f, m270 = 0.0f;
                        if (recognize_upright_pass(eng, g270, rw, rh, NULL, 0u, 0.0f,
                                                   &l270, &nl270, &c270, &m270) == Q4_OCR_OK &&
                            nl270 > 0u && (m270 > med_conf || (m270 == med_conf && c270 > mean_conf))) {
                            for (uint32_t i = 0u; i < n_lines; i++) q4_ocr_line_result_free(&lines[i]);
                            free(lines);
                            lines     = l270;
                            n_lines   = nl270;
                            mean_conf = c270;
                            med_conf  = m270;
                            rotation  = 270;
                        } else {
                            for (uint32_t i = 0u; i < nl270; i++) q4_ocr_line_result_free(&l270[i]);
                            free(l270);
                        }
                        free(g270);
                    }
                }
            }
            free(g90);
        }
    }

    if (rotation == 0 && rc == Q4_OCR_OK) {
        rc = recognize_upright_pass(eng, gray, width, height, boxes, n_boxes, skew_deg,
                                    &lines, &n_lines, &mean_conf, &med_conf);
        /* 180-deg upside-down auto-retry (waraqa#6): if median line confidence < 0.72
         * on >= 2 lines, retry rotated 180 deg and keep whichever pass scores higher. */
        if (auto_orient && rc == Q4_OCR_OK &&
            ((n_lines >= 2u && med_conf < 0.72f) || (n_boxes >= 2u && n_lines == 0u))) {
            uint8_t *g180 = (uint8_t *)malloc((size_t)width * height);
            if (g180) {
                q4_ocr_rotate_gray_180(gray, width, height, g180);
                q4_ocr_line_result_t *l180 = NULL;
                uint32_t nl180 = 0u;
                float c180 = 0.0f, m180 = 0.0f;
                if (recognize_upright_pass(eng, g180, width, height, NULL, 0u, 0.0f,
                                           &l180, &nl180, &c180, &m180) == Q4_OCR_OK &&
                    nl180 > 0u &&
                    (n_lines == 0u || m180 > med_conf || (m180 == med_conf && c180 > mean_conf))) {
                    for (uint32_t i = 0u; i < n_lines; i++) q4_ocr_line_result_free(&lines[i]);
                    free(lines);
                    lines     = l180;
                    n_lines   = nl180;
                    mean_conf = c180;
                    med_conf  = m180;
                    rotation  = 180;
                } else {
                    for (uint32_t i = 0u; i < nl180; i++) q4_ocr_line_result_free(&l180[i]);
                    free(l180);
                }
                free(g180);
            }
        }
    }

    free(boxes);
    free(gray);
    if (rc != Q4_OCR_OK) {
        for (uint32_t i = 0u; i < n_lines; i++) q4_ocr_line_result_free(&lines[i]);
        free(lines);
        return rc;
    }

    eng->stats.detect_ms      = eng->prof.db_ms + eng->prof.db_post_ms;
    eng->stats.read_ms        = eng->prof.stem_ms + eng->prof.xformer_ms;
    eng->stats.n_lines        = n_lines;
    eng->prof.n_lines         = n_lines;
    eng->prof.dsp_pcycles     = eng->stats.dsp_pcycles;
    eng->prof.read_backend    = eng->stats.read_backend;
    eng->prof.n_dsp_buckets   = eng->stats.n_dsp_buckets;
    eng->prof.n_dsp_fallbacks = eng->stats.n_dsp_fallbacks;
    eng->prof.last_dsp_rc     = eng->stats.last_dsp_rc;
    out_page->text            = join_lines_text(lines, n_lines);
    out_page->lines           = lines;
    out_page->n_lines         = n_lines;
    out_page->rotation        = rotation;
    out_page->elapsed_ms      = (double)(q4_ocr_now_ns() - t0) * 1e-6;
    out_page->backend         = eng->stats.read_backend ? eng->stats.read_backend
                                                        : q4_ocr_backend_name(eng->backend);
    return Q4_OCR_OK;
}

int q4_ocr_recognize_line_rgba(q4_ocr_engine_t *eng,
                               const uint8_t *rgba,
                               uint32_t width,
                               uint32_t height,
                               q4_ocr_line_result_t *out_line,
                               double *out_elapsed_ms) {
    if (out_line)       memset(out_line, 0, sizeof(*out_line));
    if (out_elapsed_ms) *out_elapsed_ms = 0.0;
    if (!eng || !rgba || width == 0u || height == 0u || !out_line) return Q4_OCR_ERR_ARG;

    const double saved_sha  = eng->prof.init_sha_ms;
    const double saved_pack = eng->prof.init_pack_ms;
    memset(&eng->prof, 0, sizeof(eng->prof));
    memset(&eng->stats, 0, sizeof(eng->stats));
    eng->prof.init_sha_ms   = saved_sha;
    eng->prof.init_pack_ms  = saved_pack;
    eng->stats.read_backend = q4_ocr_backend_name(eng->backend);

    const uint64_t t0 = q4_ocr_now_ns();
    uint8_t *gray = (uint8_t *)malloc((size_t)width * height);
    if (!gray) return Q4_OCR_ERR_OOM;
    q4_ocr_rgba_to_gray(rgba, width, height, gray);

    /* Do NOT run full-page q4_ocr_clean_scan_borders() or q4_ocr_split_bulaq_frame()
     * on --line crops (#107): tight single-line glyphs touch outer 18% margins and
     * border flood-fill erases edge letters/diacritics. */
    uint32_t aw = width, ah = height;
    q4_ocr_compute_analysis_dims(width, height, Q4_OCR_MAX_ANALYSIS_SIDE, &aw, &ah);
    uint8_t *work = gray;
    if (aw != width || ah != height) {
        work = (uint8_t *)malloc((size_t)aw * ah);
        if (!work) { free(gray); return Q4_OCR_ERR_OOM; }
        q4_ocr_resize_u8_area(gray, width, height, work, aw, ah);
        free(gray);
    }

    q4_ocr_gray_crop_t *crops = NULL;
    uint32_t n_crops = 0u;
    /* Only enable multi-line splitting when the image height can genuinely hold >=2 lines;
     * single-line crops use gentle dot-preserving cropping without splitting away nuqat. */
    const bool allow_split = (ah >= 96u);
    int rc = q4_ocr_extract_line_crops(work, aw, ah, allow_split, NULL, 0u, &crops, &n_crops);
    free(work);
    if (rc != Q4_OCR_OK) return rc;
    if ((aw != width || ah != height) && n_crops > 0u) {
        const float sx = (float)width / (float)aw;
        const float sy = (float)height / (float)ah;
        for (uint32_t i = 0u; i < n_crops; i++) {
            q4_ocr_scale_boxes(&crops[i].box, 1u, sx, sy, (float)width, (float)height);
        }
    }

    float   **inks   = (float **)calloc((size_t)n_crops, sizeof(float *));
    uint32_t *widths = (uint32_t *)calloc((size_t)n_crops, sizeof(uint32_t));
    q4_ocr_line_result_t *parts = (q4_ocr_line_result_t *)calloc((size_t)n_crops, sizeof(*parts));
    if (!inks || !widths || !parts) {
        q4_ocr_free_gray_crops(crops, n_crops);
        free(inks); free(widths); free(parts);
        return Q4_OCR_ERR_OOM;
    }

    uint32_t nv = 0u;
    for (uint32_t i = 0u; i < n_crops; i++) {
        if (q4_ocr_scale_to_height(crops[i].gray, crops[i].w, crops[i].h,
                                   eng->hdr.line_height, eng->hdr.max_width,
                                   &inks[nv], &widths[nv]) == Q4_OCR_OK) {
            parts[nv].box = crops[i].box;
            nv++;
        }
    }
    q4_ocr_free_gray_crops(crops, n_crops);

    if (nv > 0u) rc = recognize_ink_lines(eng, inks, widths, nv, parts);
    for (uint32_t i = 0u; i < nv; i++) free(inks[i]);
    free(inks); free(widths);

    if (rc != Q4_OCR_OK) {
        for (uint32_t i = 0u; i < nv; i++) q4_ocr_line_result_free(&parts[i]);
        free(parts);
        return rc;
    }

    if (nv == 1u) {
        *out_line = parts[0];
        free(parts);
    } else if (nv > 1u) {
        out_line->text   = join_lines_text(parts, nv);
        out_line->visual = trim_ascii_ws_dup("");
        out_line->box    = (q4_ocr_box_t){ 0.0f, 0.0f, (float)width, (float)height };
        double csum = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < nv; i++) {
            if (parts[i].text && parts[i].text[0]) { csum += (double)parts[i].conf; cnt++; }
            q4_ocr_line_result_free(&parts[i]);
        }
        out_line->conf = cnt ? (float)(csum / (double)cnt) : 0.0f;
        free(parts);
    } else {
        out_line->text   = trim_ascii_ws_dup("");
        out_line->visual = trim_ascii_ws_dup("");
        out_line->box    = (q4_ocr_box_t){ 0.0f, 0.0f, (float)width, (float)height };
        out_line->conf   = 0.0f;
        free(parts);
    }

    eng->stats.detect_ms      = eng->prof.db_ms + eng->prof.db_post_ms;
    eng->stats.read_ms        = eng->prof.stem_ms + eng->prof.xformer_ms;
    eng->stats.n_lines        = nv;
    eng->prof.n_lines         = nv;
    eng->prof.dsp_pcycles     = eng->stats.dsp_pcycles;
    eng->prof.read_backend    = eng->stats.read_backend;
    eng->prof.n_dsp_buckets   = eng->stats.n_dsp_buckets;
    eng->prof.n_dsp_fallbacks = eng->stats.n_dsp_fallbacks;
    eng->prof.last_dsp_rc     = eng->stats.last_dsp_rc;
    if (out_elapsed_ms) *out_elapsed_ms = (double)(q4_ocr_now_ns() - t0) * 1e-6;
    return Q4_OCR_OK;
}

void q4_ocr_line_result_free(q4_ocr_line_result_t *res) {
    if (!res) return;
    free(res->text);
    free(res->visual);
    memset(res, 0, sizeof(*res));
}

void q4_ocr_page_result_free(q4_ocr_page_result_t *res) {
    if (!res) return;
    free(res->text);
    if (res->lines) {
        for (uint32_t i = 0u; i < res->n_lines; i++) q4_ocr_line_result_free(&res->lines[i]);
        free(res->lines);
    }
    memset(res, 0, sizeof(*res));
}

/* =========================================================================
 * 5. UTF-8 Safe JSON Serializers (1:1 with WaraqaNativeBridge.kt)
 * ========================================================================= */

typedef struct json_buf {
    char  *data;
    size_t len;
    size_t cap;
} json_buf_t;

static bool jb_reserve(json_buf_t *jb, size_t add) {
    if (jb->len + add + 1u <= jb->cap) return true;
    size_t nc = jb->cap ? jb->cap : 512u;
    while (nc < jb->len + add + 1u) nc *= 2u;
    char *p = (char *)realloc(jb->data, nc);
    if (!p) return false;
    jb->data = p;
    jb->cap  = nc;
    return true;
}

static bool jb_append(json_buf_t *jb, const char *s) {
    const size_t n = strlen(s);
    if (!jb_reserve(jb, n)) return false;
    memcpy(jb->data + jb->len, s, n);
    jb->len += n;
    jb->data[jb->len] = '\0';
    return true;
}

static size_t json_utf8_next_valid(const uint8_t *s, size_t len, size_t pos,
                                   uint32_t *out_cp, bool *out_valid) {
    const uint8_t b0 = s[pos];
    *out_valid = true;
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= len) {
        const uint8_t b1 = s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) { *out_cp = cp; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                                (((uint32_t)(b1 & 0x3Fu)) << 6)  |
                                (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) { *out_cp = cp; return 3u; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        const uint8_t b3 = s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                                (((uint32_t)(b1 & 0x3Fu)) << 12) |
                                (((uint32_t)(b2 & 0x3Fu)) << 6)  |
                                (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
        }
    }
    *out_valid = false;
    *out_cp    = 0xFFFDu;
    return 1u;
}

static bool jb_append_json_str(json_buf_t *jb, const char *s) {
    if (!jb_append(jb, "\"")) return false;
    if (s) {
        const uint8_t *p   = (const uint8_t *)s;
        const size_t   len = strlen(s);
        for (size_t i = 0u; i < len; ) {
            uint32_t cp = 0u;
            bool valid = true;
            const size_t adv = json_utf8_next_valid(p, len, i, &cp, &valid);
            if (!valid) {
                if (!jb_append(jb, "\\ufffd")) return false;
            } else if (cp == '"') {
                if (!jb_append(jb, "\\\"")) return false;
            } else if (cp == '\\') {
                if (!jb_append(jb, "\\\\")) return false;
            } else if (cp == '\b') {
                if (!jb_append(jb, "\\b")) return false;
            } else if (cp == '\f') {
                if (!jb_append(jb, "\\f")) return false;
            } else if (cp == '\n') {
                if (!jb_append(jb, "\\n")) return false;
            } else if (cp == '\r') {
                if (!jb_append(jb, "\\r")) return false;
            } else if (cp == '\t') {
                if (!jb_append(jb, "\\t")) return false;
            } else if (cp < 0x20u) {
                char esc[8];
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned int)cp);
                if (!jb_append(jb, esc)) return false;
            } else if (cp >= 0x10000u) {
                /* Escape supplementary codepoints as UTF-16 surrogate pairs (BMP-safe JSON, #109/#119) */
                const uint32_t u  = cp - 0x10000u;
                const uint32_t hi = 0xD800u + (u >> 10);
                const uint32_t lo = 0xDC00u + (u & 0x3FFu);
                char esc[16];
                snprintf(esc, sizeof(esc), "\\u%04x\\u%04x", (unsigned int)hi, (unsigned int)lo);
                if (!jb_append(jb, esc)) return false;
            } else {
                if (!jb_reserve(jb, adv)) return false;
                memcpy(jb->data + jb->len, p + i, adv);
                jb->len += adv;
                jb->data[jb->len] = '\0';
            }
            i += adv;
        }
    }
    return jb_append(jb, "\"");
}

char *q4_ocr_format_page_json(const q4_ocr_page_result_t *page) {
    if (!page) return NULL;
    json_buf_t jb = { NULL, 0u, 0u };
    char num[128];

    if (!jb_append(&jb, "{\"text\":") || !jb_append_json_str(&jb, page->text ? page->text : "") ||
        !jb_append(&jb, ",\"lines\":[")) {
        free(jb.data); return NULL;
    }
    for (uint32_t i = 0u; i < page->n_lines; i++) {
        const q4_ocr_line_result_t *ln = &page->lines[i];
        if (i > 0u && !jb_append(&jb, ",")) { free(jb.data); return NULL; }
        if (!jb_append(&jb, "{\"text\":") || !jb_append_json_str(&jb, ln->text ? ln->text : "")) {
            free(jb.data); return NULL;
        }
        snprintf(num, sizeof(num), ",\"conf\":%.4f,\"box\":[%.1f,%.1f,%.1f,%.1f]}",
                 (double)ln->conf,
                 (double)ln->box.x0, (double)ln->box.y0,
                 (double)ln->box.x1, (double)ln->box.y1);
        if (!jb_append(&jb, num)) { free(jb.data); return NULL; }
    }
    snprintf(num, sizeof(num), "],\"rotation\":%d,\"elapsed_ms\":%.2f,\"backend\":",
             page->rotation, page->elapsed_ms);
    if (!jb_append(&jb, num) ||
        !jb_append_json_str(&jb, page->backend ? page->backend : "cpu_scalar") ||
        !jb_append(&jb, "}")) {
        free(jb.data); return NULL;
    }
    return jb.data;
}

char *q4_ocr_format_line_json(const q4_ocr_line_result_t *line,
                              double elapsed_ms,
                              const char *backend) {
    if (!line) return NULL;
    q4_ocr_page_result_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.text       = line->text;
    tmp.lines      = (line->text && line->text[0]) ? (q4_ocr_line_result_t *)(uintptr_t)line : NULL;
    tmp.n_lines    = (line->text && line->text[0]) ? 1u : 0u;
    tmp.rotation   = 0;
    tmp.elapsed_ms = elapsed_ms;
    tmp.backend    = backend ? backend : "cpu_scalar";
    return q4_ocr_format_page_json(&tmp);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif

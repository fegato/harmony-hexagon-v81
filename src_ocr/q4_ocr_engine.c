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

/* =========================================================================
 * 1. Q4OCR001 Binary Container Format (exact 1:1 with pack_waraqa_q4ocr.py)
 * ========================================================================= */

#define Q4OCR_MAGIC_STR          "Q4OCR001"
#define Q4OCR_VERSION_1          1u
#define Q4OCR_FLAG_HAS_READER    (1u << 0)
#define Q4OCR_FLAG_HAS_DBNET     (1u << 1)
#define Q4OCR_FLAG_HAS_SHA256    (1u << 2)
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
    uint8_t  reserved2[40];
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

    q4_ocr_profile_t        prof;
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

void q4_ocr_get_last_profile(const q4_ocr_engine_t *eng, q4_ocr_profile_t *out_prof) {
    if (!out_prof) return;
    memset(out_prof, 0, sizeof(*out_prof));
    if (eng) *out_prof = eng->prof;
}

int q4_ocr_init(const char *q4ocr_path, int32_t num_threads, q4_ocr_engine_t **out_eng) {
    if (out_eng) *out_eng = NULL;
    if (!q4ocr_path || !q4ocr_path[0] || !out_eng) return Q4_OCR_ERR_ARG;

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
        hdr.line_height == 0u || (hdr.line_height % 8u) != 0u ||
        hdr.d_model == 0u || hdr.n_heads == 0u || (hdr.d_model % hdr.n_heads) != 0u ||
        hdr.n_layers == 0u || hdr.n_layers > 32u ||
        hdr.db_num_slots == 0u || hdr.db_num_slots > 32u) {
        munmap(mp, fsize);
        close(fd);
        return Q4_OCR_ERR_FORMAT;
    }

    double sha_ms = 0.0;
    if (hdr.flags & Q4OCR_FLAG_HAS_SHA256) {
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

    const uint64_t body_end = (uint64_t)fsize - ((hdr.flags & Q4OCR_FLAG_HAS_SHA256) ? Q4OCR_SHA256_BYTES : 0u);
    const uint64_t t_dir_b  = (uint64_t)hdr.tensor_count * sizeof(q4ocr_tensor_desc_t);
    const uint64_t d_ops_b  = (uint64_t)hdr.db_op_count * sizeof(q4ocr_db_op_t);
    if (hdr.alphabet_offset + hdr.alphabet_bytes > body_end ||
        hdr.tensors_offset  + t_dir_b            > body_end ||
        hdr.db_ops_offset   + d_ops_b            > body_end ||
        hdr.alphabet_count + 1u != hdr.n_classes) {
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
    eng->backend          = q4_ocr_detect_cpu_backend();
    eng->prof.init_sha_ms = sha_ms;
    eng->pool             = q4_ocr_tpool_create((num_threads > 0) ? (uint32_t)num_threads : 4u);
    if (!eng->pool) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }

    /* Parse UTF-8 alphabet table */
    const uint32_t acnt       = hdr.alphabet_count;
    const size_t   offs_bytes = (size_t)(acnt + 1u) * sizeof(uint32_t);
    if (offs_bytes > hdr.alphabet_bytes) { q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT; }
    const uint32_t *a_offs = (const uint32_t *)(base + hdr.alphabet_offset);
    const uint8_t  *a_pool = base + hdr.alphabet_offset + offs_bytes;
    const size_t    a_plen = (size_t)hdr.alphabet_bytes - offs_bytes;

    eng->alphabet = (char **)calloc((size_t)acnt, sizeof(char *));
    if (!eng->alphabet) { q4_ocr_destroy(eng); return Q4_OCR_ERR_OOM; }
    eng->n_alphabet = acnt;
    for (uint32_t i = 0u; i < acnt; i++) {
        const uint32_t s0 = a_offs[i], s1 = a_offs[i + 1u];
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
        if (td->data_off + td->data_bytes > body_end) { q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT; }
        if (td->dtype == Q4OCR_DTYPE_Q8_ROW) {
            if (td->scale_off + td->scale_bytes > body_end || td->scale_bytes == 0u) {
                q4_ocr_destroy(eng);
                return Q4_OCR_ERR_FORMAT;
            }
        } else if (td->dtype != Q4OCR_DTYPE_FP32) {
            q4_ocr_destroy(eng);
            return Q4_OCR_ERR_FORMAT;
        }
        eng->tensors[i].data   = base + td->data_off;
        eng->tensors[i].scales = (td->dtype == Q4OCR_DTYPE_Q8_ROW) ? (const float *)(base + td->scale_off) : NULL;
        eng->tensors[i].dtype  = td->dtype;
        eng->tensors[i].ndim   = td->ndim;
        for (int k = 0; k < 4; k++) eng->tensors[i].shape[k] = td->shape[k];

        if (td->dtype == Q4OCR_DTYPE_Q8_ROW && td->shape[0] > 0u) {
            const uint32_t N = td->shape[0];
            const uint32_t K = (uint32_t)(td->data_bytes / N);
            if (K > 0u && (uint64_t)N * K == td->data_bytes) {
                const size_t pb = q4_ocr_q8_packed_bytes(eng->backend, N, K);
                if (pb > 0u) {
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

    /* Bind all Reader tensors cleanly by canonical name */
    static const char *const k_stem_names[8] = {
        "reader.stem.0", "reader.stem.3", "reader.stem.6",
        "reader.stem.9.a0", "reader.stem.9.a3", "reader.stem.10",
        "reader.stem.13.a0", "reader.stem.13.a3"
    };
    char nm[64];
    for (int i = 0; i < 8; i++) {
        snprintf(nm, sizeof(nm), "%s.w", k_stem_names[i]);
        if (bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &eng->stem_w[i]) != Q4_OCR_OK) {
            q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT;
        }
        snprintf(nm, sizeof(nm), "%s.b", k_stem_names[i]);
        if (bind_named_tensor(descs, eng->tensors, eng->n_tensors, nm, &eng->stem_b[i]) != Q4_OCR_OK) {
            q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT;
        }
    }
    if (bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.proj.w", &eng->proj_w) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.proj.b", &eng->proj_b) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.pos.w",  &eng->pos_w)  != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.pos.b",  &eng->pos_b)  != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.norm.w", &eng->norm_w) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.norm.b", &eng->norm_b) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.head.w", &eng->head_w) != Q4_OCR_OK ||
        bind_named_tensor(descs, eng->tensors, eng->n_tensors, "reader.head.b", &eng->head_b) != Q4_OCR_OK) {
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
        if (ok != Q4_OCR_OK) { q4_ocr_destroy(eng); return Q4_OCR_ERR_FORMAT; }
    }

    *out_eng = eng;
    return Q4_OCR_OK;
}

void q4_ocr_destroy(q4_ocr_engine_t *eng) {
    if (!eng) return;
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

static int run_dbnet_raw(q4_ocr_engine_t *eng,
                         const uint8_t *gray, uint32_t w, uint32_t h,
                         q4_ocr_box_t **out_boxes, uint32_t *out_n_boxes) {
    *out_boxes   = NULL;
    *out_n_boxes = 0u;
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
        if (op->out_slot >= hdr->db_num_slots || op->n_inputs == 0u || op->in_slots[0] >= hdr->db_num_slots) {
            rc = Q4_OCR_ERR_FORMAT;
            break;
        }
        const db_slot_t *in0 = &slots[op->in_slots[0]];
        if (!in0->data) { rc = Q4_OCR_ERR_FORMAT; break; }

        db_slot_t out = { NULL, 0u, 0u, 0u };
        switch (op->opcode) {
            case Q4OCR_DB_CONV2D: {
                if (op->w_idx < 0 || (uint32_t)op->w_idx >= eng->n_tensors) { rc = Q4_OCR_ERR_FORMAT; break; }
                const ocr_tensor_view_t *wt = &eng->tensors[op->w_idx];
                const float *bias = (op->b_idx >= 0 && (uint32_t)op->b_idx < eng->n_tensors)
                                  ? (const float *)eng->tensors[op->b_idx].data : NULL;
                const uint32_t oh = (in0->h + 2u * op->pad_h - op->kh) / op->sh + 1u;
                const uint32_t ow = (in0->w + 2u * op->pad_w - op->kw) / op->sw + 1u;
                out.c = op->out_c; out.h = oh; out.w = ow;
                out.data = (float *)malloc((size_t)out.c * oh * ow * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                rc = q4_ocr_conv2d_ex(eng->pool, eng->backend,
                                      in0->data, in0->c, in0->h, in0->w,
                                      wt->data, (wt->dtype == Q4OCR_DTYPE_Q8_ROW),
                                      wt->packed, wt->scales, wt->scales_pad, bias,
                                      op->out_c, op->kh, op->kw, op->sh, op->sw, op->pad_h, op->pad_w,
                                      op->groups ? op->groups : 1u,
                                      (q4_ocr_act_t)op->act, op->act_p0, op->act_p1,
                                      NULL, out.data, NULL, NULL);
                break;
            }
            case Q4OCR_DB_CONV_TRANSPOSE: {
                if (op->w_idx < 0 || (uint32_t)op->w_idx >= eng->n_tensors) { rc = Q4_OCR_ERR_FORMAT; break; }
                const ocr_tensor_view_t *wt = &eng->tensors[op->w_idx];
                const float *bias = (op->b_idx >= 0 && (uint32_t)op->b_idx < eng->n_tensors)
                                  ? (const float *)eng->tensors[op->b_idx].data : NULL;
                const uint32_t oh = (in0->h - 1u) * op->sh - 2u * op->pad_h + op->kh;
                const uint32_t ow = (in0->w - 1u) * op->sw - 2u * op->pad_w + op->kw;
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
                out.c = in0->c; out.h = in0->h * sc; out.w = in0->w * sc;
                out.data = (float *)malloc((size_t)out.c * out.h * out.w * sizeof(float));
                if (!out.data) { rc = Q4_OCR_ERR_OOM; break; }
                q4_ocr_resize_nearest_2x_nchw(in0->data, out.data, in0->c, in0->h, in0->w, out.h, out.w);
                break;
            }
            case Q4OCR_DB_CONCAT: {
                uint32_t tot_c = 0u;
                for (uint8_t k = 0u; k < op->n_inputs; k++) {
                    if (op->in_slots[k] >= hdr->db_num_slots || !slots[op->in_slots[k]].data) {
                        rc = Q4_OCR_ERR_FORMAT; break;
                    }
                    tot_c += slots[op->in_slots[k]].c;
                }
                if (rc != Q4_OCR_OK) break;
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
            rc = q4_ocr_db_boxes_from_map(prob->data, prob->w, prob->h, w, h, &st,
                                          out_boxes, out_n_boxes);
        }
    }
    eng->prof.db_post_ms += (double)(q4_ocr_now_ns() - t_db1) * 1e-6;

    for (uint32_t s = 0u; s < 32u; s++) free(slots[s].data);
    return rc;
}

static int run_dbnet_detect(q4_ocr_engine_t *eng,
                            const uint8_t *gray, uint32_t w, uint32_t h,
                            q4_ocr_box_t **out_boxes, uint32_t *out_n_boxes) {
    if (h >= 160u) {
        return run_dbnet_raw(eng, gray, w, h, out_boxes, out_n_boxes);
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
    int rc = run_dbnet_raw(eng, big, bw, bh, &raw_b, &raw_n);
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

    char *vis_trim = trim_ascii_ws_dup(vis);
    free(vis);
    if (!vis_trim) { free(confs); return Q4_OCR_ERR_OOM; }

    char *log_raw  = q4_ocr_bidi_logical_from_visual(vis_trim);
    char *log_trim = trim_ascii_ws_dup(log_raw ? log_raw : vis_trim);
    free(log_raw);

    double csum = 0.0;
    for (uint32_t i = 0u; i < n_conf; i++) csum += (double)confs[i];
    free(confs);

    *out_visual  = vis_trim;
    *out_logical = log_trim ? log_trim : trim_ascii_ws_dup("");
    *out_conf    = (n_conf > 0u) ? (float)(csum / (double)n_conf) : 0.0f;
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

/* Recognize width-sorted ink lines batched up to B <= 8 and <= 1600 tokens/batch */
static int recognize_ink_lines(q4_ocr_engine_t *eng,
                               float *const *inks,
                               const uint32_t *widths,
                               uint32_t n_lines,
                               q4_ocr_line_result_t *out_lines) {
    if (n_lines == 0u) return Q4_OCR_OK;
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

    const float *b_inks[8];
    uint32_t     b_widths[8];
    q4_ocr_line_result_t b_res[8];
    int rc = Q4_OCR_OK;

    uint32_t pos = 0u;
    while (pos < n_lines && rc == Q4_OCR_OK) {
        uint32_t end = pos + 1u;
        while (end < n_lines && (end - pos) < 8u) {
            const uint32_t cnt   = end - pos + 1u;
            const uint32_t pad_w = ((widths[order[end]] + eng->hdr.pad_right + 3u) / 4u) * 4u;
            const uint32_t tok_b = cnt * (pad_w / 4u);
            if (tok_b > 1600u) break;
            end++;
        }
        const uint32_t B = end - pos;
        memset(b_res, 0, sizeof(b_res));
        for (uint32_t k = 0u; k < B; k++) {
            b_inks[k]   = inks[order[pos + k]];
            b_widths[k] = widths[order[pos + k]];
        }
        rc = run_reader_batch(eng, b_inks, b_widths, B, b_res);
        if (rc == Q4_OCR_OK) {
            for (uint32_t k = 0u; k < B; k++) {
                const uint32_t orig_i = order[pos + k];
                out_lines[orig_i].text   = b_res[k].text;
                out_lines[orig_i].visual = b_res[k].visual;
                out_lines[orig_i].conf   = b_res[k].conf;
            }
        } else {
            for (uint32_t k = 0u; k < B; k++) q4_ocr_line_result_free(&b_res[k]);
        }
        pos = end;
    }

    free(order);
    return rc;
}

/* =========================================================================
 * 4. End-to-End Page & Single-Line Recognition + Auto-Orientation
 * ========================================================================= */

static int crop_box_to_ink(const uint8_t *gray, uint32_t w, uint32_t h,
                           q4_ocr_box_t box, uint32_t line_height, uint32_t max_width,
                           float **out_ink, uint32_t *out_w) {
    const float th = fmaxf(1.0f, box.y1 - box.y0);
    int32_t cy0 = (int32_t)lrintf(box.y0 - 0.15f * th);
    int32_t cy1 = (int32_t)lrintf(box.y1 + 0.15f * th);
    int32_t cx0 = (int32_t)lrintf(box.x0 - 0.20f * th);
    int32_t cx1 = (int32_t)lrintf(box.x1 + 0.20f * th);
    if (cy0 < 0) cy0 = 0;
    if (cx0 < 0) cx0 = 0;
    if (cy1 > (int32_t)h) cy1 = (int32_t)h;
    if (cx1 > (int32_t)w) cx1 = (int32_t)w;
    if (cy1 <= cy0 || cx1 <= cx0) return Q4_OCR_ERR_ARG;

    const uint32_t cw = (uint32_t)(cx1 - cx0);
    const uint32_t ch = (uint32_t)(cy1 - cy0);
    uint8_t *crop = (uint8_t *)malloc((size_t)cw * ch);
    if (!crop) return Q4_OCR_ERR_OOM;
    for (uint32_t y = 0u; y < ch; y++) {
        memcpy(crop + (size_t)y * cw, gray + (size_t)(cy0 + (int32_t)y) * w + (size_t)cx0, cw);
    }
    int rc = q4_ocr_scale_to_height(crop, cw, ch, line_height, max_width, out_ink, out_w);
    free(crop);
    return rc;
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
    uint32_t *ord = (uint32_t *)malloc((size_t)n_boxes * sizeof(uint32_t));
    if (!ord) return Q4_OCR_ERR_OOM;
    int rc = q4_ocr_order_lines(boxes, n_boxes, (float)w, (float)h, ord);
    if (rc != Q4_OCR_OK) { free(ord); return rc; }

    uint8_t *norm = (uint8_t *)malloc((size_t)w * h);
    if (!norm) { free(ord); return Q4_OCR_ERR_OOM; }
    rc = q4_ocr_normalize_contrast(gray, w, h, true, norm);
    if (rc != Q4_OCR_OK) { free(norm); free(ord); return rc; }

    float   **inks   = (float **)calloc((size_t)n_boxes, sizeof(float *));
    uint32_t *widths = (uint32_t *)calloc((size_t)n_boxes, sizeof(uint32_t));
    q4_ocr_box_t *ob = (q4_ocr_box_t *)calloc((size_t)n_boxes, sizeof(q4_ocr_box_t));
    if (!inks || !widths || !ob) {
        free(inks); free(widths); free(ob); free(norm); free(ord);
        return Q4_OCR_ERR_OOM;
    }

    uint32_t nv = 0u;
    for (uint32_t i = 0u; i < n_boxes; i++) {
        const q4_ocr_box_t bx = boxes[ord[i]];
        if (crop_box_to_ink(norm, w, h, bx, eng->hdr.line_height, eng->hdr.max_width,
                            &inks[nv], &widths[nv]) == Q4_OCR_OK) {
            ob[nv] = bx;
            nv++;
        }
    }
    free(norm);
    free(ord);
    eng->prof.cc_ms += (double)(q4_ocr_now_ns() - tc0) * 1e-6;

    if (nv == 0u) {
        free(inks); free(widths); free(ob);
        return Q4_OCR_OK;
    }

    q4_ocr_line_result_t *raw_lines = (q4_ocr_line_result_t *)calloc((size_t)nv, sizeof(*raw_lines));
    if (!raw_lines) {
        for (uint32_t i = 0u; i < nv; i++) free(inks[i]);
        free(inks); free(widths); free(ob);
        return Q4_OCR_ERR_OOM;
    }
    for (uint32_t i = 0u; i < nv; i++) raw_lines[i].box = ob[i];

    rc = recognize_ink_lines(eng, inks, widths, nv, raw_lines);
    for (uint32_t i = 0u; i < nv; i++) free(inks[i]);
    free(inks); free(widths); free(ob);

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
    eng->prof.init_sha_ms  = saved_sha;
    eng->prof.init_pack_ms = saved_pack;

    const uint64_t t0 = q4_ocr_now_ns();
    uint8_t *gray = (uint8_t *)malloc((size_t)width * height);
    if (!gray) return Q4_OCR_ERR_OOM;
    q4_ocr_rgba_to_gray(rgba, width, height, gray);

    q4_ocr_box_t *boxes = NULL;
    uint32_t n_boxes = 0u;
    int rc = run_dbnet_detect(eng, gray, width, height, &boxes, &n_boxes);
    if (rc != Q4_OCR_OK) { free(gray); return rc; }

    q4_ocr_line_result_t *lines = NULL;
    uint32_t n_lines = 0u;
    float mean_conf  = 0.0f;
    int32_t rotation = 0;

    if (auto_orient && n_boxes > 0u && boxes_look_vertical(boxes, n_boxes)) {
        uint8_t *g90 = (uint8_t *)malloc((size_t)width * height);
        if (g90) {
            q4_ocr_rotate_gray_90ccw(gray, width, height, g90);
            const uint32_t rw = height, rh = width;
            q4_ocr_box_t *b90 = NULL;
            uint32_t nb90 = 0u;
            if (run_dbnet_detect(eng, g90, rw, rh, &b90, &nb90) == Q4_OCR_OK && nb90 > 0u) {
                rc = recognize_gray_page_core(eng, g90, rw, rh, b90, nb90, &lines, &n_lines, &mean_conf);
                rotation = 90;
                free(b90);
                if (rc == Q4_OCR_OK && mean_conf < 0.72f) {
                    uint8_t *g270 = (uint8_t *)malloc((size_t)width * height);
                    if (g270) {
                        q4_ocr_rotate_gray_90cw(gray, width, height, g270);
                        q4_ocr_box_t *b270 = NULL;
                        uint32_t nb270 = 0u;
                        if (run_dbnet_detect(eng, g270, rw, rh, &b270, &nb270) == Q4_OCR_OK && nb270 > 0u) {
                            q4_ocr_line_result_t *l270 = NULL;
                            uint32_t nl270 = 0u;
                            float c270 = 0.0f;
                            if (recognize_gray_page_core(eng, g270, rw, rh, b270, nb270,
                                                         &l270, &nl270, &c270) == Q4_OCR_OK &&
                                c270 > mean_conf) {
                                for (uint32_t i = 0u; i < n_lines; i++) q4_ocr_line_result_free(&lines[i]);
                                free(lines);
                                lines     = l270;
                                n_lines   = nl270;
                                mean_conf = c270;
                                rotation  = 270;
                            } else {
                                for (uint32_t i = 0u; i < nl270; i++) q4_ocr_line_result_free(&l270[i]);
                                free(l270);
                            }
                            free(b270);
                        }
                        free(g270);
                    }
                }
            }
            free(g90);
        }
    }

    if (rotation == 0 && rc == Q4_OCR_OK) {
        rc = recognize_gray_page_core(eng, gray, width, height, boxes, n_boxes,
                                      &lines, &n_lines, &mean_conf);
    }

    free(boxes);
    free(gray);
    if (rc != Q4_OCR_OK) {
        for (uint32_t i = 0u; i < n_lines; i++) q4_ocr_line_result_free(&lines[i]);
        free(lines);
        return rc;
    }

    eng->prof.n_lines    = n_lines;
    out_page->text       = join_lines_text(lines, n_lines);
    out_page->lines      = lines;
    out_page->n_lines    = n_lines;
    out_page->rotation   = rotation;
    out_page->elapsed_ms = (double)(q4_ocr_now_ns() - t0) * 1e-6;
    out_page->backend    = q4_ocr_backend_name(eng->backend);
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

    const uint64_t t0 = q4_ocr_now_ns();
    uint8_t *gray = (uint8_t *)malloc((size_t)width * height);
    if (!gray) return Q4_OCR_ERR_OOM;
    q4_ocr_rgba_to_gray(rgba, width, height, gray);

    q4_ocr_gray_crop_t *crops = NULL;
    uint32_t n_crops = 0u;
    int rc = q4_ocr_extract_line_crops(gray, width, height, true, NULL, 0u, &crops, &n_crops);
    free(gray);
    if (rc != Q4_OCR_OK) return rc;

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

static bool jb_append_json_str(json_buf_t *jb, const char *s) {
    if (!jb_append(jb, "\"")) return false;
    if (s) {
        for (const uint8_t *p = (const uint8_t *)s; *p; p++) {
            const uint8_t c = *p;
            if (c == '"')       { if (!jb_append(jb, "\\\"")) return false; }
            else if (c == '\\') { if (!jb_append(jb, "\\\\")) return false; }
            else if (c == '\n') { if (!jb_append(jb, "\\n"))  return false; }
            else if (c == '\r') { if (!jb_append(jb, "\\r"))  return false; }
            else if (c == '\t') { if (!jb_append(jb, "\\t"))  return false; }
            else if (c < 0x20u) {
                char esc[8];
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                if (!jb_append(jb, esc)) return false;
            } else {
                if (!jb_reserve(jb, 1u)) return false;
                jb->data[jb->len++] = (char)c;
                jb->data[jb->len]   = '\0';
            }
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

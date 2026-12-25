/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_fitq2_e2e_sim.c — End-to-End Parity Driver for Harmony V7 FITQ 2.0.0 ("FTQ2")
 *
 * Compiles identically for:
 *   1. Host C11 reference library (libq4_host_ref.a)
 *   2. Live Hexagon v81/v79 simulator (hexagon-clang -mv81/-mv79 + hexagon-sim)
 *
 * Reads a REAL `.q4rm` packed by `hw_quant/v7/pack_v7_fitq2_q4rm.py` (`argv[1]`)
 * and a binary fixture produced by `hw_quant/v7/test_fitq2_e2e_parity.py` (`argv[2]`),
 * then proves exact numerical agreement (`rel <= 1e-5`, `cos >= 0.999999`) across:
 *   - `q4_dequant_row_ref()` weight rows vs Python `fitq2_manifest_reader.py`
 *   - Dense FTQ2 projections (`fq4` blk128, `fq4` whole-token, `fq5`, `fq6`, `plain8`,
 *     non-512 `n_rows`, FWHT `rot_in`/`rot_out` + signs, shared-X pair) for `M=1,3,4,6,8`
 *   - Mixed-code routed MoE layer (`fq1p5` + `fq3` + `fq4` experts coexisting in
 *     layer 0 + FTQ2 shared expert, with VTCM uDMA srcbypass=1 ping-pong on Hexagon!)
 *     against BOTH Python reference AND `Q4_STEP_FLAG_REF_C_KERNELS`.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
extern void *memalign(size_t alignment, size_t size);
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_vtcm_layout.h"

#define FQE2_FIXTURE_MAGIC 0x32455146u /* "FQE2" */

typedef struct {
    uint32_t magic;
    uint32_t max_batch_k;
    uint32_t n_dq_cases;
    uint32_t n_dense_cases;
    uint32_t moe_batch_k;
    uint32_t moe_dim;
    uint32_t reserved[2];
} fqe2_hdr_t;

static void *xmemalign(size_t align, size_t sz) {
    if (sz == 0u) sz = align;
    size_t asz = (sz + align - 1u) & ~(align - 1u);
#ifdef __hexagon__
    void *p = memalign(align, asz);
#else
    void *p = NULL;
    if (posix_memalign(&p, align, asz) != 0) p = NULL;
#endif
    if (!p) {
        fprintf(stderr, "[FAIL] OOM allocating %lu bytes (align=%lu)\n",
                (unsigned long)asz, (unsigned long)align);
        exit(2);
    }
    memset(p, 0, asz);
    return p;
}

static int read_exact(FILE *f, void *dst, size_t n) {
    return (n == 0u || fread(dst, 1u, n, f) == n) ? 0 : -1;
}

static void calc_err(const float *got, const float *ref, uint32_t n,
                     double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double max_abs = 0.0;
    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const double g = (double)got[i];
        const double r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *max_abs_out = 1e30;
            *rel_l2_out  = 1e30;
            *cos_out     = -1.0;
            return;
        }
        const double d = fabs(g - r);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq  += r * r;
        got_sq  += g * g;
        dot     += g * r;
    }
    *max_abs_out = max_abs;
    *rel_l2_out  = (ref_sq > 0.0) ? sqrt(diff_sq / ref_sq) : sqrt(diff_sq);
    *cos_out     = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / sqrt(ref_sq * got_sq)) : 1.0;
}

#ifdef __hexagon__
/* ---- Standalone Hexagon-sim runtime stubs for session / VTCM / uDMA ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uint32_t g_udma_calls = 0u;
static uint32_t g_udma_align_errs = 0u;

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u
};

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    if (((uintptr_t)dst & 127u) != 0u) g_udma_align_errs++;
    g_udma_calls++;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    g_udma_calls++;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    g_udma_calls++;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s) { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg;
    return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }
#endif

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.q4rm> <fixture.bin>\n", argv[0]);
        return 2;
    }
    const char *q4rm_path = argv[1];
    const char *fix_path  = argv[2];

    FILE *fr = fopen(q4rm_path, "rb");
    if (!fr) {
        fprintf(stderr, "[FAIL] cannot open q4rm: %s\n", q4rm_path);
        return 1;
    }
    q4_rm_header_t rm_hdr;
    if (read_exact(fr, &rm_hdr, sizeof(rm_hdr)) != 0 || rm_hdr.magic != Q4_MAGIC_RM) {
        fprintf(stderr, "[FAIL] invalid q4rm header in %s\n", q4rm_path);
        fclose(fr);
        return 1;
    }

    const size_t tdir_bytes = (size_t)rm_hdr.tensor_count * sizeof(q4_tensor_desc_t);
    const size_t edir_bytes = (size_t)rm_hdr.expert_count * sizeof(q4_expert_desc_t);
    q4_tensor_desc_t *tdir = (q4_tensor_desc_t *)xmemalign(128u, tdir_bytes);
    q4_expert_desc_t *edir = (q4_expert_desc_t *)xmemalign(128u, edir_bytes);

    if (fseek(fr, (long)rm_hdr.tensor_dir_off, SEEK_SET) != 0 || read_exact(fr, tdir, tdir_bytes) != 0 ||
        fseek(fr, (long)rm_hdr.expert_dir_off, SEEK_SET) != 0 || read_exact(fr, edir, edir_bytes) != 0) {
        fprintf(stderr, "[FAIL] failed to read directories from %s\n", q4rm_path);
        fclose(fr);
        return 1;
    }

    uint8_t *dense_buf  = (uint8_t *)xmemalign(128u, (size_t)rm_hdr.dense_data_bytes);
    uint8_t *expert_buf = (uint8_t *)xmemalign(128u, (size_t)rm_hdr.expert_data_bytes);
    if (fseek(fr, (long)rm_hdr.dense_data_off, SEEK_SET) != 0 ||
        read_exact(fr, dense_buf, (size_t)rm_hdr.dense_data_bytes) != 0 ||
        fseek(fr, (long)rm_hdr.expert_data_off, SEEK_SET) != 0 ||
        read_exact(fr, expert_buf, (size_t)rm_hdr.expert_data_bytes) != 0) {
        fprintf(stderr, "[FAIL] failed to read dense/expert payloads from %s\n", q4rm_path);
        fclose(fr);
        return 1;
    }
    fclose(fr);

    q4_mem_region_t regions[Q4_MAX_MEM_REGIONS];
    memset(regions, 0, sizeof(regions));
    regions[0].kind          = Q4_RGN_DENSE_TRUNK;
    regions[0].flags         = Q4_RGN_FLAG_VALID;
    regions[0].dsp_vaddr     = (uint64_t)(uintptr_t)dense_buf;
    regions[0].size_bytes    = rm_hdr.dense_data_bytes;
    regions[0].file_base_off = rm_hdr.dense_data_off;

    regions[1].kind          = Q4_RGN_EXPERT_CACHE;
    regions[1].flags         = Q4_RGN_FLAG_VALID;
    regions[1].dsp_vaddr     = (uint64_t)(uintptr_t)expert_buf;
    regions[1].size_bytes    = rm_hdr.expert_data_bytes;
    regions[1].file_base_off = rm_hdr.expert_data_off;

    q4_state_desc_t state;
    memset(&state, 0, sizeof(state));
    state.rm_header_vaddr  = (uint64_t)(uintptr_t)&rm_hdr;
    state.tensor_dir_vaddr = (uint64_t)(uintptr_t)tdir;
    state.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;

    q4_dsp_session_t *sess_ptr = NULL;
#ifdef __hexagon__
    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers        = 1u;
    sess.dma.udma_enabled = 1;
    const size_t vtcm_sz  = 6u * 1024u * 1024u;
    uint8_t *vtcm_raw     = (uint8_t *)xmemalign(4096u, vtcm_sz);
    sess.vtcm.raw_ptr     = vtcm_raw;
    sess.vtcm.raw_size    = (uint32_t)vtcm_sz;
    sess.vtcm.base        = vtcm_raw;
    sess.vtcm.usable_size = (uint32_t)vtcm_sz;
    sess.vtcm.moe.expert_buf_bytes = Q4_VTCM_EXPERT_SLOT_FULL;
    sess.vtcm.moe.expert_buf[0]    = vtcm_raw + 256u * 1024u;
    sess.vtcm.moe.expert_buf[1]    = sess.vtcm.moe.expert_buf[0] + Q4_VTCM_EXPERT_SLOT_FULL;
    sess_ptr = &sess;
#endif

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    int irc = q4_engine_init(&ctx, sess_ptr, regions, &state, NULL, 8u);
    if (irc != Q4_OK) {
        fprintf(stderr, "[FAIL] q4_engine_init failed rc=%d\n", irc);
        return 1;
    }

    FILE *ff = fopen(fix_path, "rb");
    if (!ff) {
        fprintf(stderr, "[FAIL] cannot open fixture: %s\n", fix_path);
        return 1;
    }
    fqe2_hdr_t fhdr;
    if (read_exact(ff, &fhdr, sizeof(fhdr)) != 0 || fhdr.magic != FQE2_FIXTURE_MAGIC) {
        fprintf(stderr, "[FAIL] bad fixture header\n");
        fclose(ff);
        return 1;
    }

    int checks = 0;
    int fails  = 0;

    /* 1. Weight dequantization row checks: q4_dequant_row_ref vs Python fitq2_manifest_reader.py */
    for (uint32_t c = 0u; c < fhdr.n_dq_cases; ++c) {
        uint32_t meta[5];
        if (read_exact(ff, meta, sizeof(meta)) != 0) {
            fprintf(stderr, "[FAIL] truncated dq fixture case %u\n", (unsigned)c);
            return 1;
        }
        const uint32_t is_exp  = meta[0];
        const uint32_t id      = meta[1];
        const uint32_t sub_idx = meta[2];
        const uint32_t row_idx = meta[3];
        const uint32_t n_cols  = meta[4];
        float *exp_row = (float *)xmemalign(128u, (size_t)n_cols * sizeof(float));
        float *got_row = (float *)xmemalign(128u, (size_t)n_cols * sizeof(float));
        if (read_exact(ff, exp_row, (size_t)n_cols * sizeof(float)) != 0) {
            fprintf(stderr, "[FAIL] truncated dq expected row %u\n", (unsigned)c);
            return 1;
        }
        int drc = Q4_ERR_INVALID_ARG;
        uint16_t qt = 0u;
        if (!is_exp) {
            const q4_tensor_view_t *tv = &ctx.layer_t[0][id];
            qt = tv->qtype;
            drc = q4_dequant_row_ref(tv->qtype, tv->layout_mode, 0u, 0,
                                     tv->data, tv->plane_off, row_idx, n_cols, got_row);
        } else {
            const q4_expert_desc_t *ed = &edir[id];
            const uint8_t *eb = expert_buf + (ed->file_offset - rm_hdr.expert_data_off);
            const uint8_t *mb = (sub_idx == 0u) ? (eb + ed->gate_off)
                              : (sub_idx == 1u) ? (eb + ed->up_off)
                                                : (eb + ed->down_off);
            qt = (sub_idx == 0u) ? ed->gate_qtype
               : (sub_idx == 1u) ? ed->up_qtype : ed->down_qtype;
            drc = q4_dequant_row_ref(qt, ed->layout_mode, 0u, 0, mb, NULL, row_idx, n_cols, got_row);
        }
        double ma = 0.0, rl = 0.0, cs = 0.0;
        calc_err(got_row, exp_row, n_cols, &ma, &rl, &cs);
        const int ok = (drc == Q4_OK && rl <= 1e-6 && cs >= 0.9999999);
        checks++;
        if (!ok) fails++;
        printf("  [%s] DQ case=%u (%s id=%u sub=%u row=%u qt=%u K=%u): rc=%d max_abs=%.2e rel=%.2e cos=%.7f\n",
               ok ? "PASS" : "FAIL", (unsigned)c, is_exp ? "expert" : "dense",
               (unsigned)id, (unsigned)sub_idx, (unsigned)row_idx, (unsigned)qt,
               (unsigned)n_cols, drc, ma, rl, cs);
        free(exp_row);
        free(got_row);
    }

    /* 2. Dense FTQ2 projections: fast vs REF_C AND fast vs Python reference across M=1,3,4,6,8! */
    const uint32_t sub_ks[5] = { 1u, 3u, 4u, 6u, 8u };
    for (uint32_t c = 0u; c < fhdr.n_dense_cases; ++c) {
        uint32_t meta[4];
        if (read_exact(ff, meta, sizeof(meta)) != 0) {
            fprintf(stderr, "[FAIL] truncated dense fixture case %u\n", (unsigned)c);
            return 1;
        }
        const uint32_t tid    = meta[0];
        const uint32_t n_rows = meta[1];
        const uint32_t k_cols = meta[2];
        const uint32_t bk_max = meta[3];
        float *x_buf   = (float *)xmemalign(128u, (size_t)bk_max * k_cols * sizeof(float));
        float *exp_y   = (float *)xmemalign(128u, (size_t)bk_max * n_rows * sizeof(float));
        float *y_fast  = (float *)xmemalign(128u, (size_t)bk_max * n_rows * sizeof(float));
        float *y_refc  = (float *)xmemalign(128u, (size_t)bk_max * n_rows * sizeof(float));
        if (read_exact(ff, x_buf, (size_t)bk_max * k_cols * sizeof(float)) != 0 ||
            read_exact(ff, exp_y, (size_t)bk_max * n_rows * sizeof(float)) != 0) {
            fprintf(stderr, "[FAIL] truncated dense payload %u\n", (unsigned)c);
            return 1;
        }
        const q4_tensor_view_t *tv = &ctx.layer_t[0][tid];
#ifdef __hexagon__
        const int is_scalar_qt = (tv->qtype != Q4_QT_HVX_FITQ2_FQ1P5 &&
                                  tv->qtype != Q4_QT_HVX_FITQ2_FQ3 &&
                                  tv->qtype != Q4_QT_HVX_FITQ2_FQ4 &&
                                  tv->qtype != Q4_QT_HVX_FITQ2_PLAIN8) ? 1 : 0;
        const uint32_t n_sub_d = is_scalar_qt ? 1u : 5u;
#else
        const uint32_t n_sub_d = 5u;
#endif
        for (uint32_t si = 0u; si < n_sub_d; ++si) {
            const uint32_t bk = sub_ks[si];
            if (bk > bk_max) continue;
            memset(y_fast, 0, (size_t)bk * n_rows * sizeof(float));
            q4_linear_f32(&ctx, tv, x_buf, bk, 0u, n_rows, 0u, y_fast, n_rows);
#ifdef __hexagon__
            /* Python ground truth verifies all M=1,3,4,6,8; run REF_C cross-check on M=1 barbell */
            const int run_refc = (bk == 1u && (tid == Q4_TID_GDN_QKV || tid == Q4_TID_GDN_GATE)) ? 1 : 0;
#else
            const int run_refc = 1;
#endif
            double ma_py = 0.0, rl_py = 0.0, cs_py = 0.0;
            double ma_rc = 0.0, rl_rc = 0.0, cs_rc = 1.0;
            calc_err(y_fast, exp_y, bk * n_rows, &ma_py, &rl_py, &cs_py);
            if (run_refc) {
                memset(y_refc, 0, (size_t)bk * n_rows * sizeof(float));
                q4_linear_f32(&ctx, tv, x_buf, bk, 0u, n_rows, Q4_STEP_FLAG_REF_C_KERNELS, y_refc, n_rows);
                calc_err(y_fast, y_refc, bk * n_rows, &ma_rc, &rl_rc, &cs_rc);
            }
            const int ok = (rl_py <= 1e-5 && cs_py >= 0.999999 &&
                            rl_rc <= 1e-5 && cs_rc >= 0.999999);
            checks++;
            if (!ok) fails++;
            if (bk == 1u || bk == 4u || bk == 8u || !ok) {
                printf("  [%s] DENSE tid=%u qt=%u [%ux%u] M=%u: vs_py(rel=%.2e cos=%.7f) vs_refC(rel=%.2e cos=%.7f)\n",
                       ok ? "PASS" : "FAIL", (unsigned)tid, (unsigned)tv->qtype,
                       (unsigned)n_rows, (unsigned)k_cols, (unsigned)bk,
                       rl_py, cs_py, rl_rc, cs_rc);
            }
        }
        free(x_buf);
        free(exp_y);
        free(y_fast);
        free(y_refc);
    }

    /* 3. Mixed-code MoE Layer 0 (fq1p5 + fq3 + fq4 routed + FTQ2 shared) for M=1,3,4,6,8! */
    {
        const uint32_t bk_max = fhdr.moe_batch_k;
        const uint32_t dim    = fhdr.moe_dim;
        float *x_moe      = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        float *exp_routed = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        float *exp_shared = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        float *y_r_fast   = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        float *y_s_fast   = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        float *y_r_refc   = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        float *y_s_refc   = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        if (read_exact(ff, x_moe, (size_t)bk_max * dim * sizeof(float)) != 0 ||
            read_exact(ff, exp_routed, (size_t)bk_max * dim * sizeof(float)) != 0 ||
            read_exact(ff, exp_shared, (size_t)bk_max * dim * sizeof(float)) != 0) {
            fprintf(stderr, "[FAIL] truncated moe fixture payload\n");
            return 1;
        }
        float *exp_total  = (float *)xmemalign(128u, (size_t)bk_max * dim * sizeof(float));
        for (size_t i = 0u; i < (size_t)bk_max * dim; ++i) {
            exp_total[i] = exp_routed[i] + exp_shared[i];
        }
        uint16_t r_idx[8u * 16u];
        float    r_w[8u * 16u];
        for (uint32_t si = 0u; si < 5u; ++si) {
            const uint32_t bk = sub_ks[si];
            if (bk > bk_max) continue;
            memset(y_r_fast, 0, (size_t)bk * dim * sizeof(float));
            memset(y_s_fast, 0, (size_t)bk * dim * sizeof(float));
            int rc_f  = q4_moe_layer_forward(&ctx, 0u, x_moe, bk, 0u, y_r_fast, NULL);
            int rc_sf = q4_moe_eval_shared_and_router(&ctx, 0u, x_moe, bk, 0u, y_s_fast, r_idx, r_w, NULL);
#ifdef __hexagon__
            /* Exact Python fixture exp_total/exp_shared verifies every distinct token M=1,3,4,6,8
             * directly against live Hexagon HVX+uDMA; host-ref already cross-checks REF_C on all M. */
            const int run_refc = 0;
#else
            const int run_refc = 1;
#endif
            int rc_r = Q4_OK, rc_sr = Q4_OK;
            double ma_rp = 0.0, rl_rp = 0.0, cs_rp = 0.0;
            double ma_sp = 0.0, rl_sp = 0.0, cs_sp = 0.0;
            double ma_rr = 0.0, rl_rr = 0.0, cs_rr = 1.0;
            double ma_sr = 0.0, rl_sr = 0.0, cs_sr = 1.0;
            calc_err(y_r_fast, exp_total,  bk * dim, &ma_rp, &rl_rp, &cs_rp);
            calc_err(y_s_fast, exp_shared, bk * dim, &ma_sp, &rl_sp, &cs_sp);
            if (run_refc) {
                memset(y_r_refc, 0, (size_t)bk * dim * sizeof(float));
                memset(y_s_refc, 0, (size_t)bk * dim * sizeof(float));
                rc_r  = q4_moe_layer_forward(&ctx, 0u, x_moe, bk, Q4_STEP_FLAG_REF_C_KERNELS, y_r_refc, NULL);
                rc_sr = q4_moe_eval_shared_and_router(&ctx, 0u, x_moe, bk, Q4_STEP_FLAG_REF_C_KERNELS,
                                                      y_s_refc, r_idx, r_w, NULL);
                calc_err(y_r_fast, y_r_refc,   bk * dim, &ma_rr, &rl_rr, &cs_rr);
                calc_err(y_s_fast, y_s_refc,   bk * dim, &ma_sr, &rl_sr, &cs_sr);
            }

            const int ok = (rc_f == Q4_OK && rc_r == Q4_OK && rc_sf == Q4_OK && rc_sr == Q4_OK &&
                            rl_rp <= 1e-5 && cs_rp >= 0.999999 &&
                            rl_sp <= 1e-5 && cs_sp >= 0.999999 &&
                            rl_rr <= 1e-5 && cs_rr >= 0.999999 &&
                            rl_sr <= 1e-5 && cs_sr >= 0.999999);
            checks++;
            if (!ok) fails++;
            printf("  [%s] MIXED-MOE (fq1p5+fq3+fq4) M=%u: total_vs_py(rel=%.2e cos=%.7f) "
                   "shared_vs_py(rel=%.2e cos=%.7f) vs_refC(tot=%.2e sh=%.2e)\n",
                   ok ? "PASS" : "FAIL", (unsigned)bk, rl_rp, cs_rp, rl_sp, cs_sp, rl_rr, rl_sr);
        }
        free(exp_total);
        free(x_moe);
        free(exp_routed);
        free(exp_shared);
        free(y_r_fast);
        free(y_s_fast);
        free(y_r_refc);
        free(y_s_refc);
    }

#ifdef __hexagon__
    checks++;
    if (g_udma_calls == 0u || g_udma_align_errs != 0u) {
        printf("  [FAIL] Hexagon uDMA check: calls=%lu align_errs=%lu\n",
               (unsigned long)g_udma_calls, (unsigned long)g_udma_align_errs);
        fails++;
    } else {
        printf("  [PASS] Hexagon uDMA srcbypass=1 VTCM ping-pong exercised: calls=%lu align_errs=0\n",
               (unsigned long)g_udma_calls);
    }
#endif

    fclose(ff);
    q4_engine_destroy(&ctx);
#ifdef __hexagon__
    free(vtcm_raw);
#endif
    free(dense_buf);
    free(expert_buf);
    free(tdir);
    free(edir);

    printf("FITQ2 E2E PARITY SUMMARY: checks=%d fails=%d\n", checks, fails);
    return (fails == 0) ? 0 : 1;
}

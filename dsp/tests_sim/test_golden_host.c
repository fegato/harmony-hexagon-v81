/* test_golden_host.c - Stage 1 Real-Weight Golden Parity & Edge-Case Suite.
 *
 * Links the EXACT SAME portable C11 engine sources used inside libq4_dsp_skel.so
 * (q4_iq_tables.c, q4_dequant_ref.c, q4_matmul.c, q4_engine.c, deltanet_hmx.c,
 *  qsa_attn.c, moe_fused.c, spec_draft.c) and validates against the real-weight
 * golden fixtures in models/golden/ (qwen4_iq3xxs.q4rm + engram_bf16.q4e + dflash2_q8.q4d).
 *
 * Memory-friendly: loads resident dense/lm_head/mtp-dense/dflash2-transformer buffers
 * (~2.2 GB total) and streams routed experts, token_embd, engram rows, and DFlash2
 * codebooks on demand via pread() callbacks!
 *
 * Usage:
 *   ./test_golden_host [models_dir] [--quick] [--dflash-q4]
 */
#define _POSIX_C_SOURCE 200809L
#include "q4_dsp_internal.h"
#include "q4_vision.h"
#include "q4_fitq_v81.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <pthread.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static void *load_file_exact(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[ERR] cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    void *p = malloc((size_t)sz + 1u);
    if (!p) { fclose(f); return NULL; }
    if (sz > 0 && fread(p, 1, (size_t)sz, f) != (size_t)sz) {
        free(p); fclose(f); return NULL;
    }
    fclose(f);
    if (out_sz) *out_sz = (size_t)sz;
    return p;
}

typedef struct {
    double cos_sim;
    float  max_abs;
    double l2_rel;
} cmp_stat_t;

static cmp_stat_t cmp_f32(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    float ma = 0.0f;
    for (size_t i = 0; i < n; i++) {
        double da = (double)a[i], db = (double)b[i];
        dot   += da * db;
        na    += da * da;
        nb    += db * db;
        double df = da - db;
        diff2 += df * df;
        float af = fabsf(a[i] - b[i]);
        if (af > ma) ma = af;
    }
    cmp_stat_t s;
    s.max_abs = ma;
    if (na == 0.0 && nb == 0.0) {
        s.cos_sim = 1.0;
        s.l2_rel  = 0.0;
    } else {
        s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
        s.l2_rel  = (nb > 0.0) ? sqrt(diff2 / nb) : sqrt(diff2);
    }
    return s;
}

/* ---- PLE exact 64-bit n-gram hash + on-demand BF16 pread ---- */
static void ple_hash_16(const q4_engram_header_t *eh, const uint32_t hist3[3], uint32_t out16[16]) {
    uint64_t sh[3];
    for (int s = 0; s < 3; s++) {
        int ok = 1;
        for (int q = 2 - s; q < 2; q++) {
            if (hist3[q] == eh->eos_token_id) { ok = 0; break; }
        }
        sh[s] = (uint64_t)(ok ? hist3[2 - s] : eh->eos_token_id);
    }
    uint64_t mix2 = (sh[0] * eh->multipliers[0]) ^ (sh[1] * eh->multipliers[1]);
    uint64_t mix3 = mix2 ^ (sh[2] * eh->multipliers[2]);
    for (int hh = 0; hh < 8; hh++) {
        out16[hh]     = (uint32_t)(mix2 % eh->head_vocab[hh]     + eh->head_offsets[hh]);
        out16[8 + hh] = (uint32_t)(mix3 % eh->head_vocab[8 + hh] + eh->head_offsets[8 + hh]);
    }
}

static int ple_gather_f32(int fd_e, const q4_engram_header_t *eh,
                          const uint32_t ids[16], float out_2048[2048]) {
    uint16_t row_bf16[128];
    for (int h = 0; h < 16; h++) {
        uint64_t off = eh->data_offset + (uint64_t)ids[h] * (uint64_t)eh->row_bytes;
        if (pread_all(fd_e, row_bf16, 256u, off) != 0) return -1;
        for (int j = 0; j < 128; j++) {
            out_2048[h * 128 + j] = q4_bf16_to_f32_bits(row_bf16[j]);
        }
    }
    return 0;
}

/* ---- Callbacks for streaming experts, token_embd, and DFlash2 codebooks ---- */
typedef struct {
    int fd_rm;
    int fd_df;
    const q4_rm_header_t      *rm_hdr;
    const q4_dflash2_header_t *df_hdr;
} io_ctx_t;

static const uint8_t *cb_load_expert(void *user, uint32_t layer_id, uint32_t expert_id,
                                     const q4_expert_desc_t *ed,
                                     uint8_t *scratch, size_t cap) {
    (void)layer_id; (void)expert_id;
    io_ctx_t *io = (io_ctx_t *)user;
    if (!io || io->fd_rm < 0 || !ed || ed->total_bytes > cap) return NULL;
    if (pread_all(io->fd_rm, scratch, ed->total_bytes, ed->file_offset) != 0) return NULL;
    return scratch;
}

static int cb_load_row(void *user, uint32_t tid, uint32_t row_idx, float *out_f32, uint32_t n_cols) {
    io_ctx_t *io = (io_ctx_t *)user;
    if (tid == Q4_TID_TOKEN_EMBD) {
        uint16_t raw[2048];
        uint64_t off = io->rm_hdr->embd_data_off + (uint64_t)row_idx * 4096ULL;
        if (pread_all(io->fd_rm, raw, 4096u, off) != 0) return Q4_ERR_MISS_IO_FAIL;
        for (uint32_t i = 0u; i < n_cols; i++) out_f32[i] = q4_bf16_to_f32_bits(raw[i]);
        return Q4_OK;
    }
    if ((tid == Q4_TID_DF_SEL_PRED_CB || tid == Q4_TID_DF_SEL_SUCC_CB) && io->fd_df >= 0 && io->df_hdr) {
        uint64_t base = (tid == Q4_TID_DF_SEL_PRED_CB) ? io->df_hdr->codebook_pred_off
                                                       : io->df_hdr->codebook_succ_off;
        uint32_t rb = io->df_hdr->codebook_row_bytes;
        uint8_t raw[1024];
        if (rb > sizeof(raw)) return Q4_ERR_INVALID_ARG;
        if (pread_all(io->fd_df, raw, rb, base + (uint64_t)row_idx * rb) != 0) {
            return Q4_ERR_MISS_IO_FAIL;
        }
        return q4_dequant_row_ref((uint16_t)io->df_hdr->codebook_qtype, Q4_LAYOUT_GGML_RAW,
                                  0u, 0, raw, NULL, 0u, n_cols, out_f32);
    }
    return Q4_ERR_INVALID_ARG;
}

/* ---- Golden Debug Hook Checker ---- */
typedef struct {
    const char *golden_dir;
    const char *prefix; /* "tok1" or "seq4" */
    int         fails;
    int         checks;
} gchk_t;

static void check_golden_f32(gchk_t *g, const char *fname, const float *got,
                             size_t n_elems, double min_cos, float max_abs_lim) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s_%s", g->golden_dir, g->prefix, fname);
    size_t sz = 0;
    float *ref = (float *)load_file_exact(path, &sz);
    if (!ref) { g->fails++; return; }
    if (sz != n_elems * sizeof(float)) {
        printf("  [FAIL] %s_%s: size got=%zu exp=%zu\n", g->prefix, fname, n_elems * 4u, sz);
        free(ref); g->fails++; return;
    }
    cmp_stat_t st = cmp_f32(got, ref, n_elems);
    int ok = (st.cos_sim >= min_cos) && (max_abs_lim <= 0.0f || st.max_abs <= max_abs_lim);
    printf("  [%s] %-36s cos=%.7f  max_abs=%.3e  l2_rel=%.3e\n",
           ok ? "PASS" : "FAIL", fname, st.cos_sim, st.max_abs, st.l2_rel);
    g->checks++;
    if (!ok) g->fails++;
    free(ref);
}

static void check_golden_i32(gchk_t *g, const char *fname, const int32_t *got, size_t n_elems) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s_%s", g->golden_dir, g->prefix, fname);
    size_t sz = 0;
    int32_t *ref = (int32_t *)load_file_exact(path, &sz);
    if (!ref) { g->fails++; return; }
    int eq = (sz == n_elems * sizeof(int32_t)) && (memcmp(got, ref, sz) == 0);
    printf("  [%s] %-36s exact_i32 (%zu elems)", eq ? "PASS" : "FAIL", fname, n_elems);
    if (!eq && sz == n_elems * 4u) {
        printf(" got=[");
        for (size_t i = 0; i < n_elems && i < 8; i++) printf("%s%d", i?",":"", got[i]);
        printf("] exp=[");
        for (size_t i = 0; i < n_elems && i < 8; i++) printf("%s%d", i?",":"", ref[i]);
        printf("]");
    }
    printf("\n");
    g->checks++;
    if (!eq) g->fails++;
    free(ref);
}

static void on_dbg_tensor(void *user, const char *name, uint32_t lid,
                          const void *data, size_t bytes) {
    gchk_t *g = (gchk_t *)user;
    if (!g || !g->prefix) return;
    int is_tok1 = (strcmp(g->prefix, "tok1") == 0);

    if (is_tok1 && strcmp(name, "token_embd") == 0) {
        check_golden_f32(g, "token_embd.f32", (const float *)data, bytes / 4u, 0.999999, 1e-6f);
    } else if (lid == 0u) {
        if (is_tok1 && strcmp(name, "deltanet_in") == 0)
            check_golden_f32(g, "layer0_deltanet_in.f32", (const float *)data, 2048u, 0.99999, 1e-3f);
        else if (is_tok1 && strcmp(name, "deltanet_beta") == 0)
            check_golden_f32(g, "layer0_deltanet_beta.f32", (const float *)data, 32u, 0.99999, 1e-4f);
        else if (is_tok1 && strcmp(name, "deltanet_gate") == 0)
            check_golden_f32(g, "layer0_deltanet_gate.f32", (const float *)data, 32u, 0.99999, 1e-4f);
        else if (is_tok1 && strcmp(name, "deltanet_o") == 0)
            check_golden_f32(g, "layer0_deltanet_o.f32", (const float *)data, 4096u, 0.99999, 1e-3f);
        else if (strcmp(name, "deltanet_out") == 0)
            check_golden_f32(g, "layer0_deltanet_out.f32", (const float *)data, 2048u, 0.99999, 2e-3f);
        else if (strcmp(name, "deltanet_conv_state") == 0)
            check_golden_f32(g, "layer0_deltanet_conv_state.f32", (const float *)data, 3u * 8192u, 0.99999, 2e-3f);
        else if (strcmp(name, "deltanet_state_h0") == 0)
            check_golden_f32(g, "layer0_deltanet_state_h0.f32", (const float *)data, 128u * 128u, 0.99999, 2e-3f);
        else if (is_tok1 && strcmp(name, "moe_in") == 0)
            check_golden_f32(g, "layer0_moe_in.f32", (const float *)data, 2048u, 0.99999, 2e-3f);
        else if (is_tok1 && strcmp(name, "moe_router_logits") == 0)
            check_golden_f32(g, "layer0_moe_router_logits.f32", (const float *)data, 256u, 0.99999, 2e-3f);
        else if (strcmp(name, "moe_topk_idx") == 0)
            check_golden_i32(g, "layer0_moe_topk_idx.i32", (const int32_t *)data, 8u);
        else if (strcmp(name, "moe_topk_weights") == 0)
            check_golden_f32(g, "layer0_moe_topk_weights.f32", (const float *)data, 8u, 0.99999, 1e-3f);
        else if (is_tok1 && strcmp(name, "moe_routed_out") == 0)
            check_golden_f32(g, "layer0_moe_routed_out.f32", (const float *)data, 2048u, 0.99999, 5e-3f);
        else if (is_tok1 && strcmp(name, "moe_shared_out") == 0)
            check_golden_f32(g, "layer0_moe_shared_out.f32", (const float *)data, 2048u, 0.99999, 5e-3f);
        else if (strcmp(name, "moe_out") == 0)
            check_golden_f32(g, "layer0_moe_out.f32", (const float *)data, 2048u, 0.99999, 5e-3f);
        else if (is_tok1 && strcmp(name, "layer_residual") == 0)
            check_golden_f32(g, "layer0_residual.f32", (const float *)data, 8192u, 0.99999, 5e-3f);
    } else if (lid == 1u) {
        if (strcmp(name, "layer1_ple_gate") == 0)
            check_golden_f32(g, "layer1_ple_gate.f32", (const float *)data, 4u, 0.99999, 1e-4f);
        else if (is_tok1 && strcmp(name, "layer1_ple_conv") == 0)
            check_golden_f32(g, "layer1_ple_conv.f32", (const float *)data, 8192u, 0.99999, 2e-3f);
        else if (strcmp(name, "layer1_ple_out") == 0)
            check_golden_f32(g, "layer1_ple_out.f32", (const float *)data, 8192u, 0.99999, 5e-3f);
        else if (is_tok1 && strcmp(name, "layer_residual") == 0)
            check_golden_f32(g, "layer1_residual.f32", (const float *)data, 8192u, 0.99999, 5e-3f);
    } else if (lid == 3u) {
        if (is_tok1 && strcmp(name, "qsa_in") == 0)
            check_golden_f32(g, "layer3_qsa_in.f32", (const float *)data, 2048u, 0.99999, 5e-3f);
        else if (strcmp(name, "qsa_indexer_scores") == 0)
            check_golden_f32(g, "layer3_qsa_indexer_scores.f32", (const float *)data, bytes / 4u, 0.9999, 0.0f);
        else if (strcmp(name, "qsa_indexer_idx") == 0)
            check_golden_i32(g, "layer3_qsa_indexer_idx.i32", (const int32_t *)data, bytes / 4u);
        else if (strcmp(name, "qsa_out") == 0)
            check_golden_f32(g, "layer3_qsa_out.f32", (const float *)data, 2048u, 0.99999, 5e-3f);
        else if (strcmp(name, "moe_topk_idx") == 0)
            check_golden_i32(g, "layer3_moe_topk_idx.i32", (const int32_t *)data, 8u);
        else if (strcmp(name, "moe_topk_weights") == 0)
            check_golden_f32(g, "layer3_moe_topk_weights.f32", (const float *)data, 8u, 0.99999, 1e-3f);
        else if (strcmp(name, "moe_out") == 0)
            check_golden_f32(g, "layer3_moe_out.f32", (const float *)data, 2048u, 0.99999, 5e-3f);
        else if (is_tok1 && strcmp(name, "layer_residual") == 0)
            check_golden_f32(g, "layer3_residual.f32", (const float *)data, 8192u, 0.99999, 1e-2f);
    } else if (lid == 39u && is_tok1 && strcmp(name, "layer_residual") == 0) {
        check_golden_f32(g, "layer39_residual.f32", (const float *)data, 8192u, 0.9999, 5e-2f);
    } else if (lid == Q4_LAYER_GLOBAL) {
        if (strcmp(name, "final_residual") == 0)
            check_golden_f32(g, "final_residual.f32", (const float *)data, 8192u, 0.9999, 5e-2f);
        else if (strcmp(name, "final_hidden") == 0)
            check_golden_f32(g, "final_hidden.f32", (const float *)data, 2048u, 0.9999, 5e-2f);
        else if (is_tok1 && strcmp(name, "dflash2_tap_row") == 0)
            check_golden_f32(g, "dflash2_tap_row.f32", (const float *)data, 10240u, 0.9999, 5e-2f);
        else if (strcmp(name, "final_logits") == 0)
            check_golden_f32(g, "final_logits.f32", (const float *)data, Q4_VOCAB_SIZE, 0.9999, 5e-2f);
    }
}

/* ---- Standalone unit checks: 1M RoPE precision, K8V4_G64 KV, TILE32, W1_SIGN ---- */
static int run_unit_checks(void) {
    int fails = 0;
    printf("=== [0] Unit checks (1M RoPE precision, TILE32, W1_SIGN, K8V4_G64) ===\n");

    /* 1M-context RoPE precision guard: compare q4_rope_neox_f32 at pos=1,048,575 vs long double! */
    double inv_f[32];
    for (int p = 0; p < 32; p++) inv_f[p] = pow(10000000.0, -2.0 * (double)p / 64.0);
    float x_got[64], x_ref[64];
    for (int i = 0; i < 64; i++) {
        x_got[i] = x_ref[i] = sinf((float)(i * 7 + 3) * 0.13f);
    }
    const uint32_t pos1m = 1048575u;
    q4_rope_neox_f32(x_got, 64u, inv_f, (int32_t)pos1m, (int32_t)pos1m, (int32_t)pos1m, 0);
    const long double two_pi_ld = 6.283185307179586476925286766559005768L;
    for (int p = 0; p < 32; p++) {
        long double ang = fmodl((long double)pos1m * (long double)inv_f[p], two_pi_ld);
        double c = (double)cosl(ang), s = (double)sinl(ang);
        double a = x_ref[p], b = x_ref[p + 32];
        x_ref[p]      = (float)(a * c - b * s);
        x_ref[p + 32] = (float)(a * s + b * c);
    }
    cmp_stat_t rs = cmp_f32(x_got, x_ref, 64u);
    int r_ok = (rs.max_abs < 1e-6f);
    printf("  [%s] RoPE pos=1,048,575 vs long-double  cos=%.9f  max_abs=%.3e\n",
           r_ok ? "PASS" : "FAIL", rs.cos_sim, rs.max_abs);
    if (!r_ok) fails++;

    /* Arm 11 Vision Phase-2: Interleaved 3D M-RoPE [11,11,10] + t==h==w 1D exact + EMBD_OVERRIDE */
    {
        float xm[256], xr[256], x1d[256], xeq[256];
        for (int i = 0; i < 256; i++) {
            float v = sinf((float)(i * 11 + 5) * 0.09f) * 1.3f;
            xm[i] = xr[i] = x1d[i] = xeq[i] = v;
        }
        const int32_t pt = 12, ph = 18, pw = 25;
        q4_rope_neox_f32(xm, 64u, inv_f, pt, ph, pw, 1);
        int cnt[3] = {0, 0, 0};
        for (int p = 0; p < 32; p++) {
            int ax = p % 3;
            cnt[ax]++;
            int32_t pp = (ax == 0) ? pt : ((ax == 1) ? ph : pw);
            long double ang = fmodl((long double)pp * (long double)inv_f[p], two_pi_ld);
            double c = (double)cosl(ang), s = (double)sinl(ang);
            double a = xr[p], b = xr[p + 32];
            xr[p]      = (float)(a * c - b * s);
            xr[p + 32] = (float)(a * s + b * c);
        }
        cmp_stat_t ms = cmp_f32(xm, xr, 256u);
        int tail_exact = (memcmp(xm + 64, xr + 64, 192u * sizeof(float)) == 0);
        q4_rope_neox_f32(x1d, 64u, inv_f, 42, 42, 42, 0);
        q4_rope_neox_f32(xeq, 64u, inv_f, 42, 42, 42, 1);
        int eq_1d = (memcmp(x1d, xeq, 256u * sizeof(float)) == 0);
        /* Verify 1M-scale interleaved 3D M-RoPE as well */
        float xm1m[64], xr1m[64];
        for (int i = 0; i < 64; i++) xm1m[i] = xr1m[i] = cosf((float)(i * 5 + 1) * 0.17f);
        const int32_t p3[3] = { 1048500, 1048503, 1048507 };
        q4_rope_neox_f32(xm1m, 64u, inv_f, p3[0], p3[1], p3[2], 1);
        for (int p = 0; p < 32; p++) {
            long double ang = fmodl((long double)p3[p % 3] * (long double)inv_f[p], two_pi_ld);
            double c = (double)cosl(ang), s = (double)sinl(ang);
            double a = xr1m[p], b = xr1m[p + 32];
            xr1m[p] = (float)(a * c - b * s);
            xr1m[p + 32] = (float)(a * s + b * c);
        }
        cmp_stat_t ms1m = cmp_f32(xm1m, xr1m, 64u);
        int mr_ok = (cnt[0] == 11 && cnt[1] == 11 && cnt[2] == 10 &&
                     ms.max_abs < 1e-6f && ms1m.max_abs < 1e-6f && tail_exact && eq_1d);
        printf("  [%s] M-RoPE 3D [11,11,10] + 1D eq       max_abs=%.3e  1M=%.3e  tail=%d  eq1d=%d\n",
               mr_ok ? "PASS" : "FAIL", ms.max_abs, ms1m.max_abs, tail_exact, eq_1d);
        if (!mr_ok) fails++;

        /* Verify Q4_STEP_FLAG_EMBD_OVERRIDE skips token_embd while tokens_vaddr keeps 248056! */
        q4_engine_ctx_t dummy_ctx;
        memset(&dummy_ctx, 0, sizeof(dummy_ctx));
        uint32_t vis_toks[2] = { 248053u, 248056u };
        float *ov_in  = (float *)malloc(2u * Q4_HIDDEN_SIZE * sizeof(float));
        float *ov_out = (float *)malloc(2u * Q4_HIDDEN_SIZE * sizeof(float));
        uint16_t *ov_f16 = (uint16_t *)malloc(2u * Q4_HIDDEN_SIZE * sizeof(uint16_t));
        for (size_t i = 0; i < 2u * Q4_HIDDEN_SIZE; i++) {
            ov_in[i]  = sinf((float)i * 0.013f) * 2.5f;
            ov_f16[i] = q4_f32_to_f16_bits(ov_in[i]);
        }
        q4_cmd_t vc;
        memset(&vc, 0, sizeof(vc));
        vc.flags         = Q4_STEP_FLAG_EMBD_OVERRIDE | Q4_STEP_FLAG_MROPE_3D;
        vc.tokens_vaddr  = (uint64_t)(uintptr_t)vis_toks;
        vc.embd_in_vaddr = (uint64_t)(uintptr_t)ov_in;
        int rc_f32 = q4_load_token_embd_f32(&dummy_ctx, &vc, 2u, ov_out);
        int eq_f32 = (rc_f32 == Q4_OK) && (memcmp(ov_in, ov_out, 2u * Q4_HIDDEN_SIZE * sizeof(float)) == 0);
        vc.embd_in_vaddr = (uint64_t)(uintptr_t)ov_f16;
        vc.arg[7] = 4ULL; /* FP16 override */
        int rc_f16 = q4_load_token_embd_f32(&dummy_ctx, &vc, 2u, ov_out);
        float f16_max = 0.0f;
        for (size_t i = 0; i < 2u * Q4_HIDDEN_SIZE; i++) {
            float d = fabsf(ov_out[i] - q4_f16_to_f32_bits(ov_f16[i]));
            if (d > f16_max) f16_max = d;
        }
        int ov_ok = eq_f32 && (rc_f16 == Q4_OK) && (f16_max == 0.0f) && (vis_toks[1] == 248056u);
        printf("  [%s] EMBD_OVERRIDE (F32+F16, tok=248056) eq_f32=%d  f16_err=%.1e\n",
               ov_ok ? "PASS" : "FAIL", eq_f32, f16_max);
        if (!ov_ok) fails++;
        free(ov_in); free(ov_out); free(ov_f16);
    }

    /* Arm 12 (GDN_FAST=1): Exact 3-step factored 8x8 block WY inverse vs serial forward subst (bt=1,7,8,13,16,24,32) */
    {
        static const uint32_t bts[7] = { 1u, 7u, 8u, 13u, 16u, 24u, 32u };
        float A[32][32], T_got[32][32], T_ref[32][32];
        float max_diff = 0.0f, max_resid = 0.0f;
        for (uint32_t bi = 0u; bi < 7u; bi++) {
            uint32_t bt = bts[bi];
            memset(A, 0, sizeof(A));
            float K[32][128];
            for (uint32_t i = 0u; i < bt; i++) {
                float ss = 0.0f;
                for (uint32_t r = 0u; r < 128u; r++) {
                    float v = sinf((float)((i + 1u) * 31u + r * 17u + bi * 5u) * 0.27f);
                    K[i][r] = v; ss += v * v;
                }
                float inv = 1.0f / sqrtf(ss + 1e-6f);
                for (uint32_t r = 0u; r < 128u; r++) K[i][r] *= inv;
            }
            float G[32], gsum = 0.0f;
            for (uint32_t i = 0u; i < bt; i++) {
                gsum -= 0.08f + 0.04f * (float)(i & 3u);
                G[i] = gsum;
                float beta_i = 0.4f + 0.1f * (float)(i % 5u);
                for (uint32_t j = 0u; j < i; j++) {
                    float d = 0.0f;
                    for (uint32_t r = 0u; r < 128u; r++) d += K[i][r] * K[j][r];
                    A[i][j] = beta_i * expf(G[i] - G[j]) * d;
                }
            }
            q4_gdn_wy_inv_factored8_f32(&A[0][0], &T_got[0][0], bt);
            for (uint32_t i = 0u; i < bt; i++) {
                for (uint32_t j = 0u; j < bt; j++) T_ref[i][j] = (i == j) ? 1.0f : 0.0f;
                for (uint32_t j = 0u; j < i; j++) {
                    float s = 0.0f;
                    for (uint32_t m = j; m < i; m++) s += A[i][m] * T_ref[m][j];
                    T_ref[i][j] = -s;
                }
            }
            for (uint32_t i = 0u; i < bt; i++) {
                for (uint32_t j = 0u; j < bt; j++) {
                    float d = fabsf(T_got[i][j] - T_ref[i][j]);
                    if (d > max_diff) max_diff = d;
                    float prod = T_got[i][j];
                    for (uint32_t m = j; m < i; m++) prod += A[i][m] * T_got[m][j];
                    float rd = fabsf(prod - ((i == j) ? 1.0f : 0.0f));
                    if (rd > max_resid) max_resid = rd;
                }
            }
        }
        int wy_ok = (max_diff <= 1e-6f && max_resid <= 1e-6f);
        printf("  [%s] GDN_FAST factored8 WY (bt=1..32)   max_diff=%.3e  resid=%.3e\n",
               wy_ok ? "PASS" : "FAIL", max_diff, max_resid);
        if (!wy_ok) fails++;
    }

    /* FWHT-64 canonical balanced Rademacher involution check */
    float fw_in[256], fw_rt[256];
    for (int i = 0; i < 256; i++) fw_in[i] = fw_rt[i] = cosf((float)i * 0.37f) * 1.7f;
    q4_fwht_apply_ref(fw_rt, 256u, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
    /* Remember S*H is orthogonal symmetric? (H*S)^T = S*H; check norm preservation + inverse */
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < 256; i++) { n0 += fw_in[i] * fw_in[i]; n1 += fw_rt[i] * fw_rt[i]; }
    int fw_ok = fabs(n0 - n1) / n0 < 1e-6;
    printf("  [%s] FWHT-64 Rademacher norm preserve  rel_err=%.3e\n",
           fw_ok ? "PASS" : "FAIL", fabs(n0 - n1) / n0);
    if (!fw_ok) fails++;

    /* TILE32 W4_G64 pack -> dequant round-trip check with scale_exp_bias=+7 (non-FTZ) */
    const uint32_t K = 256u;
    size_t tb = q4_tile32_bytes(Q4_QT_HVX_W4_G64, K);
    uint8_t *tile = (uint8_t *)calloc(1, tb);
    uint32_t r_test = 13u;
    uint8_t *qr = tile + r_test * (K / 2u);
    uint8_t *sr = tile + 16u * K + r_test * (K / 64u) * 2u;
    for (uint32_t g = 0u; g < 4u; g++) {
        /* stored scale = true_d * 128 */
        uint16_t h = q4_f32_to_f16_bits(0.01f * (float)(g + 1u) * 128.0f);
        sr[2u * g] = (uint8_t)(h & 0xFFu);
        sr[2u * g + 1u] = (uint8_t)(h >> 8);
    }
    for (uint32_t i = 0u; i < 128u; i++) {
        uint8_t qlo = (uint8_t)((i * 3u + 1u) & 15u);
        uint8_t qhi = (uint8_t)((i * 5u + 7u) & 15u);
        qr[i] = (uint8_t)(qlo | (qhi << 4));
    }
    float dq[256];
    int rc = q4_dequant_row_ref(Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7, tile, NULL, r_test, K, dq);
    float max_e = 0.0f;
    for (uint32_t i = 0u; i < 128u; i++) {
        uint8_t qlo = qr[i] & 15u, qhi = qr[i] >> 4;
        uint32_t g0 = (2u * i) >> 6, g1 = (2u * i + 1u) >> 6;
        uint16_t h0 = (uint16_t)(sr[2u * g0] | (sr[2u * g0 + 1u] << 8));
        uint16_t h1 = (uint16_t)(sr[2u * g1] | (sr[2u * g1 + 1u] << 8));
        /* Match hw_quant/hvx_quant_ref.h chunk-128B layout: lo[0..127]=lanes 0..127, hi[0..127]=lanes 128..255 */
        float e0 = fabsf(dq[i] - (float)(2 * (int)qlo - 15) * (q4_f16_to_f32_bits(h0) / 128.0f));
        float e1 = fabsf(dq[128u + i] - (float)(2 * (int)qhi - 15) * (q4_f16_to_f32_bits(h1) / 128.0f));
        (void)g0; (void)g1;
        uint32_t gl = i >> 6, gh = (128u + i) >> 6;
        uint16_t hl = (uint16_t)(sr[2u * gl] | (sr[2u * gl + 1u] << 8));
        uint16_t hh = (uint16_t)(sr[2u * gh] | (sr[2u * gh + 1u] << 8));
        e0 = fabsf(dq[i] - (float)(2 * (int)qlo - 15) * (q4_f16_to_f32_bits(hl) / 128.0f));
        e1 = fabsf(dq[128u + i] - (float)(2 * (int)qhi - 15) * (q4_f16_to_f32_bits(hh) / 128.0f));
        if (e0 > max_e) max_e = e0;
        if (e1 > max_e) max_e = e1;
    }
    int t_ok = (rc == Q4_OK && max_e < 1e-7f);
    printf("  [%s] TILE32 W4_G64 (bias=+7 non-FTZ)    max_abs=%.3e (tile_bytes=%zu)\n",
           t_ok ? "PASS" : "FAIL", max_e, tb);
    free(tile);
    if (!t_ok) fails++;

    /* W1_SIGN canonical polarity (bit=1 <=> x >= 0.0f, bitorder="little") + dequant + XNOR */
    float sx[128], sw[128], sdq[128];
    for (int i = 0; i < 128; i++) {
        sx[i] = (i == 0) ? 0.0f : (((i * 11) % 5 < 2) ? -0.5f : 0.7f);
        sw[i] = ((i * 7)  % 3 == 0) ? -1.2f : 0.3f;
    }
    uint8_t bx[16], bw[16];
    q4_pack_w1_sign_f32(sx, 128u, bx);
    q4_pack_w1_sign_f32(sw, 128u, bw);
    int w1_pol_ok = (q4_dequant_row_ref(Q4_QT_HVX_W1_SIGN, Q4_LAYOUT_ROW_MAJOR, 0u, 0,
                                        bx, NULL, 0u, 128u, sdq) == Q4_OK);
    for (int i = 0; i < 128 && w1_pol_ok; i++) {
        uint32_t bit = (uint32_t)((bx[i >> 3] >> (i & 7)) & 1u);
        uint32_t exp_bit = (sx[i] >= 0.0f) ? 1u : 0u;
        float exp_dq = exp_bit ? 1.0f : -1.0f;
        if (bit != exp_bit || sdq[i] != exp_dq) w1_pol_ok = 0;
    }
    int ref_c = 0;
    for (int i = 0; i < 128; i++) ref_c += ((sx[i] >= 0.0f) == (sw[i] >= 0.0f)) ? 1 : -1;
    int mm = 0;
    for (int i = 0; i < 16; i++) mm += __builtin_popcount((uint32_t)(bx[i] ^ bw[i]));
    int got_c = 128 - 2 * mm;
    int w1_ok = w1_pol_ok && (got_c == ref_c);
    printf("  [%s] W1_SIGN polarity+XNOR-popcount   got=%d exp=%d pol=%d\n",
           w1_ok ? "PASS" : "FAIL", got_c, ref_c, w1_pol_ok);
    if (!w1_ok) fails++;

    return fails;
}

/* ---- Multi-threaded Path-3 Hybrid Tier-2 host_offload_bitmap loopback check (#66) ---- */
typedef struct {
    q4_miss_mailbox_t *mb;
    const uint8_t     *exp_payload; /* F32 [2048,512] gate, up, [512,2048] down */
    const q4_expert_desc_t *ed;
    uint32_t           inter;
    int                saw_flag_ok;
    int                offload_cnt;
    int                ready_cnt;
} hybrid_srv_t;

static float silu_u(float x) { return x / (1.0f + expf(-x)); }

static void *hybrid_host_thread(void *vp) {
    hybrid_srv_t *hs = (hybrid_srv_t *)vp;
    q4_miss_mailbox_t *mb = hs->mb;
    while (__atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE) == 0ULL) {
        struct timespec ts = { 0, 50000 };
        nanosleep(&ts, NULL);
    }
    uint32_t K = mb->batch_k;
    uint32_t nm = mb->n_misses;
    hs->saw_flag_ok = ((mb->req_flags & (1u << 1)) != 0u);
    const float *cx = (const float *)(uintptr_t)mb->cpu_x_moe_dsp_vaddr;
    const float *cw = cx + (size_t)K * 2048u;
    float *cy = (float *)(uintptr_t)mb->cpu_y_out_dsp_vaddr;
    memset(cy, 0, (size_t)K * 2048u * sizeof(float));

    const float *wg = (const float *)(hs->exp_payload + hs->ed->gate_off);
    const float *wu = (const float *)(hs->exp_payload + hs->ed->up_off);
    const float *wd = (const float *)(hs->exp_payload + hs->ed->down_off);
    uint32_t inter = hs->inter;

    /* Split misses: even m -> CPU offload into cy, odd m -> ready via slot_dsp_vaddr! */
    for (uint32_t m = 0u; m < nm; m++) {
        if ((m & 1u) == 0u) {
            for (uint32_t t = 0u; t < K; t++) {
                float wt = cw[(size_t)m * K + t];
                if (wt == 0.0f) continue;
                const float *xt = cx + (size_t)t * 2048u;
                float act[16];
                for (uint32_t i = 0u; i < inter; i++) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t d = 0u; d < 2048u; d++) {
                        g += wg[(size_t)i * 2048u + d] * xt[d];
                        u += wu[(size_t)i * 2048u + d] * xt[d];
                    }
                    act[i] = silu_u(g) * u;
                }
                for (uint32_t d = 0u; d < 2048u; d++) {
                    float s = 0.0f;
                    for (uint32_t i = 0u; i < inter; i++) s += wd[(size_t)d * inter + i] * act[i];
                    cy[(size_t)t * 2048u + d] += wt * s;
                }
            }
            hs->offload_cnt++;
        } else {
            mb->entries[m].slot_dsp_vaddr = (uint64_t)(uintptr_t)hs->exp_payload;
            mb->entries[m].assigned_slot  = Q4_SLOT_INVALID;
            __atomic_fetch_or(&mb->host_ready_bitmap[m >> 6], 1ULL << (m & 63u), __ATOMIC_RELEASE);
            hs->ready_cnt++;
        }
    }
    /* Release-OR all offloaded bits strictly after cy is finalized (contract #66!) */
    for (uint32_t m = 0u; m < nm; m += 2u) {
        __atomic_fetch_or(&mb->host_offload_bitmap[m >> 6], 1ULL << (m & 63u), __ATOMIC_RELEASE);
    }
    __atomic_store_n(&mb->host_ack_seq, mb->dsp_req_seq, __ATOMIC_RELEASE);
    return NULL;
}

static int run_hybrid_offload_unit(void) {
    const uint32_t K = 3u, inter = 8u; /* tiny inter=8 makes exact F32 expert check <5ms! */
    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
    hdr.n_experts = 256u; hdr.n_experts_used = 8u;
    hdr.expert_inter_size = inter; hdr.shared_inter_size = inter; hdr.router_scale = 1.0f;

    size_t g_b = (size_t)inter * 2048u * 4u;
    size_t d_b = (size_t)2048u * inter * 4u;
    uint8_t *exp_buf = (uint8_t *)calloc(1, g_b * 2u + d_b);
    float *ef = (float *)exp_buf;
    for (size_t i = 0; i < (g_b * 2u + d_b) / 4u; i++) {
        ef[i] = sinf((float)(i * 13u + 7u) * 0.01f) * 0.05f;
    }

    q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
    for (uint32_t e = 0u; e < 256u; e++) {
        edir[e].total_bytes = (uint32_t)(g_b * 2u + d_b);
        edir[e].gate_off = 0u; edir[e].gate_bytes = (uint32_t)g_b;
        edir[e].up_off = (uint32_t)g_b; edir[e].up_bytes = (uint32_t)g_b;
        edir[e].down_off = (uint32_t)(2u * g_b); edir[e].down_bytes = (uint32_t)d_b;
        edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = Q4_QT_F32;
        edir[e].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }

    float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
    for (uint32_t e = 0u; e < 12u; e++) w_router[e * 2048u + (e % 3u)] = 5.0f - 0.1f * (float)e;
    q4_tensor_desc_t rdesc; memset(&rdesc, 0, sizeof(rdesc));
    rdesc.dims[0] = 2048u; rdesc.dims[1] = 256u; rdesc.n_dims = 2u;
    rdesc.qtype = Q4_QT_F32; rdesc.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    rdesc.tensor_id = Q4_TID_FFN_GATE_INP; rdesc.layer_id = 0u;

    /* Shared cache table: mark expert 0 as HIT, all others as MISS */
    size_t tbl_sz = sizeof(q4_exp_cache_hdr_t) + 256u * sizeof(uint32_t) + sizeof(q4_exp_slot_t);
    uint8_t *tbl = (uint8_t *)calloc(1, tbl_sz);
    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)tbl;
    ch->magic = 0x43584534u; ch->max_slots = 1u;
    ch->n_layers_indexed = 1u; ch->n_experts_per_layer = 256u;
    ch->lookup_table_off = sizeof(q4_exp_cache_hdr_t);
    ch->slots_off = ch->lookup_table_off + 256u * sizeof(uint32_t);
    uint32_t *lu = (uint32_t *)(tbl + ch->lookup_table_off);
    for (uint32_t e = 0u; e < 256u; e++) lu[e] = Q4_SLOT_INVALID;
    lu[0] = 0u;
    q4_exp_slot_t *sl = (q4_exp_slot_t *)(tbl + ch->slots_off);
    sl[0].packed_key = q4_pack_expert_key(0u, 0u);
    sl[0].state = Q4_SLOT_PINNED;
    sl[0].dsp_vaddr = (uint64_t)(uintptr_t)exp_buf;

    q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
    float *cx_buf = (float *)calloc(32u * 2048u + 256u * 32u, sizeof(float));
    float *cy_buf = (float *)calloc(32u * 2048u, sizeof(float));
    mb.cpu_x_moe_dsp_vaddr = (uint64_t)(uintptr_t)cx_buf;
    mb.cpu_y_out_dsp_vaddr = (uint64_t)(uintptr_t)cy_buf;

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    q4_engine_init(&ctx, NULL, NULL, &st, &mb, 8u);
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_router, .desc = &rdesc,
        .k_cols = 2048u, .n_rows = 256u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };

    float *x_in = (float *)calloc(K * 2048u, sizeof(float));
    for (uint32_t t = 0u; t < K; t++) {
        for (uint32_t d = 0u; d < 2048u; d++) x_in[t * 2048u + d] = cosf((float)(t * 31u + d) * 0.03f) * 0.2f;
        x_in[t * 2048u + t] = 2.0f;
    }

    /* Reference: all experts served as hits via exp_buf */
    float *y_ref = (float *)calloc(K * 2048u, sizeof(float));
    float *y_hyb = (float *)calloc(K * 2048u, sizeof(float));
    for (uint32_t e = 0u; e < 256u; e++) {
        lu[e] = 0u; /* wait: packed_key check only passes for e=0, so use static test via host */
    }
    for (uint32_t e = 1u; e < 256u; e++) lu[e] = Q4_SLOT_INVALID;

    /* Run hybrid multi-threaded loopback */
    hybrid_srv_t hs = { &mb, exp_buf, &edir[0], inter, 0, 0, 0 };
    pthread_t th;
    pthread_create(&th, NULL, hybrid_host_thread, &hs);
    q4_prof_t prof; memset(&prof, 0, sizeof(prof));
    int rc = q4_moe_layer_forward(&ctx, 0u, x_in, K, Q4_STEP_FLAG_REF_C_KERNELS, y_hyb, &prof);
    pthread_join(th, NULL);

    /* Compare vs pure single-expert weight (all 256 experts share exp_buf, sum(w[0..7])==1.0 exact!) */
    const float *wg = (const float *)(exp_buf + edir[0].gate_off);
    const float *wu = (const float *)(exp_buf + edir[0].up_off);
    const float *wd = (const float *)(exp_buf + edir[0].down_off);
    for (uint32_t t = 0u; t < K; t++) {
        float act[16];
        for (uint32_t i = 0u; i < inter; i++) {
            float g = 0.0f, u = 0.0f;
            for (uint32_t d = 0u; d < 2048u; d++) {
                g += wg[(size_t)i * 2048u + d] * x_in[t * 2048u + d];
                u += wu[(size_t)i * 2048u + d] * x_in[t * 2048u + d];
            }
            act[i] = silu_u(g) * u;
        }
        for (uint32_t d = 0u; d < 2048u; d++) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < inter; i++) s += wd[(size_t)d * inter + i] * act[i];
            y_ref[t * 2048u + d] = s;
        }
    }
    cmp_stat_t cs = cmp_f32(y_hyb, y_ref, K * 2048u);
    int ok = (rc == Q4_OK && hs.saw_flag_ok && hs.offload_cnt > 0 && hs.ready_cnt > 0 &&
              prof.exp_hits == 1u && prof.exp_sme_offloaded == (uint32_t)hs.offload_cnt &&
              sl[0].ref_count == 0u && cs.max_abs < 1e-5f);
    printf("  [%s] Path-3 hybrid offload loopback     hits=%u miss=%u off=%u rdy=%d max_abs=%.3e cos=%.7f\n",
           ok ? "PASS" : "FAIL", prof.exp_hits, prof.exp_misses,
           prof.exp_sme_offloaded, hs.ready_cnt, cs.max_abs, cs.cos_sim);

    q4_engine_destroy(&ctx);
    free(exp_buf); free(w_router); free(tbl);
    free(cx_buf); free(cy_buf); free(x_in); free(y_ref); free(y_hyb);
    return ok ? 0 : 1;
}

/* ---- Wave-Partitional Prefill unit test (llama.cpp#25294 / #84): bit-exact & 1x UFS read ---- */
typedef struct {
    q4_miss_mailbox_t *mb;
    q4_exp_slot_t     *slots;
    uint32_t           max_slots;
    const uint8_t     *exp_pool;  /* [256] distinct expert payloads */
    size_t             exp_stride;
    int                stop;
    uint32_t           n_waves;
    uint32_t           max_wave_cnt;
    uint32_t           sum_n_hits;
    uint32_t           total_served;
    uint32_t           read_cnt[256];
    int                bad_refcount;
} wave_srv_t;

static void *wave_host_thread(void *vp) {
    wave_srv_t *ws = (wave_srv_t *)vp;
    q4_miss_mailbox_t *mb = ws->mb;
    uint64_t seen = 0ULL;
    while (!__atomic_load_n(&ws->stop, __ATOMIC_ACQUIRE)) {
        uint64_t cur = __atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE);
        if (cur == seen) {
            struct timespec ts = { 0, 20000 };
            nanosleep(&ts, NULL);
            continue;
        }
        seen = cur;
        uint32_t nm = mb->n_misses;
        ws->n_waves++;
        if (nm > ws->max_wave_cnt) ws->max_wave_cnt = nm;
        ws->sum_n_hits   += mb->n_hits;
        ws->total_served += nm;
        /* Verify previous wave unpinned all dynamic slots [2..max_slots-1] before next wave! */
        if (ws->n_waves > 1u) {
            for (uint32_t s = 2u; s < ws->max_slots; s++) {
                if (__atomic_load_n(&ws->slots[s].ref_count, __ATOMIC_ACQUIRE) != 0u) {
                    ws->bad_refcount = 1;
                }
            }
        }
        for (uint32_t m = 0u; m < nm; m++) {
            uint16_t eid = mb->entries[m].expert_id;
            ws->read_cnt[eid]++;
            uint32_t sid = 2u + (m % (ws->max_slots - 2u));
            __atomic_fetch_add(&ws->slots[sid].ref_count, 1u, __ATOMIC_ACQ_REL);
            mb->entries[m].slot_dsp_vaddr = (uint64_t)(uintptr_t)(ws->exp_pool + (size_t)eid * ws->exp_stride);
            mb->entries[m].assigned_slot  = sid;
        }
        mb->host_io_bytes = (uint64_t)nm * (uint64_t)ws->exp_stride;
        /* Publish bits in DESCENDING order when max_slots > 3 to prove canonical y_slots
         * ascending expert_id FP32 summation (#133 #3) is bit-exact invariant to completion order! */
        if (ws->max_slots > 3u) {
            for (uint32_t m = nm; m > 0u; m--) {
                uint32_t idx = m - 1u;
                __atomic_fetch_or(&mb->host_ready_bitmap[idx >> 6], 1ULL << (idx & 63u), __ATOMIC_RELEASE);
            }
        } else {
            for (uint32_t m = 0u; m < nm; m++) {
                __atomic_fetch_or(&mb->host_ready_bitmap[m >> 6], 1ULL << (m & 63u), __ATOMIC_RELEASE);
            }
        }
        __atomic_store_n(&mb->host_ack_seq, cur, __ATOMIC_RELEASE);
    }
    return NULL;
}

static int run_wave_prefill_unit(void) {
    const uint32_t K = 6u, inter = 4u; /* K=6 selects 48 slots -> ~32 unique distinct experts */
    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
    hdr.n_experts = 256u; hdr.n_experts_used = 8u;
    hdr.expert_inter_size = inter; hdr.shared_inter_size = inter; hdr.router_scale = 1.0f;

    const size_t g_b = (size_t)inter * 2048u * sizeof(float);
    const size_t d_b = (size_t)2048u * inter * sizeof(float);
    const size_t stride = g_b * 2u + d_b;
    uint8_t *pool = (uint8_t *)calloc(256u, stride);
    for (uint32_t e = 0u; e < 256u; e++) {
        float *ef = (float *)(pool + (size_t)e * stride);
        float sc = 0.02f * (1.0f + (float)(e % 11u) * 0.1f);
        for (size_t i = 0; i < stride / 4u; i++) {
            ef[i] = sinf((float)(i * 7u + e * 31u + 3u) * 0.017f) * sc;
        }
    }
    q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
    for (uint32_t e = 0u; e < 256u; e++) {
        edir[e].total_bytes = (uint32_t)stride;
        edir[e].gate_off = 0u; edir[e].gate_bytes = (uint32_t)g_b;
        edir[e].up_off = (uint32_t)g_b; edir[e].up_bytes = (uint32_t)g_b;
        edir[e].down_off = (uint32_t)(2u * g_b); edir[e].down_bytes = (uint32_t)d_b;
        edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = Q4_QT_F32;
        edir[e].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }

    /* Route each token t to distinct experts [t*6 .. t*6+7] -> ~38 unique experts! */
    float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
    for (uint32_t t = 0u; t < K; t++) {
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t eid = t * 6u + k;
            w_router[(size_t)eid * 2048u + t] = 10.0f - 0.1f * (float)k;
        }
    }
    q4_tensor_desc_t rdesc; memset(&rdesc, 0, sizeof(rdesc));
    rdesc.dims[0] = 2048u; rdesc.dims[1] = 256u; rdesc.n_dims = 2u;
    rdesc.qtype = Q4_QT_F32; rdesc.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    rdesc.tensor_id = Q4_TID_FFN_GATE_INP; rdesc.layer_id = 0u;

    float *x_in = (float *)calloc(K * 2048u, sizeof(float));
    for (uint32_t t = 0u; t < K; t++) {
        for (uint32_t d = 0u; d < 2048u; d++) x_in[t * 2048u + d] = cosf((float)(t * 17u + d) * 0.02f) * 0.05f;
        x_in[t * 2048u + t] = 5.0f;
    }
    float *y_single = (float *)calloc(K * 2048u, sizeof(float));
    float *y_waved  = (float *)calloc(K * 2048u, sizeof(float));

    /* Run A (single-wave baseline: max_slots = 128, n_pinned = 2, dyn = 126 -> cap = 32;
     * use static max_slots=128 vs tight max_slots=16 where dyn=14 -> cap=7!)
     * Actually compare tight max_slots=16 (wave_cap=7 -> ~6 waves) vs max_slots=2 (single wave)! */
    const uint32_t cfgs[2] = { 2u, 16u };
    float *outs[2] = { y_single, y_waved };
    wave_srv_t srvs[2];
    q4_prof_t profs[2];
    int rcs[2] = { -1, -1 };
    int all_zero_rc = 1;

    for (int ci = 0; ci < 2; ci++) {
        uint32_t ms = cfgs[ci];
        size_t tbl_sz = sizeof(q4_exp_cache_hdr_t) + 256u * sizeof(uint32_t) + ms * sizeof(q4_exp_slot_t);
        uint8_t *tbl = (uint8_t *)calloc(1, tbl_sz);
        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)tbl;
        ch->magic = 0x43584534u; ch->max_slots = ms; ch->n_pinned_slots = 2u;
        ch->n_layers_indexed = 1u; ch->n_experts_per_layer = 256u;
        ch->lookup_table_off = sizeof(q4_exp_cache_hdr_t);
        ch->slots_off = ch->lookup_table_off + 256u * sizeof(uint32_t);
        uint32_t *lu = (uint32_t *)(tbl + ch->lookup_table_off);
        for (uint32_t e = 0u; e < 256u; e++) lu[e] = Q4_SLOT_INVALID;
        q4_exp_slot_t *sl = (q4_exp_slot_t *)(tbl + ch->slots_off);
        /* Experts 0 and 1 are pinned hits; remaining ~36 unique experts are cold misses! */
        for (uint32_t e = 0u; e < 2u; e++) {
            lu[e] = e;
            sl[e].packed_key = q4_pack_expert_key(0u, (uint16_t)e);
            sl[e].state      = Q4_SLOT_PINNED;
            sl[e].dsp_vaddr  = (uint64_t)(uintptr_t)(pool + (size_t)e * stride);
        }
        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
        st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, &mb, 8u);
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
            .data = (const uint8_t *)w_router, .desc = &rdesc,
            .k_cols = 2048u, .n_rows = 256u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };

        memset(&srvs[ci], 0, sizeof(srvs[ci]));
        srvs[ci].mb = &mb; srvs[ci].slots = sl;
        srvs[ci].max_slots = (ms > 2u) ? ms : 3u;
        srvs[ci].exp_pool = pool; srvs[ci].exp_stride = stride;
        /* For single-wave ms=2, use Q4_SLOT_INVALID so server doesn't touch slot 2. */
        q4_exp_slot_t dummy_sl[3]; memset(dummy_sl, 0, sizeof(dummy_sl));
        if (ms == 2u) srvs[ci].slots = dummy_sl;

        pthread_t th;
        pthread_create(&th, NULL, wave_host_thread, &srvs[ci]);
        memset(&profs[ci], 0, sizeof(profs[ci]));
        rcs[ci] = q4_moe_layer_forward(&ctx, 0u, x_in, K, Q4_STEP_FLAG_REF_C_KERNELS, outs[ci], &profs[ci]);
        __atomic_store_n(&srvs[ci].stop, 1, __ATOMIC_RELEASE);
        pthread_join(th, NULL);

        for (uint32_t s = 0u; s < ms; s++) {
            if (sl[s].ref_count != 0u) all_zero_rc = 0;
        }
        q4_engine_destroy(&ctx);
        free(tbl);
    }

    int read_once_ok = 1;
    uint32_t uniq_miss = 0u;
    for (uint32_t e = 0u; e < 256u; e++) {
        if (srvs[1].read_cnt[e] > 1u) read_once_ok = 0;
        if (srvs[1].read_cnt[e] == 1u) uniq_miss++;
        if (srvs[1].read_cnt[e] != srvs[0].read_cnt[e]) read_once_ok = 0;
    }
    int bit_exact = (memcmp(y_single, y_waved, (size_t)K * 2048u * sizeof(float)) == 0);
    cmp_stat_t cs = cmp_f32(y_waved, y_single, K * 2048u);
    int ok = (rcs[0] == Q4_OK && rcs[1] == Q4_OK &&
              srvs[0].n_waves == 1u && srvs[1].n_waves >= 4u &&
              srvs[1].max_wave_cnt <= 7u &&
              srvs[1].sum_n_hits == profs[1].exp_hits && profs[1].exp_hits == 2u &&
              srvs[1].total_served == uniq_miss && uniq_miss == profs[1].exp_misses &&
              profs[1].ufs_bytes_read == profs[0].ufs_bytes_read &&
              read_once_ok && !srvs[1].bad_refcount && all_zero_rc && bit_exact);
    printf("  [%s] Wave-partitional prefill (K=%u)     waves=%u max_w=%u miss=%u hits_sum=%u read1x=%d bit_exact=%d max_abs=%.3e\n",
           ok ? "PASS" : "FAIL", K, srvs[1].n_waves, srvs[1].max_wave_cnt,
           uniq_miss, srvs[1].sum_n_hits, read_once_ok, bit_exact, cs.max_abs);

    free(pool); free(w_router); free(x_in); free(y_single); free(y_waved);
    return ok ? 0 : 1;
}

/* ---- #363 End-to-End use_ref=1 vs use_ref=0 parity across ALL layer types ---- */
static const uint8_t *cb_unit_exp_blob(void *user, uint32_t lid, uint32_t eid,
                                       const q4_expert_desc_t *ed, uint8_t *scr, size_t cap) {
    (void)lid; (void)eid; (void)ed; (void)scr; (void)cap;
    return (const uint8_t *)user;
}

static int run_ref_vs_fast_layers_unit(void) {
    const uint32_t K = 9u, inter = 16u, vocab = 64u;
    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 2u;
    hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.vocab_size = vocab;
    hdr.n_experts = 256u; hdr.n_experts_used = 8u;
    hdr.expert_inter_size = inter; hdr.shared_inter_size = inter;
    hdr.router_scale = 1.0f; hdr.rms_norm_eps = 1e-6f;
    hdr.qsa_attn_scale = 0.0625f; hdr.qsa_top_k_tokens = 2048u;
    hdr.qsa_layer_mask = (1ULL << 1);
    hdr.flags = Q4_MODEL_FLAG_SSM_A_NEGATED | Q4_MODEL_FLAG_GDN_PAIR_GROUPED;

    /* Compact deterministic F32/TILE32 weights covering GDN, QSA K8V4+v_center+RoPE, PLE conv4, MoE, HC */
    uint32_t rng = 0x19B36301u;
    #define NEXT_F(sc, b) (rng = rng * 1664525u + 1013904223u, (b) + ((float)(int16_t)(rng >> 16) * (1.0f / 32768.0f)) * (sc))
    size_t tb_2048 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u);
    size_t tb_4096 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 4096u);
    size_t tb_8192 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u);
    size_t tb_256  = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u);
    uint8_t *w_t32_8192x2048 = (uint8_t *)calloc(256u, tb_2048);
    uint8_t *w_t32_2048x4096 = (uint8_t *)calloc(64u,  tb_4096);
    uint8_t *w_hc_down       = (uint8_t *)calloc(8u,   tb_8192);
    uint8_t *w_hc_up         = (uint8_t *)calloc(256u, tb_256);
    if (!w_t32_8192x2048 || !w_t32_2048x4096 || !w_hc_down || !w_hc_up) return 1;
    /* Populate first 4 tiles and replicate for speed */
    uint8_t *tbufs[4]  = { w_t32_8192x2048, w_t32_2048x4096, w_hc_down, w_hc_up };
    uint32_t tnt[4]    = { 256u, 64u, 8u, 256u };
    uint32_t tcols[4]  = { 2048u, 4096u, 8192u, 256u };
    size_t   ttb[4]    = { tb_2048, tb_4096, tb_8192, tb_256 };
    for (int bi = 0; bi < 4; bi++) {
        uint32_t ng = tcols[bi] >> 6;
        uint32_t ngen = (tnt[bi] < 4u) ? tnt[bi] : 4u;
        for (uint32_t ti = 0u; ti < ngen; ti++) {
            uint8_t *tile = tbufs[bi] + (size_t)ti * ttb[bi];
            int8_t *q = (int8_t *)tile;
            uint16_t *s = (uint16_t *)(tile + (size_t)32u * tcols[bi]);
            for (uint32_t r = 0u; r < 32u; r++) {
                for (uint32_t g = 0u; g < ng; g++) {
                    s[r * ng + g] = q4_f32_to_f16_bits(0.003f);
                    for (uint32_t c = 0u; c < 64u; c++) {
                        rng = rng * 1664525u + 1013904223u;
                        int v = (int)((int8_t)(rng >> 24));
                        q[r * tcols[bi] + g * 64u + c] = (int8_t)(v == -128 ? -127 : v);
                    }
                }
            }
        }
        for (uint32_t ti = ngen; ti < tnt[bi]; ti++) {
            memcpy(tbufs[bi] + (size_t)ti * ttb[bi], tbufs[bi] + (size_t)(ti & 3u) * ttb[bi], ttb[bi]);
        }
    }
    float *w_norm8192 = (float *)calloc(8192u, sizeof(float));
    float *w_norm256  = (float *)calloc(256u,  sizeof(float));
    float *w_norm128  = (float *)calloc(128u,  sizeof(float));
    float *w_hc_inj   = (float *)calloc(4u * 8192u, sizeof(float));
    float *w_ba       = (float *)calloc(64u * 2048u, sizeof(float));
    float *w_ssm_a    = (float *)calloc(32u, sizeof(float));
    float *w_ssm_dt   = (float *)calloc(32u, sizeof(float));
    float *w_conv4    = (float *)calloc(4u * 8192u, sizeof(float));
    float *w_vcenter  = (float *)calloc(512u, sizeof(float));
    float *w_router   = (float *)calloc(256u * 2048u, sizeof(float));
    float *w_sh_gate  = (float *)calloc(2048u, sizeof(float));
    float *w_sh_gu    = (float *)calloc(inter * 2048u, sizeof(float));
    float *w_sh_dn    = (float *)calloc(2048u * inter, sizeof(float));
    size_t gb = (size_t)inter * 2048u * sizeof(float), db = (size_t)2048u * inter * sizeof(float);
    uint8_t *exp_blob = (uint8_t *)calloc(1u, 2u * gb + db);
    float *embd       = (float *)calloc(K * 2048u, sizeof(float));
    float *ple        = (float *)calloc(K * 2048u, sizeof(float));
    for (uint32_t i = 0u; i < 8192u; i++) w_norm8192[i] = NEXT_F(0.1f, 1.0f);
    for (uint32_t i = 0u; i < 256u;  i++) w_norm256[i]  = NEXT_F(0.1f, 1.0f);
    for (uint32_t i = 0u; i < 128u;  i++) w_norm128[i]  = NEXT_F(0.1f, 1.0f);
    for (uint32_t i = 0u; i < 4u * 8192u; i++) { w_hc_inj[i] = NEXT_F(0.01f, 0.0f); w_conv4[i] = NEXT_F(0.2f, 0.0f); }
    for (uint32_t i = 0u; i < 64u * 2048u; i++) w_ba[i] = NEXT_F(0.02f, 0.0f);
    for (uint32_t i = 0u; i < 32u; i++) { w_ssm_a[i] = NEXT_F(0.2f, -0.5f); w_ssm_dt[i] = NEXT_F(0.2f, -1.0f); }
    for (uint32_t i = 0u; i < 512u; i++) w_vcenter[i] = NEXT_F(0.4f, 0.0f);
    for (uint32_t i = 0u; i < 256u * 2048u; i++) w_router[i] = NEXT_F(0.03f, 0.0f);
    for (uint32_t i = 0u; i < 2048u; i++) w_sh_gate[i] = NEXT_F(0.05f, 0.0f);
    for (uint32_t i = 0u; i < inter * 2048u; i++) { w_sh_gu[i] = NEXT_F(0.02f, 0.0f); w_sh_dn[i] = NEXT_F(0.02f, 0.0f); }
    float *ef = (float *)exp_blob;
    for (size_t i = 0u; i < (2u * gb + db) / 4u; i++) ef[i] = NEXT_F(0.02f, 0.0f);
    for (uint32_t i = 0u; i < K * 2048u; i++) { embd[i] = NEXT_F(0.8f, 0.0f); ple[i] = NEXT_F(0.8f, 0.0f); }
    #undef NEXT_F

    q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc(2u * 256u, sizeof(q4_expert_desc_t));
    for (uint32_t i = 0u; i < 2u * 256u; i++) {
        edir[i].total_bytes = (uint32_t)(2u * gb + db);
        edir[i].gate_off = 0u; edir[i].gate_bytes = (uint32_t)gb;
        edir[i].up_off = (uint32_t)gb; edir[i].up_bytes = (uint32_t)gb;
        edir[i].down_off = (uint32_t)(2u * gb); edir[i].down_bytes = (uint32_t)db;
        edir[i].gate_qtype = edir[i].up_qtype = edir[i].down_qtype = Q4_QT_F32;
        edir[i].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }

    q4_tensor_desc_t descs[64];
    uint32_t nd = 0u;
    #define SET_UTV(dst, ptr, qt, lm, nr, kc) do { \
        q4_tensor_desc_t *_d = &descs[nd++ & 63u]; memset(_d, 0, sizeof(*_d)); \
        _d->qtype = (qt); _d->layout_mode = (lm); \
        if ((kc) == 1u) { _d->n_dims = 1u; _d->dims[0] = (nr); } \
        else { _d->n_dims = 2u; _d->dims[0] = (kc); _d->dims[1] = (nr); } \
        (dst) = (q4_tensor_view_t){ .data = (const uint8_t *)(ptr), .desc = _d, \
            .k_cols = (kc), .n_rows = (nr), .qtype = (qt), .layout_mode = (lm) }; \
    } while (0)

    float logits_pair[2][64];
    uint32_t am_pair[2] = { 0u, 0u };
    int rc_pair[2] = { -1, -1 };

    float   *gdn_s    = (float   *)calloc(32u * 128u * 128u, sizeof(float));
    float   *gdn_conv = (float   *)calloc(3u * 8192u, sizeof(float));
    float   *ple_hist = (float   *)calloc(9u * 8192u, sizeof(float));
    uint8_t *qsa_k    = (uint8_t *)calloc(64u * 512u, 1u);
    uint8_t *qsa_v    = (uint8_t *)calloc(64u * 256u, 1u);
    uint16_t *qsa_sc  = (uint16_t *)calloc(64u * 16u, sizeof(uint16_t));

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.max_ctx_len = 64u; st.kv_format = Q4_KV_FMT_K8V4_G64; st.gdn_state_dtype = 0u;
    st.gdn_s_vaddr         = (uint64_t)(uintptr_t)gdn_s;
    st.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gdn_conv;
    st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_hist;
    st.qsa_k_vaddr         = (uint64_t)(uintptr_t)qsa_k;
    st.qsa_v_vaddr         = (uint64_t)(uintptr_t)qsa_v;
    st.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qsa_sc;
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    q4_engine_init(&ctx, NULL, NULL, &st, NULL, 16u);
    ctx.host_exp_fn = cb_unit_exp_blob;
    ctx.host_exp_user = exp_blob;
    for (uint32_t l = 0u; l < 2u; l++) {
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_ATTN_NORM],       w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_ATTN_DOWN],       w_hc_down,  Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 256u, 8192u);
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_ATTN_INJECT],     w_hc_inj,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 4u, 8192u);
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_ATTN_UP],         w_hc_up,    Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 256u);
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_FFN_NORM],        w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_FFN_DOWN],        w_hc_down,  Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 256u, 8192u);
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_FFN_INJECT],      w_hc_inj,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 4u, 8192u);
        SET_UTV(ctx.layer_t[l][Q4_TID_HC_FFN_UP],          w_hc_up,    Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 256u);
        SET_UTV(ctx.layer_t[l][Q4_TID_FFN_GATE_INP],       w_router,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 256u, 2048u);
        SET_UTV(ctx.layer_t[l][Q4_TID_FFN_GATE_SHEXP],     w_sh_gu,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, inter, 2048u);
        SET_UTV(ctx.layer_t[l][Q4_TID_FFN_UP_SHEXP],       w_sh_gu,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, inter, 2048u);
        SET_UTV(ctx.layer_t[l][Q4_TID_FFN_DOWN_SHEXP],     w_sh_dn,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 2048u, inter);
        SET_UTV(ctx.layer_t[l][Q4_TID_FFN_GATE_INP_SHEXP], w_sh_gate,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 1u, 2048u);
    }
    SET_UTV(ctx.layer_t[0][Q4_TID_GDN_QKV],        w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 2048u);
    SET_UTV(ctx.layer_t[0][Q4_TID_GDN_GATE],       w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 4096u, 2048u);
    SET_UTV(ctx.layer_t[0][Q4_TID_SSM_BETA_ALPHA], w_ba,       Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 64u, 2048u);
    SET_UTV(ctx.layer_t[0][Q4_TID_SSM_A],          w_ssm_a,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 32u, 1u);
    SET_UTV(ctx.layer_t[0][Q4_TID_SSM_DT_BIAS],    w_ssm_dt,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 32u, 1u);
    SET_UTV(ctx.layer_t[0][Q4_TID_SSM_CONV1D],     w_conv4,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 4u);
    SET_UTV(ctx.layer_t[0][Q4_TID_SSM_NORM],       w_norm128,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 128u, 1u);
    SET_UTV(ctx.layer_t[0][Q4_TID_SSM_OUT],        w_t32_2048x4096, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 2048u, 4096u);
    SET_UTV(ctx.layer_t[1][Q4_TID_PLE_KEY],        w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 2048u);
    SET_UTV(ctx.layer_t[1][Q4_TID_PLE_VALUE],      w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 2048u, 2048u);
    SET_UTV(ctx.layer_t[1][Q4_TID_PLE_NORM_KEY],   w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
    SET_UTV(ctx.layer_t[1][Q4_TID_PLE_NORM_QUERY], w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
    SET_UTV(ctx.layer_t[1][Q4_TID_PLE_NORM_CONV],  w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
    SET_UTV(ctx.layer_t[1][Q4_TID_PLE_CONV1D],     w_conv4,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 4u);
    SET_UTV(ctx.layer_t[1][Q4_TID_ATTN_Q],         w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 2048u);
    SET_UTV(ctx.layer_t[1][Q4_TID_ATTN_K],         w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 512u, 2048u);
    SET_UTV(ctx.layer_t[1][Q4_TID_ATTN_V],         w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 512u, 2048u);
    SET_UTV(ctx.layer_t[1][Q4_TID_ATTN_Q_NORM],    w_norm256,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 256u, 1u);
    SET_UTV(ctx.layer_t[1][Q4_TID_ATTN_K_NORM],    w_norm256,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 256u, 1u);
    SET_UTV(ctx.layer_t[1][Q4_TID_ATTN_OUTPUT],    w_t32_2048x4096, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 2048u, 4096u);
    SET_UTV(ctx.layer_t[1][Q4_TID_KV_V_CENTER],    w_vcenter,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 512u, 1u);
    SET_UTV(ctx.global_t[Q4_TID_OUTPUT_HC_NORM],   w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
    SET_UTV(ctx.global_t[Q4_TID_OUTPUT_HC_DOWN],   w_hc_down,  Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 256u, 8192u);
    SET_UTV(ctx.global_t[Q4_TID_OUTPUT_HC_UP],     w_hc_up,    Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 256u);
    SET_UTV(ctx.global_t[Q4_TID_OUTPUT_LM_HEAD],   w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, vocab, 2048u);
    #undef SET_UTV

    for (int mode = 0; mode < 2; mode++) {
        memset(gdn_s, 0, 32u * 128u * 128u * sizeof(float));
        memset(gdn_conv, 0, 3u * 8192u * sizeof(float));
        memset(ple_hist, 0, 9u * 8192u * sizeof(float));
        memset(qsa_k, 0, 64u * 512u);
        memset(qsa_v, 0, 64u * 256u);
        memset(qsa_sc, 0, 64u * 16u * sizeof(uint16_t));
        st.seq_len = 0u;
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode = Q4_OP_FORWARD_TRUNK;
        cmd.batch_k = K; cmd.pos_start = 0u;
        cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)embd;
        cmd.ple_emb_vaddr    = (uint64_t)(uintptr_t)ple;
        cmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits_pair[mode];
        cmd.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_pair[mode];
        cmd.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE | Q4_STEP_FLAG_HAS_PLE_EMB |
                    Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX |
                    (mode == 0 ? Q4_STEP_FLAG_REF_C_KERNELS : 0u);
        rc_pair[mode] = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    }
    cmp_stat_t cs = cmp_f32(logits_pair[1], logits_pair[0], vocab);
    int all_fin = 1;
    for (uint32_t i = 0u; i < vocab; i++) {
        if (!isfinite(logits_pair[0][i]) || !isfinite(logits_pair[1][i])) all_fin = 0;
    }
    int ok = (rc_pair[0] == Q4_OK && rc_pair[1] == Q4_OK && all_fin &&
              am_pair[0] == am_pair[1] && cs.cos_sim >= 0.999999 && cs.max_abs < 1e-5f);
    printf("  [%s] E2E use_ref=1 vs use_ref=0 (K=%u)    cos=%.7f max_abs=%.3e top1=%u/%u\n",
           ok ? "PASS" : "FAIL", K, cs.cos_sim, cs.max_abs, am_pair[0], am_pair[1]);

    q4_engine_destroy(&ctx);
    free(gdn_s); free(gdn_conv); free(ple_hist); free(qsa_k); free(qsa_v); free(qsa_sc);
    free(edir); free(exp_blob); free(embd); free(ple);
    free(w_norm8192); free(w_norm256); free(w_norm128); free(w_hc_inj); free(w_ba);
    free(w_ssm_a); free(w_ssm_dt); free(w_conv4); free(w_vcenter);
    free(w_router); free(w_sh_gate); free(w_sh_gu); free(w_sh_dn);
    free(w_t32_8192x2048); free(w_t32_2048x4096); free(w_hc_down); free(w_hc_up);
    return ok ? 0 : 1;
}

/* ---- Arm 20a Pillar 1: Watch Your Norms Eq. 4 token_alpha + top-k 1..16 + slot_mask16 ---- */
typedef struct {
    const uint8_t *pool;
    size_t         stride;
} p1_exp_pool_t;

static const uint8_t *cb_p1_exp_pool(void *user, uint32_t lid, uint32_t eid,
                                     const q4_expert_desc_t *ed, uint8_t *scr, size_t cap) {
    (void)lid; (void)ed; (void)scr; (void)cap;
    const p1_exp_pool_t *p = (const p1_exp_pool_t *)user;
    return p->pool + (size_t)eid * p->stride;
}

static int run_pillar1_moe_topk_cal_unit(void) {
    const uint32_t K = 4u, inter = 8u;
    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
    hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.n_experts = 256u; hdr.n_experts_used = 8u;
    hdr.expert_inter_size = inter; hdr.shared_inter_size = inter;
    hdr.router_scale = 1.0f; hdr.rms_norm_eps = 1e-6f;

    size_t gb = (size_t)inter * 2048u * sizeof(float);
    size_t db = (size_t)2048u * inter * sizeof(float);
    size_t stride = 2u * gb + db;
    uint8_t *pool = (uint8_t *)calloc(256u, stride);
    float *w_router  = (float *)calloc(256u * 2048u, sizeof(float));
    float *w_sh_gate = (float *)calloc(2048u, sizeof(float));
    float *w_sh_gu   = (float *)calloc(inter * 2048u, sizeof(float));
    float *w_sh_dn   = (float *)calloc(2048u * inter, sizeof(float));
    float *x_in      = (float *)calloc(K * 2048u, sizeof(float));
    if (!pool || !w_router || !w_sh_gate || !w_sh_gu || !w_sh_dn || !x_in) return 1;

    /* Distinct output fingerprint per expert e: down_proj row d has unique weight based on e! */
    uint32_t rng = 0x57122A20u;
    for (uint32_t e = 0u; e < 256u; e++) {
        float *ef = (float *)(pool + (size_t)e * stride);
        float *wg = ef, *wu = ef + inter * 2048u, *wd = ef + 2u * inter * 2048u;
        for (uint32_t i = 0u; i < inter; i++) {
            wg[i * 2048u + (e & 63u)] = 0.5f;
            wu[i * 2048u + ((e + 7u) & 63u)] = 0.5f;
        }
        float esgn = (e & 1u) ? 1.0f : -1.0f;
        for (uint32_t d = 0u; d < 2048u; d++) {
            for (uint32_t i = 0u; i < inter; i++) {
                wd[(size_t)d * inter + i] = esgn * (0.01f + 0.0005f * (float)(e + (d & 15u)));
            }
        }
        /* Well-separated distinct router logits for top-20 experts */
        for (uint32_t t = 0u; t < K; t++) {
            w_router[(size_t)e * 2048u + t] = (e < 24u) ? (6.0f - 0.18f * (float)((e + t * 3u) % 24u))
                                                        : (-2.0f - 0.01f * (float)e);
        }
    }
    for (uint32_t i = 0u; i < 2048u; i++) { rng = rng * 1664525u + 1013904223u; w_sh_gate[i] = 0.02f; }
    for (uint32_t i = 0u; i < inter * 2048u; i++) { w_sh_gu[i] = 0.01f; w_sh_dn[i] = 0.01f; }
    for (uint32_t t = 0u; t < K; t++) {
        for (uint32_t d = 0u; d < 2048u; d++) x_in[t * 2048u + d] = (d < 64u) ? 0.5f : 0.0f;
        x_in[t * 2048u + t] = 1.0f;
    }

    q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
    for (uint32_t e = 0u; e < 256u; e++) {
        edir[e].total_bytes = (uint32_t)stride;
        edir[e].gate_off = 0u; edir[e].gate_bytes = (uint32_t)gb;
        edir[e].up_off = (uint32_t)gb; edir[e].up_bytes = (uint32_t)gb;
        edir[e].down_off = (uint32_t)(2u * gb); edir[e].down_bytes = (uint32_t)db;
        edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = Q4_QT_F32;
        edir[e].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }

    q4_tensor_desc_t td[5]; memset(td, 0, sizeof(td));
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);
    p1_exp_pool_t ep = { pool, stride };
    ctx.host_exp_fn = cb_p1_exp_pool;
    ctx.host_exp_user = &ep;
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ (const uint8_t *)w_router,  &td[0], {0}, 2048u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_gu,   &td[1], {0}, 2048u, inter, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ (const uint8_t *)w_sh_gu,   &td[2], {0}, 2048u, inter, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_dn,   &td[3], {0}, inter, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sh_gate, &td[4], {0}, 2048u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

    float *y_def  = (float *)calloc(K * 2048u, sizeof(float));
    float *y_r8   = (float *)calloc(K * 2048u, sizeof(float));
    float *y_r8c  = (float *)calloc(K * 2048u, sizeof(float));
    float *y_test = (float *)calloc(K * 2048u, sizeof(float));
    float *y_ref  = (float *)calloc(K * 2048u, sizeof(float));

    /* 1. Exact bit-identity: (0, OFF) == (8, OFF) == (8, TOKEN_ALPHA) */
    ctx.moe_top_k_override = 0u; ctx.moe_norm_cal = Q4_MOE_CAL_OFF; ctx.moe_k_train_override = 0u;
    int rc0 = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_def, NULL);
    ctx.moe_top_k_override = 8u; ctx.moe_norm_cal = Q4_MOE_CAL_OFF;
    int rc1 = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_r8, NULL);
    ctx.moe_top_k_override = 8u; ctx.moe_norm_cal = Q4_MOE_CAL_TOKEN_ALPHA;
    int rc2 = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_r8c, NULL);
    int id_exact = (rc0 == Q4_OK && rc1 == Q4_OK && rc2 == Q4_OK &&
                    memcmp(y_def, y_r8, (size_t)K * 2048u * sizeof(float)) == 0 &&
                    memcmp(y_def, y_r8c, (size_t)K * 2048u * sizeof(float)) == 0);

    /* 2. Invalid-arg rejection */
    ctx.moe_top_k_override = 17u; ctx.moe_norm_cal = Q4_MOE_CAL_OFF;
    int rc_bad_k = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_test, NULL);
    ctx.moe_top_k_override = 8u; ctx.moe_norm_cal = 2u;
    int rc_bad_c = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_test, NULL);
    int rej_ok = (rc_bad_k == Q4_ERR_INVALID_ARG && rc_bad_c == Q4_ERR_INVALID_ARG);

    /* 3. Exact Eq. 4 token_alpha & OFF analytical verification at r = {6, 8, 12, 16} */
    const uint32_t rs[4] = { 6u, 8u, 12u, 16u };
    double max_err_all = 0.0;
    int alpha_dir_ok = 1;
    for (int ri = 0; ri < 4; ri++) {
        uint32_t r = rs[ri];
        for (uint32_t cal = 0u; cal <= 1u; cal++) {
            ctx.moe_top_k_override = (uint8_t)r;
            ctx.moe_norm_cal = (uint8_t)cal;
            ctx.moe_k_train_override = 8u;
            int rc = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_test, NULL);
            if (rc != Q4_OK) max_err_all = 1e9;
            /* Independent FP64 analytical reference */
            for (uint32_t t = 0u; t < K; t++) {
                const float *xt = x_in + (size_t)t * 2048u;
                double logits[256], probs[256], lmax = -1e300;
                for (uint32_t e = 0u; e < 256u; e++) {
                    double s = 0.0;
                    for (uint32_t d = 0u; d < 2048u; d++) s += (double)w_router[(size_t)e * 2048u + d] * (double)xt[d];
                    logits[e] = s;
                    if (s > lmax) lmax = s;
                }
                double ps = 0.0;
                for (uint32_t e = 0u; e < 256u; e++) { probs[e] = exp(logits[e] - lmax); ps += probs[e]; }
                for (uint32_t e = 0u; e < 256u; e++) probs[e] /= ps;
                uint32_t ksel = (cal && r < 8u) ? 8u : r;
                uint32_t bid[16]; double bp[16];
                for (uint32_t k = 0u; k < ksel; k++) { bid[k] = 0xFFFFFFFFu; bp[k] = -1.0; }
                for (uint32_t e = 0u; e < 256u; e++) {
                    double pe = probs[e];
                    if (pe > bp[ksel - 1u] || (pe == bp[ksel - 1u] && e < bid[ksel - 1u])) {
                        uint32_t p = ksel - 1u;
                        while (p > 0u && (pe > bp[p - 1u] || (pe == bp[p - 1u] && e < bid[p - 1u]))) {
                            bp[p] = bp[p - 1u]; bid[p] = bid[p - 1u]; p--;
                        }
                        bp[p] = pe; bid[p] = e;
                    }
                }
                double denom = 0.0;
                uint32_t dn = (cal && r != 8u) ? 8u : r;
                for (uint32_t k = 0u; k < dn; k++) denom += bp[k];
                if (cal && r != 8u) { if (denom < 1e-8) denom = 1e-8; }
                else { if (denom < 6.103515625e-5) denom = 6.103515625e-5; }
                double wsum_r = 0.0;
                for (uint32_t k = 0u; k < r; k++) wsum_r += bp[k] / denom;
                if (cal && r == 6u && !(wsum_r < 0.99)) alpha_dir_ok = 0;
                if (cal && r == 12u && !(wsum_r > 1.01)) alpha_dir_ok = 0;

                /* Shared expert (untouched across all r, cal!) */
                double sg = 0.0;
                for (uint32_t d = 0u; d < 2048u; d++) sg += (double)w_sh_gate[d] * (double)xt[d];
                double sh_sig = 1.0 / (1.0 + exp(-sg));
                double sh_act[16];
                for (uint32_t i = 0u; i < inter; i++) {
                    double g = 0.0;
                    for (uint32_t d = 0u; d < 2048u; d++) g += (double)w_sh_gu[i * 2048u + d] * (double)xt[d];
                    sh_act[i] = (g / (1.0 + exp(-g))) * g;
                }
                for (uint32_t d = 0u; d < 2048u; d++) {
                    double ys = 0.0;
                    for (uint32_t i = 0u; i < inter; i++) ys += (double)w_sh_dn[(size_t)d * inter + i] * sh_act[i];
                    ys *= sh_sig;
                    double yr = 0.0;
                    for (uint32_t k = 0u; k < r; k++) {
                        uint32_t eid = bid[k];
                        double wt = bp[k] / denom;
                        const float *ef = (const float *)(pool + (size_t)eid * stride);
                        const float *wg = ef, *wu = ef + inter * 2048u, *wd = ef + 2u * inter * 2048u;
                        double ye = 0.0;
                        for (uint32_t i = 0u; i < inter; i++) {
                            double g = 0.0, u = 0.0;
                            for (uint32_t c = 0u; c < 64u; c++) {
                                g += (double)wg[i * 2048u + c] * (double)xt[c];
                                u += (double)wu[i * 2048u + c] * (double)xt[c];
                            }
                            ye += (double)wd[(size_t)d * inter + i] * ((g / (1.0 + exp(-g))) * u);
                        }
                        yr += wt * ye;
                    }
                    double err = fabs((double)y_test[t * 2048u + d] - (ys + yr));
                    if (err > max_err_all) max_err_all = err;
                }
            }
        }
    }
    int ok = (id_exact && rej_ok && alpha_dir_ok && max_err_all < 1e-5);
    printf("  [%s] Pillar1 MoE top-k(6,8,12,16)+Eq4    id8_exact=%d rej=%d alpha_dir=%d max_abs=%.3e\n",
           ok ? "PASS" : "FAIL", id_exact, rej_ok, alpha_dir_ok, max_err_all);
    q4_engine_destroy(&ctx);
    free(pool); free(w_router); free(w_sh_gate); free(w_sh_gu); free(w_sh_dn);
    free(x_in); free(y_def); free(y_r8); free(y_r8c); free(y_test); free(y_ref);
    return ok ? 0 : 1;
}

/* ---- Arm 20a Pillar 2: Sparse QSA (n_kv=2600 > 2048) BF16 8T + 4Q lockstep + 512-blk sort ---- */
static int run_pillar2_qsa_sparse_idx_unit(void) {
    const uint32_t n_pref = 2596u; /* 649 R=4 blocks (triggers sparse >2048 + q4 lockstep!) */
    const uint32_t K = 5u;         /* 4 tokens in q4 lockstep + 1 single-query tail! */
    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 4u;
    hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.rms_norm_eps = 1e-6f;
    hdr.qsa_attn_scale = 0.0625f; hdr.qsa_top_k_tokens = 2048u;
    hdr.qsa_layer_mask = (1ULL << 3);

    uint32_t max_ctx = n_pref + K + 8u;
    uint8_t  *qsa_k  = (uint8_t  *)calloc(max_ctx * 512u, 1u);
    uint8_t  *qsa_v  = (uint8_t  *)calloc(max_ctx * 256u, 1u);
    uint16_t *qsa_sc = (uint16_t *)calloc(max_ctx * 16u, sizeof(uint16_t));
    float *w_q  = (float *)calloc(8192u * 2048u, sizeof(float));
    float *w_kv = (float *)calloc(512u  * 2048u, sizeof(float));
    float *w_o  = (float *)calloc(2048u * 4096u, sizeof(float));
    float *w_iq = (float *)calloc(512u  * 2048u, sizeof(float));
    float *w_ik = (float *)calloc(128u  * 2048u, sizeof(float));
    float *w_n256 = (float *)calloc(256u, sizeof(float));
    float *w_n128 = (float *)calloc(128u, sizeof(float));
    float *x_in   = (float *)calloc(K * 2048u, sizeof(float));
    float *y_ref  = (float *)calloc(K * 2048u, sizeof(float));
    float *y_fast = (float *)calloc(K * 2048u, sizeof(float));
    if (!qsa_k || !qsa_v || !qsa_sc || !w_q || !w_kv || !w_o || !w_iq || !w_ik ||
        !w_n256 || !w_n128 || !x_in || !y_ref || !y_fast) return 1;

    uint32_t rng = 0x3128A202u;
    for (uint32_t i = 0u; i < 256u; i++) w_n256[i] = 1.0f;
    for (uint32_t i = 0u; i < 128u; i++) w_n128[i] = 1.0f;
    for (uint32_t i = 0u; i < 512u * 2048u; i += 17u) {
        rng = rng * 1664525u + 1013904223u;
        float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        w_kv[i] = v; w_iq[i] = v;
        if (i < 128u * 2048u) w_ik[i] = v;
        w_q[i] = v;
    }
    for (uint32_t i = 0u; i < 2048u * 4096u; i += 31u) {
        rng = rng * 1664525u + 1013904223u;
        w_o[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < K * 2048u; i++) {
        rng = rng * 1664525u + 1013904223u;
        x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
    }
    /* Populate historical KV cells with deterministic non-zero INT8/INT4 values + scales */
    for (uint32_t p = 0u; p < n_pref; p++) {
        for (uint32_t c = 0u; c < 512u; c++) qsa_k[p * 512u + c] = (uint8_t)(int8_t)(((p * 7u + c * 3u) & 63u) - 32);
        for (uint32_t c = 0u; c < 256u; c++) qsa_v[p * 256u + c] = (uint8_t)(((p + c) & 15u) | (((p + c + 5u) & 15u) << 4));
        for (uint32_t g = 0u; g < 16u; g++)  qsa_sc[p * 16u + g] = q4_f32_to_f16_bits(0.02f);
    }

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.max_ctx_len = max_ctx; st.kv_format = Q4_KV_FMT_K8V4_G64;
    st.qsa_k_vaddr = (uint64_t)(uintptr_t)qsa_k;
    st.qsa_v_vaddr = (uint64_t)(uintptr_t)qsa_v;
    st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qsa_sc;
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);
    q4_tensor_desc_t td[10]; memset(td, 0, sizeof(td));
    ctx.layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_q,    &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[1], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[2], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[3], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[4], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_o,    &td[5], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,   &td[6], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[7], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[8], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[9], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

    /* Pre-populate 649 R=4 indexer blocks with exact BF16-representable keys (so FP32 vs BF16 is exact!) */
    q4_qsa_idx_state_t *ix = &ctx.qsa_idx[0];
    uint32_t nb_init = n_pref >> 2;
    ix->ix_pooled = (float *)calloc(nb_init + 16u, 128u * sizeof(float));
    ix->ix_cap_blocks = nb_init + 16u;
    ix->owns_pooled = 1;
    for (uint32_t b = 0u; b < nb_init; b++) {
        for (uint32_t d = 0u; d < 128u; d++) {
            rng = rng * 1664525u + 1013904223u;
            float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
            ix->ix_pooled[b * 128u + d] = q4_bf16_to_f32_bits(q4_f32_to_bf16_bits(v));
        }
    }
    memcpy(ix->ix_dead, ix->ix_pooled, 128u * sizeof(float));
    ix->ix_len = n_pref;

    /* Run VERIFY_NOMUT with use_ref=1 (FP32) then use_ref=0 (BF16 + 512-blk sort) */
    int rc_r = q4_qsa_layer_forward(&ctx, 3u, x_in, K, n_pref, NULL, Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref, NULL);
    int rc_f = q4_qsa_layer_forward(&ctx, 3u, x_in, K, n_pref, NULL, Q4_STEP_FLAG_VERIFY_NOMUT, y_fast, NULL);
    cmp_stat_t cs = cmp_f32(y_fast, y_ref, K * 2048u);
    int ok = (rc_r == Q4_OK && rc_f == Q4_OK && ix->ix_len == n_pref &&
              cs.cos_sim >= 0.99999 && cs.max_abs < 1e-4f);
    printf("  [%s] Pillar2 QSA sparse BF16+512blk (n=%u) cos=%.7f max_abs=%.3e nomut_len=%u\n",
           ok ? "PASS" : "FAIL", n_pref + K, cs.cos_sim, cs.max_abs, ix->ix_len);

    q4_engine_destroy(&ctx);
    free(qsa_k); free(qsa_v); free(qsa_sc); free(w_q); free(w_kv); free(w_o);
    free(w_iq); free(w_ik); free(w_n256); free(w_n128); free(x_in); free(y_ref); free(y_fast);
    return ok ? 0 : 1;
}

/* Pillar 5 (B4): Comprehensive unit test for q4_vision_vit_encode_ref (dsp/vision_vit.c):
 *  - Non-square pw!=ph (4x6 -> M=6) still image with pt=2 temporal tap sum
 *  - Q8_0 weights with K_ffn=80 (80 % 32 == 16 -> exact Q4_VTFLAG_Q8_TAIL_ZPAD like FC2=4304!)
 *  - Q4_VIS_ENC_FLAG_GELU_TANH=0 (exact erf merger) vs 1 (gelu_pytorch_tanh merger)
 *  - Q4_VIS_ENC_FLAG_VIDEO (nt=2) strict per-temporal-frame attention isolation (0.0 diff)
 *  - Q8_ROW & F16 matrix weight dtypes + error rejection checks */
typedef struct {
    uint8_t              *buf;
    size_t                cap;
    size_t                pos;
    q4_vis_tensor_desc_t  dir[48];
    uint32_t              n_t;
} syn_q4v_t;

static void syn_q4v_add(syn_q4v_t *b, uint16_t tid, uint16_t lid, uint16_t dtype,
                        uint16_t flags, uint8_t ndims, const uint32_t dims[5],
                        const float *src_f32, float *deq_out) {
    uint64_t rows = 1u, cols = dims[0];
    if (ndims == 2u) { rows = dims[0]; cols = dims[1]; }
    else if (ndims == 5u) { rows = dims[0]; cols = (uint64_t)dims[1] * dims[2] * dims[3] * dims[4]; }
    uint32_t rs = q4_vis_row_bytes(dtype, (uint32_t)cols);
    b->pos = (b->pos + 63u) & ~(size_t)63u;
    uint64_t off = (uint64_t)b->pos;
    uint8_t *dst = b->buf + b->pos;
    for (uint64_t r = 0u; r < rows; r++) {
        const float *sr = src_f32 + r * cols;
        float       *dr = deq_out ? (deq_out + r * cols) : NULL;
        uint8_t     *wr = dst + r * rs;
        if (dtype == Q4_VDT_F32) {
            memcpy(wr, sr, (size_t)cols * sizeof(float));
            if (dr) memcpy(dr, sr, (size_t)cols * sizeof(float));
        } else if (dtype == Q4_VDT_F16) {
            uint16_t *h = (uint16_t *)wr;
            for (uint64_t c = 0u; c < cols; c++) {
                h[c] = q4_f32_to_f16_bits(sr[c]);
                if (dr) dr[c] = q4_f16_to_f32_bits(h[c]);
            }
        } else if (dtype == Q4_VDT_Q8_0) {
            uint32_t nb = ((uint32_t)cols + 31u) / 32u;
            memset(wr, 0, rs);
            for (uint32_t bi = 0u; bi < nb; bi++) {
                uint32_t c0 = bi * 32u;
                uint32_t cl = (c0 + 32u <= (uint32_t)cols) ? 32u : ((uint32_t)cols - c0);
                float am = 0.0f;
                for (uint32_t j = 0u; j < cl; j++) { float a = fabsf(sr[c0 + j]); if (a > am) am = a; }
                uint16_t dh = q4_f32_to_f16_bits(am / 127.0f);
                float df = q4_f16_to_f32_bits(dh);
                float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
                memcpy(wr + bi * 34u, &dh, 2u);
                int8_t *qs = (int8_t *)(wr + bi * 34u + 2u);
                for (uint32_t j = 0u; j < cl; j++) {
                    int v = (int)lrintf(sr[c0 + j] * inv);
                    if (v > 127) v = 127; if (v < -127) v = -127;
                    qs[j] = (int8_t)v;
                    if (dr) dr[c0 + j] = (float)v * df;
                }
            }
        } else if (dtype == Q4_VDT_Q8_ROW) {
            float am = 0.0f;
            for (uint64_t c = 0u; c < cols; c++) { float a = fabsf(sr[c]); if (a > am) am = a; }
            float df = am / 127.0f;
            float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
            memcpy(wr, &df, 4u);
            int8_t *qs = (int8_t *)(wr + 4u);
            for (uint64_t c = 0u; c < cols; c++) {
                int v = (int)lrintf(sr[c] * inv);
                if (v > 127) v = 127; if (v < -127) v = -127;
                qs[c] = (int8_t)v;
                if (dr) dr[c] = (float)v * df;
            }
        }
    }
    b->pos += (size_t)(rows * rs);
    q4_vis_tensor_desc_t *td = &b->dir[b->n_t++];
    memset(td, 0, sizeof(*td));
    td->tid              = tid;
    td->layer_id         = lid;
    td->dtype            = (uint8_t)dtype;
    td->flags            = flags;
    td->ndims            = ndims;
    for (int i = 0; i < 5; i++) td->dims[i] = dims[i];
    td->file_offset      = off;
    td->byte_size        = rows * rs;
    td->row_stride_bytes = rs;
}

static void syn_vit_fp64_ref(uint32_t D, uint32_t H, uint32_t HD, uint32_t FFN, uint32_t P,
                             uint32_t G, uint32_t MI, uint32_t MH, uint32_t DO, uint32_t depth,
                             uint32_t pw, uint32_t ph, uint32_t nt, int is_video, int gelu_tanh_merger,
                             const float *patches, const float *pw_w, const float *pw_b, const float *pe_w,
                             float *const *bn1w, float *const *bn1b, float *const *bqkv_w, float *const *bqkv_b,
                             float *const *bprj_w, float *const *bprj_b, float *const *bn2w, float *const *bn2b,
                             float *const *bfc1_w, float *const *bfc1_b, float *const *bfc2_w, float *const *bfc2_b,
                             const float *mnw, const float *mnb, const float *m1w, const float *m1b,
                             const float *m2w, const float *m2b, float *out_f32) {
    const uint32_t nx = pw / 2u, ny = ph / 2u, N_sp = pw * ph, N = nt * N_sp, M = nt * nx * ny;
    const uint32_t K_patch = is_video ? (6u * P * P) : (3u * P * P);
    double *x   = (double *)calloc((size_t)N * D, sizeof(double));
    double *hb  = (double *)calloc((size_t)N * D, sizeof(double));
    double *qkv = (double *)calloc((size_t)N * 3u * D, sizeof(double));
    double *ffn = (double *)calloc((size_t)N * FFN, sizeof(double));
    double *m1  = (double *)calloc((size_t)M * MH, sizeof(double));
    uint32_t tx[64], ty[64];
    for (uint32_t ts = 0u; ts < N_sp; ts++) q4_vis_patch_xy(ts, nx, &tx[ts], &ty[ts]);

    /* Patch embed */
    const uint32_t pp = P * P;
    for (uint32_t t = 0u; t < N; t++) {
        for (uint32_t o = 0u; o < D; o++) {
            double s = (double)pw_b[o];
            if (is_video) {
                for (uint32_t k = 0u; k < K_patch; k++)
                    s += (double)patches[(size_t)t * K_patch + k] * (double)pw_w[(size_t)o * K_patch + k];
            } else {
                for (uint32_t c = 0u; c < 3u; c++) {
                    for (uint32_t i = 0u; i < pp; i++) {
                        double w = (double)pw_w[(size_t)o * (6u * pp) + (c * 2u + 0u) * pp + i]
                                 + (double)pw_w[(size_t)o * (6u * pp) + (c * 2u + 1u) * pp + i];
                        s += (double)patches[(size_t)t * K_patch + c * pp + i] * w;
                    }
                }
            }
            x[(size_t)t * D + o] = s;
        }
    }
    /* Bilinear pos_embed (align_corners=true) */
    double sfx = (double)(pw - 1u) / (double)(G - 1u);
    double sfy = (double)(ph - 1u) / (double)(G - 1u);
    for (uint32_t ts = 0u; ts < N_sp; ts++) {
        double fy = (double)ty[ts] / sfy, fx = (double)tx[ts] / sfx;
        int y0 = (int)floor(fy), x0 = (int)floor(fx);
        int y1 = (y0 + 1 < (int)G) ? y0 + 1 : (int)G - 1;
        int x1 = (x0 + 1 < (int)G) ? x0 + 1 : (int)G - 1;
        double dy = fy - y0, dx = fx - x0;
        for (uint32_t ti = 0u; ti < nt; ti++) {
            for (uint32_t d = 0u; d < D; d++) {
                double p = (1.0 - dy) * (1.0 - dx) * pe_w[((size_t)y0 * G + (size_t)x0) * D + d]
                         + (1.0 - dy) * dx         * pe_w[((size_t)y0 * G + (size_t)x1) * D + d]
                         + dy         * (1.0 - dx) * pe_w[((size_t)y1 * G + (size_t)x0) * D + d]
                         + dy         * dx         * pe_w[((size_t)y1 * G + (size_t)x1) * D + d];
                x[(size_t)(ti * N_sp + ts) * D + d] += p;
            }
        }
    }
    /* 2D RoPE tables */
    const uint32_t half = HD / 2u, quarter = HD / 4u;
    double rc[64][32], rs[64][32];
    for (uint32_t ts = 0u; ts < N_sp; ts++) {
        for (uint32_t j = 0u; j < half; j++) {
            double invf = pow(10000.0, -2.0 * (double)(j % quarter) / (double)half);
            double ang = ((j < quarter) ? (double)ty[ts] : (double)tx[ts]) * invf;
            rc[ts][j] = cos(ang); rs[ts][j] = sin(ang);
        }
    }
    const double s2pi = sqrt(2.0 / 3.14159265358979323846);
    const double inv_sqrt2 = 0.70710678118654752440;
    for (uint32_t L = 0u; L < depth; L++) {
        /* LN1 */
        for (uint32_t t = 0u; t < N; t++) {
            double mu = 0.0, va = 0.0;
            for (uint32_t d = 0u; d < D; d++) mu += x[t * D + d];
            mu /= (double)D;
            for (uint32_t d = 0u; d < D; d++) { double df = x[t * D + d] - mu; va += df * df; }
            double invs = 1.0 / sqrt(va / (double)D + 1e-6);
            for (uint32_t d = 0u; d < D; d++) hb[t * D + d] = (x[t * D + d] - mu) * invs * bn1w[L][d] + bn1b[L][d];
        }
        /* QKV */
        for (uint32_t t = 0u; t < N; t++) {
            for (uint32_t o = 0u; o < 3u * D; o++) {
                double s = bqkv_b[L][o];
                for (uint32_t d = 0u; d < D; d++) s += hb[t * D + d] * bqkv_w[L][(size_t)o * D + d];
                qkv[(size_t)t * 3u * D + o] = s;
            }
        }
        /* RoPE */
        for (uint32_t t = 0u; t < N; t++) {
            uint32_t ts = t % N_sp;
            for (uint32_t hi = 0u; hi < H; hi++) {
                double *qh = qkv + (size_t)t * 3u * D + hi * HD;
                double *kh = qh + D;
                for (uint32_t j = 0u; j < half; j++) {
                    double c = rc[ts][j], s = rs[ts][j];
                    double q0 = qh[j], q1 = qh[j + half]; qh[j] = q0 * c - q1 * s; qh[j + half] = q1 * c + q0 * s;
                    double k0 = kh[j], k1 = kh[j + half]; kh[j] = k0 * c - k1 * s; kh[j + half] = k1 * c + k0 * s;
                }
            }
        }
        /* Per-temporal-frame global attention */
        double sc = 1.0 / sqrt((double)HD);
        for (uint32_t ti = 0u; ti < nt; ti++) {
            for (uint32_t hi = 0u; hi < H; hi++) {
                for (uint32_t q = 0u; q < N_sp; q++) {
                    double scs[64], mx = -1e30, ls = 0.0;
                    const double *qv = qkv + (size_t)(ti * N_sp + q) * 3u * D + hi * HD;
                    for (uint32_t k = 0u; k < N_sp; k++) {
                        const double *kv = qkv + (size_t)(ti * N_sp + k) * 3u * D + D + hi * HD;
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < HD; d++) dot += qv[d] * kv[d];
                        scs[k] = dot * sc; if (scs[k] > mx) mx = scs[k];
                    }
                    for (uint32_t k = 0u; k < N_sp; k++) { scs[k] = exp(scs[k] - mx); ls += scs[k]; }
                    for (uint32_t d = 0u; d < HD; d++) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < N_sp; k++)
                            acc += scs[k] * qkv[(size_t)(ti * N_sp + k) * 3u * D + 2u * D + hi * HD + d];
                        hb[(size_t)(ti * N_sp + q) * D + hi * HD + d] = acc / ls;
                    }
                }
            }
        }
        /* Proj + res */
        for (uint32_t t = 0u; t < N; t++) {
            for (uint32_t o = 0u; o < D; o++) {
                double s = bprj_b[L][o];
                for (uint32_t d = 0u; d < D; d++) s += hb[t * D + d] * bprj_w[L][(size_t)o * D + d];
                x[t * D + o] += s;
            }
        }
        /* LN2 + FC1 + gelu_pytorch_tanh + FC2 + res */
        for (uint32_t t = 0u; t < N; t++) {
            double mu = 0.0, va = 0.0;
            for (uint32_t d = 0u; d < D; d++) mu += x[t * D + d];
            mu /= (double)D;
            for (uint32_t d = 0u; d < D; d++) { double df = x[t * D + d] - mu; va += df * df; }
            double invs = 1.0 / sqrt(va / (double)D + 1e-6);
            for (uint32_t d = 0u; d < D; d++) hb[t * D + d] = (x[t * D + d] - mu) * invs * bn2w[L][d] + bn2b[L][d];
        }
        for (uint32_t t = 0u; t < N; t++) {
            for (uint32_t o = 0u; o < FFN; o++) {
                double s = bfc1_b[L][o];
                for (uint32_t d = 0u; d < D; d++) s += hb[t * D + d] * bfc1_w[L][(size_t)o * D + d];
                ffn[(size_t)t * FFN + o] = 0.5 * s * (1.0 + tanh(s2pi * (s + 0.044715 * s * s * s)));
            }
            for (uint32_t o = 0u; o < D; o++) {
                double s = bfc2_b[L][o];
                for (uint32_t d = 0u; d < FFN; d++) s += ffn[(size_t)t * FFN + d] * bfc2_w[L][(size_t)o * FFN + d];
                x[t * D + o] += s;
            }
        }
    }
    /* PRE-MERGE merger.norm + merger.fc1 (erf or tanh) + merger.fc2 */
    for (uint32_t t = 0u; t < N; t++) {
        double mu = 0.0, va = 0.0;
        for (uint32_t d = 0u; d < D; d++) mu += x[t * D + d];
        mu /= (double)D;
        for (uint32_t d = 0u; d < D; d++) { double df = x[t * D + d] - mu; va += df * df; }
        double invs = 1.0 / sqrt(va / (double)D + 1e-6);
        for (uint32_t d = 0u; d < D; d++) hb[t * D + d] = (x[t * D + d] - mu) * invs * mnw[d] + mnb[d];
    }
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t o = 0u; o < MH; o++) {
            double s = m1b[o];
            for (uint32_t k = 0u; k < MI; k++) s += hb[(size_t)m * MI + k] * m1w[(size_t)o * MI + k];
            m1[(size_t)m * MH + o] = gelu_tanh_merger
                ? (0.5 * s * (1.0 + tanh(s2pi * (s + 0.044715 * s * s * s))))
                : (0.5 * s * (1.0 + erf(s * inv_sqrt2)));
        }
        for (uint32_t o = 0u; o < DO; o++) {
            double s = m2b[o];
            for (uint32_t k = 0u; k < MH; k++) s += m1[(size_t)m * MH + k] * m2w[(size_t)o * MH + k];
            out_f32[(size_t)m * DO + o] = (float)s;
        }
    }
    free(x); free(hb); free(qkv); free(ffn); free(m1);
}

static int run_pillar5_vision_vit_unit(void) {
    printf("\n=== [UNIT-P5] Pillar 5 B4 Mode D Vision ViT (Q8_0 tail-zpad, erf/tanh, video, Q8_ROW/F16) ===\n");
    const uint32_t D = 64u, H = 2u, HD = 32u, FFN = 80u, P = 4u, G = 6u;
    const uint32_t MI = 4u * D, MH = 128u, DO = 48u, depth = 2u;
    int fails = 0;
    uint32_t rng = 0x51C0DE24u;
    const uint16_t dtypes[3] = { Q4_VDT_Q8_0, Q4_VDT_Q8_ROW, Q4_VDT_F16 };
    const char    *dnames[3] = { "Q8_0", "Q8_ROW", "F16" };

    /* Allocate raw + dequantized weight copies */
    float *pw_w = (float *)malloc((size_t)D * 6u * P * P * sizeof(float));
    float *pw_b = (float *)malloc((size_t)D * sizeof(float));
    float *pe_w = (float *)malloc((size_t)G * G * D * sizeof(float));
    float *mnw  = (float *)malloc((size_t)D * sizeof(float));
    float *mnb  = (float *)malloc((size_t)D * sizeof(float));
    float *m1w  = (float *)malloc((size_t)MH * MI * sizeof(float));
    float *m1d  = (float *)malloc((size_t)MH * MI * sizeof(float));
    float *m1b  = (float *)malloc((size_t)MH * sizeof(float));
    float *m2w  = (float *)malloc((size_t)DO * MH * sizeof(float));
    float *m2d  = (float *)malloc((size_t)DO * MH * sizeof(float));
    float *m2b  = (float *)malloc((size_t)DO * sizeof(float));
    float *bn1w[2], *bn1b[2], *bqkv_w[2], *bqkv_d[2], *bqkv_b[2], *bprj_w[2], *bprj_d[2], *bprj_b[2];
    float *bn2w[2], *bn2b[2], *bfc1_w[2], *bfc1_d[2], *bfc1_b[2], *bfc2_w[2], *bfc2_d[2], *bfc2_b[2];
    for (int L = 0; L < 2; L++) {
        bn1w[L]   = (float *)malloc(D * sizeof(float));          bn1b[L]   = (float *)malloc(D * sizeof(float));
        bqkv_w[L] = (float *)malloc(3u * D * D * sizeof(float)); bqkv_d[L] = (float *)malloc(3u * D * D * sizeof(float));
        bqkv_b[L] = (float *)malloc(3u * D * sizeof(float));
        bprj_w[L] = (float *)malloc(D * D * sizeof(float));      bprj_d[L] = (float *)malloc(D * D * sizeof(float));
        bprj_b[L] = (float *)malloc(D * sizeof(float));
        bn2w[L]   = (float *)malloc(D * sizeof(float));          bn2b[L]   = (float *)malloc(D * sizeof(float));
        bfc1_w[L] = (float *)malloc(FFN * D * sizeof(float));    bfc1_d[L] = (float *)malloc(FFN * D * sizeof(float));
        bfc1_b[L] = (float *)malloc(FFN * sizeof(float));
        bfc2_w[L] = (float *)malloc(D * FFN * sizeof(float));    bfc2_d[L] = (float *)malloc(D * FFN * sizeof(float));
        bfc2_b[L] = (float *)malloc(D * sizeof(float));
    }
    #define FILL_R(arr, n, sc) do { for (size_t _i = 0; _i < (size_t)(n); _i++) { rng = rng * 1664525u + 1013904223u; (arr)[_i] = ((float)(int16_t)(rng >> 16)) * (sc); } } while (0)
    FILL_R(pw_w, D * 6u * P * P, 0.00008f); FILL_R(pw_b, D, 0.00005f);
    FILL_R(pe_w, G * G * D,      0.00005f); FILL_R(mnw,  D, 0.00002f); FILL_R(mnb, D, 0.00005f);
    for (uint32_t i = 0; i < D; i++) mnw[i] += 1.0f;
    FILL_R(m1w, MH * MI, 0.00008f); FILL_R(m1b, MH, 0.00005f);
    FILL_R(m2w, DO * MH, 0.00008f); FILL_R(m2b, DO, 0.00005f);
    for (int L = 0; L < 2; L++) {
        FILL_R(bn1w[L], D, 0.00002f); for (uint32_t i = 0; i < D; i++) bn1w[L][i] += 1.0f;
        FILL_R(bn1b[L], D, 0.00005f);
        FILL_R(bqkv_w[L], 3u * D * D, 0.00008f); FILL_R(bqkv_b[L], 3u * D, 0.00005f);
        FILL_R(bprj_w[L], D * D,      0.00008f); FILL_R(bprj_b[L], D,      0.00005f);
        FILL_R(bn2w[L], D, 0.00002f); for (uint32_t i = 0; i < D; i++) bn2w[L][i] += 1.0f;
        FILL_R(bn2b[L], D, 0.00005f);
        FILL_R(bfc1_w[L], FFN * D, 0.00008f); FILL_R(bfc1_b[L], FFN, 0.00005f);
        FILL_R(bfc2_w[L], D * FFN, 0.00008f); FILL_R(bfc2_b[L], D,   0.00005f);
    }

    float patches_still[24 * 48];
    float patches_vid[32 * 96];
    FILL_R(patches_still, 24 * 48, 0.00015f);
    FILL_R(patches_vid,   32 * 96, 0.00015f);
    #undef FILL_R

    uint8_t *q4v_buf = (uint8_t *)calloc(1u, 2u * 1024u * 1024u);
    for (int di = 0; di < 3; di++) {
        const uint16_t dt = dtypes[di];
        syn_q4v_t b; memset(&b, 0, sizeof(b));
        b.buf = q4v_buf; b.cap = 2u * 1024u * 1024u; b.pos = Q4_VIS_HEADER_BYTES;
        uint32_t d5[5] = { D, 3u, 2u, P, P };
        uint32_t d1[5] = { D, 0, 0, 0, 0 };
        uint32_t dpe[5] = { G * G, D, 0, 0, 0 };
        syn_q4v_add(&b, Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 5u, d5, pw_w, NULL);
        syn_q4v_add(&b, Q4_VTID_PATCH_EMBED_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, d1, pw_b, NULL);
        syn_q4v_add(&b, Q4_VTID_POS_EMBED_W,   Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 2u, dpe, pe_w, NULL);
        for (uint16_t L = 0u; L < depth; L++) {
            uint32_t dqkv[5] = { 3u * D, D, 0, 0, 0 }, d3[5] = { 3u * D, 0, 0, 0, 0 };
            uint32_t ddd[5]  = { D, D, 0, 0, 0 };
            uint32_t df1[5]  = { FFN, D, 0, 0, 0 }, df1b[5] = { FFN, 0, 0, 0, 0 };
            uint32_t df2[5]  = { D, FFN, 0, 0, 0 };
            uint16_t zpad = (dt == Q4_VDT_Q8_0) ? Q4_VTFLAG_Q8_TAIL_ZPAD : 0u;
            syn_q4v_add(&b, Q4_VTID_BLK_NORM1_W,     L, Q4_VDT_F32, 0u,   1u, d1,   bn1w[L],   NULL);
            syn_q4v_add(&b, Q4_VTID_BLK_NORM1_B,     L, Q4_VDT_F32, 0u,   1u, d1,   bn1b[L],   NULL);
            syn_q4v_add(&b, Q4_VTID_BLK_ATTN_QKV_W,  L, dt,         0u,   2u, dqkv, bqkv_w[L], bqkv_d[L]);
            syn_q4v_add(&b, Q4_VTID_BLK_ATTN_QKV_B,  L, Q4_VDT_F32, 0u,   1u, d3,   bqkv_b[L], NULL);
            syn_q4v_add(&b, Q4_VTID_BLK_ATTN_PROJ_W, L, dt,         0u,   2u, ddd,  bprj_w[L], bprj_d[L]);
            syn_q4v_add(&b, Q4_VTID_BLK_ATTN_PROJ_B, L, Q4_VDT_F32, 0u,   1u, d1,   bprj_b[L], NULL);
            syn_q4v_add(&b, Q4_VTID_BLK_NORM2_W,     L, Q4_VDT_F32, 0u,   1u, d1,   bn2w[L],   NULL);
            syn_q4v_add(&b, Q4_VTID_BLK_NORM2_B,     L, Q4_VDT_F32, 0u,   1u, d1,   bn2b[L],   NULL);
            syn_q4v_add(&b, Q4_VTID_BLK_MLP_FC1_W,   L, dt,         0u,   2u, df1,  bfc1_w[L], bfc1_d[L]);
            syn_q4v_add(&b, Q4_VTID_BLK_MLP_FC1_B,   L, Q4_VDT_F32, 0u,   1u, df1b, bfc1_b[L], NULL);
            syn_q4v_add(&b, Q4_VTID_BLK_MLP_FC2_W,   L, dt,         zpad, 2u, df2,  bfc2_w[L], bfc2_d[L]);
            syn_q4v_add(&b, Q4_VTID_BLK_MLP_FC2_B,   L, Q4_VDT_F32, 0u,   1u, d1,   bfc2_b[L], NULL);
        }
        uint32_t dm1[5] = { MH, MI, 0, 0, 0 }, dm1b[5] = { MH, 0, 0, 0, 0 };
        uint32_t dm2[5] = { DO, MH, 0, 0, 0 }, dm2b[5] = { DO, 0, 0, 0, 0 };
        syn_q4v_add(&b, Q4_VTID_MERGER_NORM_W, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, d1,   mnw, NULL);
        syn_q4v_add(&b, Q4_VTID_MERGER_NORM_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, d1,   mnb, NULL);
        syn_q4v_add(&b, Q4_VTID_MERGER_FC1_W,  Q4_VIS_LAYER_GLOBAL, dt,         0u, 2u, dm1,  m1w, m1d);
        syn_q4v_add(&b, Q4_VTID_MERGER_FC1_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, dm1b, m1b, NULL);
        syn_q4v_add(&b, Q4_VTID_MERGER_FC2_W,  Q4_VIS_LAYER_GLOBAL, dt,         0u, 2u, dm2,  m2w, m2d);
        syn_q4v_add(&b, Q4_VTID_MERGER_FC2_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, dm2b, m2b, NULL);

        b.pos = (b.pos + 63u) & ~(size_t)63u;
        uint64_t dir_off = (uint64_t)b.pos;
        size_t dir_bytes = (size_t)b.n_t * sizeof(q4_vis_tensor_desc_t);
        memcpy(b.buf + dir_off, b.dir, dir_bytes);
        size_t total_sz = (size_t)dir_off + dir_bytes;

        q4_vis_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_VIS_MAGIC; hdr.version = Q4_VIS_VERSION;
        hdr.header_bytes = Q4_VIS_HEADER_BYTES; hdr.file_bytes = (uint64_t)total_sz;
        hdr.tensor_dir_off = dir_off; hdr.tensor_dir_bytes = (uint64_t)dir_bytes;
        hdr.tensor_count = b.n_t;
        hdr.depth = depth; hdr.hidden_size = D; hdr.num_heads = H; hdr.head_dim = HD;
        hdr.intermediate_size = FFN; hdr.patch_size = P; hdr.temporal_patch_size = 2u;
        hdr.spatial_merge_size = 2u; hdr.pos_grid_size = G; hdr.num_pos_embed = G * G;
        hdr.merger_in_size = MI; hdr.merger_hidden_size = MH; hdr.out_hidden_size = DO;
        hdr.default_dtype = dt; hdr.rope_theta = 10000.0f; hdr.norm_eps = 1e-6f;
        memcpy(b.buf, &hdr, sizeof(hdr));

        /* Test still non-square pw=4, ph=6 (N=24, M=6) for BOTH erf (flag=0) & tanh (flag=GELU_TANH) */
        float out_erf[6 * 48], ref_erf[6 * 48], out_th[6 * 48], ref_th[6 * 48];
        uint32_t m_erf = 0u, m_th = 0u;
        int rc0 = q4_vision_vit_encode_ref(b.buf, total_sz, patches_still, 24u, 4u, 6u,
                                           0u, Q4_STEP_FLAG_REF_C_KERNELS, out_erf, &m_erf);
        int rc1 = q4_vision_vit_encode_ref(b.buf, total_sz, patches_still, 24u, 4u, 6u,
                                           Q4_VIS_ENC_FLAG_GELU_TANH, Q4_STEP_FLAG_REF_C_KERNELS, out_th, &m_th);
        syn_vit_fp64_ref(D, H, HD, FFN, P, G, MI, MH, DO, depth, 4u, 6u, 1u, 0, 0,
                         patches_still, pw_w, pw_b, pe_w, bn1w, bn1b, bqkv_d, bqkv_b,
                         bprj_d, bprj_b, bn2w, bn2b, bfc1_d, bfc1_b, bfc2_d, bfc2_b,
                         mnw, mnb, m1d, m1b, m2d, m2b, ref_erf);
        syn_vit_fp64_ref(D, H, HD, FFN, P, G, MI, MH, DO, depth, 4u, 6u, 1u, 0, 1,
                         patches_still, pw_w, pw_b, pe_w, bn1w, bn1b, bqkv_d, bqkv_b,
                         bprj_d, bprj_b, bn2w, bn2b, bfc1_d, bfc1_b, bfc2_d, bfc2_b,
                         mnw, mnb, m1d, m1b, m2d, m2b, ref_th);
        cmp_stat_t cs0 = cmp_f32(out_erf, ref_erf, 6u * DO);
        cmp_stat_t cs1 = cmp_f32(out_th,  ref_th,  6u * DO);
        cmp_stat_t csd = cmp_f32(out_erf, out_th,  6u * DO);
        int ok_s = (rc0 == Q4_OK && rc1 == Q4_OK && m_erf == 6u && m_th == 6u &&
                    cs0.cos_sim >= 0.999999 && cs0.l2_rel < 1e-5 &&
                    cs1.cos_sim >= 0.999999 && cs1.l2_rel < 1e-5 &&
                    csd.max_abs > 1e-5f);
        printf("  [%s] ViT still 4x6 %s: erf_cos=%.7f (rel=%.2e) tanh_cos=%.7f (rel=%.2e) erf_vs_tanh=%.2e\n",
               ok_s ? "PASS" : "FAIL", dnames[di], cs0.cos_sim, cs0.l2_rel,
               cs1.cos_sim, cs1.l2_rel, csd.max_abs);
        if (!ok_s) fails++;

        if (di == 0) {
            /* Test video mode (nt=2, pw=4, ph=4 -> N=32, M=8) & strict frame-0 isolation! */
            float out_v1[8 * 48], out_v2[8 * 48], ref_v1[8 * 48];
            uint32_t mv1 = 0u, mv2 = 0u;
            int rcv1 = q4_vision_vit_encode_ref(b.buf, total_sz, patches_vid, 32u, 4u, 4u,
                                                Q4_VIS_ENC_FLAG_VIDEO, Q4_STEP_FLAG_REF_C_KERNELS, out_v1, &mv1);
            syn_vit_fp64_ref(D, H, HD, FFN, P, G, MI, MH, DO, depth, 4u, 4u, 2u, 1, 0,
                             patches_vid, pw_w, pw_b, pe_w, bn1w, bn1b, bqkv_d, bqkv_b,
                             bprj_d, bprj_b, bn2w, bn2b, bfc1_d, bfc1_b, bfc2_d, bfc2_b,
                             mnw, mnb, m1d, m1b, m2d, m2b, ref_v1);
            /* Heavily perturb temporal frame 1 (patches 16..31) -> frame 0 tokens [0..3] MUST be 0.0 diff! */
            float patches_vid2[32 * 96];
            memcpy(patches_vid2, patches_vid, sizeof(patches_vid));
            for (uint32_t i = 16u * 96u; i < 32u * 96u; i++) patches_vid2[i] += 5.0f;
            int rcv2 = q4_vision_vit_encode_ref(b.buf, total_sz, patches_vid2, 32u, 4u, 4u,
                                                Q4_VIS_ENC_FLAG_VIDEO, Q4_STEP_FLAG_REF_C_KERNELS, out_v2, &mv2);
            cmp_stat_t csv  = cmp_f32(out_v1, ref_v1, 8u * DO);
            cmp_stat_t csf0 = cmp_f32(out_v1, out_v2, 4u * DO);
            cmp_stat_t csf1 = cmp_f32(out_v1 + 4u * DO, out_v2 + 4u * DO, 4u * DO);
            int ok_v = (rcv1 == Q4_OK && rcv2 == Q4_OK && mv1 == 8u && mv2 == 8u &&
                        csv.cos_sim >= 0.999999 && csv.l2_rel < 1e-5 &&
                        csf0.max_abs == 0.0f && csf1.max_abs > 1e-3f);
            printf("  [%s] ViT video nt=2 (4x4): cos=%.7f (rel=%.2e) f0_iso=%.2e f1_delta=%.2e\n",
                   ok_v ? "PASS" : "FAIL", csv.cos_sim, csv.l2_rel, csf0.max_abs, csf1.max_abs);
            if (!ok_v) fails++;

            /* Error rejection checks: bad magic, odd pw, wrong n_patches, truncated file_bytes */
            int e1 = q4_vision_vit_encode_ref(NULL, total_sz, patches_still, 24u, 4u, 6u, 0u, 0u, out_erf, &m_erf);
            int e2 = q4_vision_vit_encode_ref(b.buf, total_sz, patches_still, 24u, 3u, 6u, 0u, 0u, out_erf, &m_erf);
            int e3 = q4_vision_vit_encode_ref(b.buf, total_sz, patches_still, 25u, 4u, 6u, 0u, 0u, out_erf, &m_erf);
            int e4 = q4_vision_vit_encode_ref(b.buf, 64u, patches_still, 24u, 4u, 6u, 0u, 0u, out_erf, &m_erf);
            b.buf[0] ^= 0xFFu;
            int e5 = q4_vision_vit_encode_ref(b.buf, total_sz, patches_still, 24u, 4u, 6u, 0u, 0u, out_erf, &m_erf);
            int ok_e = (e1 < 0 && e2 < 0 && e3 < 0 && e4 < 0 && e5 < 0);
            printf("  [%s] ViT error guards: null=%d odd_pw=%d bad_n=%d trunc=%d bad_magic=%d\n",
                   ok_e ? "PASS" : "FAIL", e1, e2, e3, e4, e5);
            if (!ok_e) fails++;
        }
    }

    free(q4v_buf); free(pw_w); free(pw_b); free(pe_w); free(mnw); free(mnb);
    free(m1w); free(m1d); free(m1b); free(m2w); free(m2d); free(m2b);
    for (int L = 0; L < 2; L++) {
        free(bn1w[L]); free(bn1b[L]); free(bqkv_w[L]); free(bqkv_d[L]); free(bqkv_b[L]);
        free(bprj_w[L]); free(bprj_d[L]); free(bprj_b[L]);
        free(bn2w[L]); free(bn2b[L]); free(bfc1_w[L]); free(bfc1_d[L]); free(bfc1_b[L]);
        free(bfc2_w[L]); free(bfc2_d[L]); free(bfc2_b[L]);
    }
    return fails;
}

/* ---- Arm 21a: Persistent FITQ MoE Sub-Megakernel (nt=1..8, Q4_SLOT_PINNED),
 *               q4_hc_read_ex, and q4_extract_topk_batch 0-ULP bit-exact parity ---- */
static void fill_syn_fitq_mat(uint8_t *dst, uint32_t max_bytes, uint16_t code_id,
                              uint32_t n_rows, uint32_t n_cols,
                              uint16_t rot_in, uint16_t rot_out, uint32_t *rng) {
    memset(dst, 0, max_bytes);
    const uint32_t W_c      = (code_id == 3u) ? 32u : (code_id == 2u ? 24u : (code_id == 1u ? 20u : 16u));
    const uint32_t n_rt     = n_rows / 512u;
    const uint32_t n_kt     = n_cols / 16u;
    const uint32_t tiles_b  = n_rt * n_kt * W_c * 32u * 4u;
    const uint32_t srow_b   = ((n_rows * 2u) + 127u) & ~127u;
    const uint32_t ins_b    = (((n_cols >> 3) + 127u) & ~127u);
    const uint32_t outs_b   = (((n_rows >> 3) + 127u) & ~127u);
    q4_fitq_mat_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic       = Q4_FITQ_MAT_MAGIC;
    h.code_id     = code_id;
    h.flags       = Q4_FITQ_FLAG_IN_SIGNS | ((rot_out > 1u) ? Q4_FITQ_FLAG_OUT_SIGNS : 0u);
    h.rot_in      = rot_in;
    h.rot_out     = rot_out;
    h.n_rows      = n_rows;
    h.n_cols      = n_cols;
    h.unit_f32    = (code_id == 3u) ? 0.12019884f : (code_id == 2u ? 0.020899745f : (code_id == 1u ? 0.020539405f : 0.018788149f));
    h.c256        = (code_id == 3u) ? 7296 : 32347;
    h.tiles_off   = 128u;
    h.srow_off    = h.tiles_off + tiles_b;
    h.insign_off  = h.srow_off + srow_b;
    h.outsign_off = (rot_out > 1u) ? (h.insign_off + ins_b) : 0u;
    (void)outs_b;
    memcpy(dst, &h, sizeof(h));

    uint32_t *tp = (uint32_t *)(dst + h.tiles_off);
    for (uint32_t i = 0u; i < tiles_b / 4u; i++) {
        *rng = (*rng) * 1664525u + 1013904223u;
        tp[i] = *rng;
    }
    uint16_t *sr = (uint16_t *)(dst + h.srow_off);
    for (uint32_t r = 0u; r < n_rows; r++) {
        *rng = (*rng) * 1664525u + 1013904223u;
        float sv = 0.008f + 0.004f * (float)((*rng >> 16) & 15u);
        sr[r] = q4_f32_to_f16_bits(sv);
    }
    uint8_t *ins = dst + h.insign_off;
    for (uint32_t i = 0u; i < (n_cols >> 3); i++) {
        *rng = (*rng) * 1664525u + 1013904223u;
        ins[i] = (uint8_t)(*rng >> 24);
    }
    if (h.outsign_off) {
        uint8_t *outs = dst + h.outsign_off;
        for (uint32_t i = 0u; i < (n_rows >> 3); i++) {
            *rng = (*rng) * 1664525u + 1013904223u;
            outs[i] = (uint8_t)(*rng >> 24);
        }
    }
}

static int run_arm21a_submk_unit(void) {
    printf("\n=== [UNIT-21A] Arm 21a FITQ Layer Sub-Megakernel (nt=1..8) + q4_hc_read_ex + Top-16 ===\n");
    int fails = 0;
    uint32_t rng = 0x21A02026u;

    /* ---- 1. Persistent FITQ Layer Sub-Megakernel across K=1..8 with Q4_SLOT_PINNED ---- */
    {
        const uint32_t n_exp_syn = 12u; /* 12 pinned FITQ experts (mix of t2 & t4!) */
        /* Max expert size: gate/up t4 = 128 + 128*4096 + 1024 + 256 = 525,696 -> 528 KiB each;
         * down t4 = 128 + 4*32*4096 + 4096 + 128 + 256 = 528,896 -> 532 KiB; total <= 1,600 KiB */
        const uint32_t gu_stride = 532480u;
        const uint32_t dn_stride = 532480u;
        const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
        uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)n_exp_syn * exp_stride);
        size_t cache_bytes = 128u + 256u * sizeof(uint32_t) + 128u + n_exp_syn * sizeof(q4_exp_slot_t);
        cache_bytes = (cache_bytes + 4095u) & ~4095u;
        uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);
        float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
        float *w_sh_g   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_u   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_d   = (float *)calloc(2048u * 512u, sizeof(float));
        float *w_sh_sg  = (float *)calloc(2048u, sizeof(float));
        float *x_in     = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
        float *y_fast   = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
        float *y_ref    = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
        if (!exp_pool || !cache_mem || !w_router || !w_sh_g || !w_sh_u || !w_sh_d || !w_sh_sg ||
            !x_in || !y_fast || !y_ref) {
            printf("  [FAIL] Arm 21a FITQ OOM\n");
            return 1;
        }
        memset(cache_mem, 0, cache_bytes);

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = 8u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u;
        hdr.rms_norm_eps = 1e-6f;

        q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
        ch->magic = 0x43584534u;
        ch->version = Q4_IPC_ABI_VERSION;
        ch->max_slots = n_exp_syn;
        ch->n_pinned_slots = n_exp_syn;
        ch->n_layers_indexed = 1u;
        ch->n_experts_per_layer = 256u;
        ch->lookup_table_off = 128u;
        ch->slots_off = 128u + 256u * sizeof(uint32_t);
        uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
        q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
        for (uint32_t e = 0u; e < 256u; e++) lut[e] = 0xFFFFFFFFu;

        /* Share identical input signs across experts 0..7 to test layer-shared gu_xq_all cache,
         * AND give experts 8..11 distinct input signs to test gu_cache_match==0 fallback path! */
        uint32_t shared_rng_save = 0x77771234u;
        for (uint32_t e = 0u; e < n_exp_syn; e++) {
            uint8_t *eb = exp_pool + (size_t)e * exp_stride;
            uint16_t cid = (uint16_t)(e & 3u); /* 4-code mix: t2, t2p5, t3, t4! */
            uint16_t qtf = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cid);
            uint32_t r_g = rng, r_u = rng + 0x1111u;
            fill_syn_fitq_mat(eb,                 gu_stride, cid, 512u, 2048u, 512u, 1u,   &r_g);
            fill_syn_fitq_mat(eb + gu_stride,     gu_stride, cid, 512u, 2048u, 512u, 1u,   &r_u);
            fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cid, 2048u, 512u, 512u, 128u, &rng);
            rng = r_u + 0x3333u;
            if (e < 8u) {
                /* Force identical gate/up in_signs for e=0..7 (real model property!) */
                uint32_t sr = shared_rng_save;
                uint8_t sbuf[256];
                for (uint32_t i = 0u; i < 256u; i++) { sr = sr * 1664525u + 1013904223u; sbuf[i] = (uint8_t)(sr >> 24); }
                const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
                const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
                memcpy(eb + hg->insign_off, sbuf, 256u);
                memcpy(eb + gu_stride + hu->insign_off, sbuf, 256u);
            } else {
                /* Keep gate & up in_signs equal within expert e, distinct from e=0! */
                const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
                const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
                memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
            }
            edir[e].total_bytes = exp_stride;
            edir[e].gate_off = 0u;              edir[e].gate_bytes = gu_stride;
            edir[e].up_off   = gu_stride;       edir[e].up_bytes   = gu_stride;
            edir[e].down_off = 2u * gu_stride;  edir[e].down_bytes = dn_stride;
            edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = qtf;
            edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
            lut[e] = e;
            slots[e].packed_key = e;
            slots[e].state      = Q4_SLOT_PINNED;
            slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
            slots[e].byte_size  = exp_stride;
        }
        /* Route tokens so K=1..8 hit a rich mix of shared experts (nt=1,2,3,4,5,6,7,8!) */
        for (uint32_t e = 0u; e < 256u; e++) {
            for (uint32_t d = 0u; d < 8u; d++) {
                if (e < 6u)      w_router[(size_t)e * 2048u + d] = 10.0f - 0.1f * (float)e; /* ALL tokens hit 0..5 -> nt==K! */
                else if (e < 12u) w_router[(size_t)e * 2048u + d] = 8.0f - 0.2f * (float)((e + d) % 6u);
                else              w_router[(size_t)e * 2048u + d] = -5.0f;
            }
        }
        for (uint32_t i = 0u; i < 2048u; i++) w_sh_sg[i] = 0.01f;
        for (uint32_t i = 0u; i < 512u * 2048u; i += 19u) {
            rng = rng * 1664525u + 1013904223u;
            float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
            w_sh_g[i] = v; w_sh_u[i] = v; w_sh_d[i] = v;
        }
        for (uint32_t t = 0u; t < 8u; t++) {
            for (uint32_t d = 0u; d < 2048u; d++) {
                rng = rng * 1664525u + 1013904223u;
                x_in[t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            for (uint32_t d = 0u; d < 8u; d++) x_in[t * 2048u + d] = (d == t) ? 1.5f : 0.1f;
        }

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
        memset(rgns, 0, sizeof(rgns));
        rgns[0].dsp_vaddr = (uint64_t)(uintptr_t)cache_mem;
        rgns[0].size_bytes = cache_bytes;
        rgns[0].kind = Q4_RGN_EXP_SLOT_TABLE;
        rgns[0].flags = Q4_RGN_FLAG_VALID;

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
        st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, rgns, &st, NULL, 8u);
        q4_tensor_desc_t td[5]; memset(td, 0, sizeof(td));
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ (const uint8_t *)w_router, &td[0], {0}, 2048u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_g,   &td[1], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ (const uint8_t *)w_sh_u,   &td[2], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_d,   &td[3], {0}, 512u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sh_sg,  &td[4], {0}, 2048u, 1u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        double worst_cos = 1.0;
        float worst_abs = 0.0f;
        int fitq_ok = 1;
        for (uint32_t K = 1u; K <= 8u; K++) {
            int rc_f = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_fast, NULL);
            int rc_r = q4_moe_layer_forward(&ctx, 0u, x_in, K, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
            cmp_stat_t cs = cmp_f32(y_fast, y_ref, K * 2048u);
            if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
            if (cs.max_abs > worst_abs) worst_abs = cs.max_abs;
            if (rc_f != Q4_OK || rc_r != Q4_OK || !(cs.cos_sim >= 0.999999) || !(cs.max_abs <= 1e-5f)) {
                printf("  [FAIL] FITQ submk K=%u: rc_f=%d rc_r=%d cos=%.7f max_abs=%.3e\n",
                       K, rc_f, rc_r, cs.cos_sim, cs.max_abs);
                fitq_ok = 0;
            }
        }
        /* Confirm Q4_SLOT_PINNED ref_count stayed untouched == 0 across all 8 runs! */
        for (uint32_t e = 0u; e < n_exp_syn; e++) {
            if (slots[e].ref_count != 0u) fitq_ok = 0;
        }
        printf("  [%s] Arm21a FITQ Layer Sub-MK (K=1..8, nw=%u, PINNED): worst_cos=%.7f worst_abs=%.3e\n",
               fitq_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL), worst_cos, worst_abs);
        if (!fitq_ok) fails++;

        /* ---- 2. q4_hc_read_ex parity (K=1 & K=4, with & without inj_out) ---- */
        {
            float *R_in    = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
            float *wn      = (float *)aligned_alloc(128u, 8192u * sizeof(float));
            float *wd      = (float *)aligned_alloc(128u, 256u * 8192u * sizeof(float));
            float *wi      = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
            float *wu      = (float *)aligned_alloc(128u, 8192u * 256u * sizeof(float));
            float *m_fast  = (float *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
            float *m_ref   = (float *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
            float inj_f[16], inj_r[16];
            for (uint32_t i = 0u; i < 4u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; R_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f); }
            for (uint32_t i = 0u; i < 8192u; i++) wn[i] = 1.0f;
            for (uint32_t i = 0u; i < 256u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; wd[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
            for (uint32_t i = 0u; i < 4u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; wi[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
            for (uint32_t i = 0u; i < 8192u * 256u; i++) { rng = rng * 1664525u + 1013904223u; wu[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
            q4_tensor_desc_t htd[4]; memset(htd, 0, sizeof(htd));
            q4_tensor_view_t tv_n = { (const uint8_t *)wn, &htd[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            q4_tensor_view_t tv_d = { (const uint8_t *)wd, &htd[1], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            q4_tensor_view_t tv_i = { (const uint8_t *)wi, &htd[2], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            q4_tensor_view_t tv_u = { (const uint8_t *)wu, &htd[3], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

            q4_hc_read_ex(&ctx, R_in, 4u, &tv_n, NULL, &tv_d, &tv_i, &tv_u, &tv_d, 256u, 0u, m_fast, inj_f);
            q4_hc_read_ex(&ctx, R_in, 4u, &tv_n, NULL, &tv_d, &tv_i, &tv_u, NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS, m_ref, inj_r);
            cmp_stat_t cm = cmp_f32(m_fast, m_ref, 4u * 2048u);
            cmp_stat_t ci = cmp_f32(inj_f, inj_r, 16u);
            int hc_ok = (cm.cos_sim >= 0.999999 && cm.max_abs < 1e-6f && ci.max_abs < 1e-6f);
            printf("  [%s] Arm21a q4_hc_read_ex (K=4): cos=%.7f max_abs=%.3e inj_abs=%.3e\n",
                   hc_ok ? "PASS" : "FAIL", cm.cos_sim, cm.max_abs, ci.max_abs);
            if (!hc_ok) fails++;
            free(R_in); free(wn); free(wd); free(wi); free(wu); free(m_fast); free(m_ref);
        }

        /* ---- 3. q4_extract_topk_batch 0-ULP bit-exact parity (n_rows=1,2,3,4,6,8 + edge cases!) ---- */
        {
            const uint32_t nr_list[6] = { 1u, 2u, 3u, 4u, 6u, 8u };
            const uint32_t V_test = 4099u; /* prime non-multiple of 32! */
            const size_t rows_b = ((size_t)8u * V_test * sizeof(float) + 127u) & ~(size_t)127u;
            float *rows = (float *)aligned_alloc(128u, rows_b);
            int topk_ok = 1;
            for (uint32_t ni = 0u; ni < 6u && topk_ok; ni++) {
                uint32_t nr = nr_list[ni];
                for (uint32_t r = 0u; r < nr; r++) {
                    float *rr = rows + (size_t)r * V_test;
                    if (r == 0u) {
                        for (uint32_t v = 0u; v < V_test; v++) {
                            rng = rng * 1664525u + 1013904223u;
                            rr[v] = ((float)(int16_t)(rng >> 16)) * (1.0f / 512.0f);
                        }
                        rr[7] = 99.5f; rr[V_test - 1u] = 99.5f; /* tie -> lower ID 7 wins */
                        rr[1024] = NAN; rr[2048] = -INFINITY;
                    } else if (r == 1u) {
                        for (uint32_t v = 0u; v < V_test; v++) rr[v] = 1.25f; /* all equal */
                    } else if (r == 2u) {
                        for (uint32_t v = 0u; v < V_test; v++) rr[v] = NAN; /* all NaN */
                    } else if (r == 3u) {
                        for (uint32_t v = 0u; v < V_test; v++) rr[v] = -INFINITY; /* all -Inf */
                        rr[1234] = -FLT_MAX; rr[3456] = -FLT_MAX;
                    } else if (r == 4u) {
                        for (uint32_t v = 0u; v < V_test; v++) rr[v] = -50.0f;
                        rr[15] = INFINITY; rr[4000] = INFINITY; rr[2000] = NAN;
                    } else {
                        for (uint32_t v = 0u; v < V_test; v++) {
                            rng = rng * 1664525u + 1013904223u;
                            rr[v] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1024.0f);
                        }
                    }
                }
                uint32_t am_f[8], am_r[8], i16_f[8 * 16], i16_r[8 * 16];
                float    v16_f[8 * 16], v16_r[8 * 16];
                q4_extract_topk_batch(&ctx, rows, nr, V_test, am_f, i16_f, v16_f, 0);
                q4_extract_topk_batch(&ctx, rows, nr, V_test, am_r, i16_r, v16_r, 1);
                if (memcmp(am_f,  am_r,  nr * sizeof(uint32_t)) != 0 ||
                    memcmp(i16_f, i16_r, nr * 16u * sizeof(uint32_t)) != 0 ||
                    memcmp(v16_f, v16_r, nr * 16u * sizeof(float)) != 0) {
                    printf("  [FAIL] Top-16 batch nr=%u mismatch!\n", nr);
                    topk_ok = 0;
                }
                /* Also test argmax-only mode (top16==NULL) */
                q4_extract_topk_batch(&ctx, rows, nr, V_test, am_f, NULL, NULL, 0);
                q4_extract_topk_batch(&ctx, rows, nr, V_test, am_r, NULL, NULL, 1);
                if (memcmp(am_f, am_r, nr * sizeof(uint32_t)) != 0) {
                    printf("  [FAIL] Argmax-only batch nr=%u mismatch!\n", nr);
                    topk_ok = 0;
                }
            }
            printf("  [%s] Arm21a q4_extract_topk_batch (nr=1,2,3,4,6,8, V=%u, NaN/Inf/ties): 0-ULP bit-exact=%d\n",
                   topk_ok ? "PASS" : "FAIL", V_test, topk_ok);
            if (!topk_ok) fails++;
            free(rows);
        }

        q4_engine_destroy(&ctx);
        free(exp_pool); free(cache_mem); free(w_router); free(w_sh_g); free(w_sh_u);
        free(w_sh_d); free(w_sh_sg); free(x_in); free(y_fast); free(y_ref);
    }
    return fails;
}

static int run_arm21b_unit(void) {
    printf("\n=== [UNIT-21B] Arm 21b QSA BF16-Only Indexer (-176 MiB) + DFlash2 Auto-Shortlist & Reusable Arenas ===\n");
    int fails = 0;
    uint32_t rng = 0x21B04140u;

    /* 1. QSA BF16-only indexer (owns_pooled=1, ix_pooled==NULL) + pre-allocated qsa_sel_buf/heap + NOMUT rollback */
    {
        const uint32_t max_ctx = 2640u, n_pref = 2596u, K = 4u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 4u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.rms_norm_eps = 1e-6f;
        hdr.rope_theta = 10000000.0; hdr.qsa_attn_scale = 0.0625f;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_layer_mask = (1ULL << 3);

        uint8_t  *qsa_k  = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, 1u);
        uint8_t  *qsa_v  = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 256u, 1u);
        uint16_t *qsa_sc = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 16u, sizeof(uint16_t));
        float *w_q    = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_kv   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_o    = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_iq   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_ik   = (float *)calloc(128u  * 2048u, sizeof(float));
        float *w_n256 = (float *)calloc(256u, sizeof(float));
        float *w_n128 = (float *)calloc(128u, sizeof(float));
        float *x_in   = (float *)calloc(K * 2048u, sizeof(float));
        float *y_ref  = (float *)calloc(K * 2048u, sizeof(float));
        float *y_fast = (float *)calloc(K * 2048u, sizeof(float));
        if (!qsa_k || !qsa_v || !qsa_sc || !w_q || !w_kv || !w_o || !w_iq || !w_ik ||
            !w_n256 || !w_n128 || !x_in || !y_ref || !y_fast) return 1;

        for (uint32_t i = 0u; i < 256u; i++) w_n256[i] = 0.85f;
        for (uint32_t i = 0u; i < 128u; i++) w_n128[i] = 0.90f;
        for (uint32_t i = 0u; i < 512u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_kv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
            rng = rng * 1664525u + 1013904223u; w_iq[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 128u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t r = 0u; r < 8192u; r++) {
            memcpy(w_q + (size_t)r * 2048u, w_kv + (size_t)(r & 511u) * 2048u, 2048u * sizeof(float));
        }
        for (uint32_t i = 0u; i < 2048u * 4096u; i++) {
            rng = rng * 1664525u + 1013904223u; w_o[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < K * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        for (uint32_t p = 0u; p < n_pref; p++) {
            for (uint32_t c = 0u; c < 512u; c++) qsa_k[p * 512u + c] = (uint8_t)(int8_t)(((p * 5u + c * 3u) & 63u) - 32);
            for (uint32_t c = 0u; c < 256u; c++) qsa_v[p * 256u + c] = (uint8_t)(((p + c) & 15u) | (((p + c + 3u) & 15u) << 4));
            for (uint32_t g = 0u; g < 16u; g++)  qsa_sc[p * 16u + g] = q4_f32_to_f16_bits(0.02f);
        }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.max_ctx_len = max_ctx; st.kv_format = Q4_KV_FMT_K8V4_G64;
        st.qsa_k_vaddr = (uint64_t)(uintptr_t)qsa_k;
        st.qsa_v_vaddr = (uint64_t)(uintptr_t)qsa_v;
        st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qsa_sc;
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);
        q4_tensor_desc_t td[10]; memset(td, 0, sizeof(td));
        td[3].n_dims = 1; td[3].dims[0] = 256u;
        td[4].n_dims = 1; td[4].dims[0] = 256u;
        td[8].n_dims = 1; td[8].dims[0] = 128u;
        td[9].n_dims = 1; td[9].dims[0] = 128u;
        ctx.layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_q,    &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[1], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[2], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[3], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[4], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_o,    &td[5], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,   &td[6], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[7], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[8], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[9], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        q4_qsa_idx_state_t *ix = &ctx.qsa_idx[0];
        /* 1a: Cold append from empty -> must allocate ONLY ix_pooled_bf16 (ix_pooled stays NULL!) */
        int rc0 = q4_qsa_layer_forward(&ctx, 3u, x_in, K, 0u, NULL, 0u, y_fast, NULL);
        int rc1 = q4_qsa_layer_forward(&ctx, 3u, x_in, K, 4u, NULL, 0u, y_fast, NULL);
        int cold_ok = (rc0 == Q4_OK && rc1 == Q4_OK && ix->ix_len == 8u &&
                       ix->ix_pooled == NULL && ix->ix_pooled_bf16 != NULL &&
                       ctx.qsa_sel_buf != NULL && ctx.qsa_heap_buf != NULL);

        /* 1b: Sparse selection (>2048) with BF16-only ix_pooled_bf16 (ix_pooled == NULL!) */
        free(ix->ix_pooled_bf16);
        uint32_t nb_init = n_pref >> 2;
        ix->ix_pooled = NULL;
        ix->ix_pooled_bf16 = (uint16_t *)calloc((size_t)(nb_init + 16u) * 128u, sizeof(uint16_t));
        ix->ix_cap_blocks = nb_init + 16u;
        ix->ix_bf16_cap_blocks = nb_init + 16u;
        ix->owns_pooled = 1;
        for (uint32_t b = 0u; b < nb_init; b++) {
            for (uint32_t d = 0u; d < 128u; d++) {
                rng = rng * 1664525u + 1013904223u;
                float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
                ix->ix_pooled_bf16[(size_t)b * 128u + d] = q4_f32_to_bf16_bits(v);
            }
        }
        for (uint32_t d = 0u; d < 128u; d++) {
            ix->ix_dead_bf16[d] = ix->ix_pooled_bf16[d];
            ix->ix_dead[d] = q4_bf16_to_f32_bits(ix->ix_pooled_bf16[d]);
        }
        ix->ix_len = n_pref;

        int rc_r = q4_qsa_layer_forward(&ctx, 3u, x_in, K, n_pref, NULL, Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref, NULL);
        int rc_f = q4_qsa_layer_forward(&ctx, 3u, x_in, K, n_pref, NULL, Q4_STEP_FLAG_VERIFY_NOMUT, y_fast, NULL);
        cmp_stat_t cs = cmp_f32(y_fast, y_ref, K * 2048u);
        int ok = (cold_ok && rc_r == Q4_OK && rc_f == Q4_OK &&
                  ix->ix_pooled == NULL && ix->ix_len == n_pref &&
                  cs.cos_sim >= 0.999999 && cs.l2_rel < 1e-5);
        printf("  [%s] Arm21b QSA BF16-only indexer (n=%u, ix_pooled==NULL=%d): cos=%.7f l2_rel=%.2e max_abs=%.3e nomut_len=%u\n",
               ok ? "PASS" : "FAIL", n_pref + K, ix->ix_pooled == NULL, cs.cos_sim, cs.l2_rel, cs.max_abs, ix->ix_len);
        if (!ok) fails++;

        q4_engine_destroy(&ctx);
        free(qsa_k); free(qsa_v); free(qsa_sc); free(w_q); free(w_kv); free(w_o);
        free(w_iq); free(w_ik); free(w_n256); free(w_n128); free(x_in); free(y_ref); free(y_fast);
    }

    /* 2. DFlash2 auto-shortlist (unary_logits_out==NULL && !use_r) + reusable buf_df_arena/buf_shortlist_ws */
    {
        const uint32_t V = 4096u, inter = 64u, B = Q4_DF_BLOCK_SIZE;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.vocab_size = V; hdr.rms_norm_eps = 1e-6f;
        q4_dflash2_header_t dfh; memset(&dfh, 0, sizeof(dfh));
        dfh.magic = Q4_MAGIC_DFLASH2; dfh.version = 1u; dfh.n_layers = 1u;
        dfh.hidden_size = Q4_HIDDEN_SIZE; dfh.intermediate_size = inter;
        dfh.n_heads_q = 16u; dfh.n_heads_kv = 2u; dfh.head_dim = 128u;
        dfh.rope_theta = 10000000.0; dfh.rms_norm_eps = 1e-6f;
        dfh.attn_scale = 1.0f / sqrtf(128.0f); dfh.output_multiplier = 1.0f;

        uint16_t *df_ring = (uint16_t *)calloc((size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * 2u * 128u, sizeof(uint16_t));
        float *w_fc    = (float *)calloc(2048u * 10240u, sizeof(float));
        float *w_n2k   = (float *)calloc(2048u, sizeof(float));
        float *w_n128  = (float *)calloc(128u, sizeof(float));
        float *w_2k2k  = (float *)calloc(2048u * 2048u, sizeof(float));
        float *w_256   = (float *)calloc(256u * 2048u, sizeof(float));
        float *w_512   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_cbase = (float *)calloc(8192u, sizeof(float));
        float *w_gu    = (float *)calloc(inter * 2048u, sizeof(float));
        float *w_dn    = (float *)calloc(2048u * inter, sizeof(float));
        float *w_lm    = (float *)calloc((size_t)V * 2048u, sizeof(float));
        uint8_t *w_1b  = (uint8_t *)calloc((size_t)V * 256u, 1u);
        float *taps    = (float *)calloc(4u * 10240u, sizeof(float));
        float *blk_emb = (float *)calloc(B * 2048u, sizeof(float));
        float *fn_ref  = (float *)calloc(B * 2048u, sizeof(float));
        float *fn_fast = (float *)calloc(B * 2048u, sizeof(float));
        float *logits  = (float *)calloc(7u * V, sizeof(float));
        if (!df_ring || !w_fc || !w_n2k || !w_n128 || !w_2k2k || !w_256 || !w_512 || !w_cbase ||
            !w_gu || !w_dn || !w_lm || !w_1b || !taps || !blk_emb || !fn_ref || !fn_fast || !logits) return 1;

        for (uint32_t i = 0u; i < 2048u; i++) w_n2k[i] = 0.9f;
        for (uint32_t i = 0u; i < 128u; i++)  w_n128[i] = 0.9f;
        for (uint32_t i = 0u; i < 8192u; i++) w_cbase[i] = 0.05f;
        for (uint32_t i = 0u; i < 2048u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_2k2k[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 256u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_256[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 512u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_512[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < inter * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_gu[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
            rng = rng * 1664525u + 1013904223u; w_dn[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 4u * 10240u; i++) {
            rng = rng * 1664525u + 1013904223u; taps[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        for (uint32_t r = 0u; r < 2048u; r++) w_fc[(size_t)r * 10240u + (r & 1023u)] = 0.25f;
        for (uint32_t i = 0u; i < B * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; blk_emb[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        /* Sign-aligned LM head (+/- 0.02) so 1-bit W1 popcount ranks exact true top-1 inside Top-512 */
        for (uint32_t v = 0u; v < V; v++) {
            float *row = w_lm + (size_t)v * 2048u;
            for (uint32_t k = 0u; k < 2048u; k++) {
                rng = rng * 1664525u + 1013904223u;
                row[k] = (rng & 0x80000000u) ? 0.02f : -0.02f;
            }
            q4_pack_w1_sign_f32(row, 2048u, w_1b + (size_t)v * 256u);
        }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.df_header_vaddr = (uint64_t)(uintptr_t)&dfh;
        st.df_kv_ring_vaddr = (uint64_t)(uintptr_t)df_ring;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);
        q4_tensor_desc_t td[20]; memset(td, 0, sizeof(td));
        td[3].n_dims  = 1; td[3].dims[0]  = 2048u;
        td[4].n_dims  = 1; td[4].dims[0]  = 2048u;
        td[5].n_dims  = 1; td[5].dims[0]  = 2048u;
        td[6].n_dims  = 1; td[6].dims[0]  = 2048u;
        td[11].n_dims = 1; td[11].dims[0] = 128u;
        td[12].n_dims = 1; td[12].dims[0] = 128u;
        td[16].n_dims = 1; td[16].dims[0] = 8192u;
        td[18].n_dims = 1; td[18].dims[0] = 8192u;
        ctx.global_t[Q4_TID_OUTPUT_LM_HEAD] = (q4_tensor_view_t){ (const uint8_t *)w_lm, &td[0], {0}, 2048u, V, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.global_t[Q4_TID_LM_HEAD_1BIT]   = (q4_tensor_view_t){ w_1b, &td[1], {0}, 2048u, V, 0, 0, Q4_QT_HVX_W1_SIGN, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_global_t[Q4_TID_DF_FC - 100u]             = (q4_tensor_view_t){ (const uint8_t *)w_fc,   &td[2], {0}, 10240u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_global_t[Q4_TID_DF_HIDDEN_NORM - 100u]    = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &td[3], {0}, 1u,     2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_global_t[Q4_TID_DF_NORM - 100u]           = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &td[4], {0}, 1u,     2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_INPUT_LN - 100u]       = (q4_tensor_view_t){ (const uint8_t *)w_n2k,   &td[5],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_POST_ATTN_LN - 100u]   = (q4_tensor_view_t){ (const uint8_t *)w_n2k,   &td[6],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_2k2k,  &td[7],  {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_K_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_256,   &td[8],  {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_V_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_256,   &td[9],  {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_O_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_2k2k,  &td[10], {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_Q_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td[11], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_K_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td[12], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u]      = (q4_tensor_view_t){ (const uint8_t *)w_gu,    &td[13], {0}, 2048u, inter, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u]        = (q4_tensor_view_t){ (const uint8_t *)w_gu,    &td[14], {0}, 2048u, inter, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u]      = (q4_tensor_view_t){ (const uint8_t *)w_dn,    &td[15], {0}, inter, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_cbase, &td[16], {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_512,   &td[17], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_BASE - 100u]  = (q4_tensor_view_t){ (const uint8_t *)w_cbase, &td[18], {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_PROJ - 100u]  = (q4_tensor_view_t){ (const uint8_t *)w_512,   &td[19], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        uint32_t dpos[4] = { 0u, 1u, 2u, 3u };
        int rc_ing = q4_spec_dflash2_ingest_ref(&ctx, taps, dpos, 4u, 0u);
        uint32_t dtoks_ref[7] = {0}, dtoks_sl[7] = {0}, dtoks_sl2[7] = {0};
        float dprobs[7] = {0};

        /* Call 1: unary_logits_out != NULL -> dense full logits (must NOT engage shortlist!) */
        int rc_d = q4_spec_dflash2_block_ref(&ctx, blk_emb, 4u, 1u, 7u, Q4_STEP_FLAG_REF_C_KERNELS,
                                             fn_ref, dtoks_ref, NULL, logits);
        void *arena_p0 = (void *)ctx.buf_df_arena;
        int dense_kept_ws_null = (ctx.buf_shortlist_ws == NULL);

        /* Call 2: unary_logits_out == NULL && !use_r -> MUST auto-enable W1 shortlist & reuse buf_df_arena! */
        int rc_s1 = q4_spec_dflash2_block_ref(&ctx, blk_emb, 4u, 1u, 7u, 0u,
                                              fn_fast, dtoks_sl, dprobs, NULL);
        void *arena_p1 = (void *)ctx.buf_df_arena;
        void *ws_p1    = ctx.buf_shortlist_ws;

        /* Call 3: Repeat -> both buf_df_arena and buf_shortlist_ws must be reused (0 realloc!) */
        int rc_s2 = q4_spec_dflash2_block_ref(&ctx, blk_emb, 4u, 1u, 7u, 0u,
                                              fn_fast, dtoks_sl2, dprobs, NULL);
        cmp_stat_t cs = cmp_f32(fn_fast, fn_ref, B * 2048u);
        int tok_match = (memcmp(dtoks_sl, dtoks_ref, sizeof(dtoks_ref)) == 0 &&
                         memcmp(dtoks_sl2, dtoks_sl, sizeof(dtoks_sl)) == 0);
        int ok = (rc_ing == Q4_OK && rc_d == Q4_OK && rc_s1 == Q4_OK && rc_s2 == Q4_OK &&
                  arena_p0 != NULL && arena_p1 == arena_p0 && (void *)ctx.buf_df_arena == arena_p0 &&
                  dense_kept_ws_null && ws_p1 != NULL && ctx.buf_shortlist_ws == ws_p1 &&
                  cs.cos_sim >= 0.999999 && cs.max_abs < 1e-5f && tok_match);
        printf("  [%s] Arm21b DFlash2 auto-shortlist & arena reuse: cos=%.7f max_abs=%.2e 7/7_match=%d arena_reuse=%d ws_reuse=%d\n",
               ok ? "PASS" : "FAIL", cs.cos_sim, cs.max_abs, tok_match,
               (arena_p0 != NULL && arena_p1 == arena_p0), (ws_p1 != NULL && ctx.buf_shortlist_ws == ws_p1));
        if (!ok) fails++;

        q4_engine_destroy(&ctx);
        free(df_ring); free(w_fc); free(w_n2k); free(w_n128); free(w_2k2k); free(w_256); free(w_512);
        free(w_cbase); free(w_gu); free(w_dn); free(w_lm); free(w_1b); free(taps);
        free(blk_emb); free(fn_ref); free(fn_fast); free(logits);
    }
    return fails;
}

static int run_arm22a_unit(void) {
    printf("\n=== [UNIT-22A] Arm 22a 8q Union QSA (Dense+Sparse) + Df2VocabBand + FITQ top_k=4..16 TokenAlpha ===\n");
    int fails = 0;
    uint32_t rng = 0x22A04311u;

    /* 1. 8-Query Tiled Dense Causal (K=8 split-K + K=16 direct tile) & 8-Query Union-Block Sparse QSA (K=8, P>2048) */
    {
        const uint32_t max_ctx = 2688u, n_pref = 2596u, K_max = 16u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 4u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.rms_norm_eps = 1e-6f;
        hdr.rope_theta = 10000000.0; hdr.qsa_attn_scale = 0.0625f;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_layer_mask = (1ULL << 3);

        uint8_t  *qsa_k  = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, 1u);
        uint8_t  *qsa_v  = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 256u, 1u);
        uint16_t *qsa_sc = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 16u, sizeof(uint16_t));
        float *w_q    = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_kv   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_o    = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_iq   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_ik   = (float *)calloc(128u  * 2048u, sizeof(float));
        float *w_n256 = (float *)calloc(256u, sizeof(float));
        float *w_n128 = (float *)calloc(128u, sizeof(float));
        float *x_in   = (float *)calloc(K_max * 2048u, sizeof(float));
        float *y_ref  = (float *)calloc(K_max * 2048u, sizeof(float));
        float *y_fast = (float *)calloc(K_max * 2048u, sizeof(float));
        if (!qsa_k || !qsa_v || !qsa_sc || !w_q || !w_kv || !w_o || !w_iq || !w_ik ||
            !w_n256 || !w_n128 || !x_in || !y_ref || !y_fast) return 1;

        for (uint32_t i = 0u; i < 256u; i++) w_n256[i] = 0.85f;
        for (uint32_t i = 0u; i < 128u; i++) w_n128[i] = 0.90f;
        for (uint32_t i = 0u; i < 512u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_kv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
            rng = rng * 1664525u + 1013904223u; w_iq[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 128u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t r = 0u; r < 8192u; r++) {
            memcpy(w_q + (size_t)r * 2048u, w_kv + (size_t)(r & 511u) * 2048u, 2048u * sizeof(float));
        }
        for (uint32_t i = 0u; i < 2048u * 4096u; i++) {
            rng = rng * 1664525u + 1013904223u; w_o[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < K_max * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        for (uint32_t p = 0u; p < n_pref; p++) {
            for (uint32_t c = 0u; c < 512u; c++) qsa_k[p * 512u + c] = (uint8_t)(int8_t)(((p * 7u + c * 3u) & 63u) - 32);
            for (uint32_t c = 0u; c < 256u; c++) qsa_v[p * 256u + c] = (uint8_t)(((p + c) & 15u) | (((p + c + 5u) & 15u) << 4));
            for (uint32_t g = 0u; g < 16u; g++)  qsa_sc[p * 16u + g] = q4_f32_to_f16_bits(0.02f);
        }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.max_ctx_len = max_ctx; st.kv_format = Q4_KV_FMT_K8V4_G64;
        st.qsa_k_vaddr = (uint64_t)(uintptr_t)qsa_k;
        st.qsa_v_vaddr = (uint64_t)(uintptr_t)qsa_v;
        st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qsa_sc;
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, K_max);
        q4_tensor_desc_t td[10]; memset(td, 0, sizeof(td));
        td[3].n_dims = 1; td[3].dims[0] = 256u;
        td[4].n_dims = 1; td[4].dims[0] = 256u;
        td[8].n_dims = 1; td[8].dims[0] = 128u;
        td[9].n_dims = 1; td[9].dims[0] = 128u;
        ctx.layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_q,    &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[1], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[2], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[3], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[4], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_o,    &td[5], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,   &td[6], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[7], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[8], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[9], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        /* 1a: Dense causal union-8 (pos_start=127 non-multiple of 4!, K=8 split-K & K=16 tiled) */
        int rc_d8r  = q4_qsa_layer_forward(&ctx, 3u, x_in, 8u,  127u, NULL, Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref,  NULL);
        int rc_d8f  = q4_qsa_layer_forward(&ctx, 3u, x_in, 8u,  127u, NULL, Q4_STEP_FLAG_VERIFY_NOMUT,                              y_fast, NULL);
        cmp_stat_t cd8 = cmp_f32(y_fast, y_ref, 8u * 2048u);
        int rc_d16r = q4_qsa_layer_forward(&ctx, 3u, x_in, 16u, 129u, NULL, Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref,  NULL);
        int rc_d16f = q4_qsa_layer_forward(&ctx, 3u, x_in, 16u, 129u, NULL, Q4_STEP_FLAG_VERIFY_NOMUT,                              y_fast, NULL);
        cmp_stat_t cd16 = cmp_f32(y_fast, y_ref, 16u * 2048u);
        int dense_ok = (rc_d8r == Q4_OK && rc_d8f == Q4_OK && rc_d16r == Q4_OK && rc_d16f == Q4_OK &&
                        ctx.qsa_u8_buf != NULL &&
                        cd8.cos_sim >= 0.999999 && cd8.l2_rel < 1e-5 &&
                        cd16.cos_sim >= 0.999999 && cd16.l2_rel < 1e-5);
        printf("  [%s] Arm22a QSA 8q Dense Causal (K=8,16, pos=127,129, nw=%u): cos8=%.7f l2_8=%.2e cos16=%.7f l2_16=%.2e\n",
               dense_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL),
               cd8.cos_sim, cd8.l2_rel, cd16.cos_sim, cd16.l2_rel);
        if (!dense_ok) fails++;

        /* 1b: Sparse 8-query union-block prefill (P=2596 > 2048, K=8, BF16-only ix_pooled==NULL, NOMUT rollback!) */
        q4_qsa_idx_state_t *ix = &ctx.qsa_idx[0];
        free(ix->ix_pooled_bf16);
        uint32_t nb_init = n_pref >> 2;
        ix->ix_pooled = NULL;
        ix->ix_pooled_bf16 = (uint16_t *)calloc((size_t)(nb_init + 16u) * 128u, sizeof(uint16_t));
        ix->ix_cap_blocks = nb_init + 16u;
        ix->ix_bf16_cap_blocks = nb_init + 16u;
        ix->owns_pooled = 1;
        for (uint32_t b = 0u; b < nb_init; b++) {
            for (uint32_t d = 0u; d < 128u; d++) {
                rng = rng * 1664525u + 1013904223u;
                float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
                ix->ix_pooled_bf16[(size_t)b * 128u + d] = q4_f32_to_bf16_bits(v);
            }
        }
        for (uint32_t d = 0u; d < 128u; d++) {
            ix->ix_dead_bf16[d] = ix->ix_pooled_bf16[d];
            ix->ix_dead[d] = q4_bf16_to_f32_bits(ix->ix_pooled_bf16[d]);
        }
        ix->ix_len = n_pref;

        int rc_sr = q4_qsa_layer_forward(&ctx, 3u, x_in, 8u, n_pref, NULL, Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref,  NULL);
        int rc_sf = q4_qsa_layer_forward(&ctx, 3u, x_in, 8u, n_pref, NULL, Q4_STEP_FLAG_VERIFY_NOMUT,                              y_fast, NULL);
        cmp_stat_t csp = cmp_f32(y_fast, y_ref, 8u * 2048u);
        int sparse_ok = (rc_sr == Q4_OK && rc_sf == Q4_OK && ix->ix_pooled == NULL &&
                         ix->ix_len == n_pref && csp.cos_sim >= 0.999999 && csp.l2_rel < 1e-5);
        printf("  [%s] Arm22a QSA 8q Sparse Union (P=%u, K=8, BF16-only, nw=%u): cos=%.7f l2_rel=%.2e nomut_len=%u\n",
               sparse_ok ? "PASS" : "FAIL", n_pref + 8u, q4_session_n_workers(NULL),
               csp.cos_sim, csp.l2_rel, ix->ix_len);
        if (!sparse_ok) fails++;

        q4_engine_destroy(&ctx);
        free(qsa_k); free(qsa_v); free(qsa_sc); free(w_q); free(w_kv); free(w_o);
        free(w_iq); free(w_ik); free(w_n256); free(w_n128); free(x_in); free(y_ref); free(y_fast);
    }

    /* 2. Df2VocabBand ([0, lo_end) U [hi_start, V)) + mid-vocab auto-fallback + reset */
    {
        const uint32_t V = 8192u, lo_end = 4096u, hi_start = 7936u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.vocab_size = V; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);

        float   *w_lm = (float   *)calloc((size_t)V * 2048u, sizeof(float));
        uint8_t *w_1b = (uint8_t *)calloc((size_t)V * 256u, 1u);
        float   *x3   = (float   *)calloc(3u * 2048u, sizeof(float));
        if (!w_lm || !w_1b || !x3) return 1;
        for (uint32_t v = 0u; v < V; v++) {
            float *row = w_lm + (size_t)v * 2048u;
            for (uint32_t k = 0u; k < 2048u; k++) {
                rng = rng * 1664525u + 1013904223u;
                row[k] = (rng & 0x80000000u) ? 0.02f : -0.02f;
            }
            q4_pack_w1_sign_f32(row, 2048u, w_1b + (size_t)v * 256u);
        }
        /* x3[0] == row 100 (low band), x3[1] == row 8000 (high band), x3[2] == row 5500 (mid band!) */
        memcpy(x3 + 0u * 2048u, w_lm + (size_t)100u  * 2048u, 2048u * sizeof(float));
        memcpy(x3 + 1u * 2048u, w_lm + (size_t)8000u * 2048u, 2048u * sizeof(float));
        memcpy(x3 + 2u * 2048u, w_lm + (size_t)5500u * 2048u, 2048u * sizeof(float));

        q4_tensor_desc_t td[2]; memset(td, 0, sizeof(td));
        q4_tensor_view_t tv_f = { (const uint8_t *)w_lm, &td[0], {0}, 2048u, V, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_1 = { w_1b,                  &td[1], {0}, 2048u, V, 0, 0, Q4_QT_HVX_W1_SIGN, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        uint32_t am_band[3] = {0}, am_full[3] = {0}, t16i_b[3 * 16] = {0};
        float    t16v_b[3 * 16] = {0};

        int rc_b = q4_lm_head_shortlist_batch_f32_ex(&ctx, &tv_f, &tv_1, NULL, x3, 3u, 0u, 512u,
                                                     NULL, t16i_b, t16v_b, am_band, lo_end, hi_start);
        int rc_u = q4_lm_head_shortlist_batch_f32_ex(&ctx, &tv_f, &tv_1, NULL, x3, 3u, 0u, 512u,
                                                     NULL, NULL, NULL, am_full, 0u, 0u);
        int no_mid_in_band = 1;
        for (uint32_t i = 0u; i < 48u; i++) {
            if (t16i_b[i] >= lo_end && t16i_b[i] < hi_start) no_mid_in_band = 0;
        }
        /* Session latch & Q4_OP_RESET_STATE check */
        int latch0 = (ctx.df2_mid_vocab_seen == 0u);
        uint32_t prompt_lo[2] = { 42u, 248100u };
        q4_cmd_t cmd_chk; memset(&cmd_chk, 0, sizeof(cmd_chk));
        cmd_chk.tokens_vaddr = (uint64_t)(uintptr_t)prompt_lo;
        cmd_chk.flags = Q4_STEP_FLAG_HAS_EMBD_IN;
        cmd_chk.embd_in_vaddr = (uint64_t)(uintptr_t)x3;
        float emb_tmp[2 * 2048];
        (void)q4_load_token_embd_f32(&ctx, &cmd_chk, 2u, emb_tmp);
        int latch_lo = (ctx.df2_mid_vocab_seen == 0u);
        uint32_t prompt_mid[2] = { 42u, 150000u };
        cmd_chk.tokens_vaddr = (uint64_t)(uintptr_t)prompt_mid;
        (void)q4_load_token_embd_f32(&ctx, &cmd_chk, 2u, emb_tmp);
        int latch_mid = (ctx.df2_mid_vocab_seen == 1u);
        (void)q4_engine_reset_state(&ctx);
        int latch_rst = (ctx.df2_mid_vocab_seen == 0u);

        int vb_ok = (rc_b == Q4_OK && rc_u == Q4_OK &&
                     am_band[0] == 100u && am_band[1] == 8000u &&
                     (am_band[2] < lo_end || am_band[2] >= hi_start) && no_mid_in_band &&
                     am_full[0] == 100u && am_full[1] == 8000u && am_full[2] == 5500u &&
                     latch0 && latch_lo && latch_mid && latch_rst);
        printf("  [%s] Arm22a Df2VocabBand (lo/hi/mid=[%u,%u,%u] full=[%u,%u,%u] no_mid=%d latch=%d/%d/%d/%d)\n",
               vb_ok ? "PASS" : "FAIL", am_band[0], am_band[1], am_band[2],
               am_full[0], am_full[1], am_full[2], no_mid_in_band,
               latch0, latch_lo, latch_mid, latch_rst);
        if (!vb_ok) fails++;
        q4_engine_destroy(&ctx);
        free(w_lm); free(w_1b); free(x3);
    }

    /* 3. Watch Your Norms (Q4_MOE_CAL_TOKEN_ALPHA) across ALL top_k in {4,6,8,12,16} in FITQ sub-megakernel! */
    {
        const uint32_t n_exp_syn = 20u; /* >= 16 so top_k=16 exercises ALL 16 bits of slot_mask! */
        const uint32_t gu_stride = 532480u;
        const uint32_t dn_stride = 532480u;
        const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
        uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)n_exp_syn * exp_stride);
        size_t cache_bytes = 128u + 256u * sizeof(uint32_t) + n_exp_syn * sizeof(q4_exp_slot_t) + 128u;
        cache_bytes = (cache_bytes + 4095u) & ~4095u;
        uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);
        float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
        float *w_sh_g   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_u   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_d   = (float *)calloc(2048u * 512u, sizeof(float));
        float *w_sh_sg  = (float *)calloc(2048u, sizeof(float));
        float *x_in     = (float *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
        float *y_fast   = (float *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
        float *y_ref    = (float *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
        float *y_off    = (float *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
        if (!exp_pool || !cache_mem || !w_router || !w_sh_g || !w_sh_u || !w_sh_d ||
            !w_sh_sg || !x_in || !y_fast || !y_ref || !y_off) return 1;
        memset(cache_mem, 0, cache_bytes);

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = 8u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.rms_norm_eps = 1e-6f;

        q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
        ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
        ch->max_slots = n_exp_syn; ch->n_pinned_slots = n_exp_syn;
        ch->n_layers_indexed = 1u; ch->n_experts_per_layer = 256u;
        ch->lookup_table_off = 128u; ch->slots_off = 128u + 256u * sizeof(uint32_t);
        uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
        q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
        for (uint32_t e = 0u; e < 256u; e++) lut[e] = 0xFFFFFFFFu;

        uint32_t shared_rng = 0x55551234u;
        for (uint32_t e = 0u; e < n_exp_syn; e++) {
            uint8_t *eb = exp_pool + (size_t)e * exp_stride;
            uint16_t cid = (uint16_t)(e & 3u); /* 4-code mix: t2, t2p5, t3, t4! */
            uint16_t qtf = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cid);
            uint32_t r_g = rng, r_u = rng + 0x1357u;
            fill_syn_fitq_mat(eb,                  gu_stride, cid, 512u,  2048u, 512u, 1u,   &r_g);
            fill_syn_fitq_mat(eb + gu_stride,      gu_stride, cid, 512u,  2048u, 512u, 1u,   &r_u);
            fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cid, 2048u, 512u,  512u, 128u, &rng);
            rng = r_u + 0x2468u;
            const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
            const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
            if (e < 16u) {
                uint32_t sr = shared_rng;
                uint8_t sbuf[256];
                for (uint32_t i = 0u; i < 256u; i++) { sr = sr * 1664525u + 1013904223u; sbuf[i] = (uint8_t)(sr >> 24); }
                memcpy(eb + hg->insign_off, sbuf, 256u);
                memcpy(eb + gu_stride + hu->insign_off, sbuf, 256u);
            } else {
                memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
            }
            edir[e].total_bytes = exp_stride;
            edir[e].gate_off = 0u;             edir[e].gate_bytes = gu_stride;
            edir[e].up_off   = gu_stride;      edir[e].up_bytes   = gu_stride;
            edir[e].down_off = 2u * gu_stride; edir[e].down_bytes = dn_stride;
            edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = qtf;
            edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
            lut[e] = e;
            slots[e].packed_key = e;
            slots[e].state      = Q4_SLOT_PINNED;
            slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
            slots[e].byte_size  = exp_stride;
        }
        /* Route strictly within pinned experts 0..19 with distinct descending scores across tokens */
        for (uint32_t e = 0u; e < 256u; e++) {
            for (uint32_t d = 0u; d < 4u; d++) {
                if (e < n_exp_syn) w_router[(size_t)e * 2048u + d] = 10.0f - 0.15f * (float)((e + 3u * d) % n_exp_syn);
                else               w_router[(size_t)e * 2048u + d] = -10.0f;
            }
        }
        for (uint32_t i = 0u; i < 2048u; i++) w_sh_sg[i] = 0.01f;
        for (uint32_t t = 0u; t < 4u; t++) {
            for (uint32_t d = 0u; d < 2048u; d++) {
                rng = rng * 1664525u + 1013904223u;
                x_in[t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            for (uint32_t d = 0u; d < 4u; d++) x_in[t * 2048u + d] = (d == t) ? 1.5f : 0.05f;
        }

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS]; memset(rgns, 0, sizeof(rgns));
        rgns[0].dsp_vaddr = (uint64_t)(uintptr_t)cache_mem;
        rgns[0].size_bytes = cache_bytes; rgns[0].kind = Q4_RGN_EXP_SLOT_TABLE; rgns[0].flags = Q4_RGN_FLAG_VALID;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;
        st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, rgns, &st, NULL, 4u);
        q4_tensor_desc_t td[5]; memset(td, 0, sizeof(td));
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ (const uint8_t *)w_router, &td[0], {0}, 2048u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_g,   &td[1], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ (const uint8_t *)w_sh_u,   &td[2], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_d,   &td[3], {0}, 512u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sh_sg,  &td[4], {0}, 2048u, 1u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        const uint32_t tk_list[5] = { 4u, 6u, 8u, 12u, 16u };
        const uint32_t bk_list[2] = { 1u, 4u };
        double worst_cos = 1.0;
        float  worst_abs = 0.0f;
        int ok = 1;
        for (uint32_t ti = 0u; ti < 5u; ti++) {
            uint32_t tk = tk_list[ti];
            for (uint32_t bi = 0u; bi < 2u; bi++) {
                uint32_t bk = bk_list[bi];
                ctx.moe_top_k_override   = (uint8_t)tk;
                ctx.moe_k_train_override = 8u;
                ctx.moe_norm_cal         = Q4_MOE_CAL_OFF;
                int rc0 = q4_moe_layer_forward(&ctx, 0u, x_in, bk, 0u, y_off, NULL);
                ctx.moe_norm_cal         = Q4_MOE_CAL_TOKEN_ALPHA;
                int rc_f = q4_moe_layer_forward(&ctx, 0u, x_in, bk, 0u, y_fast, NULL);
                int rc_r = q4_moe_layer_forward(&ctx, 0u, x_in, bk, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
                cmp_stat_t cs  = cmp_f32(y_fast, y_ref, bk * 2048u);
                cmp_stat_t cdf = cmp_f32(y_fast, y_off, bk * 2048u);
                if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
                if (cs.max_abs > worst_abs) worst_abs = cs.max_abs;
                int eq4_ok = (tk == 8u) ? (cdf.max_abs == 0.0f) : (cdf.max_abs > 1e-4f);
                if (rc0 != Q4_OK || rc_f != Q4_OK || rc_r != Q4_OK ||
                    !(cs.cos_sim >= 0.999999) || !(cs.max_abs <= 1e-5f) || !eq4_ok) {
                    printf("  [FAIL] FITQ top_k=%u K=%u: rc=(%d,%d,%d) cos=%.7f ma=%.3e eq4_diff=%.3e\n",
                           tk, bk, rc0, rc_f, rc_r, cs.cos_sim, cs.max_abs, cdf.max_abs);
                    ok = 0;
                }
            }
        }
        for (uint32_t e = 0u; e < n_exp_syn; e++) {
            if (slots[e].ref_count != 0u) ok = 0;
        }
        printf("  [%s] Arm22a FITQ Sub-MK WatchYourNorms (top_k=4,6,8,12,16 x K=1,4, nw=%u): worst_cos=%.7f worst_abs=%.3e\n",
               ok ? "PASS" : "FAIL", q4_session_n_workers(NULL), worst_cos, worst_abs);
        if (!ok) fails++;

        q4_engine_destroy(&ctx);
        free(exp_pool); free(cache_mem); free(w_router); free(w_sh_g); free(w_sh_u);
        free(w_sh_d); free(w_sh_sg); free(x_in); free(y_fast); free(y_ref); free(y_off);
    }
    return fails;
}

static int run_arm23a_unit(void) {
    printf("\n=== [UNIT-23A] Arm 23a QSA Short-Window Bypass + GDN C=64 WY + 32-ch Fused mHC + P12_BF16 ===\n");
    int fails = 0;
    uint32_t rng = 0x23A05150u;

    /* 1. QSA Short-Window (pos_end <= 2048) Indexer Scoring Bypass + >2048 Causal Continuity */
    {
        const uint32_t max_ctx = 2200u, K_max = 16u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 4u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.rms_norm_eps = 1e-6f;
        hdr.rope_theta = 10000000.0; hdr.qsa_attn_scale = 0.0625f;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_layer_mask = (1ULL << 3);

        uint8_t  *qsa_k  = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, 1u);
        uint8_t  *qsa_v  = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 256u, 1u);
        uint16_t *qsa_sc = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 16u, sizeof(uint16_t));
        float *w_q    = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_kv   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_o    = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_iq   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_ik   = (float *)calloc(128u  * 2048u, sizeof(float));
        float *w_n256 = (float *)calloc(256u, sizeof(float));
        float *w_n128 = (float *)calloc(128u, sizeof(float));
        float *x_in   = (float *)calloc(K_max * 2048u, sizeof(float));
        float *y_ref  = (float *)calloc(K_max * 2048u, sizeof(float));
        float *y_fast = (float *)calloc(K_max * 2048u, sizeof(float));
        if (!qsa_k || !qsa_v || !qsa_sc || !w_q || !w_kv || !w_o || !w_iq || !w_ik ||
            !w_n256 || !w_n128 || !x_in || !y_ref || !y_fast) return 1;

        for (uint32_t i = 0u; i < 256u; i++) w_n256[i] = 0.85f;
        for (uint32_t i = 0u; i < 128u; i++) w_n128[i] = 0.90f;
        for (uint32_t i = 0u; i < 512u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_kv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
            rng = rng * 1664525u + 1013904223u; w_iq[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 128u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t r = 0u; r < 8192u; r++) {
            memcpy(w_q + (size_t)r * 2048u, w_kv + (size_t)(r & 511u) * 2048u, 2048u * sizeof(float));
        }
        for (uint32_t i = 0u; i < 2048u * 4096u; i++) {
            rng = rng * 1664525u + 1013904223u; w_o[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < K_max * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.max_ctx_len = max_ctx; st.kv_format = Q4_KV_FMT_K8V4_G64;
        st.qsa_k_vaddr = (uint64_t)(uintptr_t)qsa_k;
        st.qsa_v_vaddr = (uint64_t)(uintptr_t)qsa_v;
        st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qsa_sc;
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, K_max);
        q4_tensor_desc_t td[10]; memset(td, 0, sizeof(td));
        td[3].n_dims = 1; td[3].dims[0] = 256u; td[4].n_dims = 1; td[4].dims[0] = 256u;
        td[8].n_dims = 1; td[8].dims[0] = 128u; td[9].n_dims = 1; td[9].dims[0] = 128u;
        ctx.layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_q,    &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[1], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[2], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[3], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[4], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_o,    &td[5], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,   &td[6], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[7], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[8], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[9], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        const uint32_t k_cases[4] = { 1u, 5u, 8u, 16u };
        int qsa23_ok = 1;
        double worst_cos = 1.0, worst_l2 = 0.0;
        for (uint32_t ci = 0u; ci < 4u; ci++) {
            uint32_t bk = k_cases[ci];
            ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].data = (const uint8_t *)w_iq;
            ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].data = (const uint8_t *)w_n128;
            int rcr = q4_qsa_layer_forward(&ctx, 3u, x_in, bk, 12u, NULL,
                                           Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_VERIFY_NOMUT, y_ref, NULL);
            /* NULL out w_iq & w_iqn to prove short-window path NEVER touches indexer Q weights! */
            ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].data = NULL;
            ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].data = NULL;
            int rcf = q4_qsa_layer_forward(&ctx, 3u, x_in, bk, 12u, NULL,
                                           Q4_STEP_FLAG_VERIFY_NOMUT, y_fast, NULL);
            cmp_stat_t cs = cmp_f32(y_fast, y_ref, bk * 2048u);
            if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
            if (cs.l2_rel  > worst_l2)  worst_l2  = cs.l2_rel;
            if (rcr != Q4_OK || rcf != Q4_OK || !(cs.cos_sim >= 0.999999) || !(cs.l2_rel < 1e-5)) qsa23_ok = 0;
        }
        /* Verify K_idx causal append matches ref bit-identically with w_iq==NULL (so >2048 turns stay exact!) */
        uint16_t ix_ref_snap[4 * 128];
        memset(ix_ref_snap, 0, sizeof(ix_ref_snap));
        ctx.qsa_idx[0].ix_len = 0u;
        ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].data = (const uint8_t *)w_iq;
        ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].data = (const uint8_t *)w_n128;
        int rca_r = q4_qsa_layer_forward(&ctx, 3u, x_in, 16u, 0u, NULL, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
        if (ctx.qsa_idx[0].ix_pooled_bf16) memcpy(ix_ref_snap, ctx.qsa_idx[0].ix_pooled_bf16, sizeof(ix_ref_snap));
        uint32_t ix_len_r = ctx.qsa_idx[0].ix_len;

        ctx.qsa_idx[0].ix_len = 0u;
        if (ctx.qsa_idx[0].ix_pooled_bf16) memset(ctx.qsa_idx[0].ix_pooled_bf16, 0, sizeof(ix_ref_snap));
        ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ].data = NULL;
        ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM].data = NULL;
        int rca_f = q4_qsa_layer_forward(&ctx, 3u, x_in, 16u, 0u, NULL, 0u, y_fast, NULL);
        int kidx_exact = (rca_r == Q4_OK && rca_f == Q4_OK && ix_len_r == 16u &&
                          ctx.qsa_idx[0].ix_len == 16u && ctx.qsa_idx[0].ix_pooled_bf16 != NULL &&
                          memcmp(ix_ref_snap, ctx.qsa_idx[0].ix_pooled_bf16, sizeof(ix_ref_snap)) == 0);
        qsa23_ok = qsa23_ok && kidx_exact;
        printf("  [%s] Arm23a QSA Short-Window Bypass (K=1,5,8,16, w_iq=NULL, nw=%u): worst_cos=%.7f worst_l2=%.2e kidx_bit_exact=%d\n",
               qsa23_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL), worst_cos, worst_l2, kidx_exact);
        if (!qsa23_ok) fails++;

        q4_engine_destroy(&ctx);
        free(qsa_k); free(qsa_v); free(qsa_sc); free(w_q); free(w_kv); free(w_o);
        free(w_iq); free(w_ik); free(w_n256); free(w_n128); free(x_in); free(y_ref); free(y_fast);
    }

    /* 2. GDN C=64 Chunkwise WY (q4_gdn_wy_inv_factored8_64_f32 + q4_deltanet_layer_forward K=32,64 + deep G[t]<-120 + nomut) */
    {
        /* 2a: Direct 64x64 factored8 WY inverse exactness */
        const uint32_t bts[5] = { 1u, 17u, 32u, 48u, 64u };
        float max_inv_diff = 0.0f, max_inv_res = 0.0f;
        for (uint32_t bi = 0u; bi < 5u; bi++) {
            uint32_t bt = bts[bi];
            static float A64[64][64], T64[64][64], Tref[64][64], K64[64][128];
            memset(A64, 0, sizeof(A64)); memset(T64, 0, sizeof(T64)); memset(Tref, 0, sizeof(Tref));
            for (uint32_t i = 0u; i < bt; i++) {
                float ss = 0.0f;
                for (uint32_t d = 0u; d < 128u; d++) {
                    rng = rng * 1664525u + 1013904223u;
                    float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
                    K64[i][d] = v; ss += v * v;
                }
                float inv = 1.0f / sqrtf(ss + 1e-6f);
                for (uint32_t d = 0u; d < 128u; d++) K64[i][d] *= inv;
            }
            float G[64], gs = 0.0f;
            for (uint32_t i = 0u; i < bt; i++) {
                gs -= 0.06f + 0.03f * (float)(i & 3u);
                G[i] = gs;
                float b_i = 0.25f + 0.05f * (float)(i % 5u);
                for (uint32_t j = 0u; j < i; j++) {
                    float d = 0.0f;
                    for (uint32_t r = 0u; r < 128u; r++) d += K64[i][r] * K64[j][r];
                    A64[i][j] = b_i * expf(G[i] - G[j]) * d;
                }
            }
            q4_gdn_wy_inv_factored8_64_f32(&A64[0][0], &T64[0][0], bt);
            for (uint32_t i = 0u; i < bt; i++) {
                Tref[i][i] = 1.0f;
                for (uint32_t j = 0u; j < i; j++) {
                    float s = 0.0f;
                    for (uint32_t m = j; m < i; m++) s += A64[i][m] * Tref[m][j];
                    Tref[i][j] = -s;
                }
            }
            for (uint32_t i = 0u; i < bt; i++) {
                for (uint32_t j = 0u; j < bt; j++) {
                    float df = fabsf(T64[i][j] - Tref[i][j]);
                    if (df > max_inv_diff) max_inv_diff = df;
                    float pr = T64[i][j];
                    for (uint32_t m = j; m < i; m++) pr += A64[i][m] * T64[m][j];
                    float rs = fabsf(pr - ((i == j) ? 1.0f : 0.0f));
                    if (rs > max_inv_res) max_inv_res = rs;
                }
            }
        }
        int inv64_ok = (max_inv_diff < 1e-5f && max_inv_res < 1e-5f);
        printf("  [%s] Arm23a GDN WY factored8_64 (bt=1..64): max_diff=%.2e resid=%.2e\n",
               inv64_ok ? "PASS" : "FAIL", max_inv_diff, max_inv_res);
        if (!inv64_ok) fails++;

        /* 2b: Full q4_deltanet_layer_forward K=32 & K=64 (2 chunks: S=0 then S!=0) + deep negative G[t]<-120 + nomut */
        const uint32_t K_max = 64u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        hdr.gdn_heads_k = 16u; hdr.gdn_heads_v = 32u; hdr.gdn_head_dim = 128u;
        hdr.gdn_conv_kernel = 4u; hdr.qsa_layer_mask = 0ULL;
        hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;

        float *gdn_s_ref  = (float *)calloc(32u * 128u * 128u, sizeof(float));
        float *gdn_s_fast = (float *)calloc(32u * 128u * 128u, sizeof(float));
        float *gdn_s_snap = (float *)calloc(32u * 128u * 128u, sizeof(float));
        float *gdn_c_ref  = (float *)calloc(3u * 8192u, sizeof(float));
        float *gdn_c_fast = (float *)calloc(3u * 8192u, sizeof(float));
        float *w_qkv  = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_gate = (float *)calloc(4096u * 2048u, sizeof(float));
        float *w_ba   = (float *)calloc(64u * 2048u, sizeof(float));
        float *w_out  = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_a    = (float *)calloc(32u, sizeof(float));
        float *w_dt   = (float *)calloc(32u, sizeof(float));
        float *w_conv = (float *)calloc(4u * 8192u, sizeof(float));
        float *w_norm = (float *)calloc(128u, sizeof(float));
        float *x_in   = (float *)calloc(2u * K_max * 2048u, sizeof(float));
        float *y_ref  = (float *)calloc(K_max * 2048u, sizeof(float));
        float *y_fast = (float *)calloc(K_max * 2048u, sizeof(float));
        if (!gdn_s_ref || !gdn_s_fast || !gdn_s_snap || !gdn_c_ref || !gdn_c_fast ||
            !w_qkv || !w_gate || !w_ba || !w_out || !w_a || !w_dt || !w_conv || !w_norm ||
            !x_in || !y_ref || !y_fast) return 1;

        for (uint32_t i = 0u; i < 8192u * 2048u; i++) { rng = rng * 1664525u + 1013904223u; w_qkv[i]  = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (uint32_t i = 0u; i < 4096u * 2048u; i++) { rng = rng * 1664525u + 1013904223u; w_gate[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (uint32_t i = 0u; i < 64u * 2048u; i++)   { rng = rng * 1664525u + 1013904223u; w_ba[i]   = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (uint32_t i = 0u; i < 2048u * 4096u; i++) { rng = rng * 1664525u + 1013904223u; w_out[i]  = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (uint32_t i = 0u; i < 4u * 8192u; i++)    { rng = rng * 1664525u + 1013904223u; w_conv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f); }
        for (uint32_t i = 0u; i < 128u; i++) w_norm[i] = 0.9f;
        for (uint32_t i = 0u; i < 32u; i++)  { w_a[i] = -0.35f; w_dt[i] = -1.2f; }
        for (uint32_t i = 0u; i < 2u * K_max * 2048u; i++) { rng = rng * 1664525u + 1013904223u; x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f); }

        q4_state_desc_t st_r, st_f; memset(&st_r, 0, sizeof(st_r)); memset(&st_f, 0, sizeof(st_f));
        st_r.rm_header_vaddr = st_f.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st_r.gdn_s_vaddr = (uint64_t)(uintptr_t)gdn_s_ref;  st_r.gdn_conv_vaddr = (uint64_t)(uintptr_t)gdn_c_ref;
        st_f.gdn_s_vaddr = (uint64_t)(uintptr_t)gdn_s_fast; st_f.gdn_conv_vaddr = (uint64_t)(uintptr_t)gdn_c_fast;

        q4_engine_ctx_t ctx_r, ctx_f; memset(&ctx_r, 0, sizeof(ctx_r)); memset(&ctx_f, 0, sizeof(ctx_f));
        q4_engine_init(&ctx_r, NULL, NULL, &st_r, NULL, K_max);
        q4_engine_init(&ctx_f, NULL, NULL, &st_f, NULL, K_max);
        q4_tensor_desc_t gtd[8]; memset(gtd, 0, sizeof(gtd));
        gtd[3].n_dims = 1u; gtd[3].dims[0] = 32u;
        gtd[4].n_dims = 1u; gtd[4].dims[0] = 32u;
        gtd[5].n_dims = 2u; gtd[5].dims[0] = 4u; gtd[5].dims[1] = 8192u;
        gtd[6].n_dims = 1u; gtd[6].dims[0] = 128u;
        q4_tensor_view_t tv_qkv  = { (const uint8_t *)w_qkv,  &gtd[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_gate = { (const uint8_t *)w_gate, &gtd[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_ba   = { (const uint8_t *)w_ba,   &gtd[2], {0}, 2048u, 64u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_a    = { (const uint8_t *)w_a,    &gtd[3], {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_dt   = { (const uint8_t *)w_dt,   &gtd[4], {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_conv = { (const uint8_t *)w_conv, &gtd[5], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_norm = { (const uint8_t *)w_norm, &gtd[6], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_out  = { (const uint8_t *)w_out,  &gtd[7], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_engine_ctx_t *ctxs[2] = { &ctx_r, &ctx_f };
        for (int ci = 0; ci < 2; ci++) {
            ctxs[ci]->layer_t[0][Q4_TID_GDN_QKV]        = tv_qkv;
            ctxs[ci]->layer_t[0][Q4_TID_GDN_GATE]       = tv_gate;
            ctxs[ci]->layer_t[0][Q4_TID_SSM_BETA_ALPHA] = tv_ba;
            ctxs[ci]->layer_t[0][Q4_TID_SSM_A]          = tv_a;
            ctxs[ci]->layer_t[0][Q4_TID_SSM_DT_BIAS]    = tv_dt;
            ctxs[ci]->layer_t[0][Q4_TID_SSM_CONV1D]     = tv_conv;
            ctxs[ci]->layer_t[0][Q4_TID_SSM_NORM]       = tv_norm;
            ctxs[ci]->layer_t[0][Q4_TID_SSM_OUT]        = tv_out;
        }
        const uint32_t g_ks[2] = { 32u, 64u };
        int gdn23_ok = 1;
        double worst_gcos = 1.0;
        float  worst_gabs = 0.0f;
        for (uint32_t ki = 0u; ki < 2u; ki++) {
            uint32_t bk = g_ks[ki];
            memset(gdn_s_ref,  0, 32u * 128u * 128u * sizeof(float));
            memset(gdn_s_fast, 0, 32u * 128u * 128u * sizeof(float));
            memset(gdn_c_ref,  0, 3u * 8192u * sizeof(float));
            memset(gdn_c_fast, 0, 3u * 8192u * sizeof(float));
            /* 2 consecutive chunks: ch=0 (S=0) then ch=1 (S!=0)! */
            for (uint32_t ch = 0u; ch < 2u; ch++) {
                const float *xc = x_in + (size_t)ch * bk * 2048u;
                int rr = q4_deltanet_layer_forward(&ctx_r, 0u, xc, bk, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
                int rf = q4_deltanet_layer_forward(&ctx_f, 0u, xc, bk, Q4_STEP_FLAG_USE_HMX,       y_fast, NULL);
                cmp_stat_t cs = cmp_f32(y_fast, y_ref, bk * 2048u);
                if (cs.cos_sim < worst_gcos) worst_gcos = cs.cos_sim;
                if (cs.max_abs > worst_gabs) worst_gabs = cs.max_abs;
                if (rr != Q4_OK || rf != Q4_OK || !(cs.cos_sim >= 0.999999) || !(cs.max_abs < 1e-4f)) gdn23_ok = 0;
            }
            /* Verify NOMUT preserves S exactly on K=bk */
            memcpy(gdn_s_snap, gdn_s_fast, 32u * 128u * 128u * sizeof(float));
            int rn = q4_deltanet_layer_forward(&ctx_f, 0u, x_in, bk, Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_VERIFY_NOMUT, y_fast, NULL);
            if (rn != Q4_OK || memcmp(gdn_s_snap, gdn_s_fast, 32u * 128u * 128u * sizeof(float)) != 0) gdn23_ok = 0;
        }
        /* Overflow-safety test: deep negative G[t] < -120 across K=64 */
        for (uint32_t i = 0u; i < 32u; i++) { w_a[i] = 1.0f; w_dt[i] = 2.5f; } /* g = -exp(1)*softplus(2.5) ~ -7.0/tok -> G[63] ~ -448! */
        memset(gdn_s_ref,  0, 32u * 128u * 128u * sizeof(float));
        memset(gdn_s_fast, 0, 32u * 128u * 128u * sizeof(float));
        memset(gdn_c_ref,  0, 3u * 8192u * sizeof(float));
        memset(gdn_c_fast, 0, 3u * 8192u * sizeof(float));
        int rr_ov = q4_deltanet_layer_forward(&ctx_r, 0u, x_in, 64u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
        int rf_ov = q4_deltanet_layer_forward(&ctx_f, 0u, x_in, 64u, Q4_STEP_FLAG_USE_HMX,       y_fast, NULL);
        cmp_stat_t cs_ov = cmp_f32(y_fast, y_ref, 64u * 2048u);
        int ov_fin = 1;
        for (uint32_t i = 0u; i < 64u * 2048u; i++) if (!isfinite(y_fast[i])) { ov_fin = 0; break; }
        if (rr_ov != Q4_OK || rf_ov != Q4_OK || !ov_fin || !(cs_ov.cos_sim >= 0.999999) || !(cs_ov.max_abs < 1e-4f)) gdn23_ok = 0;
        printf("  [%s] Arm23a GDN C=64 WY (K=32,64 x2 chunks + G<-120 + nomut, nw=%u): worst_cos=%.7f worst_abs=%.2e ov_abs=%.2e fin=%d\n",
               gdn23_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL), worst_gcos, worst_gabs, cs_ov.max_abs, ov_fin);
        if (!gdn23_ok) fails++;

        q4_engine_destroy(&ctx_r); q4_engine_destroy(&ctx_f);
        free(gdn_s_ref); free(gdn_s_fast); free(gdn_s_snap); free(gdn_c_ref); free(gdn_c_fast);
        free(w_qkv); free(w_gate); free(w_ba); free(w_out); free(w_a); free(w_dt);
        free(w_conv); free(w_norm); free(x_in); free(y_ref); free(y_fast);
    }

    /* 3. 32-ch VTCM-Tiled Fused mHC Collapse (q4_hc_read_ex across K=1,7,16,32,64 for Q8_G64 + W4_G64 + F16 w_inj) */
    {
        const uint32_t K_max = 64u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, K_max);

        const size_t tb_dn_q8 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u);
        const size_t tb_up_q8 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u);
        const size_t tb_up_w4 = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 256u);
        uint8_t  *w_dn_q8 = (uint8_t  *)aligned_alloc(128u, 8u   * tb_dn_q8);
        uint8_t  *w_up_q8 = (uint8_t  *)aligned_alloc(128u, 256u * tb_up_q8);
        uint8_t  *w_up_w4 = (uint8_t  *)aligned_alloc(128u, 256u * tb_up_w4);
        uint16_t *w_inj16 = (uint16_t *)aligned_alloc(128u, 4u * 8192u * sizeof(uint16_t));
        float    *w_norm  = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
        float    *R_in    = (float    *)aligned_alloc(128u, K_max * 8192u * sizeof(float));
        float    *m_fast  = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *m_ref   = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *inj_f   = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));
        float    *inj_r   = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));
        if (!w_dn_q8 || !w_up_q8 || !w_up_w4 || !w_inj16 || !w_norm || !R_in ||
            !m_fast || !m_ref || !inj_f || !inj_r) return 1;

        for (uint32_t i = 0u; i < 8192u; i++) w_norm[i] = 0.95f;
        for (uint32_t i = 0u; i < 4u * 8192u; i++) {
            rng = rng * 1664525u + 1013904223u;
            w_inj16[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f));
        }
        for (uint32_t i = 0u; i < K_max * 8192u; i++) {
            rng = rng * 1664525u + 1013904223u;
            R_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        /* Fill Q8_G64 TILE32 w_dn [256x8192] & w_up [8192x256] */
        for (uint32_t ti = 0u; ti < 8u; ti++) {
            uint8_t *tp = w_dn_q8 + (size_t)ti * tb_dn_q8;
            int8_t  *q  = (int8_t *)tp;
            uint16_t *s = (uint16_t *)(tp + 32u * 8192u);
            for (uint32_t i = 0u; i < 32u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; int8_t v = (int8_t)(rng >> 24); q[i] = (v == -128) ? -127 : v; }
            for (uint32_t i = 0u; i < 32u * 128u; i++)  s[i] = q4_f32_to_f16_bits(0.0004f);
        }
        for (uint32_t ti = 0u; ti < 256u; ti++) {
            uint8_t *tp8 = w_up_q8 + (size_t)ti * tb_up_q8;
            int8_t  *q8  = (int8_t *)tp8;
            uint16_t *s8 = (uint16_t *)(tp8 + 32u * 256u);
            uint8_t *tp4 = w_up_w4 + (size_t)ti * tb_up_w4;
            uint8_t *q4  = tp4;
            uint16_t *s4 = (uint16_t *)(tp4 + 16u * 256u);
            if (ti < 8u) {
                for (uint32_t i = 0u; i < 32u * 256u; i++) { rng = rng * 1664525u + 1013904223u; int8_t v = (int8_t)(rng >> 24); q8[i] = (v == -128) ? -127 : v; }
                for (uint32_t i = 0u; i < 32u * 4u; i++)   s8[i] = q4_f32_to_f16_bits(0.002f);
                for (uint32_t i = 0u; i < 16u * 256u; i++) { rng = rng * 1664525u + 1013904223u; q4[i] = (uint8_t)(rng >> 24); }
                for (uint32_t i = 0u; i < 32u * 4u; i++)   s4[i] = q4_f32_to_f16_bits(0.015f);
            } else {
                memcpy(tp8, w_up_q8 + (size_t)(ti & 7u) * tb_up_q8, tb_up_q8);
                memcpy(tp4, w_up_w4 + (size_t)(ti & 7u) * tb_up_w4, tb_up_w4);
            }
        }
        q4_tensor_desc_t htd[5]; memset(htd, 0, sizeof(htd));
        q4_tensor_view_t tv_n  = { (const uint8_t *)w_norm,  &htd[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_d  = { w_dn_q8,                  &htd[1], {0}, 8192u, 256u,  0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t tv_i  = { (const uint8_t *)w_inj16, &htd[2], {0}, 8192u, 4u,    0, 0, Q4_QT_F16,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_u8 = { w_up_q8,                  &htd[3], {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t tv_u4 = { w_up_w4,                  &htd[4], {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        const uint32_t hc_ks[5] = { 1u, 7u, 16u, 32u, 64u };
        int mhc23_ok = 1;
        double worst_hcos = 1.0;
        float worst_habs = 0.0f, worst_iabs = 0.0f;
        for (int qt_idx = 0; qt_idx < 2; qt_idx++) {
            const q4_tensor_view_t *tv_u = qt_idx ? &tv_u4 : &tv_u8;
            for (uint32_t ki = 0u; ki < 5u; ki++) {
                uint32_t bk = hc_ks[ki];
                q4_hc_read_ex(&ctx, R_in, bk, &tv_n, NULL, &tv_d, &tv_i, tv_u, NULL, 0u, Q4_STEP_FLAG_USE_HMX, m_fast, inj_f);
                q4_hc_read_ex(&ctx, R_in, bk, &tv_n, NULL, &tv_d, &tv_i, tv_u, NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS, m_ref, inj_r);
                cmp_stat_t cm = cmp_f32(m_fast, m_ref, bk * 2048u);
                cmp_stat_t ci = cmp_f32(inj_f, inj_r, bk * 4u);
                if (cm.cos_sim < worst_hcos) worst_hcos = cm.cos_sim;
                if (cm.max_abs > worst_habs) worst_habs = cm.max_abs;
                if (ci.max_abs > worst_iabs) worst_iabs = ci.max_abs;
                if (!(cm.cos_sim >= 0.999999) || !(cm.max_abs < 2e-5f) || !(ci.max_abs < 2e-5f)) mhc23_ok = 0;
            }
        }
        printf("  [%s] Arm23a Fused 32-ch mHC (K=1,7,16,32,64 x Q8/W4 + F16 inj, nw=%u): worst_cos=%.7f worst_m=%.2e worst_inj=%.2e\n",
               mhc23_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL), worst_hcos, worst_habs, worst_iabs);
        if (!mhc23_ok) fails++;

        q4_engine_destroy(&ctx);
        free(w_dn_q8); free(w_up_q8); free(w_up_w4); free(w_inj16); free(w_norm);
        free(R_in); free(m_fast); free(m_ref); free(inj_f); free(inj_r);
    }

    /* 4. HVX_P12_BF16 EX_SPLIT256 + ZERO_SM_ON_15 + CSR Escape 0-ULP Round-Trip Spec Verification */
    {
        uint16_t bf_orig[512], bf_rec[512];
        uint8_t  sm[512], ex[256], lut_hi[16], lut_lo[16], codes[512];
        float    x[512];
        uint16_t ecol[16]; float ev[16]; uint32_t n_esc = 0u;
        const uint8_t ex_lut[16] = { 120u,121u,122u,123u,124u,125u,126u,127u,128u,129u,130u,131u,132u,133u,134u,0u };
        for (uint32_t c = 0u; c < 16u; c++) { lut_hi[c] = (uint8_t)((ex_lut[c] >> 1) & 0x7Fu); lut_lo[c] = (uint8_t)((ex_lut[c] & 1u) << 7); }
        for (uint32_t k = 0u; k < 512u; k++) {
            rng = rng * 1664525u + 1013904223u; x[k] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
            rng = rng * 1664525u + 1013904223u;
            uint16_t b = (k == 0u) ? 0x0000u : (k == 1u) ? 0x8000u : (k == 2u) ? 0x0041u : (k == 257u) ? 0x3913u
                       : (uint16_t)((((rng >> 31) & 1u) << 15) | ((uint32_t)ex_lut[(rng >> 8) % 15u] << 7) | (rng & 0x7Fu));
            bf_orig[k] = b;
            uint8_t e8 = (uint8_t)((b >> 7) & 0xFFu), mn = (uint8_t)(b & 0x7Fu), sg = (uint8_t)((b >> 15) & 1u);
            if (e8 == 0u && mn == 0u) { codes[k] = 15u; sm[k] = 0u; }
            else if (e8 >= 120u && e8 <= 134u) { codes[k] = (uint8_t)(e8 - 120u); sm[k] = (uint8_t)((sg << 7) | mn); }
            else { codes[k] = 15u; sm[k] = 0u; ecol[n_esc] = (uint16_t)k; ev[n_esc] = q4_bf16_to_f32_bits(b); n_esc++; }
        }
        for (uint32_t b = 0u; b < 512u; b += 256u) {
            for (uint32_t j = 0u; j < 128u; j++) ex[(b >> 1) + j] = (uint8_t)((codes[b + j] & 0xFu) | ((codes[b + 128u + j] & 0xFu) << 4));
        }
        float dot_p12 = 0.0f, dot_ref = 0.0f;
        uint32_t mism = 0u;
        for (uint32_t b = 0u; b < 512u; b += 256u) {
            for (uint32_t j = 0u; j < 128u; j++) {
                uint8_t eb = ex[(b >> 1) + j];
                uint8_t c0 = eb & 0xFu, c1 = eb >> 4;
                uint16_t r0 = (uint16_t)((((sm[b + j] & 0x80u) | lut_hi[c0]) << 8) | ((sm[b + j] & 0x7Fu) | lut_lo[c0]));
                uint16_t r1 = (uint16_t)((((sm[b + 128u + j] & 0x80u) | lut_hi[c1]) << 8) | ((sm[b + 128u + j] & 0x7Fu) | lut_lo[c1]));
                bf_rec[b + j] = r0; bf_rec[b + 128u + j] = r1;
                dot_p12 += q4_bf16_to_f32_bits(r0) * x[b + j] + q4_bf16_to_f32_bits(r1) * x[b + 128u + j];
            }
        }
        for (uint32_t e = 0u; e < n_esc; e++) { bf_rec[ecol[e]] = bf_orig[ecol[e]]; dot_p12 += ev[e] * x[ecol[e]]; }
        for (uint32_t k = 0u; k < 512u; k++) {
            uint16_t exp_b = (bf_orig[k] == 0x8000u) ? 0x0000u : bf_orig[k];
            if (bf_rec[k] != exp_b) mism++;
            dot_ref += q4_bf16_to_f32_bits(bf_orig[k]) * x[k];
        }
        float p12_rel = fabsf(dot_p12 - dot_ref) / (fabsf(dot_ref) + 1e-6f);
        int p12_ok = (mism == 0u && p12_rel < 1e-6f);
        printf("  [%s] Arm23a HVX_P12_BF16 EX_SPLIT256 + CSR escapes (K=512, n_esc=%u): mism=%u dot_rel=%.2e\n",
               p12_ok ? "PASS" : "FAIL", n_esc, mism, p12_rel);
        if (!p12_ok) fails++;
    }

    return fails;
}

/* =========================================================================
 * Arm 23b Unit Suite: P0 HVX_P12_BF16 end-to-end 0-ULP parity + fail-closed
 * validation, AND P1 Q4LP Zero-LoRA Adaptive Recurrent Depth (40L trunk!)
 * ========================================================================= */

static uint32_t arm23b_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (uint32_t b = 0u; b < 8u; b++) {
            uint32_t m = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & m);
        }
    }
    return ~crc;
}

/* Exact P12B encoder matching tools/pack_p12_q4rm.py byte-for-byte */
static uint8_t *arm23b_pack_p12(const uint16_t *bf16_in, uint32_t n_rows, uint32_t k_cols,
                                int split256, uint64_t *out_bytes) {
    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    const size_t total = (size_t)n_rows * k_cols;
    for (size_t i = 0u; i < total; i++) {
        uint16_t b = bf16_in[i];
        if (b == 0x8000u) b = 0x0000u;
        if ((b & 0x7FFFu) == 0u) continue;
        uint8_t ex = (uint8_t)((b >> 7) & 0xFFu);
        if (ex > 0u && ex < 255u) hist[ex]++;
    }
    uint8_t exp_lut[16];
    memset(exp_lut, 0, sizeof(exp_lut));
    uint8_t used[256];
    memset(used, 0, sizeof(used));
    for (uint32_t s = 0u; s < 15u; s++) {
        uint32_t best_c = 0u, best_e = 0u;
        for (uint32_t e = 1u; e < 255u; e++) {
            if (!used[e] && hist[e] > best_c) { best_c = hist[e]; best_e = e; }
        }
        if (best_c == 0u) break;
        exp_lut[s] = (uint8_t)best_e;
        used[best_e] = 1u;
    }
    exp_lut[15] = 0u;
    uint8_t exp2code[256];
    memset(exp2code, 15, sizeof(exp2code));
    for (uint32_t s = 0u; s < 15u; s++) {
        if (exp_lut[s] != 0u) exp2code[exp_lut[s]] = (uint8_t)s;
    }

    uint32_t nnz = 0u;
    for (size_t i = 0u; i < total; i++) {
        uint16_t b = bf16_in[i];
        if (b == 0x8000u) b = 0x0000u;
        if ((b & 0x7FFFu) == 0u) continue;
        uint8_t ex = (uint8_t)((b >> 7) & 0xFFu);
        if (exp2code[ex] == 15u) nnz++;
    }

    const uint32_t sm_off     = 384u;
    const uint32_t ex_off     = (uint32_t)(((size_t)sm_off + total + 127u) & ~(size_t)127u);
    const uint32_t rowptr_off = (uint32_t)(((size_t)ex_off + (total >> 1) + 127u) & ~(size_t)127u);
    const uint32_t ecol_off   = (uint32_t)(((size_t)rowptr_off + ((size_t)n_rows + 1u) * 4u + 127u) & ~(size_t)127u);
    const uint32_t ev_off     = (uint32_t)(((size_t)ecol_off + (size_t)nnz * 4u + 127u) & ~(size_t)127u);
    const uint32_t guard_off  = (uint32_t)(((size_t)ev_off + (size_t)nnz * 4u + 127u) & ~(size_t)127u);
    const uint32_t total_b    = guard_off + 128u;

    uint8_t *blob = (uint8_t *)calloc(1u, total_b);
    if (!blob) return NULL;
    q4_p12_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic       = Q4_P12_MAT_MAGIC;
    hdr.version     = Q4_P12_VERSION;
    hdr.flags       = (uint16_t)(Q4_P12_FLAG_ZERO_SM_ON_15 | Q4_P12_FLAG_GUARD_TAIL_128B |
                                 (split256 ? Q4_P12_FLAG_EX_SPLIT256 : 0u) | Q4_P12_FLAG_HAS_CRC32);
    hdr.n_rows      = n_rows;
    hdr.k_cols      = k_cols;
    hdr.nnz_esc     = nnz;
    hdr.sm_off      = sm_off;
    hdr.ex_off      = ex_off;
    hdr.rowptr_off  = rowptr_off;
    hdr.ecol_off    = ecol_off;
    hdr.ev_off      = ev_off;
    hdr.total_bytes = total_b;
    for (uint32_t i = 0u; i < 16u; i++) {
        hdr.exp_lut[i]   = exp_lut[i];
        hdr.lut_hi_16[i] = (uint8_t)(exp_lut[i] >> 1);
        hdr.lut_lo_16[i] = (uint8_t)((exp_lut[i] & 1u) << 7);
    }

    uint8_t *vlut_hi = blob + 128u;
    uint8_t *vlut_lo = blob + 256u;
    for (uint32_t j = 0u; j < 128u; j++) {
        vlut_hi[j] = hdr.lut_hi_16[(j >> 1) & 15u];
        vlut_lo[j] = hdr.lut_lo_16[(j >> 1) & 15u];
    }

    uint8_t  *sm_p = blob + sm_off;
    uint8_t  *ex_p = blob + ex_off;
    uint32_t *rp_p = (uint32_t *)(blob + rowptr_off);
    uint32_t *ec_p = (uint32_t *)(blob + ecol_off);
    float    *ev_p = (float    *)(blob + ev_off);
    uint32_t cur_esc = 0u;
    rp_p[0] = 0u;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const uint16_t *row_bf = bf16_in + (size_t)r * k_cols;
        uint8_t *sm_r = sm_p + (size_t)r * k_cols;
        uint8_t *ex_r = ex_p + (size_t)r * (k_cols >> 1);
        for (uint32_t c = 0u; c < k_cols; c++) {
            uint16_t b = row_bf[c];
            if (b == 0x8000u) b = 0x0000u;
            uint8_t ex = (uint8_t)((b >> 7) & 0xFFu);
            uint8_t cd = ((b & 0x7FFFu) == 0u) ? 15u : exp2code[ex];
            if (cd == 15u) {
                sm_r[c] = 0u;
                if ((b & 0x7FFFu) != 0u) {
                    ec_p[cur_esc] = c;
                    ev_p[cur_esc] = q4_bf16_to_f32_bits(b);
                    cur_esc++;
                }
            } else {
                sm_r[c] = (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
            }
        }
        rp_p[r + 1u] = cur_esc;
        if (split256) {
            for (uint32_t blk = 0u; blk < (k_cols >> 8); blk++) {
                for (uint32_t j = 0u; j < 128u; j++) {
                    uint16_t b0 = row_bf[blk * 256u + j];
                    uint16_t b1 = row_bf[blk * 256u + 128u + j];
                    uint8_t c0 = ((b0 & 0x7FFFu) == 0u) ? 15u : exp2code[(b0 >> 7) & 0xFFu];
                    uint8_t c1 = ((b1 & 0x7FFFu) == 0u) ? 15u : exp2code[(b1 >> 7) & 0xFFu];
                    ex_r[blk * 128u + j] = (uint8_t)(c0 | (c1 << 4));
                }
            }
        } else {
            for (uint32_t i = 0u; i < (k_cols >> 1); i++) {
                uint16_t b0 = row_bf[2u * i];
                uint16_t b1 = row_bf[2u * i + 1u];
                uint8_t c0 = ((b0 & 0x7FFFu) == 0u) ? 15u : exp2code[(b0 >> 7) & 0xFFu];
                uint8_t c1 = ((b1 & 0x7FFFu) == 0u) ? 15u : exp2code[(b1 >> 7) & 0xFFu];
                ex_r[i] = (uint8_t)(c0 | (c1 << 4));
            }
        }
    }
    hdr.crc32_payload = arm23b_crc32_ieee(blob + 128u, total_b - 128u);
    memcpy(blob, &hdr, sizeof(hdr));
    if (out_bytes) *out_bytes = (uint64_t)total_b;
    return blob;
}

static void arm23b_fill_bf16_mat(uint16_t *dst, uint32_t n_rows, uint32_t k_cols,
                                 uint32_t *rng, float scale, int inject_edges) {
    for (uint32_t r = 0u; r < n_rows; r++) {
        for (uint32_t c = 0u; c < k_cols; c++) {
            *rng = (*rng) * 1664525u + 1013904223u;
            float v = ((float)(int16_t)((*rng) >> 16)) * scale;
            if (inject_edges) {
                if ((c & 255u) == 11u) v *= 64.0f;           /* CSR escape (large exp) */
                else if ((c & 255u) == 37u) v = -0.0f;       /* -0.0 canonicalization */
                else if ((c & 255u) == 73u) v = 0.0f;        /* +0.0 */
                else if (r == 0u && c == 99u) {              /* BF16 subnormal -> CSR escape */
                    dst[(size_t)r * k_cols + c] = 0x0015u;
                    continue;
                }
            }
            dst[(size_t)r * k_cols + c] = q4_f32_to_bf16_bits(v);
        }
    }
}

static int run_arm23b_unit(void) {
    printf("\n=== [UNIT-23B] Arm 23b HVX_P12_BF16 End-to-End + Q4LP Zero-LoRA Adaptive Recurrent Depth ===\n");
    int fails = 0;
    uint32_t rng = 0x23B0CAFEu;

    /* 1. P0: HVX_P12_BF16 0-ULP parity across dequant, linear (K=1/8/32), pair, HC, MoE, QSA + fail-closed */
    {
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 4u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.rms_norm_eps = 1e-6f;
        hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF; hdr.qsa_top_k_tokens = 2048u;
        hdr.qsa_attn_scale = 0.0625f; hdr.n_experts = 8u; hdr.n_experts_used = 1u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.router_scale = 1.0f;

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.max_ctx_len     = 32u;
        st.kv_format       = Q4_KV_FMT_FP16;
        uint16_t *qsa_k = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * 32u * 512u, 2u);
        uint16_t *qsa_v = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * 32u * 512u, 2u);
        st.qsa_k_vaddr = (uint64_t)(uintptr_t)qsa_k;
        st.qsa_v_vaddr = (uint64_t)(uintptr_t)qsa_v;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 32u) != Q4_OK) {
            printf("  [FAIL] Arm23b P12 init\n");
            free(qsa_k); free(qsa_v);
            return 1;
        }

        /* 1a. Fail-closed P12 validation (bad magic, missing ZERO_SM_ON_15, exp_lut[15]!=0, truncated, bad rowptr) */
        const uint32_t R0 = 128u, K0 = 512u;
        uint16_t *w_bf = (uint16_t *)malloc((size_t)R0 * K0 * 2u);
        arm23b_fill_bf16_mat(w_bf, R0, K0, &rng, 0.0002f, 1);
        uint64_t p12_b_s = 0ULL, p12_b_leg = 0ULL;
        uint8_t *w_p12_s   = arm23b_pack_p12(w_bf, R0, K0, 1, &p12_b_s);
        uint8_t *w_p12_leg = arm23b_pack_p12(w_bf, R0, K0, 0, &p12_b_leg);
        int fc_ok = (q4_p12_validate_blob(w_p12_s, R0, K0, p12_b_s, NULL) == Q4_OK) &&
                    (q4_p12_validate_blob(w_p12_leg, R0, K0, p12_b_leg, NULL) == Q4_OK);
        uint8_t *bad = (uint8_t *)malloc((size_t)p12_b_s);
        memcpy(bad, w_p12_s, (size_t)p12_b_s); bad[0] ^= 0xFFu;
        fc_ok &= (q4_p12_validate_blob(bad, R0, K0, p12_b_s, NULL) == Q4_ERR_BAD_MAGIC);
        memcpy(bad, w_p12_s, (size_t)p12_b_s); ((q4_p12_mat_hdr_t *)bad)->flags &= (uint16_t)~Q4_P12_FLAG_ZERO_SM_ON_15;
        fc_ok &= (q4_p12_validate_blob(bad, R0, K0, p12_b_s, NULL) != Q4_OK);
        memcpy(bad, w_p12_s, (size_t)p12_b_s); ((q4_p12_mat_hdr_t *)bad)->exp_lut[15] = 127u;
        fc_ok &= (q4_p12_validate_blob(bad, R0, K0, p12_b_s, NULL) != Q4_OK);
        memcpy(bad, w_p12_s, (size_t)p12_b_s);
        fc_ok &= (q4_p12_validate_blob(bad, R0, K0, p12_b_s - 64ULL, NULL) != Q4_OK);
        free(bad);

        /* 1b. Exact 0-ULP dequant parity for BOTH EX_SPLIT256=1 and EX_SPLIT256=0 */
        float dq_bf[512], dq_s[512], dq_l[512];
        uint32_t dq_mism = 0u;
        for (uint32_t r = 0u; r < R0; r++) {
            q4_dequant_row_ref(Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 0u, 2, (const uint8_t *)w_bf, NULL, r, K0, dq_bf);
            q4_dequant_row_ref(Q4_QT_HVX_P12_BF16, Q4_LAYOUT_HVX_P12, 0u, 2, w_p12_s, NULL, r, K0, dq_s);
            q4_dequant_row_ref(Q4_QT_HVX_P12_BF16, Q4_LAYOUT_HVX_P12, 0u, 2, w_p12_leg, NULL, r, K0, dq_l);
            for (uint32_t c = 0u; c < K0; c++) {
                /* Canonicalize -0.0 -> +0.0 on reference */
                float rb = (dq_bf[c] == 0.0f) ? 0.0f : dq_bf[c];
                if (memcmp(&rb, &dq_s[c], 4) != 0 || memcmp(&rb, &dq_l[c], 4) != 0) dq_mism++;
            }
        }

        /* 1c. q4_linear_f32 (K=1, 8, 32) & q4_linear_pair_shared_x parity (P12 vs BF16) */
        q4_tensor_view_t tv_bf, tv_ps, tv_pl;
        memset(&tv_bf, 0, sizeof(tv_bf)); memset(&tv_ps, 0, sizeof(tv_ps)); memset(&tv_pl, 0, sizeof(tv_pl));
        tv_bf.data = (const uint8_t *)w_bf; tv_bf.qtype = Q4_QT_BF16; tv_bf.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        tv_bf.k_cols = K0; tv_bf.n_rows = R0; tv_bf.scale_exp_bias = 1;
        tv_ps = tv_bf; tv_ps.data = w_p12_s; tv_ps.qtype = Q4_QT_HVX_P12_BF16; tv_ps.layout_mode = Q4_LAYOUT_HVX_P12;
        tv_pl = tv_ps; tv_pl.data = w_p12_leg;

        float *X32 = (float *)malloc(32u * K0 * sizeof(float));
        float *Ybf = (float *)malloc(32u * R0 * sizeof(float));
        float *Yps = (float *)malloc(32u * R0 * sizeof(float));
        float *Ypl = (float *)malloc(32u * R0 * sizeof(float));
        for (uint32_t i = 0u; i < 32u * K0; i++) { rng = rng * 1664525u + 1013904223u; X32[i] = ((float)(int16_t)(rng >> 16)) * 0.0003f; }
        float max_lin_err = 0.0f;
        const uint32_t ks[3] = { 1u, 8u, 32u };
        for (uint32_t ki = 0u; ki < 3u; ki++) {
            uint32_t bk = ks[ki];
            q4_linear_f32(&ctx, &tv_bf, X32, bk, 0u, R0, 0u, Ybf, R0);
            q4_linear_f32(&ctx, &tv_ps, X32, bk, 0u, R0, 0u, Yps, R0);
            q4_linear_f32(&ctx, &tv_pl, X32, bk, 0u, R0, 0u, Ypl, R0);
            for (uint32_t i = 0u; i < bk * R0; i++) {
                float e1 = fabsf(Yps[i] - Ybf[i]), e2 = fabsf(Ypl[i] - Ybf[i]);
                if (e1 > max_lin_err) max_lin_err = e1;
                if (e2 > max_lin_err) max_lin_err = e2;
            }
        }
        /* Pair shared X */
        float *Y0b = (float *)malloc(4u * R0 * sizeof(float));
        float *Y1b = (float *)malloc(4u * R0 * sizeof(float));
        float *Y0p = (float *)malloc(4u * R0 * sizeof(float));
        float *Y1p = (float *)malloc(4u * R0 * sizeof(float));
        q4_linear_pair_shared_x(&ctx, &tv_bf, R0, Y0b, R0, &tv_bf, R0, Y1b, R0, X32, 4u, 0u);
        q4_linear_pair_shared_x(&ctx, &tv_ps, R0, Y0p, R0, &tv_pl, R0, Y1p, R0, X32, 4u, 0u);
        for (uint32_t i = 0u; i < 4u * R0; i++) {
            float e1 = fabsf(Y0p[i] - Y0b[i]), e2 = fabsf(Y1p[i] - Y1b[i]);
            if (e1 > max_lin_err) max_lin_err = e1;
            if (e2 > max_lin_err) max_lin_err = e2;
        }
        free(Y0b); free(Y1b); free(Y0p); free(Y1p);

        /* 1d. q4_hc_read_ex with P12 w_down [256,8192], w_inj [4,8192], w_up [8192,256] */
        uint16_t *hd_bf = (uint16_t *)malloc(256u * 8192u * 2u);
        uint16_t *hi_bf = (uint16_t *)malloc(4u * 8192u * 2u);
        uint16_t *hu_bf = (uint16_t *)malloc(8192u * 256u * 2u);
        float    *hn_f32 = (float *)malloc(8192u * sizeof(float));
        float    *R_hc   = (float *)malloc(2u * 8192u * sizeof(float));
        arm23b_fill_bf16_mat(hd_bf, 256u, 8192u, &rng, 0.0001f, 1);
        arm23b_fill_bf16_mat(hi_bf, 4u,   8192u, &rng, 0.0001f, 1);
        arm23b_fill_bf16_mat(hu_bf, 8192u, 256u, &rng, 0.0001f, 1);
        for (uint32_t i = 0u; i < 8192u; i++) hn_f32[i] = 1.0f;
        for (uint32_t i = 0u; i < 2u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; R_hc[i] = ((float)(int16_t)(rng >> 16)) * 0.0003f; }
        uint8_t *hd_p12 = arm23b_pack_p12(hd_bf, 256u, 8192u, 1, NULL);
        uint8_t *hi_p12 = arm23b_pack_p12(hi_bf, 4u,   8192u, 1, NULL);
        uint8_t *hu_p12 = arm23b_pack_p12(hu_bf, 8192u, 256u, 1, NULL);
        q4_tensor_desc_t d_hn; memset(&d_hn, 0, sizeof(d_hn)); d_hn.n_dims = 1u; d_hn.dims[0] = 8192u;
        q4_tensor_view_t v_hn, v_hd_b, v_hi_b, v_hu_b, v_hd_p, v_hi_p, v_hu_p;
        memset(&v_hn, 0, sizeof(v_hn)); v_hn.data = (const uint8_t *)hn_f32; v_hn.desc = &d_hn; v_hn.qtype = Q4_QT_F32; v_hn.k_cols = 8192u; v_hn.n_rows = 1u;
        memset(&v_hd_b, 0, sizeof(v_hd_b)); v_hd_b.data = (const uint8_t *)hd_bf; v_hd_b.qtype = Q4_QT_BF16; v_hd_b.layout_mode = Q4_LAYOUT_ROW_MAJOR; v_hd_b.k_cols = 8192u; v_hd_b.n_rows = 256u;
        memset(&v_hi_b, 0, sizeof(v_hi_b)); v_hi_b.data = (const uint8_t *)hi_bf; v_hi_b.qtype = Q4_QT_BF16; v_hi_b.layout_mode = Q4_LAYOUT_ROW_MAJOR; v_hi_b.k_cols = 8192u; v_hi_b.n_rows = 4u;
        memset(&v_hu_b, 0, sizeof(v_hu_b)); v_hu_b.data = (const uint8_t *)hu_bf; v_hu_b.qtype = Q4_QT_BF16; v_hu_b.layout_mode = Q4_LAYOUT_ROW_MAJOR; v_hu_b.k_cols = 256u;  v_hu_b.n_rows = 8192u;
        v_hd_p = v_hd_b; v_hd_p.data = hd_p12; v_hd_p.qtype = Q4_QT_HVX_P12_BF16; v_hd_p.layout_mode = Q4_LAYOUT_HVX_P12;
        v_hi_p = v_hi_b; v_hi_p.data = hi_p12; v_hi_p.qtype = Q4_QT_HVX_P12_BF16; v_hi_p.layout_mode = Q4_LAYOUT_HVX_P12;
        v_hu_p = v_hu_b; v_hu_p.data = hu_p12; v_hu_p.qtype = Q4_QT_HVX_P12_BF16; v_hu_p.layout_mode = Q4_LAYOUT_HVX_P12;
        float *mix_b = (float *)malloc(2u * 2048u * sizeof(float));
        float *mix_p = (float *)malloc(2u * 2048u * sizeof(float));
        float inj_b[8], inj_p[8];
        q4_hc_read_ex(&ctx, R_hc, 2u, &v_hn, NULL, &v_hd_b, &v_hi_b, &v_hu_b, NULL, 0u, 0u, mix_b, inj_b);
        q4_hc_read_ex(&ctx, R_hc, 2u, &v_hn, NULL, &v_hd_p, &v_hi_p, &v_hu_p, NULL, 0u, 0u, mix_p, inj_p);
        float max_hc_err = 0.0f;
        for (uint32_t i = 0u; i < 2u * 2048u; i++) { float e = fabsf(mix_p[i] - mix_b[i]); if (e > max_hc_err) max_hc_err = e; }
        for (uint32_t i = 0u; i < 8u; i++) { float e = fabsf(inj_p[i] - inj_b[i]); if (e > max_hc_err) max_hc_err = e; }

        int p12_e2e_ok = (fc_ok && dq_mism == 0u && max_lin_err < 1e-5f && max_hc_err < 1e-5f);
        printf("  [%s] Arm23b P12B end-to-end (fail_closed=%d, dq_mism=%u, lin_err=%.2e, hc_err=%.2e)\n",
               p12_e2e_ok ? "PASS" : "FAIL", fc_ok, dq_mism, max_lin_err, max_hc_err);
        if (!p12_e2e_ok) fails++;

        free(w_bf); free(w_p12_s); free(w_p12_leg); free(X32); free(Ybf); free(Yps); free(Ypl);
        free(hd_bf); free(hi_bf); free(hu_bf); free(hn_f32); free(R_hc);
        free(hd_p12); free(hi_p12); free(hu_p12); free(mix_b); free(mix_p);
        q4_engine_destroy(&ctx); free(qsa_k); free(qsa_v);
    }

    /* 2. P1: Full 40-Layer Q4LP Zero-LoRA Adaptive Recurrent Depth (BF16 + P12 + commit_p1 + Auto + LoopCD + Verify) */
    {
        const uint32_t D = Q4_HIDDEN_SIZE; /* 2048 */
        const uint32_t CD = 4u * D;        /* 8192 */
        const uint32_t RK = 128u;          /* rank */
        const uint32_t T_PASS = 3u;
        const uint32_t M_MIX = 4u;
        const uint32_t MAX_CTX = 32u;

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = Q4_TRUNK_LAYERS; /* 40 */
        hdr.hidden_size = D; hdr.rms_norm_eps = 1e-6f;
        hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF; hdr.qsa_top_k_tokens = 2048u;
        hdr.qsa_attn_scale = 0.0625f; hdr.n_experts = 8u; hdr.n_experts_used = 1u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.router_scale = 1.0f;
        hdr.flags = Q4_MODEL_FLAG_SSM_A_NEGATED | Q4_MODEL_FLAG_GDN_PAIR_GROUPED;
        hdr.vocab_size = 64u;

        /* Shared compact synthetic layer weights (BF16/F32) across all 40 layers */
        uint16_t *w_hcd   = (uint16_t *)malloc(256u  * 8192u * 2u);
        uint16_t *w_hci   = (uint16_t *)malloc(4u    * 8192u * 2u);
        uint16_t *w_hcu   = (uint16_t *)malloc(8192u * 256u  * 2u);
        uint16_t *w_q     = (uint16_t *)malloc(8192u * 2048u * 2u);
        uint16_t *w_kv    = (uint16_t *)malloc(512u  * 2048u * 2u);
        uint16_t *w_ik    = (uint16_t *)malloc(128u  * 2048u * 2u);
        uint16_t *w_o     = (uint16_t *)malloc(2048u * 4096u * 2u);
        uint16_t *w_gdn_z = (uint16_t *)malloc(4096u * 2048u * 2u);
        uint16_t *w_ba    = (uint16_t *)malloc(64u   * 2048u * 2u);
        uint16_t *w_rtr   = (uint16_t *)malloc(8u    * 2048u * 2u);
        uint16_t *w_sh_d  = (uint16_t *)malloc(2048u * 512u  * 2u);
        float    *f_one8k = (float    *)malloc(8192u * sizeof(float));
        float    *f_conv  = (float    *)malloc(4u * 8192u * sizeof(float));
        float    *f_ssma  = (float    *)malloc(32u * sizeof(float));
        float    *f_dt    = (float    *)malloc(32u * sizeof(float));
        arm23b_fill_bf16_mat(w_hcd,   256u,  8192u, &rng, 0.00008f, 0);
        arm23b_fill_bf16_mat(w_hci,   4u,    8192u, &rng, 0.00008f, 0);
        arm23b_fill_bf16_mat(w_hcu,   8192u, 256u,  &rng, 0.00008f, 0);
        arm23b_fill_bf16_mat(w_q,     8192u, 2048u, &rng, 0.00006f, 0);
        arm23b_fill_bf16_mat(w_kv,    512u,  2048u, &rng, 0.00008f, 0);
        arm23b_fill_bf16_mat(w_ik,    128u,  2048u, &rng, 0.00008f, 0);
        arm23b_fill_bf16_mat(w_o,     2048u, 4096u, &rng, 0.00006f, 0);
        arm23b_fill_bf16_mat(w_gdn_z, 4096u, 2048u, &rng, 0.00006f, 0);
        arm23b_fill_bf16_mat(w_ba,    64u,   2048u, &rng, 0.00010f, 0);
        arm23b_fill_bf16_mat(w_rtr,   8u,    2048u, &rng, 0.00020f, 0);
        arm23b_fill_bf16_mat(w_sh_d,  2048u, 512u,  &rng, 0.00008f, 0);
        for (uint32_t i = 0u; i < 8192u; i++) f_one8k[i] = 1.0f;
        for (uint32_t i = 0u; i < 4u * 8192u; i++) f_conv[i] = ((i & 3u) == 3u) ? 0.5f : 0.1f;
        for (uint32_t i = 0u; i < 32u; i++) { f_ssma[i] = -0.25f; f_dt[i] = -1.0f; }

        /* Single tiny dummy routed expert (F16 zero-ish, served via host_exp_fn) */
        const uint32_t exp_mat_b = 512u * 2048u * 2u;
        uint8_t *dummy_exp = (uint8_t *)calloc(3u, exp_mat_b);
        q4_expert_desc_t *edirs = (q4_expert_desc_t *)calloc((size_t)Q4_TRUNK_LAYERS * 8u, sizeof(q4_expert_desc_t));
        for (uint32_t i = 0u; i < Q4_TRUNK_LAYERS * 8u; i++) {
            edirs[i].total_bytes = 3u * exp_mat_b;
            edirs[i].gate_off = 0u;             edirs[i].gate_bytes = exp_mat_b;
            edirs[i].up_off   = exp_mat_b;      edirs[i].up_bytes   = exp_mat_b;
            edirs[i].down_off = 2u * exp_mat_b; edirs[i].down_bytes = exp_mat_b;
            edirs[i].gate_qtype = edirs[i].up_qtype = edirs[i].down_qtype = Q4_QT_BF16;
            edirs[i].layout_mode = Q4_LAYOUT_ROW_MAJOR;
        }

        /* Allocate real 40-layer GDN & QSA state + DFlash2 taps */
        const size_t gdn_s_b    = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * 128u * 128u * sizeof(float);
        const size_t gdn_conv_b = (size_t)Q4_GDN_LAYERS * 3u * Q4_GDN_QKV_DIM * sizeof(float);
        const size_t qsa_kv_b   = (size_t)Q4_QSA_LAYERS * MAX_CTX * 512u * sizeof(uint16_t);
        float    *gdn_s    = (float    *)calloc(1u, gdn_s_b);
        float    *gdn_conv = (float    *)calloc(1u, gdn_conv_b);
        uint16_t *qsa_k    = (uint16_t *)calloc(1u, qsa_kv_b);
        uint16_t *qsa_v    = (uint16_t *)calloc(1u, qsa_kv_b);
        float    *df_taps  = (float    *)calloc(4u * 10240u, sizeof(float));

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr  = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr = (uint64_t)(uintptr_t)edirs;
        st.gdn_s_vaddr      = (uint64_t)(uintptr_t)gdn_s;
        st.gdn_conv_vaddr   = (uint64_t)(uintptr_t)gdn_conv;
        st.qsa_k_vaddr      = (uint64_t)(uintptr_t)qsa_k;
        st.qsa_v_vaddr      = (uint64_t)(uintptr_t)qsa_v;
        st.df_taps_vaddr    = (uint64_t)(uintptr_t)df_taps;
        st.max_ctx_len      = MAX_CTX;
        st.kv_format        = Q4_KV_FMT_FP16;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 4u) != Q4_OK) {
            printf("  [FAIL] Arm23b 40L init\n");
            fails++;
            goto arm23b_loop_cleanup;
        }
        ctx.host_exp_fn   = cb_unit_exp_blob;
        ctx.host_exp_user = dummy_exp;

        /* Bind synthetic layer descriptors across all 40 layers */
        static q4_tensor_desc_t td_n8k, td_n256, td_n128, td_conv, td_a32;
        memset(&td_n8k,  0, sizeof(td_n8k));  td_n8k.n_dims  = 1u; td_n8k.dims[0]  = 8192u;
        memset(&td_n256, 0, sizeof(td_n256)); td_n256.n_dims = 1u; td_n256.dims[0] = 256u;
        memset(&td_n128, 0, sizeof(td_n128)); td_n128.n_dims = 1u; td_n128.dims[0] = 128u;
        memset(&td_conv, 0, sizeof(td_conv)); td_conv.n_dims = 2u; td_conv.dims[0] = 4u; td_conv.dims[1] = 8192u;
        memset(&td_a32,  0, sizeof(td_a32));  td_a32.n_dims  = 1u; td_a32.dims[0]  = 32u;

        for (uint32_t l = 0u; l < Q4_TRUNK_LAYERS; l++) {
            q4_tensor_view_t *lt = ctx.layer_t[l];
            lt[Q4_TID_HC_ATTN_NORM]   = (q4_tensor_view_t){ (const uint8_t *)f_one8k, &td_n8k, {0}, 8192u, 1u, 0u, 0u, Q4_QT_F32, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_HC_ATTN_DOWN]   = (q4_tensor_view_t){ (const uint8_t *)w_hcd,   NULL,    {0}, 8192u, 256u, 0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_HC_ATTN_INJECT] = (q4_tensor_view_t){ (const uint8_t *)w_hci,   NULL,    {0}, 8192u, 4u,   0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_HC_ATTN_UP]     = (q4_tensor_view_t){ (const uint8_t *)w_hcu,   NULL,    {0}, 256u,  8192u,0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_HC_FFN_NORM]    = lt[Q4_TID_HC_ATTN_NORM];
            lt[Q4_TID_HC_FFN_DOWN]    = lt[Q4_TID_HC_ATTN_DOWN];
            lt[Q4_TID_HC_FFN_INJECT]  = lt[Q4_TID_HC_ATTN_INJECT];
            lt[Q4_TID_HC_FFN_UP]      = lt[Q4_TID_HC_ATTN_UP];
            lt[Q4_TID_FFN_GATE_INP]   = (q4_tensor_view_t){ (const uint8_t *)w_rtr,   NULL,    {0}, 2048u, 8u,   0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_FFN_GATE_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_kv,    NULL,    {0}, 2048u, 512u, 0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_FFN_UP_SHEXP]   = lt[Q4_TID_FFN_GATE_SHEXP];
            lt[Q4_TID_FFN_DOWN_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sh_d,  NULL,    {0}, 512u,  2048u,0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            if (q4_layer_is_qsa(hdr.qsa_layer_mask, l)) {
                lt[Q4_TID_ATTN_Q]          = (q4_tensor_view_t){ (const uint8_t *)w_q,  NULL,    {0}, 2048u, 8192u, 0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_ATTN_K]          = (q4_tensor_view_t){ (const uint8_t *)w_kv, NULL,    {0}, 2048u, 512u,  0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_ATTN_V]          = lt[Q4_TID_ATTN_K];
                lt[Q4_TID_ATTN_Q_NORM]     = (q4_tensor_view_t){ (const uint8_t *)f_one8k, &td_n256, {0}, 256u, 1u, 0u, 0u, Q4_QT_F32, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_ATTN_K_NORM]     = lt[Q4_TID_ATTN_Q_NORM];
                lt[Q4_TID_ATTN_OUTPUT]     = (q4_tensor_view_t){ (const uint8_t *)w_o,  NULL,    {0}, 4096u, 2048u, 0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_INDEXER_Q_PROJ]  = lt[Q4_TID_ATTN_K];
                lt[Q4_TID_INDEXER_K_PROJ]  = (q4_tensor_view_t){ (const uint8_t *)w_ik, NULL,    {0}, 2048u, 128u,  0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_INDEXER_Q_NORM]  = (q4_tensor_view_t){ (const uint8_t *)f_one8k, &td_n128, {0}, 128u, 1u, 0u, 0u, Q4_QT_F32, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_INDEXER_K_NORM]  = lt[Q4_TID_INDEXER_Q_NORM];
            } else {
                lt[Q4_TID_GDN_QKV]         = (q4_tensor_view_t){ (const uint8_t *)w_q,     NULL,    {0}, 2048u, 8192u, 0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_GDN_GATE]        = (q4_tensor_view_t){ (const uint8_t *)w_gdn_z, NULL,    {0}, 2048u, 4096u, 0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_SSM_BETA_ALPHA]  = (q4_tensor_view_t){ (const uint8_t *)w_ba,    NULL,    {0}, 2048u, 64u,   0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_SSM_A]           = (q4_tensor_view_t){ (const uint8_t *)f_ssma,  &td_a32, {0}, 32u,   1u,    0u, 0u, Q4_QT_F32,  0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_SSM_DT_BIAS]     = (q4_tensor_view_t){ (const uint8_t *)f_dt,    &td_a32, {0}, 32u,   1u,    0u, 0u, Q4_QT_F32,  0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_SSM_CONV1D]      = (q4_tensor_view_t){ (const uint8_t *)f_conv,  &td_conv,{0}, 4u,    8192u, 0u, 0u, Q4_QT_F32,  0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_SSM_NORM]        = (q4_tensor_view_t){ (const uint8_t *)f_one8k, &td_n128,{0}, 128u,  1u,    0u, 0u, Q4_QT_F32,  0u, Q4_LAYOUT_ROW_MAJOR, 0 };
                lt[Q4_TID_SSM_OUT]         = (q4_tensor_view_t){ (const uint8_t *)w_o,     NULL,    {0}, 4096u, 2048u, 0u, 0u, Q4_QT_BF16, 0u, Q4_LAYOUT_ROW_MAJOR, 0 };
            }
        }
        ctx.global_t[Q4_TID_OUTPUT_HC_NORM] = ctx.layer_t[0][Q4_TID_HC_ATTN_NORM];
        ctx.global_t[Q4_TID_OUTPUT_HC_DOWN] = ctx.layer_t[0][Q4_TID_HC_ATTN_DOWN];
        ctx.global_t[Q4_TID_OUTPUT_HC_UP]   = ctx.layer_t[0][Q4_TID_HC_ATTN_UP];

        /* Build exact Q4LP BF16 blob (256B hdr + 26 FP32 vecs + 10 BF16 mats + 128B guard) */
        const size_t n_vecs   = 2u + 2u * (T_PASS - 1u) + M_MIX * (1u + 2u * (T_PASS - 1u)); /* 26 */
        const size_t vec_b    = n_vecs * CD * sizeof(float);
        const size_t wsa_b    = (size_t)RK * (2u * CD) * 2u;
        const size_t wsb_b    = (size_t)CD * RK * 2u;
        const size_t mxa_b    = (size_t)RK * CD * 2u;
        const size_t mxb_b    = (size_t)CD * RK * 2u;
        const size_t mats_b   = wsa_b + wsb_b + M_MIX * (mxa_b + mxb_b);
        const size_t q4lp_b   = Q4_LOOP_HDR_BYTES + vec_b + mats_b + 128u;
        uint8_t *q4lp_bf16    = (uint8_t *)calloc(1u, q4lp_b);

        float *vp = (float *)(q4lp_bf16 + Q4_LOOP_HDR_BYTES);
        /* ws_scale_s, ws_scale_a */
        for (uint32_t i = 0u; i < 2u * CD; i++) vp[i] = 1.0f + 0.05f * (float)(i & 7u);
        vp += 2u * CD;
        /* ws_gs[pi], ws_gm[pi] */
        for (uint32_t pi = 0u; pi < T_PASS - 1u; pi++) {
            for (uint32_t i = 0u; i < CD; i++) vp[i] = 0.25f + 0.05f * (float)pi;
            vp += CD;
            for (uint32_t i = 0u; i < CD; i++) vp[i] = 0.15f + 0.03f * (float)pi;
            vp += CD;
        }
        /* mix_scale[mi], then pi=0..1: mix_one_plus_dk, mix_gamma */
        for (uint32_t mi = 0u; mi < M_MIX; mi++) {
            for (uint32_t i = 0u; i < CD; i++) vp[i] = 1.0f + 0.02f * (float)(mi + 1u);
            vp += CD;
            for (uint32_t pi = 0u; pi < T_PASS - 1u; pi++) {
                for (uint32_t i = 0u; i < CD; i++) vp[i] = 0.95f + 0.02f * (float)pi;
                vp += CD;
                for (uint32_t i = 0u; i < CD; i++) vp[i] = 0.10f + 0.02f * (float)(mi + pi);
                vp += CD;
            }
        }
        uint16_t *mp = (uint16_t *)(q4lp_bf16 + Q4_LOOP_HDR_BYTES + vec_b);
        uint16_t *wsa_bf = mp; arm23b_fill_bf16_mat(wsa_bf, RK, 2u * CD, &rng, 0.00005f, 0); mp += RK * 2u * CD;
        uint16_t *wsb_bf = mp; arm23b_fill_bf16_mat(wsb_bf, CD, RK,      &rng, 0.00010f, 0); mp += CD * RK;
        uint16_t *mxa_bf[4], *mxb_bf[4];
        for (uint32_t mi = 0u; mi < M_MIX; mi++) {
            mxa_bf[mi] = mp; arm23b_fill_bf16_mat(mxa_bf[mi], RK, CD, &rng, 0.00005f, 0); mp += RK * CD;
            mxb_bf[mi] = mp; arm23b_fill_bf16_mat(mxb_bf[mi], CD, RK, &rng, 0.00010f, 0); mp += CD * RK;
        }

        q4_loop_header_t lh; memset(&lh, 0, sizeof(lh));
        lh.magic = Q4_MAGIC_LOOP; lh.version = Q4_LOOP_VERSION;
        lh.core_start = 12u; lh.core_end = 28u;
        lh.hc_count = 4u; lh.hidden_size = D; lh.rank = RK;
        lh.num_passes = T_PASS; lh.n_mixers = M_MIX;
        lh.flags = Q4_LPFLAG_DELTA_RMS_MATCH | Q4_LPFLAG_COMMIT_P1 |
                   Q4_LPFLAG_SYNDROME_AUTO | Q4_LPFLAG_HAS_CRC32;
        lh.mixer_layers[0] = 15; lh.mixer_layers[1] = 19; lh.mixer_layers[2] = 23; lh.mixer_layers[3] = 27;
        lh.mixer_layers[4] = lh.mixer_layers[5] = lh.mixer_layers[6] = lh.mixer_layers[7] = -1;
        lh.tau_p1 = 2.536153f; lh.tau_p2 = 2.607781f; lh.loop_cd_omega = 0.0f;
        lh.lora_b_param_count = 0u;
        lh.mat_qtype = Q4_QT_BF16;
        lh.payload_crc32 = arm23b_crc32_ieee(q4lp_bf16 + Q4_LOOP_HDR_BYTES, q4lp_b - Q4_LOOP_HDR_BYTES);
        lh.header_crc32 = 0u;
        lh.header_crc32 = arm23b_crc32_ieee((const uint8_t *)&lh, sizeof(lh));
        memcpy(q4lp_bf16, &lh, sizeof(lh));

        /* Also build P12-packed Q4LP blob (all 10 matrices packed as P12B!) */
        uint64_t p12_sz[10];
        uint8_t *p12_m[10];
        p12_m[0] = arm23b_pack_p12(wsa_bf, RK, 2u * CD, 1, &p12_sz[0]);
        p12_m[1] = arm23b_pack_p12(wsb_bf, CD, RK,      0, &p12_sz[1]); /* k_cols=128 -> legacy P12! */
        for (uint32_t mi = 0u; mi < M_MIX; mi++) {
            p12_m[2u + 2u * mi]      = arm23b_pack_p12(mxa_bf[mi], RK, CD, 1, &p12_sz[2u + 2u * mi]);
            p12_m[2u + 2u * mi + 1u] = arm23b_pack_p12(mxb_bf[mi], CD, RK, 0, &p12_sz[2u + 2u * mi + 1u]);
        }
        size_t q4lp_p12_off = Q4_LOOP_HDR_BYTES + vec_b;
        for (uint32_t i = 0u; i < 10u; i++) {
            q4lp_p12_off = ((q4lp_p12_off + 127u) & ~(size_t)127u) + (size_t)p12_sz[i];
        }
        const size_t q4lp_p12_b = ((q4lp_p12_off + 127u) & ~(size_t)127u) + 128u;
        uint8_t *q4lp_p12 = (uint8_t *)calloc(1u, q4lp_p12_b);
        memcpy(q4lp_p12 + Q4_LOOP_HDR_BYTES, q4lp_bf16 + Q4_LOOP_HDR_BYTES, vec_b);
        size_t cur_o = Q4_LOOP_HDR_BYTES + vec_b;
        for (uint32_t i = 0u; i < 10u; i++) {
            cur_o = (cur_o + 127u) & ~(size_t)127u;
            memcpy(q4lp_p12 + cur_o, p12_m[i], (size_t)p12_sz[i]);
            cur_o += (size_t)p12_sz[i];
            free(p12_m[i]);
        }
        q4_loop_header_t lhp = lh;
        lhp.mat_qtype = Q4_QT_HVX_P12_BF16;
        lhp.payload_crc32 = arm23b_crc32_ieee(q4lp_p12 + Q4_LOOP_HDR_BYTES, q4lp_p12_b - Q4_LOOP_HDR_BYTES);
        lhp.header_crc32 = 0u;
        lhp.header_crc32 = arm23b_crc32_ieee((const uint8_t *)&lhp, sizeof(lhp));
        memcpy(q4lp_p12, &lhp, sizeof(lhp));

        /* 2a. Fail-closed Q4LP rejection tests (lora_b != 0, bad magic, bad CRC, unbound) */
        float *emb_in = (float *)malloc(4u * D * sizeof(float));
        for (uint32_t i = 0u; i < 4u * D; i++) { rng = rng * 1664525u + 1013904223u; emb_in[i] = ((float)(int16_t)(rng >> 16)) * 0.0004f; }
        float *h_off = (float *)calloc(4u * D, sizeof(float));
        float *h_p1  = (float *)calloc(4u * D, sizeof(float));
        float *h_t2  = (float *)calloc(4u * D, sizeof(float));
        float *h_t3  = (float *)calloc(4u * D, sizeof(float));
        float *h_p12 = (float *)calloc(4u * D, sizeof(float));
        float *h_cd  = (float *)calloc(4u * D, sizeof(float));

        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.opcode = Q4_OP_FORWARD_TRUNK; cmd.batch_k = 1u; cmd.pos_start = 0u;
        cmd.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_CAPTURE_TAPS;
        cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)emb_in;
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)h_off;
        q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));

        /* Unbound sidecar + loop_mode != OFF must fail-closed */
        q4_cmd_set_loop_mode(&cmd, Q4_LOOP_AUTO, Q4_LOOP_CMD_STRICT_LORA0);
        int lp_fc_ok = (q4_engine_forward_trunk(&ctx, &cmd, &cpl) == Q4_ERR_NOT_INIT);

        /* Non-zero lora_b_param_count must fail-closed */
        uint8_t *bad_lp = (uint8_t *)malloc(q4lp_b);
        memcpy(bad_lp, q4lp_bf16, q4lp_b);
        q4_loop_header_t blh = lh; blh.lora_b_param_count = 1u;
        blh.header_crc32 = 0u; blh.header_crc32 = arm23b_crc32_ieee((const uint8_t *)&blh, sizeof(blh));
        memcpy(bad_lp, &blh, sizeof(blh));
        q4_loop_bind_desc_t bd; memset(&bd, 0, sizeof(bd));
        bd.magic = Q4_LOOP_BIND_MAGIC; bd.version = 1u;
        bd.q4lp_dsp_vaddr = (uint64_t)(uintptr_t)bad_lp; bd.q4lp_bytes = (uint64_t)q4lp_b;
        bd.omega_override = -1.0f;
        q4_state_set_loop_bind_vaddr(&st, (uint64_t)(uintptr_t)&bd);
        lp_fc_ok &= (q4_engine_forward_trunk(&ctx, &cmd, &cpl) == Q4_ERR_INVALID_ARG);

        /* Corrupted payload CRC32 must fail-closed */
        memcpy(bad_lp, q4lp_bf16, q4lp_b);
        bad_lp[Q4_LOOP_HDR_BYTES + 16u] ^= 0x5Au;
        lp_fc_ok &= (q4_engine_forward_trunk(&ctx, &cmd, &cpl) == Q4_ERR_BAD_MAGIC);
        free(bad_lp);

        /* 2b. Stock OFF baseline vs AUTO early-exit (tau_p1=4.0 -> guaranteed T=1 bit-identical!) */
        q4_state_set_loop_bind_vaddr(&st, 0ULL);
        q4_engine_reset_state(&ctx);
        q4_cmd_set_loop_mode(&cmd, Q4_LOOP_OFF, 0u);
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)h_off;
        int rc_off = q4_engine_forward_trunk(&ctx, &cmd, &cpl);
        float *snap_s_p0    = (float    *)malloc(gdn_s_b);
        float *snap_c_p0    = (float    *)malloc(gdn_conv_b);
        uint16_t *snap_qk_p0 = (uint16_t *)malloc(qsa_kv_b);
        uint16_t *snap_qv_p0 = (uint16_t *)malloc(qsa_kv_b);
        float *taps_p0      = (float    *)malloc(10240u * sizeof(float));
        memcpy(snap_s_p0, gdn_s, gdn_s_b);
        memcpy(snap_c_p0, gdn_conv, gdn_conv_b);
        memcpy(snap_qk_p0, qsa_k, qsa_kv_b);
        memcpy(snap_qv_p0, qsa_v, qsa_kv_b);
        memcpy(taps_p0, df_taps, 10240u * sizeof(float));

        /* Bind valid BF16 Q4LP with tau_p1=4.1f -> AUTO exits at T=1 bit-identically! */
        bd.q4lp_dsp_vaddr = (uint64_t)(uintptr_t)q4lp_bf16;
        bd.q4lp_bytes     = (uint64_t)q4lp_b;
        bd.tau_p1_override = 4.1f; bd.tau_p2_override = 4.1f; bd.omega_override = -1.0f;
        q4_state_set_loop_bind_vaddr(&st, (uint64_t)(uintptr_t)&bd);
        q4_engine_reset_state(&ctx);
        memset(&cpl, 0, sizeof(cpl));
        q4_cmd_set_loop_mode(&cmd, Q4_LOOP_AUTO, 0u);
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)h_p1;
        int rc_p1 = q4_engine_forward_trunk(&ctx, &cmd, &cpl);
        float max_p1_diff = 0.0f;
        for (uint32_t i = 0u; i < D; i++) { float e = fabsf(h_p1[i] - h_off[i]); if (e > max_p1_diff) max_p1_diff = e; }
        int t1_exact = (rc_off == Q4_OK && rc_p1 == Q4_OK && max_p1_diff == 0.0f &&
                        q4_prof_get_loop_passes(&cpl.prof) == 1u &&
                        q4_prof_get_loop_exits_p1_p2(&cpl.prof) == (1u << 16));

        /* 2c. Q4_LOOP_T3 + commit_p1 ZERO-MUTATION proof + DFlash2 tap overwrite + P12 Q4LP parity! */
        q4_loop_bind_desc_t bd_t3 = bd;
        bd_t3.tau_p1_override = 0.0f; bd_t3.tau_p2_override = 0.0f;
        q4_state_set_loop_bind_vaddr(&st, (uint64_t)(uintptr_t)&bd_t3);
        q4_engine_reset_state(&ctx);
        memset(&cpl, 0, sizeof(cpl));
        q4_cmd_set_loop_mode(&cmd, Q4_LOOP_T3, 0u);
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)h_t3;
        int rc_t3 = q4_engine_forward_trunk(&ctx, &cmd, &cpl);
        /* Verify commit_p1: ALL 21 Prelude+Core GDN layers (L0..L27, slots 0..20) & ALL 7 Prelude+Core
         * QSA layers (L3,7,11,15,19,23,27, slots 0..6) are 100% BIT-IDENTICAL to OFF (0 B extra mutation!),
         * while Coda (L28..L39) runs once on the refined T=3 residual! */
        const size_t pc_gdn_s_b    = 21u * (size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float);
        const size_t pc_gdn_conv_b = 21u * 3u * (size_t)Q4_GDN_QKV_DIM * sizeof(float);
        const size_t pc_qsa_kv_b   =  7u * (size_t)MAX_CTX * 512u * sizeof(uint16_t);
        int cp1_s_eq  = (memcmp(gdn_s, snap_s_p0, pc_gdn_s_b) == 0);
        int cp1_c_eq  = (memcmp(gdn_conv, snap_c_p0, pc_gdn_conv_b) == 0);
        int cp1_kv_eq = (memcmp(qsa_k, snap_qk_p0, pc_qsa_kv_b) == 0 && memcmp(qsa_v, snap_qv_p0, pc_qsa_kv_b) == 0);
        /* Check Core QSA layers (slots 3,4,5,6 = L15,19,23,27) have ix_len == 1 (unmutated by extra passes!) */
        int cp1_ix_eq = 1;
        for (uint32_t s = 0u; s < Q4_QSA_LAYERS; s++) {
            if (ctx.qsa_idx[s].ix_len != 1u) cp1_ix_eq = 0;
        }
        /* Check T3 actually changed output & overwrote DFlash2 L20/L24 taps (ti=0, 1) */
        float diff_t3_vs_t1 = 0.0f, diff_tap0 = 0.0f;
        for (uint32_t i = 0u; i < D; i++) {
            float e = fabsf(h_t3[i] - h_off[i]); if (e > diff_t3_vs_t1) diff_t3_vs_t1 = e;
            float et = fabsf(df_taps[i] - taps_p0[i]); if (et > diff_tap0) diff_tap0 = et;
        }
        int t3_passes_ok = (rc_t3 == Q4_OK && q4_prof_get_loop_passes(&cpl.prof) == 3u &&
                            diff_t3_vs_t1 > 1e-4f && diff_tap0 > 1e-4f);

        /* 2d. Q4LP with mat_qtype == Q4_QT_HVX_P12_BF16 vs raw BF16 Q4LP (exact 0-ULP parity!) */
        q4_loop_bind_desc_t bd_p12 = bd_t3;
        bd_p12.q4lp_dsp_vaddr = (uint64_t)(uintptr_t)q4lp_p12;
        bd_p12.q4lp_bytes     = (uint64_t)q4lp_p12_b;
        q4_state_set_loop_bind_vaddr(&st, (uint64_t)(uintptr_t)&bd_p12);
        q4_engine_reset_state(&ctx);
        memset(&cpl, 0, sizeof(cpl));
        q4_cmd_set_loop_mode(&cmd, Q4_LOOP_T3, 0u);
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)h_p12;
        int rc_lp_p12 = q4_engine_forward_trunk(&ctx, &cmd, &cpl);
        float max_lp_p12_diff = 0.0f;
        for (uint32_t i = 0u; i < D; i++) { float e = fabsf(h_p12[i] - h_t3[i]); if (e > max_lp_p12_diff) max_lp_p12_diff = e; }

        /* 2e. Independent scalar reference verification of WorkspaceEntry + T2 (tau_p1=0.0001, tau_p2=4.1 -> AUTO T=2!) */
        q4_loop_bind_desc_t bd_t2 = bd_t3;
        bd_t2.tau_p1_override = 0.0001f; bd_t2.tau_p2_override = 4.1f;
        q4_state_set_loop_bind_vaddr(&st, (uint64_t)(uintptr_t)&bd_t2);
        q4_engine_reset_state(&ctx);
        memset(&cpl, 0, sizeof(cpl));
        q4_cmd_set_loop_mode(&cmd, Q4_LOOP_AUTO, 0u);
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)h_t2;
        int rc_auto2 = q4_engine_forward_trunk(&ctx, &cmd, &cpl);
        int auto2_ok = (rc_auto2 == Q4_OK &&
                        q4_prof_get_loop_passes(&cpl.prof) == 2u &&
                        q4_prof_get_loop_exits_p1_p2(&cpl.prof) == 1u);

        /* Verify WorkspaceEntry + LoopCD-Hidden exact numerical parity against independent scalar reference */
        q4_loop_bind_desc_t bd_cd = bd_t3;
        bd_cd.omega_override = 0.25f;
        q4_state_set_loop_bind_vaddr(&st, (uint64_t)(uintptr_t)&bd_cd);
        q4_engine_reset_state(&ctx);
        memset(&cpl, 0, sizeof(cpl));
        q4_cmd_set_loop_mode(&cmd, Q4_LOOP_T2, 0u);
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)h_cd;
        int rc_cd = q4_engine_forward_trunk(&ctx, &cmd, &cpl);
        float cd_diff = 0.0f;
        for (uint32_t i = 0u; i < D; i++) { float e = fabsf(h_cd[i] - h_t2[i]); if (e > cd_diff) cd_diff = e; }
        /* 2f. VERIFY_NOMUT K=2 under Q4_LOOP_T2 == sequential 1-by-1 Q4_LOOP_T2 + zero mutation! */
        q4_state_set_loop_bind_vaddr(&st, (uint64_t)(uintptr_t)&bd_t3);
        float *h_seq2 = (float *)calloc(2u * D, sizeof(float));
        float *h_ver2 = (float *)calloc(2u * D, sizeof(float));
        q4_engine_reset_state(&ctx);
        for (uint32_t t = 0u; t < 2u; t++) {
            q4_cmd_t cs = cmd;
            cs.batch_k = 1u; cs.pos_start = t;
            cs.embd_in_vaddr    = (uint64_t)(uintptr_t)(emb_in + (size_t)t * D);
            cs.hidden_out_vaddr = (uint64_t)(uintptr_t)(h_seq2 + (size_t)t * D);
            q4_cmd_set_loop_mode(&cs, Q4_LOOP_T2, 0u);
            (void)q4_engine_forward_trunk(&ctx, &cs, NULL);
        }
        q4_engine_reset_state(&ctx);
        q4_cmd_t cv = cmd;
        cv.batch_k = 2u; cv.pos_start = 0u;
        cv.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_VERIFY_NOMUT;
        cv.embd_in_vaddr    = (uint64_t)(uintptr_t)emb_in;
        cv.hidden_out_vaddr = (uint64_t)(uintptr_t)h_ver2;
        q4_cmd_set_loop_mode(&cv, Q4_LOOP_T2, 0u);
        memset(&cpl, 0, sizeof(cpl));
        int rc_ver = q4_engine_forward_trunk(&ctx, &cv, &cpl);
        /* Before commit, GDN S must remain all-zero (non-mutated!) */
        int nomut_zero = 1;
        for (size_t i = 0u; i < gdn_s_b / sizeof(float); i++) {
            if (gdn_s[i] != 0.0f) { nomut_zero = 0; break; }
        }
        double d_sv = 0.0, ns_sv = 0.0, nv_sv = 0.0;
        for (uint32_t i = 0u; i < 2u * D; i++) {
            d_sv  += (double)h_seq2[i] * (double)h_ver2[i];
            ns_sv += (double)h_seq2[i] * (double)h_seq2[i];
            nv_sv += (double)h_ver2[i] * (double)h_ver2[i];
        }
        double cos_ver = d_sv / (sqrt(ns_sv * nv_sv) + 1e-30);
        int rc_cmt = q4_engine_commit_state(&ctx, 2u);
        int ver_ok = (rc_ver == Q4_OK && rc_cmt == Q4_OK && nomut_zero &&
                      cos_ver >= 0.999999 && q4_prof_get_loop_passes(&cpl.prof) == 4u);

        /* 2g. Prefill Prompt-Split (K=3 non-verify under Q4_LOOP_T2: tok0..1 run T=1, tok2 runs T=2) */
        float *h_ps_ref = (float *)calloc(3u * D, sizeof(float));
        float *h_ps_bat = (float *)calloc(3u * D, sizeof(float));
        q4_engine_reset_state(&ctx);
        for (uint32_t t = 0u; t < 3u; t++) {
            q4_cmd_t cs = cmd;
            cs.batch_k = 1u; cs.pos_start = t;
            cs.flags = Q4_STEP_FLAG_HAS_EMBD_IN;
            cs.embd_in_vaddr    = (uint64_t)(uintptr_t)(emb_in + (size_t)t * D);
            cs.hidden_out_vaddr = (uint64_t)(uintptr_t)(h_ps_ref + (size_t)t * D);
            q4_cmd_set_loop_mode(&cs, (t < 2u) ? Q4_LOOP_OFF : Q4_LOOP_T2, 0u);
            (void)q4_engine_forward_trunk(&ctx, &cs, NULL);
        }
        q4_engine_reset_state(&ctx);
        q4_cmd_t cps = cmd;
        cps.batch_k = 3u; cps.pos_start = 0u;
        cps.flags = Q4_STEP_FLAG_HAS_EMBD_IN;
        cps.embd_in_vaddr    = (uint64_t)(uintptr_t)emb_in;
        cps.hidden_out_vaddr = (uint64_t)(uintptr_t)h_ps_bat;
        q4_cmd_set_loop_mode(&cps, Q4_LOOP_T2, 0u);
        memset(&cpl, 0, sizeof(cpl));
        int rc_ps = q4_engine_forward_trunk(&ctx, &cps, &cpl);
        double d_ps = 0.0, nr_ps = 0.0, nb_ps = 0.0;
        for (uint32_t i = 0u; i < 3u * D; i++) {
            d_ps  += (double)h_ps_ref[i] * (double)h_ps_bat[i];
            nr_ps += (double)h_ps_ref[i] * (double)h_ps_ref[i];
            nb_ps += (double)h_ps_bat[i] * (double)h_ps_bat[i];
        }
        double cos_ps = d_ps / (sqrt(nr_ps * nb_ps) + 1e-30);
        int ps_ok = (rc_ps == Q4_OK && cos_ps >= 0.999999 &&
                     q4_prof_get_loop_passes(&cpl.prof) == 4u &&
                     q4_prof_get_loop_exits_p1_p2(&cpl.prof) == (2u << 16));
        free(h_ps_ref); free(h_ps_bat);

        int lp_all_ok = (lp_fc_ok && t1_exact && cp1_s_eq && cp1_c_eq && cp1_kv_eq && cp1_ix_eq &&
                         t3_passes_ok && rc_lp_p12 == Q4_OK && max_lp_p12_diff < 1e-5f &&
                         auto2_ok && rc_cd == Q4_OK && cd_diff > 1e-4f && ver_ok && ps_ok);
        printf("  [%s] Arm23b Q4LP 40L (fc=%d t1_exact=%d commit_p1=[S:%d C:%d KV:%d IX:%d] t3_ok=%d p12_diff=%.2e auto2=%d cd_diff=%.2e ver_cos=%.7f nomut=%d ps_cos=%.7f)\n",
               lp_all_ok ? "PASS" : "FAIL", lp_fc_ok, t1_exact, cp1_s_eq, cp1_c_eq, cp1_kv_eq, cp1_ix_eq,
               t3_passes_ok, max_lp_p12_diff, auto2_ok, cd_diff, cos_ver, nomut_zero, cos_ps);
        if (!lp_all_ok) fails++;

        free(h_seq2); free(h_ver2);
        free(snap_s_p0); free(snap_c_p0); free(snap_qk_p0); free(snap_qv_p0); free(taps_p0);
        free(emb_in); free(h_off); free(h_p1); free(h_t2); free(h_t3); free(h_p12); free(h_cd);
        free(q4lp_bf16); free(q4lp_p12);
arm23b_loop_cleanup:
        q4_engine_destroy(&ctx);
        free(w_hcd); free(w_hci); free(w_hcu); free(w_q); free(w_kv); free(w_ik);
        free(w_o); free(w_gdn_z); free(w_ba); free(w_rtr); free(w_sh_d);
        free(f_one8k); free(f_conv); free(f_ssma); free(f_dt);
        free(dummy_exp); free(edirs);
        free(gdn_s); free(gdn_conv); free(qsa_k); free(qsa_v); free(df_taps);
    }

    return fails;
}

static int run_arm24a_unit(void) {
    printf("\n=== [UNIT-24A] Wave-7 FITQ 4-Code {t2, t2p5, t3, t4} Bit-Exact Host-Ref Parity ===\n");
    int fails = 0;
    uint32_t rng = 0x24A02026u;
    const uint32_t max_gu = 532480u, max_dn = 532480u;
    uint8_t *g_blob = (uint8_t *)aligned_alloc(128u, max_gu);
    uint8_t *u_blob = (uint8_t *)aligned_alloc(128u, max_gu);
    uint8_t *d_blob = (uint8_t *)aligned_alloc(128u, max_dn);
    float   *x_in   = (float   *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
    float   *g_f    = (float   *)aligned_alloc(128u, 4u * 512u * sizeof(float));
    float   *u_f    = (float   *)aligned_alloc(128u, 4u * 512u * sizeof(float));
    float   *g_r    = (float   *)aligned_alloc(128u, 4u * 512u * sizeof(float));
    float   *u_r    = (float   *)aligned_alloc(128u, 4u * 512u * sizeof(float));
    float   *y_f    = (float   *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
    float   *y_r    = (float   *)aligned_alloc(128u, 4u * 2048u * sizeof(float));
    int8_t  *xq     = (int8_t  *)aligned_alloc(128u, 4u * 2048u);
    int32_t *acc_a  = (int32_t *)aligned_alloc(128u, 4u * 512u * sizeof(int32_t));
    int32_t *acc_b  = (int32_t *)aligned_alloc(128u, 4u * 512u * sizeof(int32_t));
    q4_fitq_scratch_t *ws = (q4_fitq_scratch_t *)aligned_alloc(128u, sizeof(q4_fitq_scratch_t));
    if (!g_blob || !u_blob || !d_blob || !x_in || !g_f || !u_f || !g_r || !u_r ||
        !y_f || !y_r || !xq || !acc_a || !acc_b || !ws) {
        printf("  [FAIL] Arm 24a OOM\n");
        return 1;
    }
    for (uint32_t i = 0u; i < 4u * 2048u; i++) {
        rng = rng * 1664525u + 1013904223u;
        x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        xq[i] = (int8_t)(((int32_t)((rng >> 24) % 255u)) - 127);
    }

    /* 1. Direct q4_fitq_run_slice exact int32 parity for t2p5 (code=1) and t3 (code=2) across k=1,2,4 */
    int32_t raw_mism = 0;
    const uint16_t w7_cids[2] = { 1u, 2u };
    const uint32_t steps[3]   = { 1u, 2u, 4u };
    for (int ci = 0; ci < 2; ci++) {
        const uint16_t cid = w7_cids[ci];
        fill_syn_fitq_mat(d_blob, max_dn, cid, 2048u, 512u, 512u, 128u, &rng);
        const q4_fitq_mat_hdr_t *hd = (const q4_fitq_mat_hdr_t *)d_blob;
        const uint32_t *tiles = (const uint32_t *)(d_blob + hd->tiles_off);
        for (int si = 0; si < 3; si++) {
            const uint32_t st = steps[si];
            q4_fitq_run_slice(tiles, cid, xq, 512u, acc_a, 32u, st, 1);
            q4_fitq_run_slice(tiles, cid, xq, 512u, acc_b, 32u, st, 0);
            for (uint32_t i = 0u; i < st * 512u; i++) {
                int32_t d = acc_a[i] - acc_b[i]; if (d < 0) d = -d;
                if (d > raw_mism) raw_mism = d;
            }
        }
    }
    /* 2. Full gate+up + down forward parity for mixed-code (gate=t2p5, up=t3, down=t2p5 & down=t3) across nt=1,2,4 */
    fill_syn_fitq_mat(g_blob, max_gu, 1u, 512u, 2048u, 512u, 1u, &rng);
    fill_syn_fitq_mat(u_blob, max_gu, 2u, 512u, 2048u, 512u, 1u, &rng);
    const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)g_blob;
    const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)u_blob;
    memcpy(u_blob + hu->insign_off, g_blob + hg->insign_off, 256u);
    float xsc[4]; int32_t xsum[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        memcpy(ws->xrot, x_in + t * 2048u, 2048u * sizeof(float));
        q4_fitq_rot_in_inplace(ws->xrot, 2048u, 512u, g_blob + hg->insign_off);
        q4_hvx_quant_vec_i8_sum(ws->xrot, 2048u, xq + t * 2048u, &xsc[t], &xsum[t]);
    }
    float max_e2e = 0.0f;
    for (uint16_t dcid = 1u; dcid <= 2u; dcid++) {
        fill_syn_fitq_mat(d_blob, max_dn, dcid, 2048u, 512u, 512u, 128u, &rng);
        for (int si = 0; si < 3; si++) {
            const uint32_t nt = steps[si];
            int rc0 = q4_fitq_gate_up_forward_f32(NULL, g_blob, max_gu, u_blob, max_gu, 512u, 2048u,
                                                  xq, xsc, xsum, nt, 0, ws, g_f, u_f);
            int rc1 = q4_fitq_gate_up_forward_f32(NULL, g_blob, max_gu, u_blob, max_gu, 512u, 2048u,
                                                  xq, xsc, xsum, nt, 1, ws, g_r, u_r);
            int rc2 = q4_fitq_mat_forward_f32(NULL, d_blob, max_dn, 2048u, 512u, g_f, NULL, NULL, NULL,
                                              nt, 0, ws, y_f);
            int rc3 = q4_fitq_mat_forward_f32(NULL, d_blob, max_dn, 2048u, 512u, g_r, NULL, NULL, NULL,
                                              nt, 1, ws, y_r);
            if (rc0 != Q4_OK || rc1 != Q4_OK || rc2 != Q4_OK || rc3 != Q4_OK) fails++;
            cmp_stat_t cs_g = cmp_f32(g_f, g_r, nt * 512u);
            cmp_stat_t cs_u = cmp_f32(u_f, u_r, nt * 512u);
            cmp_stat_t cs_y = cmp_f32(y_f, y_r, nt * 2048u);
            if (cs_g.max_abs > max_e2e) max_e2e = cs_g.max_abs;
            if (cs_u.max_abs > max_e2e) max_e2e = cs_u.max_abs;
            if (cs_y.max_abs > max_e2e) max_e2e = cs_y.max_abs;
        }
    }
    int ok24 = (raw_mism == 0 && max_e2e <= 1e-6f);
    printf("  [%s] Arm24a FITQ t2p5+t3 (k=1,2,4 + mixed gate=t2p5/up=t3/down=t2p5,t3, nw=%u): raw_mism=%d max_e2e=%.3e\n",
           ok24 ? "PASS" : "FAIL", q4_session_n_workers(NULL), (int)raw_mism, max_e2e);
    if (!ok24) fails++;
    free(g_blob); free(u_blob); free(d_blob); free(x_in);
    free(g_f); free(u_f); free(g_r); free(u_r); free(y_f); free(y_r);
    free(xq); free(acc_a); free(acc_b); free(ws);
    return fails;
}

static int run_arm25a_unit(void) {
    printf("\n=== [UNIT-25A] Wave-8 MTP K=64 Batched Catchup + 8T q4_hc_write_ctx + Split-WY GDN + gdn_commit ===\n");
    int fails = 0;
    uint32_t rng = 0x25A05240u;

    /* 1. P0-1: q4_spec_mtp_catchup batched (K=18 & K=64, flat & per-stream) vs K=1 sequential */
    {
        const uint32_t max_ctx = 128u, K_max = 64u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 40u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.rms_norm_eps = 1e-6f;
        hdr.rope_theta = 10000000.0; hdr.qsa_attn_scale = 0.0625f;
        hdr.qsa_top_k_tokens = 2048u;
        hdr.n_experts = 8u; hdr.n_experts_used = 2u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.router_scale = 1.0f;
        hdr.qsa_layer_mask = (1ULL << 3) | (1ULL << 7) | (1ULL << 11) | (1ULL << 15) | (1ULL << 19) |
                             (1ULL << 23) | (1ULL << 27) | (1ULL << 31) | (1ULL << 35) | (1ULL << 39);

        uint16_t *mtp_k_ref = (uint16_t *)calloc((size_t)max_ctx * 512u, sizeof(uint16_t));
        uint16_t *mtp_v_ref = (uint16_t *)calloc((size_t)max_ctx * 512u, sizeof(uint16_t));
        uint16_t *mtp_sc_ref= (uint16_t *)calloc((size_t)max_ctx * 16u,  sizeof(uint16_t));
        uint16_t *mtp_k_bat = (uint16_t *)calloc((size_t)max_ctx * 512u, sizeof(uint16_t));
        uint16_t *mtp_v_bat = (uint16_t *)calloc((size_t)max_ctx * 512u, sizeof(uint16_t));
        uint16_t *mtp_sc_bat= (uint16_t *)calloc((size_t)max_ctx * 16u,  sizeof(uint16_t));

        float *w_n8k   = (float *)calloc(8192u, sizeof(float));
        float *w_n2k   = (float *)calloc(2048u, sizeof(float));
        float *w_n256  = (float *)calloc(256u,  sizeof(float));
        float *w_n128  = (float *)calloc(128u,  sizeof(float));
        float *w_eh    = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_hcd   = (float *)calloc(256u  * 8192u, sizeof(float));
        float *w_hci   = (float *)calloc(4u    * 8192u, sizeof(float));
        float *w_hcu   = (float *)calloc(8192u * 256u,  sizeof(float));
        float *w_q     = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_kv    = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_o     = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_iq    = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_ik    = (float *)calloc(128u  * 2048u, sizeof(float));
        float *w_rtr   = (float *)calloc(8u    * 2048u, sizeof(float));
        float *w_sh_g  = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_sh_u  = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_sh_d  = (float *)calloc(2048u * 512u,  sizeof(float));
        const uint32_t exp_mat_b = 512u * 2048u * 2u;
        uint8_t *dummy_exp = (uint8_t *)calloc(3u, exp_mat_b);
        q4_expert_desc_t *edirs = (q4_expert_desc_t *)calloc((size_t)Q4_MAX_LAYERS_TOTAL * 8u, sizeof(q4_expert_desc_t));
        float *r_in    = (float *)calloc((size_t)K_max * 8192u, sizeof(float));
        float *e_in    = (float *)calloc((size_t)K_max * 2048u, sizeof(float));
        if (!mtp_k_ref || !mtp_v_ref || !mtp_sc_ref || !mtp_k_bat || !mtp_v_bat || !mtp_sc_bat ||
            !w_n8k || !w_n2k || !w_n256 || !w_n128 || !w_eh || !w_hcd || !w_hci || !w_hcu ||
            !w_q || !w_kv || !w_o || !w_iq || !w_ik || !w_rtr || !w_sh_g || !w_sh_u || !w_sh_d ||
            !dummy_exp || !edirs || !r_in || !e_in) {
            return 1;
        }
        arm23b_fill_bf16_mat((uint16_t *)dummy_exp, 512u, 2048u, &rng, 0.000005f, 0);
        arm23b_fill_bf16_mat((uint16_t *)(dummy_exp + exp_mat_b), 512u, 2048u, &rng, 0.000005f, 0);
        arm23b_fill_bf16_mat((uint16_t *)(dummy_exp + 2u * exp_mat_b), 2048u, 512u, &rng, 0.000005f, 0);
        for (uint32_t i = 0u; i < Q4_MAX_LAYERS_TOTAL * 8u; i++) {
            edirs[i].total_bytes = 3u * exp_mat_b;
            edirs[i].gate_off = 0u;             edirs[i].gate_bytes = exp_mat_b;
            edirs[i].up_off   = exp_mat_b;      edirs[i].up_bytes   = exp_mat_b;
            edirs[i].down_off = 2u * exp_mat_b; edirs[i].down_bytes = exp_mat_b;
            edirs[i].gate_qtype = edirs[i].up_qtype = edirs[i].down_qtype = Q4_QT_BF16;
            edirs[i].layout_mode = Q4_LAYOUT_ROW_MAJOR;
        }
        for (uint32_t i = 0u; i < 8192u; i++) w_n8k[i] = 0.88f;
        for (uint32_t i = 0u; i < 2048u; i++) w_n2k[i] = 0.92f;
        for (uint32_t i = 0u; i < 256u;  i++) w_n256[i] = 0.85f;
        for (uint32_t i = 0u; i < 128u;  i++) w_n128[i] = 0.90f;
        for (size_t i = 0; i < 2048u * 4096u; i++) { rng = rng * 1664525u + 1013904223u; w_eh[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f); }
        for (size_t i = 0; i < 256u * 8192u;  i++) { rng = rng * 1664525u + 1013904223u; w_hcd[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f); }
        for (size_t i = 0; i < 4u * 8192u;    i++) { rng = rng * 1664525u + 1013904223u; w_hci[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f); }
        for (size_t i = 0; i < 8192u * 256u;  i++) { rng = rng * 1664525u + 1013904223u; w_hcu[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f); }
        for (size_t i = 0; i < 8u * 2048u;    i++) { rng = rng * 1664525u + 1013904223u; w_rtr[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 524288.0f); }
        for (size_t i = 0; i < 512u * 2048u;  i++) {
            rng = rng * 1664525u + 1013904223u; w_kv[i]   = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f);
            rng = rng * 1664525u + 1013904223u; w_iq[i]   = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f);
            rng = rng * 1664525u + 1013904223u; w_sh_g[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f);
            rng = rng * 1664525u + 1013904223u; w_sh_u[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f);
            rng = rng * 1664525u + 1013904223u; w_sh_d[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f);
        }
        for (uint32_t r = 0u; r < 8192u; r++) memcpy(w_q + (size_t)r * 2048u, w_kv + (size_t)(r & 511u) * 2048u, 2048u * sizeof(float));
        for (size_t i = 0; i < 2048u * 4096u; i++) { rng = rng * 1664525u + 1013904223u; w_o[i]  = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f); }
        for (size_t i = 0; i < 128u * 2048u;  i++) { rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 1048576.0f); }
        for (size_t i = 0; i < (size_t)K_max * 8192u; i++) { rng = rng * 1664525u + 1013904223u; r_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f); }
        for (size_t i = 0; i < (size_t)K_max * 2048u; i++) { rng = rng * 1664525u + 1013904223u; e_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f); }

        q4_state_desc_t st_ref, st_bat;
        memset(&st_ref, 0, sizeof(st_ref)); memset(&st_bat, 0, sizeof(st_bat));
        st_ref.max_ctx_len = max_ctx; st_ref.kv_format = Q4_KV_FMT_FP16; st_ref.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st_ref.expert_dir_vaddr = (uint64_t)(uintptr_t)edirs;
        st_ref.mtp_k_vaddr = (uint64_t)(uintptr_t)mtp_k_ref; st_ref.mtp_v_vaddr = (uint64_t)(uintptr_t)mtp_v_ref; st_ref.mtp_kv_scale_vaddr = (uint64_t)(uintptr_t)mtp_sc_ref;
        st_bat.max_ctx_len = max_ctx; st_bat.kv_format = Q4_KV_FMT_FP16; st_bat.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st_bat.expert_dir_vaddr = (uint64_t)(uintptr_t)edirs;
        st_bat.mtp_k_vaddr = (uint64_t)(uintptr_t)mtp_k_bat; st_bat.mtp_v_vaddr = (uint64_t)(uintptr_t)mtp_v_bat; st_bat.mtp_kv_scale_vaddr = (uint64_t)(uintptr_t)mtp_sc_bat;

        q4_engine_ctx_t c_ref, c_bat;
        memset(&c_ref, 0, sizeof(c_ref)); memset(&c_bat, 0, sizeof(c_bat));
        q4_engine_init(&c_ref, NULL, NULL, &st_ref, NULL, K_max);
        q4_engine_init(&c_bat, NULL, NULL, &st_bat, NULL, K_max);
        c_ref.host_exp_fn = cb_unit_exp_blob; c_ref.host_exp_user = dummy_exp;
        c_bat.host_exp_fn = cb_unit_exp_blob; c_bat.host_exp_user = dummy_exp;
        q4_tensor_desc_t td[24]; memset(td, 0, sizeof(td));
        td[0].n_dims = 1; td[0].dims[0] = 8192u;
        td[1].n_dims = 1; td[1].dims[0] = 2048u;
        td[2].n_dims = 1; td[2].dims[0] = 256u;
        td[3].n_dims = 1; td[3].dims[0] = 128u;
        q4_engine_ctx_t *cs[2] = { &c_ref, &c_bat };
        for (int ci = 0; ci < 2; ci++) {
            q4_engine_ctx_t *c = cs[ci];
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_NEXTN_HNORM]     = (q4_tensor_view_t){ (const uint8_t *)w_n8k,  &td[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_NEXTN_ENORM]     = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &td[1], {0}, 2048u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_NEXTN_EH_PROJ]   = (q4_tensor_view_t){ (const uint8_t *)w_eh,   &td[4], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_ATTN_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n8k,  &td[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_ATTN_DOWN]    = (q4_tensor_view_t){ (const uint8_t *)w_hcd,  &td[5], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_ATTN_INJECT]  = (q4_tensor_view_t){ (const uint8_t *)w_hci,  &td[6], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_ATTN_UP]      = (q4_tensor_view_t){ (const uint8_t *)w_hcu,  &td[7], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_ATTN_Q]          = (q4_tensor_view_t){ (const uint8_t *)w_q,    &td[8], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_ATTN_K]          = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[9], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_ATTN_V]          = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[10],{0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_ATTN_Q_NORM]     = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[2], {0}, 256u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_ATTN_K_NORM]     = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[2], {0}, 256u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_ATTN_OUTPUT]     = (q4_tensor_view_t){ (const uint8_t *)w_o,    &td[11],{0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_INDEXER_Q_PROJ]  = (q4_tensor_view_t){ (const uint8_t *)w_iq,   &td[12],{0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_INDEXER_K_PROJ]  = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[13],{0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_INDEXER_Q_NORM]  = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[3], {0}, 128u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_INDEXER_K_NORM]  = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[3], {0}, 128u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_FFN_NORM]     = (q4_tensor_view_t){ (const uint8_t *)w_n8k,  &td[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_FFN_DOWN]     = (q4_tensor_view_t){ (const uint8_t *)w_hcd,  &td[5], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_FFN_INJECT]   = (q4_tensor_view_t){ (const uint8_t *)w_hci,  &td[6], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_HC_FFN_UP]       = (q4_tensor_view_t){ (const uint8_t *)w_hcu,  &td[7], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_FFN_GATE_INP]    = (q4_tensor_view_t){ (const uint8_t *)w_rtr,  &td[17],{0}, 2048u, 8u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_FFN_GATE_SHEXP]  = (q4_tensor_view_t){ (const uint8_t *)w_sh_g, &td[14],{0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_FFN_UP_SHEXP]    = (q4_tensor_view_t){ (const uint8_t *)w_sh_u, &td[15],{0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[Q4_MTP_LAYER_ID][Q4_TID_FFN_DOWN_SHEXP]  = (q4_tensor_view_t){ (const uint8_t *)w_sh_d, &td[16],{0}, 512u,  2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }

        const uint32_t ks[2] = { 18u, 64u };
        for (int mi = 0; mi < 2; mi++) {
            const uint32_t mflags = mi ? Q4_STEP_FLAG_MTP_HNORM_STREAM : 0u;
            const uint32_t kt = ks[mi];
            q4_engine_reset_state(&c_ref);
            q4_engine_reset_state(&c_bat);
            int rc_r = Q4_OK;
            for (uint32_t t = 0u; t < kt; t++) {
                q4_cmd_t cmd_r;
                memset(&cmd_r, 0, sizeof(cmd_r));
                cmd_r.batch_k       = 1u;
                cmd_r.pos_start     = t;
                cmd_r.flags         = mflags | Q4_STEP_FLAG_HAS_EMBD_IN;
                cmd_r.aux_vaddr     = (uint64_t)(uintptr_t)(r_in + (size_t)t * 8192u);
                cmd_r.embd_in_vaddr = (uint64_t)(uintptr_t)(e_in + (size_t)t * 2048u);
                rc_r = q4_spec_mtp_catchup(&c_ref, &cmd_r, NULL);
                if (rc_r != Q4_OK) break;
            }
            q4_cmd_t cmd_b;
            memset(&cmd_b, 0, sizeof(cmd_b));
            cmd_b.batch_k       = kt;
            cmd_b.pos_start     = 0u;
            cmd_b.flags         = mflags | Q4_STEP_FLAG_HAS_EMBD_IN;
            cmd_b.aux_vaddr     = (uint64_t)(uintptr_t)r_in;
            cmd_b.embd_in_vaddr = (uint64_t)(uintptr_t)e_in;
            int rc_b = q4_spec_mtp_catchup(&c_bat, &cmd_b, NULL);
            cmp_stat_t cs_r = cmp_f32(c_bat.buf_r_mtp, c_ref.buf_r_mtp, 8192u);
            int kv_ok = (memcmp(mtp_k_ref, mtp_k_bat, (size_t)kt * 512u * sizeof(uint16_t)) == 0 &&
                         memcmp(mtp_v_ref, mtp_v_bat, (size_t)kt * 512u * sizeof(uint16_t)) == 0);
            int ok = (rc_r == Q4_OK && rc_b == Q4_OK &&
                      st_ref.mtp_seq_len == kt && st_bat.mtp_seq_len == kt &&
                      cs_r.cos_sim >= 0.999999 && cs_r.l2_rel < 1e-5 && cs_r.max_abs < 1e-4f && kv_ok);
            printf("  [%s] Wave8 MTP catchup K=%u mode=%s vs K=1: cos=%.7f l2_rel=%.2e max_abs=%.2e kv_exact=%d seq=%u\n",
                   ok ? "PASS" : "FAIL", kt, mi ? "perstream" : "flat8192",
                   cs_r.cos_sim, cs_r.l2_rel, cs_r.max_abs, kv_ok, st_bat.mtp_seq_len);
            if (!ok) fails++;
        }
        q4_engine_destroy(&c_ref); q4_engine_destroy(&c_bat);
        free(mtp_k_ref); free(mtp_v_ref); free(mtp_sc_ref); free(mtp_k_bat); free(mtp_v_bat); free(mtp_sc_bat);
        free(w_n8k); free(w_n2k); free(w_n256); free(w_n128); free(w_eh); free(w_hcd); free(w_hci); free(w_hcu);
        free(w_q); free(w_kv); free(w_o); free(w_iq); free(w_ik); free(w_rtr); free(w_sh_g); free(w_sh_u); free(w_sh_d);
        free(dummy_exp); free(edirs); free(r_in); free(e_in);
    }

    /* 2. P0-2: 8T parallel q4_hc_write_ctx (K=1, 4, 16, 64) bit-exact vs scalar q4_hc_write */
    {
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.hidden_size = Q4_HIDDEN_SIZE;
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 64u);
        float *R_ref = (float *)calloc(64u * 8192u, sizeof(float));
        float *R_ctx = (float *)calloc(64u * 8192u, sizeof(float));
        float *bo    = (float *)calloc(64u * 2048u, sizeof(float));
        float *inj   = (float *)calloc(64u * 4u,    sizeof(float));
        for (size_t i = 0; i < 64u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; R_ref[i] = R_ctx[i] = ((float)(int16_t)(rng >> 16)) * 0.0002f; }
        for (size_t i = 0; i < 64u * 2048u; i++) { rng = rng * 1664525u + 1013904223u; bo[i] = ((float)(int16_t)(rng >> 16)) * 0.0003f; }
        for (size_t i = 0; i < 64u * 4u;    i++) { rng = rng * 1664525u + 1013904223u; inj[i] = ((float)(int16_t)(rng >> 16)) * 0.0004f; }
        const uint32_t hcks[4] = { 1u, 4u, 16u, 64u };
        int hc_ok = 1;
        for (int i = 0; i < 4; i++) {
            q4_hc_write(R_ref, bo, inj, hcks[i], 1);
            q4_hc_write_ctx(&ctx, R_ctx, bo, inj, hcks[i], 0);
            if (memcmp(R_ref, R_ctx, (size_t)hcks[i] * 8192u * sizeof(float)) != 0) hc_ok = 0;
        }
        printf("  [%s] Wave8 q4_hc_write_ctx (K=1,4,16,64, nw=%u) bit-exact vs scalar\n",
               hc_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL));
        if (!hc_ok) fails++;
        q4_engine_destroy(&ctx);
        free(R_ref); free(R_ctx); free(bo); free(inj);
    }

    /* 3. P1 Split-WY persistent DDR workspace reuse (K=36) + P0-3 q4_deltanet_commit (n_keep=0,3) */
    {
        const uint32_t K = 36u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 40u;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.rms_norm_eps = 1e-6f;
        hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED;
        hdr.qsa_layer_mask = (1ULL << 3) | (1ULL << 7) | (1ULL << 11) | (1ULL << 15) | (1ULL << 19) |
                             (1ULL << 23) | (1ULL << 27) | (1ULL << 31) | (1ULL << 35) | (1ULL << 39);

        float *gdn_s0 = (float *)calloc((size_t)Q4_GDN_LAYERS * 32u * 128u * 128u, sizeof(float));
        float *gdn_s1 = (float *)calloc((size_t)Q4_GDN_LAYERS * 32u * 128u * 128u, sizeof(float));
        float *conv0  = (float *)calloc((size_t)Q4_GDN_LAYERS * 3u * 8192u, sizeof(float));
        float *conv1  = (float *)calloc((size_t)Q4_GDN_LAYERS * 3u * 8192u, sizeof(float));
        float *w_qkv  = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_gate = (float *)calloc(4096u * 2048u, sizeof(float));
        float *w_ba   = (float *)calloc(32u   * 2048u, sizeof(float));
        float *w_cw   = (float *)calloc(4u    * 8192u, sizeof(float));
        float *w_dt   = (float *)calloc(32u, sizeof(float));
        float *w_a    = (float *)calloc(32u, sizeof(float));
        float *w_norm = (float *)calloc(128u, sizeof(float));
        float *w_out  = (float *)calloc(2048u * 4096u, sizeof(float));
        float *x_in   = (float *)calloc((size_t)K * 2048u, sizeof(float));
        float *y_ref  = (float *)calloc((size_t)K * 2048u, sizeof(float));
        float *y_wy   = (float *)calloc((size_t)K * 2048u, sizeof(float));
        if (!gdn_s0 || !gdn_s1 || !conv0 || !conv1 || !w_qkv || !w_gate || !w_ba ||
            !w_cw || !w_dt || !w_a || !w_norm || !w_out || !x_in || !y_ref || !y_wy) return 1;
        for (size_t i = 0; i < 8192u * 2048u; i++) { rng = rng * 1664525u + 1013904223u; w_qkv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (size_t i = 0; i < 4096u * 2048u; i++) { rng = rng * 1664525u + 1013904223u; w_gate[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (size_t i = 0; i < 32u   * 2048u; i++) { rng = rng * 1664525u + 1013904223u; w_ba[i]   = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (size_t i = 0; i < 4u    * 8192u; i++) { rng = rng * 1664525u + 1013904223u; w_cw[i]   = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f); }
        for (size_t i = 0; i < 2048u * 4096u; i++) { rng = rng * 1664525u + 1013904223u; w_out[i]  = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (uint32_t i = 0u; i < 32u;  i++) { w_dt[i] = -0.3f; w_a[i] = -1.5f; }
        for (uint32_t i = 0u; i < 128u; i++) w_norm[i] = 0.9f;
        for (size_t i = 0; i < (size_t)K * 2048u; i++) { rng = rng * 1664525u + 1013904223u; x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f); }

        q4_state_desc_t st0, st1; memset(&st0, 0, sizeof(st0)); memset(&st1, 0, sizeof(st1));
        st0.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr; st0.gdn_s_vaddr = (uint64_t)(uintptr_t)gdn_s0; st0.gdn_conv_vaddr = (uint64_t)(uintptr_t)conv0;
        st1.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr; st1.gdn_s_vaddr = (uint64_t)(uintptr_t)gdn_s1; st1.gdn_conv_vaddr = (uint64_t)(uintptr_t)conv1;
        q4_engine_ctx_t c0, c1; memset(&c0, 0, sizeof(c0)); memset(&c1, 0, sizeof(c1));
        q4_engine_init(&c0, NULL, NULL, &st0, NULL, K);
        q4_engine_init(&c1, NULL, NULL, &st1, NULL, K);
        q4_tensor_desc_t td[10]; memset(td, 0, sizeof(td));
        td[5].n_dims = 1; td[5].dims[0] = 32u; td[6].n_dims = 1; td[6].dims[0] = 32u; td[7].n_dims = 1; td[7].dims[0] = 128u;
        q4_engine_ctx_t *cs[2] = { &c0, &c1 };
        for (int ci = 0; ci < 2; ci++) {
            q4_engine_ctx_t *c = cs[ci];
            c->layer_t[0][Q4_TID_GDN_QKV]     = (q4_tensor_view_t){ (const uint8_t *)w_qkv,  &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_GDN_GATE]    = (q4_tensor_view_t){ (const uint8_t *)w_gate, &td[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_SSM_BETA]    = (q4_tensor_view_t){ (const uint8_t *)w_ba,   &td[2], {0}, 2048u, 32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_SSM_ALPHA]   = (q4_tensor_view_t){ (const uint8_t *)w_ba,   &td[3], {0}, 2048u, 32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_SSM_CONV1D]  = (q4_tensor_view_t){ (const uint8_t *)w_cw,   &td[4], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_SSM_DT_BIAS] = (q4_tensor_view_t){ (const uint8_t *)w_dt,   &td[5], {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_SSM_A]       = (q4_tensor_view_t){ (const uint8_t *)w_a,    &td[6], {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_SSM_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_norm, &td[7], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[0][Q4_TID_SSM_OUT]     = (q4_tensor_view_t){ (const uint8_t *)w_out,  &td[8], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }
        int rc0 = q4_deltanet_layer_forward(&c0, 0u, x_in, K, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
        int rc1 = q4_deltanet_layer_forward(&c1, 0u, x_in, K, Q4_STEP_FLAG_USE_HMX, y_wy, NULL);
        float *wy_ptr1 = c1.buf_gdn_wy_scalar;
        /* Second call must reuse persistent ctx.buf_gdn_wy_scalar without realloc! */
        int rc2 = q4_deltanet_layer_forward(&c1, 0u, x_in, K, Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_VERIFY_NOMUT, y_wy, NULL);
        cmp_stat_t cs_y = cmp_f32(y_wy, y_ref, K * 2048u);
        /* Wait: rc2 ran on mutated state after rc1, so compare state after rc1 vs rc0! */
        cmp_stat_t cs_s = cmp_f32(gdn_s1, gdn_s0, 32u * 128u * 128u);
        /* Also re-run clean K=36 WY vs REF for exact output comparison */
        memset(gdn_s1, 0, (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        memset(conv1,  0, (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float));
        int rc3 = q4_deltanet_layer_forward(&c1, 0u, x_in, K, Q4_STEP_FLAG_USE_HMX, y_wy, NULL);
        cs_y = cmp_f32(y_wy, y_ref, K * 2048u);
        int wy_ok = (rc0 == Q4_OK && rc1 == Q4_OK && rc2 == Q4_OK && rc3 == Q4_OK &&
                     wy_ptr1 != NULL && c1.buf_gdn_wy_scalar == wy_ptr1 &&
                     cs_y.cos_sim >= 0.999999 && cs_s.cos_sim >= 0.999999);
        /* Test q4_deltanet_commit n_keep=0 (no-op) */
        c1.shadow.active = 1; c1.shadow.batch_k = 4u;
        int rc_c0 = q4_deltanet_commit(&c1, 0u);
        if (rc_c0 != Q4_OK) wy_ok = 0;
        printf("  [%s] Wave8 Split-WY GDN (K=%u, persistent ws_reuse=%d, commit0=%d): y_cos=%.7f s_cos=%.7f\n",
               wy_ok ? "PASS" : "FAIL", K, (wy_ptr1 != NULL && c1.buf_gdn_wy_scalar == wy_ptr1),
               (rc_c0 == Q4_OK), cs_y.cos_sim, cs_s.cos_sim);
        if (!wy_ok) fails++;
        q4_engine_destroy(&c0); q4_engine_destroy(&c1);
        free(gdn_s0); free(gdn_s1); free(conv0); free(conv1); free(w_qkv); free(w_gate);
        free(w_ba); free(w_cw); free(w_dt); free(w_a); free(w_norm); free(w_out);
        free(x_in); free(y_ref); free(y_wy);
    }
    return fails;
}

/* =========================================================================
 * Wave-9 (Arm26a, #550):
 *   1. True 1M NPU QSA KV Paging ("4KVP" Hot Ring + Gather Arena + miss_mb
 *      KV_EVICT/KV_FETCH) across >10x ring wraparound (ring_cap=256, pos=0..2500)
 *      in K=1 decode + VERIFY_NOMUT page-boundary rollback + K=64 union8 sparse
 *      prefill vs flat 4096-tok ref (both K8V4_G64 and INT8_SYM)!
 *   2. Pillar 2: Fused interior q4_hc_write_read_fused_ex (K=1,4,18,64) parity.
 *   3. Pillar 3: Fused streaming W6_G64 greedy argmax + inline q4_cpl_t.@80..127.
 * ========================================================================= */
typedef struct {
    uint32_t kv_fmt;
    uint32_t ring_cap;
    uint32_t kbpt, vbpt, sbpt;
    const uint8_t *ring_k, *ring_v, *ring_s;
    uint8_t *gath_k, *gath_v, *gath_s;
    uint8_t *spill_k, *spill_v, *spill_s;
    uint32_t max_toks;
    uint32_t evict_cnt;
    uint32_t fetch_cnt;
    uint32_t fetch_blks;
} arm26a_kv_spill_t;

static int cb_arm26a_kv_mb(void *user, q4_miss_mailbox_t *mb) {
    arm26a_kv_spill_t *sp = (arm26a_kv_spill_t *)user;
    if (!sp || !mb) return Q4_ERR_INVALID_ARG;
    const uint32_t rflags = mb->req_flags;
    if (rflags & Q4_MB_FLAG_KV_EVICT) {
        const uint32_t lp    = mb->n_hits;
        const uint32_t rpage = mb->batch_k & 0xFFFFu;
        const uint32_t vtoks = (mb->batch_k >> 16) & 0xFFFFu;
        const uint32_t ntok  = (vtoks > 0u && vtoks <= 64u) ? vtoks : 64u;
        const size_t   dst_t = (size_t)lp * 64u;
        const size_t   src_t = (size_t)rpage * 64u;
        if (dst_t + ntok > sp->max_toks || src_t + ntok > sp->ring_cap) {
            mb->host_err_count = 1u;
            mb->host_ack_seq = mb->dsp_req_seq;
            return Q4_ERR_MISS_IO_FAIL;
        }
        memcpy(sp->spill_k + dst_t * sp->kbpt, sp->ring_k + src_t * sp->kbpt, (size_t)ntok * sp->kbpt);
        memcpy(sp->spill_v + dst_t * sp->vbpt, sp->ring_v + src_t * sp->vbpt, (size_t)ntok * sp->vbpt);
        if (sp->sbpt) {
            memcpy(sp->spill_s + dst_t * sp->sbpt, sp->ring_s + src_t * sp->sbpt, (size_t)ntok * sp->sbpt);
        }
        sp->evict_cnt++;
    } else if (rflags & Q4_MB_FLAG_KV_FETCH) {
        const uint32_t n_cold      = mb->n_misses;
        const uint32_t dst_blk_off = mb->n_hits;
        const uint32_t *blks       = (const uint32_t *)(const void *)mb->entries;
        for (uint32_t i = 0u; i < n_cold; i++) {
            const uint32_t blk = blks[i];
            const size_t src_t = (size_t)blk * 4u;
            const size_t dst_t = (size_t)(dst_blk_off + i) * 4u;
            if (src_t + 4u > sp->max_toks) {
                mb->host_err_count = 1u;
                mb->host_ack_seq = mb->dsp_req_seq;
                return Q4_ERR_MISS_IO_FAIL;
            }
            memcpy(sp->gath_k + dst_t * sp->kbpt, sp->spill_k + src_t * sp->kbpt, 4u * sp->kbpt);
            memcpy(sp->gath_v + dst_t * sp->vbpt, sp->spill_v + src_t * sp->vbpt, 4u * sp->vbpt);
            if (sp->sbpt) {
                memcpy(sp->gath_s + dst_t * sp->sbpt, sp->spill_s + src_t * sp->sbpt, 4u * sp->sbpt);
            }
        }
        sp->fetch_cnt++;
        sp->fetch_blks += n_cold;
    } else {
        mb->host_err_count = 1u;
        mb->host_ack_seq = mb->dsp_req_seq;
        return Q4_ERR_INVALID_ARG;
    }
    mb->host_ack_seq = mb->dsp_req_seq;
    return Q4_OK;
}

static int run_arm26a_unit(void) {
    printf("\n=== [UNIT-26A] Wave-9 1M QSA KV Paging + Fused mHC + Streaming W6 Greedy Argmax ===\n");
    int fails = 0;
    uint32_t rng = 0x26A02026u;

    /* 1. Pillar 1: True 1M QSA KV Paging wraparound (ring_cap=256, pos=0..2500, >10x wrap)
     *    in K=64 union8 sparse prefill + VERIFY_NOMUT page-boundary rollback + K=1 decode! */
    {
        const uint32_t LOG_MAX  = 4096u;
        const uint32_t RING_CAP = 256u;
        const uint32_t K_MAX    = 64u;
        const uint32_t N_TOKS   = 2504u;

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_attn_scale = 0.0625f;

        float *w_q    = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_kv   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_o    = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_iq   = (float *)calloc(512u  * 2048u, sizeof(float));
        float *w_ik   = (float *)calloc(128u  * 2048u, sizeof(float));
        float *w_n256 = (float *)calloc(256u, sizeof(float));
        float *w_n128 = (float *)calloc(128u, sizeof(float));
        float *x_all  = (float *)calloc((size_t)N_TOKS * 2048u, sizeof(float));
        float *y_flat = (float *)calloc((size_t)K_MAX * 2048u, sizeof(float));
        float *y_pg   = (float *)calloc((size_t)K_MAX * 2048u, sizeof(float));
        float *y_rb   = (float *)calloc((size_t)4u * 2048u, sizeof(float));
        if (!w_q || !w_kv || !w_o || !w_iq || !w_ik || !w_n256 || !w_n128 ||
            !x_all || !y_flat || !y_pg || !y_rb) return 1;

        for (uint32_t i = 0u; i < 256u; i++) w_n256[i] = 0.85f;
        for (uint32_t i = 0u; i < 128u; i++) w_n128[i] = 0.90f;
        for (uint32_t i = 0u; i < 512u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_kv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
            rng = rng * 1664525u + 1013904223u; w_iq[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 128u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t r = 0u; r < 8192u; r++) {
            memcpy(w_q + (size_t)r * 2048u, w_kv + (size_t)(r & 511u) * 2048u, 2048u * sizeof(float));
        }
        for (uint32_t i = 0u; i < 2048u * 4096u; i++) {
            rng = rng * 1664525u + 1013904223u; w_o[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (size_t i = 0u; i < (size_t)N_TOKS * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; x_all[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }

        const uint32_t fmts[2] = { Q4_KV_FMT_K8V4_G64, Q4_KV_FMT_INT8_SYM };
        const char *fnames[2]  = { "K8V4_G64", "INT8_SYM" };
        for (int fi = 0; fi < 2; fi++) {
            const uint32_t kv_fmt = fmts[fi];
            const uint32_t kbpt = 512u;
            const uint32_t vbpt = (kv_fmt == Q4_KV_FMT_K8V4_G64) ? 256u : 512u;
            const uint32_t sbpt = 32u;

            uint8_t *fk = (uint8_t *)calloc((size_t)LOG_MAX * kbpt, 1u);
            uint8_t *fv = (uint8_t *)calloc((size_t)LOG_MAX * vbpt, 1u);
            uint8_t *fs = (uint8_t *)calloc((size_t)LOG_MAX * sbpt, 1u);
            uint8_t *rk = (uint8_t *)calloc((size_t)RING_CAP * kbpt, 1u);
            uint8_t *rv = (uint8_t *)calloc((size_t)RING_CAP * vbpt, 1u);
            uint8_t *rs = (uint8_t *)calloc((size_t)RING_CAP * sbpt, 1u);
            const uint32_t GATH_TOKS = 16384u;
            uint8_t *gk = (uint8_t *)calloc((size_t)GATH_TOKS * kbpt, 1u);
            uint8_t *gv = (uint8_t *)calloc((size_t)GATH_TOKS * vbpt, 1u);
            uint8_t *gs = (uint8_t *)calloc((size_t)GATH_TOKS * sbpt, 1u);
            uint8_t *sk = (uint8_t *)calloc((size_t)LOG_MAX * kbpt, 1u);
            uint8_t *sv = (uint8_t *)calloc((size_t)LOG_MAX * vbpt, 1u);
            uint8_t *ss = (uint8_t *)calloc((size_t)LOG_MAX * sbpt, 1u);
            q4_miss_mailbox_t *mb = (q4_miss_mailbox_t *)aligned_alloc(128u, sizeof(q4_miss_mailbox_t));
            memset(mb, 0, sizeof(*mb));

            q4_kv_paging_desc_t kvp; memset(&kvp, 0, sizeof(kvp));
            kvp.magic = Q4_KV_PAGING_MAGIC; kvp.version = Q4_KV_PAGING_VER;
            kvp.logical_max_ctx    = LOG_MAX;
            kvp.ring_cap_toks      = RING_CAP;
            kvp.verify_runway_toks = 64u;
            kvp.gather_cap_blocks  = GATH_TOKS / 4u; /* 4096 -> exercises K=64 union8 sparse! */
            kvp.gather_k_vaddr     = (uint64_t)(uintptr_t)gk;
            kvp.gather_v_vaddr     = (uint64_t)(uintptr_t)gv;
            kvp.gather_s_vaddr     = (uint64_t)(uintptr_t)gs;

            arm26a_kv_spill_t sp; memset(&sp, 0, sizeof(sp));
            sp.kv_fmt = kv_fmt; sp.ring_cap = RING_CAP;
            sp.kbpt = kbpt; sp.vbpt = vbpt; sp.sbpt = sbpt;
            sp.ring_k = rk; sp.ring_v = rv; sp.ring_s = rs;
            sp.gath_k = gk; sp.gath_v = gv; sp.gath_s = gs;
            sp.spill_k = sk; sp.spill_v = sv; sp.spill_s = ss;
            sp.max_toks = LOG_MAX;

            q4_state_desc_t st_f, st_p;
            memset(&st_f, 0, sizeof(st_f)); memset(&st_p, 0, sizeof(st_p));
            st_f.max_ctx_len = LOG_MAX; st_f.kv_format = kv_fmt;
            st_f.qsa_k_vaddr = (uint64_t)(uintptr_t)fk;
            st_f.qsa_v_vaddr = (uint64_t)(uintptr_t)fv;
            st_f.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)fs;
            st_f.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;

            st_p.max_ctx_len = RING_CAP; st_p.kv_format = kv_fmt;
            st_p.qsa_k_vaddr = (uint64_t)(uintptr_t)rk;
            st_p.qsa_v_vaddr = (uint64_t)(uintptr_t)rv;
            st_p.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)rs;
            st_p.qsa_k_idx_pending = (uint64_t)(uintptr_t)&kvp;
            st_p.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;

            q4_engine_ctx_t cf, cp;
            memset(&cf, 0, sizeof(cf)); memset(&cp, 0, sizeof(cp));
            q4_engine_init(&cf, NULL, NULL, &st_f, NULL, K_MAX);
            q4_engine_init(&cp, NULL, NULL, &st_p, mb,   K_MAX);
            cp.host_kv_mb_fn   = cb_arm26a_kv_mb;
            cp.host_kv_mb_user = &sp;

            q4_tensor_desc_t td[10]; memset(td, 0, sizeof(td));
            td[3].n_dims = 1; td[3].dims[0] = 256u; td[4].n_dims = 1; td[4].dims[0] = 256u;
            td[8].n_dims = 1; td[8].dims[0] = 128u; td[9].n_dims = 1; td[9].dims[0] = 128u;
            q4_engine_ctx_t *ctxs[2] = { &cf, &cp };
            for (int ci = 0; ci < 2; ci++) {
                q4_engine_ctx_t *c = ctxs[ci];
                c->layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_q,    &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[1], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,   &td[2], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[3], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[4], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_o,    &td[5], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,   &td[6], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[7], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[8], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[9], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            }

            double worst_cos = 1.0;
            float  worst_abs_dense  = 0.0f; /* pos < 2048: flat uses 4-cell blk4 vs paged 1-cell online softmax */
            float  worst_abs_sparse = 0.0f; /* pos >= 2048: union8 sparse + VERIFY_NOMUT + K=1 decode (exact!) */
            int    kvp_ok    = 1;

            /* 1a. Prefill 0..2432 in 38 x K=64 chunks (spans >9.5x ring_cap + union8 sparse cold fetch past 2048!) */
            uint32_t pos = 0u;
            for (uint32_t ch = 0u; ch < 38u; ch++) {
                const float *xin = x_all + (size_t)pos * 2048u;
                int r0 = q4_qsa_layer_forward(&cf, 3u, xin, 64u, pos, NULL, 0u, y_flat, NULL);
                int r1 = q4_qsa_layer_forward(&cp, 3u, xin, 64u, pos, NULL, 0u, y_pg,   NULL);
                if (r0 != Q4_OK || r1 != Q4_OK) kvp_ok = 0;
                if (pos >= 192u) {
                    cmp_stat_t cs = cmp_f32(y_pg, y_flat, 64u * 2048u);
                    if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
                    if (pos >= 2048u) {
                        if (cs.max_abs > worst_abs_sparse) worst_abs_sparse = cs.max_abs;
                    } else {
                        if (cs.max_abs > worst_abs_dense) worst_abs_dense = cs.max_abs;
                    }
                }
                pos += 64u;
            }
            /* 1b. Advance 2432 -> 2494 (2 tokens before the 2496 64-tok page boundary!) */
            {
                const uint32_t steps[2] = { 60u, 2u };
                for (int si = 0; si < 2; si++) {
                    const float *xin = x_all + (size_t)pos * 2048u;
                    int r0 = q4_qsa_layer_forward(&cf, 3u, xin, steps[si], pos, NULL, 0u, y_flat, NULL);
                    int r1 = q4_qsa_layer_forward(&cp, 3u, xin, steps[si], pos, NULL, 0u, y_pg,   NULL);
                    if (r0 != Q4_OK || r1 != Q4_OK) kvp_ok = 0;
                    cmp_stat_t cs = cmp_f32(y_pg, y_flat, steps[si] * 2048u);
                    if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
                    if (cs.max_abs > worst_abs_sparse) worst_abs_sparse = cs.max_abs;
                    pos += steps[si];
                }
            }
            /* 1c. VERIFY_NOMUT K=4 crossing 2496 page boundary (2494..2498) + rollback(0) + re-verify + commit(3)! */
            {
                const uint32_t ev_before = cp.qsa_evicted_pages[0];
                const uint32_t ix_before = cp.qsa_idx[0].ix_len;
                const float *xin = x_all + (size_t)pos * 2048u;
                cf.shadow.max_k  = 8u;
                cf.shadow.qsa_ki = (float *)calloc((size_t)Q4_QSA_LAYERS * 8u * Q4_QSA_IDX_DIM, sizeof(float));
                cp.shadow.max_k  = 8u;
                cp.shadow.qsa_ki = (float *)calloc((size_t)Q4_QSA_LAYERS * 8u * Q4_QSA_IDX_DIM, sizeof(float));
                cf.shadow.active = 1; cf.shadow.batch_k = 4u; cf.shadow.pos_start = pos;
                cp.shadow.active = 1; cp.shadow.batch_k = 4u; cp.shadow.pos_start = pos;
                int r0 = q4_qsa_layer_forward(&cf, 3u, xin, 4u, pos, NULL, Q4_STEP_FLAG_VERIFY_NOMUT, y_flat, NULL);
                int r1 = q4_qsa_layer_forward(&cp, 3u, xin, 4u, pos, NULL, Q4_STEP_FLAG_VERIFY_NOMUT, y_pg,   NULL);
                if (r0 != Q4_OK || r1 != Q4_OK ||
                    cp.qsa_evicted_pages[0] != ev_before || cp.qsa_idx[0].ix_len != ix_before) kvp_ok = 0;
                cmp_stat_t cs = cmp_f32(y_pg, y_flat, 4u * 2048u);
                if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
                if (cs.max_abs > worst_abs_sparse) worst_abs_sparse = cs.max_abs;

                /* Rollback n_keep=0: zero eviction, zero ring corruption! */
                if (q4_qsa_commit(&cp, 0u) != Q4_OK || cp.qsa_evicted_pages[0] != ev_before) kvp_ok = 0;
                cp.shadow.active = 1; cp.shadow.batch_k = 4u; cp.shadow.pos_start = pos;
                int r2 = q4_qsa_layer_forward(&cp, 3u, xin, 4u, pos, NULL, Q4_STEP_FLAG_VERIFY_NOMUT, y_rb, NULL);
                if (r2 != Q4_OK || memcmp(y_rb, y_pg, 4u * 2048u * sizeof(float)) != 0) kvp_ok = 0;

                /* Partial commit n_keep=3 (pos 2494 -> 2497, crossing 2496 -> triggers 1 page eviction!) */
                if (q4_qsa_commit(&cf, 3u) != Q4_OK || q4_qsa_commit(&cp, 3u) != Q4_OK) kvp_ok = 0;
                if (cp.qsa_evicted_pages[0] != ev_before + 1u) kvp_ok = 0;
                pos += 3u;
            }
            /* 1d. K=1 decode steps (pos = 2497, 2498, 2499 -> 2500) reading cold + hot KV */
            for (uint32_t d = 0u; d < 3u; d++) {
                const float *xin = x_all + (size_t)pos * 2048u;
                int r0 = q4_qsa_layer_forward(&cf, 3u, xin, 1u, pos, NULL, 0u, y_flat, NULL);
                int r1 = q4_qsa_layer_forward(&cp, 3u, xin, 1u, pos, NULL, 0u, y_pg,   NULL);
                if (r0 != Q4_OK || r1 != Q4_OK) kvp_ok = 0;
                cmp_stat_t cs = cmp_f32(y_pg, y_flat, 2048u);
                if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
                if (cs.max_abs > worst_abs_sparse) worst_abs_sparse = cs.max_abs;
                pos++;
            }

            if (sp.evict_cnt < 35u || sp.fetch_cnt == 0u || !(worst_cos >= 0.9999999) ||
                !(worst_abs_sparse <= 1e-6f) || !(worst_abs_dense <= 5e-4f)) {
                kvp_ok = 0;
            }
            printf("  [%s] Arm26a 1M QSA KV Paging (%s, ring=%u, pos=0..%u, nw=%u): evicts=%u fetches=%u(%u blks) worst_cos=%.7f sparse_abs=%.2e dense_abs=%.2e\n",
                   kvp_ok ? "PASS" : "FAIL", fnames[fi], RING_CAP, pos, q4_session_n_workers(NULL),
                   sp.evict_cnt, sp.fetch_cnt, sp.fetch_blks, worst_cos, worst_abs_sparse, worst_abs_dense);
            if (!kvp_ok) fails++;

            q4_engine_destroy(&cf); q4_engine_destroy(&cp);
            free(fk); free(fv); free(fs); free(rk); free(rv); free(rs);
            free(gk); free(gv); free(gs); free(sk); free(sv); free(ss); free(mb);
        }
        free(w_q); free(w_kv); free(w_o); free(w_iq); free(w_ik);
        free(w_n256); free(w_n128); free(x_all); free(y_flat); free(y_pg); free(y_rb);
    }

    /* 2. Pillar 2: Fused interior q4_hc_write_read_fused_ex (K=1, 4, 18, 64) vs separate hc_write + hc_read! */
    {
        const uint32_t K_max = 64u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, K_max);

        const size_t tb_dn = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u);
        const size_t tb_up = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u);
        uint8_t  *w_dn  = (uint8_t  *)aligned_alloc(128u, 8u   * tb_dn);
        uint8_t  *w_up  = (uint8_t  *)aligned_alloc(128u, 256u * tb_up);
        uint16_t *w_inj = (uint16_t *)aligned_alloc(128u, 4u * 8192u * sizeof(uint16_t));
        float    *w_nrm = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
        float    *R_ref = (float    *)aligned_alloc(128u, K_max * 8192u * sizeof(float));
        float    *R_fus = (float    *)aligned_alloc(128u, K_max * 8192u * sizeof(float));
        float    *bo_in = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *pi_in = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));
        float    *m_ref = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *m_fus = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *i_ref = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));
        float    *i_fus = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));

        for (uint32_t i = 0u; i < 8192u; i++) w_nrm[i] = 0.92f;
        for (uint32_t i = 0u; i < 4u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; w_inj[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f)); }
        for (uint32_t ti = 0u; ti < 8u; ti++) {
            uint8_t *tp = w_dn + (size_t)ti * tb_dn;
            int8_t *q = (int8_t *)tp; uint16_t *s = (uint16_t *)(tp + 32u * 8192u);
            for (uint32_t i = 0u; i < 32u * 8192u; i++) { rng = rng * 1664525u + 1013904223u; int8_t v = (int8_t)(rng >> 24); q[i] = (v == -128) ? -127 : v; }
            for (uint32_t i = 0u; i < 32u * 128u; i++)  s[i] = q4_f32_to_f16_bits(0.0004f);
        }
        for (uint32_t ti = 0u; ti < 256u; ti++) {
            uint8_t *tp = w_up + (size_t)ti * tb_up;
            if (ti < 8u) {
                int8_t *q = (int8_t *)tp; uint16_t *s = (uint16_t *)(tp + 32u * 256u);
                for (uint32_t i = 0u; i < 32u * 256u; i++) { rng = rng * 1664525u + 1013904223u; int8_t v = (int8_t)(rng >> 24); q[i] = (v == -128) ? -127 : v; }
                for (uint32_t i = 0u; i < 32u * 4u; i++)   s[i] = q4_f32_to_f16_bits(0.002f);
            } else {
                memcpy(tp, w_up + (size_t)(ti & 7u) * tb_up, tb_up);
            }
        }
        q4_tensor_desc_t htd[4]; memset(htd, 0, sizeof(htd));
        q4_tensor_view_t tv_n = { (const uint8_t *)w_nrm, &htd[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_d = { w_dn,                   &htd[1], {0}, 8192u, 256u,  0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t tv_i = { (const uint8_t *)w_inj, &htd[2], {0}, 8192u, 4u,    0, 0, Q4_QT_F16,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_u = { w_up,                   &htd[3], {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        const uint32_t ks[4] = { 1u, 4u, 18u, 64u };
        double worst_cos = 1.0;
        float  worst_abs = 0.0f;
        for (int ki = 0; ki < 4; ki++) {
            const uint32_t bk = ks[ki];
            for (uint32_t i = 0u; i < bk * 8192u; i++) { rng = rng * 1664525u + 1013904223u; R_ref[i] = R_fus[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f); }
            for (uint32_t i = 0u; i < bk * 2048u; i++) { rng = rng * 1664525u + 1013904223u; bo_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f); }
            for (uint32_t i = 0u; i < bk * 4u;    i++) { rng = rng * 1664525u + 1013904223u; pi_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f); }

            q4_hc_write(R_ref, bo_in, pi_in, bk, 1);
            q4_hc_read_ex(&ctx, R_ref, bk, &tv_n, NULL, &tv_d, &tv_i, &tv_u, NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS, m_ref, i_ref);
            q4_hc_write_read_fused_ex(&ctx, R_fus, bk, bo_in, pi_in, &tv_n, NULL, &tv_d, &tv_i, &tv_u, NULL, 0u, Q4_STEP_FLAG_USE_HMX, m_fus, i_fus);

            cmp_stat_t cr = cmp_f32(R_fus, R_ref, bk * 8192u);
            cmp_stat_t cm = cmp_f32(m_fus, m_ref, bk * 2048u);
            cmp_stat_t ci = cmp_f32(i_fus, i_ref, bk * 4u);
            if (cr.cos_sim < worst_cos) worst_cos = cr.cos_sim;
            if (cm.cos_sim < worst_cos) worst_cos = cm.cos_sim;
            if (cr.max_abs > worst_abs) worst_abs = cr.max_abs;
            if (cm.max_abs > worst_abs) worst_abs = cm.max_abs;
            if (ci.max_abs > worst_abs) worst_abs = ci.max_abs;
        }
        int hc_ok = (worst_cos >= 0.999999 && worst_abs <= 1e-5f);
        printf("  [%s] Arm26a Fused q4_hc_write_read_fused_ex (K=1,4,18,64, nw=%u): worst_cos=%.7f max_abs=%.2e\n",
               hc_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL), worst_cos, worst_abs);
        if (!hc_ok) fails++;

        q4_engine_destroy(&ctx);
        free(w_dn); free(w_up); free(w_inj); free(w_nrm);
        free(R_ref); free(R_fus); free(bo_in); free(pi_in);
        free(m_ref); free(m_fus); free(i_ref); free(i_fus);
    }

    /* 3. Pillar 3: Fused Streaming W6_G64 TILE32 Greedy Argmax + Inline q4_cpl_t.@80..127 (0 B DDR logits!) */
    {
        const uint32_t V = 4096u;
        const uint32_t K_dim = 2048u;
        const uint32_t n_tiles = V / 32u;
        const size_t tb = q4_tile32_bytes(Q4_QT_HVX_W6_G64, K_dim);

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = K_dim;
        hdr.vocab_size = V; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);

        uint8_t *w6_buf = (uint8_t *)aligned_alloc(128u, n_tiles * tb);
        float   *onorm  = (float   *)aligned_alloc(128u, K_dim * sizeof(float));
        float   *x8     = (float   *)aligned_alloc(128u, 8u * K_dim * sizeof(float));
        float   *logits = (float   *)aligned_alloc(128u, 8u * V * sizeof(float));
        for (uint32_t i = 0u; i < K_dim; i++) onorm[i] = 1.0f;
        for (uint32_t i = 0u; i < 8u * K_dim; i++) {
            rng = rng * 1664525u + 1013904223u;
            x8[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 4096.0f);
        }
        /* Fill W6_G64 TILE32: [32 x 1024B lo4] [32 x 512B hi2] [32 x 32 u16 scales] */
        for (uint32_t ti = 0u; ti < n_tiles; ti++) {
            uint8_t *tp = w6_buf + (size_t)ti * tb;
            for (size_t i = 0u; i < 32u * 1536u; i++) {
                rng = rng * 1664525u + 1013904223u;
                tp[i] = (uint8_t)(rng >> 24);
            }
            uint16_t *sr = (uint16_t *)(tp + 32u * 1536u);
            for (uint32_t i = 0u; i < 32u * 32u; i++) {
                sr[i] = q4_f32_to_f16_bits(0.004f + 0.0002f * (float)(i & 15u));
            }
        }
        /* Force exact tie on tile 10 row 3 == tile 5 row 3 -> lowest ID (5*32+3 = 163) must win! */
        memcpy(w6_buf + 10u * tb, w6_buf + 5u * tb, tb);

        q4_tensor_desc_t td_lm; memset(&td_lm, 0, sizeof(td_lm));
        ctx.global_t[Q4_TID_OUTPUT_LM_HEAD] = (q4_tensor_view_t){ w6_buf, &td_lm, {0}, K_dim, V, 0, 0, Q4_QT_HVX_W6_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        const uint32_t nrs[3] = { 1u, 4u, 8u };
        int am_ok = 1;
        float max_v_err = 0.0f;
        for (int ri = 0; ri < 3; ri++) {
            const uint32_t nr = nrs[ri];
            uint32_t am_full[8] = {0}, am_got[8] = {0};
            float    val_got[8] = {0};
            /* Exact parity vs full-DDR W6_G64 logits + scalar argmax (same quantized path -> 0-ULP!) */
            int rc_r = q4_engine_lm_head_ex2(&ctx, x8, nr, Q4_STEP_FLAG_GREEDY_ARGMAX,
                                             logits, am_full, NULL, NULL, NULL, NULL, 0);
            int rc_g = q4_engine_lm_head_ex2(&ctx, x8, nr, Q4_STEP_FLAG_GREEDY_ARGMAX,
                                             NULL, am_got, val_got, NULL, NULL, NULL, 0);
            if (rc_r != Q4_OK || rc_g != Q4_OK) am_ok = 0;
            q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
            cpl.flags |= Q4_CPL_FLAG_GREEDY_INLINE;
            for (uint32_t r = 0u; r < nr; r++) {
                cpl.greedy_toks[r]     = am_got[r];
                cpl.greedy_top1_f16[r] = q4_f32_to_f16_bits(val_got[r]);
                if (cpl.greedy_toks[r] != am_full[r]) am_ok = 0;
                float exp_v = logits[(size_t)r * V + am_full[r]];
                float e = fabsf(val_got[r] - exp_v);
                if (e > max_v_err) max_v_err = e;
                if (cpl.greedy_top1_f16[r] != q4_f32_to_f16_bits(exp_v)) am_ok = 0;
            }
        }
        printf("  [%s] Arm26a Streaming W6_G64 Greedy Argmax + Inline cpl (n_rows=1,4,8, V=%u, nw=%u): bit_exact=%d val_err=%.2e\n",
               (am_ok && max_v_err == 0.0f) ? "PASS" : "FAIL", V, q4_session_n_workers(NULL), am_ok, max_v_err);
        if (!am_ok || !(max_v_err == 0.0f)) fails++;

        q4_engine_destroy(&ctx);
        free(w6_buf); free(onorm); free(x8); free(logits);
    }

    return fails;
}

/* ---- Wave-10 True Harmony V5 (Arm 27a): K=64 Tier-2 dma40 FITQ32 GPU Peel +
 *               Fallback Readiness + Strict batch_k < 16 Decode Guard ---- */
typedef struct {
    q4_miss_mailbox_t      *mb;
    const uint8_t          *exp_pool;
    uint32_t                exp_stride;
    const q4_expert_desc_t *edir;
    uint32_t                t2_first_eid;
    uint32_t                expected_k;
    int                     stop;
    uint32_t                n_waves;
    uint32_t                peeled_cnt;
    uint32_t                offloaded_cnt;
    uint32_t                fallback_cnt;
    int                     saw_prefill_gpu_flag;
    int                     saw_bad_tier1;
    int                     saw_bad_batch_k;
    int                     saw_hi_tok_weight;
    int                     saw_k128_tok_weight;
} arm27a_gpu_srv_t;

static void *arm27a_gpu_host_thread(void *vp) {
    arm27a_gpu_srv_t *gs = (arm27a_gpu_srv_t *)vp;
    q4_miss_mailbox_t *mb = gs->mb;
    uint64_t seen = 0ULL;
    float *g_buf = (float *)aligned_alloc(128u, (size_t)Q4_MAX_BATCH_K * 512u * sizeof(float));
    float *u_buf = (float *)aligned_alloc(128u, (size_t)Q4_MAX_BATCH_K * 512u * sizeof(float));
    float *y_buf = (float *)aligned_alloc(128u, (size_t)Q4_MAX_BATCH_K * 2048u * sizeof(float));
    float *x_sub = (float *)aligned_alloc(128u, (size_t)Q4_MAX_BATCH_K * 2048u * sizeof(float));
    while (!__atomic_load_n(&gs->stop, __ATOMIC_ACQUIRE)) {
        uint64_t cur = __atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE);
        if (cur == seen) {
            struct timespec ts = { 0, 20000 };
            nanosleep(&ts, NULL);
            continue;
        }
        seen = cur;
        gs->n_waves++;
        const uint32_t nm = mb->n_misses;
        const uint32_t K  = mb->batch_k;
        const uint32_t exp_k = gs->expected_k ? gs->expected_k : 64u;
        gs->peeled_cnt += nm;
        if ((mb->req_flags & (Q4_MB_FLAG_CPU_SME | Q4_MB_FLAG_PREFILL_GPU)) ==
            (Q4_MB_FLAG_CPU_SME | Q4_MB_FLAG_PREFILL_GPU)) {
            gs->saw_prefill_gpu_flag = 1;
        }
        if (K != exp_k || K > Q4_MAX_BATCH_K) gs->saw_bad_batch_k = 1;
        const float *cx = (const float *)(uintptr_t)mb->cpu_x_moe_dsp_vaddr;
        const float *cw = cx + (size_t)K * 2048u;
        float       *cy = (float *)(uintptr_t)mb->cpu_y_out_dsp_vaddr;
        memset(cy, 0, (size_t)K * 2048u * sizeof(float));

        for (uint32_t m = 0u; m < nm; m++) {
            const uint16_t eid = mb->entries[m].expert_id;
            if (eid < gs->t2_first_eid) gs->saw_bad_tier1 = 1;
            const uint8_t *eb = gs->exp_pool + (size_t)eid * gs->exp_stride;
            const q4_expert_desc_t *ed = &gs->edir[eid];

            /* Exercise clean DSP fallback on entry 0 via host_ready_bitmap + slot_dsp_vaddr! */
            if (m == 0u) {
                mb->entries[m].slot_dsp_vaddr = (uint64_t)(uintptr_t)eb;
                mb->entries[m].assigned_slot  = Q4_SLOT_INVALID;
                __atomic_fetch_or(&mb->host_ready_bitmap[m >> 6],
                                  (1ULL << (m & 63u)), __ATOMIC_RELEASE);
                gs->fallback_cnt++;
                continue;
            }

            /* Mock Adreno 840v2 FITQ32 GEMM across ALL tokens t in 0..K-1 from cw[m*K + t] */
            uint32_t tok_idx[Q4_MAX_BATCH_K];
            float    tok_w[Q4_MAX_BATCH_K];
            uint32_t nt = 0u;
            for (uint32_t t = 0u; t < K; t++) {
                float w = cw[(size_t)m * K + t];
                if (w != 0.0f) {
                    if (t >= 32u) gs->saw_hi_tok_weight = 1;
                    if (t >= 64u) gs->saw_k128_tok_weight = 1;
                    tok_idx[nt] = t;
                    tok_w[nt]   = w;
                    memcpy(x_sub + (size_t)nt * 2048u, cx + (size_t)t * 2048u,
                           2048u * sizeof(float));
                    nt++;
                }
            }
            if (nt > 0u && g_buf && u_buf && y_buf && x_sub) {
                const uint32_t g_cap = ed->total_bytes - ed->gate_off;
                const uint32_t u_cap = ed->total_bytes - ed->up_off;
                const uint32_t d_cap = ed->total_bytes - ed->down_off;
                (void)q4_fitq_mat_forward_f32(NULL, eb + ed->gate_off, g_cap,
                                              512u, 2048u, x_sub, NULL, NULL, NULL,
                                              nt, 0, NULL, g_buf);
                (void)q4_fitq_mat_forward_f32(NULL, eb + ed->up_off, u_cap,
                                              512u, 2048u, x_sub, NULL, NULL, NULL,
                                              nt, 0, NULL, u_buf);
                for (uint32_t i = 0u; i < nt * 512u; i++) {
                    g_buf[i] = silu_u(g_buf[i]) * u_buf[i];
                }
                (void)q4_fitq_mat_forward_f32(NULL, eb + ed->down_off, d_cap,
                                              2048u, 512u, g_buf, NULL, NULL, NULL,
                                              nt, 0, NULL, y_buf);
                for (uint32_t i = 0u; i < nt; i++) {
                    const float *src = y_buf + (size_t)i * 2048u;
                    float       *dst = cy + (size_t)tok_idx[i] * 2048u;
                    const float  w   = tok_w[i];
                    for (uint32_t d = 0u; d < 2048u; d++) dst[d] += w * src[d];
                }
            }
            mb->entries[m].assigned_slot = Q4_SLOT_INVALID;
            __atomic_fetch_or(&mb->host_offload_bitmap[m >> 6],
                              (1ULL << (m & 63u)), __ATOMIC_RELEASE);
            gs->offloaded_cnt++;
        }
        __atomic_store_n(&mb->host_ack_seq, cur, __ATOMIC_RELEASE);
    }
    free(g_buf); free(u_buf); free(y_buf); free(x_sub);
    return NULL;
}

static int run_arm27a_unit(void) {
    printf("\n=== [UNIT-27A] Wave-10 V5 Tri-Silicon K=64 T2 dma40 FITQ32 GPU Peel + Decode Guard ===\n");
    int fails = 0;
    uint32_t rng = 0x27A02026u;

    const uint32_t K = 64u;
    const uint32_t n_exp_syn = 24u; /* 0..7 = Tier-1, 8..23 = Tier-2 EXT_VA40 (20..23 dynamic) */
    const uint32_t t2_first  = 8u;
    const uint32_t gu_stride = 532480u;
    const uint32_t dn_stride = 532480u;
    const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;

    uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)n_exp_syn * exp_stride);
    size_t cache_bytes = 128u + 256u * sizeof(uint32_t) + 128u + n_exp_syn * sizeof(q4_exp_slot_t);
    cache_bytes = (cache_bytes + 4095u) & ~4095u;
    uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);
    float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
    float *w_sh_g   = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_sh_u   = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_sh_d   = (float *)calloc(2048u * 512u, sizeof(float));
    float *w_sh_sg  = (float *)calloc(2048u, sizeof(float));
    float *x_in     = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
    float *y_solo   = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
    float *y_gpu    = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
    float *cx_buf   = (float *)aligned_alloc(128u, ((size_t)K * 2048u + 256u * K) * sizeof(float));
    float *cy_buf   = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
    if (!exp_pool || !cache_mem || !w_router || !w_sh_g || !w_sh_u || !w_sh_d || !w_sh_sg ||
        !x_in || !y_solo || !y_gpu || !cx_buf || !cy_buf) {
        printf("  [FAIL] Arm 27a OOM\n");
        return 1;
    }
    memset(cache_mem, 0, cache_bytes);

    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
    hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = 8u;
    hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u;
    hdr.rms_norm_eps = 1e-6f;

    q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
    ch->magic               = 0x43584534u;
    ch->version             = Q4_IPC_ABI_VERSION;
    ch->max_slots           = n_exp_syn;
    ch->n_pinned_slots      = 20u; /* 0..19 pinned, 20..23 dynamic READY (tests ref_count unpin!) */
    ch->n_layers_indexed    = 1u;
    ch->n_experts_per_layer = 256u;
    ch->lookup_table_off    = 128u;
    ch->slots_off           = 128u + 256u * sizeof(uint32_t);
    uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
    q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
    for (uint32_t e = 0u; e < 256u; e++) lut[e] = Q4_SLOT_INVALID;

    for (uint32_t e = 0u; e < n_exp_syn; e++) {
        uint8_t *eb = exp_pool + (size_t)e * exp_stride;
        uint16_t cid = (uint16_t)(e & 3u); /* Full mix: T2, T2P5, T3, T4 */
        uint16_t qtf = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cid);
        uint32_t r_g = rng, r_u = rng + 0x1357u;
        fill_syn_fitq_mat(eb,                 gu_stride, cid, 512u, 2048u, 512u, 1u,   &r_g);
        fill_syn_fitq_mat(eb + gu_stride,     gu_stride, cid, 512u, 2048u, 512u, 1u,   &r_u);
        fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cid, 2048u, 512u, 512u, 128u, &rng);
        rng = r_u + 0x2468u;
        const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
        const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
        memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);

        edir[e].total_bytes = exp_stride;
        edir[e].gate_off    = 0u;             edir[e].gate_bytes = gu_stride;
        edir[e].up_off      = gu_stride;      edir[e].up_bytes   = gu_stride;
        edir[e].down_off    = 2u * gu_stride; edir[e].down_bytes = dn_stride;
        edir[e].gate_qtype  = edir[e].up_qtype = edir[e].down_qtype = qtf;
        edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;

        lut[e]              = e;
        slots[e].packed_key = q4_pack_expert_key(0u, (uint16_t)e);
        slots[e].state      = (e < 20u) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
        slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
        slots[e].region_id  = (e < t2_first) ? 1u : 2u; /* 1=Tier-1, 2=Tier-2 EXT_VA40 */
        slots[e].byte_size  = exp_stride;
    }

    /* Route K=64 tokens across ALL 24 experts so every expert has nt >= 4..64 including t >= 32! */
    for (uint32_t e = 0u; e < 256u; e++) {
        for (uint32_t d = 0u; d < 24u; d++) {
            if (e < n_exp_syn) {
                uint32_t dist = (e + n_exp_syn - d) % n_exp_syn;
                w_router[(size_t)e * 2048u + d] = (dist < 8u) ? (12.0f - 0.3f * (float)dist) : -2.0f;
            } else {
                w_router[(size_t)e * 2048u + d] = -10.0f;
            }
        }
    }
    for (uint32_t i = 0u; i < 2048u; i++) w_sh_sg[i] = 0.01f;
    for (uint32_t i = 0u; i < 512u * 2048u; i += 23u) {
        rng = rng * 1664525u + 1013904223u;
        float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        w_sh_g[i] = v; w_sh_u[i] = v; w_sh_d[i] = v;
    }
    for (uint32_t t = 0u; t < K; t++) {
        for (uint32_t d = 0u; d < 2048u; d++) {
            rng = rng * 1664525u + 1013904223u;
            x_in[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        uint32_t hot = t % n_exp_syn;
        for (uint32_t d = 0u; d < 24u; d++) {
            x_in[(size_t)t * 2048u + d] = (d == hot) ? 2.0f : 0.0f;
        }
    }

    q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
    memset(rgns, 0, sizeof(rgns));
    rgns[0].dsp_vaddr = (uint64_t)(uintptr_t)cache_mem;
    rgns[0].size_bytes = cache_bytes;
    rgns[0].kind = Q4_RGN_EXP_SLOT_TABLE;
    rgns[0].flags = Q4_RGN_FLAG_VALID;
    rgns[1].dsp_vaddr = (uint64_t)(uintptr_t)exp_pool;
    rgns[1].size_bytes = (size_t)t2_first * exp_stride;
    rgns[1].kind = Q4_RGN_EXPERT_CACHE;
    rgns[1].flags = Q4_RGN_FLAG_VALID;
    rgns[2].dsp_vaddr = (uint64_t)(uintptr_t)(exp_pool + (size_t)t2_first * exp_stride);
    rgns[2].size_bytes = (size_t)(n_exp_syn - t2_first) * exp_stride;
    rgns[2].kind = Q4_RGN_EXPERT_CACHE;
    rgns[2].flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40;

    q4_miss_mailbox_t mb;
    memset(&mb, 0, sizeof(mb));
    mb.cpu_x_moe_dsp_vaddr = (uint64_t)(uintptr_t)cx_buf;
    mb.cpu_y_out_dsp_vaddr = (uint64_t)(uintptr_t)cy_buf;

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    q4_engine_init(&ctx, NULL, rgns, &st, &mb, K);
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_router, .k_cols = 2048u, .n_rows = 256u,
        .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_sh_g, .k_cols = 2048u, .n_rows = 512u,
        .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_sh_u, .k_cols = 2048u, .n_rows = 512u,
        .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_sh_d, .k_cols = 512u, .n_rows = 2048u,
        .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_sh_sg, .k_cols = 2048u, .n_rows = 1u,
        .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };

    /* 1. Solo DSP baseline (prefill_gpu_pct = 0): zero mailbox traffic */
    q4_prof_t prof_solo; memset(&prof_solo, 0, sizeof(prof_solo));
    ctx.moe_accel_mask      = Q4_ACCEL_GPU_PREFILL_MOE;
    ctx.moe_prefill_gpu_pct = 0u;
    int rc_solo = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_solo, &prof_solo);

    /* 2. Wave-10 K=64 GPU Peel (prefill_gpu_pct = 45 -> target = (24*45)/100 = 10 peeled T2!) */
    arm27a_gpu_srv_t srv;
    memset(&srv, 0, sizeof(srv));
    srv.mb           = &mb;
    srv.exp_pool     = exp_pool;
    srv.exp_stride   = exp_stride;
    srv.edir         = edir;
    srv.t2_first_eid = t2_first;

    pthread_t th;
    pthread_create(&th, NULL, arm27a_gpu_host_thread, &srv);
    q4_prof_t prof_gpu; memset(&prof_gpu, 0, sizeof(prof_gpu));
    ctx.moe_accel_mask      = Q4_ACCEL_GPU_PREFILL_MOE;
    ctx.moe_prefill_gpu_pct = 45u;
    int rc_gpu = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_gpu, &prof_gpu);
    __atomic_store_n(&srv.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th, NULL);

    int refcnt_ok = 1;
    for (uint32_t e = 0u; e < n_exp_syn; e++) {
        if (__atomic_load_n(&slots[e].ref_count, __ATOMIC_ACQUIRE) != 0u) refcnt_ok = 0;
    }
    cmp_stat_t cs = cmp_f32(y_gpu, y_solo, K * 2048u);
    int peel_ok = (rc_solo == Q4_OK && rc_gpu == Q4_OK &&
                   prof_solo.exp_hits == n_exp_syn && prof_solo.exp_sme_offloaded == 0u &&
                   srv.n_waves == 1u && srv.peeled_cnt == 10u &&
                   srv.offloaded_cnt == 9u && srv.fallback_cnt == 1u &&
                   srv.saw_prefill_gpu_flag && !srv.saw_bad_tier1 &&
                   !srv.saw_bad_batch_k && srv.saw_hi_tok_weight &&
                   prof_gpu.exp_hits == (n_exp_syn - 10u) &&
                   prof_gpu.exp_misses == 0u &&
                   prof_gpu.exp_sme_offloaded == 9u &&
                   refcnt_ok && cs.max_abs <= 1e-5f && cs.cos_sim >= 0.9999999);
    printf("  [%s] Arm27a K=64 T2 FITQ32 GPU Peel (pct=45%%)  waves=%u peeled=%u off=%u fb=%u hits=%u max_abs=%.3e cos=%.8f ref_ok=%d\n",
           peel_ok ? "PASS" : "FAIL", srv.n_waves, srv.peeled_cnt, srv.offloaded_cnt,
           srv.fallback_cnt, prof_gpu.exp_hits, cs.max_abs, cs.cos_sim, refcnt_ok);
    if (!peel_ok) fails++;

    /* 3. Strict decode guard: K = 1, 4, 8 MUST NEVER peel even with flag + pct=50! */
    const uint32_t dec_ks[3] = { 1u, 4u, 8u };
    int guard_ok = 1;
    float guard_max_err = 0.0f;
    const uint64_t seq_before = mb.dsp_req_seq;
    for (uint32_t ki = 0u; ki < 3u; ki++) {
        const uint32_t kd = dec_ks[ki];
        q4_prof_t p0, p1;
        memset(&p0, 0, sizeof(p0));
        memset(&p1, 0, sizeof(p1));
        ctx.moe_accel_mask = 0u; ctx.moe_prefill_gpu_pct = 0u;
        int r0 = q4_moe_layer_forward(&ctx, 0u, x_in, kd, 0u, y_solo, &p0);
        ctx.moe_accel_mask = Q4_ACCEL_GPU_PREFILL_MOE; ctx.moe_prefill_gpu_pct = 50u;
        int r1 = q4_moe_layer_forward(&ctx, 0u, x_in, kd, 0u, y_gpu, &p1);
        cmp_stat_t cd = cmp_f32(y_gpu, y_solo, kd * 2048u);
        if (cd.max_abs > guard_max_err) guard_max_err = cd.max_abs;
        if (r0 != Q4_OK || r1 != Q4_OK || mb.dsp_req_seq != seq_before ||
            p1.exp_sme_offloaded != 0u || cd.max_abs != 0.0f) {
            guard_ok = 0;
        }
    }
    printf("  [%s] Arm27a Strict Decode Guard (K=1,4,8, pct=50%%) mb_posts=%llu max_abs=%.3e\n",
           guard_ok ? "PASS" : "FAIL",
           (unsigned long long)(mb.dsp_req_seq - seq_before), guard_max_err);
    if (!guard_ok) fails++;

    /* 4. Offset-247 disambiguation check: Q4_ACCEL_GPU_PREFILL_MOE vs Q4LP loop_mode! */
    {
        q4_cmd_t c_gpu; memset(&c_gpu, 0, sizeof(c_gpu));
        c_gpu.accel_mask = Q4_ACCEL_GPU_PREFILL_MOE;
        c_gpu.prefill_gpu_pct = 45u;
        q4_cmd_t c_gpu2; memset(&c_gpu2, 0, sizeof(c_gpu2));
        c_gpu2.accel_mask = Q4_ACCEL_GPU_PREFILL_MOE;
        c_gpu2.prefill_gpu_pct = 2u; /* would collide with Q4_LOOP_T2 if not disambiguated! */
        q4_cmd_t c_lp; memset(&c_lp, 0, sizeof(c_lp));
        q4_cmd_set_loop_mode(&c_lp, Q4_LOOP_T2, 1u);
        int dis_ok = (q4_cmd_get_loop_mode(&c_gpu)  == Q4_LOOP_OFF &&
                      q4_cmd_get_loop_flags(&c_gpu) == 0u &&
                      q4_cmd_get_loop_mode(&c_gpu2) == Q4_LOOP_OFF &&
                      q4_cmd_get_loop_mode(&c_lp)   == Q4_LOOP_T2 &&
                      q4_cmd_get_loop_flags(&c_lp)  == 1u);
        printf("  [%s] Arm27a Offset-247 Disambiguation (GPU pct=45,2 vs Q4LP T2) ok=%d\n",
               dis_ok ? "PASS" : "FAIL", dis_ok);
        if (!dis_ok) fails++;
    }

    ctx.moe_accel_mask = 0u;
    ctx.moe_prefill_gpu_pct = 0u;
    q4_engine_destroy(&ctx);
    free(exp_pool); free(cache_mem);
    free(w_router); free(w_sh_g); free(w_sh_u); free(w_sh_d); free(w_sh_sg);
    free(x_in); free(y_solo); free(y_gpu); free(cx_buf); free(cy_buf);
    return fails;
}

/* ---- Arm 27b: Zero-ABI rem==3 -> pad-to-k4 FITQ32 Bit-Exactness & OOB Guard (nt=3,7,11) ---- */
static int run_arm27b_pad3to4_unit(void) {
    printf("\n=== [UNIT-27B] Arm 27b FITQ32 rem==3->pad-to-k4 Bit-Exact & OOB Canary (nt=3,7,11) ===\n");
    int fails = 0;
    uint32_t rng = 0x27B02026u;
    const uint32_t gu_stride = 532480u;
    const uint32_t dn_stride = 532480u;
    const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
    const uint32_t max_nt = 11u;

    /* 1. Direct q4_fitq_mat_forward_f32 (!preq_x + preq_x) & q4_fitq_gate_up_forward_f32
     *    across ALL 4 codes {t2, t2p5, t3, t4} and nt in {3, 7, 11} with trailing canaries! */
    {
        uint8_t *wg = (uint8_t *)aligned_alloc(128u, gu_stride);
        uint8_t *wu = (uint8_t *)aligned_alloc(128u, gu_stride);
        uint8_t *wd = (uint8_t *)aligned_alloc(128u, dn_stride);
        float   *xf = (float   *)aligned_alloc(128u, (size_t)max_nt * 2048u * sizeof(float));
        int8_t  *xq = (int8_t  *)aligned_alloc(128u, (size_t)max_nt * 2048u);
        float   *xsc = (float  *)aligned_alloc(128u, (size_t)max_nt * sizeof(float));
        int32_t *xsm = (int32_t*)aligned_alloc(128u, (size_t)max_nt * sizeof(int32_t));
        float   *g_fast = (float *)aligned_alloc(128u, (size_t)(max_nt + 1u) * 512u * sizeof(float));
        float   *u_fast = (float *)aligned_alloc(128u, (size_t)(max_nt + 1u) * 512u * sizeof(float));
        float   *g_ref  = (float *)aligned_alloc(128u, (size_t)(max_nt + 1u) * 512u * sizeof(float));
        float   *u_ref  = (float *)aligned_alloc(128u, (size_t)(max_nt + 1u) * 512u * sizeof(float));
        float   *y_fast = (float *)aligned_alloc(128u, (size_t)(max_nt + 1u) * 2048u * sizeof(float));
        float   *y_ref  = (float *)aligned_alloc(128u, (size_t)(max_nt + 1u) * 2048u * sizeof(float));
        float   *y_preq = (float *)aligned_alloc(128u, (size_t)(max_nt + 1u) * 2048u * sizeof(float));
        int8_t  *dq     = (int8_t*)aligned_alloc(128u, (size_t)max_nt * 512u);
        float   *dsc    = (float *)aligned_alloc(128u, (size_t)max_nt * sizeof(float));
        int32_t *dsm    = (int32_t*)aligned_alloc(128u, (size_t)max_nt * sizeof(int32_t));
        if (!wg || !wu || !wd || !xf || !xq || !xsc || !xsm || !g_fast || !u_fast || !g_ref ||
            !u_ref || !y_fast || !y_ref || !y_preq || !dq || !dsc || !dsm) {
            printf("  [FAIL] Arm 27b direct OOM\n");
            return 1;
        }
        for (uint32_t i = 0u; i < max_nt * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u;
            xf[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            xq[i] = (int8_t)((int32_t)((rng >> 24) % 251u) - 125);
        }
        for (uint32_t t = 0u; t < max_nt; t++) {
            int32_t s = 0;
            for (uint32_t d = 0u; d < 2048u; d++) s += (int32_t)xq[t * 2048u + d];
            xsc[t] = 0.01f + 0.002f * (float)t;
            xsm[t] = s;
        }
        const uint32_t test_nts[3] = { 3u, 7u, 11u };
        float worst_gu = 0.0f, worst_dn = 0.0f, worst_preq = 0.0f;
        int canary_ok = 1, rc_ok = 1;
        const float CANARY = -98765.25f;
        for (uint16_t cid = 0u; cid < 4u; cid++) {
            fill_syn_fitq_mat(wg, gu_stride, cid, 512u, 2048u, 512u, 1u, &rng);
            fill_syn_fitq_mat(wu, gu_stride, cid, 512u, 2048u, 512u, 1u, &rng);
            fill_syn_fitq_mat(wd, dn_stride, cid, 2048u, 512u, 512u, 128u, &rng);
            for (uint32_t ni = 0u; ni < 3u; ni++) {
                const uint32_t nt = test_nts[ni];
                for (uint32_t i = 0u; i < 512u; i++) {
                    g_fast[nt * 512u + i] = CANARY;
                    u_fast[nt * 512u + i] = CANARY;
                }
                for (uint32_t i = 0u; i < 2048u; i++) {
                    y_fast[nt * 2048u + i] = CANARY;
                    y_preq[nt * 2048u + i] = CANARY;
                }
                int r0 = q4_fitq_gate_up_forward_f32(NULL, wg, gu_stride, wu, gu_stride, 512u, 2048u,
                                                     xq, xsc, xsm, nt, 0, NULL, g_fast, u_fast);
                int r1 = q4_fitq_gate_up_forward_f32(NULL, wg, gu_stride, wu, gu_stride, 512u, 2048u,
                                                     xq, xsc, xsm, nt, 1, NULL, g_ref, u_ref);
                if (r0 != Q4_OK || r1 != Q4_OK) rc_ok = 0;
                for (uint32_t i = 0u; i < 512u; i++) {
                    if (g_fast[nt * 512u + i] != CANARY || u_fast[nt * 512u + i] != CANARY) canary_ok = 0;
                }
                cmp_stat_t cg = cmp_f32(g_fast, g_ref, nt * 512u);
                cmp_stat_t cu = cmp_f32(u_fast, u_ref, nt * 512u);
                if (cg.max_abs > worst_gu) worst_gu = cg.max_abs;
                if (cu.max_abs > worst_gu) worst_gu = cu.max_abs;

                /* Down !preq_x (float input) */
                int r2 = q4_fitq_mat_forward_f32(NULL, wd, dn_stride, 2048u, 512u,
                                                 g_fast, NULL, NULL, NULL, nt, 0, NULL, y_fast);
                int r3 = q4_fitq_mat_forward_f32(NULL, wd, dn_stride, 2048u, 512u,
                                                 g_fast, NULL, NULL, NULL, nt, 1, NULL, y_ref);
                if (r2 != Q4_OK || r3 != Q4_OK) rc_ok = 0;
                for (uint32_t i = 0u; i < 2048u; i++) {
                    if (y_fast[nt * 2048u + i] != CANARY) canary_ok = 0;
                }
                cmp_stat_t cd = cmp_f32(y_fast, y_ref, nt * 2048u);
                if (cd.max_abs > worst_dn) worst_dn = cd.max_abs;

                /* Down preq_x != NULL (exact nt-sized prequant input!) */
                for (uint32_t t = 0u; t < nt; t++) {
                    int32_t s = 0;
                    for (uint32_t d = 0u; d < 512u; d++) {
                        dq[t * 512u + d] = (int8_t)((int32_t)((t * 37u + d * 13u) % 241u) - 120);
                        s += (int32_t)dq[t * 512u + d];
                    }
                    dsc[t] = 0.015f + 0.001f * (float)t;
                    dsm[t] = s;
                }
                int r4 = q4_fitq_mat_forward_f32(NULL, wd, dn_stride, 2048u, 512u,
                                                 NULL, dq, dsc, dsm, nt, 0, NULL, y_preq);
                int r5 = q4_fitq_mat_forward_f32(NULL, wd, dn_stride, 2048u, 512u,
                                                 NULL, dq, dsc, dsm, nt, 1, NULL, y_ref);
                if (r4 != Q4_OK || r5 != Q4_OK) rc_ok = 0;
                for (uint32_t i = 0u; i < 2048u; i++) {
                    if (y_preq[nt * 2048u + i] != CANARY) canary_ok = 0;
                }
                cmp_stat_t cp = cmp_f32(y_preq, y_ref, nt * 2048u);
                if (cp.max_abs > worst_preq) worst_preq = cp.max_abs;
            }
        }
        int ok1 = (rc_ok && canary_ok && worst_gu == 0.0f && worst_dn == 0.0f && worst_preq == 0.0f);
        printf("  [%s] Arm27b Direct FITQ32 4-Code pad3->4 (nt=3,7,11): gu=%.2e dn=%.2e preq=%.2e canary=%d\n",
               ok1 ? "PASS" : "FAIL", worst_gu, worst_dn, worst_preq, canary_ok);
        if (!ok1) fails++;
        free(wg); free(wu); free(wd); free(xf); free(xq); free(xsc); free(xsm);
        free(g_fast); free(u_fast); free(g_ref); free(u_ref);
        free(y_fast); free(y_ref); free(y_preq); free(dq); free(dsc); free(dsm);
    }

    /* 2. Full moe_run_fitq_hit_pipe (q4_moe_layer_forward) at K=11 hitting exact nt=3, 7, 11
     *    across all 4 codes {t2, t2p5, t3, t4} vs Q4_STEP_FLAG_REF_C_KERNELS (k2+k1 ref)! */
    {
        const uint32_t K = 11u;
        const uint32_t n_exp_syn = 12u;
        uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)n_exp_syn * exp_stride);
        size_t cache_bytes = (128u + 256u * sizeof(uint32_t) + 128u + n_exp_syn * sizeof(q4_exp_slot_t) + 4095u) & ~4095u;
        uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);
        float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
        float *x_in     = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *y_fast   = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *y_ref    = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        if (!exp_pool || !cache_mem || !w_router || !x_in || !y_fast || !y_ref) {
            printf("  [FAIL] Arm 27b MoE OOM\n");
            return 1;
        }
        memset(cache_mem, 0, cache_bytes);
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = 8u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.rms_norm_eps = 1e-6f;

        q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
        ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
        ch->max_slots = n_exp_syn; ch->n_pinned_slots = n_exp_syn;
        ch->n_layers_indexed = 1u; ch->n_experts_per_layer = 256u;
        ch->lookup_table_off = 128u; ch->slots_off = 128u + 256u * sizeof(uint32_t);
        uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
        q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
        for (uint32_t e = 0u; e < 256u; e++) lut[e] = Q4_SLOT_INVALID;

        for (uint32_t e = 0u; e < n_exp_syn; e++) {
            uint8_t *eb = exp_pool + (size_t)e * exp_stride;
            uint16_t cid = (uint16_t)(e & 3u);
            uint16_t qtf = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cid);
            fill_syn_fitq_mat(eb,                 gu_stride, cid, 512u, 2048u, 512u, 1u, &rng);
            fill_syn_fitq_mat(eb + gu_stride,     gu_stride, cid, 512u, 2048u, 512u, 1u, &rng);
            fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cid, 2048u, 512u, 512u, 128u, &rng);
            const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
            const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
            memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
            edir[e].total_bytes = exp_stride;
            edir[e].gate_off = 0u;             edir[e].gate_bytes = gu_stride;
            edir[e].up_off   = gu_stride;      edir[e].up_bytes   = gu_stride;
            edir[e].down_off = 2u * gu_stride; edir[e].down_bytes = dn_stride;
            edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = qtf;
            edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
            lut[e] = e;
            slots[e].packed_key = e;
            slots[e].state = Q4_SLOT_PINNED;
            slots[e].dsp_vaddr = (uint64_t)(uintptr_t)eb;
            slots[e].byte_size = exp_stride;
        }
        /* Route: e=0..3 hit ALL 11 tokens (nt=11!), e=4..7 hit tokens 0..6 (nt=7!),
         * e=8..11 hit tokens 7..10 (nt=4) or for t in {0,1,2} -> craft exact nt=11, 7, 3! */
        for (uint32_t e = 0u; e < 256u; e++) {
            for (uint32_t d = 0u; d < 11u; d++) w_router[(size_t)e * 2048u + d] = -10.0f;
        }
        for (uint32_t t = 0u; t < K; t++) {
            for (uint32_t d = 0u; d < 2048u; d++) {
                rng = rng * 1664525u + 1013904223u;
                x_in[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            for (uint32_t d = 0u; d < 11u; d++) x_in[(size_t)t * 2048u + d] = (d == t) ? 2.0f : 0.0f;
            /* Experts 0..3: all 11 tokens (nt=11, 4 codes!) */
            for (uint32_t e = 0u; e < 4u; e++) w_router[(size_t)e * 2048u + t] = 15.0f - 0.1f * (float)e;
            /* Experts 4..7: tokens 0..6 (nt=7, 4 codes!) */
            if (t < 7u) {
                for (uint32_t e = 4u; e < 8u; e++) w_router[(size_t)e * 2048u + t] = 12.0f - 0.1f * (float)e;
            }
            /* Experts 8..11: tokens 8..10 (nt=3, 4 codes!) + token 7 uses e=4..7 so e=4..7 gets nt=8?
             * Keep token 7 on e=8..11 only if we want nt=4; to get exact nt=3 on e=8..11 AND nt=7 on e=4..7,
             * route token 7 to e=8..11? Wait: 7..10 is 4 toks; let t in {0..6} hit e=4..7 (nt=7),
             * t in {7..9} hit e=8..11 (nt=3!), and t==10 hit e=0..3 + e=4,5,6,7? No, let K=10 or add e=12?
             * Better: K=11, route t=0..6 -> e=4..7 (nt=7), t=7..9 -> e=8..11 (nt=3), t=10 -> e=8..11? No,
             * test K=11 (e=0..3 nt=11), K=7 (e=0..3 nt=7), K=3 (e=0..3 nt=3) in 3 clean passes! */
            if (t >= 7u && t < 10u) {
                for (uint32_t e = 8u; e < 12u; e++) w_router[(size_t)e * 2048u + t] = 12.0f - 0.1f * (float)e;
            } else if (t == 10u) {
                for (uint32_t e = 4u; e < 8u; e++) w_router[(size_t)e * 2048u + t] = 12.0f - 0.1f * (float)e;
            }
        }
        /* So across K=11: e=0..3 get nt=11 (t2/t2p5/t3/t4), e=8..11 get nt=3 (t2/t2p5/t3/t4),
         * AND a second call with K=7 gives e=0..3 & e=4..7 exact nt=7 (all 4 codes)! */
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;
        st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, K);
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
            .data = (const uint8_t *)w_router, .k_cols = 2048u, .n_rows = 256u,
            .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
        };
        const uint32_t ks[3] = { 3u, 7u, 11u };
        float worst_moe = 0.0f;
        int moe_ok = 1;
        for (uint32_t ki = 0u; ki < 3u; ki++) {
            uint32_t kk = ks[ki];
            int rf = q4_moe_layer_forward(&ctx, 0u, x_in, kk, 0u, y_fast, NULL);
            int rr = q4_moe_layer_forward(&ctx, 0u, x_in, kk, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
            cmp_stat_t cm = cmp_f32(y_fast, y_ref, kk * 2048u);
            if (cm.max_abs > worst_moe) worst_moe = cm.max_abs;
            if (rf != Q4_OK || rr != Q4_OK || cm.max_abs != 0.0f) moe_ok = 0;
        }
        printf("  [%s] Arm27b MoE Sub-MK 4-Code pad3->4 (K=3,7,11, nw=%u): worst_abs=%.2e (0-ULP=%d)\n",
               moe_ok ? "PASS" : "FAIL", q4_session_n_workers(NULL), worst_moe, (worst_moe == 0.0f));
        if (!moe_ok) fails++;
        q4_engine_destroy(&ctx);
        free(exp_pool); free(cache_mem); free(w_router); free(x_in); free(y_fast); free(y_ref);
    }
    return fails;
}

/* ---- Wave-11A-2 (Arm 28a) + BS-S1: K=128 Macro-Batch, Hardened Heap, 4KVP 2-Page Evict,
 *                                     & Q4_OP_SYNC_STATE (Q4IX v1) Round-Trip Unit Suite ---- */
static int run_arm28a_k128_unit(void) {
    printf("\n=== [UNIT-28A] Wave-11A-2 K=128 Macro-Batch + Hardened Heap + 4KVP 2-Page + Q4_OP_SYNC_STATE ===\n");
    int fails = 0;
    uint32_t rng = 0x28A02026u;

    /* 1. K=128 FITQ32 GPU Peel (t in 0..127 via cw[]), y_slots aliasing (0 B extra heap!),
     *    rem==3 -> pad-to-k4 at K=127, and strict K < 16 decode guard (K=1,4,8,15)! */
    {
        const uint32_t K = 128u;
        const uint32_t n_exp_syn = 24u;
        const uint32_t t2_first  = 8u;
        const uint32_t gu_stride = 532480u;
        const uint32_t dn_stride = 532480u;
        const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;

        uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)n_exp_syn * exp_stride);
        size_t cache_bytes = (128u + 256u * sizeof(uint32_t) + 128u + n_exp_syn * sizeof(q4_exp_slot_t) + 4095u) & ~4095u;
        uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);
        float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
        float *w_sh_g   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_u   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_d   = (float *)calloc(2048u * 512u, sizeof(float));
        float *w_sh_sg  = (float *)calloc(2048u, sizeof(float));
        float *x_in     = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *y_solo   = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *y_gpu    = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *y_ref    = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *cx_buf   = (float *)aligned_alloc(128u, ((size_t)K * 2048u + 256u * K) * sizeof(float));
        float *cy_buf   = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        if (!exp_pool || !cache_mem || !w_router || !w_sh_g || !w_sh_u || !w_sh_d || !w_sh_sg ||
            !x_in || !y_solo || !y_gpu || !y_ref || !cx_buf || !cy_buf) {
            printf("  [FAIL] Arm 28a MoE OOM\n");
            return 1;
        }
        memset(cache_mem, 0, cache_bytes);
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = 8u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.rms_norm_eps = 1e-6f;

        q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
        ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
        ch->max_slots = n_exp_syn; ch->n_pinned_slots = 20u;
        ch->n_layers_indexed = 1u; ch->n_experts_per_layer = 256u;
        ch->lookup_table_off = 128u; ch->slots_off = 128u + 256u * sizeof(uint32_t);
        uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
        q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
        for (uint32_t e = 0u; e < 256u; e++) lut[e] = Q4_SLOT_INVALID;

        for (uint32_t e = 0u; e < n_exp_syn; e++) {
            uint8_t *eb = exp_pool + (size_t)e * exp_stride;
            uint16_t cid = (uint16_t)(e & 3u);
            uint16_t qtf = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cid);
            fill_syn_fitq_mat(eb,                  gu_stride, cid, 512u, 2048u, 512u, 1u, &rng);
            fill_syn_fitq_mat(eb + gu_stride,      gu_stride, cid, 512u, 2048u, 512u, 1u, &rng);
            fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cid, 2048u, 512u, 512u, 128u, &rng);
            const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
            const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
            memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
            edir[e].total_bytes = exp_stride;
            edir[e].gate_off = 0u;             edir[e].gate_bytes = gu_stride;
            edir[e].up_off   = gu_stride;      edir[e].up_bytes   = gu_stride;
            edir[e].down_off = 2u * gu_stride; edir[e].down_bytes = dn_stride;
            edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = qtf;
            edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
            lut[e] = e;
            slots[e].packed_key = q4_pack_expert_key(0u, (uint16_t)e);
            slots[e].state      = (e < 20u) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
            slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
            slots[e].region_id  = (e < t2_first) ? 1u : 2u;
            slots[e].byte_size  = exp_stride;
        }
        for (uint32_t e = 0u; e < 256u; e++) {
            for (uint32_t d = 0u; d < 24u; d++) {
                if (e < n_exp_syn) {
                    uint32_t dist = (e + n_exp_syn - d) % n_exp_syn;
                    w_router[(size_t)e * 2048u + d] = (dist < 8u) ? (12.0f - 0.3f * (float)dist) : -2.0f;
                } else {
                    w_router[(size_t)e * 2048u + d] = -10.0f;
                }
            }
        }
        for (uint32_t i = 0u; i < 2048u; i++) w_sh_sg[i] = 0.01f;
        for (uint32_t i = 0u; i < 512u * 2048u; i += 29u) {
            rng = rng * 1664525u + 1013904223u;
            float v = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
            w_sh_g[i] = v; w_sh_u[i] = v; w_sh_d[i] = v;
        }
        for (uint32_t t = 0u; t < K; t++) {
            for (uint32_t d = 0u; d < 2048u; d++) {
                rng = rng * 1664525u + 1013904223u;
                x_in[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            uint32_t hot = t % n_exp_syn;
            for (uint32_t d = 0u; d < 24u; d++) x_in[(size_t)t * 2048u + d] = (d == hot) ? 2.0f : 0.0f;
        }

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS]; memset(rgns, 0, sizeof(rgns));
        rgns[0] = (q4_mem_region_t){ .dsp_vaddr = (uint64_t)(uintptr_t)cache_mem, .size_bytes = cache_bytes, .kind = Q4_RGN_EXP_SLOT_TABLE, .flags = Q4_RGN_FLAG_VALID };
        rgns[1] = (q4_mem_region_t){ .dsp_vaddr = (uint64_t)(uintptr_t)exp_pool, .size_bytes = (size_t)t2_first * exp_stride, .kind = Q4_RGN_EXPERT_CACHE, .flags = Q4_RGN_FLAG_VALID };
        rgns[2] = (q4_mem_region_t){ .dsp_vaddr = (uint64_t)(uintptr_t)(exp_pool + (size_t)t2_first * exp_stride), .size_bytes = (size_t)(n_exp_syn - t2_first) * exp_stride, .kind = Q4_RGN_EXPERT_CACHE, .flags = Q4_RGN_FLAG_VALID | Q4_RGN_FLAG_EXT_VA40 };

        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        mb.cpu_x_moe_dsp_vaddr = (uint64_t)(uintptr_t)cx_buf;
        mb.cpu_y_out_dsp_vaddr = (uint64_t)(uintptr_t)cy_buf;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
        st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        int rc_init = q4_engine_init(&ctx, NULL, rgns, &st, &mb, K);
        int heap_caps_ok = (rc_init == Q4_OK && ctx.buf_hn_cap_k == 64u && ctx.buf_hc_u_cap_k == 16u &&
                            ctx.buf_fwht_cap_elems == (size_t)K * 4096u &&
                            ctx.buf_moe_y == ctx.buf_tmp_b + (size_t)K * 2048u &&
                            ctx.buf_qkvz_pool_elems == (size_t)K * 20480u &&
                            ctx.buf_tmp_a == ctx.buf_qkvz + (size_t)K * 12288u);
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ .data = (const uint8_t *)w_router, .k_cols = 2048u, .n_rows = 256u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
        ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ .data = (const uint8_t *)w_sh_g,   .k_cols = 2048u, .n_rows = 512u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
        ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ .data = (const uint8_t *)w_sh_u,   .k_cols = 2048u, .n_rows = 512u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
        ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ .data = (const uint8_t *)w_sh_d,   .k_cols = 512u,  .n_rows = 2048u,.qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ .data = (const uint8_t *)w_sh_sg,  .k_cols = 2048u, .n_rows = 1u,   .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };

        /* Solo K=128 + REF check (also confirms zero malloc on buf_moe_y_slots via aliasing!) */
        q4_prof_t p_solo; memset(&p_solo, 0, sizeof(p_solo));
        ctx.moe_accel_mask = Q4_ACCEL_GPU_PREFILL_MOE; ctx.moe_prefill_gpu_pct = 0u;
        int rc_solo = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_solo, &p_solo);
        int rc_ref  = q4_moe_layer_forward(&ctx, 0u, x_in, K, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
        int alias_ok = (ctx.buf_moe_y_slots == NULL && ctx.buf_moe_y_slots_bytes == 0u);
        cmp_stat_t cs_sr = cmp_f32(y_solo, y_ref, K * 2048u);

        /* Also test K=127 (exercises rem==3 pad-to-k4 inside K>64 macro-batch!) */
        int rc_127f = q4_moe_layer_forward(&ctx, 0u, x_in, 127u, 0u, y_gpu, NULL);
        int rc_127r = q4_moe_layer_forward(&ctx, 0u, x_in, 127u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
        cmp_stat_t cs_127 = cmp_f32(y_gpu, y_ref, 127u * 2048u);

        /* K=128 GPU Peel (pct=50% -> target=12 peeled T2 experts, cw[] spans ALL t in 0..127!) */
        arm27a_gpu_srv_t srv; memset(&srv, 0, sizeof(srv));
        srv.mb = &mb; srv.exp_pool = exp_pool; srv.exp_stride = exp_stride;
        srv.edir = edir; srv.t2_first_eid = t2_first; srv.expected_k = K;
        pthread_t th;
        pthread_create(&th, NULL, arm27a_gpu_host_thread, &srv);
        q4_prof_t p_gpu; memset(&p_gpu, 0, sizeof(p_gpu));
        ctx.moe_accel_mask = Q4_ACCEL_GPU_PREFILL_MOE; ctx.moe_prefill_gpu_pct = 50u;
        int rc_gpu = q4_moe_layer_forward(&ctx, 0u, x_in, K, 0u, y_gpu, &p_gpu);
        __atomic_store_n(&srv.stop, 1, __ATOMIC_RELEASE);
        pthread_join(th, NULL);

        cmp_stat_t cs_pg = cmp_f32(y_gpu, y_solo, K * 2048u);
        int peel128_ok = (heap_caps_ok && alias_ok && rc_solo == Q4_OK && rc_ref == Q4_OK &&
                          rc_127f == Q4_OK && rc_127r == Q4_OK && rc_gpu == Q4_OK &&
                          cs_sr.max_abs == 0.0f && cs_127.max_abs == 0.0f &&
                          srv.n_waves == 1u && srv.peeled_cnt == 12u &&
                          srv.offloaded_cnt == 11u && srv.fallback_cnt == 1u &&
                          srv.saw_prefill_gpu_flag && !srv.saw_bad_tier1 && !srv.saw_bad_batch_k &&
                          srv.saw_hi_tok_weight && srv.saw_k128_tok_weight &&
                          cs_pg.max_abs <= 1e-5f && cs_pg.cos_sim >= 0.9999999);
        printf("  [%s] Arm28a K=128 FITQ32 GPU Peel(50%%)+Alias+pad3to4(127): heap=%d alias=%d peeled=%u k128_w=%d k127_err=%.2e peel_err=%.2e\n",
               peel128_ok ? "PASS" : "FAIL", heap_caps_ok, alias_ok, srv.peeled_cnt,
               srv.saw_k128_tok_weight, cs_127.max_abs, cs_pg.max_abs);
        if (!peel128_ok) fails++;

        /* Strict decode guard: K=1, 4, 8, 15 MUST NEVER peel even on max_batch_k=128 ctx! */
        const uint32_t dks[4] = { 1u, 4u, 8u, 15u };
        int dg_ok = 1; float dg_err = 0.0f;
        const uint64_t seq0 = mb.dsp_req_seq;
        for (uint32_t ki = 0u; ki < 4u; ki++) {
            q4_prof_t p0, p1; memset(&p0, 0, sizeof(p0)); memset(&p1, 0, sizeof(p1));
            ctx.moe_accel_mask = 0u; ctx.moe_prefill_gpu_pct = 0u;
            int r0 = q4_moe_layer_forward(&ctx, 0u, x_in, dks[ki], 0u, y_solo, &p0);
            ctx.moe_accel_mask = Q4_ACCEL_GPU_PREFILL_MOE; ctx.moe_prefill_gpu_pct = 50u;
            int r1 = q4_moe_layer_forward(&ctx, 0u, x_in, dks[ki], 0u, y_gpu, &p1);
            cmp_stat_t cd = cmp_f32(y_gpu, y_solo, dks[ki] * 2048u);
            if (cd.max_abs > dg_err) dg_err = cd.max_abs;
            if (r0 != Q4_OK || r1 != Q4_OK || mb.dsp_req_seq != seq0 ||
                p1.exp_sme_offloaded != 0u || cd.max_abs != 0.0f) dg_ok = 0;
        }
        printf("  [%s] Arm28a Strict K<16 Decode Guard (K=1,4,8,15): mb_posts=%llu max_abs=%.2e\n",
               dg_ok ? "PASS" : "FAIL", (unsigned long long)(mb.dsp_req_seq - seq0), dg_err);
        if (!dg_ok) fails++;

        ctx.moe_accel_mask = 0u; ctx.moe_prefill_gpu_pct = 0u;
        q4_engine_destroy(&ctx);
        free(exp_pool); free(cache_mem); free(w_router); free(w_sh_g); free(w_sh_u);
        free(w_sh_d); free(w_sh_sg); free(x_in); free(y_solo); free(y_gpu); free(y_ref);
        free(cx_buf); free(cy_buf);
    }

    /* 2. K=128 Chunked mHC (buf_hn capped 64 + buf_hc_u capped 16) + K=128 GDN (4xBT32 WY)
     *    vs exact K=1 sequential reference! */
    {
        const uint32_t K = 128u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;

        const size_t gs_b = (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float);
        const size_t gc_b = (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float);
        float *gs1 = (float *)calloc(1u, gs_b), *gc1 = (float *)calloc(1u, gc_b);
        float *gs2 = (float *)calloc(1u, gs_b), *gc2 = (float *)calloc(1u, gc_b);
        float *R1  = (float *)aligned_alloc(128u, (size_t)K * 8192u * sizeof(float));
        float *R2  = (float *)aligned_alloc(128u, (size_t)K * 8192u * sizeof(float));
        float *m1  = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *m2  = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *ij1 = (float *)aligned_alloc(128u, (size_t)K * 4u * sizeof(float));
        float *ij2 = (float *)aligned_alloc(128u, (size_t)K * 4u * sizeof(float));
        float *y1  = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *y2  = (float *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float *wn  = (float *)calloc(8192u, sizeof(float));
        float *wd  = (float *)calloc(256u * 8192u, sizeof(float));
        float *wi  = (float *)calloc(4u * 8192u, sizeof(float));
        float *wu  = (float *)calloc(8192u * 256u, sizeof(float));
        float *wqkv= (float *)calloc(8192u * 2048u, sizeof(float));
        float *wz  = (float *)calloc(4096u * 2048u, sizeof(float));
        float *wba = (float *)calloc(64u * 2048u, sizeof(float));
        float *wo  = (float *)calloc(2048u * 4096u, sizeof(float));
        float *wa  = (float *)calloc(32u, sizeof(float));
        float *wdt = (float *)calloc(32u, sizeof(float));
        float *wcv = (float *)calloc(4u * 8192u, sizeof(float));
        float *wnm = (float *)calloc(128u, sizeof(float));
        if (!gs1 || !gc1 || !gs2 || !gc2 || !R1 || !R2 || !m1 || !m2 || !ij1 || !ij2 || !y1 || !y2 ||
            !wn || !wd || !wi || !wu || !wqkv || !wz || !wba || !wo || !wa || !wdt || !wcv || !wnm) {
            printf("  [FAIL] Arm 28a mHC/GDN OOM\n");
            return 1;
        }
        for (uint32_t i = 0u; i < 8192u; i++) wn[i] = 0.85f;
        for (uint32_t i = 0u; i < 128u; i++)  wnm[i] = 0.90f;
        for (uint32_t i = 0u; i < 32u; i++) { wa[i] = 0.25f; wdt[i] = -1.2f; }
        for (uint32_t i = 0u; i < 4u * 8192u; i++) wcv[i] = ((float)((int)(i & 15u) - 8)) * 0.03f;
        for (size_t i = 0u; i < (size_t)256u * 8192u; i += 17u) { rng = rng * 1664525u + 1013904223u; wd[i] = ((float)(int16_t)(rng >> 16)) * 1e-5f; wu[i] = wd[i]; }
        for (size_t i = 0u; i < (size_t)4u * 8192u; i += 5u)    { rng = rng * 1664525u + 1013904223u; wi[i] = ((float)(int16_t)(rng >> 16)) * 1e-5f; }
        for (size_t i = 0u; i < (size_t)8192u * 2048u; i += 31u){ rng = rng * 1664525u + 1013904223u; wqkv[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f; }
        for (size_t i = 0u; i < (size_t)4096u * 2048u; i += 23u){ rng = rng * 1664525u + 1013904223u; wz[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f; wo[i] = wz[i]; }
        for (size_t i = 0u; i < (size_t)64u * 2048u; i += 7u)   { rng = rng * 1664525u + 1013904223u; wba[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f; }
        for (size_t i = 0u; i < (size_t)K * 8192u; i++) {
            rng = rng * 1664525u + 1013904223u;
            R1[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        memcpy(R2, R1, (size_t)K * 8192u * sizeof(float));

        q4_state_desc_t s1, s2; memset(&s1, 0, sizeof(s1)); memset(&s2, 0, sizeof(s2));
        s1.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr; s1.gdn_s_vaddr = (uint64_t)(uintptr_t)gs1; s1.gdn_conv_vaddr = (uint64_t)(uintptr_t)gc1;
        s2.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr; s2.gdn_s_vaddr = (uint64_t)(uintptr_t)gs2; s2.gdn_conv_vaddr = (uint64_t)(uintptr_t)gc2;
        q4_engine_ctx_t c1, c2; memset(&c1, 0, sizeof(c1)); memset(&c2, 0, sizeof(c2));
        q4_engine_init(&c1, NULL, NULL, &s1, NULL, K);
        q4_engine_init(&c2, NULL, NULL, &s2, NULL, K);
        q4_tensor_desc_t td_n8 = { .n_dims = 1u, .dims = { 8192u } };
        q4_tensor_desc_t td_a32 = { .n_dims = 1u, .dims = { 32u } };
        q4_tensor_desc_t td_cv = { .n_dims = 2u, .dims = { 4u, 8192u } };
        q4_tensor_desc_t td_n128 = { .n_dims = 1u, .dims = { 128u } };
        q4_engine_ctx_t *cs_arr[2] = { &c1, &c2 };
        for (int ci = 0; ci < 2; ci++) {
            q4_tensor_view_t *lt = cs_arr[ci]->layer_t[0];
            lt[Q4_TID_HC_ATTN_NORM]   = (q4_tensor_view_t){ (const uint8_t *)wn,   &td_n8,  {0}, 8192u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_HC_ATTN_DOWN]   = (q4_tensor_view_t){ (const uint8_t *)wd,   NULL,    {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_HC_ATTN_INJECT] = (q4_tensor_view_t){ (const uint8_t *)wi,   NULL,    {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_HC_ATTN_UP]     = (q4_tensor_view_t){ (const uint8_t *)wu,   NULL,    {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ (const uint8_t *)wqkv, NULL,    {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ (const uint8_t *)wz,   NULL,    {0}, 2048u, 4096u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)wba,  NULL,    {0}, 2048u, 64u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)wa,   &td_a32, {0}, 32u,   1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)wdt,  &td_a32, {0}, 32u,   1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)wcv,  &td_cv,  {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)wnm,  &td_n128,{0}, 128u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            lt[Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ (const uint8_t *)wo,   NULL,    {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }
        /* Batch K=128 mHC + GDN */
        q4_hc_write_read_fused_ex(&c1, R1, K, NULL, NULL,
                                  &c1.layer_t[0][Q4_TID_HC_ATTN_NORM], NULL,
                                  &c1.layer_t[0][Q4_TID_HC_ATTN_DOWN],
                                  &c1.layer_t[0][Q4_TID_HC_ATTN_INJECT],
                                  &c1.layer_t[0][Q4_TID_HC_ATTN_UP],
                                  NULL, 0u, 0u, m1, ij1);
        int rc_gdn128 = q4_deltanet_layer_forward(&c1, 0u, m1, K, 0u, y1, NULL);
        /* Sequential K=1 x 128 reference */
        int rc_gdn1 = Q4_OK;
        for (uint32_t t = 0u; t < K && rc_gdn1 == Q4_OK; t++) {
            q4_hc_write_read_fused_ex(&c2, R2 + (size_t)t * 8192u, 1u, NULL, NULL,
                                      &c2.layer_t[0][Q4_TID_HC_ATTN_NORM], NULL,
                                      &c2.layer_t[0][Q4_TID_HC_ATTN_DOWN],
                                      &c2.layer_t[0][Q4_TID_HC_ATTN_INJECT],
                                      &c2.layer_t[0][Q4_TID_HC_ATTN_UP],
                                      NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS,
                                      m2 + (size_t)t * 2048u, ij2 + (size_t)t * 4u);
            rc_gdn1 = q4_deltanet_layer_forward(&c2, 0u, m2 + (size_t)t * 2048u, 1u,
                                                Q4_STEP_FLAG_REF_C_KERNELS, y2 + (size_t)t * 2048u, NULL);
        }
        cmp_stat_t cm_hc  = cmp_f32(m1, m2, K * 2048u);
        cmp_stat_t cm_ij  = cmp_f32(ij1, ij2, K * 4u);
        cmp_stat_t cm_gdn = cmp_f32(y1, y2, K * 2048u);
        int ok_mg = (rc_gdn128 == Q4_OK && rc_gdn1 == Q4_OK &&
                     cm_hc.max_abs <= 1e-5f && cm_ij.max_abs <= 1e-5f && cm_gdn.max_abs <= 1e-4f);
        printf("  [%s] Arm28a K=128 Chunked mHC + 4xBT32 GDN vs K=1: hc=%.2e inj=%.2e gdn=%.2e\n",
               ok_mg ? "PASS" : "FAIL", cm_hc.max_abs, cm_ij.max_abs, cm_gdn.max_abs);
        if (!ok_mg) fails++;

        q4_engine_destroy(&c1); q4_engine_destroy(&c2);
        free(gs1); free(gc1); free(gs2); free(gc2);
        free(R1); free(R2); free(m1); free(m2); free(ij1); free(ij2); free(y1); free(y2);
        free(wn); free(wd); free(wi); free(wu); free(wqkv); free(wz); free(wba); free(wo);
        free(wa); free(wdt); free(wcv); free(wnm);
    }

    /* 3. K=128 QSA + 4KVP 2-Page Eviction in a Single Chunk (RING_CAP=256, runway=64 => hot=192)! */
    {
        const uint32_t LOG_MAX  = 512u;
        const uint32_t RING_CAP = 256u;
        const uint32_t K = 128u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_attn_scale = 0.0625f;

        const uint32_t kv_fmt = Q4_KV_FMT_K8V4_G64;
        const uint32_t kbpt = 512u, vbpt = 256u, sbpt = 32u;
        float *w_q  = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_kv = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_o  = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_iq = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_ik = (float *)calloc(128u * 2048u, sizeof(float));
        float *wn256 = (float *)calloc(256u, sizeof(float));
        float *wn128 = (float *)calloc(128u, sizeof(float));
        float *x_all = (float *)calloc((size_t)384u * 2048u, sizeof(float));
        float *yf = (float *)calloc((size_t)K * 2048u, sizeof(float));
        float *yp = (float *)calloc((size_t)K * 2048u, sizeof(float));
        uint8_t *fk = (uint8_t *)calloc((size_t)LOG_MAX * kbpt, 1u);
        uint8_t *fv = (uint8_t *)calloc((size_t)LOG_MAX * vbpt, 1u);
        uint8_t *fs = (uint8_t *)calloc((size_t)LOG_MAX * sbpt, 1u);
        uint8_t *rk = (uint8_t *)calloc((size_t)RING_CAP * kbpt, 1u);
        uint8_t *rv = (uint8_t *)calloc((size_t)RING_CAP * vbpt, 1u);
        uint8_t *rs = (uint8_t *)calloc((size_t)RING_CAP * sbpt, 1u);
        uint8_t *gk = (uint8_t *)calloc((size_t)1024u * kbpt, 1u);
        uint8_t *gv = (uint8_t *)calloc((size_t)1024u * vbpt, 1u);
        uint8_t *gs = (uint8_t *)calloc((size_t)1024u * sbpt, 1u);
        uint8_t *sk = (uint8_t *)calloc((size_t)LOG_MAX * kbpt, 1u);
        uint8_t *sv = (uint8_t *)calloc((size_t)LOG_MAX * vbpt, 1u);
        uint8_t *ss = (uint8_t *)calloc((size_t)LOG_MAX * sbpt, 1u);
        q4_miss_mailbox_t *mb = (q4_miss_mailbox_t *)aligned_alloc(128u, sizeof(q4_miss_mailbox_t));
        if (!w_q || !w_kv || !w_o || !w_iq || !w_ik || !wn256 || !wn128 || !x_all || !yf || !yp ||
            !fk || !fv || !fs || !rk || !rv || !rs || !gk || !gv || !gs || !sk || !sv || !ss || !mb) {
            printf("  [FAIL] Arm 28a QSA/4KVP OOM\n");
            return 1;
        }
        memset(mb, 0, sizeof(*mb));
        for (uint32_t i = 0u; i < 256u; i++) wn256[i] = 0.85f;
        for (uint32_t i = 0u; i < 128u; i++) wn128[i] = 0.90f;
        for (uint32_t i = 0u; i < 512u * 2048u; i += 7u) { rng = rng * 1664525u + 1013904223u; w_kv[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f; w_iq[i] = w_kv[i]; }
        for (uint32_t i = 0u; i < 128u * 2048u; i += 5u) { rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f; }
        for (uint32_t r = 0u; r < 8192u; r++) memcpy(w_q + (size_t)r * 2048u, w_kv + (size_t)(r & 511u) * 2048u, 2048u * sizeof(float));
        for (uint32_t i = 0u; i < 2048u * 4096u; i += 19u) { rng = rng * 1664525u + 1013904223u; w_o[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f; }
        for (size_t i = 0u; i < (size_t)384u * 2048u; i++) { rng = rng * 1664525u + 1013904223u; x_all[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f); }

        q4_kv_paging_desc_t kvp; memset(&kvp, 0, sizeof(kvp));
        kvp.magic = Q4_KV_PAGING_MAGIC; kvp.version = Q4_KV_PAGING_VER;
        kvp.logical_max_ctx = LOG_MAX; kvp.ring_cap_toks = RING_CAP; kvp.verify_runway_toks = 64u;
        kvp.gather_cap_blocks = 256u;
        kvp.gather_k_vaddr = (uint64_t)(uintptr_t)gk;
        kvp.gather_v_vaddr = (uint64_t)(uintptr_t)gv;
        kvp.gather_s_vaddr = (uint64_t)(uintptr_t)gs;

        arm26a_kv_spill_t sp; memset(&sp, 0, sizeof(sp));
        sp.kv_fmt = kv_fmt; sp.ring_cap = RING_CAP; sp.kbpt = kbpt; sp.vbpt = vbpt; sp.sbpt = sbpt;
        sp.ring_k = rk; sp.ring_v = rv; sp.ring_s = rs;
        sp.gath_k = gk; sp.gath_v = gv; sp.gath_s = gs;
        sp.spill_k = sk; sp.spill_v = sv; sp.spill_s = ss; sp.max_toks = LOG_MAX;

        q4_state_desc_t st_f, st_p; memset(&st_f, 0, sizeof(st_f)); memset(&st_p, 0, sizeof(st_p));
        st_f.max_ctx_len = LOG_MAX; st_f.kv_format = kv_fmt; st_f.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st_f.qsa_k_vaddr = (uint64_t)(uintptr_t)fk; st_f.qsa_v_vaddr = (uint64_t)(uintptr_t)fv; st_f.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)fs;
        st_p.max_ctx_len = RING_CAP; st_p.kv_format = kv_fmt; st_p.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st_p.qsa_k_vaddr = (uint64_t)(uintptr_t)rk; st_p.qsa_v_vaddr = (uint64_t)(uintptr_t)rv; st_p.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)rs;
        st_p.qsa_k_idx_pending = (uint64_t)(uintptr_t)&kvp;

        q4_engine_ctx_t cf, cp; memset(&cf, 0, sizeof(cf)); memset(&cp, 0, sizeof(cp));
        q4_engine_init(&cf, NULL, NULL, &st_f, NULL, K);
        q4_engine_init(&cp, NULL, NULL, &st_p, mb,   K);
        cp.host_kv_mb_fn = cb_arm26a_kv_mb; cp.host_kv_mb_user = &sp;

        q4_tensor_desc_t td[10]; memset(td, 0, sizeof(td));
        td[3].n_dims = 1; td[3].dims[0] = 256u; td[4].n_dims = 1; td[4].dims[0] = 256u;
        td[8].n_dims = 1; td[8].dims[0] = 128u; td[9].n_dims = 1; td[9].dims[0] = 128u;
        q4_engine_ctx_t *ctxs[2] = { &cf, &cp };
        for (int ci = 0; ci < 2; ci++) {
            q4_engine_ctx_t *c = ctxs[ci];
            c->layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_q,   &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,  &td[1], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_kv,  &td[2], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)wn256, &td[3], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)wn256, &td[4], {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_o,   &td[5], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,  &td[6], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,  &td[7], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)wn128, &td[8], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)wn128, &td[9], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }
        /* Chunk 0: pos 0..127 -> 0 evicts (<= hot=192)
         * Chunk 1: pos 128..255 -> 1 evict (256 - 192 = 64 toks = 1 page)
         * Chunk 2: pos 256..383 -> +2 evicts in ONE K=128 call (total 3 pages = 192 toks evicted)! */
        double worst_cos = 1.0;
        int qsa128_ok = 1;
        uint32_t ev_after[3] = { 0u, 0u, 0u };
        for (uint32_t ch_i = 0u; ch_i < 3u; ch_i++) {
            const uint32_t pos = ch_i * K;
            int r0 = q4_qsa_layer_forward(&cf, 3u, x_all + (size_t)pos * 2048u, K, pos, NULL, 0u, yf, NULL);
            int r1 = q4_qsa_layer_forward(&cp, 3u, x_all + (size_t)pos * 2048u, K, pos, NULL, 0u, yp, NULL);
            cmp_stat_t cs = cmp_f32(yp, yf, K * 2048u);
            if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
            ev_after[ch_i] = cp.qsa_evicted_pages[0];
            if (r0 != Q4_OK || r1 != Q4_OK || cs.cos_sim < 0.99999) qsa128_ok = 0;
        }
        if (ev_after[0] != 0u || ev_after[1] != 1u || ev_after[2] != 3u || sp.evict_cnt != 3u) {
            qsa128_ok = 0;
        }
        printf("  [%s] Arm28a K=128 QSA+4KVP 2-Page Evict: evicts=[%u,%u,%u] (exp 0,1,3) cos=%.7f\n",
               qsa128_ok ? "PASS" : "FAIL", ev_after[0], ev_after[1], ev_after[2], worst_cos);
        if (!qsa128_ok) fails++;

        q4_engine_destroy(&cf); q4_engine_destroy(&cp);
        free(w_q); free(w_kv); free(w_o); free(w_iq); free(w_ik); free(wn256); free(wn128);
        free(x_all); free(yf); free(yp);
        free(fk); free(fv); free(fs); free(rk); free(rv); free(rs);
        free(gk); free(gv); free(gs); free(sk); free(sv); free(ss); free(mb);
    }

    /* 4. BS-S1 Q4_OP_SYNC_STATE (q4_engine_sync_state dir=0 Export / dir=1 Import + Q4IX v1) */
    {
        const uint32_t MAX_CTX = 256u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;

        const size_t gs_b = (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float);
        const size_t gc_b = (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float);
        const size_t pc_b = (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float);
        const size_t qk_b = (size_t)Q4_QSA_LAYERS * MAX_CTX * 512u;
        const size_t qv_b = (size_t)Q4_QSA_LAYERS * MAX_CTX * 256u;
        const size_t qs_b = (size_t)Q4_QSA_LAYERS * MAX_CTX * 32u;
        const size_t df_kv_b  = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t);
        const size_t df_tag_b = (size_t)Q4_DF_RING_SIZE * sizeof(uint64_t);
        const size_t aux_cap  = 2u * 1024u * 1024u;

        uint8_t  *gdn_s   = (uint8_t  *)calloc(1u, gs_b);
        uint8_t  *gdn_c   = (uint8_t  *)calloc(1u, gc_b);
        uint8_t  *ple_c   = (uint8_t  *)calloc(1u, pc_b);
        uint8_t  *qk      = (uint8_t  *)calloc(1u, qk_b);
        uint8_t  *qv      = (uint8_t  *)calloc(1u, qv_b);
        uint8_t  *qs      = (uint8_t  *)calloc(1u, qs_b);
        uint8_t  *df_kv   = (uint8_t  *)calloc(1u, df_kv_b);
        uint64_t *df_tags = (uint64_t *)aligned_alloc(128u, df_tag_b);
        uint8_t  *aux     = (uint8_t  *)aligned_alloc(128u, aux_cap);
        if (!gdn_s || !gdn_c || !ple_c || !qk || !qv || !qs || !df_kv || !df_tags || !aux) {
            printf("  [FAIL] Arm 28a SYNC_STATE OOM\n");
            return 1;
        }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st.max_ctx_len         = MAX_CTX;
        st.kv_format           = Q4_KV_FMT_K8V4_G64;
        st.gdn_s_vaddr         = (uint64_t)(uintptr_t)gdn_s;
        st.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gdn_c;
        st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_c;
        st.qsa_k_vaddr         = (uint64_t)(uintptr_t)qk;
        st.qsa_v_vaddr         = (uint64_t)(uintptr_t)qv;
        st.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qs;
        st.df_kv_ring_vaddr    = (uint64_t)(uintptr_t)df_kv;
        st.df_ring_tag_vaddr   = (uint64_t)(uintptr_t)df_tags;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u);

        /* Populate deterministic state across slabs + DSP heap (buf_r_mtp, df_ring_tags, qsa_idx[0..10]) */
        st.seq_len     = 25u;
        st.mtp_seq_len = 13u;
        st.df_ctx_len  = 25u;
        st.df_epoch    = 7u;
        for (size_t i = 0u; i < 4096u; i++) {
            gdn_s[i * 1024u] = (uint8_t)((i * 37u + 11u) & 0xFFu);
            if (i < 2048u) gdn_c[i * 256u] = (uint8_t)((i * 19u + 3u) & 0xFFu);
            if (i < 512u)  ple_c[i * 128u] = (uint8_t)((i * 23u + 5u) & 0xFFu);
        }
        for (uint32_t i = 0u; i < 8192u; i++) ctx.buf_r_mtp[i] = ((float)(int32_t)(i - 4096)) * 0.001f;
        for (uint32_t p = 0u; p < Q4_DF_RING_SIZE; p++) {
            ctx.df_ring_tags[p] = (p < 25u) ? (((uint64_t)st.df_epoch << 32) | (uint64_t)p) : 0ULL;
        }
        uint16_t exp_bf16_s0[7u * 128u];
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
            q4_qsa_idx_state_t *ix = &ctx.qsa_idx[s];
            const uint32_t ilen = (s < Q4_QSA_LAYERS) ? 25u : 13u;
            const uint32_t nblk = ilen >> 2;
            ix->ix_len = ilen;
            ix->ix_bf16_cap_blocks = 16u;
            ix->ix_pooled_bf16 = (uint16_t *)aligned_alloc(128u, 16u * 128u * sizeof(uint16_t));
            memset(ix->ix_pooled_bf16, 0, 16u * 128u * sizeof(uint16_t));
            for (uint32_t d = 0u; d < 128u; d++) {
                ix->ix_dead[d] = 0.01f * (float)(s + 1u) + 0.0005f * (float)d;
                ix->ix_dead_bf16[d] = q4_f32_to_bf16_bits(ix->ix_dead[d]);
                for (uint32_t k = 0u; k < 3u; k++) {
                    ix->ix_tail[k * 128u + d] = -0.02f * (float)(k + 1u) + 0.001f * (float)(s + d);
                }
            }
            for (uint32_t b = 0u; b < nblk; b++) {
                for (uint32_t d = 0u; d < 128u; d++) {
                    float fv = 0.05f * (float)(b + 1u) - 0.002f * (float)(d + s);
                    ix->ix_pooled_bf16[b * 128u + d] = q4_f32_to_bf16_bits(fv);
                }
            }
            memcpy(ix->ix_pooled_bf16 + (size_t)nblk * 128u, ix->ix_dead_bf16, 128u * sizeof(uint16_t));
            if (s == 0u) memcpy(exp_bf16_s0, ix->ix_pooled_bf16, 7u * 128u * sizeof(uint16_t));
        }

        /* Save reference copies of buf_r_mtp, df_ring_tags, and gdn_s marker bytes */
        float *ref_rmtp = (float *)malloc(8192u * sizeof(float));
        uint64_t *ref_tags = (uint64_t *)malloc(df_tag_b);
        uint8_t *bak_gdn_s = (uint8_t *)malloc(gs_b);
        memcpy(ref_rmtp, ctx.buf_r_mtp, 8192u * sizeof(float));
        memcpy(ref_tags, ctx.df_ring_tags, df_tag_b);
        memcpy(bak_gdn_s, gdn_s, gs_b);

        /* Export (dir = 0) */
        uint32_t aux_written = 0u;
        int rc_exp = q4_engine_sync_state(&ctx, 0u, aux, aux_cap, &aux_written);
        uint32_t got_magic = 0u;
        memcpy(&got_magic, aux, 4u);
        int exp_tags_ok = (memcmp(df_tags, ref_tags, df_tag_b) == 0);

        /* Scramble DSP heap state (buf_r_mtp, df_ring_tags, qsa_idx, evicted_pages) WITHOUT clearing slabs */
        memset(ctx.buf_r_mtp, 0xA5, 8192u * sizeof(float));
        memset(ctx.df_ring_tags, 0x5A, df_tag_b);
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
            ctx.qsa_idx[s].ix_len = 0u;
            memset(ctx.qsa_idx[s].ix_dead, 0, sizeof(ctx.qsa_idx[s].ix_dead));
            memset(ctx.qsa_idx[s].ix_tail, 0, sizeof(ctx.qsa_idx[s].ix_tail));
            if (ctx.qsa_idx[s].ix_pooled_bf16) {
                memset(ctx.qsa_idx[s].ix_pooled_bf16, 0, 16u * 128u * sizeof(uint16_t));
            }
            ctx.qsa_evicted_pages[s] = 99u;
        }
        ctx.gdn_s_l2_dirty = 0x3FFFFFFFu;
        ctx.gdn_s_dma_written = 0x3FFFFFFFu;

        /* Import (dir = 1) — MUST NOT memset gdn_s/gdn_conv/ple_conv and MUST restore all DSP state! */
        int rc_imp = q4_engine_sync_state(&ctx, 1u, aux, aux_written, NULL);
        int slabs_intact = (memcmp(gdn_s, bak_gdn_s, gs_b) == 0);
        int rmtp_ok = (memcmp(ctx.buf_r_mtp, ref_rmtp, 8192u * sizeof(float)) == 0);
        int imp_tags_ok = (memcmp(ctx.df_ring_tags, ref_tags, df_tag_b) == 0);
        int idx_ok = (ctx.qsa_idx[0].ix_len == 25u && ctx.qsa_idx[Q4_QSA_LAYERS].ix_len == 13u &&
                      ctx.qsa_evicted_pages[0] == 0u && ctx.qsa_evicted_pages[Q4_QSA_LAYERS] == 0u &&
                      ctx.gdn_s_l2_dirty == 0u && ctx.gdn_s_dma_written == 0u &&
                      ctx.qsa_idx[0].ix_pooled_bf16 != NULL &&
                      memcmp(ctx.qsa_idx[0].ix_pooled_bf16, exp_bf16_s0, 7u * 128u * sizeof(uint16_t)) == 0);

        /* Also test fallback df_ring_tags synthesis when df_ring_tag_vaddr == 0ULL + invalid dir */
        st.df_ring_tag_vaddr = 0ULL;
        memset(ctx.df_ring_tags, 0, df_tag_b);
        int rc_imp2 = q4_engine_sync_state(&ctx, 1u, aux, aux_written, NULL);
        int synth_tags_ok = (rc_imp2 == Q4_OK && memcmp(ctx.df_ring_tags, ref_tags, df_tag_b) == 0);
        int bad_dir_ok = (q4_engine_sync_state(&ctx, 2u, NULL, 0u, NULL) == Q4_ERR_INVALID_ARG);

        int sync_ok = (rc_exp == Q4_OK && rc_imp == Q4_OK && aux_written > 32768u &&
                       got_magic == Q4_SYNC_IDX_MAGIC && exp_tags_ok && slabs_intact &&
                       rmtp_ok && imp_tags_ok && idx_ok && synth_tags_ok && bad_dir_ok);
        printf("  [%s] BS-S1 Q4_OP_SYNC_STATE Export/Import (Q4IX v1, %u B): slabs=%d rmtp=%d tags=%d/%d idx=%d bad_dir=%d\n",
               sync_ok ? "PASS" : "FAIL", aux_written, slabs_intact, rmtp_ok,
               imp_tags_ok, synth_tags_ok, idx_ok, bad_dir_ok);
        if (!sync_ok) fails++;

        q4_engine_destroy(&ctx);
        free(ref_rmtp); free(ref_tags); free(bak_gdn_s);
        free(gdn_s); free(gdn_c); free(ple_c); free(qk); free(qv); free(qs);
        free(df_kv); free(df_tags); free(aux);
    }

    return fails;
}

static void bs2_unit_fp64_qsa_ref(const q4_state_desc_t *st, const q4_kv_paging_desc_t *kvp,
                                  uint32_t slot, const float *q_heads, const float *q_full,
                                  const float *v_center, uint32_t pos_start, uint32_t batch_k,
                                  float scale, const uint32_t *sp_pos, const uint8_t *sp_qmask,
                                  uint32_t n_sp, float *out_f32) {
    const int is_sparse = (sp_pos != NULL);
    const uint32_t n_cells = is_sparse ? n_sp : (pos_start + batch_k);
    const uint32_t stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
    const uint32_t lidx = (slot < Q4_QSA_LAYERS) ? slot : 0u;
    const uint64_t kb0 = (slot < Q4_QSA_LAYERS) ? st->qsa_k_vaddr : st->mtp_k_vaddr;
    const uint64_t vb0 = (slot < Q4_QSA_LAYERS) ? st->qsa_v_vaddr : st->mtp_v_vaddr;
    const uint64_t sb0 = (slot < Q4_QSA_LAYERS) ? st->qsa_kv_scale_vaddr : st->mtp_kv_scale_vaddr;
    const uint32_t kv_fmt = st->kv_format;

    double *k_deq = (double *)malloc((size_t)n_cells * 512u * sizeof(double));
    double *v_deq = (double *)malloc((size_t)n_cells * 512u * sizeof(double));
    if (!k_deq || !v_deq) { free(k_deq); free(v_deq); return; }

    for (uint32_t c = 0u; c < n_cells; c++) {
        uint32_t pval = is_sparse ? sp_pos[c] : c;
        uint64_t kb = kb0, vb = vb0, sb = sb0, tok_idx;
        if (kvp && (pval & Q4_KV_GATHER_TAG)) {
            uint32_t gslot = (pval & ~Q4_KV_GATHER_TAG) >> 2;
            uint32_t goff  = pval & 3u;
            kb = kvp->gather_k_vaddr;
            vb = kvp->gather_v_vaddr;
            sb = kvp->gather_s_vaddr;
            tok_idx = (uint64_t)gslot * 4ULL + (uint64_t)goff;
        } else {
            uint32_t rp = kvp ? (pval % kvp->ring_cap_toks) : pval;
            tok_idx = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)rp;
        }
        const int8_t   *kp = (const int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL);
        const uint16_t *ss = (const uint16_t *)(uintptr_t)(sb + tok_idx * 32ULL);
        for (uint32_t kh = 0u; kh < 2u; kh++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                double sk = (double)q4_f16_to_f32_bits(ss[kh * 4u + g]);
                for (uint32_t i = 0u; i < 64u; i++) {
                    uint32_t d = kh * 256u + g * 64u + i;
                    k_deq[(size_t)c * 512u + d] = (double)kp[d] * sk;
                }
            }
            if (kv_fmt == Q4_KV_FMT_K8V4_G64) {
                const uint8_t *vs = (const uint8_t *)(uintptr_t)(vb + tok_idx * 256ULL) + kh * 128u;
                for (uint32_t g = 0u; g < 4u; g++) {
                    double svh = 0.5 * (double)q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
                    for (uint32_t i = 0u; i < 32u; i++) {
                        uint8_t b = vs[g * 32u + i];
                        uint32_t d0 = kh * 256u + g * 64u + 2u * i;
                        double vc0 = v_center ? (double)v_center[d0]      : 0.0;
                        double vc1 = v_center ? (double)v_center[d0 + 1u] : 0.0;
                        v_deq[(size_t)c * 512u + d0]      = (double)(2 * (int)(b & 0x0Fu) - 15) * svh + vc0;
                        v_deq[(size_t)c * 512u + d0 + 1u] = (double)(2 * (int)(b >> 4)    - 15) * svh + vc1;
                    }
                }
            } else {
                const int8_t *vs = (const int8_t *)(uintptr_t)(vb + tok_idx * 512ULL) + kh * 256u;
                for (uint32_t g = 0u; g < 4u; g++) {
                    double sv = (double)q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
                    for (uint32_t i = 0u; i < 64u; i++) {
                        uint32_t d = kh * 256u + g * 64u + i;
                        v_deq[(size_t)c * 512u + d] = (double)vs[g * 64u + i] * sv;
                    }
                }
            }
        }
    }

    double *scores = (double *)malloc((size_t)(n_cells ? n_cells : 1u) * sizeof(double));
    for (uint32_t t = 0u; t < batch_k; t++) {
        for (uint32_t h = 0u; h < 16u; h++) {
            const uint32_t kh = h >> 3;
            const float *qh = q_heads + (size_t)t * 4096u + (size_t)h * 256u;
            const float *gh = q_full  + (size_t)t * 8192u + (size_t)h * 512u + 256u;
            float *dst = out_f32 + (size_t)t * 4096u + (size_t)h * 256u;
            double mx = -1e300;
            uint32_t n_valid = 0u;
            for (uint32_t c = 0u; c < n_cells; c++) {
                int valid = is_sparse ? ((sp_qmask[c] & (1u << t)) != 0u) : (c <= pos_start + t);
                if (!valid) { scores[c] = -1e300; continue; }
                const double *kc = k_deq + (size_t)c * 512u + (size_t)kh * 256u;
                double dot = 0.0;
                for (uint32_t d = 0u; d < 256u; d++) dot += (double)qh[d] * kc[d];
                double s = dot * (double)scale;
                scores[c] = s;
                if (s > mx) mx = s;
                n_valid++;
            }
            if (n_valid == 0u) {
                memset(dst, 0, 256u * sizeof(float));
                continue;
            }
            double lsum = 0.0;
            double acc[256];
            memset(acc, 0, sizeof(acc));
            for (uint32_t c = 0u; c < n_cells; c++) {
                if (scores[c] < -1e200) continue;
                double w = exp(scores[c] - mx);
                lsum += w;
                const double *vc = v_deq + (size_t)c * 512u + (size_t)kh * 256u;
                for (uint32_t d = 0u; d < 256u; d++) acc[d] += w * vc[d];
            }
            double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
            for (uint32_t d = 0u; d < 256u; d++) {
                double gsig = 1.0 / (1.0 + exp(-(double)gh[d]));
                dst[d] = (float)(acc[d] * inv_l * gsig);
            }
        }
    }
    free(scores);
    free(k_deq);
    free(v_deq);
}

static int run_arm29a_wave11b_unit(void) {
    printf("\n=== [UNIT-29A] Wave-11B BS-S2 8T HMX QSA FlashAttention + K=128 FWHT 0-Malloc + 8T Shared ===\n");
    int fails = 0;
    uint32_t rng = 0x29A11B01u;
    const uint32_t nw = q4_session_n_workers(NULL);

    /* 1. BS-S2 8T/6T/1T Hybrid U8xS8+FP16 HMX QSA FlashAttention Parity vs Exact FP64 Reference */
    {
        const uint32_t MAX_CTX = 2048u;
        const uint32_t RING_CAP = 512u;
        const uint32_t GATH_BLKS = 128u;
        const uint32_t MAX_K = 128u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_attn_scale = 0.0625f;

        int8_t   *kv_k   = (int8_t   *)aligned_alloc(128u, (size_t)MAX_CTX * 512u);
        uint8_t  *kv_v4  = (uint8_t  *)aligned_alloc(128u, (size_t)MAX_CTX * 256u);
        int8_t   *kv_v8  = (int8_t   *)aligned_alloc(128u, (size_t)MAX_CTX * 512u);
        uint16_t *kv_sc  = (uint16_t *)aligned_alloc(128u, (size_t)MAX_CTX * 16u * sizeof(uint16_t));
        int8_t   *gk     = (int8_t   *)aligned_alloc(128u, (size_t)GATH_BLKS * 4u * 512u);
        uint8_t  *gv4    = (uint8_t  *)aligned_alloc(128u, (size_t)GATH_BLKS * 4u * 256u);
        uint16_t *gsc    = (uint16_t *)aligned_alloc(128u, (size_t)GATH_BLKS * 4u * 16u * sizeof(uint16_t));
        float    *v_ctr  = (float    *)aligned_alloc(128u, 512u * sizeof(float));
        float    *q_h    = (float    *)aligned_alloc(128u, (size_t)MAX_K * 4096u * sizeof(float));
        float    *q_f    = (float    *)aligned_alloc(128u, (size_t)MAX_K * 8192u * sizeof(float));
        float    *o_got  = (float    *)aligned_alloc(128u, (size_t)MAX_K * 4096u * sizeof(float));
        float    *o_ref  = (float    *)aligned_alloc(128u, (size_t)MAX_K * 4096u * sizeof(float));
        if (!kv_k || !kv_v4 || !kv_v8 || !kv_sc || !gk || !gv4 || !gsc ||
            !v_ctr || !q_h || !q_f || !o_got || !o_ref) {
            printf("  [FAIL] Arm 29a BS-S2 OOM\n");
            return 1;
        }
        /* Realistic heavy-tailed Qwen4 Q/K/V + non-zero v_center + outliers */
        for (uint32_t d = 0u; d < 512u; d++) {
            rng = rng * 1664525u + 1013904223u;
            v_ctr[d] = ((float)(int16_t)(rng >> 16)) * (0.25f / 32768.0f);
        }
        for (size_t i = 0u; i < (size_t)MAX_CTX * 512u; i++) {
            rng = rng * 1664525u + 1013904223u;
            kv_k[i]  = (int8_t)((int32_t)(rng >> 24) - 128);
            rng = rng * 1664525u + 1013904223u;
            kv_v8[i] = (int8_t)((int32_t)(rng >> 24) - 128);
        }
        for (size_t i = 0u; i < (size_t)MAX_CTX * 256u; i++) {
            rng = rng * 1664525u + 1013904223u;
            kv_v4[i] = (uint8_t)(rng >> 24);
        }
        for (uint32_t c = 0u; c < MAX_CTX; c++) {
            for (uint32_t j = 0u; j < 16u; j++) {
                rng = rng * 1664525u + 1013904223u;
                float sc = 0.008f + 0.015f * ((float)(rng >> 16) / 65536.0f);
                if (j >= 8u && (c % 29u) == 0u) sc *= 2.5f;
                kv_sc[(size_t)c * 16u + j] = q4_f32_to_f16_bits(sc);
            }
        }
        memcpy(gk,  kv_k  + (size_t)512u * 512u, (size_t)GATH_BLKS * 4u * 512u);
        memcpy(gv4, kv_v4 + (size_t)512u * 256u, (size_t)GATH_BLKS * 4u * 256u);
        memcpy(gsc, kv_sc + (size_t)512u * 16u,  (size_t)GATH_BLKS * 4u * 16u * sizeof(uint16_t));
        for (size_t i = 0u; i < (size_t)MAX_K * 4096u; i++) {
            rng = rng * 1664525u + 1013904223u;
            float v = ((float)(int16_t)(rng >> 16)) * (1.8f / 32768.0f);
            if ((i & 255u) == 7u) v *= 4.0f; /* outlier channel */
            q_h[i] = v;
        }
        for (size_t i = 0u; i < (size_t)MAX_K * 8192u; i++) {
            rng = rng * 1664525u + 1013904223u;
            q_f[i] = ((float)(int16_t)(rng >> 16)) * (2.0f / 32768.0f);
        }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr    = (uint64_t)(uintptr_t)&hdr;
        st.max_ctx_len        = MAX_CTX;
        st.kv_format          = Q4_KV_FMT_K8V4_G64;
        st.qsa_k_vaddr        = (uint64_t)(uintptr_t)kv_k;
        st.qsa_v_vaddr        = (uint64_t)(uintptr_t)kv_v4;
        st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_sc;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, MAX_K);

        typedef struct {
            const char *name;
            uint32_t    pos_start;
            uint32_t    batch_k;
            uint32_t    kv_fmt;
            int         use_vc;
        } bs2_dense_case_t;
        const bs2_dense_case_t cases[5] = {
            { "causal_edge_K16",   0u,   16u, Q4_KV_FMT_K8V4_G64, 1 },
            { "odd_tail_K17",      3u,   17u, Q4_KV_FMT_K8V4_G64, 1 },
            { "dense_2000_K64", 1936u,   64u, Q4_KV_FMT_K8V4_G64, 1 },
            { "dense_2048_K128",1920u,  128u, Q4_KV_FMT_K8V4_G64, 1 },
            { "dense_I8_K32",     96u,   32u, Q4_KV_FMT_INT8_SYM, 0 },
        };
        int bs2_ok = 1;
        double worst_cos = 1.0;
        float  worst_abs = 0.0f;
        for (uint32_t ci = 0u; ci < 5u; ci++) {
            const bs2_dense_case_t *tc = &cases[ci];
            st.kv_format   = tc->kv_fmt;
            st.qsa_v_vaddr = (tc->kv_fmt == Q4_KV_FMT_K8V4_G64)
                           ? (uint64_t)(uintptr_t)kv_v4 : (uint64_t)(uintptr_t)kv_v8;
            const float *vc = tc->use_vc ? v_ctr : NULL;
            memset(o_got, 0x5A, (size_t)tc->batch_k * 4096u * sizeof(float));
            int rc = q4_qsa_bs_s2_host_verify(&ctx, 0u, q_h, q_f, vc, tc->pos_start,
                                              tc->batch_k, 0.0625f, NULL, NULL, 0u, o_got);
            bs2_unit_fp64_qsa_ref(&st, NULL, 0u, q_h, q_f, vc, tc->pos_start,
                                  tc->batch_k, 0.0625f, NULL, NULL, 0u, o_ref);
            cmp_stat_t cs = cmp_f32(o_got, o_ref, tc->batch_k * 4096u);
            uint32_t bad_fin = 0u;
            for (size_t z = 0u; z < (size_t)tc->batch_k * 4096u; z++) if (!isfinite(o_got[z])) bad_fin++;
            if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
            if (cs.max_abs > worst_abs) worst_abs = cs.max_abs;
            int cok = (rc == Q4_OK && bad_fin == 0u &&
                       cs.cos_sim >= (tc->use_vc ? 0.99999 : 0.99997) && cs.max_abs < 2e-2f);
            printf("    [%s] BS-S2 %-16s (nw=%u): cos=%.7f max_abs=%.3e\n",
                   cok ? "PASS" : "FAIL", tc->name, nw, cs.cos_sim, cs.max_abs);
            if (!cok) bs2_ok = 0;
        }

        /* Sparse union-8 + 4KVP gather + empty-tile qmask==0 stress test (700 non-mult-64 cells!) */
        {
            const uint32_t N_SP = 700u;
            uint32_t sp_pos[700];
            uint8_t  sp_mask[700];
            q4_kv_paging_desc_t kvp; memset(&kvp, 0, sizeof(kvp));
            kvp.magic = Q4_KV_PAGING_MAGIC; kvp.version = Q4_KV_PAGING_VER;
            kvp.logical_max_ctx = 4096u; kvp.ring_cap_toks = RING_CAP; kvp.verify_runway_toks = 64u;
            kvp.gather_cap_blocks = GATH_BLKS;
            kvp.gather_k_vaddr = (uint64_t)(uintptr_t)gk;
            kvp.gather_v_vaddr = (uint64_t)(uintptr_t)gv4;
            kvp.gather_s_vaddr = (uint64_t)(uintptr_t)gsc;

            st.kv_format         = Q4_KV_FMT_K8V4_G64;
            st.qsa_v_vaddr       = (uint64_t)(uintptr_t)kv_v4;
            st.max_ctx_len       = RING_CAP;
            st.qsa_k_idx_pending = (uint64_t)(uintptr_t)&kvp;
            for (uint32_t c = 0u; c < N_SP; c++) {
                if (c < 400u) {
                    /* Cold gathered 4KVP cells (slots 0..99, 4 cells/block) */
                    sp_pos[c] = Q4_KV_GATHER_TAG | c;
                } else {
                    /* Hot ring cells spanning wraparound */
                    sp_pos[c] = 100u + (c - 400u);
                }
                uint8_t m = (uint8_t)(1u | (1u << (c % 7u)) | (1u << ((c * 3u) % 8u)));
                /* Force q=7 to have ZERO valid cells in tile 0 [0..63] (tests empty-tile skip!) */
                if (c < 64u) m &= (uint8_t)~0x80u;
                sp_mask[c] = m;
            }
            memset(o_got, 0x5A, 8u * 4096u * sizeof(float));
            int rc = q4_qsa_bs_s2_host_verify(&ctx, 0u, q_h, q_f, v_ctr, 0u, 8u, 0.0625f,
                                              sp_pos, sp_mask, N_SP, o_got);
            bs2_unit_fp64_qsa_ref(&st, &kvp, 0u, q_h, q_f, v_ctr, 0u, 8u, 0.0625f,
                                  sp_pos, sp_mask, N_SP, o_ref);
            cmp_stat_t cs = cmp_f32(o_got, o_ref, 8u * 4096u);
            uint32_t bad_fin = 0u;
            for (size_t z = 0u; z < 8u * 4096u; z++) if (!isfinite(o_got[z])) bad_fin++;
            if (cs.cos_sim < worst_cos) worst_cos = cs.cos_sim;
            if (cs.max_abs > worst_abs) worst_abs = cs.max_abs;
            int sok = (rc == Q4_OK && bad_fin == 0u && cs.cos_sim >= 0.99999 && cs.max_abs < 2e-2f);
            printf("    [%s] BS-S2 %-16s (nw=%u): cos=%.7f max_abs=%.3e\n",
                   sok ? "PASS" : "FAIL", "sparse_4KVP", nw, cs.cos_sim, cs.max_abs);
            if (!sok) bs2_ok = 0;
        }

        printf("  [%s] Wave-11B BS-S2 HMX QSA FlashAttention (6 cases incl. K=16/17/64/128/I8/4KVP-sparse, nw=%u): worst_cos=%.7f worst_abs=%.3e\n",
               bs2_ok ? "PASS" : "FAIL", nw, worst_cos, worst_abs);
        if (!bs2_ok) fails++;

        q4_engine_destroy(&ctx);
        free(kv_k); free(kv_v4); free(kv_v8); free(kv_sc);
        free(gk); free(gv4); free(gsc);
        free(v_ctr); free(q_h); free(q_f); free(o_got); free(o_ref);
    }

    /* 2. K=16/64/128 buf_fwht_rot 0-Malloc & buf_moe_y Alias + FWHT-64 w_o (K=128, k_cols=4096) Parity */
    {
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;

        const uint32_t ks[3] = { 16u, 64u, 128u };
        const size_t exp_fwht[3] = { 16u * 8192u, 64u * 4096u, 128u * 4096u };
        int cap_ok = 1;
        for (int i = 0; i < 3; i++) {
            q4_engine_ctx_t c; memset(&c, 0, sizeof(c));
            int rc = q4_engine_init(&c, NULL, NULL, &st, NULL, ks[i]);
            if (rc != Q4_OK || c.buf_fwht_rot == NULL ||
                c.buf_fwht_cap_elems != exp_fwht[i] ||
                c.buf_moe_y != c.buf_tmp_b + (size_t)ks[i] * 2048u) {
                cap_ok = 0;
            }
            if (ks[i] == 128u && cap_ok) {
                /* Exercise K=128, k_cols=4096 FWHT-64 linear (worst-case w_o): fits in buf_fwht_rot! */
                float *x = (float *)aligned_alloc(128u, 128u * 4096u * sizeof(float));
                float *w = (float *)aligned_alloc(128u, 64u  * 4096u * sizeof(float));
                float *yf = (float *)aligned_alloc(128u, 128u * 64u * sizeof(float));
                float *yr = (float *)aligned_alloc(128u, 128u * 64u * sizeof(float));
                for (size_t j = 0u; j < 128u * 4096u; j++) { rng = rng * 1664525u + 1013904223u; x[j] = ((float)(int16_t)(rng >> 16)) * 1e-4f; }
                for (size_t j = 0u; j < 64u  * 4096u; j++) { rng = rng * 1664525u + 1013904223u; w[j] = ((float)(int16_t)(rng >> 16)) * 1e-4f; }
                q4_tensor_view_t tv; memset(&tv, 0, sizeof(tv));
                tv.data = (const uint8_t *)w; tv.k_cols = 4096u; tv.n_rows = 64u;
                tv.qtype = Q4_QT_F32; tv.layout_mode = Q4_LAYOUT_ROW_MAJOR;
                tv.fwht_block_size = 64u; tv.fwht_seed = 0x12345u; tv.flags = Q4_TFLAG_FWHT_SIGNS;
                q4_linear_f32(&c, &tv, x, 128u, 0u, 64u, 0u, yf, 64u);
                q4_linear_f32(&c, &tv, x, 128u, 0u, 64u, Q4_STEP_FLAG_REF_C_KERNELS, yr, 64u);
                cmp_stat_t cs = cmp_f32(yf, yr, 128u * 64u);
                if (!(cs.max_abs < 1e-5f)) cap_ok = 0;
                free(x); free(w); free(yf); free(yr);
            }
            q4_engine_destroy(&c);
        }
        printf("  [%s] Wave-11B K=16/64/128 buf_fwht_rot 0-Malloc (2.00 MiB @ K=128) + buf_moe_y Alias: ok=%d\n",
               cap_ok ? "PASS" : "FAIL", cap_ok);
        if (!cap_ok) fails++;
    }

    /* 3. 8T Parallel Shared-Expert SwiGLU + Sigmoid Gate Tail + buf_moe_y Alias (K=64 & K=128, F16 & F32 w_sg) */
    {
        const uint32_t K = 128u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
        hdr.n_experts = 1u; hdr.n_experts_used = 1u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.rms_norm_eps = 1e-6f;

        const uint32_t exp_mat_b = 512u * 2048u * (uint32_t)sizeof(float);
        const uint32_t exp_tot_b = 3u * exp_mat_b;
        const size_t   cache_b   = 128u + 128u + sizeof(q4_exp_slot_t);
        uint8_t  *exp_buf  = (uint8_t  *)aligned_alloc(128u, exp_tot_b);
        uint8_t  *cache_m  = (uint8_t  *)aligned_alloc(128u, cache_b);
        float    *w_rtr    = (float    *)aligned_alloc(128u, 2048u * sizeof(float));
        float    *w_g      = (float    *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
        float    *w_u      = (float    *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
        float    *w_d      = (float    *)aligned_alloc(128u, 2048u * 512u * sizeof(float));
        float    *w_sg32   = (float    *)aligned_alloc(128u, 2048u * sizeof(float));
        uint16_t *w_sg16   = (uint16_t *)aligned_alloc(128u, 2048u * sizeof(uint16_t));
        float    *x_in     = (float    *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float    *y_fast   = (float    *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        float    *y_ref    = (float    *)aligned_alloc(128u, (size_t)K * 2048u * sizeof(float));
        memset(cache_m, 0, cache_b);
        for (size_t i = 0u; i < 512u * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u; w_g[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f;
            rng = rng * 1664525u + 1013904223u; w_u[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f;
            rng = rng * 1664525u + 1013904223u; w_d[i] = ((float)(int16_t)(rng >> 16)) * 2e-5f;
        }
        /* Non-zero F32 routed expert exercises moe_eval_expert + aliased ctx->buf_moe_y! */
        memcpy(exp_buf,                  w_g, exp_mat_b);
        memcpy(exp_buf + exp_mat_b,      w_u, exp_mat_b);
        memcpy(exp_buf + 2u * exp_mat_b, w_d, exp_mat_b);
        for (uint32_t i = 0u; i < 2048u; i++) {
            rng = rng * 1664525u + 1013904223u;
            w_rtr[i]  = ((float)(int16_t)(rng >> 16)) * 1e-4f;
            rng = rng * 1664525u + 1013904223u;
            w_sg32[i] = ((float)(int16_t)(rng >> 16)) * 2e-4f;
            w_sg16[i] = q4_f32_to_f16_bits(w_sg32[i]);
        }
        for (size_t i = 0u; i < (size_t)K * 2048u; i++) {
            rng = rng * 1664525u + 1013904223u;
            x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        q4_expert_desc_t ed; memset(&ed, 0, sizeof(ed));
        ed.total_bytes = exp_tot_b;
        ed.gate_off = 0u;             ed.gate_bytes = exp_mat_b;
        ed.up_off   = exp_mat_b;      ed.up_bytes   = exp_mat_b;
        ed.down_off = 2u * exp_mat_b; ed.down_bytes = exp_mat_b;
        ed.gate_qtype = ed.up_qtype = ed.down_qtype = Q4_QT_F32;
        ed.layout_mode = Q4_LAYOUT_ROW_MAJOR;

        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_m;
        ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
        ch->max_slots = 1u; ch->n_pinned_slots = 1u;
        ch->n_layers_indexed = 1u; ch->n_experts_per_layer = 1u;
        ch->lookup_table_off = 128u; ch->slots_off = 256u;
        *(uint32_t *)(cache_m + ch->lookup_table_off) = 0u;
        q4_exp_slot_t *sl0 = (q4_exp_slot_t *)(cache_m + ch->slots_off);
        sl0->packed_key = q4_pack_expert_key(0u, 0u);
        sl0->state      = Q4_SLOT_PINNED;
        sl0->dsp_vaddr  = (uint64_t)(uintptr_t)exp_buf;
        sl0->byte_size  = exp_tot_b;

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr    = (uint64_t)(uintptr_t)&ed;
        st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_m;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, K);
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP]   = (q4_tensor_view_t){ .data = (const uint8_t *)w_rtr, .k_cols = 2048u, .n_rows = 1u,    .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
        ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP] = (q4_tensor_view_t){ .data = (const uint8_t *)w_g,   .k_cols = 2048u, .n_rows = 512u,  .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
        ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]   = (q4_tensor_view_t){ .data = (const uint8_t *)w_u,   .k_cols = 2048u, .n_rows = 512u,  .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
        ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP] = (q4_tensor_view_t){ .data = (const uint8_t *)w_d,   .k_cols = 512u,  .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };

        int sh_ok = 1;
        float sh_worst = 0.0f;
        const uint32_t sh_ks[2] = { 64u, 128u };
        for (int ki = 0; ki < 2; ki++) {
            for (int qt_mode = 0; qt_mode < 2; qt_mode++) {
                ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){
                    .data = (qt_mode == 0) ? (const uint8_t *)w_sg32 : (const uint8_t *)w_sg16,
                    .k_cols = 2048u, .n_rows = 1u,
                    .qtype = (qt_mode == 0) ? Q4_QT_F32 : Q4_QT_F16,
                    .layout_mode = Q4_LAYOUT_ROW_MAJOR
                };
                int rf = q4_moe_layer_forward(&ctx, 0u, x_in, sh_ks[ki], Q4_STEP_FLAG_USE_HMX, y_fast, NULL);
                int rr = q4_moe_layer_forward(&ctx, 0u, x_in, sh_ks[ki], Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);
                cmp_stat_t cs = cmp_f32(y_fast, y_ref, sh_ks[ki] * 2048u);
                if (cs.max_abs > sh_worst) sh_worst = cs.max_abs;
                if (rf != Q4_OK || rr != Q4_OK || cs.max_abs != 0.0f) sh_ok = 0;
            }
        }
        printf("  [%s] Wave-11B 8T Parallel Shared SwiGLU + w_sg + buf_moe_y Alias (K=64,128 x F32/F16, nw=%u): max_abs=%.2e\n",
               sh_ok ? "PASS" : "FAIL", nw, sh_worst);
        if (!sh_ok) fails++;

        q4_engine_destroy(&ctx);
        free(exp_buf); free(cache_m); free(w_rtr);
        free(w_g); free(w_u); free(w_d); free(w_sg32); free(w_sg16);
        free(x_in); free(y_fast); free(y_ref);
    }

    return fails;
}

int main(int argc, char **argv) {
    const char *models_dir = "/work/models";
    int use_df_q4 = 0;
    int unit_only = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dflash-q4") == 0) use_df_q4 = 1;
        else if (strcmp(argv[i], "--unit-only") == 0) unit_only = 1;
        else models_dir = argv[i];
    }

    int total_fails = run_unit_checks() + run_hybrid_offload_unit() + run_wave_prefill_unit()
                    + run_ref_vs_fast_layers_unit() + run_pillar1_moe_topk_cal_unit()
                    + run_pillar2_qsa_sparse_idx_unit() + run_pillar5_vision_vit_unit()
                    + run_arm21a_submk_unit() + run_arm21b_unit() + run_arm22a_unit()
                    + run_arm23a_unit() + run_arm23b_unit() + run_arm24a_unit()
                    + run_arm25a_unit() + run_arm26a_unit() + run_arm27a_unit() + run_arm27b_pad3to4_unit()
                    + run_arm28a_k128_unit() + run_arm29a_wave11b_unit();
    if (unit_only) {
        printf("UNIT SUMMARY: total_fails=%d\n", total_fails);
        return (total_fails == 0) ? 0 : 1;
    }

    char p_rm[512], p_eng[512], p_df[512], p_gdir[512];
    snprintf(p_rm,   sizeof(p_rm),   "%s/packed/qwen4_iq3xxs.q4rm", models_dir);
    snprintf(p_eng,  sizeof(p_eng),  "%s/packed/engram_bf16.q4e",   models_dir);
    snprintf(p_df,   sizeof(p_df),   "%s/packed/%s", models_dir,
             use_df_q4 ? "dflash2_q4.q4d" : "dflash2_q8.q4d");
    snprintf(p_gdir, sizeof(p_gdir), "%s/golden", models_dir);

    int fd_rm  = open(p_rm,  O_RDONLY);
    int fd_eng = open(p_eng, O_RDONLY);
    int fd_df  = open(p_df,  O_RDONLY);
    if (fd_rm < 0 || fd_eng < 0 || fd_df < 0) {
        fprintf(stderr, "[ERR] failed to open packed containers (%s, %s, %s)\n", p_rm, p_eng, p_df);
        return 1;
    }

    q4_rm_header_t      rm_hdr;
    q4_engram_header_t  eng_hdr;
    q4_dflash2_header_t df_hdr;
    if (pread_all(fd_rm,  &rm_hdr,  sizeof(rm_hdr),  0) != 0 ||
        pread_all(fd_eng, &eng_hdr, sizeof(eng_hdr), 0) != 0 ||
        pread_all(fd_df,  &df_hdr,  sizeof(df_hdr),  0) != 0) {
        fprintf(stderr, "[ERR] failed reading container headers\n");
        return 1;
    }

    double t_load0 = now_sec();
    printf("\nLoading resident weights (dense=%.1f MiB, lm_head=%.1f MiB, mtp_dense, df2=%.1f MiB)...\n",
           rm_hdr.dense_data_bytes / 1048576.0,
           rm_hdr.lm_head_data_bytes / 1048576.0,
           df_hdr.transformer_data_bytes / 1048576.0);

    q4_tensor_desc_t *tdir    = (q4_tensor_desc_t *)malloc((size_t)rm_hdr.tensor_count * sizeof(*tdir));
    q4_expert_desc_t *edir    = (q4_expert_desc_t *)malloc((size_t)rm_hdr.expert_count * sizeof(*edir));
    q4_tensor_desc_t *df_tdir = (q4_tensor_desc_t *)malloc((size_t)df_hdr.tensor_count * sizeof(*df_tdir));
    pread_all(fd_rm, tdir, (size_t)rm_hdr.tensor_count * sizeof(*tdir), rm_hdr.tensor_dir_off);
    pread_all(fd_rm, edir, (size_t)rm_hdr.expert_count * sizeof(*edir), rm_hdr.expert_dir_off);
    pread_all(fd_df, df_tdir, (size_t)df_hdr.tensor_count * sizeof(*df_tdir), df_hdr.tensor_dir_off);

    /* Determine exact byte span of blk.40 dense tensors (before blk.40 experts) */
    uint64_t mtp_dense_end = rm_hdr.mtp_data_off;
    for (uint64_t i = 0; i < rm_hdr.tensor_count; i++) {
        if (tdir[i].layer_id == Q4_MTP_LAYER_ID) {
            uint64_t e = tdir[i].file_offset + tdir[i].byte_size;
            if (e > mtp_dense_end) mtp_dense_end = e;
        }
    }
    uint64_t mtp_dense_bytes = mtp_dense_end - rm_hdr.mtp_data_off;

    uint8_t *dense_buf   = (uint8_t *)malloc((size_t)rm_hdr.dense_data_bytes);
    uint8_t *lm_buf      = (uint8_t *)malloc((size_t)rm_hdr.lm_head_data_bytes);
    uint8_t *mtp_d_buf   = (uint8_t *)malloc((size_t)(mtp_dense_bytes ? mtp_dense_bytes : 4096u));
    uint8_t *df_tr_buf   = (uint8_t *)malloc((size_t)df_hdr.transformer_data_bytes);
    if (!dense_buf || !lm_buf || !mtp_d_buf || !df_tr_buf) {
        fprintf(stderr, "[ERR] OOM allocating resident weights\n");
        return 1;
    }
    pread_all(fd_rm, dense_buf, (size_t)rm_hdr.dense_data_bytes, rm_hdr.dense_data_off);
    pread_all(fd_rm, lm_buf,    (size_t)rm_hdr.lm_head_data_bytes, rm_hdr.lm_head_data_off);
    if (mtp_dense_bytes) pread_all(fd_rm, mtp_d_buf, (size_t)mtp_dense_bytes, rm_hdr.mtp_data_off);
    pread_all(fd_df, df_tr_buf, (size_t)df_hdr.transformer_data_bytes, df_hdr.transformer_data_off);
    printf("Loaded in %.2fs (workers=%u)\n", now_sec() - t_load0, q4_session_n_workers(NULL));

    q4_mem_region_t regions[Q4_MAX_MEM_REGIONS];
    memset(regions, 0, sizeof(regions));
    regions[0] = (q4_mem_region_t){ .dsp_vaddr = (uint64_t)(uintptr_t)dense_buf,
        .size_bytes = rm_hdr.dense_data_bytes, .file_base_off = rm_hdr.dense_data_off,
        .kind = Q4_RGN_DENSE_TRUNK, .flags = Q4_RGN_FLAG_VALID, .region_id = 0 };
    regions[1] = (q4_mem_region_t){ .dsp_vaddr = (uint64_t)(uintptr_t)lm_buf,
        .size_bytes = rm_hdr.lm_head_data_bytes, .file_base_off = rm_hdr.lm_head_data_off,
        .kind = Q4_RGN_LM_HEAD, .flags = Q4_RGN_FLAG_VALID, .region_id = 1 };
    regions[2] = (q4_mem_region_t){ .dsp_vaddr = (uint64_t)(uintptr_t)mtp_d_buf,
        .size_bytes = mtp_dense_bytes, .file_base_off = rm_hdr.mtp_data_off,
        .kind = Q4_RGN_MTP_DENSE, .flags = Q4_RGN_FLAG_VALID, .region_id = 2 };
    regions[3] = (q4_mem_region_t){ .dsp_vaddr = (uint64_t)(uintptr_t)df_tr_buf,
        .size_bytes = df_hdr.transformer_data_bytes, .file_base_off = df_hdr.transformer_data_off,
        .kind = Q4_RGN_DFLASH2, .flags = Q4_RGN_FLAG_VALID, .region_id = 3 };

    /* Allocate state buffers (max_ctx = 64 for golden suite; FP16 KV exact vs golden) */
    const uint32_t max_ctx = 64u;
    float    *gdn_s    = (float    *)calloc((size_t)Q4_GDN_LAYERS * 32u * 128u * 128u, sizeof(float));
    float    *gdn_conv = (float    *)calloc((size_t)Q4_GDN_LAYERS * 3u * 8192u, sizeof(float));
    float    *ple_hist = (float    *)calloc((size_t)Q4_PLE_CONV_HIST * 8192u, sizeof(float));
    uint16_t *qsa_k    = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, sizeof(uint16_t));
    uint16_t *qsa_v    = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, sizeof(uint16_t));
    uint16_t *qsa_sc   = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 16u,  sizeof(uint16_t));
    uint16_t *mtp_k    = (uint16_t *)calloc((size_t)max_ctx * 512u, sizeof(uint16_t));
    uint16_t *mtp_v    = (uint16_t *)calloc((size_t)max_ctx * 512u, sizeof(uint16_t));
    uint16_t *mtp_sc   = (uint16_t *)calloc((size_t)max_ctx * 16u,  sizeof(uint16_t));
    float    *r_trunk  = (float    *)calloc((size_t)8u * 8192u, sizeof(float));
    uint16_t *df_ring  = (uint16_t *)calloc((size_t)5u * 2u * Q4_DF_RING_SIZE * 2u * 128u, sizeof(uint16_t));
    float    *df_taps  = (float    *)calloc((size_t)8u * 10240u, sizeof(float));
    float    *logits   = (float    *)malloc((size_t)7u * Q4_VOCAB_SIZE * sizeof(float));

    q4_state_desc_t state;
    memset(&state, 0, sizeof(state));
    state.gdn_s_vaddr         = (uint64_t)(uintptr_t)gdn_s;
    state.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gdn_conv;
    state.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_hist;
    state.qsa_k_vaddr         = (uint64_t)(uintptr_t)qsa_k;
    state.qsa_v_vaddr         = (uint64_t)(uintptr_t)qsa_v;
    state.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qsa_sc;
    state.mtp_k_vaddr         = (uint64_t)(uintptr_t)mtp_k;
    state.mtp_v_vaddr         = (uint64_t)(uintptr_t)mtp_v;
    state.mtp_kv_scale_vaddr  = (uint64_t)(uintptr_t)mtp_sc;
    state.r_trunk_save_vaddr  = (uint64_t)(uintptr_t)r_trunk;
    state.df_kv_ring_vaddr    = (uint64_t)(uintptr_t)df_ring;
    state.df_taps_vaddr       = (uint64_t)(uintptr_t)df_taps;
    state.max_ctx_len         = max_ctx;
    state.kv_format           = Q4_KV_FMT_FP16;
    state.rm_header_vaddr     = (uint64_t)(uintptr_t)&rm_hdr;
    state.tensor_dir_vaddr    = (uint64_t)(uintptr_t)tdir;
    state.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    state.df_header_vaddr     = (uint64_t)(uintptr_t)&df_hdr;
    state.df_tensor_dir_vaddr = (uint64_t)(uintptr_t)df_tdir;

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, regions, &state, NULL, 8u) != Q4_OK) {
        fprintf(stderr, "[ERR] q4_engine_init failed\n");
        return 1;
    }
    io_ctx_t io = { fd_rm, fd_df, &rm_hdr, &df_hdr };
    ctx.host_exp_fn   = cb_load_expert;
    ctx.host_exp_user = &io;
    ctx.host_row_fn   = cb_load_row;
    ctx.host_row_user = &io;

    /* ---- [1] Edge-zero test (all-zero embedding input, layer 0) ---- */
    printf("\n=== [1] Edge-zero layer-0 test ===\n");
    q4_engine_reset_state(&ctx);
    float zero_emb[2048]; memset(zero_emb, 0, sizeof(zero_emb));
    float zero_hc[2048], zero_dn[2048];
    q4_cmd_t zcmd; memset(&zcmd, 0, sizeof(zcmd));
    zcmd.opcode = Q4_OP_FORWARD_TRUNK;
    zcmd.batch_k = 1u; zcmd.pos_start = 0u; zcmd.layer_id = 0u;
    zcmd.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_STOP_AFTER_LAYER | Q4_STEP_FLAG_REF_C_KERNELS;
    zcmd.embd_in_vaddr = (uint64_t)(uintptr_t)zero_emb;
    ctx.dbg.point = Q4_DBG_POST_HC_ATTN; ctx.dbg.layer_id = 0u;
    ctx.dbg.buf = (uint8_t *)zero_hc; ctx.dbg.cap = sizeof(zero_hc);
    q4_engine_forward_trunk(&ctx, &zcmd, NULL);
    ctx.dbg.buf = NULL;
    q4_engine_reset_state(&ctx);
    ctx.dbg.point = Q4_DBG_POST_GDN; ctx.dbg.layer_id = 0u;
    ctx.dbg.buf = (uint8_t *)zero_dn; ctx.dbg.cap = sizeof(zero_dn);
    q4_engine_forward_trunk(&ctx, &zcmd, NULL);
    ctx.dbg.buf = NULL;
    gchk_t gedge = { p_gdir, "edge_zero", 0, 0 };
    check_golden_f32(&gedge, "l0_hc_mixed.f32", zero_hc, 2048u, 0.999999, 1e-6f);
    check_golden_f32(&gedge, "l0_deltanet_out.f32", zero_dn, 2048u, 0.999999, 1e-6f);
    total_fails += gedge.fails;

    /* ---- [2] tok1 ("The" = 760) full 40-layer golden parity ---- */
    printf("\n=== [2] tok1 (\"The\" = 760) full 40-layer parity ===\n");
    double ts0 = now_sec();
    q4_engine_reset_state(&ctx);
    uint32_t tok1 = 760u;
    uint32_t h1[3] = { Q4_TOK_ENDOFTEXT, Q4_TOK_ENDOFTEXT, tok1 };
    uint32_t pids[16];
    float ple_emb1[2048];
    ple_hash_16(&eng_hdr, h1, pids);
    ple_gather_f32(fd_eng, &eng_hdr, pids, ple_emb1);

    gchk_t g1 = { p_gdir, "tok1", 0, 0 };
    check_golden_f32(&g1, "layer1_ple_emb.f32", ple_emb1, 2048u, 0.999999, 1e-6f);
    ctx.dbg.on_tensor = on_dbg_tensor;
    ctx.dbg.user      = &g1;

    uint32_t am1 = 0u;
    q4_cmd_t cmd1; memset(&cmd1, 0, sizeof(cmd1));
    cmd1.opcode = Q4_OP_FORWARD_TRUNK;
    cmd1.batch_k = 1u; cmd1.pos_start = 0u;
    cmd1.flags = Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_HAS_PLE_EMB |
                 Q4_STEP_FLAG_CAPTURE_TAPS | Q4_STEP_FLAG_GREEDY_ARGMAX |
                 Q4_STEP_FLAG_REF_C_KERNELS;
    cmd1.tokens_vaddr     = (uint64_t)(uintptr_t)&tok1;
    cmd1.ple_emb_vaddr    = (uint64_t)(uintptr_t)ple_emb1;
    cmd1.logits_out_vaddr = (uint64_t)(uintptr_t)logits;
    cmd1.out_tokens_vaddr = (uint64_t)(uintptr_t)&am1;
    int rc = q4_engine_forward_trunk(&ctx, &cmd1, NULL);
    ctx.dbg.on_tensor = NULL;
    int t1_ok = (rc == Q4_OK && am1 == 2614u);
    printf("  [%s] tok1 argmax=%u (exp 2614 \" following\", logit=%.4f exp=12.3171) [%.2fs]\n",
           t1_ok ? "PASS" : "FAIL", am1, logits[am1], now_sec() - ts0);
    if (!t1_ok) g1.fails++;
    total_fails += g1.fails;

    /* ---- [2b] Stage-4 Q4_STEP_FLAG_LAYER_RANGE bit-exact parity (#133/#134/#135/#137) ---- */
    {
        printf("\n=== [2b] tok1 LAYER_RANGE [0,1)+[1,8)+[8,16)+[16,24)+[24,32)+[32,40) bit-exact ===\n");
        float *taps_ref = (float *)malloc(10240u * sizeof(float));
        float *logits_sl = (float *)malloc((size_t)Q4_VOCAB_SIZE * sizeof(float));
        memcpy(taps_ref, df_taps, 10240u * sizeof(float));
        memset(df_taps, 0, 10240u * sizeof(float));
        q4_engine_reset_state(&ctx);
        const uint16_t cuts[7] = { 0u, 1u, 8u, 16u, 24u, 32u, 40u };
        uint32_t am_sl = 0u;
        int src = Q4_OK;
        int mid_seq_ok = 1;
        for (int si = 0; si < 6 && src == Q4_OK; si++) {
            q4_cmd_t scmd; memset(&scmd, 0, sizeof(scmd));
            scmd.opcode      = Q4_OP_FORWARD_TRUNK;
            scmd.batch_k     = 1u;
            scmd.pos_start   = 0u;
            scmd.start_layer = cuts[si];
            scmd.end_layer   = cuts[si + 1];
            scmd.flags       = Q4_STEP_FLAG_LAYER_RANGE | Q4_STEP_FLAG_CAPTURE_TAPS |
                               Q4_STEP_FLAG_REF_C_KERNELS;
            if (cuts[si] == 0u) scmd.tokens_vaddr = (uint64_t)(uintptr_t)&tok1;
            /* Match host-runtime #137 SlackTier contract: HAS_PLE_EMB passed ONLY on slice [1,8)! */
            if (cuts[si] <= Q4_PLE_LAYER_ID && Q4_PLE_LAYER_ID < cuts[si + 1]) {
                scmd.flags |= Q4_STEP_FLAG_HAS_PLE_EMB;
                scmd.ple_emb_vaddr = (uint64_t)(uintptr_t)ple_emb1;
            }
            if (cuts[si + 1] == 40u) {
                scmd.flags |= Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                scmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits_sl;
                scmd.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_sl;
            }
            src = q4_engine_forward_trunk(&ctx, &scmd, NULL);
            if (cuts[si + 1] < 40u && state.seq_len != 0u) mid_seq_ok = 0;
        }
        /* Also test invalid range rejection */
        q4_cmd_t bad_cmd; memset(&bad_cmd, 0, sizeof(bad_cmd));
        bad_cmd.opcode = Q4_OP_FORWARD_TRUNK; bad_cmd.batch_k = 1u;
        bad_cmd.flags = Q4_STEP_FLAG_LAYER_RANGE; bad_cmd.start_layer = 20u; bad_cmd.end_layer = 20u;
        int bad_rc = q4_engine_forward_trunk(&ctx, &bad_cmd, NULL);

        int l_exact = (memcmp(logits_sl, logits, (size_t)Q4_VOCAB_SIZE * sizeof(float)) == 0);
        int t_exact = (memcmp(df_taps, taps_ref, 10240u * sizeof(float)) == 0);
        cmp_stat_t cs_l = cmp_f32(logits_sl, logits, Q4_VOCAB_SIZE);
        int ok_sl = (src == Q4_OK && bad_rc == Q4_ERR_INVALID_ARG && mid_seq_ok &&
                     state.seq_len == 1u && am_sl == am1 && l_exact && t_exact);
        printf("  [%s] LAYER_RANGE 6-slice bit_exact=%d taps_exact=%d seq=%u am=%u bad_rc=%d max_abs=%.3e\n",
               ok_sl ? "PASS" : "FAIL", l_exact, t_exact, state.seq_len, am_sl, bad_rc, cs_l.max_abs);
        if (!ok_sl) total_fails++;
        free(taps_ref);
        free(logits_sl);
    }

    /* ---- [3] seq4 ("Capital of France is" = [61445, 314, 9338, 369]) + greedy 3 ---- */
    printf("\n=== [3] seq4 (\"Capital of France is\") + greedy 3 + rollback + MTP + DFlash2 ===\n");
    ts0 = now_sec();
    q4_engine_reset_state(&ctx);
    const uint32_t seq4[4] = { 61445u, 314u, 9338u, 369u };
    float ple_seq4[4 * 2048];
    uint32_t pctx[2] = { Q4_TOK_ENDOFTEXT, Q4_TOK_ENDOFTEXT };
    for (int i = 0; i < 4; i++) {
        uint32_t hh[3] = { pctx[0], pctx[1], seq4[i] };
        ple_hash_16(&eng_hdr, hh, pids);
        ple_gather_f32(fd_eng, &eng_hdr, pids, ple_seq4 + i * 2048);
        pctx[0] = pctx[1]; pctx[1] = seq4[i];
    }

    gchk_t g4 = { p_gdir, "seq4", 0, 0 };
    ctx.dbg.on_tensor = on_dbg_tensor;
    ctx.dbg.user      = &g4;
    uint32_t am4 = 0u;
    q4_cmd_t cmd4; memset(&cmd4, 0, sizeof(cmd4));
    cmd4.opcode = Q4_OP_FORWARD_TRUNK;
    cmd4.batch_k = 4u; cmd4.pos_start = 0u;
    cmd4.flags = Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_HAS_PLE_EMB |
                 Q4_STEP_FLAG_CAPTURE_TAPS | Q4_STEP_FLAG_SAVE_R_TRUNK |
                 Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_REF_C_KERNELS;
    cmd4.tokens_vaddr     = (uint64_t)(uintptr_t)seq4;
    cmd4.ple_emb_vaddr    = (uint64_t)(uintptr_t)ple_seq4;
    cmd4.logits_out_vaddr = (uint64_t)(uintptr_t)logits;
    cmd4.out_tokens_vaddr = (uint64_t)(uintptr_t)&am4;
    rc = q4_engine_forward_trunk(&ctx, &cmd4, NULL);
    ctx.dbg.on_tensor = NULL;
    printf("  [%s] seq4 top1=%u (exp 198, logit=%.4f exp=17.0643) [%.2fs]\n",
           (rc == Q4_OK && am4 == 198u) ? "PASS" : "FAIL", am4, logits[am4], now_sec() - ts0);
    if (rc != Q4_OK || am4 != 198u) g4.fails++;

    /* Save seq4 taps & post-layer-39 R_trunk before rollback/greedy tests */
    float seq4_taps[4 * 10240];
    float seq4_r_trunk[4 * 8192];
    memcpy(seq4_taps, df_taps, sizeof(seq4_taps));
    memcpy(seq4_r_trunk, r_trunk, sizeof(seq4_r_trunk));

    /* Check dflash2_ctx_taps.f32 [4, 10240] */
    {
        gchk_t gdf = { p_gdir, "dflash2", 0, 0 };
        check_golden_f32(&gdf, "ctx_taps.f32", seq4_taps, 4u * 10240u, 0.9999, 5e-2f);
        total_fails += gdf.fails;
    }

    /* DeltaNet checkpoint save + speculative VERIFY_NOMUT + 0-byte-diff rollback! */
    printf("\n=== [4] DeltaNet checkpoint rollback (0-byte-diff) + VERIFY_NOMUT ===\n");
    size_t ckpt_sz = (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * 4u
                   + (size_t)Q4_GDN_LAYERS * 3u * 8192u * 4u
                   + (size_t)Q4_PLE_CONV_HIST * 8192u * 4u + 16u;
    void *ckpt = malloc(ckpt_sz);
    q4_deltanet_state_save(&state, ckpt);
    uint64_t hash_before = q4_deltanet_state_hash(&state);

    /* Run 2-token VERIFY_NOMUT on [198, 32] */
    uint32_t vtoks[2] = { 198u, 32u };
    float vple[2 * 2048];
    {
        uint32_t hh0[3] = { pctx[0], pctx[1], vtoks[0] };
        ple_hash_16(&eng_hdr, hh0, pids); ple_gather_f32(fd_eng, &eng_hdr, pids, vple);
        uint32_t hh1[3] = { pctx[1], vtoks[0], vtoks[1] };
        ple_hash_16(&eng_hdr, hh1, pids); ple_gather_f32(fd_eng, &eng_hdr, pids, vple + 2048);
    }
    uint32_t vam[2] = { 0u, 0u };
    q4_cmd_t vcmd; memset(&vcmd, 0, sizeof(vcmd));
    vcmd.opcode = Q4_OP_FORWARD_TRUNK;
    vcmd.batch_k = 2u; vcmd.pos_start = 4u;
    vcmd.flags = Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS |
                 Q4_STEP_FLAG_HAS_PLE_EMB | Q4_STEP_FLAG_VERIFY_NOMUT |
                 Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_REF_C_KERNELS;
    vcmd.tokens_vaddr     = (uint64_t)(uintptr_t)vtoks;
    vcmd.ple_emb_vaddr    = (uint64_t)(uintptr_t)vple;
    vcmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits;
    vcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)vam;
    q4_engine_forward_trunk(&ctx, &vcmd, NULL);
    uint64_t hash_after_nomut = q4_deltanet_state_hash(&state);
    int nm_ok = (hash_before == hash_after_nomut && state.seq_len == 4u &&
                 vam[0] == 32u && vam[1] == 13u);
    printf("  [%s] VERIFY_NOMUT state unchanged (hash 0x%016llx==0x%016llx), greedy=[198,%u,%u] (exp [198,32,13] \"\\nA.\")\n",
           nm_ok ? "PASS" : "FAIL",
           (unsigned long long)hash_before, (unsigned long long)hash_after_nomut,
           vam[0], vam[1]);
    if (!nm_ok) total_fails++;

    /* Commit n_keep=1 (token 198), save hash, restore checkpoint, verify 0-byte-diff! */
    q4_engine_commit_state(&ctx, 1u);
    uint64_t hash_commit1 = q4_deltanet_state_hash(&state);
    q4_deltanet_state_restore(&state, ckpt);
    uint64_t hash_restored = q4_deltanet_state_hash(&state);
    int rb_ok = (hash_restored == hash_before && hash_commit1 != hash_before);
    printf("  [%s] STATE_RESTORE 0-byte-diff (0x%016llx==0x%016llx, commit1=0x%016llx)\n",
           rb_ok ? "PASS" : "FAIL",
           (unsigned long long)hash_restored, (unsigned long long)hash_before,
           (unsigned long long)hash_commit1);
    if (!rb_ok) total_fails++;
    free(ckpt);

    /* Confirm single-token decode of 198 produces bit-identical hash to VERIFY_NOMUT + commit(1)! */
    {
        uint32_t t198 = 198u, am_next = 0u;
        q4_cmd_t scmd; memset(&scmd, 0, sizeof(scmd));
        scmd.opcode = Q4_OP_FORWARD_TRUNK; scmd.batch_k = 1u; scmd.pos_start = 4u;
        scmd.flags = Q4_STEP_FLAG_HAS_PLE_EMB | Q4_STEP_FLAG_REF_C_KERNELS |
                     Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
        scmd.tokens_vaddr = (uint64_t)(uintptr_t)&t198;
        scmd.ple_emb_vaddr = (uint64_t)(uintptr_t)vple;
        scmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits;
        scmd.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_next;
        q4_engine_forward_trunk(&ctx, &scmd, NULL);
        uint64_t hash_decode1 = q4_deltanet_state_hash(&state);
        int eq_ok = (hash_decode1 == hash_commit1 && am_next == 32u);
        printf("  [%s] commit(1) == 1-tok decode bit-exact (0x%016llx==0x%016llx, next=%u)\n",
               eq_ok ? "PASS" : "FAIL",
               (unsigned long long)hash_commit1, (unsigned long long)hash_decode1, am_next);
        if (!eq_ok) total_fails++;
    }
    total_fails += g4.fails;

    /* ---- [5] Dec 7 2026 MTP blk.40 parity (flat-8192 & per-stream 4x2048) ---- */
    printf("\n=== [5] Dec 7 MTP blk.40 (flat-8192 & per-stream 4x2048) ===\n");
    for (int mode = 0; mode < 2; mode++) {
        uint32_t mflags = Q4_STEP_FLAG_REF_C_KERNELS | (mode ? Q4_STEP_FLAG_MTP_HNORM_STREAM : 0u);
        state.mtp_seq_len = 0u;
        ctx.qsa_idx[Q4_QSA_LAYERS].ix_len = 0u;
        memset(ctx.qsa_idx[Q4_QSA_LAYERS].ix_tail, 0, sizeof(ctx.qsa_idx[Q4_QSA_LAYERS].ix_tail));
        memset(ctx.qsa_idx[Q4_QSA_LAYERS].ix_dead, 0, sizeof(ctx.qsa_idx[Q4_QSA_LAYERS].ix_dead));

        float mtp_h[2048], emb_tmp[2048];
        /* Match extract_golden.py single-step empty-KV probe on (seq4_r_trunk[3], next_tok=198):
         * with 1 KV cell, RoPE(pos=0) self-attention q.k == RoPE(pos=3) q.k (orthogonal!). */
        cb_load_row(&io, Q4_TID_TOKEN_EMBD, 198u, emb_tmp, 2048u);
        rc = q4_spec_mtp_step_ref(&ctx, seq4_r_trunk + 3u * 8192u, emb_tmp, 0u, mflags,
                                  NULL, mtp_h, logits, NULL);
        uint32_t mam = 0u;
        for (uint32_t v = 1u; v < Q4_VOCAB_SIZE; v++) if (logits[v] > logits[mam]) mam = v;
        gchk_t gm = { p_gdir, "mtp_blk40", 0, 0 };
        check_golden_f32(&gm, mode ? "perstream_hidden.f32" : "hidden.f32", mtp_h, 2048u, 0.9999, 5e-2f);
        check_golden_f32(&gm, mode ? "perstream_logits.f32" : "logits.f32", logits, Q4_VOCAB_SIZE, 0.9999, 5e-2f);
        printf("  [%s] MTP mode=%s top1=%u (exp 12 \"-\", logit=%.4f)\n",
               (rc == Q4_OK && mam == 12u) ? "PASS" : "FAIL",
               mode ? "perstream" : "flat8192", mam, logits[mam]);
        if (rc != Q4_OK || mam != 12u) gm.fails++;
        total_fails += gm.fails;
    }

    /* ---- [6] DFlash2 (Q8_0 or Q4_0) parity vs golden (7/7 exact token match!) ---- */
    printf("\n=== [6] DFlash2 (%s) context ingest + 8-tok block + top-16 selector ===\n",
           use_df_q4 ? "Q4_0" : "Q8_0");
    ts0 = now_sec();
    state.df_epoch++;
    state.df_ctx_len = 0u;
    memset(ctx.df_ring_tags, 0, Q4_DF_RING_SIZE * sizeof(uint64_t));
    uint32_t dpos[4] = { 0u, 1u, 2u, 3u };
    rc = q4_spec_dflash2_ingest_ref(&ctx, seq4_taps, dpos, 4u, Q4_STEP_FLAG_REF_C_KERNELS);

    float blk_emb[8 * 2048];
    cb_load_row(&io, Q4_TID_TOKEN_EMBD, 198u, blk_emb, 2048u);
    cb_load_row(&io, Q4_TID_TOKEN_EMBD, df_hdr.mask_token_id, blk_emb + 2048u, 2048u);
    for (int b = 2; b < 8; b++) memcpy(blk_emb + b * 2048, blk_emb + 2048, 2048u * sizeof(float));

    float fn_out[8 * 2048];
    uint32_t dtoks[7] = {0};
    float dprobs[7] = {0};
    rc = q4_spec_dflash2_block_ref(&ctx, blk_emb, 4u, 198u, 7u, Q4_STEP_FLAG_REF_C_KERNELS,
                                   fn_out, dtoks, dprobs, logits);
    const char *df_pfx = use_df_q4 ? "dflash2_q4" : "dflash2_q8";
    gchk_t gdf2 = { p_gdir, df_pfx, 0, 0 };
    check_golden_f32(&gdf2, "hidden.f32", fn_out, 8u * 2048u, 0.9999, 5e-2f);
    check_golden_f32(&gdf2, "logits.f32", logits, 7u * Q4_VOCAB_SIZE, 0.9999, 1e-1f);
    check_golden_i32(&gdf2, "tokens.i32", (const int32_t *)dtoks, 7u);
    printf("  DFlash2 elapsed=%.2fs tokens=[%u,%u,%u,%u,%u,%u,%u]\n",
           now_sec() - ts0, dtoks[0], dtoks[1], dtoks[2], dtoks[3], dtoks[4], dtoks[5], dtoks[6]);
    total_fails += gdf2.fails;

    /* ---- [7] INT8_SYM & K8V4_G64 1M-context KV format sanity on seq4 ---- */
    printf("\n=== [7] INT8_SYM & K8V4_G64 KV cache sanity on seq4 ===\n");
    state.kv_format = Q4_KV_FMT_INT8_SYM;
    q4_engine_reset_state(&ctx);
    uint32_t am_i8 = 0u;
    cmd4.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_i8;
    rc = q4_engine_forward_trunk(&ctx, &cmd4, NULL);
    gchk_t gi8 = { p_gdir, "seq4", 0, 0 };
    check_golden_f32(&gi8, "final_logits.f32", logits, Q4_VOCAB_SIZE, 0.9999, 0.0f);
    int i8_ok = (rc == Q4_OK && am_i8 == 198u);
    printf("  [%s] INT8_SYM seq4 top1=%u (exp 198, logit=%.4f)\n",
           i8_ok ? "PASS" : "FAIL", am_i8, logits[am_i8]);
    if (!i8_ok) gi8.fails++;
    total_fails += gi8.fails;

    /* Note: qwen4_iq3xxs.q4rm omits optional 20 KiB Q4_TID_KV_V_CENTER (KL=0.000105 w/ center) */
    state.kv_format = Q4_KV_FMT_K8V4_G64;
    q4_engine_reset_state(&ctx);
    uint32_t am_k8v4 = 0u;
    cmd4.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_k8v4;
    rc = q4_engine_forward_trunk(&ctx, &cmd4, NULL);
    gchk_t gk8 = { p_gdir, "seq4", 0, 0 };
    check_golden_f32(&gk8, "final_logits.f32", logits, Q4_VOCAB_SIZE, 0.990, 0.0f);
    int k8_ok = (rc == Q4_OK && am_k8v4 == 198u);
    printf("  [%s] K8V4_G64 (uncentered) seq4 top1=%u (exp 198, logit=%.4f)\n",
           k8_ok ? "PASS" : "FAIL", am_k8v4, logits[am_k8v4]);
    if (!k8_ok) gk8.fails++;
    total_fails += gk8.fails;

    printf("\n============================================================\n");
    printf("GOLDEN PARITY SUMMARY: total_fails=%d\n", total_fails);
    printf("============================================================\n");

    q4_engine_destroy(&ctx);
    free(gdn_s); free(gdn_conv); free(ple_hist);
    free(qsa_k); free(qsa_v); free(qsa_sc);
    free(mtp_k); free(mtp_v); free(mtp_sc);
    free(r_trunk); free(df_ring); free(df_taps); free(logits);
    free(dense_buf); free(lm_buf); free(mtp_d_buf); free(df_tr_buf);
    free(tdir); free(edir); free(df_tdir);
    close(fd_rm); close(fd_eng); close(fd_df);
    return (total_fails == 0) ? 0 : 1;
}

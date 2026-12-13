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

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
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
                    + run_ref_vs_fast_layers_unit();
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
